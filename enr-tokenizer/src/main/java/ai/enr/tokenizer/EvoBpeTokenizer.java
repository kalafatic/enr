package ai.enr.tokenizer;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Tokenizer with two modes:
 * <ul>
 *   <li><b>EVO greedy</b> (default): greedy longest-prefix matching over literal
 *       token strings with {@code <0xXX>} byte-fallback tokens — used by Darwin
 *       Forge exported {@code .evo}/{@code .gguf} models.</li>
 *   <li><b>Byte-level BPE</b>: the GPT-2 / llama convention — text is encoded to
 *       UTF-8 bytes, mapped through {@code bytes_to_unicode}, then merged using
 *       {@code tokenizer.ggml.merges}. Decoding reverses the byte-to-unicode map
 *       and UTF-8 decodes. Used by real llama.cpp GGUF models.</li>
 * </ul>
 */
public final class EvoBpeTokenizer {

    // ---------------------------------------------------------------- byte-level BPE tables
    private static final char[] BYTE_TO_CHAR = new char[256];
    private static final Map<Character, Integer> CHAR_TO_BYTE = new HashMap<>();
    static {
        List<Integer> bs = new ArrayList<>();
        List<Integer> cs = new ArrayList<>();
        for (int b = 33; b <= 126; b++) {
            bs.add(b);
            cs.add(b);
        }
        for (int b = 161; b <= 172; b++) {
            bs.add(b);
            cs.add(b);
        }
        for (int b = 174; b <= 255; b++) {
            bs.add(b);
            cs.add(b);
        }
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (!bs.contains(b)) {
                bs.add(b);
                cs.add(256 + n);
                n++;
            }
        }
        for (int i = 0; i < 256; i++) {
            char c = (char) cs.get(i).intValue();
            BYTE_TO_CHAR[bs.get(i)] = c;
            CHAR_TO_BYTE.put(c, bs.get(i));
        }
    }

    private final Map<String, Integer> vocab = new LinkedHashMap<>();
    private final Map<Integer, String> idToToken = new HashMap<>();
    private final Map<Character, List<String>> prefixMap = new HashMap<>();
    private final boolean hasByteTokens;
    private final boolean byteLevelBpe;
    private final Map<String, Integer> mergeRanks = new HashMap<>();
    private final boolean[] specialTokenIds;
    /** Special-token string forms (e.g. {@code <|im_start|>}), longest first. */
    private final List<String> specialTokenStrings = new ArrayList<>();
    private int bosTokenId = -1;
    private int eosTokenId = -1;
    private int unkTokenId = -1;
    private int padTokenId = -1;

    /** EVO greedy tokenizer (no merges). */
    public EvoBpeTokenizer(Map<String, Integer> vocabulary, int bosTokenId, int eosTokenId,
                           int unkTokenId, int padTokenId) {
        this(vocabulary, bosTokenId, eosTokenId, unkTokenId, padTokenId, null, null);
    }

    /** Byte-level BPE tokenizer when {@code merges} is non-empty; greedy otherwise. */
    public EvoBpeTokenizer(Map<String, Integer> vocabulary, int bosTokenId, int eosTokenId,
                           int unkTokenId, int padTokenId, List<String> merges, byte[] tokenTypes) {
        this.vocab.putAll(vocabulary);
        for (Map.Entry<String, Integer> entry : this.vocab.entrySet()) {
            idToToken.putIfAbsent(entry.getValue(), entry.getKey());
        }
        this.bosTokenId = bosTokenId;
        this.eosTokenId = eosTokenId;
        this.unkTokenId = unkTokenId;
        this.padTokenId = padTokenId;
        this.byteLevelBpe = merges != null && !merges.isEmpty();
        if (byteLevelBpe) {
            int rank = 0;
            for (String merge : merges) {
                mergeRanks.putIfAbsent(merge, rank++);
            }
        }
        int maxId = this.vocab.size();
        this.specialTokenIds = new boolean[Math.max(4096, maxId)];
        markSpecial(bosTokenId);
        markSpecial(eosTokenId);
        markSpecial(unkTokenId);
        markSpecial(padTokenId);
        if (tokenTypes != null) {
            for (int i = 0; i < tokenTypes.length && i < specialTokenIds.length; i++) {
                // GGUF token_type 3 = CONTROL (special, not emitted), 2 = UNKNOWN.
                if (tokenTypes[i] == 3 || tokenTypes[i] == 2) {
                    specialTokenIds[i] = true;
                }
            }
        }
        this.hasByteTokens = buildPrefixMap();
        for (String key : this.vocab.keySet()) {
            if (!isByteToken(key) && isSpecialToken(key)) {
                specialTokenStrings.add(key);
            }
        }
        specialTokenStrings.sort((a, b) -> Integer.compare(b.length(), a.length()));
    }

    private void markSpecial(int id) {
        if (id >= 0 && id < specialTokenIds.length) {
            specialTokenIds[id] = true;
        }
    }

    private boolean buildPrefixMap() {
        boolean byteTokens = false;
        for (Map.Entry<String, Integer> entry : vocab.entrySet()) {
            String key = entry.getKey();
            if (key == null || key.isEmpty()) {
                continue;
            }
            if (isByteToken(key)) {
                byteTokens = true;
                continue;
            }
            if (isSpecialToken(key)) {
                continue;
            }
            char first = key.charAt(0);
            prefixMap.computeIfAbsent(first, k -> new ArrayList<>()).add(key);
        }
        for (List<String> list : prefixMap.values()) {
            list.sort((a, b) -> Integer.compare(b.length(), a.length()));
        }
        return byteTokens;
    }

    public List<Integer> encode(String text) {
        if (text == null || text.isEmpty()) {
            return new ArrayList<>();
        }
        if (specialTokenStrings.isEmpty()) {
            return byteLevelBpe ? bpeEncode(text) : greedyEncode(text);
        }
        // Match recognised control tokens (e.g. <|im_start|>, <|eot_id|>) as their
        // single special-token ids, and BPE/greedy-encode the text between them.
        List<Integer> out = new ArrayList<>();
        int i = 0;
        int segStart = 0;
        int len = text.length();
        while (i < len) {
            String matched = null;
            for (String st : specialTokenStrings) {
                if (text.startsWith(st, i)) {
                    matched = st;
                    break;
                }
            }
            if (matched != null) {
                encodeSegment(text, segStart, i, out);
                Integer id = vocab.get(matched);
                if (id != null) {
                    out.add(id);
                }
                i += matched.length();
                segStart = i;
            } else {
                i++;
            }
        }
        encodeSegment(text, segStart, len, out);
        return out;
    }

    private void encodeSegment(String text, int from, int to, List<Integer> out) {
        if (to <= from) {
            return;
        }
        String segment = text.substring(from, to);
        out.addAll(byteLevelBpe ? bpeEncode(segment) : greedyEncode(segment));
    }

    /** EVO greedy longest-prefix encode with {@code <0xXX>} byte fallback. */
    private List<Integer> greedyEncode(String text) {
        List<Integer> tokens = new ArrayList<>();
        int i = 0;
        int len = text.length();
        while (i < len) {
            char current = text.charAt(i);
            List<String> candidates = prefixMap.get(current);
            String match = null;
            int matchLen = 0;
            if (candidates != null) {
                for (String candidate : candidates) {
                    if (text.startsWith(candidate, i)) {
                        match = candidate;
                        matchLen = candidate.length();
                        break;
                    }
                }
            }
            if (match != null) {
                Integer id = vocab.get(match);
                if (id == null) {
                    throw new IllegalArgumentException("Vocabulary entry missing for token: " + match);
                }
                tokens.add(id);
                i += matchLen;
            } else {
                int codePoint = text.codePointAt(i);
                int charCount = Character.charCount(codePoint);
                if (hasByteTokens) {
                    byte[] bytes = text.substring(i, i + charCount).getBytes(StandardCharsets.UTF_8);
                    for (byte b : bytes) {
                        String byteToken = String.format("<0x%02X>", b & 0xFF);
                        Integer id = vocab.get(byteToken);
                        tokens.add(id != null ? id : (unkTokenId >= 0 ? unkTokenId : 0));
                    }
                } else {
                    tokens.add(unkTokenId >= 0 ? unkTokenId : 0);
                }
                i += charCount;
            }
        }
        return tokens;
    }

    /** GPT-2 / llama byte-level BPE encode. */
    private List<Integer> bpeEncode(String text) {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        List<String> symbols = new ArrayList<>(bytes.length);
        for (byte b : bytes) {
            symbols.add(String.valueOf(BYTE_TO_CHAR[b & 0xFF]));
        }
        // BPE merge loop: repeatedly merge the lowest-rank adjacent pair.
        while (symbols.size() >= 2) {
            int bestRank = Integer.MAX_VALUE;
            int bestIdx = -1;
            for (int i = 0; i < symbols.size() - 1; i++) {
                // GGUF merges are stored space-separated ("tokA tokB").
                Integer rank = mergeRanks.get(symbols.get(i) + " " + symbols.get(i + 1));
                if (rank != null && rank < bestRank) {
                    bestRank = rank;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0) {
                break;
            }
            String merged = symbols.get(bestIdx) + symbols.get(bestIdx + 1);
            symbols.set(bestIdx, merged);
            symbols.remove(bestIdx + 1);
        }
        List<Integer> tokens = new ArrayList<>(symbols.size());
        for (String symbol : symbols) {
            Integer id = vocab.get(symbol);
            tokens.add(id != null ? id : (unkTokenId >= 0 ? unkTokenId : 0));
        }
        return tokens;
    }

    public String decode(List<Integer> tokens) {
        if (tokens == null || tokens.isEmpty()) {
            return "";
        }
        IncrementalDecoder decoder = new IncrementalDecoder();
        for (int token : tokens) {
            decoder.accept(token);
        }
        decoder.flush();
        return decoder.text();
    }

    public int[] encodeToArray(String text) {
        List<Integer> tokens = encode(text);
        int[] out = new int[tokens.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = tokens.get(i);
        }
        return out;
    }

    public int vocabSize() {
        return vocab.size();
    }

    public int bosTokenId() {
        return bosTokenId;
    }

    public int eosTokenId() {
        return eosTokenId;
    }

    public int unkTokenId() {
        return unkTokenId;
    }

    public int padTokenId() {
        return padTokenId;
    }

    public String tokenText(int id) {
        return idToToken.getOrDefault(id, "");
    }

    public Map<String, Integer> vocab() {
        return vocab;
    }

    public static boolean isByteToken(String token) {
        if (token != null && token.length() == 6 && (token.startsWith("<0x") || token.startsWith("<0X"))
                && token.endsWith(">")) {
            try {
                int value = Integer.parseInt(token.substring(3, 5), 16);
                return value >= 0 && value <= 255;
            } catch (NumberFormatException e) {
                return false;
            }
        }
        return false;
    }

    public static byte parseByteToken(String token) {
        return (byte) Integer.parseInt(token.substring(3, 5), 16);
    }

    public static boolean isSpecialToken(String token) {
        if (token == null || token.isEmpty()) {
            return false;
        }
        if (token.equals("<s>") || token.equals("</s>") || token.equals("<unk>")
                || token.equals("<pad>") || token.equals("<eos>") || token.equals("<bos>")
                || token.equals("<|im_end|>") || token.equals("<|im_start|>") || token.equals("<|endoftext|>")) {
            return true;
        }
        // Generic control-token heuristic: any <...> marker that is not a real
        // code token (e.g. <html>) is treated as special for decode purposes.
        return token.length() >= 3 && token.charAt(0) == '<' && token.charAt(token.length() - 1) == '>'
                && (token.indexOf('|') >= 0 || token.indexOf('｜') >= 0 || token.indexOf("sentence") >= 0
                        || token.indexOf("begin") >= 0 || token.indexOf("end") >= 0);
    }

    public IncrementalDecoder newDecoder() {
        return new IncrementalDecoder();
    }

    private boolean isSpecialId(int id) {
        return id >= 0 && id < specialTokenIds.length && specialTokenIds[id];
    }

    public final class IncrementalDecoder {
        private final StringBuilder cumulative = new StringBuilder();
        private final ByteArrayOutputStream byteBuffer = new ByteArrayOutputStream();
        private final CharsetDecoder utf8Decoder = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPLACE)
                .onUnmappableCharacter(CodingErrorAction.REPLACE);

        public String accept(int tokenId) {
            String token = idToToken.getOrDefault(tokenId, "");
            if (token.isEmpty() || isSpecialId(tokenId) || isSpecialToken(token)) {
                return "";
            }
            if (byteLevelBpe) {
                for (int i = 0; i < token.length(); i++) {
                    Integer b = CHAR_TO_BYTE.get(token.charAt(i));
                    if (b != null) {
                        byteBuffer.write(b);
                    }
                }
                String newlyDecoded = decodePendingBytes(false);
                cumulative.append(newlyDecoded);
                return newlyDecoded;
            }
            if (isByteToken(token)) {
                byteBuffer.write(parseByteToken(token));
                String newlyDecoded = decodePendingBytes(false);
                cumulative.append(newlyDecoded);
                return newlyDecoded;
            }
            String flushed = decodePendingBytes(true);
            cumulative.append(flushed);
            cumulative.append(token);
            return flushed + token;
        }

        public String flush() {
            String remaining = decodePendingBytes(true);
            cumulative.append(remaining);
            return remaining;
        }

        public String text() {
            return cumulative.toString();
        }

        private String decodePendingBytes(boolean endOfInput) {
            if (byteBuffer.size() == 0) {
                return "";
            }
            byte[] raw = byteBuffer.toByteArray();
            ByteBuffer in = ByteBuffer.wrap(raw);
            CharBuffer out = CharBuffer.allocate(raw.length * 2 + 10);
            utf8Decoder.reset();
            utf8Decoder.decode(in, out, endOfInput);
            if (endOfInput) {
                utf8Decoder.flush(out);
            }
            out.flip();
            String decoded = out.toString();
            int unconsumed = in.remaining();
            if (unconsumed > 0 && !endOfInput) {
                byte[] remaining = new byte[unconsumed];
                System.arraycopy(raw, in.position(), remaining, 0, unconsumed);
                byteBuffer.reset();
                byteBuffer.write(remaining, 0, unconsumed);
            } else {
                byteBuffer.reset();
            }
            return decoded;
        }
    }
}
