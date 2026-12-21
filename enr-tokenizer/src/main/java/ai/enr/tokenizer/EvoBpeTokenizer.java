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
import java.util.PriorityQueue;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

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
    /**
     * GGUF pre-tokenizer family ({@code tokenizer.ggml.pre}). Empty preserves the
     * legacy byte-level BPE behaviour; {@code llama-bpe} applies the Llama 3 /
     * tiktoken cl100k split (contractions, optional-space letters, max-3 digit
     * groups, punctuation, whitespace) before merges, matching llama.cpp.
     */
    private final PreTokenizerMode preTokenizerMode;

    /** Architecture-specific BPE pre-tokenization strategy selected from GGUF metadata. */
    private enum PreTokenizerMode {
        RAW,
        LLAMA_BPE,
        QWEN35,
        QWEN4;

        static PreTokenizerMode from(String name) {
            if (name == null) {
                return RAW;
            }
            return switch (name) {
                case "llama-bpe", "llama3" -> LLAMA_BPE;
                case "qwen35" -> QWEN35;
                case "qwen4" -> QWEN4;
                default -> RAW;
            };
        }
    }
    /** SentencePiece-style greedy encoding for GGUF tokenizers without merge rules. */
    private final boolean sentencePiece;
    private final boolean addSpacePrefix;
    private static final Pattern LLAMA_BPE_PATTERN = Pattern.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}"
                    + "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+");
    /**
     * Qwen3.5 / Qwen4 pre-tokenizer split (llama.cpp {@code unicode_split_qwen35}):
     * contractions, optional prefix plus letters/combining marks, single digits,
     * optional-space punctuation, newline runs and whitespace runs.
     */
    private static final Pattern QWEN35_BPE_PATTERN = Pattern.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}"
                    + "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+");
    /** Special-token string forms (e.g. {@code <|im_start|>}), longest first. */
    private final List<String> specialTokenStrings = new ArrayList<>();
    /** Special-token candidates indexed by first character, longest first. */
    private final Map<Character, List<String>> specialByFirst = new HashMap<>();
    /** Pre-resolved parser ids for {@code <0xXX>} byte fallback tokens. */
    private final int[] byteTokenIds = new int[256];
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
        this(vocabulary, bosTokenId, eosTokenId, unkTokenId, padTokenId, merges, tokenTypes, "");
    }

    /**
     * Byte-level BPE tokenizer with an explicit GGUF pre-tokenizer family
     * (e.g. {@code llama-bpe}). When {@code merges} is empty this is a greedy tokenizer.
     */
    public EvoBpeTokenizer(Map<String, Integer> vocabulary, int bosTokenId, int eosTokenId,
                           int unkTokenId, int padTokenId, List<String> merges, byte[] tokenTypes,
                           String preTokenizer) {
        this(vocabulary, bosTokenId, eosTokenId, unkTokenId, padTokenId, merges, tokenTypes,
                preTokenizer, true);
    }

    /**
     * Full constructor adding the GGUF {@code add_space_prefix} flag used by
     * SentencePiece tokenizers (Gemma/Phi-3/Minitron/Nemotron).
     */
    public EvoBpeTokenizer(Map<String, Integer> vocabulary, int bosTokenId, int eosTokenId,
                           int unkTokenId, int padTokenId, List<String> merges, byte[] tokenTypes,
                           String preTokenizer, boolean addSpacePrefix) {
        this.preTokenizerMode = PreTokenizerMode.from(preTokenizer);
        this.addSpacePrefix = addSpacePrefix;
        this.vocab.putAll(vocabulary);
        for (Map.Entry<String, Integer> entry : this.vocab.entrySet()) {
            idToToken.putIfAbsent(entry.getValue(), entry.getKey());
        }
        this.bosTokenId = bosTokenId;
        this.eosTokenId = eosTokenId;
        this.unkTokenId = unkTokenId;
        this.padTokenId = padTokenId;
        this.byteLevelBpe = merges != null && !merges.isEmpty();
        boolean spmMarker = false;
        if (!byteLevelBpe) {
            for (String key : this.vocab.keySet()) {
                if (key != null && key.indexOf('\u2581') >= 0) {
                    spmMarker = true;
                    break;
                }
            }
        }
        this.sentencePiece = spmMarker;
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
        for (String st : specialTokenStrings) {
            if (!st.isEmpty()) {
                specialByFirst.computeIfAbsent(st.charAt(0), k -> new ArrayList<>()).add(st);
            }
        }
        java.util.Arrays.fill(byteTokenIds, unkTokenId >= 0 ? unkTokenId : 0);
        for (int b = 0; b < 256; b++) {
            Integer id = vocab.get(String.format("<0x%02X>", b));
            if (id != null) {
                byteTokenIds[b] = id;
            }
        }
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
            return byteLevelBpe ? bpeEncode(text) : encodeNonBpe(text);
        }
        // Match recognised control tokens (e.g. <|im_start|>, <|eot_id|>) as their
        // single special-token ids, and BPE/greedy-encode the text between them.
        // Only positions whose character starts one of the known special tokens are
        // probed; the common text path stays linear and avoids per-char speculative
        // startsWith checks against every special token.
        List<Integer> out = new ArrayList<>();
        int i = 0;
        int segStart = 0;
        int len = text.length();
        while (i < len) {
            List<String> candidates = specialByFirst.get(text.charAt(i));
            if (candidates != null) {
                String matched = null;
                for (String st : candidates) {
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
                    continue;
                }
            }
            i++;
        }
        encodeSegment(text, segStart, len, out);
        return out;
    }

    private void encodeSegment(String text, int from, int to, List<Integer> out) {
        if (to <= from) {
            return;
        }
        // Avoid copying the whole prompt when no special token was found.
        String segment = (from == 0 && to == text.length()) ? text : text.substring(from, to);
        out.addAll(byteLevelBpe ? bpeEncode(segment) : encodeNonBpe(segment));
    }

    private List<Integer> encodeNonBpe(String text) {
        return sentencePiece ? sentencePieceEncode(text) : greedyEncode(text);
    }

    /**
     * SentencePiece-style greedy tokenization: normalize ASCII spaces to the
     * U+2581 marker (and prepend it when the model enables add_space_prefix),
     * then apply longest-prefix vocabulary matching with byte fallback.
     */
    private List<Integer> sentencePieceEncode(String text) {
        String normalized = text.replace(' ', '\u2581');
        if (addSpacePrefix && !normalized.startsWith("\u2581")) {
            normalized = "\u2581" + normalized;
        }
        return greedyEncode(normalized);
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
                        tokens.add(byteTokenIds[b & 0xFF]);
                    }
                } else {
                    tokens.add(unkTokenId >= 0 ? unkTokenId : 0);
                }
                i += charCount;
            }
        }
        return tokens;
    }

    /** GPT-2 / llama byte-level BPE encode.
     *
     * <p>Runs the standard lowest-rank-first BPE merge over a doubly linked list of
     * symbols using a priority queue of adjacent merge candidates. Only the two
     * pairs adjacent to a merge are re-evaluated, so encoding is O(n log n) rather
     * than the former O(n²) full-list scan with per-merge list removal. Candidate
     * nodes become stale when either endpoint changes; they are discarded lazily on
     * poll, preserving the exact deterministic merge order (lowest rank, then
     * leftmost pair) of the reference scan.</p>
     */
    private List<Integer> bpeEncode(String text) {
        return switch (preTokenizerMode) {
            case LLAMA_BPE -> bpeEncodeLlama(text);
            case QWEN35, QWEN4 -> bpeEncodeQwen35(text);
            case RAW -> bpeEncodeRaw(text);
        };
    }

    /**
     * Qwen3.5 / Qwen4 byte-level BPE: the qwen35 pre-tokenizer split, followed by
     * BPE per word. Qwen4 also sets {@code ignore_merges}: a pre-token word that
     * is already an exact byte-encoded vocabulary entry is emitted directly.
     */
    private List<Integer> bpeEncodeQwen35(String text) {
        Matcher matcher = QWEN35_BPE_PATTERN.matcher(text);
        List<Integer> out = new ArrayList<>(Math.max(8, text.length() / 3));
        boolean ignoreMerges = preTokenizerMode == PreTokenizerMode.QWEN4;
        int last = 0;
        while (matcher.find()) {
            int start = matcher.start();
            if (start > last) {
                encodeQwen35Word(text.substring(last, start), ignoreMerges, out);
            }
            if (matcher.end() > start) {
                encodeQwen35Word(text.substring(start, matcher.end()), ignoreMerges, out);
            }
            last = matcher.end();
        }
        if (last < text.length()) {
            encodeQwen35Word(text.substring(last), ignoreMerges, out);
        }
        return out;
    }

    private void encodeQwen35Word(String word, boolean ignoreMerges, List<Integer> out) {
        if (ignoreMerges) {
            byte[] bytes = word.getBytes(StandardCharsets.UTF_8);
            StringBuilder encoded = new StringBuilder(bytes.length);
            for (byte b : bytes) {
                encoded.append(BYTE_TO_CHAR[b & 0xFF]);
            }
            Integer exact = vocab.get(encoded.toString());
            if (exact != null) {
                out.add(exact);
                return;
            }
        }
        out.addAll(bpeEncodeRaw(word));
    }

    /**
     * Applies the Llama 3 / tiktoken cl100k pre-tokenizer split before byte-level
     * BPE. This is required for correctness on numeric runs (digits are grouped
     * in at most 3, so "2023" -> "202" + "3", "2749" -> "274" + "9") and on
     * whitespace/letter boundaries, matching llama.cpp's {@code llama-bpe}.
     */
    private List<Integer> bpeEncodeLlama(String text) {
        Matcher matcher = LLAMA_BPE_PATTERN.matcher(text);
        List<Integer> out = new ArrayList<>(Math.max(8, text.length() / 3));
        int last = 0;
        while (matcher.find()) {
            int start = matcher.start();
            if (start > last) {
                out.addAll(bpeEncodeRaw(text.substring(last, start)));
            }
            if (matcher.end() > start) {
                out.addAll(bpeEncodeRaw(text.substring(start, matcher.end())));
            }
            last = matcher.end();
        }
        if (last < text.length()) {
            out.addAll(bpeEncodeRaw(text.substring(last)));
        }
        return out;
    }

    private List<Integer> bpeEncodeRaw(String text) {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        int n = bytes.length;
        if (n == 0) {
            return new ArrayList<>();
        }
        String[] symbols = new String[n];
        int[] next = new int[n];
        int[] prev = new int[n];
        boolean[] alive = new boolean[n];
        for (int i = 0; i < n; i++) {
            symbols[i] = String.valueOf(BYTE_TO_CHAR[bytes[i] & 0xFF]);
            prev[i] = i - 1;
            next[i] = i + 1 < n ? i + 1 : -1;
            alive[i] = true;
        }
        PriorityQueue<MergeCandidate> queue = new PriorityQueue<>();
        for (int i = 0; i + 1 < n; i++) {
            offerMerge(queue, symbols, i, i + 1);
        }
        while (!queue.isEmpty()) {
            MergeCandidate candidate = queue.poll();
            int left = candidate.left;
            int right = candidate.right;
            if (!alive[left] || !alive[right] || next[left] != right
                    || symbols[left] == null || symbols[right] == null
                    || !symbols[left].equals(candidate.leftSymbol)
                    || !symbols[right].equals(candidate.rightSymbol)) {
                continue;
            }
            String merged = symbols[left] + symbols[right];
            symbols[left] = merged;
            symbols[right] = null;
            alive[right] = false;
            int after = next[right];
            next[left] = after;
            if (after != -1) {
                prev[after] = left;
            }
            int before = prev[left];
            if (before != -1) {
                offerMerge(queue, symbols, before, left);
            }
            if (after != -1) {
                offerMerge(queue, symbols, left, after);
            }
        }
        List<Integer> tokens = new ArrayList<>(Math.max(1, n / 2));
        int fallback = unkTokenId >= 0 ? unkTokenId : 0;
        for (int i = 0; i != -1;) {
            String symbol = symbols[i];
            Integer id = vocab.get(symbol);
            tokens.add(id != null ? id : fallback);
            i = next[i];
        }
        return tokens;
    }

    private void offerMerge(PriorityQueue<MergeCandidate> queue, String[] symbols,
                            int left, int right) {
        // GGUF merges are stored space-separated ("tokA tokB").
        String l = symbols[left];
        String r = symbols[right];
        if (l == null || r == null) {
            return;
        }
        Integer rank = mergeRanks.get(l + " " + r);
        if (rank != null) {
            queue.add(new MergeCandidate(rank, left, right, l, r));
        }
    }

    private record MergeCandidate(int rank, int left, int right,
                                  String leftSymbol, String rightSymbol)
            implements Comparable<MergeCandidate> {
        @Override
        public int compareTo(MergeCandidate other) {
            int byRank = Integer.compare(rank, other.rank);
            return byRank != 0 ? byRank : Integer.compare(left, other.left);
        }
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
            String rendered = sentencePiece ? token.replace('\u2581', ' ') : token;
            cumulative.append(flushed);
            cumulative.append(rendered);
            return flushed + rendered;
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
