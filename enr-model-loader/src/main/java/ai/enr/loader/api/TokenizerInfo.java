package ai.enr.loader.api;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class TokenizerInfo {

    private String type = "BPE";
    private int vocabSize;
    private int bosTokenId = 1;
    private int eosTokenId = 2;
    private int unkTokenId;
    private int padTokenId;
    private String vocabularyChecksum = "";
    private final LinkedHashMap<String, Integer> tokenToId = new LinkedHashMap<>();
    private final LinkedHashMap<Integer, String> idToToken = new LinkedHashMap<>();
    private final List<String> merges = new ArrayList<>();
    private byte[] tokenTypes;
    private String chatTemplate = "";
    private String preTokenizer = "";
    private boolean addSpacePrefix = true;

    public String type() {
        return type;
    }

    public TokenizerInfo type(String type) {
        this.type = type;
        return this;
    }

    public int vocabSize() {
        return vocabSize > 0 ? vocabSize : tokenToId.size();
    }

    public TokenizerInfo vocabSize(int vocabSize) {
        this.vocabSize = vocabSize;
        return this;
    }

    public int bosTokenId() {
        return bosTokenId;
    }

    public TokenizerInfo bosTokenId(int bosTokenId) {
        this.bosTokenId = bosTokenId;
        return this;
    }

    public int eosTokenId() {
        return eosTokenId;
    }

    public TokenizerInfo eosTokenId(int eosTokenId) {
        this.eosTokenId = eosTokenId;
        return this;
    }

    public int unkTokenId() {
        return unkTokenId;
    }

    public TokenizerInfo unkTokenId(int unkTokenId) {
        this.unkTokenId = unkTokenId;
        return this;
    }

    public int padTokenId() {
        return padTokenId;
    }

    public TokenizerInfo padTokenId(int padTokenId) {
        this.padTokenId = padTokenId;
        return this;
    }

    public String vocabularyChecksum() {
        return vocabularyChecksum;
    }

    public TokenizerInfo vocabularyChecksum(String vocabularyChecksum) {
        this.vocabularyChecksum = vocabularyChecksum;
        return this;
    }

    public void addToken(String token, int id) {
        tokenToId.put(token, id);
        idToToken.putIfAbsent(id, token);
    }

    public Map<String, Integer> tokenToId() {
        return tokenToId;
    }

    public Map<Integer, String> idToToken() {
        return idToToken;
    }

    /** BPE merge ranks ("tokA tokB" strings) in ascending merge order, or empty. */
    public List<String> merges() {
        return merges;
    }

    public TokenizerInfo addMerge(String merge) {
        merges.add(merge);
        return this;
    }

    /** GGUF tokenizer.ggml.token_type values (1=NORMAL, 2=UNKNOWN, 3=CONTROL, …), or null. */
    public byte[] tokenTypes() {
        return tokenTypes;
    }

    public TokenizerInfo tokenTypes(byte[] tokenTypes) {
        this.tokenTypes = tokenTypes;
        return this;
    }

    /**
     * GGUF {@code tokenizer.ggml.pre} pre-tokenizer name (e.g. {@code llama-bpe},
     * {@code qwen35}, {@code qwen4}), or empty when absent. The pre-tokenizer
     * controls how text is split before byte-level BPE merges are applied.
     */
    public String preTokenizer() {
        return preTokenizer;
    }

    public TokenizerInfo preTokenizer(String preTokenizer) {
        this.preTokenizer = preTokenizer == null ? "" : preTokenizer;
        return this;
    }

    /** GGUF {@code tokenizer.ggml.add_space_prefix}; true by default (SentencePiece). */
    public boolean addSpacePrefix() {
        return addSpacePrefix;
    }

    public TokenizerInfo addSpacePrefix(boolean addSpacePrefix) {
        this.addSpacePrefix = addSpacePrefix;
        return this;
    }

    /** The raw {@code tokenizer.chat_template} string, or empty when absent. */
    public String chatTemplate() {
        return chatTemplate;
    }

    public TokenizerInfo chatTemplate(String chatTemplate) {
        this.chatTemplate = chatTemplate == null ? "" : chatTemplate;
        return this;
    }

    /** True when this is a byte-level BPE tokenizer with merge rules (llama/gpt2). */
    public boolean byteLevelBpe() {
        return !merges.isEmpty();
    }

    public void ensureSpecialTokens() {
        if (tokenToId.containsKey("<s>")) {
            bosTokenId = tokenToId.get("<s>");
        }
        if (tokenToId.containsKey("</s>")) {
            eosTokenId = tokenToId.get("</s>");
        }
        if (tokenToId.containsKey("<unk>")) {
            unkTokenId = tokenToId.get("<unk>");
        }
        if (tokenToId.containsKey("<pad>")) {
            padTokenId = tokenToId.get("<pad>");
        }
    }
}
