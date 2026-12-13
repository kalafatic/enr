package ai.enr.manager;

import ai.enr.manager.provider.ChatMessage;

import java.util.List;

/**
 * Chat-template rendering for native inference. A GGUF model's
 * {@code tokenizer.chat_template} is a Jinja2 template which ENR does not
 * interpret; instead ENR recognises the supported template families and renders
 * them structurally. The Llama 3.x family (identified by
 * {@code <|start_header_id|>}) and the ChatML family used by Qwen2/Qwen3 and
 * Qwen-derived models such as MiMo (identified by {@code <|im_start|>}) are
 * understood; every other template falls back to a plain-role wrapper so an
 * unknown template is never silently treated as a known one.
 */
public final class ChatTemplates {

    static final String LLAMA3_BOS = "<|begin_of_text|>";
    static final String LLAMA3_START_HEADER = "<|start_header_id|>";
    static final String LLAMA3_END_HEADER = "<|end_header_id|>";
    static final String LLAMA3_EOT = "<|eot_id|>";

    static final String CHATML_IM_START = "<|im_start|>";
    static final String CHATML_IM_END = "<|im_end|>";

    private ChatTemplates() {
    }

    /** Whether the raw GGUF chat template is the Llama 3.x family. */
    public static boolean isLlama3(String chatTemplate) {
        return chatTemplate != null && chatTemplate.contains("<|start_header_id|>");
    }

    /**
     * Whether the raw GGUF chat template is the ChatML family (Qwen2/Qwen3 and
     * Qwen-derived models such as MiMo use {@code <|im_start|>…<|im_end|>}).
     */
    public static boolean isChatML(String chatTemplate) {
        return chatTemplate != null && chatTemplate.contains("<|im_start|>");
    }

    /** Renders the Llama 3.x chat format: system/user/assistant turns + a final assistant header. */
    public static String renderLlama3(List<ChatMessage> messages) {
        StringBuilder sb = new StringBuilder();
        sb.append(LLAMA3_BOS);
        for (ChatMessage message : messages) {
            String role = normalizeRole(message.role());
            if (!("system".equals(role) || "user".equals(role) || "assistant".equals(role))) {
                role = "user";
            }
            sb.append(LLAMA3_START_HEADER).append(role).append(LLAMA3_END_HEADER)
                    .append("\n\n").append(message.content() == null ? "" : message.content())
                    .append(LLAMA3_EOT);
        }
        sb.append(LLAMA3_START_HEADER).append("assistant").append(LLAMA3_END_HEADER).append("\n\n");
        return sb.toString();
    }

    /**
     * Renders the ChatML chat format used by Qwen2/Qwen3 and MiMo:
     * {@code <|im_start|>role\ncontent<|im_end|>\n} per turn, ending with an open
     * {@code <|im_start|>assistant\n} generation prompt.
     */
    public static String renderChatML(List<ChatMessage> messages) {
        StringBuilder sb = new StringBuilder();
        for (ChatMessage message : messages) {
            String role = normalizeRole(message.role());
            if (!("system".equals(role) || "user".equals(role) || "assistant".equals(role))) {
                role = "user";
            }
            sb.append(CHATML_IM_START).append(role).append('\n')
                    .append(message.content() == null ? "" : message.content())
                    .append(CHATML_IM_END).append('\n');
        }
        sb.append(CHATML_IM_START).append("assistant").append('\n');
        return sb.toString();
    }

    /** Plain-role fallback prompt (system/user/assistant wrapped as text). */
    public static String renderPlain(List<ChatMessage> messages) {
        StringBuilder prompt = new StringBuilder();
        for (ChatMessage message : messages) {
            switch (normalizeRole(message.role())) {
                case "system" -> prompt.append("System: ").append(message.content()).append('\n');
                case "assistant" -> prompt.append("Assistant: ").append(message.content()).append('\n');
                default -> prompt.append("User: ").append(message.content()).append('\n');
            }
        }
        prompt.append("Assistant: ");
        return prompt.toString();
    }

    private static String normalizeRole(String role) {
        return role == null || role.isBlank() ? "user" : role.toLowerCase(java.util.Locale.ROOT);
    }
}
