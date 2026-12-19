package ai.enr.manager;

import ai.enr.manager.provider.ChatMessage;

import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.util.List;
import java.util.Locale;

/**
 * Chat-template rendering for native inference. A GGUF model's
 * {@code tokenizer.chat_template} is a Jinja2 template which ENR does not
 * interpret; instead ENR recognises the supported template families and renders
 * them structurally. The Llama 3.x family (identified by
 * {@code <|start_header_id|>}), the Qwen4 family (ChatML markers plus the
 * template's mandatory reasoning-effort system turn and {@code <think>}
 * generation prompt) and the ChatML family used by Qwen2/Qwen3 and Qwen-derived
 * models such as MiMo (identified by {@code <|im_start|>}) are understood; every
 * other template falls back to a plain-role wrapper so an unknown template is
 * never silently treated as a known one.
 */
public final class ChatTemplates {

    static final String LLAMA3_BOS = "<|begin_of_text|>";
    static final String LLAMA3_START_HEADER = "<|start_header_id|>";
    static final String LLAMA3_END_HEADER = "<|end_header_id|>";
    static final String LLAMA3_EOT = "<|eot_id|>";

    static final String CHATML_IM_START = "<|im_start|>";
    static final String CHATML_IM_END = "<|im_end|>";

    /** Marker of the Qwen4 (qwen4exp) template's always-emitted system turn. */
    static final String QWEN4_EFFORT_MARKER = "Reasoning effort is set to ";

    private ChatTemplates() {
    }

    /** Whether the raw GGUF chat template is the Llama 3.x family. */
    public static boolean isLlama3(String chatTemplate) {
        return chatTemplate != null && chatTemplate.contains("<|start_header_id|>");
    }

    /**
     * Whether the raw GGUF chat template is the Qwen4 ({@code qwen4exp}) template:
     * it uses ChatML markers but additionally always emits a
     * {@code "Reasoning effort is set to high."} system turn and opens the
     * generation prompt with {@code <think>}.
     */
    public static boolean isQwen4(String chatTemplate) {
        return chatTemplate != null
                && chatTemplate.contains("<|im_start|>")
                && chatTemplate.contains(QWEN4_EFFORT_MARKER);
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
     * Renders the Llama 3.x chat format with the system header containing the
     * "Cutting Knowledge Date". Date injection is explicit: when
     * {@code dateString} is non-null/non-blank, a {@code Today Date: <date>}
     * line is included; when it is null/blank, only the reference template's
     * static Cutting Knowledge Date line is emitted (no extra clock-dependent
     * system text). The first system message is hoisted into that header,
     * matching the Jinja template's message extraction order; content is trimmed
     * as in the template.
     */
    public static String renderLlama3Template(List<ChatMessage> messages, String dateString) {
        boolean includeTodayDate = dateString != null && !dateString.isBlank();
        StringBuilder sb = new StringBuilder();
        sb.append(LLAMA3_BOS);
        sb.append(LLAMA3_START_HEADER).append("system").append(LLAMA3_END_HEADER).append("\n\n");
        sb.append("Cutting Knowledge Date: December 2023\n");
        if (includeTodayDate) {
            sb.append("Today Date: ").append(dateString.strip()).append("\n");
        }
        sb.append("\n");
        List<ChatMessage> rest = messages;
        if (!messages.isEmpty() && "system".equalsIgnoreCase(normalizeRole(messages.get(0).role()))) {
            String system = messages.get(0).content() == null ? "" : messages.get(0).content().trim();
            sb.append(system);
            rest = messages.subList(1, messages.size());
        }
        sb.append(LLAMA3_EOT);
        for (ChatMessage message : rest) {
            String role = normalizeRole(message.role());
            if (!("system".equals(role) || "user".equals(role) || "assistant".equals(role))) {
                role = "user";
            }
            String content = message.content() == null ? "" : message.content().trim();
            sb.append(LLAMA3_START_HEADER).append(role).append(LLAMA3_END_HEADER)
                    .append("\n\n").append(content).append(LLAMA3_EOT);
        }
        sb.append(LLAMA3_START_HEADER).append("assistant").append(LLAMA3_END_HEADER).append("\n\n");
        return sb.toString();
    }

    /** Current date in the template's {@code %d %b %Y} format. */
    public static String defaultLlamaDate() {
        return LocalDate.now().format(DateTimeFormatter.ofPattern("dd MMM yyyy", Locale.ENGLISH));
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

    /**
     * Renders the Qwen4 ({@code qwen4exp}) chat format faithfully to its embedded
     * GGUF template with the template's defaults ({@code reasoning_effort=high}):
     * a mandatory {@code "Reasoning effort is set to high."} system turn, the
     * {@code <|im_start|>role\ncontent<|im_end|>\n} turns (assistant turns carry
     * an empty {@code <think></think>} reasoning block, tool turns end with a
     * newline before {@code <|im_end|>}), and the open generation prompt
     * {@code <|im_start|>assistant\n<think>}.
     */
    public static String renderQwen4(List<ChatMessage> messages) {
        StringBuilder sb = new StringBuilder();
        sb.append(CHATML_IM_START).append("system\n")
                .append(QWEN4_EFFORT_MARKER).append("high.")
                .append(CHATML_IM_END).append('\n');
        for (ChatMessage message : messages) {
            String role = normalizeRole(message.role());
            if ("developer".equals(role)) {
                role = "system";
            }
            if (!("system".equals(role) || "user".equals(role)
                    || "assistant".equals(role) || "tool".equals(role))) {
                role = "user";
            }
            String content = message.content() == null ? "" : message.content();
            if ("assistant".equals(role)) {
                sb.append(CHATML_IM_START).append("assistant\n<think></think>")
                        .append(content)
                        .append(CHATML_IM_END).append('\n');
            } else if ("tool".equals(role)) {
                sb.append(CHATML_IM_START).append("tool\n")
                        .append(content).append('\n')
                        .append(CHATML_IM_END).append('\n');
            } else {
                sb.append(CHATML_IM_START).append(role).append('\n')
                        .append(content)
                        .append(CHATML_IM_END).append('\n');
            }
        }
        sb.append(CHATML_IM_START).append("assistant\n<think>");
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
