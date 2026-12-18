package ai.enr.manager;

/**
 * Splits model reasoning from the final answer in the native inference text.
 * Reasoning models emit their chain-of-thought inside {@code <think>…</think>}
 * (Qwen3.5 / MiMo, and Qwen4's ChatML template opens {@code <think>}); this
 * helper separates that reasoning from the final assistant content so the API
 * can surface {@code reasoning_content} / {@code thinking} without leaking the
 * chain-of-thought into {@code content}.
 *
 * <p>Used both as a one-shot split of a completed response
 * ({@link #split(String)}) and as an incremental splitter for the streaming
 * path ({@link #streaming()}), which tolerates markers split across token
 * chunks.</p>
 */
public final class ReasoningContent {

    /** A completed response split into reasoning and final content. */
    public record Split(String reasoning, String content) {
        public boolean hasReasoning() {
            return reasoning != null && !reasoning.isBlank();
        }
    }

    private ReasoningContent() {
    }

    /**
     * One-shot split: reasoning = text inside the first {@code <think>…</think>}
     * block (markers stripped); content = the remaining text with the markers
     * removed. Without markers, reasoning is empty and content is the whole text.
     */
    public static Split split(String text) {
        if (text == null) {
            return new Split("", "");
        }
        int open = text.indexOf("<think>");
        if (open < 0) {
            return new Split("", text);
        }
        int close = text.indexOf("</think>", open + "<think>".length());
        String reasoning;
        String content;
        if (close < 0) {
            // Unclosed reasoning block: everything after <think> is reasoning.
            reasoning = text.substring(open + "<think>".length());
            content = text.substring(0, open);
        } else {
            reasoning = text.substring(open + "<think>".length(), close);
            content = text.substring(0, open) + text.substring(close + "</think>".length());
        }
        return new Split(reasoning, content);
    }

    /** Incremental splitter for streaming token chunks. */
    public static Streaming streaming() {
        return new Streaming();
    }

    /**
     * Incremental {@code <think>…</think>} splitter. Feed each decoded chunk with
     * {@link #feed(String)}; the callback receives {@code (reasoning, content)}
     * flags and a complete text segment, so markers split across chunks are
     * handled correctly. {@link #finish()} flushes any buffered tail.
     */
    public static final class Streaming {

        private final StringBuilder pending = new StringBuilder();
        private boolean inThink;

        /** Consumer of one emitted segment: {@code isReasoning} selects reasoning vs content. */
        public interface Sink {
            void accept(boolean isReasoning, String segment);
        }

        public void feed(String text, Sink sink) {
            if (text == null || text.isEmpty()) {
                return;
            }
            pending.append(text);
            if (inThink) {
                feedThink(sink);
            } else {
                feedContent(sink);
            }
        }

        public void finish(Sink sink) {
            if (pending.length() > 0) {
                String tail = pending.toString();
                pending.setLength(0);
                if (!tail.isEmpty()) {
                    sink.accept(inThink, tail);
                }
            }
        }

        private void feedContent(Sink sink) {
            int open = pending.indexOf("<think>");
            if (open < 0) {
                String keep = markerSuffix(pending, "<think>");
                if (keep != null) {
                    // The pending tail could be the start of a marker split across chunks.
                    int emitLen = pending.length() - keep.length();
                    if (emitLen > 0) {
                        sink.accept(false, pending.substring(0, emitLen));
                    }
                    pending.setLength(0);
                    pending.append(keep);
                } else {
                    String all = pending.toString();
                    pending.setLength(0);
                    sink.accept(false, all);
                }
                return;
            }
            if (open > 0) {
                sink.accept(false, pending.substring(0, open));
            }
            pending.delete(0, open + "<think>".length());
            inThink = true;
            feedThink(sink);
        }

        private void feedThink(Sink sink) {
            int close = pending.indexOf("</think>");
            if (close < 0) {
                String keep = markerSuffix(pending, "</think>");
                if (keep != null) {
                    int emitLen = pending.length() - keep.length();
                    if (emitLen > 0) {
                        sink.accept(true, pending.substring(0, emitLen));
                    }
                    pending.setLength(0);
                    pending.append(keep);
                } else {
                    String all = pending.toString();
                    pending.setLength(0);
                    sink.accept(true, all);
                }
                return;
            }
            if (close > 0) {
                sink.accept(true, pending.substring(0, close));
            }
            pending.delete(0, close + "</think>".length());
            inThink = false;
            feedContent(sink);
        }

        /** Returns the longest suffix of {@code buf} that is a prefix of {@code marker}, or null. */
        private static String markerSuffix(StringBuilder buf, String marker) {
            for (int len = marker.length() - 1; len >= 1; len--) {
                String prefix = marker.substring(0, len);
                if (buf.length() >= prefix.length()
                        && buf.substring(buf.length() - prefix.length()).equals(prefix)) {
                    return prefix;
                }
            }
            return null;
        }
    }
}
