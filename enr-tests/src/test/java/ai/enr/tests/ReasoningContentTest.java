package ai.enr.tests;

import ai.enr.manager.ReasoningContent;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/** {@link ReasoningContent} one-shot split and streaming splitter. */
class ReasoningContentTest {

    @Test
    void splitsThinkBlockFromFinalAnswer() {
        ReasoningContent.Split s = ReasoningContent.split("<think>step by step</think>Paris");
        assertEquals("step by step", s.reasoning());
        assertEquals("Paris", s.content());
        assertTrue(s.hasReasoning());
    }

    @Test
    void emptyThinkBlock() {
        ReasoningContent.Split s = ReasoningContent.split("<think></think>OK");
        assertEquals("", s.reasoning());
        assertEquals("OK", s.content());
    }

    @Test
    void noMarkersLeavesContentIntact() {
        ReasoningContent.Split s = ReasoningContent.split("The capital of France is Paris.");
        assertEquals("", s.reasoning());
        assertEquals("The capital of France is Paris.", s.content());
        assertFalse(s.hasReasoning());
    }

    @Test
    void unclosedThinkIsAllReasoning() {
        ReasoningContent.Split s = ReasoningContent.split("<think>reasoning only");
        assertEquals("reasoning only", s.reasoning());
        assertEquals("", s.content());
    }

    @Test
    void nullText() {
        ReasoningContent.Split s = ReasoningContent.split(null);
        assertEquals("", s.reasoning());
        assertEquals("", s.content());
    }

    @Test
    void streamingSplitsAcrossChunkBoundaries() {
        String[] chunks = {"<thi", "nk>", "reason", "ing", "</think>", "Paris"};
        assertStreamEquals(List.of("<think>reasoning</think>Paris"), new String[][]{chunks},
                "reasoning", "Paris");
    }

    @Test
    void streamingMarkerInOneChunk() {
        assertStreamEquals(List.of("<think>r</think>ans"), new String[][]{{"<think>r</think>ans"}},
                "r", "ans");
    }

    @Test
    void streamingWithoutMarkers() {
        assertStreamEquals(List.of("hello"), new String[][]{{"hello"}}, "", "hello");
    }

    private void assertStreamEquals(List<String> feed, String[][] chunkings,
                                    String expectedReasoning, String expectedContent) {
        for (String[] chunks : chunkings) {
            ReasoningContent.Streaming splitter = ReasoningContent.streaming();
            StringBuilder reasoning = new StringBuilder();
            StringBuilder content = new StringBuilder();
            for (String c : chunks) {
                splitter.feed(c, (isReasoning, segment) ->
                        (isReasoning ? reasoning : content).append(segment));
            }
            splitter.finish((isReasoning, segment) ->
                    (isReasoning ? reasoning : content).append(segment));
            assertEquals(expectedReasoning, reasoning.toString(), "reasoning for " + String.join("|", chunks));
            assertEquals(expectedContent, content.toString(), "content for " + String.join("|", chunks));
        }
    }
}
