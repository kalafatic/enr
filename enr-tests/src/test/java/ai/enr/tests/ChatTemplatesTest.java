package ai.enr.tests;

import ai.enr.manager.ChatTemplates;
import ai.enr.manager.provider.ChatMessage;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Llama 3.x chat-template rendering and the plain-role fallback.
 */
class ChatTemplatesTest {

    @Test
    void detectsLlama3Template() {
        assertTrue(ChatTemplates.isLlama3("{{ ... <|start_header_id|> ... }}"));
        assertFalse(ChatTemplates.isLlama3(""));
        assertFalse(ChatTemplates.isLlama3(null));
        assertFalse(ChatTemplates.isLlama3("<|im_start|>"));
    }

    @Test
    void rendersLlama3SystemUserAssistant() {
        String prompt = ChatTemplates.renderLlama3(List.of(
                ChatMessage.of("system", "You are helpful."),
                ChatMessage.of("user", "What is 2+2?")));
        assertEquals(
                "<|begin_of_text|>"
                        + "<|start_header_id|>system<|end_header_id|>\n\nYou are helpful.<|eot_id|>"
                        + "<|start_header_id|>user<|end_header_id|>\n\nWhat is 2+2?<|eot_id|>"
                        + "<|start_header_id|>assistant<|end_header_id|>\n\n",
                prompt);
    }

    @Test
    void rendersLlama3MultiTurnWithAssistantHistory() {
        String prompt = ChatTemplates.renderLlama3(List.of(
                ChatMessage.of("user", "a"),
                ChatMessage.of("assistant", "b"),
                ChatMessage.of("user", "c")));
        assertEquals(
                "<|begin_of_text|>"
                        + "<|start_header_id|>user<|end_header_id|>\n\na<|eot_id|>"
                        + "<|start_header_id|>assistant<|end_header_id|>\n\nb<|eot_id|>"
                        + "<|start_header_id|>user<|end_header_id|>\n\nc<|eot_id|>"
                        + "<|start_header_id|>assistant<|end_header_id|>\n\n",
                prompt);
    }

    @Test
    void rendersLlama3TemplateWithDatePreamble() {
        String prompt = ChatTemplates.renderLlama3Template(List.of(
                ChatMessage.of("user", "What is 2+2?")), "15 Dec 2026");
        assertEquals(
                "<|begin_of_text|>"
                        + "<|start_header_id|>system<|end_header_id|>\n\n"
                        + "Cutting Knowledge Date: December 2023\n"
                        + "Today Date: 15 Dec 2026\n\n"
                        + "<|eot_id|>"
                        + "<|start_header_id|>user<|end_header_id|>\n\nWhat is 2+2?<|eot_id|>"
                        + "<|start_header_id|>assistant<|end_header_id|>\n\n",
                prompt);
    }

    @Test
    void rendersLlama3TemplateHoistsSystemMessage() {
        String prompt = ChatTemplates.renderLlama3Template(List.of(
                ChatMessage.of("system", " You are helpful. "),
                ChatMessage.of("user", "hi")), "15 Dec 2026");
        assertEquals(
                "<|begin_of_text|>"
                        + "<|start_header_id|>system<|end_header_id|>\n\n"
                        + "Cutting Knowledge Date: December 2023\n"
                        + "Today Date: 15 Dec 2026\n\n"
                        + "You are helpful.<|eot_id|>"
                        + "<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>"
                        + "<|start_header_id|>assistant<|end_header_id|>\n\n",
                prompt);
    }

    @Test
    void rendersPlainFallback() {
        assertEquals("User: hi\nAssistant: ", ChatTemplates.renderPlain(List.of(ChatMessage.of("user", "hi"))));
    }

    @Test
    void detectsChatMLTemplate() {
        assertTrue(ChatTemplates.isChatML("{{ ... <|im_start|> ... <|im_end|> ... }}"));
        assertFalse(ChatTemplates.isChatML(""));
        assertFalse(ChatTemplates.isChatML(null));
        // a Llama 3.x template is not ChatML
        assertFalse(ChatTemplates.isChatML("<|start_header_id|>"));
    }

    @Test
    void rendersChatMLSystemUserAssistant() {
        String prompt = ChatTemplates.renderChatML(List.of(
                ChatMessage.of("system", "You are helpful."),
                ChatMessage.of("user", "What is 2+2?")));
        assertEquals(
                "<|im_start|>system\nYou are helpful.<|im_end|>\n"
                        + "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
                        + "<|im_start|>assistant\n",
                prompt);
    }

    @Test
    void rendersChatMLMultiTurnWithAssistantHistory() {
        String prompt = ChatTemplates.renderChatML(List.of(
                ChatMessage.of("user", "a"),
                ChatMessage.of("assistant", "b"),
                ChatMessage.of("user", "c")));
        assertEquals(
                "<|im_start|>user\na<|im_end|>\n"
                        + "<|im_start|>assistant\nb<|im_end|>\n"
                        + "<|im_start|>user\nc<|im_end|>\n"
                        + "<|im_start|>assistant\n",
                prompt);
    }

    @Test
    void normalizesUnknownRoleToUser() {
        String prompt = ChatTemplates.renderLlama3(List.of(ChatMessage.of("tool", "x")));
        assertTrue(prompt.contains("<|start_header_id|>user<|end_header_id|>"), prompt);
    }
}
