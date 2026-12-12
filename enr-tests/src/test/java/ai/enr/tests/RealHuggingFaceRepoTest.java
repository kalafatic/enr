package ai.enr.tests;

import ai.enr.manager.EnrConfig;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.logs.LogBuffer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Live verification that a plain Hugging Face {@code OWNER/REPO} resolves against
 * the real API. Gated behind {@code -Denr.hf.real=true} so the default suite stays
 * offline/deterministic.
 */
@EnabledIfSystemProperty(named = "enr.hf.real", matches = "true")
class RealHuggingFaceRepoTest {

    @Test
    void mimoRepoPresentsSelection() throws Exception {
        EnrConfig config = EnrConfig.builder()
                .huggingFaceApiUrl("https://huggingface.co")
                .huggingFaceToken("")
                .build();
        Catalogs catalogs = new Catalogs(config, new LogBuffer(10));
        try {
            Catalogs.SelectionRequiredException sel = assertThrows(
                    Catalogs.SelectionRequiredException.class,
                    () -> catalogs.resolveDownload(
                            "hf:saidutta69/MiMo-V2.6-Distill-Qwen-9B-heretic"));
            System.out.println("repo=" + sel.repo() + " variants=" + sel.variants().size());
            for (Catalogs.GgufVariant v : sel.variants()) {
                System.out.println("  " + v.quant() + "  " + v.path() + "  " + v.sizeBytes());
            }
            assertTrue(sel.variants().stream().anyMatch(v -> "Q4_K_M".equals(v.quant())),
                    "expected a Q4_K_M variant");
            // and the explicit-file form resolves that concrete file
            String file = sel.variants().stream()
                    .filter(v -> "Q4_K_M".equals(v.quant())).findFirst().orElseThrow().path();
            Catalogs.ResolvedDownload r = catalogs.resolveDownload(
                    "hf:saidutta69/MiMo-V2.6-Distill-Qwen-9B-heretic/" + file);
            System.out.println("resolved=" + r.url() + " digest=" + r.digest() + " size=" + r.sizeBytes());
            assertTrue(r.url().contains(file), r.url());
            assertFalse(r.digest().isBlank());
        } finally {
            catalogs.close();
        }
    }
}
