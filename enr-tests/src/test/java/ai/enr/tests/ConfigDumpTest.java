package ai.enr.tests;

import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class ConfigDumpTest {
    @Test
    void dump() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig c = TransformerConfig.from(model.architecture());
        System.out.println("dModel=" + c.dModel() + " heads=" + c.numHeads() + " kvHeads=" + c.numKvHeads()
                + " headDim=" + c.headDim() + " blocks=" + c.numBlocks() + " dff=" + c.dff()
                + " vocab=" + c.vocabSize() + " maxSeq=" + c.maxSeqLen() + " normEps=" + c.normEps()
                + " pos=" + c.positionalEncoding() + " ropeTheta=" + c.ropeTheta() + " ropeDim=" + c.ropeDim()
                + " tied=" + c.embeddingTied() + " freqScale=" + c.ropeFreqScale());
    }
}
