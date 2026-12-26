package parser;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import spl.synapse.Activation;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class ValidatorTest {

    @TempDir
    Path tempDir;

    private Path writeJson(String fileName, String content) throws Exception {
        Path file = tempDir.resolve(fileName);
        Files.write(file, content.getBytes(StandardCharsets.UTF_8));
        return file;
    }

    // --- Valid inputs ---

    @Test
    void validInferInputReturnsExpectedSpec() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": ["
                + "  {\"weights\": [[1.0, 2.0], [3.0, 4.0]], \"bias\": [[0.5, -0.5]], \"activation\": \"relu\"},"
                + "  {\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[1.0, 0.0], [0.0, 1.0]]"
                + "}";
        Path file = writeJson("valid_infer.json", json);

        InputSpec spec = Validator.validate(file);

        assertEquals(Mode.INFER, spec.getMode());
        assertEquals(2, spec.numLayers());
        assertEquals(2, spec.numExamples());
        assertEquals(2, spec.outputWidth());
        assertEquals(Activation.RELU, spec.getLayers().get(0).getActivation());
        assertEquals(Activation.SOFTMAX, spec.getLayers().get(1).getActivation());
    }

    @Test
    void validTrainInputReturnsExpectedSpec() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": ["
                + "  {\"weights\": [[0.2, -0.3], [0.4, 0.1]], \"bias\": [[0.0, 0.1]], \"activation\": \"sigmoid\"},"
                + "  {\"weights\": [[0.5, -0.5], [-0.2, 0.8]], \"bias\": [[0.1, -0.1]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[1.0, 2.0], [3.0, 4.0]],"
                + "\"labels\": [0, 1],"
                + "\"learningRate\": 0.05,"
                + "\"epochs\": 3,"
                + "\"batchSize\": 2"
                + "}";
        Path file = writeJson("valid_train.json", json);

        InputSpec spec = Validator.validate(file);

        assertEquals(Mode.TRAIN, spec.getMode());
        assertEquals(2, spec.numLayers());
        assertEquals(2, spec.numExamples());
        assertEquals(0.05, spec.getLearningRate());
        assertEquals(3, spec.getEpochs());
        assertEquals(2, spec.getBatchSize());
        assertEquals(0, spec.getLabels()[0]);
        assertEquals(1, spec.getLabels()[1]);
    }

    // --- E1: malformed ---

    @Test
    void e1_invalidJsonSyntax() throws Exception {
        Path file = writeJson("e1_syntax.json", "{ not valid json");

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E1", ex.getCode());
    }

    @Test
    void e1_missingMode() throws Exception {
        String json = "{"
                + "\"layers\": [{\"weights\": [[1.0]], \"bias\": [[0.0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0]]"
                + "}";
        Path file = writeJson("e1_missing_mode.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E1", ex.getCode());
    }

    @Test
    void e1_unknownMode() throws Exception {
        String json = "{"
                + "\"mode\": \"predict\","
                + "\"layers\": [{\"weights\": [[1.0]], \"bias\": [[0.0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0]]"
                + "}";
        Path file = writeJson("e1_unknown_mode.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E1", ex.getCode());
    }

    @Test
    void e1_missingLayers() throws Exception {
        String json = "{\"mode\": \"infer\", \"inputs\": [[1.0]]}";
        Path file = writeJson("e1_missing_layers.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E1", ex.getCode());
    }

    @Test
    void e1_emptyLayers() throws Exception {
        String json = "{\"mode\": \"infer\", \"layers\": [], \"inputs\": [[1.0]]}";
        Path file = writeJson("e1_empty_layers.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E1", ex.getCode());
    }

    @Test
    void e1_missingBiasFieldInLayer() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1.0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0]]"
                + "}";
        Path file = writeJson("e1_missing_bias.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E1", ex.getCode());
    }

    @Test
    void e1_missingEpochsInTrainMode() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1.0, 0.0]],"
                + "\"labels\": [0],"
                + "\"learningRate\": 0.1,"
                + "\"batchSize\": 1"
                + "}";
        Path file = writeJson("e1_missing_epochs.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E1", ex.getCode());
    }

    // --- E2: unknownActivation ---

    @Test
    void e2_unknownActivationName() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"tanh\"}],"
                + "\"inputs\": [[1.0, 2.0]]"
                + "}";
        Path file = writeJson("e2_tanh.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E2", ex.getCode());
    }

    @Test
    void e2_uppercaseActivationIsRejected() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"RELU\"}],"
                + "\"inputs\": [[1.0, 2.0]]"
                + "}";
        Path file = writeJson("e2_upper.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E2", ex.getCode());
    }

    // --- E3: badHyperParameter ---

    @Test
    void e3_zeroLearningRate() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1.0, 2.0], [3.0, 4.0]],"
                + "\"labels\": [0, 1],"
                + "\"learningRate\": 0.0,"
                + "\"epochs\": 2,"
                + "\"batchSize\": 1"
                + "}";
        Path file = writeJson("e3_zero_lr.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E3", ex.getCode());
    }

    @Test
    void e3_negativeLearningRate() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1.0, 2.0], [3.0, 4.0]],"
                + "\"labels\": [0, 1],"
                + "\"learningRate\": -0.1,"
                + "\"epochs\": 2,"
                + "\"batchSize\": 1"
                + "}";
        Path file = writeJson("e3_neg_lr.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E3", ex.getCode());
    }

    @Test
    void e3_zeroEpochs() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1.0, 2.0], [3.0, 4.0]],"
                + "\"labels\": [0, 1],"
                + "\"learningRate\": 0.1,"
                + "\"epochs\": 0,"
                + "\"batchSize\": 1"
                + "}";
        Path file = writeJson("e3_zero_epochs.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E3", ex.getCode());
    }

    @Test
    void e3_negativeBatchSize() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1.0, 2.0], [3.0, 4.0]],"
                + "\"labels\": [0, 1],"
                + "\"learningRate\": 0.1,"
                + "\"epochs\": 2,"
                + "\"batchSize\": -2"
                + "}";
        Path file = writeJson("e3_neg_batch.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E3", ex.getCode());
    }

    // --- E4: labelsMismatch / badLabel ---

    @Test
    void e4_labelsLengthDoesNotMatchInputs() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1.0, 2.0], [3.0, 4.0]],"
                + "\"labels\": [0],"
                + "\"learningRate\": 0.1,"
                + "\"epochs\": 2,"
                + "\"batchSize\": 1"
                + "}";
        Path file = writeJson("e4_mismatch.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E4", ex.getCode());
    }

    @Test
    void e4_negativeLabel() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1.0, 2.0], [3.0, 4.0]],"
                + "\"labels\": [0, -1],"
                + "\"learningRate\": 0.1,"
                + "\"epochs\": 2,"
                + "\"batchSize\": 1"
                + "}";
        Path file = writeJson("e4_neg_label.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E4", ex.getCode());
        assertEquals("labels[1]", ex.getAt());
    }

    @Test
    void e4_labelOutOfBounds() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"}],"
                + "\"inputs\": [[1.0, 2.0], [3.0, 4.0]],"
                + "\"labels\": [0, 2],"
                + "\"learningRate\": 0.1,"
                + "\"epochs\": 2,"
                + "\"batchSize\": 1"
                + "}";
        Path file = writeJson("e4_oob_label.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E4", ex.getCode());
        assertEquals("labels[1]", ex.getAt());
    }

    // --- E5: softmaxNotLast / trainRequiresSoftmax ---

    @Test
    void e5_softmaxInHiddenLayer() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": ["
                + "  {\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"},"
                + "  {\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"relu\"}"
                + "],"
                + "\"inputs\": [[1.0, 2.0]]"
                + "}";
        Path file = writeJson("e5_softmax_hidden.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E5", ex.getCode());
    }

    @Test
    void e5_trainModeWithoutSoftmaxInLastLayer() throws Exception {
        String json = "{"
                + "\"mode\": \"train\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0, 2.0], [3.0, 4.0]],"
                + "\"labels\": [0, 1],"
                + "\"learningRate\": 0.1,"
                + "\"epochs\": 1,"
                + "\"batchSize\": 1"
                + "}";
        Path file = writeJson("e5_train_no_softmax.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E5", ex.getCode());
    }

    // --- E6: invalidMatrix ---

    @Test
    void e6_raggedWeightsMatrix() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1.0, 2.0], [3.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0, 2.0]]"
                + "}";
        Path file = writeJson("e6_ragged_weights.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E6", ex.getCode());
    }

    @Test
    void e6_emptyWeightsMatrix() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [], \"bias\": [[0.0, 0.0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0, 2.0]]"
                + "}";
        Path file = writeJson("e6_empty_weights.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E6", ex.getCode());
    }

    @Test
    void e6_raggedInputsMatrix() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0, 2.0], [3.0]]"
                + "}";
        Path file = writeJson("e6_ragged_inputs.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E6", ex.getCode());
    }

    @Test
    void e6_emptyBiasRow() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0, 2.0]]"
                + "}";
        Path file = writeJson("e6_empty_bias.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E6", ex.getCode());
    }

    // --- E7: rowsMismatch / biasMismatch ---

    @Test
    void e7_inputColsDoNotMatchFirstLayerRows() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0, 2.0, 3.0]]"
                + "}";
        Path file = writeJson("e7_input_mismatch.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E7", ex.getCode());
    }

    @Test
    void e7_layerToLayerDimensionMismatch() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": ["
                + "  {\"weights\": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], \"bias\": [[0.0, 0.0, 0.0]], \"activation\": \"relu\"},"
                + "  {\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0]], \"activation\": \"softmax\"}"
                + "],"
                + "\"inputs\": [[1.0, 2.0]]"
                + "}";
        Path file = writeJson("e7_layer_mismatch.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E7", ex.getCode());
    }

    @Test
    void e7_biasWrongRowCount() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0], [0.0, 0.0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0, 2.0]]"
                + "}";
        Path file = writeJson("e7_bias_rows.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E7", ex.getCode());
    }

    @Test
    void e7_biasWrongColCount() throws Exception {
        String json = "{"
                + "\"mode\": \"infer\","
                + "\"layers\": [{\"weights\": [[1.0, 0.0], [0.0, 1.0]], \"bias\": [[0.0, 0.0, 0.0]], \"activation\": \"relu\"}],"
                + "\"inputs\": [[1.0, 2.0]]"
                + "}";
        Path file = writeJson("e7_bias_cols.json", json);

        SynapseException ex = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals("E7", ex.getCode());
    }
}
