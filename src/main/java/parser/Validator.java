package parser;
import com.fasterxml.jackson.databind.JsonNode;
import spl.synapse.Activation;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public final class Validator {
    private Validator() {
    }

    public static InputSpec validate(Path inputFile) throws SynapseException {
        if (inputFile == null) {
            throw SynapseException.malformed();
        }
        InputParser parser = new InputParser();
        JsonNode root = parser.parse(inputFile.toString());
        if (root == null ||!root.isObject()) {
            throw SynapseException.malformed();
        }
        JsonNode modeNode = root.get("mode");
        if (modeNode == null || !modeNode.isTextual()) {
            throw SynapseException.malformed();
        }
        Mode mode = Mode.fromJson(modeNode.asText());
        if (mode == null) {
            throw SynapseException.malformed();
        }

        JsonNode layersNode = root.get("layers");
        if (layersNode == null || !layersNode.isArray() || layersNode.size() == 0) {
            throw SynapseException.malformed();
        }
        for (int l = 0 ; l < layersNode.size(); l++) {
            JsonNode layerNode = layersNode.get(l);
        if (layerNode == null || !layerNode.isObject()) {
                throw SynapseException.malformed();
            }
            if (!layerNode.has("weights")|| !layerNode.has("bias") || !layerNode.has("activation")) {
                throw SynapseException.malformed();
            }
            JsonNode activationNode = layerNode.get("activation");
            if (activationNode == null || !activationNode.isTextual()) {
                throw SynapseException.malformed();
            }
        }

        JsonNode inputsNode = root.get("inputs");
        if (inputsNode == null) {
            throw SynapseException.malformed();
        }
        if (mode == Mode.TRAIN) {
          JsonNode labelsNode = root.get("labels");
            JsonNode lrNode = root.get("learningRate");
            JsonNode epochsNode = root.get("epochs");
            JsonNode batchSizeNode = root.get("batchSize");
            if (labelsNode == null || !labelsNode.isArray()) {
                throw SynapseException.malformed();
            }
            if (lrNode == null || !lrNode.isNumber()) {
                throw SynapseException.malformed();
            }
            if (epochsNode == null || !epochsNode.isNumber()) {
                throw SynapseException.malformed();
            }
            if (batchSizeNode == null || !batchSizeNode.isNumber()) {
                throw SynapseException.malformed();
            }
        }
        double[][] inputs = parseMatrix(inputsNode, "inputs");
        int numLayers = layersNode.size();
        List<LayerSpec> layers = new ArrayList<>(numLayers); 
        int expectedRows = inputs[0].length;
        Activation lastActivation = null;
        for (int l =0; l<numLayers; l++){
            JsonNode layerNode = layersNode.get(l);

        double[][] weights = parseMatrix(
                    layerNode.get("weights"),
                    SynapseException.layerField(l, "weights")
         
           );

         double[][] bias = parseMatrix(
                    layerNode.get("bias"),
                    SynapseException.layerField(l, "bias")
            );  



            String actName = layerNode.get("activation").asText();
            Activation activation = Activation.fromName(actName);
            if (activation == null) {
                throw SynapseException.unknownActivation(l, actName);
            }

            if (activation == Activation.SOFTMAX && l < numLayers - 1) {
                throw SynapseException.softmaxNotLast(l);
            }

            int actualRows = weights.length;
            if (actualRows != expectedRows) {
                throw SynapseException.rowsMismatch(l, expectedRows, actualRows);
            }

            int outputCols = weights[0].length;
            int biasRows = bias.length;
            int biasCols = bias[0].length;
            if (biasRows != 1 || biasCols != outputCols) {
                throw SynapseException.biasMismatch(l, outputCols, biasRows, biasCols);
            }

            layers.add(new LayerSpec(weights, bias, activation));
            expectedRows = outputCols;

            lastActivation = activation;
        }
        
        if (mode == Mode.TRAIN && lastActivation != Activation.SOFTMAX) {
            throw SynapseException.trainRequiresSoftmax(numLayers - 1);
        }   
        if (mode == Mode.INFER) {
            return InputSpec.forInference(layers, inputs);
        }
        double learningRate = root.get("learningRate").asDouble();
        if (!Double.isFinite(learningRate) || learningRate <= 0.0) {
            throw SynapseException.badHyperParameter("learningRate");
        }

        int epochs = parsePositiveInt(root.get("epochs"), "epochs");
        int batchSize = parsePositiveInt(root.get("batchSize"), "batchSize");

        JsonNode labelsNode = root.get("labels");
        int numSamples = inputs.length;
        if (labelsNode.size() != numSamples) {
        throw SynapseException.labelsMismatch();        }
        
        int numClasses = expectedRows;
        int[] labels = new int[numSamples];

        for (int i = 0; i < numSamples; i++) {
            double val = labelsNode.get(i).asDouble();
            if (!Double.isFinite(val) || val % 1 != 0 || val < 0 || val >= numClasses) {
                throw SynapseException.badLabel(i);
            }
            labels[i] = (int) val;
        }

        return InputSpec.forTraining(layers, inputs, labels, learningRate, epochs, batchSize);

    }
   private static double[][] parseMatrix(JsonNode node, String at) throws SynapseException {
        if (node == null || !node.isArray() || node.size() == 0) {
            throw SynapseException.invalidMatrix(at);
        }
        int rows = node.size();
        int cols = -1;
        double[][] matrix = new double[rows][];
        for (int r = 0; r < rows; r++) {
            JsonNode rowNode = node.get(r);
            if (rowNode == null || !rowNode.isArray() || rowNode.size() == 0) {
                throw SynapseException.invalidMatrix(at);
            }
            if (cols == -1) {
                cols = rowNode.size();
            } else if (rowNode.size() != cols) {
                throw SynapseException.invalidMatrix(at);
            }
            double[] row = new double[cols];
            for (int c = 0; c < cols; c++) {
                JsonNode cellNode = rowNode.get(c);
                if (cellNode == null || !cellNode.isNumber()) {
                    throw SynapseException.invalidMatrix(at);
                }
                double value = cellNode.asDouble();
                if (!Double.isFinite(value)) {
                    throw SynapseException.invalidMatrix(at);
                }
                row[c] = value;
            }
            matrix[r] = row;
        }
        return matrix;
    }
private static int parsePositiveInt(JsonNode node, String fieldName) throws SynapseException {
        double val = node.asDouble();
        if (!Double.isFinite(val) || val % 1 != 0 || val < 1 || val > Integer.MAX_VALUE) {
            throw SynapseException.badHyperParameter(fieldName);
        }
        return (int) val;
    }    

}
