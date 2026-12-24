package spl.synapse;

import memory.SharedMatrix;
import parser.InputSpec;
import parser.LayerSpec;
import parser.OutputWriter;
import parser.SynapseException;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.Kernels;

public final class InferenceRunner {
    private InferenceRunner() {
    }

    public static String run(InputSpec spec, BatchRunner runner) throws SynapseException, InterruptedException {
        int numExamples = spec.numExamples();
        int numLayers = spec.numLayers();

        runner.setPosition(0, 0);

        SharedMatrix current = new SharedMatrix(spec.getInputs());
        int[] argmax = new int[numExamples];

        for (int l = 0; l < numLayers; l = l + 1) {
            LayerSpec layer = spec.getLayers().get(l);
            SharedMatrix w = new SharedMatrix(layer.getWeights());
            SharedMatrix b = new SharedMatrix(layer.getBias());
            int outWidth = layer.outputWidth();

            SharedMatrix z = new SharedMatrix(numExamples, outWidth);
            SharedMatrix aNext = new SharedMatrix(numExamples, outWidth);

            runner.run(
                    KernelType.LINEAR,
                    "layers[" + l + "].linear",
                    numExamples,
                    Kernels.linear(current, w, b, z)
            );

            int[] layerArgmax;
            if (l == numLayers - 1) {
                layerArgmax = argmax;
            } else {
                layerArgmax = null;
            }

            runner.run(
                    KernelType.ACTIVATE,
                    "layers[" + l + "].activate",
                    numExamples,
                    Kernels.activate(z, aNext, layer.getActivation(), layerArgmax)
            );

            current = aNext;
        }

        return OutputWriter.inference(current, argmax);
    }
}