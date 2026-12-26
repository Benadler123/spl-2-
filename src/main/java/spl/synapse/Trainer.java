package spl.synapse;

import memory.SharedMatrix;
import parser.InputSpec;
import parser.LayerSpec;
import parser.OutputWriter;
import parser.SynapseException;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.Kernels;
import java.util.ArrayList;
import java.util.List;


public final class Trainer {
     private final InputSpec spec;
    private final BatchRunner runner;
    public Trainer(InputSpec spec, BatchRunner runner) {
        this.spec = spec;
        this.runner = runner;    }

    public String run() throws SynapseException, InterruptedException {
        List<LayerSpec> layerSpecs = spec.getLayers();
        int numLayers = spec.numLayers();
        double[][] allInputs = spec.getInputs();
        int numExamples = spec.numExamples();
        int[] labels = spec.getLabels();
        double learningRate = spec.getLearningRate();
        int epochs = spec.getEpochs();
        int batchSize = spec.getBatchSize();

        List<SharedMatrix> weights = new ArrayList<>(numLayers);
        List<SharedMatrix> biases = new ArrayList<>(numLayers);
        List<SharedMatrix> dWeights = new ArrayList<>(numLayers);
        List<SharedMatrix> dBiases = new ArrayList<>(numLayers);

        for (int l = 0; l < numLayers; l++) {
            LayerSpec layer = layerSpecs.get(l);
            int p = layer.inputWidth();
            int d = layer.outputWidth();
            weights.add(new SharedMatrix(copy2D(layer.getWeights())));
            biases.add(new SharedMatrix(copy2D(layer.getBias())));
            dWeights.add(zeros(p, d));
            dBiases.add(zeros(1, d));
        }

        int numLossBlocks = ceilDiv(numExamples, Kernels.BLOCK);
        SharedMatrix losses = zeros(numExamples, 1);
        SharedMatrix lossBlocks = zeros(numLossBlocks, 1);
        List<SharedMatrix> epochLosses = new ArrayList<>(epochs);

        for (int epoch = 0; epoch < epochs; epoch++) {
            int step = 0;
            for (int offset = 0; offset < numExamples; offset += batchSize) {
                int end = Math.min(offset + batchSize, numExamples);
                int m = end - offset;
                runner.setPosition(epoch, step);

                SharedMatrix xBatch = sliceRows(allInputs, offset, end);
                SharedMatrix[] z = new SharedMatrix[numLayers];
                SharedMatrix[] a = new SharedMatrix[numLayers];

                SharedMatrix current = xBatch;
                for (int l = 0; l < numLayers; l++) {
                    LayerSpec layer = layerSpecs.get(l);
                    int d = layer.outputWidth();
                    z[l] = zeros(m, d);
                    a[l] = zeros(m, d);
                    String target = "layer" + l;

                    runner.run(KernelType.LINEAR, target, m,
                            Kernels.linear(current, weights.get(l), biases.get(l), z[l]));
                    runner.run(KernelType.ACTIVATE, target, m,
                            Kernels.activate(z[l], a[l], layer.getActivation(), null));
                    current = a[l];
                }

                int last = numLayers - 1;
                runner.run(KernelType.LOSS, "loss", m,
                        Kernels.loss(z[last], labels, offset, losses));

                SharedMatrix[] g = new SharedMatrix[numLayers];
                g[last] = zeros(m, layerSpecs.get(last).outputWidth());
                runner.run(KernelType.OUTGRAD, "layer" + last, m,
                        Kernels.outgrad(a[last], labels, offset, g[last]));

                int numBiasBlocks = ceilDiv(m, Kernels.BLOCK);
                for (int l = numLayers - 1; l >= 0; l--) {
                    LayerSpec layer = layerSpecs.get(l);
                    int p = layer.inputWidth();
                    int d = layer.outputWidth();
                    String target = "layer" + l;
                    SharedMatrix aPrev = (l == 0) ? xBatch : a[l - 1];

                    runner.run(KernelType.WGRAD, target, p,
                            Kernels.wgrad(aPrev, g[l], dWeights.get(l)));

                    SharedMatrix biasBlocks = zeros(numBiasBlocks, d);
                    runner.run(KernelType.BGRAD_PARTIAL, target, numBiasBlocks,
                            Kernels.bgradPartial(g[l], biasBlocks));
                    runner.run(KernelType.BGRAD_COMBINE, target, d,
                            Kernels.bgradCombine(biasBlocks, dBiases.get(l)));

                    if (l > 0) {
                        g[l - 1] = zeros(m, p);
                        runner.run(KernelType.BACKPROP, target, m,
                                Kernels.backprop(g[l], weights.get(l), z[l - 1], a[l - 1],
                                        layerSpecs.get(l - 1).getActivation(), g[l - 1]));
                    }
                }

                for (int l = 0; l < numLayers; l++) {
                    int p = layerSpecs.get(l).inputWidth();
                    String target = "layer" + l;
                    runner.run(KernelType.UPDATE, target, p + 1,
                            Kernels.update(weights.get(l), biases.get(l),
                                    dWeights.get(l), dBiases.get(l), learningRate));
                }

                step++;
            }

            runner.setPosition(epoch, step);
            runner.run(KernelType.LOSS_PARTIAL, "loss", numLossBlocks,
                    Kernels.lossPartial(losses, lossBlocks));
            SharedMatrix epochLoss = zeros(1, 1);
            runner.run(KernelType.LOSS_COMBINE, "loss", 1,
                    Kernels.lossCombine(lossBlocks, numExamples, epochLoss));
            epochLosses.add(epochLoss);
        }

        return OutputWriter.training(epochLosses, weights, biases);
    }

    private static int ceilDiv(int a, int b) {
        return (a + b - 1) / b;
    }

    private static SharedMatrix zeros(int rows, int cols) {
        return new SharedMatrix(new double[rows][cols]);
    }

    private static double[][] copy2D(double[][] src) {
        double[][] copy = new double[src.length][];
        for (int i = 0; i < src.length; i++) {
            copy[i] = new double[src[i].length];
            System.arraycopy(src[i], 0, copy[i], 0, src[i].length);
        }
        return copy;
    }

    private static SharedMatrix sliceRows(double[][] src, int from, int to) {
        int m = to - from;
        double[][] slice = new double[m][];
        for (int i = 0; i < m; i++) {
            double[] row = src[from + i];
            slice[i] = new double[row.length];
            System.arraycopy(row, 0, slice[i], 0, row.length);
        }
        return new SharedMatrix(slice);
    }

    
}
