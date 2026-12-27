package spl.synapse.kernel;

import memory.SharedMatrix;
import org.junit.jupiter.api.Test;
import scheduling.TiredExecutor;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class KernelsTest {

    private static final double EPS = 1e-12;

    @Test
    void linearComputesPartialRangesAndHandlesEmptyRange() {
        SharedMatrix a = new SharedMatrix(new double[][]{
                {1.0, 2.0},
                {3.0, -1.0},
                {0.0, 4.0}
        });
        SharedMatrix w = new SharedMatrix(new double[][]{
                {1.0, 0.0, -2.0},
                {3.0, 4.0, 1.0}
        });
        SharedMatrix b = new SharedMatrix(new double[][]{
                {0.5, -1.0, 2.0}
        });
        SharedMatrix z = new SharedMatrix(3, 3);

        UnitRange linear = Kernels.linear(a, w, b, z);
        linear.compute(2, 1);
        assertArrayEquals(new double[]{0.0, 0.0, 0.0}, z.readRowMajor()[0], EPS);

        linear.compute(0, 1);
        double[][] partial = z.readRowMajor();
        assertArrayEquals(new double[]{7.5, 7.0, 2.0}, partial[0], EPS);
        assertArrayEquals(new double[]{0.5, -5.0, -5.0}, partial[1], EPS);
        assertArrayEquals(new double[]{0.0, 0.0, 0.0}, partial[2], EPS);

        linear.compute(2, 2);
        assertArrayEquals(new double[]{12.5, 15.0, 6.0}, z.readRowMajor()[2], EPS);
    }

    @Test
    void linearRejectsNonFiniteResults() {
        SharedMatrix zeroB = new SharedMatrix(new double[][]{{0.0}});
        SharedMatrix out = new SharedMatrix(1, 1);

        SharedMatrix overflowA = new SharedMatrix(new double[][]{{1e308}});
        SharedMatrix overflowW = new SharedMatrix(new double[][]{{10.0}});
        assertThrows(ArithmeticException.class,
                () -> Kernels.linear(overflowA, overflowW, zeroB, out).compute(0, 0));

        SharedMatrix nanA = new SharedMatrix(new double[][]{{Double.NaN}});
        SharedMatrix oneW = new SharedMatrix(new double[][]{{1.0}});
        assertThrows(ArithmeticException.class,
                () -> Kernels.linear(nanA, oneW, zeroB, out).compute(0, 0));
    }

    @Test
    void lossComputesStableCrossEntropyWithOffset() {
        SharedMatrix z = new SharedMatrix(new double[][]{
                {1.0, 2.0, 3.0},
                {1000.0, 1001.0, 1000.0}
        });
        int[] labels = {99, 0, 1};
        SharedMatrix losses = new SharedMatrix(new double[][]{
                {-1.0},
                {-1.0},
                {-1.0}
        });

        UnitRange loss = Kernels.loss(z, labels, 1, losses);
        loss.compute(1, 0);
        assertEquals(-1.0, losses.readRowMajor()[1][0], EPS);

        loss.compute(0, 1);
        double[][] result = losses.readRowMajor();
        double expected0 = StrictMath.log(StrictMath.exp(-2.0) + StrictMath.exp(-1.0) + 1.0) + 2.0;
        double expected1 = StrictMath.log(1.0 + 2.0 * StrictMath.exp(-1.0));
        assertEquals(-1.0, result[0][0], EPS);
        assertEquals(expected0, result[1][0], EPS);
        assertEquals(expected1, result[2][0], EPS);
    }

    @Test
    void lossRejectsNonFiniteValues() {
        SharedMatrix infZ = new SharedMatrix(new double[][]{{Double.POSITIVE_INFINITY, 0.0}});
        SharedMatrix singleLoss = new SharedMatrix(1, 1);
        assertThrows(ArithmeticException.class,
                () -> Kernels.loss(infZ, new int[]{0}, 0, singleLoss).compute(0, 0));
    }

    @Test
    void wgradComputesTransposeProductAndHandlesEmptyRange() {
        SharedMatrix aPrev = new SharedMatrix(new double[][]{
                {1.0, 2.0, 3.0},
                {4.0, 5.0, 6.0}
        });
        SharedMatrix g = new SharedMatrix(new double[][]{
                {0.5, -1.0},
                {2.0, 3.0}
        });
        SharedMatrix dW = new SharedMatrix(3, 2);

        UnitRange wgrad = Kernels.wgrad(aPrev, g, dW);
        wgrad.compute(2, 1);
        assertArrayEquals(new double[]{0.0, 0.0}, dW.readRowMajor()[0], EPS);

        wgrad.compute(1, 2);
        double[][] partial = dW.readRowMajor();
        assertArrayEquals(new double[]{0.0, 0.0}, partial[0], EPS);
        assertArrayEquals(new double[]{11.0, 13.0}, partial[1], EPS);
        assertArrayEquals(new double[]{13.5, 15.0}, partial[2], EPS);

        wgrad.compute(0, 0);
        assertArrayEquals(new double[]{8.5, 11.0}, dW.readRowMajor()[0], EPS);
    }

    @Test
    void wgradRejectsNonFiniteResults() {
        SharedMatrix overflowA = new SharedMatrix(new double[][]{{1e308}});
        SharedMatrix overflowG = new SharedMatrix(new double[][]{{10.0}});
        SharedMatrix singleDW = new SharedMatrix(1, 1);
        assertThrows(ArithmeticException.class,
                () -> Kernels.wgrad(overflowA, overflowG, singleDW).compute(0, 0));
    }

    @Test
    void bgradCombineSumsAscendingAndConcurrently() throws InterruptedException {
        SharedMatrix blocks = new SharedMatrix(new double[][]{
                {1e20, 2.0, -1.0, 0.5, 4.0, 10.0, -5.0, 3.0},
                {1.0, -3.0, 2.5, 0.5, -4.0, 20.0, -5.0, 0.0},
                {-1e20, 5.0, 0.5, 1.0, 7.0, 30.0, 10.0, -1.0}
        });
        int cols = blocks.cols();
        SharedMatrix db = new SharedMatrix(1, cols);

        Kernels.bgradCombine(blocks, db).compute(2, 1);
        assertArrayEquals(new double[]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, db.readRowMajor()[0], EPS);

        TiredExecutor executor = new TiredExecutor(4);
        try {
            List<KernelTask> tasks = Partitioner.split(cols, 4, Kernels.bgradCombine(blocks, db));
            executor.submitAll(new ArrayList<Runnable>(tasks));
        } finally {
            executor.shutdown();
        }

        double[] expected = {0.0, 4.0, 2.0, 2.0, 7.0, 60.0, 0.0, 2.0};
        assertArrayEquals(expected, db.readRowMajor()[0], EPS);
    }

    @Test
    void bgradCombineRejectsNonFiniteResults() {
        SharedMatrix oneDb = new SharedMatrix(1, 1);

        SharedMatrix nanBlocks = new SharedMatrix(new double[][]{{Double.NaN}});
        assertThrows(ArithmeticException.class,
                () -> Kernels.bgradCombine(nanBlocks, oneDb).compute(0, 0));

        SharedMatrix overflowBlocks = new SharedMatrix(new double[][]{{1e308}, {1e308}});
        assertThrows(ArithmeticException.class,
                () -> Kernels.bgradCombine(overflowBlocks, oneDb).compute(0, 0));
    }
}