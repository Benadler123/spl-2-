package spl.synapse.kernel;

import spl.synapse.Activation;
import memory.SharedMatrix;
import memory.SharedVector;

public final class Kernels {
    public static final int BLOCK = 32;

        private Kernels() {
    }

    public static UnitRange linear(SharedMatrix a, SharedMatrix w, SharedMatrix b, SharedMatrix z) {
            return (first, last) -> {
            int p = w.length();
            int d = w.cols();
            SharedVector bRow = b.get(0);
            double[] rowOut = new double[d];

            for (int k = 0; k < p; k++) {
                w.get(k).readLock();
            }
            try {
                bRow.readLock();
                try {
                    for (int i = first; i <= last; i++) {
                        SharedVector aRow = a.get(i);
                        aRow.readLock();
                        try {
                            for (int j = 0; j < d; j++) {
                                double sum = 0.0;
                                for (int k = 0; k < p; k++) {
                                    sum = sum + aRow.get(k) * w.get(k).get(j);
                                }
                                sum = sum + bRow.get(j);
                                if (!Double.isFinite(sum)) {
                                    throw new ArithmeticException("Non-finite value in LINEAR");
                                }
                                rowOut[j] = sum;
                            }
                        } finally {
                            aRow.readUnlock();
                        }

                        SharedVector zRow = z.get(i);
                        zRow.writeLock();
                        try {
                            for (int j = 0; j < d; j++) {
                                zRow.set(j, rowOut[j]);
                            }
                        } finally {
                            zRow.writeUnlock();
                        }
                    }
                } finally {
                    bRow.readUnlock();
                }
            } finally {
                for (int k = p - 1; k >= 0; k--) {
                    w.get(k).readUnlock();
                }
            }
        }; 
    
    }

    public static UnitRange activate(SharedMatrix z, SharedMatrix a, Activation f, int[] argmax) {
return (first, last) -> {
            int cols = z.cols();
            double[] zCopy = new double[cols];
            double[] rowOut = new double[cols];

            for (int i = first; i <= last; i++) {
                SharedVector zRow = z.get(i);
                zRow.readLock();
                try {
                    for (int j = 0; j < cols; j++) {
                        zCopy[j] = zRow.get(j);
                    }
                } finally {
                    zRow.readUnlock();
                }

                if (f.isElementwise()) {
                    for (int j = 0; j < cols; j++) {
                        double val = f.apply(zCopy[j]);
                        if (!Double.isFinite(val)) {
                            throw new ArithmeticException("Non-finite value in ACTIVATE");
                        }
                        rowOut[j] = val;
                    }
                } else {
                    Activation.softmaxRow(zCopy, rowOut);
                    for (int j = 0; j < cols; j++) {
                        if (!Double.isFinite(rowOut[j])) {
                            throw new ArithmeticException("Non-finite value in ACTIVATE");
                        }
                    }
                }

                if (argmax != null) {
                    int bestIndex = 0;
                    double bestValue = rowOut[0];
                    for (int j = 1; j < cols; j++) {
                        if (rowOut[j] > bestValue) {
                            bestValue = rowOut[j];
                            bestIndex = j;
                        }
                    }
                    argmax[i] = bestIndex;
                }

                SharedVector aRow = a.get(i);
                aRow.writeLock();
                try {
                    for (int j = 0; j < cols; j++) {
                        aRow.set(j, rowOut[j]);
                    }
                } finally {
                    aRow.writeUnlock();
                }
            }
        };    }

    public static UnitRange loss(SharedMatrix z, int[] labels, int offset, SharedMatrix losses) {
return (first, last) -> {
            int cols = z.cols();
            double[] zCopy = new double[cols];

            for (int i = first; i <= last; i++) {
                SharedVector zRow = z.get(i);
                zRow.readLock();
                try {
                    for (int k = 0; k < cols; k++) {
                        zCopy[k] = zRow.get(k);
                    }
                } finally {
                    zRow.readUnlock();
                }

                int y = labels[offset + i];

                double max = zCopy[0];
                for (int k = 1; k < cols; k++) {
                    if (zCopy[k] > max) {
                        max = zCopy[k];
                    }
                }

                double sum = 0.0;
                for (int k = 0; k < cols; k++) {
                    sum = sum + StrictMath.exp(zCopy[k] - max);
                }

                double lossVal = StrictMath.log(sum) - (zCopy[y] - max);
                if (!Double.isFinite(lossVal)) {
                    throw new ArithmeticException("Non-finite value in LOSS");
                }

                SharedVector lossRow = losses.get(offset + i);
                lossRow.writeLock();
                try {
                    lossRow.set(0, lossVal);
                } finally {
                    lossRow.writeUnlock();
                }
            }
        };    }

    public static UnitRange outgrad(SharedMatrix p, int[] labels, int offset, SharedMatrix g) {
return (first, last) -> {
            int batchSize = p.length();
            int cols = p.cols();
            double[] pCopy = new double[cols];
            double[] gOut = new double[cols];

            for (int i = first; i <= last; i++) {
                SharedVector pRow = p.get(i);
                pRow.readLock();
                try {
                    for (int j = 0; j < cols; j++) {
                        pCopy[j] = pRow.get(j);
                    }
                } finally {
                    pRow.readUnlock();
                }

                int y = labels[offset + i];
                for (int j = 0; j < cols; j++) {
                    double target = 0.0;
                    if (j == y) {
                        target = 1.0;
                    }
                    double val = (pCopy[j] - target) / batchSize;
                    if (!Double.isFinite(val)) {
                        throw new ArithmeticException("Non-finite value in OUTGRAD");
                    }
                    gOut[j] = val;
                }

                SharedVector gRow = g.get(i);
                gRow.writeLock();
                try {
                    for (int j = 0; j < cols; j++) {
                        gRow.set(j, gOut[j]);
                    }
                } finally {
                    gRow.writeUnlock();
                }
            }
        };    }

    public static UnitRange wgrad(SharedMatrix aPrev, SharedMatrix g, SharedMatrix dW) {
return (first, last) -> {
            if (first > last) {
                return;
            }
            int batchSize = aPrev.length();
            int d = g.cols();
            double[][] out = new double[last - first + 1][d];

            for (int k = 0; k < batchSize; k++) {
                aPrev.get(k).readLock();
            }
            try {
                for (int k = 0; k < batchSize; k++) {
                    g.get(k).readLock();
                }
                try {
                    for (int i = first; i <= last; i++) {
                        for (int j = 0; j < d; j++) {
                            double sum = 0.0;
                            for (int k = 0; k < batchSize; k++) {
                                sum = sum + aPrev.get(k).get(i) * g.get(k).get(j);
                            }
                            if (!Double.isFinite(sum)) {
                                throw new ArithmeticException("Non-finite value in WGRAD");
                            }
                            out[i - first][j] = sum;
                        }
                    }
                } finally {
                    for (int k = batchSize - 1; k >= 0; k--) {
                        g.get(k).readUnlock();
                    }
                }
            } finally {
                for (int k = batchSize - 1; k >= 0; k--) {
                    aPrev.get(k).readUnlock();
                }
            }

            for (int i = first; i <= last; i++) {
                SharedVector dWRow = dW.get(i);
                dWRow.writeLock();
                try {
                    for (int j = 0; j < d; j++) {
                        dWRow.set(j, out[i - first][j]);
                    }
                } finally {
                    dWRow.writeUnlock();
                }
            }
        };    }

    public static UnitRange bgradPartial(SharedMatrix g, SharedMatrix blocks) {
return (first, last) -> {
            int batchSize = g.length();
            int d = g.cols();
            double[] partial = new double[d];

            for (int r = first; r <= last; r++) {
                int startRow = r * BLOCK;
                int endRow = Math.min(startRow + BLOCK, batchSize);

                for (int j = 0; j < d; j++) {
                    partial[j] = 0.0;
                }

                for (int k = startRow; k < endRow; k++) {
                    SharedVector gRow = g.get(k);
                    gRow.readLock();
                    try {
                        for (int j = 0; j < d; j++) {
                            partial[j] = partial[j] + gRow.get(j);
                        }
                    } finally {
                        gRow.readUnlock();
                    }
                }

                for (int j = 0; j < d; j++) {
                    if (!Double.isFinite(partial[j])) {
                        throw new ArithmeticException("Non-finite value in BGRAD_PARTIAL");
                    }
                }

                SharedVector blockRow = blocks.get(r);
                blockRow.writeLock();
                try {
                    for (int j = 0; j < d; j++) {
                        blockRow.set(j, partial[j]);
                    }
                } finally {
                    blockRow.writeUnlock();
                }
            }
        };    }

    public static UnitRange bgradCombine(SharedMatrix blocks, SharedMatrix db) {
return (first, last) -> {
            if (first > last) {
                return;
            }
            int numBlocks = blocks.length();
            int count = last - first + 1;
            double[] out = new double[count];

            for (int r = 0; r < numBlocks; r++) {
                SharedVector blockRow = blocks.get(r);
                blockRow.readLock();
                try {
                    for (int j = first; j <= last; j++) {
                        out[j - first] = out[j - first] + blockRow.get(j);
                    }
                } finally {
                    blockRow.readUnlock();
                }
            }

            for (int i = 0; i < count; i++) {
                if (!Double.isFinite(out[i])) {
                    throw new ArithmeticException("Non-finite value in BGRAD_COMBINE");
                }
            }

            SharedVector dbRow = db.get(0);
            dbRow.writeLock();
            try {
                for (int j = first; j <= last; j++) {
                    dbRow.set(j, out[j - first]);
                }
            } finally {
                dbRow.writeUnlock();
            }
        };    }

    public static UnitRange backprop(SharedMatrix g, SharedMatrix w, SharedMatrix zPrev, SharedMatrix aPrev,
                                     Activation fPrev, SharedMatrix gPrev) {
return (first, last) -> {
            if (first > last) {
                return;
            }
            int p = w.length();
            int d = w.cols();
            double[] gCopy = new double[d];
            double[] zCopy = new double[p];
            double[] aCopy = new double[p];
            double[] rowOut = new double[p];

            for (int j = 0; j < p; j++) {
                w.get(j).readLock();
            }
            try {
                for (int i = first; i <= last; i++) {
                    SharedVector gRow = g.get(i);
                    gRow.readLock();
                    try {
                        for (int k = 0; k < d; k++) {
                            gCopy[k] = gRow.get(k);
                        }
                    } finally {
                        gRow.readUnlock();
                    }

                    SharedVector zPrevRow = zPrev.get(i);
                    zPrevRow.readLock();
                    try {
                        for (int j = 0; j < p; j++) {
                            zCopy[j] = zPrevRow.get(j);
                        }
                    } finally {
                        zPrevRow.readUnlock();
                    }

                    SharedVector aPrevRow = aPrev.get(i);
                    aPrevRow.readLock();
                    try {
                        for (int j = 0; j < p; j++) {
                            aCopy[j] = aPrevRow.get(j);
                        }
                    } finally {
                        aPrevRow.readUnlock();
                    }

                    for (int j = 0; j < p; j++) {
                        SharedVector wRow = w.get(j);
                        double sum = 0.0;
                        for (int k = 0; k < d; k++) {
                            sum = sum + gCopy[k] * wRow.get(k);
                        }
                        double val = sum * fPrev.derivative(zCopy[j], aCopy[j]);
                        if (!Double.isFinite(val)) {
                            throw new ArithmeticException("Non-finite value in BACKPROP");
                        }
                        rowOut[j] = val;
                    }

                    SharedVector gPrevRow = gPrev.get(i);
                    gPrevRow.writeLock();
                    try {
                        for (int j = 0; j < p; j++) {
                            gPrevRow.set(j, rowOut[j]);
                        }
                    } finally {
                        gPrevRow.writeUnlock();
                    }
                }
            } finally {
                for (int j = p - 1; j >= 0; j--) {
                    w.get(j).readUnlock();
                }
            }
        };    }

    public static UnitRange update(SharedMatrix w, SharedMatrix b, SharedMatrix dW, SharedMatrix db,
                                   double learningRate) {
return (first, last) -> {
            if (first > last) {
                return;
            }
            int p = w.length();
            int d = w.cols();
            double[] gradCopy = new double[d];
            double[] paramCopy = new double[d];
            double[] rowOut = new double[d];

            for (int i = first; i <= last; i++) {
                SharedVector paramRow;
                SharedVector gradRow;
                if (i < p) {
                    paramRow = w.get(i);
                    gradRow = dW.get(i);
                } else {
                    paramRow = b.get(0);
                    gradRow = db.get(0);
                }

                gradRow.readLock();
                try {
                    for (int j = 0; j < d; j++) {
                        gradCopy[j] = gradRow.get(j);
                    }
                } finally {
                    gradRow.readUnlock();
                }

                paramRow.readLock();
                try {
                    for (int j = 0; j < d; j++) {
                        paramCopy[j] = paramRow.get(j);
                    }
                } finally {
                    paramRow.readUnlock();
                }

                for (int j = 0; j < d; j++) {
                    double val = paramCopy[j] - learningRate * gradCopy[j];
                    if (!Double.isFinite(val)) {
                        throw new ArithmeticException("Non-finite value in UPDATE");
                    }
                    rowOut[j] = val;
                }

                paramRow.writeLock();
                try {
                    for (int j = 0; j < d; j++) {
                        paramRow.set(j, rowOut[j]);
                    }
                } finally {
                    paramRow.writeUnlock();
                }
            }
        };    }

    public static UnitRange lossPartial(SharedMatrix losses, SharedMatrix blocks) {
return (first, last) -> {
            if (first > last) {
                return;
            }
            int numExamples = losses.length();

            for (int r = first; r <= last; r++) {
                int startRow = r * BLOCK;
                int endRow = Math.min(startRow + BLOCK, numExamples);

                double sum = 0.0;
                for (int k = startRow; k < endRow; k++) {
                    SharedVector lossRow = losses.get(k);
                    lossRow.readLock();
                    try {
                        sum = sum + lossRow.get(0);
                    } finally {
                        lossRow.readUnlock();
                    }
                }

                if (!Double.isFinite(sum)) {
                    throw new ArithmeticException("Non-finite value in LOSS_PARTIAL");
                }

                SharedVector blockRow = blocks.get(r);
                blockRow.writeLock();
                try {
                    blockRow.set(0, sum);
                } finally {
                    blockRow.writeUnlock();
                }
            }
        };    }

    public static UnitRange lossCombine(SharedMatrix blocks, int numExamples, SharedMatrix epochLoss) {
return (first, last) -> {
            if (first > last) {
                return;
            }
            int numBlocks = blocks.length();
            double sum = 0.0;

            for (int r = 0; r < numBlocks; r++) {
                SharedVector blockRow = blocks.get(r);
                blockRow.readLock();
                try {
                    sum = sum + blockRow.get(0);
                } finally {
                    blockRow.readUnlock();
                }
            }

            double mean = sum / numExamples;
            if (!Double.isFinite(sum) || !Double.isFinite(mean)) {
                throw new ArithmeticException("Non-finite value in LOSS_COMBINE");
            }

            SharedVector outRow = epochLoss.get(0);
            outRow.writeLock();
            try {
                outRow.set(0, mean);
            } finally {
                outRow.writeUnlock();
            }
     
       };

        }
}
