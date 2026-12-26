package memory;

import java.util.Arrays;

public class SharedMatrix {
    private final SharedVector[] vectors;

    public SharedMatrix(int rows, int cols) {
        if (rows < 0 || cols < 0) {
            throw new IllegalArgumentException("Dimensions must be non-negative");
        }
        this.vectors = new SharedVector[rows];
        for (int i = 0; i < rows; i++) {
            this.vectors[i] = new SharedVector(cols);
        }
    }

    public SharedMatrix(double[][] matrix) {
        this.vectors = new SharedVector[matrix.length];
        for (int i = 0; i < matrix.length; i++) {
            this.vectors[i] = new SharedVector(matrix[i]);
        }
    }

    public SharedMatrix(SharedVector[] rows) {
        this.vectors = rows.clone();
    }

    public SharedVector get(int index) {
        return vectors[index];
    }

    public int length() {
        return vectors.length;
    }

    public int cols() {
        if (vectors.length == 0) {
            return 0;
        }
        return vectors[0].length();
    }

    public SharedMatrix view(int from, int to) {
        if (from < 0 || to < from || to > vectors.length) {
            throw new IndexOutOfBoundsException("Invalid view range: [" + from + ", " + to + ")");
        }
        SharedVector[] slice = Arrays.copyOfRange(vectors, from, to);
        return new SharedMatrix(slice);
    }

    public double[][] readRowMajor() {
        SharedVector[] ordered = vectors.clone();
        Arrays.sort(ordered, (a, b) -> Long.compare(a.getId(), b.getId()));

        int locked = 0;
        try {
            for (int i = 0; i < ordered.length; i++) {
                if (i == 0 || ordered[i].getId() != ordered[i - 1].getId()) {
                    ordered[i].readLock();
                    locked = i + 1;
                }
            }

            double[][] result = new double[vectors.length][];
            for (int i = 0; i < vectors.length; i++) {
                SharedVector row = vectors[i];
                double[] values = new double[row.length()];
                for (int j = 0; j < values.length; j++) {
                    values[j] = row.get(j);
                }
                result[i] = values;
            }
            return result;
        } finally {
            for (int i = locked - 1; i >= 0; i--) {
                if (i == 0 || ordered[i].getId() != ordered[i - 1].getId()) {
                    ordered[i].readUnlock();
                }
            }
        }
    }
}