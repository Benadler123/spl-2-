package memory;

import org.junit.jupiter.api.Test;

import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class SharedMatrixTest {

    @Test
    void readRowMajorReturnsIndependentCopy() {
        double[][] data = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
        SharedMatrix matrix = new SharedMatrix(data);
        data[0][0] = 99.0;

        double[][] copy = matrix.readRowMajor();
        assertArrayEquals(new double[]{1.0, 2.0, 3.0}, copy[0]);
        assertArrayEquals(new double[]{4.0, 5.0, 6.0}, copy[1]);

        copy[1][2] = -5.0;
        assertEquals(6.0, matrix.get(1).get(2));
    }

    @Test
    void readRowMajorOnEmptyMatrix() {
        SharedMatrix empty = new SharedMatrix(0, 3);
        assertEquals(0, empty.length());
        assertEquals(0, empty.cols());
        assertEquals(0, empty.readRowMajor().length);
    }

    @Test
    void viewSharesRowsAndHandlesBoundaries() {
        SharedMatrix matrix = new SharedMatrix(new double[][]{
                {1.0, 2.0},
                {3.0, 4.0},
                {5.0, 6.0},
                {7.0, 8.0}
        });

        SharedMatrix middle = matrix.view(1, 3);
        assertEquals(2, middle.length());
        assertEquals(2, middle.cols());
        assertSame(matrix.get(1), middle.get(0));
        middle.get(1).set(0, 50.0);
        assertEquals(50.0, matrix.get(2).get(0));

        SharedMatrix emptyView = matrix.view(2, 2);
        assertEquals(0, emptyView.length());
        assertEquals(0, emptyView.cols());

        SharedMatrix fullView = matrix.view(0, 4);
        assertEquals(4, fullView.length());
    }

    @Test
    void viewRejectsInvalidRanges() {
        SharedMatrix matrix = new SharedMatrix(3, 2);
        assertThrows(IndexOutOfBoundsException.class, () -> matrix.view(-1, 2));
        assertThrows(IndexOutOfBoundsException.class, () -> matrix.view(2, 1));
        assertThrows(IndexOutOfBoundsException.class, () -> matrix.view(0, 4));
    }

    @Test
    void constructorRejectsNegativeDimensions() {
        assertThrows(IllegalArgumentException.class, () -> new SharedMatrix(-1, 2));
        assertThrows(IllegalArgumentException.class, () -> new SharedMatrix(2, -1));
    }

    @Test
    void readRowMajorSeesConsistentSnapshotDuringWrites() throws InterruptedException {
        int rows = 4;
        int cols = 5;
        int iterations = 3000;
        SharedMatrix matrix = new SharedMatrix(rows, cols);
        AtomicReference<Throwable> error = new AtomicReference<>();

        Thread writer = new Thread(() -> {
            try {
                for (int v = 1; v <= iterations; v++) {
                    for (int r = 0; r < rows; r++) {
                        matrix.get(r).writeLock();
                    }
                    try {
                        for (int r = 0; r < rows; r++) {
                            for (int c = 0; c < cols; c++) {
                                matrix.get(r).set(c, v);
                            }
                        }
                    } finally {
                        for (int r = rows - 1; r >= 0; r--) {
                            matrix.get(r).writeUnlock();
                        }
                    }
                }
            } catch (Throwable t) {
                error.compareAndSet(null, t);
            }
        });

        Thread reader = new Thread(() -> {
            try {
                for (int i = 0; i < iterations; i++) {
                    double[][] snapshot = matrix.readRowMajor();
                    double expected = snapshot[0][0];
                    for (int r = 0; r < rows; r++) {
                        for (int c = 0; c < cols; c++) {
                            assertEquals(expected, snapshot[r][c]);
                        }
                    }
                }
            } catch (Throwable t) {
                error.compareAndSet(null, t);
            }
        });

        writer.start();
        reader.start();
        writer.join(5000);
        reader.join(5000);

        assertFalse(writer.isAlive());
        assertFalse(reader.isAlive());
        assertNull(error.get());
    }

    @Test
    void readRowMajorDoesNotDeadlockWithReversedAndDuplicateRows() throws InterruptedException {
        int iterations = 3000;
        SharedVector r0 = new SharedVector(new double[]{1.0, 2.0});
        SharedVector r1 = new SharedVector(new double[]{3.0, 4.0});
        SharedVector r2 = new SharedVector(new double[]{5.0, 6.0});
        SharedMatrix normal = new SharedMatrix(new SharedVector[]{r0, r1, r2});
        SharedMatrix mixed = new SharedMatrix(new SharedVector[]{r2, r0, r1, r0});
        AtomicReference<Throwable> error = new AtomicReference<>();

        Thread readerA = new Thread(() -> {
            try {
                for (int i = 0; i < iterations; i++) {
                    double[][] snap = normal.readRowMajor();
                    assertEquals(3, snap.length);
                }
            } catch (Throwable t) {
                error.compareAndSet(null, t);
            }
        });

        Thread readerB = new Thread(() -> {
            try {
                for (int i = 0; i < iterations; i++) {
                    double[][] snap = mixed.readRowMajor();
                    assertArrayEquals(snap[1], snap[3]);
                }
            } catch (Throwable t) {
                error.compareAndSet(null, t);
            }
        });

        Thread writer = new Thread(() -> {
            try {
                for (int i = 1; i <= iterations; i++) {
                    r0.writeLock();
                    r1.writeLock();
                    r2.writeLock();
                    try {
                        r0.set(0, i);
                        r0.set(1, i + 1);
                        r1.set(0, i + 2);
                        r2.set(0, i + 3);
                    } finally {
                        r2.writeUnlock();
                        r1.writeUnlock();
                        r0.writeUnlock();
                    }
                }
            } catch (Throwable t) {
                error.compareAndSet(null, t);
            }
        });

        readerA.start();
        readerB.start();
        writer.start();
        readerA.join(5000);
        readerB.join(5000);
        writer.join(5000);

        assertFalse(readerA.isAlive());
        assertFalse(readerB.isAlive());
        assertFalse(writer.isAlive());
        assertNull(error.get());
    }
}