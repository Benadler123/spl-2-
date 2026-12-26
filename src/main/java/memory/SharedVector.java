package memory;

import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantReadWriteLock;

public class SharedVector {
    private static final AtomicLong NEXT_ID = new AtomicLong();

    private final long id = NEXT_ID.getAndIncrement();
    private final double[] vector;
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();

    public SharedVector(int length) {
        this.vector = new double[length];
    }

    public SharedVector(double[] values) {
        this.vector = values.clone();
    }

    public long getId() {
        return id;
    }

    public int length() {
        return vector.length;
    }

    public double get(int index) {
        return vector[index];
    }

    public void set(int index, double value) {
        vector[index] = value;
    }

    public void readLock() {
        lock.readLock().lock();
    }

    public void readUnlock() {
        lock.readLock().unlock();
    }

    public void writeLock() {
        lock.writeLock().lock();
    }

    public void writeUnlock() {
        lock.writeLock().unlock();
    }

    public double[] toArray() {
        readLock();
        try {
            return vector.clone();
        } finally {
            readUnlock();
        }
    }
}