package scheduling;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class TiredExecutor {
    private final TiredThread[] workers;
    private final List<TiredThread> idle;
    private int pending;
    private Throwable firstFailure;
    private boolean batchActive;
    private boolean closed;

    public TiredExecutor(int numThreads) {
        if (numThreads < 1) {
            throw new IllegalArgumentException("numThreads must be at least 1");
        }
        this.workers = new TiredThread[numThreads];
        this.idle = new ArrayList<>(numThreads);
        Random random = new Random();
        for (int i = 0; i < numThreads; i++) {
            double fatigueFactor = 0.5 + random.nextDouble();
            TiredThread worker = new TiredThread(i, fatigueFactor, this);
            workers[i] = worker;
            idle.add(worker);
            worker.start();
        }
    }

    public void submitAll(List<Runnable> tasks) throws InterruptedException {
        if (tasks == null) {
            throw new NullPointerException("Tasks cannot be null");
        }
        for (Runnable task : tasks) {
            if (task == null) {
                throw new NullPointerException("Task cannot be null");
            }
        }

        synchronized (this) {
            if (closed) {
                throw new IllegalStateException("Executor is shut down");
            }
            if (tasks.isEmpty()) {
                return;
            }
            while (pending > 0 || batchActive) {
                wait();
            }
            if (closed) {
                throw new IllegalStateException("Executor is shut down");
            }
            batchActive = true;
            firstFailure = null;
        }

        Throwable failure = null;
        try {
            for (Runnable task : tasks) {
                TiredThread worker;
                synchronized (this) {
                    while (idle.isEmpty() && firstFailure == null) {
                        wait();
                    }
                    if (firstFailure != null) {
                        break;
                    }
                    worker = pickLeastFatigued();
                    pending++;
                }
                try {
                    worker.newTask(task);
                } catch (Throwable t) {
                    synchronized (this) {
                        pending--;
                        idle.add(worker);
                        notifyAll();
                    }
                    throw t;
                }
            }

            synchronized (this) {
                while (pending > 0) {
                    wait();
                }
                failure = firstFailure;
            }
        } finally {
            synchronized (this) {
                firstFailure = null;
                batchActive = false;
                notifyAll();
            }
        }

        if (failure != null) {
            throw new TaskFailedException(failure);
        }
    }

    synchronized void taskCompleted(TiredThread worker, Throwable taskFailure) {
        if (taskFailure != null && firstFailure == null) {
            firstFailure = taskFailure;
        }
        pending--;
        idle.add(worker);
        notifyAll();
    }

    public void shutdown() throws InterruptedException {
        synchronized (this) {
            closed = true;
            while (pending > 0 || batchActive) {
                wait();
            }
            notifyAll();
        }
        for (TiredThread worker : workers) {
            worker.shutdown();
        }
    }

    public TiredThread[] getWorkers() {
        return workers.clone();
    }

    private TiredThread pickLeastFatigued() {
        int bestIndex = 0;
        TiredThread best = idle.get(0);
        for (int i = 1; i < idle.size(); i++) {
            TiredThread candidate = idle.get(i);
            if (candidate.compareTo(best) < 0) {
                best = candidate;
                bestIndex = i;
            }
        }
        return idle.remove(bestIndex);
    }
}