package scheduling;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TiredExecutorTest {

    @Test
    void submitAllRunsEachTaskOnceAndWaits() throws InterruptedException {
        int[] threadCounts = {1, 2, 4};
        int taskCount = 20;

        for (int numThreads : threadCounts) {
            TiredExecutor executor = new TiredExecutor(numThreads);
            try {
                assertEquals(numThreads, executor.getWorkers().length);
                AtomicInteger[] runs = new AtomicInteger[taskCount];
                boolean[] completed = new boolean[taskCount];
                List<Runnable> tasks = new ArrayList<>();

                for (int i = 0; i < taskCount; i++) {
                    final int idx = i;
                    runs[idx] = new AtomicInteger(0);
                    tasks.add(() -> {
                        runs[idx].incrementAndGet();
                        completed[idx] = true;
                    });
                }

                executor.submitAll(tasks);

                for (int i = 0; i < taskCount; i++) {
                    assertEquals(1, runs[i].get());
                    assertTrue(completed[i]);
                }
            } finally {
                executor.shutdown();
            }
        }
    }

    @Test
    void submitAllEnsuresVisibilityAcrossBatches() throws InterruptedException {
        int size = 16;
        int[] values = new int[size];
        int[] neighborCopy = new int[size];
        TiredExecutor executor = new TiredExecutor(4);

        try {
            List<Runnable> firstBatch = new ArrayList<>();
            for (int i = 0; i < size; i++) {
                final int idx = i;
                firstBatch.add(() -> values[idx] = idx + 1);
            }
            executor.submitAll(firstBatch);

            List<Runnable> secondBatch = new ArrayList<>();
            for (int i = 0; i < size; i++) {
                final int idx = i;
                secondBatch.add(() -> neighborCopy[idx] = values[(idx + 1) % size]);
            }
            executor.submitAll(secondBatch);

            for (int i = 0; i < size; i++) {
                assertEquals(((i + 1) % size) + 1, neighborCopy[i]);
            }
        } finally {
            executor.shutdown();
        }
    }

    @Test
    void submitAllHandlesEmptyList() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(2);
        try {
            executor.submitAll(Collections.emptyList());

            AtomicInteger counter = new AtomicInteger(0);
            executor.submitAll(Collections.singletonList(counter::incrementAndGet));
            assertEquals(1, counter.get());
        } finally {
            executor.shutdown();
        }
    }

    @Test
    void submitAllRejectsInvalidArguments() throws InterruptedException {
        assertThrows(IllegalArgumentException.class, () -> new TiredExecutor(0));
        assertThrows(IllegalArgumentException.class, () -> new TiredExecutor(-2));

        TiredExecutor executor = new TiredExecutor(2);
        try {
            assertThrows(NullPointerException.class, () -> executor.submitAll(null));
            assertThrows(NullPointerException.class, () -> executor.submitAll(Arrays.asList(() -> { }, null)));
        } finally {
            executor.shutdown();
        }
    }

    @Test
    void submitAllCancelsRemainingOnFailureAndStaysUsable() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(2);
        try {
            CountDownLatch t1Started = new CountDownLatch(1);
            CountDownLatch t0AboutToFail = new CountDownLatch(1);
            AtomicBoolean t1Finished = new AtomicBoolean(false);
            AtomicInteger skippedRuns = new AtomicInteger(0);

            Runnable failingTask = () -> {
                try {
                    t1Started.await(2, TimeUnit.SECONDS);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
                t0AboutToFail.countDown();
                throw new ArithmeticException("non-finite");
            };

            Runnable runningTask = () -> {
                t1Started.countDown();
                try {
                    t0AboutToFail.await(2, TimeUnit.SECONDS);
                    Thread.sleep(200);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
                t1Finished.set(true);
            };

            Runnable skippedTask = skippedRuns::incrementAndGet;

            List<Runnable> tasks = Arrays.asList(failingTask, runningTask, skippedTask, skippedTask, skippedTask);
            TaskFailedException ex = assertThrows(TaskFailedException.class, () -> executor.submitAll(tasks));

            assertTrue(ex.getCause() instanceof ArithmeticException);
            assertTrue(t1Finished.get());
            assertEquals(0, skippedRuns.get());

            AtomicInteger recovery = new AtomicInteger(0);
            executor.submitAll(Arrays.asList(recovery::incrementAndGet, recovery::incrementAndGet));
            assertEquals(2, recovery.get());
        } finally {
            executor.shutdown();
        }
    }

    @Test
    void shutdownStopsAllWorkersAndRejectsFurtherSubmissions() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(3);
        TiredThread[] workers = executor.getWorkers();

        AtomicInteger ran = new AtomicInteger(0);
        executor.submitAll(Arrays.asList(ran::incrementAndGet, ran::incrementAndGet, ran::incrementAndGet));
        assertEquals(3, ran.get());

        executor.shutdown();
        for (TiredThread worker : workers) {
            assertFalse(worker.isAlive());
        }

        executor.shutdown();

        assertThrows(IllegalStateException.class, () -> executor.submitAll(Collections.singletonList(() -> { })));
        assertThrows(IllegalStateException.class, () -> executor.submitAll(Collections.emptyList()));
    }
}