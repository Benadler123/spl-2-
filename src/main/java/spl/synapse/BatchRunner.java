package spl.synapse;

import java.util.ArrayList;
import java.util.List;
import parser.SchedulingLog;
import parser.SynapseException;
import scheduling.TiredExecutor;
import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.Partitioner;
import spl.synapse.kernel.UnitRange;

public final class BatchRunner {
    private TiredExecutor executor;
    private int numThreads;
    private SchedulingLog log;
    private int epoch;
    private int step;
    private int batch;

    public BatchRunner(TiredExecutor executor, int numThreads, SchedulingLog log) {
        this.executor = executor;
        this.numThreads = numThreads;
        this.log = log;
        this.epoch = 0;
        this.step = 0;
        this.batch = 0;
    }

    public void setPosition(int epoch, int step) {
        this.epoch = epoch;
        this.step = step;
    }

    public void run(KernelType kernel, String target, int units, UnitRange body)
            throws SynapseException, InterruptedException {
        if (units <= 0) {
            return;
        }

        int currentBatch = this.batch;
        this.batch = this.batch + 1;
        int currentEpoch = this.epoch;
        int currentStep = this.step;

        List<KernelTask> tasks = Partitioner.split(units, numThreads, body);
        List<Runnable> runnables = new ArrayList<>();
        for (int i = 0; i < tasks.size(); i++) {
            runnables.add(tasks.get(i));
        }

        try {
            executor.submitAll(runnables);
        } catch (ArithmeticException e) {
            throw SynapseException.nonFinite(target);
        } catch (RuntimeException e) {
            Throwable cause = e.getCause();
            while (cause != null) {
                if (cause instanceof ArithmeticException) {
                    throw SynapseException.nonFinite(target);
                }
                cause = cause.getCause();
            }
            throw e;
        } finally {
            if (log != null) {
                log.tasks(currentBatch, currentEpoch, currentStep, kernel, target, tasks);
            }
        }
    }
}