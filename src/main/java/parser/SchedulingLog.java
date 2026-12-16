    package parser;

import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.KernelType;
import scheduling.TiredThread;

import java.io.BufferedWriter;
import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

public final class SchedulingLog implements Closeable {
    static final String TASK_HEADER = "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    static final String WORKER_HEADER = "worker,fatigue,time_used_ns,time_idle_ns";
   private final BufferedWriter writer;

    public SchedulingLog(Path path) throws IOException {
        if (path == null) {
            this.writer = null;
            return;
        }
        Path parent = path.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        this.writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8);
        this.writer.write(TASK_HEADER);
        this.writer.write("\n");
    }

    public void tasks(int batch, int epoch, int step, KernelType kernel, String target, List<KernelTask> tasks) {
if (this.writer == null || tasks == null || tasks.isEmpty()) {
            return;
        }
        String prefix = batch + "," + epoch + "," + step + "," + kernel.logName() + "," + target + ",";
        try {
            for (KernelTask task : tasks) {
                if (task == null || !task.hasRun()) {
                    continue;
                }
                this.writer.write(prefix
                        + task.getIndex() + ","
                        + task.getWorkerId() + ","
                        + task.getFirst() + ","
                        + task.getLast() + ","
                        + task.getStartNs() + ","
                        + task.getEndNs() + "\n");
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }    }

    public void workers(TiredThread[] workers) {
        if (this.writer == null || workers == null) {
            return;
        }
        try {
            this.writer.write("\n");
            this.writer.write(WORKER_HEADER);
            this.writer.write("\n");

            if (workers.length == 0) {
                this.writer.write("fairness,0\n");
                return;
            }

            TiredThread[] sortedWorkers = Arrays.copyOf(workers, workers.length);
            Arrays.sort(sortedWorkers, Comparator.comparingInt(TiredThread::getWorkerId));

            double sumFatigue = 0.0;
            for (TiredThread worker : sortedWorkers) {
                double fatigue = worker.getFatigue();
                sumFatigue = sumFatigue + fatigue;
                this.writer.write(worker.getWorkerId() + ","
                        + NumberFormatter.format(fatigue) + ","
                        + worker.getTimeUsed() + ","
                        + worker.getTimeIdle() + "\n");
            }

            double avgFatigue = sumFatigue / sortedWorkers.length;
            double fairness = 0.0;
            for (TiredThread worker : sortedWorkers) {
                double diff = worker.getFatigue() - avgFatigue;
                fairness = fairness + diff * diff;
            }

            this.writer.write("fairness," + NumberFormatter.format(fairness) + "\n");
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    @Override
    public void close() throws IOException {
        if (this.writer == null) {
            return;
        }
        this.writer.flush();
        this.writer.close();
    }
}
