package spl.synapse.kernel;

import java.util.ArrayList;
import java.util.List;

public final class Partitioner {
    private Partitioner() {
    }

    public static int chunkSize(int units, int numThreads) {
    if (units < 1 || numThreads < 1) {
    throw new IllegalArgumentException("units and numThreads must be at least 1");
        }
        long denom = 2L * numThreads;
        long unitsLong = units;
        long result = unitsLong / denom;
        if (unitsLong % denom != 0) {
            result = result + 1;
        }
        return Math.max(1, (int) result);    }

    public static List<KernelTask> split(int units, int numThreads, UnitRange body) {
if (body == null) {
            throw new IllegalArgumentException("body must not be null");
        }
        int chunk = chunkSize(units, numThreads);
        List<KernelTask> tasks = new ArrayList<>();

        int index = 0;
        int first = 0;
        while (first < units) {
            int last;
            if (chunk >= units - first) {
                last = units - 1;
            } else {
                last = first + chunk - 1;
            }

            tasks.add(new KernelTask(index, first, last, body));

            if (last == units - 1) {
                break;
            }
            first = last + 1;
            index = index + 1;
        }

        return tasks;
    }   
 }

