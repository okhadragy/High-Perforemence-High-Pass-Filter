#include "benchmark.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <mpi.h>
#include <numeric>
#include <vector>

using namespace std;

namespace {

TimingStats computeStats(vector<double>& samples) {
    TimingStats stats;
    if (samples.empty()) {
        return stats;
    }

    double sum = accumulate(samples.begin(), samples.end(), 0.0);
    stats.meanMs = sum / static_cast<double>(samples.size());

    sort(samples.begin(), samples.end());
    size_t mid = samples.size() / 2;
    if (samples.size() % 2 == 0) {
        stats.medianMs = 0.5 * (samples[mid - 1] + samples[mid]);
    } else {
        stats.medianMs = samples[mid];
    }

    return stats;
}

void printProgress(const string& label, int current, int total) {
    if (label.empty()) return;
    cout << "\r  Running " << label << " (" << current << "/" << total << ")..." << flush;
}

void clearProgress(const string& label) {
    if (label.empty()) return;
    cout << "\r" << string(60, ' ') << "\r" << flush;
}

}  // namespace

TimingStats benchmark(const function<void()>& fn,
                      int repetitions,
                      const string& label) {
    // Untimed warmup iteration to avoid cold-cache / thread-pool startup bias
    fn();

    vector<double> samples;
    samples.reserve(repetitions);

    for (int r = 0; r < repetitions; r++) {
        printProgress(label, r + 1, repetitions);
        auto start = chrono::high_resolution_clock::now();
        fn();
        auto end = chrono::high_resolution_clock::now();
        samples.push_back(chrono::duration<double, milli>(end - start).count());
    }

    clearProgress(label);
    return computeStats(samples);
}

TimingStats benchmarkMPI(const function<void()>& task,
                         int repetitions,
                         const string& label) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Untimed warmup iteration across all ranks
    MPI_Barrier(MPI_COMM_WORLD);
    task();

    vector<double> samples;
    if (rank == 0) {
        samples.reserve(repetitions);
    }

    for (int r = 0; r < repetitions; r++) {
        if (rank == 0) {
            printProgress(label, r + 1, repetitions);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        task();

        double localTime = MPI_Wtime() - start;
        double maxTime = 0.0;

        // Time of the slowest process
        MPI_Reduce(&localTime, &maxTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            samples.push_back(maxTime * 1000.0);
        }
    }

    if (rank == 0) {
        clearProgress(label);
        return computeStats(samples);
    }
    return TimingStats{};
}

void printHeader() {
    cout << left  << setw(12) << "Method"
                  << setw(12) << "Schedule"
         << right << setw(8)  << "Workers"
                  << setw(11) << "Mean (ms)"
                  << setw(13) << "Median (ms)"
                  << setw(10) << "Speedup"
                  << setw(12) << "Efficiency"
                  << setw(8)  << "Match" << "\n";
    cout << string(86, '-') << "\n";
}

void printRow(const string& method,
              const string& schedule,
              int workers,
              const TimingStats& timing,
              const TimingStats& sequentialTiming,
              bool match,
              bool hasReference) {
    cout << left  << setw(12) << method
                  << setw(12) << schedule
         << right << setw(8)  << workers
         << fixed << setprecision(3) << setw(11) << timing.meanMs
         << fixed << setprecision(3) << setw(13) << timing.medianMs;

    if (hasReference) {
        double speedup = sequentialTiming.medianMs / timing.medianMs;
        double efficiency = speedup / workers * 100.0;
        cout << setprecision(2) << setw(10) << speedup
             << setprecision(1) << setw(11) << efficiency << "%"
             << setw(8) << (match ? "yes" : "no") << "\n";
    } else {
        cout << setw(10) << "-"
             << setw(12) << "-"
             << setw(8)  << "-" << "\n";
    }
}
