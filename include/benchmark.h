#ifndef BENCHMARK_H
#define BENCHMARK_H

#include <functional>
#include <string>

constexpr int DEFAULT_REPETITIONS = 100;

struct TimingStats {
    double meanMs = 0.0;
    double medianMs = 0.0;
};

/// Run 1 warmup + `repetitions` timed iterations and return mean & median wall-clock time (ms).
TimingStats benchmark(const std::function<void()>& fn,
                      int repetitions = DEFAULT_REPETITIONS,
                      const std::string& label = "");

/// Run 1 warmup + `repetitions` MPI iterations, returning slowest-rank mean & median time (ms).
TimingStats benchmarkMPI(const std::function<void()>& task,
                         int repetitions = DEFAULT_REPETITIONS,
                         const std::string& label = "");

/// Print the results table header.
void printHeader();

/// Print a single result row; when `hasReference` is false, Speedup/Efficiency/Match show "-".
void printRow(const std::string& method,
              const std::string& schedule,
              int workers,
              const TimingStats& timing,
              const TimingStats& sequentialTiming,
              bool match,
              bool hasReference = true);

#endif  // BENCHMARK_H
