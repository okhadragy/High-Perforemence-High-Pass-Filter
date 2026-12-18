#ifndef OMP_FILTER_H
#define OMP_FILTER_H

#include "benchmark.h"
#include <omp.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

struct ScheduleConfig {
    std::string name;
    omp_sched_t type;
    int chunk;
};

struct OpenMPScheduleResult {
    std::string scheduleName;
    cv::Mat output;
    TimingStats timing;
};

struct OpenMPResult {
    int numThreads = 1;
    std::vector<OpenMPScheduleResult> schedules;
};

/// Return the list of OpenMP scheduling configurations to benchmark.
const std::vector<ScheduleConfig>& getOpenMPSchedules();

/// Apply 2D convolution in parallel using OpenMP runtime scheduling.
void applyFilterOpenMP(const cv::Mat& image,
                       cv::Mat& output,
                       const std::vector<std::vector<int>>& kernel,
                       int kernelSize,
                       int offset = 0);

/// Run the OpenMP module standalone across all schedules, timing each separately.
OpenMPResult runOpenMPModule(const cv::Mat& image,
                             const std::vector<std::vector<int>>& kernel,
                             int kernelSize,
                             int requestedThreads,
                             int repetitions,
                             int offset = 0);

#endif  // OMP_FILTER_H
