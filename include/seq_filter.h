#ifndef SEQ_FILTER_H
#define SEQ_FILTER_H

#include "benchmark.h"
#include <opencv2/opencv.hpp>
#include <vector>

struct SequentialResult {
    cv::Mat output;
    TimingStats timing;
};

/// Apply 2D convolution sequentially on `image` using zero-padding and write to `output`.
void applyFilterSequential(const cv::Mat& image,
                           cv::Mat& output,
                           const std::vector<std::vector<int>>& kernel,
                           int kernelSize,
                           int offset = 0);

/// Run the Sequential module standalone: allocate output, time execution, and return result.
SequentialResult runSequentialModule(const cv::Mat& image,
                                     const std::vector<std::vector<int>>& kernel,
                                     int kernelSize,
                                     int repetitions,
                                     int offset = 0);

#endif  // SEQ_FILTER_H
