#include "omp_filter.h"
#include "benchmark.h"
#include "image_utils.h"

using namespace std;
using namespace cv;

const vector<ScheduleConfig>& getOpenMPSchedules() {
    static const vector<ScheduleConfig> schedules = {
        {"static",     omp_sched_static,  0},
        {"static_4",   omp_sched_static,  4},
        {"static_16",  omp_sched_static, 16},
        {"dynamic_1",  omp_sched_dynamic, 1},
        {"dynamic_4",  omp_sched_dynamic, 4},
        {"dynamic_16", omp_sched_dynamic, 16},
        {"guided_1",   omp_sched_guided,  1},
        {"guided_4",   omp_sched_guided,  4},
        {"guided_16",  omp_sched_guided, 16}
    };
    return schedules;
}

void applyFilterOpenMP(const Mat& image,
                       Mat& output,
                       const vector<vector<int>>& kernel,
                       int kernelSize,
                       int offset) {
    int height = image.rows;
    int width = image.cols;
    int radius = kernelSize / 2;

    int paddedWidth = 0;
    vector<int> paddedImage =
        img_utils::buildZeroPaddedBuffer(image, radius, paddedWidth);

    #pragma omp parallel for collapse(2) schedule(runtime)
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            int sum = 0;

            for (int u = -radius; u <= radius; u++) {
                for (int v = -radius; v <= radius; v++) {
                    sum += paddedImage[
                        (i + radius + u) * paddedWidth + (j + radius + v)
                    ] * kernel[u + radius][v + radius];
                }
            }

            output.at<uchar>(i, j) = img_utils::clampToUchar(sum + offset);
        }
    }
}

OpenMPResult runOpenMPModule(const Mat& image,
                             const vector<vector<int>>& kernel,
                             int kernelSize,
                             int requestedThreads,
                             int repetitions,
                             int offset) {
    OpenMPResult result;
    result.numThreads = (requestedThreads > 0) ? requestedThreads : omp_get_max_threads();
    omp_set_num_threads(result.numThreads);

    const auto& schedules = getOpenMPSchedules();
    for (size_t idx = 0; idx < schedules.size(); idx++) {
        const auto& sched = schedules[idx];
        OpenMPScheduleResult schedRes;
        schedRes.scheduleName = sched.name;
        schedRes.output = Mat(image.rows, image.cols, CV_8UC1);

        omp_set_schedule(sched.type, sched.chunk);

        string label = "OpenMP " + sched.name + " [" +
                       to_string(idx + 1) + "/" + to_string(schedules.size()) + "]";
        schedRes.timing = benchmark([&]() {
            applyFilterOpenMP(image, schedRes.output, kernel, kernelSize, offset);
        }, repetitions, label);

        result.schedules.push_back(std::move(schedRes));
    }

    return result;
}
