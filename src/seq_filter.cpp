#include "seq_filter.h"
#include "benchmark.h"
#include "image_utils.h"

using namespace std;
using namespace cv;

void applyFilterSequential(const Mat& image,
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

SequentialResult runSequentialModule(const Mat& image,
                                     const vector<vector<int>>& kernel,
                                     int kernelSize,
                                     int repetitions,
                                     int offset) {
    SequentialResult result;
    result.output = Mat(image.rows, image.cols, CV_8UC1);

    result.timing = benchmark([&]() {
        applyFilterSequential(image, result.output, kernel, kernelSize, offset);
    }, repetitions, "Sequential");

    return result;
}
