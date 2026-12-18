#ifndef IMAGE_UTILS_H
#define IMAGE_UTILS_H

#include <algorithm>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace img_utils {

/// Clamp a signed integer pixel value to [0, 255] and return as unsigned char.
inline unsigned char clampToUchar(int value) {
    return static_cast<unsigned char>(std::max(0, std::min(255, value)));
}

/// Load an image from disk as a single-channel 8-bit grayscale cv::Mat.
bool loadGrayscaleImage(const std::string& path, cv::Mat& img);

/// Return the default 3x3 Laplacian high-pass kernel.
std::vector<std::vector<int>> defaultLaplacianKernel();

/// Load an odd-sized square kernel matrix from a text file.
bool loadKernelFromFile(const std::string& path,
                        std::vector<std::vector<int>>& kernel,
                        int& kernelSize);

/// Copy a grayscale image into a flat zero-padded buffer of size (h + 2*r) x (w + 2*r).
std::vector<int> buildZeroPaddedBuffer(const cv::Mat& image,
                                       int radius,
                                       int& paddedWidth);

/// Return true if two single-channel images have identical dimensions and pixel values.
bool sameImage(const cv::Mat& a, const cv::Mat& b);

/// Collect sorted paths of all supported image files inside `dirPath`.
std::vector<std::string> collectDatasetImages(const std::string& dirPath);

/// Compute the sum of all kernel weights.
int computeKernelSum(const std::vector<std::vector<int>>& kernel);

}  // namespace img_utils

#endif  // IMAGE_UTILS_H
