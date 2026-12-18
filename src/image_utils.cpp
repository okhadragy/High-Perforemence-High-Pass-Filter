#include "image_utils.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace std;
using namespace cv;

namespace img_utils {

bool loadGrayscaleImage(const string& path, Mat& img) {
    img = imread(path, IMREAD_GRAYSCALE);
    if (img.empty()) {
        cerr << "Error: could not load " << path << "\n";
        return false;
    }
    return true;
}

vector<vector<int>> defaultLaplacianKernel() {
    return {
        { 0, -1,  0},
        {-1,  4, -1},
        { 0, -1,  0}
    };
}

bool loadKernelFromFile(const string& path,
                        vector<vector<int>>& kernel,
                        int& kernelSize) {
    ifstream in(path);
    if (!(in >> kernelSize) || kernelSize <= 0 || kernelSize % 2 == 0) {
        cerr << "Error: invalid kernel file " << path << "\n";
        return false;
    }

    kernel.assign(kernelSize, vector<int>(kernelSize));
    for (auto& row : kernel) {
        for (int& k : row) {
            if (!(in >> k)) {
                cerr << "Error: invalid kernel file " << path << "\n";
                return false;
            }
        }
    }
    return true;
}

vector<int> buildZeroPaddedBuffer(const Mat& image,
                                  int radius,
                                  int& paddedWidth) {
    int height = image.rows;
    int width = image.cols;
    int paddedHeight = height + 2 * radius;
    paddedWidth = width + 2 * radius;

    vector<int> paddedImage(paddedHeight * paddedWidth, 0);
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            paddedImage[(i + radius) * paddedWidth + (j + radius)] =
                image.at<uchar>(i, j);
        }
    }
    return paddedImage;
}

bool sameImage(const Mat& a, const Mat& b) {
    return countNonZero(a != b) == 0;
}

vector<string> collectDatasetImages(const string& dirPath) {
    namespace fs = std::filesystem;
    vector<string> paths;

    if (!fs::exists(dirPath) || !fs::is_directory(dirPath)) {
        cerr << "Error: dataset directory not found: " << dirPath << "\n";
        return paths;
    }

    auto isImageExt = [](string ext) {
        transform(ext.begin(), ext.end(), ext.begin(),
                  [](unsigned char c) { return static_cast<char>(tolower(c)); });
        return ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
               ext == ".bmp" || ext == ".tif" || ext == ".tiff" ||
               ext == ".webp";
    };

    for (const auto& entry : fs::directory_iterator(dirPath)) {
        if (entry.is_regular_file() && isImageExt(entry.path().extension().string())) {
            paths.push_back(entry.path().string());
        }
    }

    sort(paths.begin(), paths.end());
    return paths;
}

int computeKernelSum(const vector<vector<int>>& kernel) {
    int total = 0;
    for (const auto& row : kernel) {
        for (int val : row) {
            total += val;
        }
    }
    return total;
}

}  // namespace img_utils
