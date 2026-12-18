#ifndef MPI_FILTER_H
#define MPI_FILTER_H

#include "benchmark.h"
#include <opencv2/opencv.hpp>
#include <vector>

struct MPIResult {
    cv::Mat output;
    TimingStats timing;
    int numProcesses = 1;
};

/// Broadcast image dimensions, kernel, and pixel offset from Rank 0 to all ranks.
/// Image pixels are NOT broadcast; each rank receives only its row strip via MPI_Scatterv.
void broadcastMetadataMPI(int rank,
                          std::vector<std::vector<int>>& kernel,
                          int& kernelSize,
                          int& height,
                          int& width,
                          int& offset);

/// Distribute overlapping row strips (owned rows + halo rows) via MPI_Scatterv,
/// compute 2D convolution locally, and gather results onto Rank 0 via MPI_Gatherv.
void applyFilterMPI(const cv::Mat& fullImage,
                    cv::Mat& output,
                    int height,
                    int width,
                    const std::vector<std::vector<int>>& kernel,
                    int kernelSize,
                    int offset,
                    int rank,
                    int numProcesses);

/// Run the MPI module standalone: starts timing at the beginning of the module
/// (metadata/kernel broadcast + strip scatter + local convolution + gather).
MPIResult runMPIModule(const cv::Mat& fullImage,
                       const std::vector<std::vector<int>>& inputKernel,
                       int inputKernelSize,
                       int inputOffset,
                       int rank,
                       int numProcesses,
                       int repetitions);

#endif  // MPI_FILTER_H
