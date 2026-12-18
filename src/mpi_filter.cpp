#include "mpi_filter.h"
#include "benchmark.h"
#include "image_utils.h"

#include <algorithm>
#include <mpi.h>

using namespace std;
using namespace cv;

void broadcastMetadataMPI(int rank,
                          vector<vector<int>>& kernel,
                          int& kernelSize,
                          int& height,
                          int& width,
                          int& offset) {
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&kernelSize, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&offset, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank != 0 && static_cast<int>(kernel.size()) != kernelSize) {
        kernel.assign(kernelSize, vector<int>(kernelSize));
    }

    for (int i = 0; i < kernelSize; i++) {
        MPI_Bcast(kernel[i].data(), kernelSize, MPI_INT, 0, MPI_COMM_WORLD);
    }
}

void applyFilterMPI(const Mat& fullImage,
                    Mat& output,
                    int height,
                    int width,
                    const vector<vector<int>>& kernel,
                    int kernelSize,
                    int offset,
                    int rank,
                    int numProcesses) {
    const int radius = kernelSize / 2;
    const int baseRows = height / numProcesses;
    const int remainder = height % numProcesses;

    // Build scatter (overlapping with halo rows) and gather (owned rows only) tables
    vector<int> sendCounts(numProcesses, 0);
    vector<int> sendDispls(numProcesses, 0);
    vector<int> gatherCounts(numProcesses, 0);
    vector<int> gatherDispls(numProcesses, 0);

    for (int p = 0; p < numProcesses; p++) {
        int pLocalRows = baseRows + (p < remainder ? 1 : 0);
        int pStartRow = p * baseRows + min(p, remainder);
        int pEndRow = pStartRow + pLocalRows;

        if (pLocalRows > 0) {
            int pRecvStart = max(0, pStartRow - radius);
            int pRecvEnd = min(height, pEndRow + radius);
            sendCounts[p] = (pRecvEnd - pRecvStart) * width;
            sendDispls[p] = pRecvStart * width;
        }

        gatherCounts[p] = pLocalRows * width;
        gatherDispls[p] = pStartRow * width;
    }

    // Current rank's owned rows and halo bounds
    const int localRows = baseRows + (rank < remainder ? 1 : 0);
    const int startRow = rank * baseRows + min(rank, remainder);
    const int endRow = startRow + localRows;

    const int recvStartRow = (localRows > 0) ? max(0, startRow - radius) : 0;
    const int recvEndRow = (localRows > 0) ? min(height, endRow + radius) : 0;
    const int recvRows = recvEndRow - recvStartRow;
    const int topHalo = (localRows > 0) ? (startRow - recvStartRow) : 0;

    vector<unsigned char> localInput(recvRows * width);
    vector<unsigned char> localOutput(localRows * width);

    // 1. Distribute each rank's row strip + top/bottom halo rows from Rank 0
    MPI_Scatterv(
        rank == 0 ? fullImage.data : nullptr,
        sendCounts.data(),
        sendDispls.data(),
        MPI_UNSIGNED_CHAR,
        localInput.data(),
        recvRows * width,
        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD
    );

    // 2. Compute 2D convolution on owned rows using zero padding at image borders
    for (int li = 0; li < localRows; li++) {
        int localCenterRow = topHalo + li;

        for (int j = 0; j < width; j++) {
            int sum = 0;

            for (int u = -radius; u <= radius; u++) {
                int nr = localCenterRow + u;
                if (nr < 0 || nr >= recvRows) {
                    continue;
                }

                const unsigned char* rowPtr = &localInput[nr * width];
                for (int v = -radius; v <= radius; v++) {
                    int nc = j + v;
                    if (nc >= 0 && nc < width) {
                        sum += rowPtr[nc] * kernel[u + radius][v + radius];
                    }
                }
            }

            localOutput[li * width + j] = img_utils::clampToUchar(sum + offset);
        }
    }

    // 3. Gather owned output strips back onto Rank 0
    MPI_Gatherv(
        localOutput.data(),
        localRows * width,
        MPI_UNSIGNED_CHAR,
        rank == 0 ? output.data : nullptr,
        gatherCounts.data(),
        gatherDispls.data(),
        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD
    );
}

MPIResult runMPIModule(const Mat& fullImage,
                       const vector<vector<int>>& inputKernel,
                       int inputKernelSize,
                       int inputOffset,
                       int rank,
                       int numProcesses,
                       int repetitions) {
    MPIResult result;
    result.numProcesses = numProcesses;

    int height = (rank == 0) ? fullImage.rows : 0;
    int width = (rank == 0) ? fullImage.cols : 0;
    int kernelSize = (rank == 0) ? inputKernelSize : 0;
    int offset = (rank == 0) ? inputOffset : 0;
    vector<vector<int>> kernel = (rank == 0) ? inputKernel : vector<vector<int>>{};

    if (rank == 0) {
        result.output = Mat(height, width, CV_8UC1);
    }

    // Time starts at the very beginning of the MPI module:
    // metadata/kernel broadcast -> overlapping strip scatter -> local filter -> gather
    result.timing = benchmarkMPI([&]() {
        broadcastMetadataMPI(rank, kernel, kernelSize, height, width, offset);
        applyFilterMPI(fullImage, result.output, height, width,
                       kernel, kernelSize, offset, rank, numProcesses);
    }, repetitions, "MPI");

    return result;
}
