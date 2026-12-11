#include <iostream>
#include <fstream>
#include <filesystem>
#include <vector>
#include <chrono>
#include <iomanip>
#include <string>
#include <algorithm>
#include <functional>
#include <omp.h>
#include <mpi.h>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

const int NUM_THREADS = 4;
const int REPETITIONS = 100;


// ==================== OPENMP SCHEDULES ====================

struct ScheduleConfig {
    string name;
    omp_sched_t type;
    int chunk;
};

vector<ScheduleConfig> schedules = {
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


// ==================== SEQUENTIAL / OPENMP FILTER ====================

void applyFilter(
    const Mat& image,
    Mat& output,
    const vector<vector<int>>& kernel,
    int kernelSize,
    bool useOpenMP = false
) {
    int height = image.rows;
    int width = image.cols;
    int radius = kernelSize / 2;

    int paddedHeight = height + 2 * radius;
    int paddedWidth = width + 2 * radius;

    vector<int> paddedImage(paddedHeight * paddedWidth, 0);

    // Copy image into padded array
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            paddedImage[(i + radius) * paddedWidth + (j + radius)] =
                image.at<uchar>(i, j);
        }
    }

    #pragma omp parallel for collapse(2) schedule(runtime) if(useOpenMP)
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

            output.at<uchar>(i, j) =
                static_cast<uchar>(max(0, min(255, sum)));
        }
    }
}


// ==================== MPI FILTER ====================

void applyFilterMPI(
    const Mat& image,
    Mat& output,
    const vector<vector<int>>& kernel,
    int kernelSize,
    int rank,
    int numProcesses
) {
    int height = image.rows;
    int width = image.cols;
    int totalPixels = height * width;
    int radius = kernelSize / 2;

    // Divide pixels among processes
    int start = rank * totalPixels / numProcesses;
    int end = (rank + 1) * totalPixels / numProcesses;
    int localCount = end - start;

    vector<unsigned char> localOutput(localCount);

    for (int idx = start; idx < end; idx++) {

        int i = idx / width;
        int j = idx % width;
        int sum = 0;

        for (int u = -radius; u <= radius; u++) {
            for (int v = -radius; v <= radius; v++) {

                int x = i + u;
                int y = j + v;

                // Zero padding
                if (x >= 0 && x < height && y >= 0 && y < width) {
                    sum += image.at<uchar>(x, y) *
                           kernel[u + radius][v + radius];
                }
            }
        }

        localOutput[idx - start] =
            static_cast<unsigned char>(max(0, min(255, sum)));
    }

    vector<int> counts(numProcesses);
    vector<int> displacements(numProcesses);

    for (int p = 0; p < numProcesses; p++) {
        int first = p * totalPixels / numProcesses;
        int last = (p + 1) * totalPixels / numProcesses;
        counts[p] = last - first;
        displacements[p] = first;
    }

    // Collect output pixels on process 0
    MPI_Gatherv(
        localOutput.data(), localCount, MPI_UNSIGNED_CHAR,
        rank == 0 ? output.data : nullptr,
        counts.data(), displacements.data(), MPI_UNSIGNED_CHAR,
        0, MPI_COMM_WORLD
    );
}


// ==================== BENCHMARKS ====================

template <typename Function>
double benchmark(Function function, int repetitions = REPETITIONS) {

    double total = 0;

    for (int r = 0; r < repetitions; r++) {
        auto start = chrono::high_resolution_clock::now();
        function();
        auto end = chrono::high_resolution_clock::now();
        total += chrono::duration<double, milli>(end - start).count();
    }

    return total / repetitions;
}

double benchmarkMPI(function<void()> task, int repetitions = REPETITIONS) {

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    double totalTime = 0;

    for (int r = 0; r < repetitions; r++) {

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        task();

        double localTime = MPI_Wtime() - start;
        double maxTime = 0;

        // Time of the slowest process
        MPI_Reduce(&localTime, &maxTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        totalTime += maxTime;
    }

    return (totalTime / repetitions) * 1000.0;
}


// ==================== RESULTS ====================

bool sameImage(const Mat& a, const Mat& b) {
    return countNonZero(a != b) == 0;
}

void printHeader() {
    cout << left  << setw(12) << "Method"
                  << setw(12) << "Schedule"
         << right << setw(8)  << "Workers"
                  << setw(12) << "Time (ms)"
                  << setw(10) << "Speedup"
                  << setw(12) << "Efficiency"
                  << setw(8)  << "Match" << "\n";
    cout << string(74, '-') << "\n";
}

void printRow(const string& method, const string& schedule, int workers,
              double time, double sequentialTime, bool match) {

    double speedup = sequentialTime / time;
    double efficiency = speedup / workers * 100.0;

    cout << left  << setw(12) << method
                  << setw(12) << schedule
         << right << setw(8)  << workers
         << fixed << setprecision(3) << setw(12) << time
                  << setprecision(2) << setw(10) << speedup
                  << setprecision(1) << setw(11) << efficiency << "%"
                  << setw(8) << (match ? "yes" : "no") << "\n";
}


// ==================== MAIN ====================

int main(int argc, char* argv[]) {

    MPI_Init(&argc, &argv);

    int rank, numProcesses;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcesses);

    Mat img;
    vector<vector<int>> kernel;

    int kernelSize = 0;
    int height = 0;
    int width = 0;
    int validInput = 1;

    // Usage: ./main [image] [kernel.txt]  (any order, both optional)
    string imagePath = "dataset/lena.png";
    string kernelPath = "";

    for (int a = 1; a < argc; a++) {
        string arg = argv[a];
        if (arg.size() > 4 && arg.substr(arg.size() - 4) == ".txt")
            kernelPath = arg;
        else
            imagePath = arg;
    }


    // 1. Process 0 loads image and kernel
    if (rank == 0) {

        img = imread(imagePath, IMREAD_GRAYSCALE);

        if (img.empty()) {
            cerr << "Error: could not load " << imagePath << "\n";
            validInput = 0;
        }
        else {
            height = img.rows;
            width = img.cols;

            if (!kernelPath.empty()) {
                ifstream in(kernelPath);

                if (!(in >> kernelSize) || kernelSize <= 0 || kernelSize % 2 == 0) {
                    validInput = 0;
                }
                else {
                    kernel.resize(kernelSize, vector<int>(kernelSize));
                    for (auto& row : kernel)
                        for (int& k : row)
                            if (!(in >> k)) validInput = 0;
                }

                if (!validInput) cerr << "Error: invalid kernel file " << kernelPath << "\n";
            }
            else {
                // Default: Laplacian edge detection
                kernelSize = 3;
                kernel = {
                    { 0, -1,  0},
                    {-1,  4, -1},
                    { 0, -1,  0}
                };
            }
        }
    }


    // 2. Share input with all processes
    MPI_Bcast(&validInput, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (!validInput) {
        MPI_Finalize();
        return 1;
    }

    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&kernelSize, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        img = Mat(height, width, CV_8UC1);
        kernel.resize(kernelSize, vector<int>(kernelSize));
    }

    MPI_Bcast(img.data, height * width, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    for (int i = 0; i < kernelSize; i++) {
        MPI_Bcast(kernel[i].data(), kernelSize, MPI_INT, 0, MPI_COMM_WORLD);
    }


    // 3. Sequential and OpenMP (process 0 only)
    Mat sequentialOut;
    double sequentialTime = 0;

    if (rank == 0) {

        filesystem::create_directories("output");

        cout << "Image: " << imagePath << " (" << width << "x" << height << ")"
             << " | Kernel: " << kernelSize << "x" << kernelSize
             << " | Runs averaged: " << REPETITIONS << "\n\n";

        printHeader();

        sequentialOut = Mat(height, width, CV_8UC1);

        sequentialTime = benchmark([&]() {
            applyFilter(img, sequentialOut, kernel, kernelSize, false);
        });

        imwrite("output/sequential.png", sequentialOut);
        printRow("Sequential", "-", 1, sequentialTime, sequentialTime, true);

        omp_set_num_threads(NUM_THREADS);

        for (const auto& sched : schedules) {

            Mat out(height, width, CV_8UC1);
            omp_set_schedule(sched.type, sched.chunk);

            double time = benchmark([&]() {
                applyFilter(img, out, kernel, kernelSize, true);
            });

            imwrite("output/openmp_" + sched.name + ".png", out);
            printRow("OpenMP", sched.name, NUM_THREADS,
                     time, sequentialTime, sameImage(out, sequentialOut));
        }
    }


    // 4. MPI (all processes)
    Mat mpiOut;
    if (rank == 0) mpiOut = Mat(height, width, CV_8UC1);

    double mpiTime = benchmarkMPI([&]() {
        applyFilterMPI(img, mpiOut, kernel, kernelSize, rank, numProcesses);
    });

    if (rank == 0) {
        imwrite("output/mpi.png", mpiOut);
        printRow("MPI", "-", numProcesses,
                 mpiTime, sequentialTime, sameImage(mpiOut, sequentialOut));

        cout << "\nOutput images saved in output/\n";
    }

    MPI_Finalize();
    return 0;
}