#include "benchmark.h"
#include "excel_exporter.h"
#include "image_utils.h"
#include "mpi_filter.h"
#include "omp_filter.h"
#include "seq_filter.h"

#include <chrono>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <mpi.h>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
using namespace cv;

struct ProgramOptions {
    string mode = "all";  // "seq", "omp", "mpi", or "all"
    int numThreads = 0;   // 0 = use OMP_NUM_THREADS or hardware max threads
    int repetitions = DEFAULT_REPETITIONS;
    string imagePath = "dataset/lena.png";
    string kernelPath;
    string excelPath;     // Empty = auto-create <runDir>/metrics.xlsx
    bool hasCustomOffset = false;
    int offset = 0;
    bool runAllImages = false;
    string datasetDir = "dataset";
    bool showHelp = false;
};

static void printUsage(const char* progName) {
    cout << "Usage: " << progName
         << " [OPTIONS] [image] [kernel.txt]\n"
         << "\nOptions:\n"
         << "  -m, --mode <mode>         Processing mode: seq, omp, mpi, or all (default: all)\n"
         << "  -t, --threads <N>         Number of OpenMP threads (default: OMP_NUM_THREADS or CPU cores)\n"
         << "  -r, --runs <N>            Benchmark repetitions to average (default: "
         << DEFAULT_REPETITIONS << ")\n"
         << "  -k, --kernel <default|f>  Use 'default' 3x3 Laplacian or load kernel from file <f> (default: default)\n"
         << "  -p, --offset <N>          Brightness offset before clamping (default: 128 if kernel sums to 0, else 0)\n"
         << "  -a, --all-images          Run on all images in dataset/ and report per-image + total time\n"
         << "  -d, --dataset <dir>       Run on all images in <dir> and report per-image + total time\n"
         << "  -o, --excel <path>        Output Excel (.xlsx) file path (default: <run_dir>/metrics.xlsx)\n"
         << "  -h, --help                Show this help message\n"
         << "\nPositional arguments (optional, any order):\n"
         << "  image                     Path to input image (default: dataset/lena.png)\n"
         << "  kernel.txt                Path to odd-sized kernel file (default: 3x3 Laplacian)\n";
}

static bool parseInt(const string& value, int& out) {
    try {
        size_t idx = 0;
        int parsed = stoi(value, &idx);
        if (idx != value.size()) {
            return false;
        }
        out = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parsePositiveInt(const string& value, int& out) {
    return parseInt(value, out) && out > 0;
}

static bool parseArgs(int argc, char* argv[], ProgramOptions& opts, string& errorMsg) {
    for (int a = 1; a < argc; a++) {
        string arg = argv[a];

        if (arg == "-h" || arg == "--help") {
            opts.showHelp = true;
            return true;
        } else if (arg == "-m" || arg == "--mode") {
            if (a + 1 >= argc) {
                errorMsg = "Missing value for " + arg;
                return false;
            }
            opts.mode = argv[++a];
            if (opts.mode != "seq" && opts.mode != "omp" &&
                opts.mode != "mpi" && opts.mode != "all") {
                errorMsg = "Invalid mode '" + opts.mode +
                           "'. Expected seq, omp, mpi, or all.";
                return false;
            }
        } else if (arg == "-t" || arg == "--threads") {
            if (a + 1 >= argc || !parsePositiveInt(argv[++a], opts.numThreads)) {
                errorMsg = "Invalid positive integer for " + arg;
                return false;
            }
        } else if (arg == "-r" || arg == "--runs") {
            if (a + 1 >= argc || !parsePositiveInt(argv[++a], opts.repetitions)) {
                errorMsg = "Invalid positive integer for " + arg;
                return false;
            }
        } else if (arg == "-k" || arg == "--kernel") {
            if (a + 1 >= argc) {
                errorMsg = "Missing value for " + arg + " (expected 'default' or path to kernel .txt)";
                return false;
            }
            string val = argv[++a];
            if (val == "default") {
                opts.kernelPath.clear();
            } else {
                opts.kernelPath = val;
            }
        } else if (arg == "-p" || arg == "--offset") {
            if (a + 1 >= argc || !parseInt(argv[++a], opts.offset)) {
                errorMsg = "Invalid integer for " + arg;
                return false;
            }
            opts.hasCustomOffset = true;
        } else if (arg == "-a" || arg == "--all-images") {
            opts.runAllImages = true;
        } else if (arg == "-d" || arg == "--dataset") {
            if (a + 1 >= argc) {
                errorMsg = "Missing directory path for " + arg;
                return false;
            }
            opts.runAllImages = true;
            opts.datasetDir = argv[++a];
        } else if (arg == "-o" || arg == "--excel") {
            if (a + 1 >= argc) {
                errorMsg = "Missing value for " + arg;
                return false;
            }
            opts.excelPath = argv[++a];
        } else if (!arg.empty() && arg[0] == '-') {
            errorMsg = "Unknown option: " + arg;
            return false;
        } else if (arg.size() > 4 && arg.substr(arg.size() - 4) == ".txt") {
            opts.kernelPath = arg;
        } else {
            opts.imagePath = arg;
        }
    }
    return true;
}

static string currentTimestamp() {
    auto now = chrono::system_clock::now();
    time_t t = chrono::system_clock::to_time_t(now);
    tm tmBuf{};
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    ostringstream oss;
    oss << put_time(&tmBuf, "%Y%m%d_%H%M%S");
    return oss.str();
}

static filesystem::path createUniqueRunDir(const ProgramOptions& opts,
                                           const string& kernelLabel,
                                           int numProcesses) {
    string baseName = "run_" + currentTimestamp() + "_" + opts.mode + "_" + kernelLabel;
    if (opts.mode == "omp" || opts.mode == "all") {
        int threads = (opts.numThreads > 0) ? opts.numThreads : omp_get_max_threads();
        baseName += "_t" + to_string(threads);
    }
    if (opts.mode == "mpi" || opts.mode == "all") {
        baseName += "_p" + to_string(numProcesses);
    }

    filesystem::path root = "output";
    filesystem::path candidate = root / baseName;
    int suffix = 1;
    while (filesystem::exists(candidate)) {
        candidate = root / (baseName + "_" + to_string(suffix++));
    }
    filesystem::create_directories(candidate);
    return candidate;
}

static bool loadKernelInput(const ProgramOptions& opts,
                            vector<vector<int>>& kernel,
                            int& kernelSize) {
    if (!opts.kernelPath.empty()) {
        return img_utils::loadKernelFromFile(opts.kernelPath, kernel, kernelSize);
    }

    kernelSize = 3;
    kernel = img_utils::defaultLaplacianKernel();
    return true;
}

int main(int argc, char* argv[]) {
    ProgramOptions opts;
    string errorMsg;

    if (!parseArgs(argc, argv, opts, errorMsg)) {
        cerr << "Error: " << errorMsg << "\n";
        printUsage(argv[0]);
        return 1;
    }

    if (opts.showHelp) {
        printUsage(argv[0]);
        return 0;
    }

    const bool runSeq = (opts.mode == "seq" || opts.mode == "all");
    const bool runOmp = (opts.mode == "omp" || opts.mode == "all");
    const bool runMpi = (opts.mode == "mpi" || opts.mode == "all");

    int rank = 0;
    int numProcesses = 1;

    if (runMpi) {
        MPI_Init(&argc, &argv);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &numProcesses);
    }

    // Load kernel and collect image list on Rank 0 only
    vector<vector<int>> kernel;
    int kernelSize = 0;
    int validSetup = 1;
    vector<string> imagePaths;
    int imageCount = 0;

    if (rank == 0) {
        if (!loadKernelInput(opts, kernel, kernelSize)) {
            validSetup = 0;
        } else if (opts.runAllImages) {
            imagePaths = img_utils::collectDatasetImages(opts.datasetDir);
            if (imagePaths.empty()) {
                cerr << "Error: no supported images found in " << opts.datasetDir << "\n";
                validSetup = 0;
            }
        } else {
            imagePaths.push_back(opts.imagePath);
        }
        imageCount = static_cast<int>(imagePaths.size());
    }

    if (runMpi) {
        MPI_Bcast(&validSetup, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!validSetup) {
            MPI_Finalize();
            return 1;
        }
        MPI_Bcast(&imageCount, 1, MPI_INT, 0, MPI_COMM_WORLD);
    } else if (!validSetup) {
        return 1;
    }

    const string kernelLabel = to_string(kernelSize) + "x" + to_string(kernelSize);
    const int pixelOffset = (rank == 0)
                                ? (opts.hasCustomOffset
                                       ? opts.offset
                                       : (img_utils::computeKernelSum(kernel) == 0 ? 128 : 0))
                                : 0;
    vector<MetricRow> metrics;
    filesystem::path runDir;
    if (rank == 0) {
        runDir = createUniqueRunDir(opts, kernelLabel, numProcesses);
    }

    // Accumulators for dataset totals across all processed images
    int processedImages = 0;
    TimingStats totalSeqTiming;
    int ompActiveThreads = 1;
    map<string, TimingStats> totalOmpTiming;
    map<string, bool> allOmpMatch;
    TimingStats totalMpiTiming;
    bool allMpiMatch = true;

    if (rank == 0 && runOmp) {
        for (const auto& sched : getOpenMPSchedules()) {
            totalOmpTiming[sched.name] = TimingStats{};
            allOmpMatch[sched.name] = true;
        }
    }

    auto recordAndPrint = [&](const string& label,
                              int width,
                              int height,
                              const string& method,
                              const string& schedule,
                              int workers,
                              const TimingStats& timing,
                              const TimingStats& refSeqTiming,
                              bool match,
                              bool refAvailable) {
        printRow(method, schedule, workers, timing, refSeqTiming, match, refAvailable);

        MetricRow row;
        row.imagePath = label;
        row.width = width;
        row.height = height;
        row.kernelLabel = kernelLabel;
        row.runs = opts.repetitions;
        row.method = method;
        row.schedule = schedule;
        row.workers = workers;
        row.meanMs = timing.meanMs;
        row.medianMs = timing.medianMs;
        row.hasReference = refAvailable;
        row.match = match;
        if (refAvailable) {
            row.speedupMean = refSeqTiming.meanMs / timing.meanMs;
            row.speedupMedian = refSeqTiming.medianMs / timing.medianMs;
            row.efficiencyPct = (row.speedupMedian / workers) * 100.0;
        }
        metrics.push_back(std::move(row));
    };

    for (int idx = 0; idx < imageCount; idx++) {
        Mat img;
        int validImage = 1;
        string currentPath;
        filesystem::path outDir = runDir;

        if (rank == 0) {
            currentPath = imagePaths[idx];
            if (!img_utils::loadGrayscaleImage(currentPath, img)) {
                validImage = 0;
            } else {
                if (opts.runAllImages) {
                    outDir = runDir / filesystem::path(currentPath).stem();
                }
                filesystem::create_directories(outDir);

                if (idx > 0) cout << "\n";
                cout << "Image";
                if (opts.runAllImages) {
                    cout << " [" << (idx + 1) << "/" << imageCount << "]";
                }
                cout << ": " << currentPath << " (" << img.cols << "x" << img.rows << ")"
                     << " | Kernel: " << kernelLabel
                     << " | Mode: " << opts.mode
                     << " | Runs averaged: " << opts.repetitions << "\n\n";

                printHeader();
            }
        }

        if (runMpi) {
            MPI_Bcast(&validImage, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }

        if (!validImage) {
            if (!opts.runAllImages) {
                if (runMpi) MPI_Finalize();
                return 1;
            }
            continue;
        }

        Mat sequentialOut;
        TimingStats sequentialTiming;
        bool hasReference = false;

        // 1. Sequential module (receives data, times itself, finishes)
        if (runSeq && rank == 0) {
            SequentialResult seqRes =
                runSequentialModule(img, kernel, kernelSize, opts.repetitions, pixelOffset);

            sequentialOut = std::move(seqRes.output);
            sequentialTiming = seqRes.timing;
            hasReference = true;
            totalSeqTiming.meanMs += sequentialTiming.meanMs;
            totalSeqTiming.medianMs += sequentialTiming.medianMs;

            imwrite((outDir / "sequential.png").string(), sequentialOut);
            recordAndPrint(currentPath, img.cols, img.rows,
                           "Sequential", "-", 1,
                           sequentialTiming, sequentialTiming, true, true);
        }

        // 2. OpenMP module (receives data, times each schedule, finishes)
        if (runOmp && rank == 0) {
            OpenMPResult ompRes =
                runOpenMPModule(img, kernel, kernelSize, opts.numThreads, opts.repetitions, pixelOffset);
            ompActiveThreads = ompRes.numThreads;

            for (const auto& sched : ompRes.schedules) {
                imwrite((outDir / ("openmp_" + sched.scheduleName + ".png")).string(),
                        sched.output);
                bool match = hasReference ? img_utils::sameImage(sched.output, sequentialOut) : false;

                totalOmpTiming[sched.scheduleName].meanMs += sched.timing.meanMs;
                totalOmpTiming[sched.scheduleName].medianMs += sched.timing.medianMs;
                allOmpMatch[sched.scheduleName] = allOmpMatch[sched.scheduleName] && match;

                recordAndPrint(currentPath, img.cols, img.rows,
                               "OpenMP", sched.scheduleName, ompRes.numThreads,
                               sched.timing, sequentialTiming, match, hasReference);
            }
        }

        // 3. MPI module (receives data only when called, broadcasts metadata/kernel,
        //    scatters strips with halos, computes, gathers, times the whole module, finishes)
        if (runMpi) {
            MPIResult mpiRes =
                runMPIModule(img, kernel, kernelSize, pixelOffset, rank, numProcesses, opts.repetitions);

            if (rank == 0) {
                imwrite((outDir / "mpi.png").string(), mpiRes.output);
                bool match = hasReference ? img_utils::sameImage(mpiRes.output, sequentialOut) : false;

                totalMpiTiming.meanMs += mpiRes.timing.meanMs;
                totalMpiTiming.medianMs += mpiRes.timing.medianMs;
                allMpiMatch = allMpiMatch && match;

                recordAndPrint(currentPath, img.cols, img.rows,
                               "MPI", "-", mpiRes.numProcesses,
                               mpiRes.timing, sequentialTiming, match, hasReference);
            }
        }

        if (rank == 0) {
            processedImages++;
        }
    }

    // Print and record total timing across all dataset images
    if (rank == 0 && opts.runAllImages && processedImages > 0) {
        const string totalLabel = "TOTAL (" + to_string(processedImages) + " images)";
        const bool hasTotalRef = runSeq;

        cout << "\n=== " << totalLabel << " ===\n\n";
        printHeader();

        if (runSeq) {
            recordAndPrint(totalLabel, 0, 0,
                           "Sequential", "-", 1,
                           totalSeqTiming, totalSeqTiming, true, true);
        }

        if (runOmp) {
            for (const auto& sched : getOpenMPSchedules()) {
                recordAndPrint(totalLabel, 0, 0,
                               "OpenMP", sched.name, ompActiveThreads,
                               totalOmpTiming[sched.name], totalSeqTiming,
                               allOmpMatch[sched.name], hasTotalRef);
            }
        }

        if (runMpi) {
            recordAndPrint(totalLabel, 0, 0,
                           "MPI", "-", numProcesses,
                           totalMpiTiming, totalSeqTiming,
                           allMpiMatch, hasTotalRef);
        }
    }

    if (rank == 0 && !metrics.empty()) {
        string targetExcel = opts.excelPath.empty()
                                 ? (runDir / "metrics.xlsx").string()
                                 : opts.excelPath;

        filesystem::path excelOutPath(targetExcel);
        if (excelOutPath.has_parent_path()) {
            filesystem::create_directories(excelOutPath.parent_path());
        }

        if (exportMetricsToXlsx(targetExcel, metrics)) {
            cout << "\nMetrics exported to " << targetExcel << "\n";
        } else {
            string fallbackExcel = (runDir / "metrics.xlsx").string();
            if (targetExcel != fallbackExcel && exportMetricsToXlsx(fallbackExcel, metrics)) {
                cout << "\nWarning: could not write " << targetExcel
                     << " (is it open in Excel?). Saved metrics to " << fallbackExcel << " instead.\n";
            }
        }
        cout << "Output images saved in " << runDir.string() << "/\n";
    }

    if (runMpi) {
        MPI_Finalize();
    }
    return 0;
}
