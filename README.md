# Parallel High-Pass Filter (2D Image Convolution)

Applies a high-pass (or custom odd-sized) 2D convolution kernel to a grayscale image using three independent modules:

- **Sequential** (`seq`): single-threaded baseline
- **OpenMP** (`omp`): shared-memory parallelism with dynamic thread count across 9 scheduling strategies
- **MPI** (`mpi`): distributed-memory parallelism using row-strip partitioning with overlapping halo rows (`MPI_Scatterv` + `MPI_Gatherv`)

You can run any single module on its own or run all three back-to-back (`--mode all`) to compare execution time, speedup, efficiency, and pixel-for-pixel accuracy against the sequential baseline.

---

## How It Works

Each implementation lives in its own module and runs independently: when invoked, it receives the input image and kernel, starts its own timer, computes the filtered output, and finishes before the next module starts.

### Sequential (`src/seq_filter.cpp`)
Copies the grayscale image into a zero-padded 1D buffer (`height + 2*radius` × `width + 2*radius`) so the convolution loops run without bounds checks. Each output pixel is the weighted neighborhood sum clamped to `0–255`.

### OpenMP (`src/omp_filter.cpp`)
Uses `#pragma omp parallel for collapse(2) schedule(runtime)` over the 2D pixel grid with a dynamic thread count (CLI `--threads`, `OMP_NUM_THREADS`, or hardware core count via `omp_get_max_threads()`). Benchmarks 9 runtime schedules:

| Type    | Chunk sizes    |
|---------|----------------|
| static  | default, 4, 16 |
| dynamic | 1, 4, 16       |
| guided  | 1, 4, 16       |

### MPI (`src/mpi_filter.cpp`)
Rank 0 loads the image and kernel from disk. When the MPI module starts, its timer (`MPI_Barrier` + `MPI_Wtime` + `MPI_Reduce` with `MPI_MAX`) measures the entire distributed pipeline:
1. Broadcasts image dimensions and kernel (`MPI_Bcast`) — **not** the image pixels.
2. Partitions rows evenly across processes (handling `height % numProcesses != 0`) and distributes each rank's owned strip plus `radius = kernelSize / 2` overlapping top/bottom halo rows via `MPI_Scatterv`.
3. Each rank computes 2D convolution locally on its owned rows using zero padding at image borders.
4. Collects all owned output strips onto Rank 0 via `MPI_Gatherv`.

---

## Requirements

- C++17 compiler (`g++` 11+ recommended)
- OpenMP
- MPI implementation (Open MPI or MPICH)
- OpenCV 4
- `make` and `pkg-config`

On Ubuntu / Debian:

```bash
sudo apt install build-essential libopencv-dev openmpi-bin libopenmpi-dev pkg-config
```

---

## Build

Using the provided `Makefile`:

```bash
make
```

To clean build artifacts:

```bash
make clean
```

Or compile manually:

```bash
mpicxx -std=c++17 -O2 -Wall -Wextra -fopenmp -Iinclude src/*.cpp -o main `pkg-config --cflags --libs opencv4`
```

---

## CLI Arguments & Running Modes

```bash
./main [OPTIONS] [image] [kernel.txt]
```

### Options

| Flag | Long Flag | Default | Description |
|------|-----------|---------|-------------|
| `-m` | `--mode <mode>` | `all` | Processing mode: `seq`, `omp`, `mpi`, or `all` |
| `-t` | `--threads <N>` | `OMP_NUM_THREADS` or CPU cores | Number of OpenMP threads (positive integer) |
| `-r` | `--runs <N>` | `100` | Number of benchmark repetitions averaged per measurement |
| `-k` | `--kernel <default\|file>` | `default` | Use built-in `3×3` Laplacian (`default`) or load a custom odd-sized kernel from a `.txt` file |
| `-p` | `--offset <N>` | `128` (if kernel sum = 0) else `0` | Brightness offset added before clamping to `[0, 255]` (keeps high-pass flat regions mid-gray) |
| `-a` | `--all-images` | off | Run on all images in `dataset/` and report per-image + total time |
| `-d` | `--dataset <dir>` | `dataset` | Run on all images in `<dir>` and report per-image + total time |
| `-o` | `--excel <path>` | `<run_dir>/metrics.xlsx` | Output Excel (`.xlsx`) workbook path (falls back to `<run_dir>/metrics.xlsx` if locked) |
| `-h` | `--help` | — | Print usage help and exit |

### Positional Arguments (Optional, Any Order)

- **`image`**: Path to the input image (default: `dataset/lena.png`). Color images are automatically converted to grayscale on load.
- **`kernel.txt`**: Any argument ending in `.txt` is loaded as an odd-sized kernel file (default: `3×3` Laplacian high-pass kernel).

### Running Modes

> **Note:** `seq` and `omp` do not initialize MPI and should be run directly (`./main`). Use `mpirun -np <P>` for `mpi` and `all` modes.

#### 1. Combined Mode (`all` — default)
Runs Sequential → OpenMP → MPI one after another, compares parallel outputs pixel-for-pixel against Sequential, and prints Speedup and Efficiency:

```bash
mpirun -np 4 ./main
mpirun -np 4 ./main --mode all --threads 4 --kernel Kernel.txt dataset/lena.png
mpirun -np 4 ./main -m all -t 4 -k default -r 50 dataset/lena.png
```

#### 2. Sequential Only (`seq`)
```bash
./main --mode seq
./main -m seq dataset/lena.png Kernel.txt
```

#### 3. OpenMP Only (`omp`)
```bash
./main --mode omp                                   # Uses OMP_NUM_THREADS or CPU cores
./main --mode omp --threads 8 dataset/lena.png      # Explicit 8 threads
OMP_NUM_THREADS=4 ./main -m omp Kernel.txt          # Via environment variable
```

#### 4. MPI Only (`mpi`)
```bash
mpirun -np 4 ./main --mode mpi
mpirun -np 8 ./main -m mpi dataset/lena.png Kernel.txt
```

#### 5. All Images in Dataset (`--all-images` / `--dataset <dir>`)
Runs the chosen mode (`seq`, `omp`, `mpi`, or `all`) across every image in the folder, prints per-image timings followed by a `TOTAL (N images)` summary table, saves outputs into `output/<image_name>/`, and writes both per-image and total rows to the Excel file:

```bash
mpirun -np 4 ./main --all-images
mpirun -np 4 ./main --mode all --threads 4 --dataset dataset Kernel.txt
./main --mode omp --threads 8 --all-images --excel output/omp_dataset.xlsx
```

---

## Kernel File Format

The first line is the odd kernel size `k` (`3`, `5`, `7`, ...), followed by `k × k` integer weights separated by whitespace. Example ([Kernel.txt](Kernel.txt)):

```text
5
0  0 -1  0  0
0 -1 -2 -1  0
-1 -2 16 -2 -1
0 -1 -2 -1  0
0  0 -1  0  0
```

If no `.txt` kernel file is provided, the default `3×3` Laplacian high-pass kernel is used:

```text
3
 0 -1  0
-1  4 -1
 0 -1  0
```

---

## Output & Metrics

The program prints a results table to stdout:

```text
Image: dataset/lena.png (512x512) | Kernel: 3x3 | Mode: all | Runs averaged: 100

Method      Schedule     Workers  Mean (ms)  Median (ms)   Speedup  Efficiency   Match
--------------------------------------------------------------------------------------
Sequential  -                  1      9.350        9.262      1.00      100.0%     yes
OpenMP      static             4      3.010        2.955      3.13       78.4%     yes
...
MPI         -                  4      3.410        3.304      2.80       70.1%     yes
```

- **Mean (ms) & Median (ms):** Average and median wall-clock time across `--runs` timed repetitions (after 1 untimed warmup run)
- **Speedup:** `Sequential Median / Parallel Median` in the console table (Excel exports both `Speedup (Mean)` and `Speedup (Median)`)
- **Efficiency:** `(Speedup / Workers) × 100%` (shown as `-` in standalone `omp`/`mpi` modes)
- **Match:** Whether the output matches Sequential pixel-for-pixel (shown as `-` in standalone `omp`/`mpi` modes)

Every run writes its outputs into a unique timestamped folder inside `output/` (so new runs never overwrite previous runs):

```text
output/
└── run_20261211_222615_all_5x5_t4_p4/
    ├── metrics.xlsx            # Excel workbook with all recorded metrics (or --excel path)
    ├── sequential.png          # Written in seq / all modes (under <image>/ for --all-images)
    ├── openmp_static.png       # Written in omp / all modes
    ├── openmp_static_4.png
    ├── ...
    ├── openmp_guided_16.png
    └── mpi.png                 # Written in mpi / all modes
```

`metrics.xlsx` contains a `Metrics` sheet with columns: `Image`, `Width`, `Height`, `Kernel`, `Runs`, `Method`, `Schedule`, `Workers`, `Mean (ms)`, `Median (ms)`, `Speedup (Mean)`, `Speedup (Median)`, `Efficiency (%)`, and `Match` (generated in pure C++ with no extra Excel libraries required).

---

## Project Structure

```text
.
├── Makefile
├── README.md
├── Kernel.txt               # Example 5x5 high-pass kernel
├── include/
│   ├── benchmark.h          # Timing helpers and table formatting
│   ├── excel_exporter.h     # Dependency-free Excel (.xlsx) metrics writer
│   ├── image_utils.h        # Image/kernel I/O, zero-padding, comparison
│   ├── seq_filter.h         # Sequential module interface
│   ├── omp_filter.h         # OpenMP module interface + ScheduleConfig
│   └── mpi_filter.h         # MPI module interface
├── src/
│   ├── main.cpp             # CLI parser and module dispatcher
│   ├── benchmark.cpp
│   ├── excel_exporter.cpp
│   ├── image_utils.cpp
│   ├── seq_filter.cpp
│   ├── omp_filter.cpp
│   └── mpi_filter.cpp
├── dataset/
│   ├── lena.png             # Default input image
│   └── Albert Einstein.jpg
└── output/                  # Generated per-run outputs & Excel workbooks (created at runtime)
```
