# Parallel Image Convolution

Applies a convolution kernel to a grayscale image and compares three implementations:

- **Sequential**: a single thread, used as the baseline
- **OpenMP**: shared-memory parallelism with 4 threads, tested under 9 scheduling strategies
- **MPI**: distributed-memory parallelism across multiple processes

For each implementation the program reports the average execution time, speedup, and efficiency. It also checks that each parallel output is identical to the sequential one and saves every output image.

## How It Works

**Sequential / OpenMP**
The image is copied into a zero-padded buffer so the kernel can run over the borders without bounds checks. Each output pixel is the weighted sum of its neighbourhood, clamped to the range 0–255. The OpenMP version runs the same function with `#pragma omp parallel for collapse(2) schedule(runtime)`, which lets the schedule be changed at runtime with `omp_set_schedule`.

Schedules tested:

| Type    | Chunk sizes          |
|---------|----------------------|
| static  | default, 4, 16       |
| dynamic | 1, 4, 16             |
| guided  | 1, 4, 16             |

**MPI**
Process 0 loads the image and kernel, then broadcasts both to every process. The image's pixels are split evenly between the processes, and each process filters its own range, padding with zeros at the image borders. Process 0 collects the results with `MPI_Gatherv`. The time recorded for each run is that of the slowest process.

## Requirements

- A C++17 compiler (g++ 11+ recommended)
- OpenMP
- An MPI implementation (Open MPI or MPICH)
- OpenCV 4

On Ubuntu / Debian:

```bash
sudo apt install build-essential libopencv-dev openmpi-bin libopenmpi-dev
```

## Build

```bash
mpicxx -std=c++17 -fopenmp main.cpp -o main `pkg-config --cflags --libs opencv4`
```

## Run

```bash
mpirun -np 4 ./main [image] [kernel.txt]
```

Both arguments are optional and can be given in any order. An argument ending in `.txt` is read as the kernel file; any other argument is read as the image.

| Command                                     | Image              | Kernel             |
|---------------------------------------------|--------------------|--------------------|
| `mpirun -np 4 ./main`                       | `dataset/lena.png` | Default Laplacian  |
| `mpirun -np 4 ./main kernel.txt`            | `dataset/lena.png` | From file          |
| `mpirun -np 4 ./main photo.jpg`             | `photo.jpg`        | Default Laplacian  |
| `mpirun -np 4 ./main photo.jpg kernel.txt`  | `photo.jpg`        | From file          |

Images in colour are converted to grayscale when they are loaded. You can keep your own test images in `dataset/` and pass them in, for example `./main dataset/peppers.png`.

## Kernel File Format

The first line is the kernel size, which must be odd. The rows of coefficients follow, separated by spaces.

```
3
-1 -1 -1
-1  9 -1
-1 -1 -1
```

If no kernel file is given, the default is the Laplacian edge-detection kernel:

```
3
 0 -1  0
-1  4 -1
 0 -1  0
```

More examples:

```
5             (box blur, 5x5)
1 1 1 1 1
1 1 1 1 1
1 1 1 1 1
1 1 1 1 1
1 1 1 1 1
```

```
3             (emboss)
-2 -1 0
-1  1 1
 0  1 2
```

## Output

The program prints a results table to the console:

```
Image: dataset/lena.png (512x512) | Kernel: 3x3 | Runs averaged: 100

Method      Schedule     Workers   Time (ms)   Speedup  Efficiency   Match
--------------------------------------------------------------------------
Sequential  -                  1       9.262      1.00      100.0%     yes
OpenMP      static             4       2.955      3.13       78.4%     yes
...
MPI         -                  4       3.304      2.80       70.1%     yes
```

The images are written to an `output/` folder, which the program creates if it doesn't exist:

```
output/
├── sequential.png
├── openmp_static.png
├── openmp_static_4.png
├── ...
├── openmp_guided_16.png
└── mpi.png
```

### Metrics

- **Time:** the average over 100 runs, in milliseconds
- **Speedup:** sequential time ÷ parallel time
- **Efficiency:** speedup ÷ number of workers (threads or processes) × 100%
- **Match:** whether the output is identical, pixel for pixel, to the sequential result

## Sample Results

These results are from a 512×512 image with a 3×3 Laplacian kernel, using 4 threads and 4 processes:

| Method     | Schedule   | Time (ms) | Speedup | Efficiency |
|------------|------------|-----------|---------|------------|
| Sequential | -          | 9.262     | 1.00    | 100.0%     |
| OpenMP     | static     | 2.955     | 3.13    | 78.4%      |
| OpenMP     | static_4   | 3.573     | 2.59    | 64.8%      |
| OpenMP     | static_16  | 3.627     | 2.55    | 63.9%      |
| OpenMP     | dynamic_1  | 7.870     | 1.18    | 29.4%      |
| OpenMP     | dynamic_4  | 5.875     | 1.58    | 39.4%      |
| OpenMP     | dynamic_16 | 4.099     | 2.26    | 56.5%      |
| OpenMP     | guided_1   | 3.059     | 3.03    | 75.7%      |
| OpenMP     | guided_4   | 3.195     | 2.90    | 72.5%      |
| OpenMP     | guided_16  | 3.357     | 2.76    | 69.0%      |
| MPI        | -          | 3.304     | 2.80    | 70.1%      |

Every pixel costs the same amount of work, so the load is already balanced. As a result, `static` scheduling performs best. `dynamic` with small chunks performs worst, because the threads spend most of their time requesting new iterations rather than computing. `guided` comes close to `static` because its chunks start large. MPI is slightly slower than OpenMP because it has to gather the results from every process.

Your timings will differ depending on your hardware.

## Configuration

These constants are defined at the top of `main.cpp`:

| Constant      | Default | Description                         |
|---------------|---------|-------------------------------------|
| `NUM_THREADS` | 4       | OpenMP thread count                 |
| `REPETITIONS` | 100     | Runs averaged for each measurement  |

The number of MPI processes is set with `-np` when you launch the program.

## Project Structure

```
.
├── main.cpp       # Source code
├── kernel.txt     # Example kernel (sharpen)
├── dataset/
│   └── lena.png   # Default input image
├── output/        # Generated images (created at runtime)
└── README.md
```