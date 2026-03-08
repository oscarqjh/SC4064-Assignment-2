# SC4064 Assignment 2: HPC problem and CUDA libraries

This repository contains a GPU-based solver for the 2D wave equation using CUDA. It implements custom CUDA stencil kernels (global memory and shared memory tiled versions) and a cuSPARSE library-based solver, with visualization, per-step timing, and a bandwidth scaling study.

## Project Structure

```
.
├── src/
│   ├── wave2d.cu          # CUDA solver (Parts A & B, timing, scaling study)
│   ├── blocksize_sweep.cu # Block size experiment (Section 3.10)
│   └── visualize.py       # Python visualization & plotting script
├── output/                 # Runtime output (snapshots, timing CSVs, scaling CSV)
├── plots/                  # Generated plots and animation
├── report.md              # Analysis report (Sections 3.3–3.10)
├── Makefile               # Build system (targets H100, sm_90, links cuSPARSE)
├── environment.yaml       # Conda environment specification
└── README.md
```

---

## System Requirements

The code was developed and tested on the following system:

| Component        | Specification                          |
|------------------|----------------------------------------|
| OS               | Ubuntu 24.04.3 LTS                     |
| Kernel           | 5.14.0-284.25.1.el9_2.x86_64           |
| Architecture     | x86_64                                 |
| GPU              | NVIDIA H100 80GB HBM3                  |
| NVIDIA Driver    | 550.90.07                              |
| CUDA Version     | 13.1                                   |

---

## Environment Setup

### Prerequisites

- [Conda](https://docs.conda.io/en/latest/miniconda.html) (Miniconda or Anaconda)
- NVIDIA GPU with appropriate drivers installed

### Setup with the Provided Environment File

Clone the repository and create the environment from the provided `environment.yaml`:

```bash
# Create the conda environment from the YAML file
conda env create -f environment.yaml

# Activate the environment
conda activate cuda_build
```

### Configure Environment Variables

After activating the environment, set the required environment variables:

```bash
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
```

### Verify Installation

Confirm that the CUDA compiler and C++ compiler are correctly installed:

```bash
nvcc --version
x86_64-conda-linux-gnu-g++ --version
```

---

## Building

```bash
make          # Build the wave2d solver
make clean    # Remove binaries and output files
```

---

## Running

```bash
# Run on a specific GPU (recommended to avoid contention)
CUDA_VISIBLE_DEVICES=2 ./wave2d

# Then generate visualization plots
python3 src/visualize.py
```

The solver runs the following stages in sequence:

1. **Part A & B benchmarks** — A1 global memory, A2 shared memory, and B cuSPARSE on the baseline 101x101 grid
2. **Snapshot & per-step timing** — Saves 21 snapshots (every 10 steps) and per-step kernel timing CSVs
3. **cuSPARSE timing breakdown** — Per-step SpMV vs update kernel time
4. **Scaling study** — Runs all three kernels across domain sizes L = 1, 2, 4, 8

---

## Implementation Details

### Part A1 — Global Memory Kernel

Direct implementation of the 5-point finite difference stencil using global memory only. Each thread computes one interior grid point.

### Part A2 — Shared Memory Tiled Kernel

Optimized version using shared memory tiling with halo loading:
- 16x16 interior tile loaded into an 18x18 shared memory array (1-cell halo)
- Boundary threads load halo cells (edges and corners)
- `__syncthreads()` barrier before stencil computation

### Block Size Choice (16x16 = 256 threads)

- Multiple of warp size (32) for full utilization
- Shared memory per block: 18 x 18 x 8 = 2592 bytes (well within the 49KB limit)
- Allows high occupancy with many concurrent blocks per SM

### Part B — cuSPARSE Library Implementation

Reformulates the time update as a sparse matrix-vector operation:

```
u^{n+1} = 2 u^n - u^{n-1} + λ² L u^n
```

where L is the discrete Laplacian matrix stored in CSR format.

- **Laplacian construction**: Built on host as CSR. Interior rows have 5 entries: center (-4) and 4 neighbors (+1). Boundary rows are empty (Dirichlet BC u=0).
- **SpMV**: `cusparseSpMV` computes `λ² * L * u_curr` in a single call.
- **Update kernel**: A simple CUDA kernel combines: `u_next = 2*u_curr - u_prev + L*u_curr`.

### Section 3.3 — Visualization

The Python script `src/visualize.py` generates:
- **2D heatmaps** at t = 0, 0.25, 0.5, 0.75, 1.0s (individual + combined multi-panel)
- **3D surface plots** at the same timesteps
- **Animated GIF** (`wave_animation.gif`) showing heatmap + cross-section evolution
- **Error comparison** plot: numerical vs analytical vs pointwise error at t = 1.0s

### Section 3.4 — Timing

- **Per-step kernel time** measured with CUDA events for both stencil and cuSPARSE
- **cuSPARSE breakdown**: SpMV time vs update kernel time (SpMV accounts for ~73% of each step)
- **CSV outputs**: `timing_per_step.csv`, `timing_summary.csv`, `timing_cusparse_per_step.csv`
- **Timing plots**: per-step traces, cumulative time, and comparison bar charts

### Section 3.5 — Effective Memory Bandwidth

Bandwidth formula per the assignment specification:

```
5-point stencil: 5 reads + 1 write = 6 memory operations
In double precision: 6 × 8 = 48 bytes per grid point update
Effective BW = (48 × interior_points × nsteps) / kernel_time
```

### Sections 3.6–3.7 — Baseline & Scaling Strategy

- **Baseline**: Fixed dx = dy = 0.01, dt = 0.005, lambda = 0.5 (CFL constant)
- **Scaling**: Enlarge the physical domain L = 1, 2, 4, 8 while keeping grid spacing fixed
- Grid sizes scale as N = L/dx + 1: 101, 201, 401, 801 per dimension

### Sections 3.8–3.9 — Experimental Results

All experiments run on an isolated GPU (CUDA_VISIBLE_DEVICES=2, 0% utilization):

| Domain | Grid | Interior Pts | A1 Global BW | A2 Shared BW | cuSPARSE BW |
|--------|------|-------------|-------------|-------------|-------------|
| L=1 | 101x101 | 9,801 | 200 GB/s | 153 GB/s | 37 GB/s |
| L=2 | 201x201 | 39,601 | 844 GB/s | 587 GB/s | 140 GB/s |
| L=4 | 401x401 | 159,201 | 2,861 GB/s | 2,065 GB/s | 465 GB/s |
| L=8 | 801x801 | 638,401 | 6,027 GB/s | 4,181 GB/s | 764 GB/s |

Key observations:
- Numerical accuracy remains constant (Linf = 1.06e-02) since dx is fixed — this is a performance study, not a resolution study
- CFL number unchanged throughout (lambda = 0.5)
- Bandwidth exceeding H100's 3,350 GB/s HBM peak at larger sizes confirms L1/L2 cache serving many stencil reads (high spatial locality)
- cuSPARSE scales well but cannot exploit cache as efficiently due to indirect addressing overhead

### Section 3.10 — Analysis

#### 1. How does runtime scale with total grid points?

Runtime scales **sub-linearly** with problem size for the stencil kernels until the GPU is fully saturated, then approaches linear scaling:

| Domain | Interior Points | A1 Time/Step | Speedup vs 64x workload |
|--------|----------------|--------------|------------------------|
| L=1 | 9,801 (1x) | 2.36 us | — |
| L=2 | 39,601 (4x) | 2.25 us | workload 4x, time 0.95x |
| L=4 | 159,201 (16x) | 2.67 us | workload 16x, time 1.13x |
| L=8 | 638,401 (65x) | 5.08 us | workload 65x, time 2.15x |

At L=1, the 101x101 grid (49 thread blocks) vastly under-utilizes the H100's 132 SMs. Increasing to L=2 (169 blocks) and L=4 (676 blocks) fills more SMs with almost no runtime increase — the GPU absorbs the extra work through parallelism. Only at L=8 (2,601 blocks) does the workload begin to exceed what can be hidden, and runtime starts growing, though still far slower than the 65x workload increase. This confirms that the GPU's massive parallelism effectively hides workload scaling until saturation.

#### 2. Does performance scale linearly with problem size?

**Effective bandwidth** scales super-linearly at small sizes, then plateaus:

| Domain | A1 Global BW | A2 Shared BW |
|--------|-------------|-------------|
| L=1 | 200 GB/s | 153 GB/s |
| L=2 | 844 GB/s | 587 GB/s |
| L=4 | 2,861 GB/s | 2,065 GB/s |
| L=8 | 6,027 GB/s | 4,181 GB/s |

Performance (measured as throughput) scales super-linearly because small grids under-utilize the GPU. At L=1, only 49 blocks compete for 132 SMs — many SMs sit idle. As the grid grows, occupancy improves and the GPU's resources are used more efficiently. At L=4 and L=8, the effective bandwidth exceeds H100's HBM peak of 3,350 GB/s, indicating that the L1/L2 cache hierarchy is serving a significant fraction of memory requests. The 5-point stencil has high spatial locality: neighboring threads in the same warp read overlapping data, and these reads are satisfied from cache rather than HBM.

#### 3. Is the kernel memory-bound or compute-bound?

**The kernel is decisively memory-bound.** This is confirmed by roofline analysis:

```
Arithmetic intensity = 9 FLOPs / 48 bytes = 0.1875 FLOP/byte
H100 ridge point    = 30,000 GFLOP/s / 3,350 GB/s = 8.96 FLOP/byte
```

Since 0.1875 << 8.96, the kernel operates far to the left of the roofline ridge point. The maximum attainable throughput (bounded by memory bandwidth) is:

```
Max GFLOP/s = 0.1875 × 3,350 = 628 GFLOP/s
```

This is only 2.1% of the H100's 30 TFLOP/s fp64 peak compute. The kernel performs very little computation (9 FLOPs) per grid point relative to the data it must move (48 bytes). Performance is therefore entirely limited by how fast data can be delivered from the memory hierarchy, not by ALU throughput. This is characteristic of low-order stencil codes — the 5-point stencil simply does not have enough arithmetic to keep the compute units busy while waiting for memory.

#### 4. How does block size affect performance?

Block size sweep results (A1 global memory kernel, measured on isolated GPU 2):

| Block Size | L=1 (101x101) | L=2 (201x201) | L=4 (401x401) | L=8 (801x801) |
|-----------|---------------|---------------|---------------|---------------|
| | **BW (GB/s)** | **BW (GB/s)** | **BW (GB/s)** | **BW (GB/s)** |
| 8x8 (64) | 193 | 728 | 1,985 | 3,582 |
| 16x16 (256) | 198 | 801 | 2,698 | 5,850 |
| 32x32 (1024) | 191 | 756 | 2,605 | 6,178 |

**Key findings:**

- **At small grids (L=1)**: Block size has minimal impact because the problem is too small to saturate the GPU regardless of configuration. All three sizes achieve ~190–198 GB/s.

- **At large grids (L=4, L=8)**: **16x16 and 32x32 significantly outperform 8x8.** At L=8, 16x16 achieves 5,850 GB/s vs 8x8's 3,582 GB/s — a 1.63x improvement. This is because:
  - **8x8 = 64 threads/block**: Only 2 warps per block, limiting the scheduler's ability to hide memory latency through warp-level parallelism.
  - **16x16 = 256 threads/block**: 8 warps per block — the sweet spot. Enough warps to hide latency, while keeping shared memory (for A2) and register usage manageable.
  - **32x32 = 1024 threads/block**: Maximum threads per block on H100. Slightly better raw throughput at L=8 (6,178 GB/s) but fewer blocks per SM, which can limit occupancy and flexibility.

- **16x16 is the best overall choice**: It provides near-optimal performance across all problem sizes, uses modest shared memory for the tiled version (2,592 bytes per block), and allows multiple blocks to co-reside on each SM for latency hiding. The 32x32 block edges ahead only at the largest grid where the high thread count per block compensates for reduced block-level parallelism.

### Parameters

| Parameter   | Value  |
|-------------|--------|
| Wave speed  | c = 1.0 |
| Grid spacing | dx = dy = 0.01 |
| Time step   | dt = 0.005 |
| Domain      | [0,1] x [0,1] (baseline) |
| Grid size   | 101 x 101 (baseline) |
| lambda      | 0.5 (stable, limit = 1/sqrt(2) ~ 0.707) |

---

## Generated Outputs

### plots/

| File | Description |
|------|-------------|
| `heatmap_step*.png` | 2D heatmaps at key timesteps |
| `heatmaps_combined.png` | Multi-panel heatmap evolution |
| `surface_step*.png` | 3D surface plots |
| `wave_animation.gif` | Animated wave evolution |
| `error_comparison.png` | Numerical vs analytical vs error |
| `timing_stencil.png` | Per-step + cumulative kernel time |
| `timing_cusparse.png` | cuSPARSE timing breakdown |
| `timing_comparison.png` | Stencil vs cuSPARSE bar chart |
| `scaling_bandwidth.png` | Effective bandwidth vs domain size |
| `scaling_time_per_step.png` | Kernel time per step vs problem size |
| `scaling_total_time.png` | Total simulation time vs problem size |
| `scaling_gflops.png` | Compute throughput vs problem size |

### output/

| File | Description |
|------|-------------|
| `snapshot_*.bin` | Wave field snapshots (binary) |
| `timing_per_step.csv` | A1 stencil per-step kernel time |
| `timing_summary.csv` | Summary timing statistics |
| `timing_cusparse_per_step.csv` | cuSPARSE per-step SpMV + update time |
| `scaling_study.csv` | Full scaling study raw data |

---
