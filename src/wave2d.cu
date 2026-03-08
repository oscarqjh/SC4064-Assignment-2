/*
 * 2D wave equation solver (CUDA)
 *
 * A1: global memory stencil
 * A2: shared memory tiled stencil (16x16 + halo)
 * B:  cuSPARSE CSR Laplacian + SpMV
 *
 * u^{n+1} = 2u^n - u^{n-1} + lambda^2 * (5pt Laplacian of u^n)
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cusparse.h>

static const double C         = 1.0;
static const double DX        = 0.01;
static const double DY        = 0.01;
static const double DT        = 0.005;
static const double DOMAIN    = 1.0;
static const double T_FINAL   = 1.0;

static const int    NX        = (int)(DOMAIN / DX) + 1;   // 101
static const int    NY        = (int)(DOMAIN / DY) + 1;
static const int    NSTEPS    = (int)(T_FINAL / DT);      // 200
static const double LAMBDA2   = (C * C * DT * DT) / (DX * DY);

// 16x16 = 256 threads, multiple of warp size, shared mem tile is 18x18*8 = 2592 bytes
static const int BLOCK_SIZE = 16;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// A1: each thread computes one interior point from global memory
__global__ void wave_stencil_global(const double* __restrict__ u_curr,
                                    const double* __restrict__ u_prev,
                                    double* __restrict__ u_next,
                                    int nx, int ny, double lambda2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        int idx = j * nx + i;
        double val = 2.0 * u_curr[idx] - u_prev[idx]
                   + lambda2 * (u_curr[idx + 1]  + u_curr[idx - 1]
                              + u_curr[idx + nx] + u_curr[idx - nx]
                              - 4.0 * u_curr[idx]);
        u_next[idx] = val;
    }
}

// A2: shared memory tiled version, 16x16 interior tile + 1-cell halo
__global__ void wave_stencil_shared(const double* __restrict__ u_curr,
                                    const double* __restrict__ u_prev,
                                    double* __restrict__ u_next,
                                    int nx, int ny, double lambda2) {
    __shared__ double s_tile[BLOCK_SIZE + 2][BLOCK_SIZE + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int gi = blockIdx.x * blockDim.x + tx;
    int gj = blockIdx.y * blockDim.y + ty;

    // offset by 1 in shared mem for halo
    int si = tx + 1;
    int sj = ty + 1;

    if (gi < nx && gj < ny) {
        s_tile[sj][si] = u_curr[gj * nx + gi];
    }

    // left halo
    if (tx == 0) {
        if (gi > 0 && gj < ny)
            s_tile[sj][0] = u_curr[gj * nx + (gi - 1)];
        else
            s_tile[sj][0] = 0.0;
    }
    // right halo
    if (tx == BLOCK_SIZE - 1 || gi == nx - 1) {
        if (gi + 1 < nx && gj < ny)
            s_tile[sj][si + 1] = u_curr[gj * nx + (gi + 1)];
        else
            s_tile[sj][si + 1] = 0.0;
    }
    // top halo
    if (ty == 0) {
        if (gj > 0 && gi < nx)
            s_tile[0][si] = u_curr[(gj - 1) * nx + gi];
        else
            s_tile[0][si] = 0.0;
    }
    // bottom halo
    if (ty == BLOCK_SIZE - 1 || gj == ny - 1) {
        if (gj + 1 < ny && gi < nx)
            s_tile[sj + 1][si] = u_curr[(gj + 1) * nx + gi];
        else
            s_tile[sj + 1][si] = 0.0;
    }

    // corners
    if (tx == 0 && ty == 0) {
        s_tile[0][0] = (gi > 0 && gj > 0) ? u_curr[(gj-1)*nx + (gi-1)] : 0.0;
    }
    if ((tx == BLOCK_SIZE - 1 || gi == nx - 1) && ty == 0) {
        s_tile[0][si+1] = (gi+1 < nx && gj > 0) ? u_curr[(gj-1)*nx + (gi+1)] : 0.0;
    }
    if (tx == 0 && (ty == BLOCK_SIZE - 1 || gj == ny - 1)) {
        s_tile[sj+1][0] = (gi > 0 && gj+1 < ny) ? u_curr[(gj+1)*nx + (gi-1)] : 0.0;
    }
    if ((tx == BLOCK_SIZE - 1 || gi == nx - 1) && (ty == BLOCK_SIZE - 1 || gj == ny - 1)) {
        s_tile[sj+1][si+1] = (gi+1 < nx && gj+1 < ny) ? u_curr[(gj+1)*nx + (gi+1)] : 0.0;
    }

    __syncthreads();

    if (gi > 0 && gi < nx - 1 && gj > 0 && gj < ny - 1) {
        int idx = gj * nx + gi;
        double val = 2.0 * s_tile[sj][si] - u_prev[idx]
                   + lambda2 * (s_tile[sj][si+1] + s_tile[sj][si-1]
                              + s_tile[sj+1][si] + s_tile[sj-1][si]
                              - 4.0 * s_tile[sj][si]);
        u_next[idx] = val;
    }
}

// u(0,x,y) = sin(pi*x) * sin(pi*y)
void initialize(double* u, int nx, int ny, double dx, double dy) {
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            double x = i * dx;
            double y = j * dy;
            u[j * nx + i] = sin(M_PI * x) * sin(M_PI * y);
        }
    }
}

// u(t,x,y) = cos(c*pi*sqrt(2)*t) * sin(pi*x) * sin(pi*y)
void analytical_solution(double* u_exact, int nx, int ny, double dx, double dy,
                         double t, double c) {
    double omega = c * M_PI * sqrt(2.0);
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            double x = i * dx;
            double y = j * dy;
            u_exact[j * nx + i] = cos(omega * t) * sin(M_PI * x) * sin(M_PI * y);
        }
    }
}

double compute_l2_error(const double* u_num, const double* u_exact, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double diff = u_num[i] - u_exact[i];
        sum += diff * diff;
    }
    return sqrt(sum / n);
}

double compute_linf_error(const double* u_num, const double* u_exact, int n) {
    double maxerr = 0.0;
    for (int i = 0; i < n; i++) {
        double diff = fabs(u_num[i] - u_exact[i]);
        if (diff > maxerr) maxerr = diff;
    }
    return maxerr;
}

void save_field(const char* filename, const double* u, int nx, int ny) {
    FILE* fp = fopen(filename, "wb");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", filename); return; }
    fwrite(&nx, sizeof(int), 1, fp);
    fwrite(&ny, sizeof(int), 1, fp);
    fwrite(u, sizeof(double), nx * ny, fp);
    fclose(fp);
}

bool is_snapshot_step(int step, int nsteps) {
    // every 10 steps + final step
    if (step % 10 == 0) return true;
    if (step == nsteps) return true;
    return false;
}

typedef void (*kernel_func_t)(const double*, const double*, double*, int, int, double);

double run_solver(kernel_func_t kernel, const char* name,
                  double* h_u_curr, double* h_u_prev, double* h_u_next,
                  int nx, int ny, int nsteps, double lambda2,
                  dim3 grid, dim3 block, bool save_output) {
    int size = nx * ny;
    size_t bytes = size * sizeof(double);

    // u^0 = sin(pi*x)*sin(pi*y), u^{-1} = u^0 (du/dt=0 at t=0)
    initialize(h_u_curr, nx, ny, DX, DY);
    memcpy(h_u_prev, h_u_curr, bytes);

    double *d_u_prev, *d_u_curr, *d_u_next;
    CUDA_CHECK(cudaMalloc(&d_u_prev, bytes));
    CUDA_CHECK(cudaMalloc(&d_u_curr, bytes));
    CUDA_CHECK(cudaMalloc(&d_u_next, bytes));

    CUDA_CHECK(cudaMemcpy(d_u_prev, h_u_prev, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_curr, h_u_curr, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_u_next, 0, bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // warmup
    kernel<<<grid, block>>>(d_u_curr, d_u_prev, d_u_next, nx, ny, lambda2);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(d_u_prev, h_u_prev, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_curr, h_u_curr, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_u_next, 0, bytes));

    CUDA_CHECK(cudaEventRecord(start));

    for (int step = 0; step < nsteps; step++) {
        kernel<<<grid, block>>>(d_u_curr, d_u_prev, d_u_next, nx, ny, lambda2);

        double* tmp = d_u_prev;
        d_u_prev = d_u_curr;
        d_u_curr = d_u_next;
        d_u_next = tmp;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    CUDA_CHECK(cudaMemcpy(h_u_curr, d_u_curr, bytes, cudaMemcpyDeviceToHost));

    double t_final = nsteps * DT;
    double* h_exact = (double*)malloc(bytes);
    analytical_solution(h_exact, nx, ny, DX, DY, t_final, C);

    double l2_err   = compute_l2_error(h_u_curr, h_exact, size);
    double linf_err = compute_linf_error(h_u_curr, h_exact, size);

    double elapsed_s = elapsed_ms / 1000.0;
    double time_per_step_us = (elapsed_ms * 1000.0) / nsteps;

    // 5-point stencil: 5 reads + 1 write = 48 bytes/point (fp64)
    long long interior_points = (long long)(nx - 2) * (ny - 2);
    double bytes_per_point = 48.0;
    double bytes_per_step = bytes_per_point * interior_points;
    double bandwidth_gb_s = (bytes_per_step * nsteps) / (elapsed_s * 1e9);

    // 9 FLOPs per interior point
    double flops_per_step = 9.0 * interior_points;
    double gflops = (flops_per_step * nsteps) / (elapsed_s * 1e9);

    printf("\n=== %s ===\n", name);
    printf("Grid size:              %d x %d (%d points)\n", nx, ny, size);
    printf("Time steps:             %d\n", nsteps);
    printf("lambda^2:               %.6f\n", lambda2);
    printf("Stability (lambda):     %.6f (must be <= %.6f)\n",
           sqrt(lambda2), 1.0/sqrt(2.0));
    printf("Total kernel time:      %.4f ms\n", elapsed_ms);
    printf("Time per step:          %.4f us\n", time_per_step_us);
    printf("Effective bandwidth:    %.2f GB/s\n", bandwidth_gb_s);
    printf("Compute throughput:     %.2f GFLOP/s\n", gflops);
    printf("L2 error:               %.6e\n", l2_err);
    printf("Linf error:             %.6e\n", linf_err);

    if (save_output) {
        char fname[256];
        snprintf(fname, sizeof(fname), "%s_final.bin", name);
        save_field(fname, h_u_curr, nx, ny);
        printf("Saved final field to:   %s\n", fname);

        snprintf(fname, sizeof(fname), "%s_exact.bin", name);
        save_field(fname, h_exact, nx, ny);
        printf("Saved exact solution:   %s\n", fname);
    }

    free(h_exact);
    CUDA_CHECK(cudaFree(d_u_prev));
    CUDA_CHECK(cudaFree(d_u_curr));
    CUDA_CHECK(cudaFree(d_u_next));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return elapsed_ms;
}

#define CUSPARSE_CHECK(call)                                                   \
    do {                                                                        \
        cusparseStatus_t status = (call);                                       \
        if (status != CUSPARSE_STATUS_SUCCESS) {                                \
            fprintf(stderr, "cuSPARSE error at %s:%d: %d\n",                    \
                    __FILE__, __LINE__, status);                                \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// u_next = 2*u_curr - u_prev + u_Lu  (where u_Lu = lambda^2 * L * u_curr)
__global__ void wave_update_kernel(double* __restrict__ u_next,
                                   const double* __restrict__ u_curr,
                                   const double* __restrict__ u_prev,
                                   const double* __restrict__ u_Lu,
                                   int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        u_next[idx] = 2.0 * u_curr[idx] - u_prev[idx] + u_Lu[idx];
    }
}

/*
 * Build discrete Laplacian in CSR format for the 2D grid.
 * Interior point (i,j) -> row k = j*nx + i has 5 entries:
 *   center=-4, left/right/top/bottom=+1
 * Boundary rows are empty (Dirichlet u=0).
 */
void build_laplacian_csr(int nx, int ny,
                         int** h_row_ptr, int** h_col_ind, double** h_values,
                         int* nnz_out) {
    int N = nx * ny;

    int nnz = 0;
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            if (i == 0 || i == nx-1 || j == 0 || j == ny-1)
                continue;
            nnz += 5;
        }
    }

    *h_row_ptr = (int*)malloc((N + 1) * sizeof(int));
    *h_col_ind = (int*)malloc(nnz * sizeof(int));
    *h_values  = (double*)malloc(nnz * sizeof(double));
    *nnz_out = nnz;

    int idx = 0;
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            int k = j * nx + i;
            (*h_row_ptr)[k] = idx;

            if (i == 0 || i == nx-1 || j == 0 || j == ny-1)
                continue;

            (*h_col_ind)[idx] = k - nx;  // top
            (*h_values)[idx]  = 1.0;
            idx++;

            (*h_col_ind)[idx] = k - 1;   // left
            (*h_values)[idx]  = 1.0;
            idx++;

            (*h_col_ind)[idx] = k;       // center
            (*h_values)[idx]  = -4.0;
            idx++;

            (*h_col_ind)[idx] = k + 1;   // right
            (*h_values)[idx]  = 1.0;
            idx++;

            (*h_col_ind)[idx] = k + nx;  // bottom
            (*h_values)[idx]  = 1.0;
            idx++;
        }
    }
    (*h_row_ptr)[N] = idx;

    printf("Laplacian CSR: N=%d, nnz=%d (%.2f%% sparse)\n",
           N, nnz, 100.0 * nnz / ((double)N * N));
}

double run_cusparse_solver(int nx, int ny, int nsteps, double lambda2,
                           bool save_output) {
    int N = nx * ny;
    size_t bytes = N * sizeof(double);

    int *h_row_ptr, *h_col_ind;
    double *h_values;
    int nnz;
    build_laplacian_csr(nx, ny, &h_row_ptr, &h_col_ind, &h_values, &nnz);

    double* h_u_curr = (double*)malloc(bytes);
    double* h_u_prev = (double*)malloc(bytes);
    initialize(h_u_curr, nx, ny, DX, DY);
    memcpy(h_u_prev, h_u_curr, bytes);

    double *d_u_prev, *d_u_curr, *d_u_next, *d_Lu;
    CUDA_CHECK(cudaMalloc(&d_u_prev, bytes));
    CUDA_CHECK(cudaMalloc(&d_u_curr, bytes));
    CUDA_CHECK(cudaMalloc(&d_u_next, bytes));
    CUDA_CHECK(cudaMalloc(&d_Lu,     bytes));

    CUDA_CHECK(cudaMemcpy(d_u_prev, h_u_prev, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_curr, h_u_curr, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_u_next, 0, bytes));

    int *d_row_ptr, *d_col_ind;
    double *d_values;
    CUDA_CHECK(cudaMalloc(&d_row_ptr, (N + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_ind, nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_values,  nnz * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_row_ptr, h_row_ptr, (N + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_ind, h_col_ind, nnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_values,  h_values,  nnz * sizeof(double), cudaMemcpyHostToDevice));

    cusparseHandle_t handle;
    CUSPARSE_CHECK(cusparseCreate(&handle));

    cusparseSpMatDescr_t matA;
    CUSPARSE_CHECK(cusparseCreateCsr(&matA, N, N, nnz,
                                      d_row_ptr, d_col_ind, d_values,
                                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));

    cusparseDnVecDescr_t vecX, vecY;
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecX, N, d_u_curr, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecY, N, d_Lu, CUDA_R_64F));

    // d_Lu = lambda2 * L * d_u_curr
    double alpha = lambda2;
    double beta  = 0.0;

    size_t bufferSize = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                            &alpha, matA, vecX, &beta, vecY,
                                            CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
                                            &bufferSize));
    void* d_buffer;
    CUDA_CHECK(cudaMalloc(&d_buffer, bufferSize));

    int threads = 256;
    int blocks  = (N + threads - 1) / threads;

    // warmup
    CUSPARSE_CHECK(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                 &alpha, matA, vecX, &beta, vecY,
                                 CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_buffer));
    wave_update_kernel<<<blocks, threads>>>(d_u_next, d_u_curr, d_u_prev, d_Lu, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(d_u_prev, h_u_prev, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_curr, h_u_curr, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_u_next, 0, bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    for (int step = 0; step < nsteps; step++) {
        CUSPARSE_CHECK(cusparseDnVecSetValues(vecX, d_u_curr));
        CUSPARSE_CHECK(cusparseDnVecSetValues(vecY, d_Lu));

        CUSPARSE_CHECK(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                     &alpha, matA, vecX, &beta, vecY,
                                     CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_buffer));

        wave_update_kernel<<<blocks, threads>>>(d_u_next, d_u_curr, d_u_prev, d_Lu, N);

        double* tmp = d_u_prev;
        d_u_prev = d_u_curr;
        d_u_curr = d_u_next;
        d_u_next = tmp;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    CUDA_CHECK(cudaMemcpy(h_u_curr, d_u_curr, bytes, cudaMemcpyDeviceToHost));

    double t_final = nsteps * DT;
    double* h_exact = (double*)malloc(bytes);
    analytical_solution(h_exact, nx, ny, DX, DY, t_final, C);

    double l2_err   = compute_l2_error(h_u_curr, h_exact, N);
    double linf_err = compute_linf_error(h_u_curr, h_exact, N);

    double elapsed_s = elapsed_ms / 1000.0;
    double time_per_step_us = (elapsed_ms * 1000.0) / nsteps;

    // bandwidth: SpMV reads nnz vals + nnz col_idx + (N+1) row_ptr + N in + N out,
    // update kernel reads/writes 4*N doubles
    double spmv_bytes = (double)(nnz * sizeof(double) + nnz * sizeof(int)
                        + (N+1) * sizeof(int) + N * sizeof(double) + N * sizeof(double));
    double update_bytes = (double)(4 * N * sizeof(double));
    double total_bytes_per_step = spmv_bytes + update_bytes;
    double bandwidth_gb_s = (total_bytes_per_step * nsteps) / (elapsed_s * 1e9);

    printf("\n=== B_cuSPARSE ===\n");
    printf("Grid size:              %d x %d (%d points)\n", nx, ny, N);
    printf("Time steps:             %d\n", nsteps);
    printf("CSR matrix:             %d x %d, nnz=%d\n", N, N, nnz);
    printf("SpMV buffer size:       %zu bytes\n", bufferSize);
    printf("lambda^2:               %.6f\n", lambda2);
    printf("Total kernel time:      %.4f ms\n", elapsed_ms);
    printf("Time per step:          %.4f us\n", time_per_step_us);
    printf("Effective bandwidth:    %.2f GB/s\n", bandwidth_gb_s);
    printf("L2 error:               %.6e\n", l2_err);
    printf("Linf error:             %.6e\n", linf_err);

    if (save_output) {
        save_field("B_cuSPARSE_final.bin", h_u_curr, nx, ny);
        printf("Saved final field to:   B_cuSPARSE_final.bin\n");
    }

    free(h_exact);
    free(h_u_curr);
    free(h_u_prev);
    free(h_row_ptr);
    free(h_col_ind);
    free(h_values);

    CUSPARSE_CHECK(cusparseDestroySpMat(matA));
    CUSPARSE_CHECK(cusparseDestroyDnVec(vecX));
    CUSPARSE_CHECK(cusparseDestroyDnVec(vecY));
    CUSPARSE_CHECK(cusparseDestroy(handle));

    CUDA_CHECK(cudaFree(d_u_prev));
    CUDA_CHECK(cudaFree(d_u_curr));
    CUDA_CHECK(cudaFree(d_u_next));
    CUDA_CHECK(cudaFree(d_Lu));
    CUDA_CHECK(cudaFree(d_row_ptr));
    CUDA_CHECK(cudaFree(d_col_ind));
    CUDA_CHECK(cudaFree(d_values));
    CUDA_CHECK(cudaFree(d_buffer));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return elapsed_ms;
}

// snapshot saving + per-step timing using A1 global memory kernel
void run_with_snapshots_and_timing(int nx, int ny, int nsteps, double lambda2,
                                    const char* output_dir) {
    int size = nx * ny;
    size_t bytes = size * sizeof(double);

    double* h_u_curr = (double*)malloc(bytes);
    double* h_u_prev = (double*)malloc(bytes);

    initialize(h_u_curr, nx, ny, DX, DY);
    memcpy(h_u_prev, h_u_curr, bytes);

    char fname[512];
    snprintf(fname, sizeof(fname), "%s/snapshot_%04d.bin", output_dir, 0);
    save_field(fname, h_u_curr, nx, ny);

    double *d_u_prev, *d_u_curr, *d_u_next;
    CUDA_CHECK(cudaMalloc(&d_u_prev, bytes));
    CUDA_CHECK(cudaMalloc(&d_u_curr, bytes));
    CUDA_CHECK(cudaMalloc(&d_u_next, bytes));

    CUDA_CHECK(cudaMemcpy(d_u_prev, h_u_prev, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_curr, h_u_curr, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_u_next, 0, bytes));

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((nx + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (ny + BLOCK_SIZE - 1) / BLOCK_SIZE);

    float* step_times_ms = (float*)malloc(nsteps * sizeof(float));

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    cudaEvent_t total_start, total_stop;
    CUDA_CHECK(cudaEventCreate(&total_start));
    CUDA_CHECK(cudaEventCreate(&total_stop));

    printf("\n=== Snapshot & Timing Run (A1 Global Memory) ===\n");
    printf("Saving snapshots to: %s/\n", output_dir);

    int snapshot_count = 1;

    CUDA_CHECK(cudaEventRecord(total_start));

    for (int step = 0; step < nsteps; step++) {
        CUDA_CHECK(cudaEventRecord(ev_start));

        wave_stencil_global<<<grid, block>>>(d_u_curr, d_u_prev, d_u_next,
                                              nx, ny, lambda2);

        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        step_times_ms[step] = ms;

        double* tmp = d_u_prev;
        d_u_prev = d_u_curr;
        d_u_curr = d_u_next;
        d_u_next = tmp;

        if (is_snapshot_step(step + 1, nsteps)) {
            CUDA_CHECK(cudaMemcpy(h_u_curr, d_u_curr, bytes, cudaMemcpyDeviceToHost));
            snprintf(fname, sizeof(fname), "%s/snapshot_%04d.bin", output_dir, step + 1);
            save_field(fname, h_u_curr, nx, ny);
            snapshot_count++;
        }
    }

    CUDA_CHECK(cudaEventRecord(total_stop));
    CUDA_CHECK(cudaEventSynchronize(total_stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, total_start, total_stop));

    float sum_kernel_ms = 0.0f;
    float min_ms = step_times_ms[0], max_ms = step_times_ms[0];
    for (int i = 0; i < nsteps; i++) {
        sum_kernel_ms += step_times_ms[i];
        if (step_times_ms[i] < min_ms) min_ms = step_times_ms[i];
        if (step_times_ms[i] > max_ms) max_ms = step_times_ms[i];
    }
    float avg_kernel_us = (sum_kernel_ms / nsteps) * 1000.0f;

    printf("Snapshots saved:        %d\n", snapshot_count);
    printf("Total wall time:        %.4f ms (includes D2H copies for snapshots)\n", total_ms);
    printf("Sum of kernel times:    %.4f ms (pure kernel only)\n", sum_kernel_ms);
    printf("Avg kernel per step:    %.4f us\n", avg_kernel_us);
    printf("Min kernel per step:    %.4f us\n", min_ms * 1000.0f);
    printf("Max kernel per step:    %.4f us\n", max_ms * 1000.0f);

    snprintf(fname, sizeof(fname), "%s/timing_per_step.csv", output_dir);
    FILE* fp = fopen(fname, "w");
    if (fp) {
        fprintf(fp, "step,time_us,cumulative_us\n");
        float cumulative = 0.0f;
        for (int i = 0; i < nsteps; i++) {
            cumulative += step_times_ms[i] * 1000.0f;
            fprintf(fp, "%d,%.4f,%.4f\n", i + 1, step_times_ms[i] * 1000.0f, cumulative);
        }
        fclose(fp);
        printf("Per-step timing CSV:    %s\n", fname);
    }

    snprintf(fname, sizeof(fname), "%s/timing_summary.csv", output_dir);
    fp = fopen(fname, "w");
    if (fp) {
        fprintf(fp, "metric,value\n");
        fprintf(fp, "total_wall_time_ms,%.4f\n", total_ms);
        fprintf(fp, "total_kernel_time_ms,%.4f\n", sum_kernel_ms);
        fprintf(fp, "avg_kernel_per_step_us,%.4f\n", avg_kernel_us);
        fprintf(fp, "min_kernel_per_step_us,%.4f\n", min_ms * 1000.0f);
        fprintf(fp, "max_kernel_per_step_us,%.4f\n", max_ms * 1000.0f);
        fprintf(fp, "num_steps,%d\n", nsteps);
        fprintf(fp, "grid_nx,%d\n", nx);
        fprintf(fp, "grid_ny,%d\n", ny);
        fprintf(fp, "dt,%.6f\n", DT);
        fprintf(fp, "dx,%.6f\n", DX);
        fprintf(fp, "lambda2,%.6f\n", lambda2);
        fclose(fp);
        printf("Timing summary CSV:     %s\n", fname);
    }

    free(step_times_ms);
    free(h_u_curr);
    free(h_u_prev);
    CUDA_CHECK(cudaFree(d_u_prev));
    CUDA_CHECK(cudaFree(d_u_curr));
    CUDA_CHECK(cudaFree(d_u_next));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaEventDestroy(total_start));
    CUDA_CHECK(cudaEventDestroy(total_stop));
}

// per-step timing breakdown for cuSPARSE (SpMV vs update kernel)
void run_cusparse_timing(int nx, int ny, int nsteps, double lambda2,
                          const char* output_dir) {
    int N = nx * ny;
    size_t bytes = N * sizeof(double);

    int *h_row_ptr, *h_col_ind;
    double *h_values;
    int nnz;
    build_laplacian_csr(nx, ny, &h_row_ptr, &h_col_ind, &h_values, &nnz);

    double* h_u_curr = (double*)malloc(bytes);
    double* h_u_prev = (double*)malloc(bytes);
    initialize(h_u_curr, nx, ny, DX, DY);
    memcpy(h_u_prev, h_u_curr, bytes);

    double *d_u_prev, *d_u_curr, *d_u_next, *d_Lu;
    CUDA_CHECK(cudaMalloc(&d_u_prev, bytes));
    CUDA_CHECK(cudaMalloc(&d_u_curr, bytes));
    CUDA_CHECK(cudaMalloc(&d_u_next, bytes));
    CUDA_CHECK(cudaMalloc(&d_Lu,     bytes));

    CUDA_CHECK(cudaMemcpy(d_u_prev, h_u_prev, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_curr, h_u_curr, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_u_next, 0, bytes));

    int *d_row_ptr, *d_col_ind;
    double *d_values;
    CUDA_CHECK(cudaMalloc(&d_row_ptr, (N + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_ind, nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_values,  nnz * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_row_ptr, h_row_ptr, (N + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_ind, h_col_ind, nnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_values,  h_values,  nnz * sizeof(double), cudaMemcpyHostToDevice));

    cusparseHandle_t handle;
    CUSPARSE_CHECK(cusparseCreate(&handle));

    cusparseSpMatDescr_t matA;
    CUSPARSE_CHECK(cusparseCreateCsr(&matA, N, N, nnz,
                                      d_row_ptr, d_col_ind, d_values,
                                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));

    cusparseDnVecDescr_t vecX, vecY;
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecX, N, d_u_curr, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecY, N, d_Lu, CUDA_R_64F));

    double alpha = lambda2;
    double beta  = 0.0;

    size_t bufferSize = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                            &alpha, matA, vecX, &beta, vecY,
                                            CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
                                            &bufferSize));
    void* d_buffer;
    CUDA_CHECK(cudaMalloc(&d_buffer, bufferSize));

    int threads = 256;
    int blocks  = (N + threads - 1) / threads;

    // warmup
    CUSPARSE_CHECK(cusparseDnVecSetValues(vecX, d_u_curr));
    CUSPARSE_CHECK(cusparseDnVecSetValues(vecY, d_Lu));
    CUSPARSE_CHECK(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                 &alpha, matA, vecX, &beta, vecY,
                                 CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_buffer));
    wave_update_kernel<<<blocks, threads>>>(d_u_next, d_u_curr, d_u_prev, d_Lu, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(d_u_prev, h_u_prev, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_curr, h_u_curr, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_u_next, 0, bytes));

    float* spmv_times_ms   = (float*)malloc(nsteps * sizeof(float));
    float* update_times_ms = (float*)malloc(nsteps * sizeof(float));
    float* total_step_ms   = (float*)malloc(nsteps * sizeof(float));

    cudaEvent_t e1, e2, e3, e4;
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    CUDA_CHECK(cudaEventCreate(&e3));
    CUDA_CHECK(cudaEventCreate(&e4));

    printf("\n=== cuSPARSE Per-Step Timing ===\n");

    for (int step = 0; step < nsteps; step++) {
        CUSPARSE_CHECK(cusparseDnVecSetValues(vecX, d_u_curr));
        CUSPARSE_CHECK(cusparseDnVecSetValues(vecY, d_Lu));

        CUDA_CHECK(cudaEventRecord(e1));
        CUSPARSE_CHECK(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                     &alpha, matA, vecX, &beta, vecY,
                                     CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, d_buffer));
        CUDA_CHECK(cudaEventRecord(e2));

        CUDA_CHECK(cudaEventRecord(e3));
        wave_update_kernel<<<blocks, threads>>>(d_u_next, d_u_curr, d_u_prev, d_Lu, N);
        CUDA_CHECK(cudaEventRecord(e4));
        CUDA_CHECK(cudaEventSynchronize(e4));

        CUDA_CHECK(cudaEventElapsedTime(&spmv_times_ms[step], e1, e2));
        CUDA_CHECK(cudaEventElapsedTime(&update_times_ms[step], e3, e4));
        total_step_ms[step] = spmv_times_ms[step] + update_times_ms[step];

        double* tmp = d_u_prev;
        d_u_prev = d_u_curr;
        d_u_curr = d_u_next;
        d_u_next = tmp;
    }

    float sum_spmv = 0, sum_update = 0, sum_total = 0;
    for (int i = 0; i < nsteps; i++) {
        sum_spmv   += spmv_times_ms[i];
        sum_update += update_times_ms[i];
        sum_total  += total_step_ms[i];
    }

    printf("Total SpMV time:        %.4f ms (avg %.4f us/step)\n",
           sum_spmv, (sum_spmv / nsteps) * 1000.0f);
    printf("Total update time:      %.4f ms (avg %.4f us/step)\n",
           sum_update, (sum_update / nsteps) * 1000.0f);
    printf("Total combined:         %.4f ms (avg %.4f us/step)\n",
           sum_total, (sum_total / nsteps) * 1000.0f);
    printf("SpMV fraction:          %.1f%%\n", 100.0f * sum_spmv / sum_total);

    char fname[512];
    snprintf(fname, sizeof(fname), "%s/timing_cusparse_per_step.csv", output_dir);
    FILE* fp = fopen(fname, "w");
    if (fp) {
        fprintf(fp, "step,spmv_us,update_us,total_us\n");
        for (int i = 0; i < nsteps; i++) {
            fprintf(fp, "%d,%.4f,%.4f,%.4f\n", i + 1,
                    spmv_times_ms[i] * 1000.0f,
                    update_times_ms[i] * 1000.0f,
                    total_step_ms[i] * 1000.0f);
        }
        fclose(fp);
        printf("cuSPARSE timing CSV:    %s\n", fname);
    }

    free(spmv_times_ms);
    free(update_times_ms);
    free(total_step_ms);
    free(h_u_curr);
    free(h_u_prev);
    free(h_row_ptr);
    free(h_col_ind);
    free(h_values);

    CUSPARSE_CHECK(cusparseDestroySpMat(matA));
    CUSPARSE_CHECK(cusparseDestroyDnVec(vecX));
    CUSPARSE_CHECK(cusparseDestroyDnVec(vecY));
    CUSPARSE_CHECK(cusparseDestroy(handle));
    CUDA_CHECK(cudaFree(d_u_prev));
    CUDA_CHECK(cudaFree(d_u_curr));
    CUDA_CHECK(cudaFree(d_u_next));
    CUDA_CHECK(cudaFree(d_Lu));
    CUDA_CHECK(cudaFree(d_row_ptr));
    CUDA_CHECK(cudaFree(d_col_ind));
    CUDA_CHECK(cudaFree(d_values));
    CUDA_CHECK(cudaFree(d_buffer));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaEventDestroy(e2));
    CUDA_CHECK(cudaEventDestroy(e3));
    CUDA_CHECK(cudaEventDestroy(e4));
}

/*
 * Scaling study: fixed dx/dy/dt, vary domain L = 1, 2, 4, 8.
 * Effective BW = 48 bytes/point * interior_points * nsteps / kernel_time
 */
void run_scaling_study(const char* output_dir, int nsteps) {
    double domain_sizes[] = {1.0, 2.0, 4.0, 8.0};
    int n_sizes = 4;

    char fname[512];
    snprintf(fname, sizeof(fname), "%s/scaling_study.csv", output_dir);
    FILE* fp = fopen(fname, "w");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", fname); return; }

    fprintf(fp, "L,nx,ny,total_points,interior_points,nsteps,"
                "global_time_ms,global_time_per_step_us,global_bw_gb_s,global_gflops,"
                "shared_time_ms,shared_time_per_step_us,shared_bw_gb_s,shared_gflops,"
                "cusparse_time_ms,cusparse_time_per_step_us,cusparse_bw_gb_s\n");

    printf("\n");
    printf("==========================================================\n");
    printf("  Scaling Study: Bandwidth Analysis\n");
    printf("==========================================================\n");
    printf("  Fixed: dx=%.4f, dy=%.4f, dt=%.4f, lambda=%.4f\n",
           DX, DY, DT, sqrt(LAMBDA2));
    printf("  Steps: %d per domain size\n", nsteps);
    printf("  Bandwidth formula: 48 bytes/point (5 reads + 1 write, fp64)\n\n");

    for (int s = 0; s < n_sizes; s++) {
        double L = domain_sizes[s];
        int nx = (int)(L / DX) + 1;
        int ny = (int)(L / DY) + 1;
        int total_points = nx * ny;
        long long interior = (long long)(nx - 2) * (ny - 2);

        printf("--- Domain L = %.0f, Grid = %d x %d (%d points, %lld interior) ---\n",
               L, nx, ny, total_points, interior);

        size_t bytes_needed = (size_t)total_points * sizeof(double) * 3;
        printf("    GPU memory needed: ~%.1f MB\n", bytes_needed / (1024.0 * 1024.0));

        size_t bytes = (size_t)total_points * sizeof(double);
        double* h_u_prev = (double*)malloc(bytes);
        double* h_u_curr = (double*)malloc(bytes);
        double* h_u_next = (double*)malloc(bytes);
        if (!h_u_prev || !h_u_curr || !h_u_next) {
            printf("    SKIPPED: host memory allocation failed\n");
            free(h_u_prev); free(h_u_curr); free(h_u_next);
            continue;
        }

        dim3 block(BLOCK_SIZE, BLOCK_SIZE);
        dim3 grid((nx + BLOCK_SIZE - 1) / BLOCK_SIZE,
                  (ny + BLOCK_SIZE - 1) / BLOCK_SIZE);

        double time_global = run_solver(wave_stencil_global, "A1_Global",
                                        h_u_curr, h_u_prev, h_u_next,
                                        nx, ny, nsteps, LAMBDA2,
                                        grid, block, false);
        double global_s = time_global / 1000.0;
        double global_bw = (48.0 * interior * nsteps) / (global_s * 1e9);
        double global_gf = (9.0 * interior * nsteps) / (global_s * 1e9);

        double time_shared = run_solver(wave_stencil_shared, "A2_Shared",
                                        h_u_curr, h_u_prev, h_u_next,
                                        nx, ny, nsteps, LAMBDA2,
                                        grid, block, false);
        double shared_s = time_shared / 1000.0;
        double shared_bw = (48.0 * interior * nsteps) / (shared_s * 1e9);
        double shared_gf = (9.0 * interior * nsteps) / (shared_s * 1e9);

        double time_cusp = run_cusparse_solver(nx, ny, nsteps, LAMBDA2, false);
        double cusp_s = time_cusp / 1000.0;
        double cusp_bw = (48.0 * interior * nsteps) / (cusp_s * 1e9);

        printf("    A1 Global:  %.4f ms  (%.2f us/step)  BW: %.2f GB/s  %.2f GFLOP/s\n",
               time_global, (time_global * 1000.0) / nsteps, global_bw, global_gf);
        printf("    A2 Shared:  %.4f ms  (%.2f us/step)  BW: %.2f GB/s  %.2f GFLOP/s\n",
               time_shared, (time_shared * 1000.0) / nsteps, shared_bw, shared_gf);
        printf("    B  cuSPARSE:%.4f ms  (%.2f us/step)  BW: %.2f GB/s\n",
               time_cusp, (time_cusp * 1000.0) / nsteps, cusp_bw);

        fprintf(fp, "%.0f,%d,%d,%d,%lld,%d,"
                    "%.4f,%.4f,%.2f,%.2f,"
                    "%.4f,%.4f,%.2f,%.2f,"
                    "%.4f,%.4f,%.2f\n",
                L, nx, ny, total_points, interior, nsteps,
                time_global, (time_global * 1000.0) / nsteps, global_bw, global_gf,
                time_shared, (time_shared * 1000.0) / nsteps, shared_bw, shared_gf,
                time_cusp, (time_cusp * 1000.0) / nsteps, cusp_bw);

        free(h_u_prev);
        free(h_u_curr);
        free(h_u_next);
    }

    fclose(fp);
    printf("\nScaling study CSV:      %s\n", fname);
}

int main(int argc, char** argv) {
    printf("==================================================\n");
    printf("  2D Wave Equation Solver - CUDA Implementation\n");
    printf("==================================================\n");
    printf("Domain:     [0,1] x [0,1]\n");
    printf("Grid:       %d x %d (dx=%.4f, dy=%.4f)\n", NX, NY, DX, DY);
    printf("Time step:  dt=%.4f, T_final=%.2f, steps=%d\n", DT, T_FINAL, NSTEPS);
    printf("Wave speed: c=%.1f\n", C);
    printf("lambda^2:   %.6f\n", LAMBDA2);
    printf("Stability:  lambda=%.6f (limit=%.6f) %s\n",
           sqrt(LAMBDA2), 1.0/sqrt(2.0),
           sqrt(LAMBDA2) <= 1.0/sqrt(2.0) ? "[STABLE]" : "[UNSTABLE!]");

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("\nGPU:        %s\n", prop.name);
    printf("SMs:        %d\n", prop.multiProcessorCount);
    printf("Shared mem: %zu bytes/block\n", prop.sharedMemPerBlock);
    printf("Block size: %d x %d = %d threads\n", BLOCK_SIZE, BLOCK_SIZE,
           BLOCK_SIZE * BLOCK_SIZE);

    int size = NX * NY;
    size_t bytes = size * sizeof(double);

    double* h_u_prev = (double*)malloc(bytes);
    double* h_u_curr = (double*)malloc(bytes);
    double* h_u_next = (double*)malloc(bytes);

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((NX + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (NY + BLOCK_SIZE - 1) / BLOCK_SIZE);
    printf("Grid dim:   %d x %d blocks\n", grid.x, grid.y);

    double time_global = run_solver(wave_stencil_global, "A1_Global_Memory",
                                    h_u_curr, h_u_prev, h_u_next,
                                    NX, NY, NSTEPS, LAMBDA2,
                                    grid, block, true);

    double time_shared = run_solver(wave_stencil_shared, "A2_Shared_Memory",
                                    h_u_curr, h_u_prev, h_u_next,
                                    NX, NY, NSTEPS, LAMBDA2,
                                    grid, block, true);

    double time_cusparse = run_cusparse_solver(NX, NY, NSTEPS, LAMBDA2, true);

    printf("\n=== Performance Summary ===\n");
    printf("A1 Global memory:      %.4f ms\n", time_global);
    printf("A2 Shared memory:      %.4f ms\n", time_shared);
    printf("B  cuSPARSE:           %.4f ms\n", time_cusparse);
    printf("\nSpeedup (shared vs global):    %.2fx\n", time_global / time_shared);
    printf("Speedup (global vs cuSPARSE):  %.2fx\n", time_cusparse / time_global);
    printf("Speedup (shared vs cuSPARSE):  %.2fx\n", time_cusparse / time_shared);

    free(h_u_prev);
    free(h_u_curr);
    free(h_u_next);

    const char* output_dir = "output";
    run_with_snapshots_and_timing(NX, NY, NSTEPS, LAMBDA2, output_dir);
    run_cusparse_timing(NX, NY, NSTEPS, LAMBDA2, output_dir);

    run_scaling_study(output_dir, NSTEPS);

    return 0;
}
