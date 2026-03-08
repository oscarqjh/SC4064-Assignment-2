/*
 * Block size sweep: tests 8x8, 16x16, 32x32 on domain sizes L=1,2,4,8
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

static const double C  = 1.0;
static const double DX = 0.01;
static const double DY = 0.01;
static const double DT = 0.005;
static const double LAMBDA2 = (C * C * DT * DT) / (DX * DY);

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); exit(EXIT_FAILURE); } } while(0)

__global__ void wave_stencil(const double* __restrict__ u_curr,
                             const double* __restrict__ u_prev,
                             double* __restrict__ u_next,
                             int nx, int ny, double lambda2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        int idx = j * nx + i;
        u_next[idx] = 2.0 * u_curr[idx] - u_prev[idx]
                    + lambda2 * (u_curr[idx+1] + u_curr[idx-1]
                               + u_curr[idx+nx] + u_curr[idx-nx]
                               - 4.0 * u_curr[idx]);
    }
}

void initialize(double* u, int nx, int ny) {
    for (int j = 0; j < ny; j++)
        for (int i = 0; i < nx; i++)
            u[j * nx + i] = sin(M_PI * i * DX) * sin(M_PI * j * DY);
}

int main() {
    int block_sizes[] = {8, 16, 32};
    double domain_sizes[] = {1.0, 2.0, 4.0, 8.0};
    int nsteps = 200;

    printf("block_size,L,nx,ny,interior_points,total_time_ms,time_per_step_us,bandwidth_gb_s\n");

    for (int di = 0; di < 4; di++) {
        double L = domain_sizes[di];
        int nx = (int)(L / DX) + 1;
        int ny = (int)(L / DY) + 1;
        int N = nx * ny;
        long long interior = (long long)(nx-2) * (ny-2);
        size_t bytes = N * sizeof(double);

        double* h_u = (double*)malloc(bytes);
        initialize(h_u, nx, ny);

        double *d_prev, *d_curr, *d_next;
        CUDA_CHECK(cudaMalloc(&d_prev, bytes));
        CUDA_CHECK(cudaMalloc(&d_curr, bytes));
        CUDA_CHECK(cudaMalloc(&d_next, bytes));

        for (int bi = 0; bi < 3; bi++) {
            int bs = block_sizes[bi];
            dim3 block(bs, bs);
            dim3 grid((nx + bs - 1) / bs, (ny + bs - 1) / bs);

            CUDA_CHECK(cudaMemcpy(d_prev, h_u, bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_curr, h_u, bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_next, 0, bytes));

            // warmup
            wave_stencil<<<grid, block>>>(d_curr, d_prev, d_next, nx, ny, LAMBDA2);
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemcpy(d_prev, h_u, bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_curr, h_u, bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_next, 0, bytes));

            cudaEvent_t start, stop;
            CUDA_CHECK(cudaEventCreate(&start));
            CUDA_CHECK(cudaEventCreate(&stop));
            CUDA_CHECK(cudaEventRecord(start));

            for (int s = 0; s < nsteps; s++) {
                wave_stencil<<<grid, block>>>(d_curr, d_prev, d_next, nx, ny, LAMBDA2);
                double* tmp = d_prev; d_prev = d_curr; d_curr = d_next; d_next = tmp;
            }

            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            double bw = (48.0 * interior * nsteps) / ((ms / 1000.0) * 1e9);

            printf("%d,%.0f,%d,%d,%lld,%.4f,%.4f,%.2f\n",
                   bs, L, nx, ny, interior, ms,
                   (ms * 1000.0) / nsteps, bw);

            CUDA_CHECK(cudaEventDestroy(start));
            CUDA_CHECK(cudaEventDestroy(stop));
        }

        CUDA_CHECK(cudaFree(d_prev));
        CUDA_CHECK(cudaFree(d_curr));
        CUDA_CHECK(cudaFree(d_next));
        free(h_u);
    }
    return 0;
}
