/**
 * @file hicma_parsec_ir_gpu.cu
 * @brief Iterative refinement on one GPU without the host (--ir_gpu_direct 1)
 *
 * Kernels and host wrappers for the phases of the refinement that otherwise
 * run on the host or go through host staging:
 * - before the factorization: the tile norms of F = mu*(D^-1 A D^-1 + c*u*I)
 *   (or of A + c*u*diag(A) without scaling) and the tiles of F themselves,
 *   built from the device copy of the unchanged A and stored in FP32 where
 *   the precision decisions say so (hicma_ir_gpu_tile_norm2,
 *   hicma_ir_gpu_tile_build, called from the GPU tasks of ir_prep_gpu.jdf);
 * - after the factorization: the solves with the factor, which read the FP32
 *   tiles as they are stored and compute in FP64, and the products with the
 *   FP64 copy of A (hicma_ir_gpu_llt_solve, hicma_ir_gpu_l_solve,
 *   hicma_ir_gpu_av), on device pointers of the tiles that PaRSEC holds on the
 *   GPU, between taskpools.
 *
 * Every sum has a fixed order (no atomics), so the results do not change from
 * run to run. The same source builds for CUDA and, with -x hip, for HIP.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
typedef hipStream_t gpuStream_t;
typedef hipError_t gpuError_t;
typedef hipblasHandle_t gpublasHandle_t;
#define gpuSuccess hipSuccess
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemset hipMemset
#define gpuMemcpy hipMemcpy
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuStreamCreateWithFlags hipStreamCreateWithFlags
#define gpuStreamNonBlocking hipStreamNonBlocking
#define gpuStreamDestroy hipStreamDestroy
#define gpuGetLastError hipGetLastError
#define gpuGetErrorString hipGetErrorString
#define gpuSetDevice hipSetDevice
#define gpublasCreate hipblasCreate
#define gpublasDestroy hipblasDestroy
#define gpublasSetStream hipblasSetStream
#define gpublasDtrsv hipblasDtrsv
#define GPUBLAS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define GPUBLAS_LOWER HIPBLAS_FILL_MODE_LOWER
#define GPUBLAS_OP_N HIPBLAS_OP_N
#define GPUBLAS_OP_T HIPBLAS_OP_T
#define GPUBLAS_NON_UNIT HIPBLAS_DIAG_NON_UNIT
#else
#include <cuda_runtime.h>
#include <cublas_v2.h>
typedef cudaStream_t gpuStream_t;
typedef cudaError_t gpuError_t;
typedef cublasHandle_t gpublasHandle_t;
#define gpuSuccess cudaSuccess
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemset cudaMemset
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuStreamCreateWithFlags cudaStreamCreateWithFlags
#define gpuStreamNonBlocking cudaStreamNonBlocking
#define gpuStreamDestroy cudaStreamDestroy
#define gpuGetLastError cudaGetLastError
#define gpuGetErrorString cudaGetErrorString
#define gpuSetDevice cudaSetDevice
#define gpublasCreate cublasCreate
#define gpublasDestroy cublasDestroy
#define gpublasSetStream cublasSetStream
#define gpublasDtrsv cublasDtrsv
#define GPUBLAS_SUCCESS CUBLAS_STATUS_SUCCESS
#define GPUBLAS_LOWER CUBLAS_FILL_MODE_LOWER
#define GPUBLAS_OP_N CUBLAS_OP_N
#define GPUBLAS_OP_T CUBLAS_OP_T
#define GPUBLAS_NON_UNIT CUBLAS_DIAG_NON_UNIT
#endif

#include "hicma_parsec_ir_gpu.h"

#define IR_GPU_THREADS 256          /* threads per block of every kernel */
#define IR_GPU_NORM_BLOCKS 64       /* partial sums per tile norm */

#define IR_GPU_CHECK(call) do {                                                        \
        gpuError_t err_ = (call);                                                      \
        if( gpuSuccess != err_ ) {                                                     \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call,              \
                    gpuGetErrorString(err_));                                          \
            return -1;                                                                 \
        }                                                                              \
    } while(0)

#define IR_GPU_LAUNCH_CHECK() IR_GPU_CHECK(gpuGetLastError())

static inline int ir_rows_host(int i, int NB, int N) { const int r = N - i * NB; return r < NB ? r : NB; }

struct hicma_ir_gpu_s {
    int device, N, NB, NT;
    gpuStream_t stream;
    gpublasHandle_t blas;
    double *d;              /**< sqrt(a_ii), N */
    double *norms;          /**< squared tile norms of F, NT*NT (index n*NT+m) */
    double *partials;       /**< IR_GPU_NORM_BLOCKS partial sums per tile, NT*NT*IR_GPU_NORM_BLOCKS */
    double *x, *y;          /**< vectors, N each */
    void **tab[2];          /**< device tables of tile pointers: 0 the factor, 1 the copy of A */
    void **htab[2];         /**< the same tables on the host */
    double *part;           /**< partial products of A*x, one vector per tile column, NT*N */
    int *f32[2];            /**< 1 where the tile is stored in FP32 */
    int have[2];            /**< 1 once a table is set */
};

/* ------------------------------------------------------------------------ */
/* F from A                                                                 */
/* ------------------------------------------------------------------------ */

/* The entry (gi, gj) of F from the entry v of A, exactly as ir_op_preprocess
 * computes it on the host */
__device__ __forceinline__ double ir_f_entry(double v, int gi, int gj, const double *d,
                                             double mu, double cu, int scale)
{
    if( scale ) return (gi == gj) ? mu * (1.0 + cu) : mu * (v / (d[gi] * d[gj]));
    return (gi == gj) ? v * (1.0 + cu) : v;
}

/* Partial sums of the squares of F's entries over a column range: the whole
 * tile off the diagonal; on a diagonal tile the strictly lower entries twice
 * and the diagonal once, which is the Frobenius norm of the symmetric tile */
__global__ void ir_tile_norm2_partial(const double *A, int ld, int rows, int cols, int diag,
                                      int gi0, int gj0, const double *d, double mu, double cu,
                                      int scale, double *partials)
{
    __shared__ double red[IR_GPU_THREADS];
    double s = 0.0;
    const int per = (cols + gridDim.x - 1) / gridDim.x;
    const int j0 = blockIdx.x * per, j1 = min(cols, j0 + per);
    for( int j = j0; j < j1; j++ ) {
        for( int i = threadIdx.x; i < rows; i += blockDim.x ) {
            if( diag && i < j ) continue;
            double v = ir_f_entry(A[(size_t)j * ld + i], gi0 + i, gj0 + j, d, mu, cu, scale);
            s += (diag && i > j) ? 2.0 * v * v : v * v;
        }
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for( int w = blockDim.x / 2; w > 0; w >>= 1 ) {
        if( threadIdx.x < w ) red[threadIdx.x] += red[threadIdx.x + w];
        __syncthreads();
    }
    if( 0 == threadIdx.x ) partials[blockIdx.x] = red[0];
}

__global__ void ir_sum_partials(const double *partials, int n, double *out)
{
    if( 0 == threadIdx.x && 0 == blockIdx.x ) {
        double s = 0.0;
        for( int i = 0; i < n; i++ ) s += partials[i];
        *out = s;
    }
}

/* F's tile from A's tile; FP32 storage rounds to nearest, as the host
 * conversion does. On a diagonal tile only the lower triangle is written,
 * which is all the factorization reads. */
__global__ void ir_tile_build(const double *A, void *F, int fp32, int ld, int rows, int cols, int diag,
                              int gi0, int gj0, const double *d, double mu, double cu, int scale)
{
    const size_t total = (size_t)rows * cols;
    for( size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < total; k += (size_t)gridDim.x * blockDim.x ) {
        const int i = (int)(k % rows), j = (int)(k / rows);
        if( diag && i < j ) continue;
        const size_t at = (size_t)j * ld + i;
        double v = ir_f_entry(A[at], gi0 + i, gj0 + j, d, mu, cu, scale);
        if( fp32 ) ((float *)F)[at] = (float)v;
        else       ((double *)F)[at] = v;
    }
}

/* ------------------------------------------------------------------------ */
/* Products with tiles stored in FP32 or FP64, computed in FP64              */
/* ------------------------------------------------------------------------ */

template <typename T>
__device__ __forceinline__ double ir_row_dot(const T *L, int ld, int r, int cols, const double *xs)
{
    double acc = 0.0;
    for( int j = 0; j < cols; j++ ) acc += (double)L[(size_t)j * ld + r] * xs[j];
    return acc;
}

template <typename T>
__device__ __forceinline__ double ir_col_dot(const T *L, int ld, int c, int r0, int rows, const double *x)
{
    double acc = 0.0;
    for( int r = r0 + threadIdx.x; r < rows; r += blockDim.x ) acc += (double)L[(size_t)c * ld + r] * x[r];
    return acc;
}

__device__ __forceinline__ double ir_block_sum(double v)
{
    __shared__ double red[IR_GPU_THREADS];
    red[threadIdx.x] = v;
    __syncthreads();
    for( int w = blockDim.x / 2; w > 0; w >>= 1 ) {
        if( threadIdx.x < w ) red[threadIdx.x] += red[threadIdx.x + w];
        __syncthreads();
    }
    double s = red[0];
    __syncthreads();
    return s;
}

__device__ __forceinline__ int ir_rows(int i, int NB, int N) { return min(NB, N - i * NB); }

/* Forward step k: y_i -= L_ik y_k for every i > k. Block (x, y): rows
 * x*blockDim.x.. of tile i = k+1+y. */
__global__ void ir_fwd_update(void *const *tab, const int *f32, int k, int NT, int NB, int N, double *y)
{
    extern __shared__ double xs[];
    const int i = k + 1 + blockIdx.y;
    const int cols = ir_rows(k, NB, N), rows = ir_rows(i, NB, N);
    for( int j = threadIdx.x; j < cols; j += blockDim.x ) xs[j] = y[(size_t)k * NB + j];
    __syncthreads();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if( r >= rows ) return;
    const size_t t = (size_t)k * NT + i;
    const double acc = f32[t] ? ir_row_dot((const float *)tab[t], NB, r, cols, xs)
                              : ir_row_dot((const double *)tab[t], NB, r, cols, xs);
    y[(size_t)i * NB + r] -= acc;
}

/* Backward step k: y_k -= sum_{i>k} L_ik^T y_i. Block c: column c of block k. */
__global__ void ir_bwd_update(void *const *tab, const int *f32, int k, int NT, int NB, int N, double *y)
{
    const int c = blockIdx.x;
    double acc = 0.0;
    for( int i = k + 1; i < NT; i++ ) {
        const size_t t = (size_t)k * NT + i;
        const int rows = ir_rows(i, NB, N);
        const double *yi = y + (size_t)i * NB;
        acc += f32[t] ? ir_col_dot((const float *)tab[t], NB, c, 0, rows, yi)
                      : ir_col_dot((const double *)tab[t], NB, c, 0, rows, yi);
    }
    acc = ir_block_sum(acc);
    if( 0 == threadIdx.x ) y[(size_t)k * NB + c] -= acc;
}

/* A*x with the lower tiles of the symmetric A (FP64), first part, one tile
 * per block row range: part[n*N + m*NB + r] = (A_mn x_n)_r for n < m and
 * (tril(A_mm) x_m)_r for n = m. Block (x, n, m): rows x*blockDim.x.. */
__global__ void ir_av_rows_part(void *const *tab, int NT, int NB, int N, const double *x, double *part)
{
    extern __shared__ double xs[];
    const int n = blockIdx.y, m = blockIdx.z;
    if( n > m ) return;
    const int rows = ir_rows(m, NB, N), cols = ir_rows(n, NB, N);
    for( int j = threadIdx.x; j < cols; j += blockDim.x ) xs[j] = x[(size_t)n * NB + j];
    __syncthreads();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if( r >= rows ) return;
    const double *A = (const double *)tab[(size_t)n * NT + m];
    double acc = 0.0;
    if( n < m ) acc = ir_row_dot(A, NB, r, cols, xs);
    else for( int j = 0; j <= r; j++ ) acc += A[(size_t)j * NB + r] * xs[j];
    part[(size_t)n * N + (size_t)m * NB + r] = acc;
}

/* y_m = sum_{n<=m} part[n][m-th block], in the order of n */
__global__ void ir_av_rows_sum(int NB, int N, const double *part, double *y)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if( g >= N ) return;
    const int m = g / NB;
    double acc = 0.0;
    for( int n = 0; n <= m; n++ ) acc += part[(size_t)n * N + g];
    y[g] = acc;
}

/* Second part: y_n += sum_{m>n} A_mn^T x_m + strictly lower part of A_nn,
 * transposed, times x_n. Block (x, y): column x of block n = y. */
__global__ void ir_av_cols(void *const *tab, int NT, int NB, int N, const double *x, double *y)
{
    const int n = blockIdx.y, c = blockIdx.x;
    if( c >= ir_rows(n, NB, N) ) return;
    double acc = 0.0;
    for( int m = n; m < NT; m++ ) {
        const int rows = ir_rows(m, NB, N);
        const double *A = (const double *)tab[(size_t)n * NT + m];
        acc += ir_col_dot(A, NB, c, (m == n) ? c + 1 : 0, rows, x + (size_t)m * NB);
    }
    acc = ir_block_sum(acc);
    if( 0 == threadIdx.x ) y[(size_t)n * NB + c] += acc;
}

/* ------------------------------------------------------------------------ */
/* Host side                                                                */
/* ------------------------------------------------------------------------ */

extern "C" {

int hicma_ir_gpu_create(hicma_ir_gpu_t **out, int device, int N, int NB, int NT, const double *d)
{
    *out = NULL;
    hicma_ir_gpu_t *g = (hicma_ir_gpu_t *)calloc(1, sizeof(*g));
    if( NULL == g ) return -1;
    g->device = device; g->N = N; g->NB = NB; g->NT = NT;
    const size_t vb = (size_t)N * sizeof(double), tb = (size_t)NT * NT;
    IR_GPU_CHECK(gpuSetDevice(device));
    IR_GPU_CHECK(gpuStreamCreateWithFlags(&g->stream, gpuStreamNonBlocking));
    if( GPUBLAS_SUCCESS != gpublasCreate(&g->blas) || GPUBLAS_SUCCESS != gpublasSetStream(g->blas, g->stream) ) {
        fprintf(stderr, "hicma_ir_gpu_create: no BLAS handle\n");
        return -1;
    }
    IR_GPU_CHECK(gpuMalloc((void **)&g->d, vb));
    IR_GPU_CHECK(gpuMalloc((void **)&g->x, vb));
    IR_GPU_CHECK(gpuMalloc((void **)&g->y, vb));
    IR_GPU_CHECK(gpuMalloc((void **)&g->part, (size_t)NT * vb));
    IR_GPU_CHECK(gpuMalloc((void **)&g->norms, tb * sizeof(double)));
    IR_GPU_CHECK(gpuMalloc((void **)&g->partials, tb * IR_GPU_NORM_BLOCKS * sizeof(double)));
    for( int w = 0; w < 2; w++ ) {
        IR_GPU_CHECK(gpuMalloc((void **)&g->tab[w], tb * sizeof(void *)));
        IR_GPU_CHECK(gpuMalloc((void **)&g->f32[w], tb * sizeof(int)));
        g->htab[w] = (void **)calloc(tb, sizeof(void *));
        if( NULL == g->htab[w] ) return -1;
    }
    IR_GPU_CHECK(gpuMemset(g->norms, 0, tb * sizeof(double)));
    IR_GPU_CHECK(gpuMemcpy(g->d, d, vb, gpuMemcpyHostToDevice));
    *out = g;
    return 0;
}

void hicma_ir_gpu_destroy(hicma_ir_gpu_t *g)
{
    if( NULL == g ) return;
    /* teardown: a failure here changes nothing the caller could act on */
    (void)gpuSetDevice(g->device);
    void *dev[] = { g->d, g->x, g->y, g->part, g->norms, g->partials, g->tab[0], g->tab[1], g->f32[0], g->f32[1] };
    for( size_t i = 0; i < sizeof(dev) / sizeof(dev[0]); i++ ) (void)gpuFree(dev[i]);
    free(g->htab[0]); free(g->htab[1]);
    (void)gpublasDestroy(g->blas);
    (void)gpuStreamDestroy(g->stream);
    free(g);
}

const double *hicma_ir_gpu_dvec(const hicma_ir_gpu_t *g) { return g->d; }

int hicma_ir_gpu_tile_norm2(const hicma_ir_gpu_t *g, const double *A, int rows, int cols, int m, int n,
                            double mu, double cu, int scale, void *stream)
{
    gpuStream_t s = (gpuStream_t)stream;
    const size_t t = (size_t)n * g->NT + m;
    double *part = g->partials + t * IR_GPU_NORM_BLOCKS;
    ir_tile_norm2_partial<<<IR_GPU_NORM_BLOCKS, IR_GPU_THREADS, 0, s>>>(A, g->NB, rows, cols, m == n,
                                                                         m * g->NB, n * g->NB, g->d, mu, cu, scale, part);
    IR_GPU_LAUNCH_CHECK();
    ir_sum_partials<<<1, 1, 0, s>>>(part, IR_GPU_NORM_BLOCKS, g->norms + t);
    IR_GPU_LAUNCH_CHECK();
    return 0;
}

int hicma_ir_gpu_get_norms(const hicma_ir_gpu_t *g, double *sq)
{
    IR_GPU_CHECK(gpuSetDevice(g->device));
    IR_GPU_CHECK(gpuMemcpy(sq, g->norms, (size_t)g->NT * g->NT * sizeof(double), gpuMemcpyDeviceToHost));
    return 0;
}

int hicma_ir_gpu_tile_build(const hicma_ir_gpu_t *g, const double *A, void *F, int fp32, int rows, int cols,
                            int m, int n, double mu, double cu, int scale, void *stream)
{
    const size_t total = (size_t)rows * cols;
    int blocks = (int)((total + IR_GPU_THREADS - 1) / IR_GPU_THREADS);
    if( blocks > 4096 ) blocks = 4096;
    ir_tile_build<<<blocks, IR_GPU_THREADS, 0, (gpuStream_t)stream>>>(A, F, fp32, g->NB, rows, cols, m == n,
                                                                     m * g->NB, n * g->NB, g->d, mu, cu, scale);
    IR_GPU_LAUNCH_CHECK();
    return 0;
}

int hicma_ir_gpu_set_tiles(hicma_ir_gpu_t *g, int which, void *const *ptrs, const int *f32)
{
    const size_t tb = (size_t)g->NT * g->NT;
    IR_GPU_CHECK(gpuSetDevice(g->device));
    IR_GPU_CHECK(gpuMemcpy(g->tab[which], ptrs, tb * sizeof(void *), gpuMemcpyHostToDevice));
    IR_GPU_CHECK(gpuMemcpy(g->f32[which], f32, tb * sizeof(int), gpuMemcpyHostToDevice));
    memcpy(g->htab[which], ptrs, tb * sizeof(void *));
    g->have[which] = 1;
    return 0;
}

static int ir_gpu_fwd(hicma_ir_gpu_t *g, double *y)
{
    const int NT = g->NT, NB = g->NB, N = g->N;
    for( int k = 0; k < NT; k++ ) {
        const double *Lkk = (const double *)g->htab[0][(size_t)k * NT + k];   /* FP64: diagonal tiles always are */
        if( GPUBLAS_SUCCESS != gpublasDtrsv(g->blas, GPUBLAS_LOWER, GPUBLAS_OP_N, GPUBLAS_NON_UNIT,
                                            ir_rows_host(k, NB, N), Lkk, NB, y + (size_t)k * NB, 1) ) {
            fprintf(stderr, "hicma_ir_gpu: trsv failed\n");
            return -1;
        }
        if( k + 1 < NT ) {
            dim3 grid((NB + IR_GPU_THREADS - 1) / IR_GPU_THREADS, NT - k - 1);
            ir_fwd_update<<<grid, IR_GPU_THREADS, NB * sizeof(double), g->stream>>>(g->tab[0], g->f32[0], k, NT, NB, N, y);
            IR_GPU_LAUNCH_CHECK();
        }
    }
    return 0;
}

static int ir_gpu_bwd(hicma_ir_gpu_t *g, double *y)
{
    const int NT = g->NT, NB = g->NB, N = g->N;
    for( int k = NT - 1; k >= 0; k-- ) {
        if( k + 1 < NT ) {
            ir_bwd_update<<<ir_rows_host(k, NB, N), IR_GPU_THREADS, 0, g->stream>>>(g->tab[0], g->f32[0], k, NT, NB, N, y);
            IR_GPU_LAUNCH_CHECK();
        }
        const double *Lkk = (const double *)g->htab[0][(size_t)k * NT + k];   /* FP64: diagonal tiles always are */
        if( GPUBLAS_SUCCESS != gpublasDtrsv(g->blas, GPUBLAS_LOWER, GPUBLAS_OP_T, GPUBLAS_NON_UNIT,
                                            ir_rows_host(k, NB, N), Lkk, NB, y + (size_t)k * NB, 1) ) {
            fprintf(stderr, "hicma_ir_gpu: trsv failed\n");
            return -1;
        }
    }
    return 0;
}

int hicma_ir_gpu_l_solve(hicma_ir_gpu_t *g, int trans, const double *in, double *out)
{
    const size_t vb = (size_t)g->N * sizeof(double);
    if( !g->have[0] ) return -1;
    IR_GPU_CHECK(gpuSetDevice(g->device));
    IR_GPU_CHECK(gpuMemcpyAsync(g->y, in, vb, gpuMemcpyHostToDevice, g->stream));
    if( (trans ? ir_gpu_bwd(g, g->y) : ir_gpu_fwd(g, g->y)) ) return -1;
    IR_GPU_CHECK(gpuMemcpyAsync(out, g->y, vb, gpuMemcpyDeviceToHost, g->stream));
    IR_GPU_CHECK(gpuStreamSynchronize(g->stream));
    return 0;
}

int hicma_ir_gpu_llt_solve(hicma_ir_gpu_t *g, const double *in, double *out)
{
    const size_t vb = (size_t)g->N * sizeof(double);
    if( !g->have[0] ) return -1;
    IR_GPU_CHECK(gpuSetDevice(g->device));
    IR_GPU_CHECK(gpuMemcpyAsync(g->y, in, vb, gpuMemcpyHostToDevice, g->stream));
    if( ir_gpu_fwd(g, g->y) || ir_gpu_bwd(g, g->y) ) return -1;
    IR_GPU_CHECK(gpuMemcpyAsync(out, g->y, vb, gpuMemcpyDeviceToHost, g->stream));
    IR_GPU_CHECK(gpuStreamSynchronize(g->stream));
    return 0;
}

int hicma_ir_gpu_av(hicma_ir_gpu_t *g, const double *in, double *out)
{
    const int NT = g->NT, NB = g->NB, N = g->N;
    const size_t vb = (size_t)N * sizeof(double);
    if( !g->have[1] ) return -1;
    IR_GPU_CHECK(gpuSetDevice(g->device));
    IR_GPU_CHECK(gpuMemcpyAsync(g->x, in, vb, gpuMemcpyHostToDevice, g->stream));
    dim3 grid_r((NB + IR_GPU_THREADS - 1) / IR_GPU_THREADS, NT, NT);
    ir_av_rows_part<<<grid_r, IR_GPU_THREADS, NB * sizeof(double), g->stream>>>(g->tab[1], NT, NB, N, g->x, g->part);
    IR_GPU_LAUNCH_CHECK();
    ir_av_rows_sum<<<(N + IR_GPU_THREADS - 1) / IR_GPU_THREADS, IR_GPU_THREADS, 0, g->stream>>>(NB, N, g->part, g->y);
    IR_GPU_LAUNCH_CHECK();
    dim3 grid_c(NB, NT);
    ir_av_cols<<<grid_c, IR_GPU_THREADS, 0, g->stream>>>(g->tab[1], NT, NB, N, g->x, g->y);
    IR_GPU_LAUNCH_CHECK();
    IR_GPU_CHECK(gpuMemcpyAsync(out, g->y, vb, gpuMemcpyDeviceToHost, g->stream));
    IR_GPU_CHECK(gpuStreamSynchronize(g->stream));
    return 0;
}

} /* extern "C" */
