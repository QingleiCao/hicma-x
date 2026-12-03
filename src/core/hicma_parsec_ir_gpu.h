/**
 * @file hicma_parsec_ir_gpu.h
 * @brief Iterative refinement on one GPU without the host (--ir_gpu_direct 1)
 *
 * See hicma_parsec_ir_gpu.cu. Tile (m, n) of the lower triangle has index
 * n*NT + m in every table, as norm_tile does; tiles are square with leading
 * dimension NB.
 */
#ifndef HICMA_PARSEC_IR_GPU_H
#define HICMA_PARSEC_IR_GPU_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hicma_ir_gpu_s hicma_ir_gpu_t;

/** @brief Stream, BLAS handle and work arrays on the GPU device (native index); d = sqrt(a_ii), N values */
int hicma_ir_gpu_create(hicma_ir_gpu_t **g, int device, int N, int NB, int NT, const double *d);
void hicma_ir_gpu_destroy(hicma_ir_gpu_t *g);

/** @brief Device copy of d */
const double *hicma_ir_gpu_dvec(const hicma_ir_gpu_t *g);

/**
 * @brief Squared Frobenius norm of tile (m, n) of F from tile (m, n) of A (FP64,
 *        device), into the device array that hicma_ir_gpu_get_norms reads;
 *        a diagonal tile counts its strictly lower part twice. Asynchronous on stream.
 */
int hicma_ir_gpu_tile_norm2(const hicma_ir_gpu_t *g, const double *A, int rows, int cols, int m, int n,
                            double mu, double cu, int scale, void *stream);

/** @brief The squared tile norms, NT*NT doubles (0 above the diagonal) */
int hicma_ir_gpu_get_norms(const hicma_ir_gpu_t *g, double *sq);

/**
 * @brief Tile (m, n) of F from tile (m, n) of A into F, in FP32 (rounded to
 *        nearest) if fp32, else FP64; lower triangle only on a diagonal tile.
 *        Asynchronous on stream.
 */
int hicma_ir_gpu_tile_build(const hicma_ir_gpu_t *g, const double *A, void *F, int fp32, int rows, int cols,
                            int m, int n, double mu, double cu, int scale, void *stream);

/**
 * @brief Device pointers of the lower tiles: which = 0 the factor (f32[t] = 1
 *        for a tile stored in FP32; diagonal tiles are FP64), which = 1 the
 *        FP64 copy of A (f32 all 0). Both tables have NT*NT entries.
 */
int hicma_ir_gpu_set_tiles(hicma_ir_gpu_t *g, int which, void *const *ptrs, const int *f32);

/** @brief out = L^-1 in (trans = 0) or L^-T in (trans = 1); host vectors of N doubles */
int hicma_ir_gpu_l_solve(hicma_ir_gpu_t *g, int trans, const double *in, double *out);

/** @brief out = (L L^T)^-1 in */
int hicma_ir_gpu_llt_solve(hicma_ir_gpu_t *g, const double *in, double *out);

/** @brief out = A in with the copy of A */
int hicma_ir_gpu_av(hicma_ir_gpu_t *g, const double *in, double *out);

#ifdef __cplusplus
}
#endif

#endif /* HICMA_PARSEC_IR_GPU_H */
