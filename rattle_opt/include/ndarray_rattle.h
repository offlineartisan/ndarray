#ifndef NDARRAY_RATTLE_H
#define NDARRAY_RATTLE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Baseline scalar 8-way unrolled f64 dot product (models ndarray::numeric_util::unrolled_dot).
 * Preconditions:
 *   - xs_ptr != NULL if xs_len > 0; ys_ptr != NULL if ys_len > 0
 *   - n <= xs_len && n <= ys_len
 */
double ndarray_rattle_dot_f64_base(
    const double *xs_ptr, size_t xs_len,
    const double *ys_ptr, size_t ys_len,
    size_t n);

/*
 * Baseline scalar 8-way unrolled f32 dot product (models ndarray::numeric_util::unrolled_dot).
 * Preconditions:
 *   - xs_ptr != NULL if xs_len > 0; ys_ptr != NULL if ys_len > 0
 *   - n <= xs_len && n <= ys_len
 */
float ndarray_rattle_dot_f32_base(
    const float *xs_ptr, size_t xs_len,
    const float *ys_ptr, size_t ys_len,
    size_t n);

/*
 * Optimized 4-way AVX2+FMA f64x4 dot product with 4-lane remainder and scalar FMA tail.
 * Preconditions:
 *   - xs_ptr != NULL if xs_len > 0; ys_ptr != NULL if ys_len > 0
 *   - n <= xs_len && n <= ys_len
 */
double ndarray_rattle_dot_f64_opt(
    const double *xs_ptr, size_t xs_len,
    const double *ys_ptr, size_t ys_len,
    size_t n);

/*
 * Fused 4-element f64 dot product delegating to dsp_core::dot4_fma64.
 * Preconditions:
 *   - xs_ptr != NULL && ys_ptr != NULL
 *   - xs_len >= 4 && ys_len >= 4
 */
double ndarray_rattle_dot4_f64_opt(
    const double *xs_ptr, size_t xs_len,
    const double *ys_ptr, size_t ys_len);

/*
 * Optimized 4-way AVX2+FMA f32x8 dot product with 8-lane remainder and scalar FMA tail.
 * Preconditions:
 *   - xs_ptr != NULL if xs_len > 0; ys_ptr != NULL if ys_len > 0
 *   - n <= xs_len && n <= ys_len
 */
float ndarray_rattle_dot_f32_opt(
    const float *xs_ptr, size_t xs_len,
    const float *ys_ptr, size_t ys_len,
    size_t n);

#ifdef __cplusplus
}
#endif

#endif /* NDARRAY_RATTLE_H */
