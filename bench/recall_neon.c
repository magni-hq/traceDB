// Apple Silicon. One 32-value block per scale, no expanded document matrix.
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

void scan_q8(const int8_t *q, const __fp16 *scale, const float *x,
             float *out, size_t rows, size_t blocks) {
    for (size_t i = 0; i < rows; i++) {
        float32x4_t sum = vdupq_n_f32(0);
        for (size_t b = 0; b < blocks; b++) {
            float32x4_t dot = vdupq_n_f32(0);
            for (size_t j = 0; j < 32; j += 8) {
                int16x8_t v = vmovl_s8(vld1_s8(q + j));
                const float *p = x + 32*b + j;
                dot = vfmaq_f32(dot, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), vld1q_f32(p));
                dot = vfmaq_f32(dot, vcvtq_f32_s32(vmovl_high_s16(v)), vld1q_f32(p+4));
            }
            sum = vfmaq_n_f32(sum, dot, *scale++);
            q += 32;
        }
        out[i] = vaddvq_f32(sum);
    }
}
