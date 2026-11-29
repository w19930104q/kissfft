#include "kiss_fftndr.h"
#include "_kiss_fft_guts.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(void) {
    int dims[] = {4, 6, 10};
    int ndims = 3;
    int dimprod = 4 * 6 * 10;
    int nrbins = 10/2 + 1;
    int freq_total = 4 * 6 * nrbins;
    int i;

    /* Create forward and inverse plans */
    kiss_fftndr_cfg cfg_fwd = kiss_fftndr_alloc(dims, ndims, 0, NULL, NULL);
    kiss_fftndr_cfg cfg_inv = kiss_fftndr_alloc(dims, ndims, 1, NULL, NULL);

    kiss_fft_scalar *real_in = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);
    kiss_fft_scalar *real_tmp = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);
    kiss_fft_cpx *freq1 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * freq_total);
    kiss_fft_cpx *freq2 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * freq_total);

    /* Fill with known data */
    for (i = 0; i < dimprod; i++)
        real_in[i] = (kiss_fft_scalar)((i % 37) - 18);

    printf("=== Forward → Inverse → Forward cycle ===\n");

    /* First forward */
    kiss_fftndr(cfg_fwd, real_in, freq1);
    printf("Forward 1 complete.\n");

    /* Inverse */
    kiss_fftndri(cfg_inv, freq1, real_tmp);
    printf("Inverse complete.\n");

    /* Scale real_tmp (kissfft inverse doesn't divide by N) */
    double scale = 1.0 / (double)dimprod;
    double max_err = 0;
    for (i = 0; i < dimprod; i++) {
        double err = fabs((double)real_in[i] - (double)real_tmp[i] * scale);
        if (err > max_err) max_err = err;
    }
    printf("Roundtrip spatial max error: %g\n", max_err);

    /* Second forward using SAME forward plan */
    kiss_fftndr(cfg_fwd, real_tmp, freq2);
    printf("Forward 2 complete (reusing fwd plan).\n");

    /* Compare freq1 and freq2 - they should differ by scale factor */
    int mismatches = 0;
    double max_diff = 0;
    for (i = 0; i < freq_total; i++) {
        double scaled_r = (double)freq2[i].r / dimprod;
        double scaled_i = (double)freq2[i].i / dimprod;
        double dr = fabs((double)freq1[i].r - scaled_r);
        double di = fabs((double)freq1[i].i - scaled_i);
        double d = dr > di ? dr : di;
        if (d > max_diff) max_diff = d;
        if (d > 0.01) {
            if (mismatches < 10)
                printf("MISMATCH[%d]: fwd1=(%g,%g) fwd2_scaled=(%g,%g) diff=%g\n",
                       i, (double)freq1[i].r, (double)freq1[i].i, scaled_r, scaled_i, d);
            mismatches++;
        }
    }
    printf("Fwd1 vs scaled(Fwd2): %d / %d mismatches, max_diff=%g  %s\n",
           mismatches, freq_total, max_diff, mismatches ? "FAIL" : "PASS");

    /* Now test: reuse the INVERSE plan twice on freq1 */
    printf("\n=== Inverse plan reuse test ===\n");
    kiss_fft_scalar *real_out1 = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);
    kiss_fft_scalar *real_out2 = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);

    kiss_fftndri(cfg_inv, freq1, real_out1);
    kiss_fftndri(cfg_inv, freq1, real_out2);

    mismatches = 0; max_diff = 0;
    for (i = 0; i < dimprod; i++) {
        double d = fabs((double)real_out1[i] - (double)real_out2[i]);
        if (d > max_diff) max_diff = d;
        if (d > 1e-4) mismatches++;
    }
    printf("Inverse reuse: %d / %d mismatches, max_diff=%g  %s\n",
           mismatches, dimprod, max_diff, mismatches ? "FAIL" : "PASS");

    /* Test: forward plan reuse with different input */
    printf("\n=== Forward plan reuse with different input ===\n");
    kiss_fft_cpx *freq3 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * freq_total);
    kiss_fftndr(cfg_fwd, real_out1, freq3);  /* real_out1 is the inverse output */

    mismatches = 0; max_diff = 0;
    for (i = 0; i < freq_total; i++) {
        double dr = fabs((double)freq1[i].r - (double)freq3[i].r);
        double di = fabs((double)freq1[i].i - (double)freq3[i].i);
        double d = dr > di ? dr : di;
        if (d > max_diff) max_diff = d;
        if (d > 0.1) mismatches++;
    }
    printf("Fwd(fresh) vs Fwd(after_inv_unscaled): %d / %d mismatches, max_diff=%g\n",
           mismatches, freq_total, max_diff);
    printf("(Expected mismatch due to unscaled inverse; this is NORMAL)\n");

    /* Cleanup */
    KISS_FFT_FREE(cfg_fwd);
    KISS_FFT_FREE(cfg_inv);
    free(real_in); free(real_tmp); free(real_out1); free(real_out2);
    free(freq1); free(freq2); free(freq3);

    return 0;
}
