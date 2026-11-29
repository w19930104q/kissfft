#include "kiss_fftndr.h"
#include "_kiss_fft_guts.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(void) {
    int dims[] = {4, 6, 10};
    int ndims = 3;
    int dimprod = 4 * 6 * 10; /* 240 real samples */
    int nrbins = 10/2 + 1;     /* 6 */
    int freq_total = 4 * 6 * nrbins; /* 144 complex = 4*6*6 */
    int i;

    printf("=== Test: kiss_fftndr, forward twice, same plan ===\n");

    /* Forward (real->complex) */
    kiss_fftndr_cfg cfg_fwd = kiss_fftndr_alloc(dims, ndims, 0, NULL, NULL);
    if (!cfg_fwd) { fprintf(stderr, "alloc fwd failed\n"); return 1; }

    kiss_fft_scalar *real_in = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);
    kiss_fft_cpx *freq1 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * freq_total);
    kiss_fft_cpx *freq2 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * freq_total);

    for (i = 0; i < dimprod; i++)
        real_in[i] = (kiss_fft_scalar)((i % 37) - 18);

    kiss_fftndr(cfg_fwd, real_in, freq1);
    printf("Forward run 1 complete.\n");

    kiss_fftndr(cfg_fwd, real_in, freq2);
    printf("Forward run 2 complete.\n");

    int mismatches = 0;
    double max_diff = 0;
    for (i = 0; i < freq_total; i++) {
        double dr = fabs((double)freq1[i].r - (double)freq2[i].r);
        double di = fabs((double)freq1[i].i - (double)freq2[i].i);
        if (dr > max_diff) max_diff = dr;
        if (di > max_diff) max_diff = di;
        if (dr > 1e-5 || di > 1e-5) {
            if (mismatches < 10)
                printf("MISMATCH[%d]: (%g,%g) vs (%g,%g)\n", i,
                    (double)freq1[i].r, (double)freq1[i].i,
                    (double)freq2[i].r, (double)freq2[i].i);
            mismatches++;
        }
    }
    printf("Forward reuse: %d / %d mismatches, max_diff=%g  %s\n",
           mismatches, freq_total, max_diff, mismatches ? "FAIL" : "PASS");

    KISS_FFT_FREE(cfg_fwd);

    printf("\n=== Test: kiss_fftndr, inverse twice, same plan ===\n");

    kiss_fftndr_cfg cfg_inv = kiss_fftndr_alloc(dims, ndims, 1, NULL, NULL);
    if (!cfg_inv) { fprintf(stderr, "alloc inv failed\n"); return 1; }

    kiss_fft_scalar *real_out1 = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);
    kiss_fft_scalar *real_out2 = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);

    /* Use freq1 as input for inverse */
    kiss_fftndri(cfg_inv, freq1, real_out1);
    printf("Inverse run 1 complete.\n");
    kiss_fftndri(cfg_inv, freq1, real_out2);
    printf("Inverse run 2 complete.\n");

    mismatches = 0;
    max_diff = 0;
    for (i = 0; i < dimprod; i++) {
        double d = fabs((double)real_out1[i] - (double)real_out2[i]);
        if (d > max_diff) max_diff = d;
        if (d > 1e-4) {
            if (mismatches < 10)
                printf("MISMATCH[%d]: %g vs %g\n", i,
                    (double)real_out1[i], (double)real_out2[i]);
            mismatches++;
        }
    }
    printf("Inverse reuse: %d / %d mismatches, max_diff=%g  %s\n",
           mismatches, dimprod, max_diff, mismatches ? "FAIL" : "PASS");

    printf("\n=== Test: roundtrip: forward -> inverse -> forward, compare forwards ===\n");

    /* forward again with freq1's plan (already freed, need new) */
    kiss_fftndr_cfg cfg_fwd2 = kiss_fftndr_alloc(dims, ndims, 0, NULL, NULL);
    kiss_fft_cpx *freq3 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * freq_total);

    /* reconstruct real from inverse */
    kiss_fftndr(cfg_fwd2, real_out1, freq3);

    mismatches = 0;
    max_diff = 0;
    for (i = 0; i < freq_total; i++) {
        double dr = fabs((double)freq1[i].r - (double)freq3[i].r);
        double di = fabs((double)freq1[i].i - (double)freq3[i].i);
        if (dr > max_diff) max_diff = dr;
        if (di > max_diff) max_diff = di;
        if (dr > 1e-3 || di > 1e-3) {
            if (mismatches < 10)
                printf("MISMATCH[%d]: (%g,%g) vs (%g,%g)\n", i,
                    (double)freq1[i].r, (double)freq1[i].i,
                    (double)freq3[i].r, (double)freq3[i].i);
            mismatches++;
        }
    }
    printf("Fwd1 vs Fwd(after inv): %d / %d mismatches, max_diff=%g  %s\n",
           mismatches, freq_total, max_diff, mismatches ? "FAIL" : "PASS");

    KISS_FFT_FREE(cfg_inv);
    KISS_FFT_FREE(cfg_fwd2);
    free(real_in); free(real_out1); free(real_out2);
    free(freq1); free(freq2); free(freq3);

    return 0;
}
