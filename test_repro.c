#include "kiss_fftnd.h"
#include "_kiss_fft_guts.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(void) {
    int dims[] = {4, 6, 10};
    int ndims = 3;
    int dimprod = 4 * 6 * 10; /* 240 */
    int i;

    printf("=== Test: plan=4x6x10, inverse=on, reuse same plan twice ===\n\n");

    /* Allocate plan */
    kiss_fftnd_cfg cfg = kiss_fftnd_alloc(dims, ndims, 1, NULL, NULL);
    if (!cfg) {
        fprintf(stderr, "Failed to allocate plan\n");
        return 1;
    }
    printf("Plan allocated successfully.\n");
    printf("Dims: %d x %d x %d, dimprod=%d\n", dims[0], dims[1], dims[2], dimprod);

    /* Allocate input/output buffers */
    kiss_fft_cpx *fin  = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
    kiss_fft_cpx *fout1 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
    kiss_fft_cpx *fout2 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);

    /* Fill input with a known pattern: index-based */
    for (i = 0; i < dimprod; i++) {
        fin[i].r = (float)(i + 1);
        fin[i].i = (float)(-(i + 1));
    }

    /* First run */
    kiss_fftnd(cfg, fin, fout1);
    printf("First run complete.\n");

    /* Second run - reuse same plan */
    kiss_fftnd(cfg, fin, fout2);
    printf("Second run complete.\n");

    /* Compare results element by element */
    int mismatches = 0;
    double max_diff_r = 0.0, max_diff_i = 0.0;
    for (i = 0; i < dimprod; i++) {
        double dr = fabs((double)fout1[i].r - (double)fout2[i].r);
        double di = fabs((double)fout1[i].i - (double)fout2[i].i);
        if (dr > max_diff_r) max_diff_r = dr;
        if (di > max_diff_i) max_diff_i = di;
        if (dr > 1e-5 || di > 1e-5) {
            if (mismatches < 20) {
                printf("MISMATCH[%d]: run1=(%g,%g) run2=(%g,%g) diff=(%g,%g)\n",
                       i, (double)fout1[i].r, (double)fout1[i].i,
                       (double)fout2[i].r, (double)fout2[i].i, dr, di);
            }
            mismatches++;
        }
    }

    printf("\nTotal mismatches (tol=1e-5): %d / %d\n", mismatches, dimprod);
    printf("Max diff: r=%g i=%g\n", max_diff_r, max_diff_i);

    if (mismatches == 0) {
        printf("PASS: Same plan produces identical results on both runs.\n");
    } else {
        printf("FAIL: Same plan produces DIFFERENT results.\n");
    }

    /* First few elements */
    printf("\nFirst 10 elements of run1 (inverse FFT):\n");
    for (i = 0; i < 10; i++) {
        printf("  [%d] = (%12.6f, %12.6f)\n", i, (double)fout1[i].r, (double)fout1[i].i);
    }

    /* Destroy plan */
    KISS_FFT_FREE(cfg);
    printf("\nPlan destroyed.\n");

    free(fin);
    free(fout1);
    free(fout2);

    /* ---- Now test forward direction ---- */
    printf("\n=== Test: plan=4x6x10, inverse=off (forward), reuse same plan twice ===\n\n");

    cfg = kiss_fftnd_alloc(dims, ndims, 0, NULL, NULL);
    if (!cfg) {
        fprintf(stderr, "Failed to allocate forward plan\n");
        return 1;
    }

    fin  = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
    fout1 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
    fout2 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);

    for (i = 0; i < dimprod; i++) {
        fin[i].r = (float)(i + 1);
        fin[i].i = (float)(-(i + 1));
    }

    kiss_fftnd(cfg, fin, fout1);
    printf("First forward run complete.\n");
    kiss_fftnd(cfg, fin, fout2);
    printf("Second forward run complete.\n");

    mismatches = 0;
    max_diff_r = 0.0; max_diff_i = 0.0;
    for (i = 0; i < dimprod; i++) {
        double dr = fabs((double)fout1[i].r - (double)fout2[i].r);
        double di = fabs((double)fout1[i].i - (double)fout2[i].i);
        if (dr > max_diff_r) max_diff_r = dr;
        if (di > max_diff_i) max_diff_i = di;
        if (dr > 1e-5 || di > 1e-5) {
            if (mismatches < 20) {
                printf("MISMATCH[%d]: run1=(%g,%g) run2=(%g,%g) diff=(%g,%g)\n",
                       i, (double)fout1[i].r, (double)fout1[i].i,
                       (double)fout2[i].r, (double)fout2[i].i, dr, di);
            }
            mismatches++;
        }
    }

    printf("\nTotal mismatches (tol=1e-5): %d / %d\n", mismatches, dimprod);
    printf("Max diff: r=%g i=%g\n", max_diff_r, max_diff_i);

    if (mismatches == 0) {
        printf("PASS (forward): Same plan produces identical results.\n");
    } else {
        printf("FAIL (forward): Same plan produces DIFFERENT results.\n");
    }

    KISS_FFT_FREE(cfg);
    free(fin);
    free(fout1);
    free(fout2);

    return (mismatches > 0) ? 1 : 0;
}
