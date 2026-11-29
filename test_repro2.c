#include "kiss_fftnd.h"
#include "_kiss_fft_guts.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(void) {
    int dims[] = {4, 6, 10};
    int ndims = 3;
    int dimprod = 4 * 6 * 10;
    int i;

    printf("=== Test A: inverse, in-place (fin==fout), reuse ===\n");
    {
        kiss_fftnd_cfg cfg = kiss_fftnd_alloc(dims, ndims, 1, NULL, NULL);
        kiss_fft_cpx *buf1 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fft_cpx *buf2 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);

        /* First in-place run */
        for (i = 0; i < dimprod; i++) {
            buf1[i].r = (float)(i + 1);
            buf1[i].i = (float)(-(i + 1));
        }
        kiss_fftnd(cfg, buf1, buf1);  /* in-place */
        printf("Run1 (in-place) complete.\n");

        /* Second in-place run on fresh input */
        for (i = 0; i < dimprod; i++) {
            buf2[i].r = (float)(i + 1);
            buf2[i].i = (float)(-(i + 1));
        }
        kiss_fftnd(cfg, buf2, buf2);  /* in-place */
        printf("Run2 (in-place) complete.\n");

        int mismatches = 0;
        for (i = 0; i < dimprod; i++) {
            double dr = fabs((double)buf1[i].r - (double)buf2[i].r);
            double di = fabs((double)buf1[i].i - (double)buf2[i].i);
            if (dr > 1e-5 || di > 1e-5) {
                if (mismatches < 10)
                    printf("MISMATCH[%d]: (%g,%g) vs (%g,%g)\n", i,
                           (double)buf1[i].r, (double)buf1[i].i,
                           (double)buf2[i].r, (double)buf2[i].i);
                mismatches++;
            }
        }
        printf("In-place mismatches: %d / %d  %s\n", mismatches, dimprod,
               mismatches ? "FAIL" : "PASS");
        KISS_FFT_FREE(cfg);
        free(buf1); free(buf2);
    }

    printf("\n=== Test B: forward, out-of-place, then inverse on same plan ===\n");
    {
        /* Use the same plan for both forward and inverse? No - each plan
           has a fixed inverse flag. Let's test consecutive forward calls. */
        kiss_fftnd_cfg cfg = kiss_fftnd_alloc(dims, ndims, 0, NULL, NULL);
        kiss_fft_cpx *fin  = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fft_cpx *fout1 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fft_cpx *fout2 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);

        for (i = 0; i < dimprod; i++) {
            fin[i].r = (float)(i % 10 + 1);
            fin[i].i = (float)(-(i % 7 + 1));
        }
        kiss_fftnd(cfg, fin, fout1);
        kiss_fftnd(cfg, fin, fout2);

        int mismatches = 0;
        for (i = 0; i < dimprod; i++) {
            double dr = fabs((double)fout1[i].r - (double)fout2[i].r);
            double di = fabs((double)fout1[i].i - (double)fout2[i].i);
            if (dr > 1e-5 || di > 1e-5) {
                if (mismatches < 10)
                    printf("MISMATCH[%d]: (%g,%g) vs (%g,%g)\n", i,
                           (double)fout1[i].r, (double)fout1[i].i,
                           (double)fout2[i].r, (double)fout2[i].i);
                mismatches++;
            }
        }
        printf("Forward reuse mismatches: %d / %d  %s\n", mismatches, dimprod,
               mismatches ? "FAIL" : "PASS");
        KISS_FFT_FREE(cfg);
        free(fin); free(fout1); free(fout2);
    }

    printf("\n=== Test C: inverse then forward roundtrip check ===\n");
    {
        kiss_fftnd_cfg cfg_inv = kiss_fftnd_alloc(dims, ndims, 1, NULL, NULL);
        kiss_fftnd_cfg cfg_fwd = kiss_fftnd_alloc(dims, ndims, 0, NULL, NULL);
        kiss_fft_cpx *orig = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fft_cpx *freq = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fft_cpx *back = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);

        for (i = 0; i < dimprod; i++) {
            orig[i].r = (float)(i % 10 + 1);
            orig[i].i = (float)(-(i % 7 + 1));
        }
        kiss_fftnd(cfg_fwd, orig, freq);
        kiss_fftnd(cfg_inv, freq, back);

        /* scale back by dimprod */
        double scale = 1.0 / dimprod;
        int mismatches = 0;
        double max_err = 0;
        for (i = 0; i < dimprod; i++) {
            double dr = fabs((double)orig[i].r - (double)back[i].r * scale);
            double di = fabs((double)orig[i].i - (double)back[i].i * scale);
            double err = dr > di ? dr : di;
            if (err > max_err) max_err = err;
            if (err > 1e-5) mismatches++;
        }
        printf("Roundtrip max error: %g, mismatches (>1e-5): %d / %d  %s\n",
               max_err, mismatches, dimprod, mismatches ? "FAIL" : "PASS");

        /* Now run inverse again with same plan and same input */
        kiss_fft_cpx *back2 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fftnd(cfg_inv, freq, back2);
        mismatches = 0;
        for (i = 0; i < dimprod; i++) {
            double dr = fabs((double)back[i].r - (double)back2[i].r);
            double di = fabs((double)back[i].i - (double)back2[i].i);
            if (dr > 1e-5 || di > 1e-5) mismatches++;
        }
        printf("Inverse reuse after forward: mismatches: %d / %d  %s\n",
               mismatches, dimprod, mismatches ? "FAIL" : "PASS");

        KISS_FFT_FREE(cfg_inv);
        KISS_FFT_FREE(cfg_fwd);
        free(orig); free(freq); free(back); free(back2);
    }

    return 0;
}
