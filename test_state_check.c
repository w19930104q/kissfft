#include "kiss_fftnd.h"
#include "_kiss_fft_guts.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Access internal struct - redefine from kiss_fftnd.c */
struct kiss_fftnd_state{
    int dimprod;
    int ndims; 
    int *dims;
    kiss_fft_cfg *states;
    kiss_fft_cpx * tmpbuf;
};

int main(void) {
    int dims[] = {4, 6, 10};
    int ndims = 3;
    int dimprod = 240;
    int i;

    kiss_fftnd_cfg cfg = kiss_fftnd_alloc(dims, ndims, 1, NULL, NULL);
    if (!cfg) return 1;

    printf("=== Checking plan state before/after calls ===\n\n");

    /* Snapshot before */
    int dimprod_before = cfg->dimprod;
    int ndims_before = cfg->ndims;
    int dims_before[3] = {cfg->dims[0], cfg->dims[1], cfg->dims[2]};
    int states_nfft_before[3];
    int states_inverse_before[3];
    int states_factors0_before[3];  /* first factor */
    void *states_ptr_before[3];
    void *tmpbuf_before = cfg->tmpbuf;

    for (i = 0; i < 3; i++) {
        states_nfft_before[i] = cfg->states[i]->nfft;
        states_inverse_before[i] = cfg->states[i]->inverse;
        states_factors0_before[i] = cfg->states[i]->factors[0];
        states_ptr_before[i] = cfg->states[i];
    }

    kiss_fft_cpx *buf = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
    kiss_fft_cpx *out = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);

    for (i = 0; i < dimprod; i++) {
        buf[i].r = (float)(i + 1);
        buf[i].i = (float)(-(i + 1));
    }

    /* First call */
    kiss_fftnd(cfg, buf, out);
    printf("After call 1:\n");
    printf("  dimprod: %d (was %d) %s\n", cfg->dimprod, dimprod_before,
           cfg->dimprod == dimprod_before ? "OK" : "CHANGED!");
    printf("  ndims: %d (was %d) %s\n", cfg->ndims, ndims_before,
           cfg->ndims == ndims_before ? "OK" : "CHANGED!");
    for (i = 0; i < 3; i++) {
        printf("  dims[%d]: %d (was %d) %s\n", i, cfg->dims[i], dims_before[i],
               cfg->dims[i] == dims_before[i] ? "OK" : "CHANGED!");
    }
    for (i = 0; i < 3; i++) {
        printf("  states[%d]->nfft: %d (was %d) %s\n", i,
               cfg->states[i]->nfft, states_nfft_before[i],
               cfg->states[i]->nfft == states_nfft_before[i] ? "OK" : "CHANGED!");
        printf("  states[%d]->inverse: %d (was %d) %s\n", i,
               cfg->states[i]->inverse, states_inverse_before[i],
               cfg->states[i]->inverse == states_inverse_before[i] ? "OK" : "CHANGED!");
        printf("  states[%d]->factors[0]: %d (was %d) %s\n", i,
               cfg->states[i]->factors[0], states_factors0_before[i],
               cfg->states[i]->factors[0] == states_factors0_before[i] ? "OK" : "CHANGED!");
        printf("  states[%d] pointer: %p (was %p) %s\n", i,
               (void*)cfg->states[i], states_ptr_before[i],
               cfg->states[i] == states_ptr_before[i] ? "OK" : "CHANGED!");
    }
    printf("  tmpbuf: %p (was %p) %s\n",
           (void*)cfg->tmpbuf, tmpbuf_before,
           cfg->tmpbuf == tmpbuf_before ? "OK" : "CHANGED!");

    /* Second call - same input */
    printf("\nAfter call 2:\n");
    kiss_fftnd(cfg, buf, out);
    printf("  dimprod: %d %s\n", cfg->dimprod,
           cfg->dimprod == dimprod_before ? "OK" : "CHANGED!");
    printf("  ndims: %d %s\n", cfg->ndims,
           cfg->ndims == ndims_before ? "OK" : "CHANGED!");
    for (i = 0; i < 3; i++) {
        printf("  dims[%d]: %d %s, states[%d]->nfft: %d %s, factors[0]: %d %s\n",
               i, cfg->dims[i],
               cfg->dims[i] == dims_before[i] ? "OK" : "CHANGED!",
               i, cfg->states[i]->nfft,
               cfg->states[i]->nfft == states_nfft_before[i] ? "OK" : "CHANGED!",
               cfg->states[i]->factors[0],
               cfg->states[i]->factors[0] == states_factors0_before[i] ? "OK" : "CHANGED!");
    }

    /* Also print the full factors arrays */
    printf("\n=== Full factors arrays ===\n");
    for (i = 0; i < 3; i++) {
        printf("states[%d] (nfft=%d) factors: ", i, cfg->states[i]->nfft);
        int *f = cfg->states[i]->factors;
        int total = 0;
        while (1) {
            int p = *f++;
            int m = *f++;
            printf("[%d,%d] ", p, m);
            if (m <= 1) break;
            total++;
        }
        printf("\n");
    }

    KISS_FFT_FREE(cfg);
    free(buf);
    free(out);

    return 0;
}
