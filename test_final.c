/*
 * Test: "多维计划复用后维度顺序和临时因子属于当前变换"
 *
 * Verifies that:
 * 1. Same plan (kiss_fftnd) produces identical results on repeated calls
 *    with the same input, both forward and inverse.
 * 2. Same plan (kiss_fftndr) produces identical results on repeated calls.
 * 3. Plan destruction via kiss_fftnd_free leaves no issues.
 * 4. Plan state (dims, factors) is unchanged between calls.
 */

#include "kiss_fftnd.h"
#include "kiss_fftndr.h"
#include "_kiss_fft_guts.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Access internal struct for state verification */
struct kiss_fftnd_state{
    int dimprod;
    int ndims; 
    int *dims;
    kiss_fft_cfg *states;
    kiss_fft_cpx * tmpbuf;
};

static int failures = 0;

static void fail(const char *msg) {
    printf("FAIL: %s\n", msg);
    failures++;
}

int main(void) {
    int dims[] = {4, 6, 10};
    int ndims = 3;
    int dimprod = 4 * 6 * 10;
    int i;

    printf("=== Site: 多维计划复用后维度顺序和临时因子属于当前变换 ===\n\n");

    /* ---- Test 1: kiss_fftnd forward plan reuse ---- */
    printf("--- Test 1: kiss_fftnd forward (inverse=0), reuse twice ---\n");
    {
        kiss_fftnd_cfg cfg = kiss_fftnd_alloc(dims, ndims, 0, NULL, NULL);
        if (!cfg) { fail("alloc forward plan"); return 1; }

        kiss_fft_cpx *fin  = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fft_cpx *fout1 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fft_cpx *fout2 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);

        for (i = 0; i < dimprod; i++) {
            fin[i].r = (float)((i * 7 + 3) % 101 - 50);
            fin[i].i = (float)((i * 13 + 11) % 97 - 48);
        }

        /* Snapshot plan state before */
        int dimprod_pre = cfg->dimprod;
        int ndims_pre = cfg->ndims;

        kiss_fftnd(cfg, fin, fout1);
        kiss_fftnd(cfg, fin, fout2);

        /* Verify plan state unchanged */
        if (cfg->dimprod != dimprod_pre) fail("forward: dimprod changed");
        if (cfg->ndims != ndims_pre) fail("forward: ndims changed");

        /* Compare outputs element by element */
        int mismatches = 0;
        for (i = 0; i < dimprod; i++) {
            if (fout1[i].r != fout2[i].r || fout1[i].i != fout2[i].i) {
                mismatches++;
            }
        }
        if (mismatches) fail("forward: outputs differ on reuse");

        kiss_fftnd_free(cfg);
        free(fin); free(fout1); free(fout2);
        printf("  PASS\n");
    }

    /* ---- Test 2: kiss_fftnd inverse plan reuse ---- */
    printf("--- Test 2: kiss_fftnd inverse (inverse=1), reuse twice ---\n");
    {
        kiss_fftnd_cfg cfg = kiss_fftnd_alloc(dims, ndims, 1, NULL, NULL);
        if (!cfg) { fail("alloc inverse plan"); return 1; }

        kiss_fft_cpx *fin  = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fft_cpx *fout1 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fft_cpx *fout2 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);

        for (i = 0; i < dimprod; i++) {
            fin[i].r = (float)((i * 7 + 3) % 101 - 50);
            fin[i].i = (float)((i * 13 + 11) % 97 - 48);
        }

        kiss_fftnd(cfg, fin, fout1);
        kiss_fftnd(cfg, fin, fout2);

        int mismatches = 0;
        for (i = 0; i < dimprod; i++) {
            if (fout1[i].r != fout2[i].r || fout1[i].i != fout2[i].i) {
                mismatches++;
            }
        }
        if (mismatches) fail("inverse: outputs differ on reuse");

        kiss_fftnd_free(cfg);
        free(fin); free(fout1); free(fout2);
        printf("  PASS\n");
    }

    /* ---- Test 3: kiss_fftndr forward reuse ---- */
    printf("--- Test 3: kiss_fftndr forward (inverse=0), reuse twice ---\n");
    {
        kiss_fftndr_cfg cfg = kiss_fftndr_alloc(dims, ndims, 0, NULL, NULL);
        if (!cfg) { fail("alloc ndr forward plan"); return 1; }

        kiss_fft_scalar *real_in = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);
        int nrbins = dims[2]/2 + 1;
        int freq_total = dims[0] * dims[1] * nrbins;
        kiss_fft_cpx *freq1 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * freq_total);
        kiss_fft_cpx *freq2 = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * freq_total);

        for (i = 0; i < dimprod; i++)
            real_in[i] = (kiss_fft_scalar)((i * 7 + 3) % 101 - 50);

        kiss_fftndr(cfg, real_in, freq1);
        kiss_fftndr(cfg, real_in, freq2);

        int mismatches = 0;
        for (i = 0; i < freq_total; i++) {
            if (freq1[i].r != freq2[i].r || freq1[i].i != freq2[i].i) {
                mismatches++;
            }
        }
        if (mismatches) fail("ndr forward: outputs differ on reuse");

        KISS_FFT_FREE(cfg);
        free(real_in); free(freq1); free(freq2);
        printf("  PASS\n");
    }

    /* ---- Test 4: kiss_fftndr inverse reuse ---- */
    printf("--- Test 4: kiss_fftndri inverse (inverse=1), reuse twice ---\n");
    {
        kiss_fftndr_cfg cfg = kiss_fftndr_alloc(dims, ndims, 1, NULL, NULL);
        if (!cfg) { fail("alloc ndr inverse plan"); return 1; }

        kiss_fft_scalar *real_out1 = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);
        kiss_fft_scalar *real_out2 = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);

        /* Create valid conjugate-symmetric frequency data */
        int nrbins = dims[2]/2 + 1;
        int freq_total = dims[0] * dims[1] * nrbins;
        kiss_fft_cpx *freq = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * freq_total);

        /* First, do a forward transform to get valid freq data */
        kiss_fftndr_cfg cfg_fwd = kiss_fftndr_alloc(dims, ndims, 0, NULL, NULL);
        kiss_fft_scalar *real_in = (kiss_fft_scalar*) malloc(sizeof(kiss_fft_scalar) * dimprod);
        for (i = 0; i < dimprod; i++)
            real_in[i] = (kiss_fft_scalar)((i * 7 + 3) % 101 - 50);
        kiss_fftndr(cfg_fwd, real_in, freq);
        KISS_FFT_FREE(cfg_fwd);
        free(real_in);

        kiss_fftndri(cfg, freq, real_out1);
        kiss_fftndri(cfg, freq, real_out2);

        int mismatches = 0;
        for (i = 0; i < dimprod; i++) {
            if (real_out1[i] != real_out2[i]) {
                mismatches++;
            }
        }
        if (mismatches) fail("ndri inverse: outputs differ on reuse");

        KISS_FFT_FREE(cfg);
        free(real_out1); free(real_out2); free(freq);
        printf("  PASS\n");
    }

    /* ---- Test 5: verify plan state immutability across calls ---- */
    printf("--- Test 5: plan state immutability ---\n");
    {
        kiss_fftnd_cfg cfg = kiss_fftnd_alloc(dims, ndims, 0, NULL, NULL);
        if (!cfg) { fail("alloc plan for state test"); return 1; }

        kiss_fft_cpx *buf = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        kiss_fft_cpx *out = (kiss_fft_cpx*) malloc(sizeof(kiss_fft_cpx) * dimprod);
        for (i = 0; i < dimprod; i++) {
            buf[i].r = (float)(i + 1);
            buf[i].i = (float)(-(i + 1));
        }

        /* Snapshot */
        int dimprod_snap = cfg->dimprod;
        int ndims_snap = cfg->ndims;
        int dims_snap[3] = {cfg->dims[0], cfg->dims[1], cfg->dims[2]};
        int nfft_snap[3], inv_snap[3], fac0_snap[3];
        void *ptr_snap[3];
        for (i = 0; i < 3; i++) {
            nfft_snap[i] = cfg->states[i]->nfft;
            inv_snap[i] = cfg->states[i]->inverse;
            fac0_snap[i] = cfg->states[i]->factors[0];
            ptr_snap[i] = cfg->states[i];
        }

        /* Run multiple times */
        kiss_fftnd(cfg, buf, out);
        kiss_fftnd(cfg, buf, out);
        kiss_fftnd(cfg, buf, out);

        /* Verify */
        if (cfg->dimprod != dimprod_snap) fail("dimprod mutated");
        if (cfg->ndims != ndims_snap) fail("ndims mutated");
        for (i = 0; i < 3; i++) {
            if (cfg->dims[i] != dims_snap[i]) fail("dims mutated");
            if (cfg->states[i] != ptr_snap[i]) fail("states pointer mutated");
            if (cfg->states[i]->nfft != nfft_snap[i]) fail("states nfft mutated");
            if (cfg->states[i]->inverse != inv_snap[i]) fail("states inverse mutated");
            if (cfg->states[i]->factors[0] != fac0_snap[i]) fail("states factors mutated");
        }

        kiss_fftnd_free(cfg);
        free(buf); free(out);
        printf("  PASS\n");
    }

    printf("\n=== Result: %d failures ===\n", failures);
    return failures ? 1 : 0;
}
