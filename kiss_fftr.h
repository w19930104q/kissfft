/*
 *  Copyright (c) 2003-2004, Mark Borgerding. All rights reserved.
 *  This file is part of KISS FFT - https://github.com/mborgerding/kissfft
 *
 *  SPDX-License-Identifier: BSD-3-Clause
 *  See COPYING file for more information.
 */

#ifndef KISS_FTR_H
#define KISS_FTR_H

#include "kiss_fft.h"
#ifdef __cplusplus
extern "C" {
#endif

    
/* 
 
 Real optimized version can save about 45% cpu time vs. complex fft of a real seq.

 
 
 */

typedef struct kiss_fftr_state *kiss_fftr_cfg;


kiss_fftr_cfg KISS_FFT_API kiss_fftr_alloc(int nfft,int inverse_fft,void * mem, size_t * lenmem);
/*
 nfft may be even or odd (previously required even).

 If you don't care to allocate space, use mem = lenmem = NULL 
*/


void KISS_FFT_API kiss_fftr(kiss_fftr_cfg cfg,const kiss_fft_scalar *timedata,kiss_fft_cpx *freqdata);
/*
 input timedata has nfft scalar points.
 output freqdata must have (nfft/2 + 1) complex points for even nfft,
 or ((nfft+1)/2 + 1) complex points for odd nfft.

 For even nfft: freqdata[nfft/2] is the Nyquist bin (purely real).
 For odd nfft:  freqdata[(nfft+1)/2] is a reconstruction value used by
                kiss_fftri for perfect roundtrip; it is not a spectrum bin.
 In both cases the DC bin is at freqdata[0].
*/

void KISS_FFT_API kiss_fftri(kiss_fftr_cfg cfg,const kiss_fft_cpx *freqdata,kiss_fft_scalar *timedata);
/*
 input freqdata must have the same number of complex points as produced
 by kiss_fftr for the same nfft.
 output timedata has nfft scalar points.

 For floating-point builds, a kiss_fftr / kiss_fftri round trip returns
 nfft times the input; divide timedata by nfft to recover the input.
 Fixed-point builds scale internally and use a different convention.
*/

#define kiss_fftr_free KISS_FFT_FREE

#ifdef __cplusplus
}
#endif
#endif
