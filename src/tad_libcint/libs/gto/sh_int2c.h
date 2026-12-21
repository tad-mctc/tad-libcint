/* This file is part of tad-libcint.
 *
 * SPDX-Identifier: Apache-2.0
 * Copyright (C) 2024 Grimme Group
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Internal header for the stack-resident pole-free monomial-compressed
 * solid-harmonic radial-angular engine (C-SH-eta) for spherical molecular
 * two-centre integrals (ovlp, j, jj packed, and fused S+D / S+D+Q) with
 * l_bra, l_ket <= 3 and derivative orders k = 0..4.
 */

#ifndef TAD_SH_INT2C_H
#define TAD_SH_INT2C_H

#include <stddef.h>

#define TAD_SH_MAX_NRAD 24
#define TAD_SH_MAX_NGAM 35

/* Runtime CPU feature check (cached atomically, safe on non-AVX2 CPUs). */
int sh_cpu_has_avx2_fma(void);

/* Return 1 if single-op C-SH-eta supports (spherical, op_id, order, bas). */
int sh_int2c_supported(int spherical, int op_id, int order,
                       const int *bas, int nbas);

/* Return 1 if fused moments C-SH-eta supports (max_order, bas). */
int sh_moments_supported(int max_order, const int *bas, int nbas);

/*
 * Evaluate radial-polynomial derivative matrix H[0..ngam-1][0..order] and
 * real solid harmonics sh[0..Lmax][0..2*Lmax] ONCE per atom pair R = R_b - R_a.
 */
void sh_eval_geom(
        int order, int Lmax,
        double rx, double ry, double rz,
        double H[TAD_SH_MAX_NGAM][5],
        double sh[9][17]);

/*
 * Fill (H_neg, sh_neg) for -R from (H_pos, sh_pos) via exact parity flips
 * (-1)^deg(gamma) on H and (-1)^L on sh.
 */
void sh_flip_geom(
        int order, int Lmax,
        const double H_pos[TAD_SH_MAX_NGAM][5],
        const double sh_pos[9][17],
        double H_neg[TAD_SH_MAX_NGAM][5],
        double sh_neg[9][17]);

/*
 * Evaluate ONLY radial derivatives phi[0..order][0..n_rad-1] for one shell
 * pair with squared distance r2. os_id: 0=S, 1=D, 2=Q6, 3=SD, 4=SDQ6.
 * Returns 1 if at least one primitive pair survived screening, 0 otherwise.
 */
int sh_eval_radial_only(
        int order, int os_id, int lb, int lk, double r2,
        int npi, const double *ea, const double *ca,
        int npj, const double *eb, const double *cb,
        double phi[5][TAD_SH_MAX_NRAD],
        int use_avx2);

/*
 * Evaluate radial derivatives phi[0..order][0..n_rad-1], radial-polynomial
 * derivative matrix H[0..ngam-1][0..order], and real solid harmonics
 * sh[0..Lmax][0..2*Lmax] for one shell pair with R = R_j - R_i.
 *
 * os_id: 0=S, 1=D, 2=Q6, 3=SD, 4=SDQ6.
 * Returns 1 if at least one primitive pair survived screening, 0 otherwise.
 */
int sh_eval_radial_and_geom(
        int order, int os_id, int lb, int lk,
        double rx, double ry, double rz,
        int npi, const double *ea, const double *ca,
        int npj, const double *eb, const double *cb,
        double phi[5][TAD_SH_MAX_NRAD],
        double H[TAD_SH_MAX_NGAM][5],
        double sh[9][17],
        int use_avx2);

/*
 * Contract-first single-op position derivative evaluation: gathers W_bw at
 * (i0..i0+di, j0..j0+dj) (symmetrized if hermitian) directly into w_ang and
 * contracts with precomputed (phi, H, sh) into c_vec[0..nsym-1].
 */
void sh_contract_single_w(
        int order, int op_id, int lb, int lk,
        int di, int dj, int i0, int j0, int hermitian,
        const double *W_bw, ptrdiff_t w_sc, ptrdiff_t w_si, ptrdiff_t w_sj,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17],
        double c_vec[16],
        int use_avx2);

/*
 * Evaluate single-op derivative block directly into transposed buf_T of shape
 * (cop * dj * di, nsym_pad) in libcint F-order for Mode-2 varying-W path.
 */
void sh_eval_single_block_T(
        int order, int op_id, int lb, int lk,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17],
        double *buf_T, int nsym_pad);

/*
 * Accumulate single-op AO derivatives directly into F-order `out` for all
 * nonzero (nz_bo[iz], nz_T[iz * nsym_pad]) on shell pair (ish, jsh), without
 * materializing (nsym, cop, di, dj).
 */
void sh_accum_single_ao(
        int order, int op_id, int lb, int lk,
        int di, int dj, int i0, int j0,
        size_t nao, size_t nao2, double *out,
        const int *nz_bo, const double *nz_T, size_t n_nz_bo,
        int nsym_pad, int flip_sign,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17]);

/*
 * Contract-first fused canonical-triangle (ish < jsh) S+D or S+D+Q position
 * derivative contraction: folds BOTH direct (ish, jsh) and parallel-axis-
 * shifted mirror (jsh, ish) weights (WS, WD, WQ — any may be NULL) into
 * c_vec[0..nsym-1] in a single pass reusing (phi, H, sh).
 */
void sh_contract_moments_w(
        int order, int max_order, int lb, int lk,
        double rx, double ry, double rz,
        int di, int dj, int i0, int j0,
        const double *WS, ptrdiff_t ws_si, ptrdiff_t ws_sj,
        const double *WD, ptrdiff_t wd_sc, ptrdiff_t wd_si, ptrdiff_t wd_sj,
        const double *WQ, ptrdiff_t wq_sc, ptrdiff_t wq_si, ptrdiff_t wq_sj,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17],
        double c_vec[16],
        int use_avx2);

/*
 * Evaluate fused canonical-triangle (ish < jsh) S+D (7 comps: S, D_ij, D_ji^T)
 * or S+D+Q (19 comps: S, D_ij, D_ji^T, Q_ij, Q_ji^T) derivative blocks ONCE
 * into transposed buf_M of shape (m_cop * di * dj, nsym_pad) in C-order
 * (c, i, j) for fast batched-W contraction (Mode 2 / Mode 0 n_ubw > 1) and
 * multi-bo AO scatter.
 */
void sh_eval_moments_buf_T(
        int order, int max_order, int lb, int lk,
        double rx, double ry, double rz,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17],
        double *buf_M, int nsym_pad);

/*
 * Accumulate fused canonical-triangle (ish < jsh) S+D or S+D+Q AO derivatives
 * directly into F-order (out_s, out_d, out_q) for BOTH direct (ish, jsh) and
 * mirror (jsh, ish) blocks using exact T^{(k-1)} / T^{(k-2)} polynomial
 * derivative mirror shifts. Any of out_s, out_d, out_q may be NULL.
 */
void sh_accum_moments_ao(
        int order, int max_order, int lb, int lk,
        double rx, double ry, double rz,
        int di, int dj, int i0, int j0,
        size_t nao, size_t nao2,
        double *out_s, double *out_d, double *out_q,
        const int *nz_bo, const double *nz_T, size_t n_nz_bo,
        int nsym_pad, int flip_sign,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17]);

#endif /* TAD_SH_INT2C_H */
