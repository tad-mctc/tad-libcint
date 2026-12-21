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
 * Stack-resident pole-free monomial-compressed solid-harmonic radial-angular
 * engine (C-SH-eta) for spherical molecular two-centre integrals (ovlp, j,
 * jj packed, and fused canonical-triangle S+D / S+D+Q) with l_bra, l_ket <= 3
 * and derivative orders k = 0..4.
 *
 * Portability:
 *   - Compiles cleanly with default baseline x86_64/arm64 flags (no global
 *     -mavx2 / -march=native).
 *   - All AVX2+FMA instructions are strictly isolated inside
 *     `__attribute__((noinline, target("avx2,fma")))` helpers guarded by
 *     atomic-cached runtime CPU feature detection (`sh_cpu_has_avx2_fma`).
 *   - Per-thread stack working set stays compact and cache-resident
 *     (<= 64 KB even for (3, 3) SDQ6 at k = 4).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TAD_SH_HAVE_AVX2 1
#else
#define TAD_SH_HAVE_AVX2 0
#endif

#include "config.h"
#include "cint.h"
#include "cint_bas.h"
#include "np_helper/np_helper.h"
#include "gto/gto.h"
#include "gto/sh_int2c.h"
#include "gto/sh_tables.h"

#define SH_EXPCUTOFF 70.0
#define SH_PI_32     5.5683279968317078452848179821188
#define SH_SQRT2     1.4142135623730950488016887242097
#define SH_HERMITIAN 1

/* =========================================================================
 * Runtime CPU feature detection & eligibility checks
 * ========================================================================= */

int sh_cpu_has_avx2_fma(void)
{
#if TAD_SH_HAVE_AVX2
        static int cached = -1;
        int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
        if (v < 0) {
                __builtin_cpu_init();
                v = (__builtin_cpu_supports("avx2") &&
                     __builtin_cpu_supports("fma")) ? 1 : 0;
                __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
        }
        return v;
#else
        return 0;
#endif
}

int sh_int2c_supported(int spherical, int op_id, int order,
                       const int *bas, int nbas)
{
        int sh;
        if (!spherical || op_id < 0 || op_id > 2 || order < 0 || order > SH_MAX_ORDER) {
                return 0;
        }
        for (sh = 0; sh < nbas; sh++) {
                const int l = bas[sh * BAS_SLOTS + ANG_OF];
                const int nctr = bas[sh * BAS_SLOTS + NCTR_OF];
                if (l < 0 || l > SH_MAX_L || nctr != 1) {
                        return 0;
                }
        }
        return 1;
}

int sh_moments_supported(int max_order, const int *bas, int nbas)
{
        int sh;
        if (max_order != 1 && max_order != 2) {
                return 0;
        }
        for (sh = 0; sh < nbas; sh++) {
                const int l = bas[sh * BAS_SLOTS + ANG_OF];
                const int nctr = bas[sh * BAS_SLOTS + NCTR_OF];
                if (l < 0 || l > SH_MAX_L || nctr != 1) {
                        return 0;
                }
        }
        return 1;
}

/* =========================================================================
 * Solid harmonics S_{0..Lmax}(R) & radial-derivative polynomials H(R)
 * ========================================================================= */

static void eval_solid_harmonics(double x, double y, double z,
                                 int Lmax, double sh[9][17])
{
        /* Precomputed constants for L = 1..8 avoid sqrt() inside shell loop. */
        static const double FAC_DIAG[9] = {
                1.0,
                0.70710678118654752440, /* sqrt(1/2) */
                0.86602540378443864676, /* sqrt(3/4) */
                0.91287092917527685576, /* sqrt(5/6) */
                0.93541434669348534631, /* sqrt(7/8) */
                0.94868329805051379960, /* sqrt(9/10) */
                0.95742710775633810998, /* sqrt(11/12) */
                0.96362411165943153037, /* sqrt(13/14) */
                0.96824583655185422129, /* sqrt(15/16) */
        };
        /* INV_D[l][m] = 1 / sqrt(l*l - m*m) for 0 <= m < l <= 8 */
        static const double INV_D[9][9] = {
                {0.0},
                {1.0},
                {0.5, 0.57735026918962576451},
                {0.33333333333333333333, 0.35355339059327376220, 0.44721359549995793928},
                {0.25, 0.25819888974716112568, 0.28867513459481288225, 0.37796447300922722721},
                {0.2, 0.20412414523193150818, 0.21821789023599238127, 0.25, 0.33333333333333333333},
                {0.16666666666666666667, 0.16903085094570331637, 0.17677669529663688110,
                 0.19245008972987525484, 0.22360679774997896964, 0.30151134457776362265},
                {0.14285714285714285714, 0.14433756729740644113, 0.14907119849998597976,
                 0.15811388300841896660, 0.17407765595569785792, 0.20412414523193150818,
                 0.27735009811261456101},
                {0.125, 0.12598815766974240702, 0.12909944487358056284, 0.13483997249264841880,
                 0.14433756729740644113, 0.16012815380508713163, 0.18898223650461361361,
                 0.25819888974716112568},
        };
        /* C2_TAB[l][m] = sqrt((l-1)^2 - m^2) for 0 <= m <= l-2, l <= 8 */
        static const double C2_TAB[9][9] = {
                {0.0},
                {0.0},
                {1.0},
                {2.0, 1.73205080756887729353},
                {3.0, 2.82842712474619009760, 2.23606797749978969641},
                {4.0, 3.87298334620741688518, 3.46410161513775458705, 2.64575131106459059050},
                {5.0, 4.89897948556635619639, 4.58257569495584000659, 4.0, 3.0},
                {6.0, 5.91607978309961604257, 5.65685424949238019521, 5.19615242270663188058,
                 4.47213595499957939282, 3.31662479035539984911},
                {7.0, 6.92820323027550917411, 6.70820393249936908923, 6.32455532033675866400,
                 5.74456264653802865985, 4.89897948556635619639, 3.60555127546398929312},
        };

        const double r2 = x * x + y * y + z * z;
        double C[9][9], S[9][9];
        int l, m;

        C[0][0] = 1.0;
        S[0][0] = 0.0;
        sh[0][0] = 1.0;

        for (l = 1; l <= Lmax; l++) {
                const double fac = FAC_DIAG[l];
                C[l][l] = fac * (x * C[l - 1][l - 1] - y * S[l - 1][l - 1]);
                S[l][l] = fac * (y * C[l - 1][l - 1] + x * S[l - 1][l - 1]);
                const double two_lm1_z = (double)(2 * l - 1) * z;
                for (m = 0; m < l; m++) {
                        double cv = two_lm1_z * C[l - 1][m];
                        double sv = (m > 0) ? (two_lm1_z * S[l - 1][m]) : 0.0;
                        if (l - 2 >= m) {
                                const double c2r2 = C2_TAB[l][m] * r2;
                                cv -= c2r2 * C[l - 2][m];
                                if (m > 0) {
                                        sv -= c2r2 * S[l - 2][m];
                                }
                        }
                        const double inv_d = INV_D[l][m];
                        C[l][m] = cv * inv_d;
                        if (m > 0) {
                                S[l][m] = sv * inv_d;
                        }
                }
                sh[l][l] = C[l][0];
                for (m = 1; m <= l; m++) {
                        sh[l][l - m] = SH_SQRT2 * S[l][m];
                        sh[l][l + m] = SH_SQRT2 * C[l][m];
                }
        }
}

static void eval_H_matrix(int order, double rx, double ry, double rz,
                          double H[SH_MAX_NGAM][5])
{
        const int ngam = SH_NGAM[order];
        const int ord1 = order + 1;
        double px[5], py[5], pz[5];
        int p, gi, d, e;

        px[0] = py[0] = pz[0] = 1.0;
        const double trx = 2.0 * rx;
        const double try_ = 2.0 * ry;
        const double trz = 2.0 * rz;
        for (p = 1; p <= order; p++) {
                px[p] = px[p - 1] * trx;
                py[p] = py[p - 1] * try_;
                pz[p] = pz[p - 1] * trz;
        }

        for (gi = 0; gi < ngam; gi++) {
                for (d = 0; d < ord1; d++) {
                        H[gi][d] = 0.0;
                }
                const int e0 = SH_H_OFF[gi];
                const int e1 = SH_H_OFF[gi + 1];
                for (e = e0; e < e1; e++) {
                        H[gi][SH_H_D[e]] +=
                                SH_H_VAL[e] * px[SH_H_PX[e]] *
                                py[SH_H_PY[e]] * pz[SH_H_PZ[e]];
                }
        }
}

/* =========================================================================
 * Radial pole-free mu-chain accumulation + phi[0..order][0..n_rad-1]
 * (scalar + runtime AVX2+FMA)
 * ========================================================================= */

static int eval_radial_scalar(
        int order, const SHRadialSpec *rs, double r2,
        int npi, const double *ea, const double *ca,
        int npj, const double *eb, const double *cb,
        double phi[5][TAD_SH_MAX_NRAD])
{
        double M[SH_MAX_NMONO];
        const int n_ch = rs->n_chains;
        const int max_po = rs->max_po;
        const int max_pB = rs->max_pB;
        const int max_pA = rs->max_pA;
        int max_len = 0;
        int ci, r, ip, jp, d, lam;

        for (ci = 0; ci < n_ch; ci++) {
                const int len = rs->chains[ci].rmax0 + order + 1;
                const int off = rs->chains[ci].mono_off;
                if (len > max_len) max_len = len;
                for (r = 0; r < len; r++) {
                        M[off + r] = 0.0;
                }
        }

        int any_nz = 0;
        for (jp = 0; jp < npj; jp++) {
                const double b = eb[jp];
                const double c_j = cb[jp];
                if (c_j == 0.0) continue;
                for (ip = 0; ip < npi; ip++) {
                        const double c_i = ca[ip];
                        if (c_i == 0.0) continue;
                        const double a = ea[ip];
                        const double p = a + b;
                        const double oij = 1.0 / p;
                        const double mu = a * b * oij;
                        const double est = mu * r2;
                        if (est > SH_EXPCUTOFF) continue;
                        any_nz = 1;

                        const double pref = c_i * c_j * SH_PI_32 * oij * sqrt(oij) * exp(-est);
                        const double eB = a * oij;
                        const double eA = b * oij;

                        double po[5], pB[6], pA[4], mp[SH_MAX_RLEN];
                        po[0] = 1.0;
                        for (r = 1; r <= max_po; r++) po[r] = po[r - 1] * oij;
                        pB[0] = 1.0;
                        for (r = 1; r <= max_pB; r++) pB[r] = pB[r - 1] * eB;
                        pA[0] = 1.0;
                        for (r = 1; r <= max_pA; r++) pA[r] = pA[r - 1] * eA;
                        mp[0] = 1.0;
                        for (r = 1; r < max_len; r++) mp[r] = mp[r - 1] * mu;

                        for (ci = 0; ci < n_ch; ci++) {
                                const SHChain *ch = &rs->chains[ci];
                                const double root = pref * po[ch->c0] * pB[ch->b0] * pA[ch->a0];
                                const int len = ch->rmax0 + order + 1;
                                double *dst = M + ch->mono_off;
                                for (r = 0; r < len; r++) {
                                        dst[r] += root * mp[r];
                                }
                        }
                }
        }
        if (!any_nz) {
                return 0;
        }

        double s_pows[SH_MAX_J + 1];
        s_pows[0] = 1.0;
        for (r = 1; r <= rs->max_j; r++) {
                s_pows[r] = s_pows[r - 1] * r2;
        }

        const int n_rad_pad = (rs->n_rad + 3) & ~3;
        for (d = 0; d <= order; d++) {
                for (lam = 0; lam < n_rad_pad; lam++) {
                        phi[d][lam] = 0.0;
                }
                const uint32_t e0 = rs->phi_off[d];
                const uint32_t e1 = rs->phi_off[d + 1];
                uint32_t e;
                for (e = e0; e < e1; e++) {
                        phi[d][SH_PHI_LAM[e]] +=
                                SH_PHI_VAL[e] * s_pows[SH_PHI_SP[e]] * M[SH_PHI_MI[e]];
                }
        }
        return 1;
}

#if TAD_SH_HAVE_AVX2
static __attribute__((noinline, target("avx2,fma")))
int eval_radial_avx2(
        int order, const SHRadialSpec *rs, double r2,
        int npi, const double *ea, const double *ca,
        int npj, const double *eb, const double *cb,
        double phi[5][TAD_SH_MAX_NRAD])
{
        double M[SH_MAX_NMONO + 4];
        const int n_ch = rs->n_chains;
        const int max_po = rs->max_po;
        const int max_pB = rs->max_pB;
        const int max_pA = rs->max_pA;
        int max_len = 0;
        int ci, r, ip, jp, d, lam;

        memset(M, 0, sizeof(double) * (size_t)(rs->n_mono4 + 4));
        for (ci = 0; ci < n_ch; ci++) {
                const int len = rs->chains[ci].rmax0 + order + 1;
                if (len > max_len) max_len = len;
        }

        int any_nz = 0;
        for (jp = 0; jp < npj; jp++) {
                const double b = eb[jp];
                const double c_j = cb[jp];
                if (c_j == 0.0) continue;
                for (ip = 0; ip < npi; ip++) {
                        const double c_i = ca[ip];
                        if (c_i == 0.0) continue;
                        const double a = ea[ip];
                        const double p = a + b;
                        const double oij = 1.0 / p;
                        const double mu = a * b * oij;
                        const double est = mu * r2;
                        if (est > SH_EXPCUTOFF) continue;
                        any_nz = 1;

                        const double pref = c_i * c_j * SH_PI_32 * oij * sqrt(oij) * exp(-est);
                        const double eB = a * oij;
                        const double eA = b * oij;

                        double po[5], pB[6], pA[4], mp[12];
                        po[0] = 1.0;
                        for (r = 1; r <= max_po; r++) po[r] = po[r - 1] * oij;
                        pB[0] = 1.0;
                        for (r = 1; r <= max_pB; r++) pB[r] = pB[r - 1] * eB;
                        pA[0] = 1.0;
                        for (r = 1; r <= max_pA; r++) pA[r] = pA[r - 1] * eA;
                        mp[0] = 1.0;
                        for (r = 1; r < max_len; r++) mp[r] = mp[r - 1] * mu;

                        __m256d mp0 = (max_len >= 4) ? _mm256_loadu_pd(mp) : _mm256_setzero_pd();
                        __m256d mp1 = (max_len >= 8) ? _mm256_loadu_pd(mp + 4) : _mm256_setzero_pd();

                        for (ci = 0; ci < n_ch; ci++) {
                                const SHChain *ch = &rs->chains[ci];
                                const double root = pref * po[ch->c0] * pB[ch->b0] * pA[ch->a0];
                                const int len = ch->rmax0 + order + 1;
                                double *dst = M + ch->mono_off;
                                if (len >= 4) {
                                        __m256d vr = _mm256_set1_pd(root);
                                        _mm256_storeu_pd(dst, _mm256_fmadd_pd(vr, mp0, _mm256_loadu_pd(dst)));
                                        if (len >= 8) {
                                                _mm256_storeu_pd(dst + 4,
                                                                 _mm256_fmadd_pd(vr, mp1, _mm256_loadu_pd(dst + 4)));
                                                for (r = 8; r < len; r++) dst[r] += root * mp[r];
                                        } else {
                                                for (r = 4; r < len; r++) dst[r] += root * mp[r];
                                        }
                                } else {
                                        for (r = 0; r < len; r++) dst[r] += root * mp[r];
                                }
                        }
                }
        }
        if (!any_nz) {
                return 0;
        }

        double s_pows[SH_MAX_J + 1];
        s_pows[0] = 1.0;
        for (r = 1; r <= rs->max_j; r++) {
                s_pows[r] = s_pows[r - 1] * r2;
        }

        const int n_rad_pad = (rs->n_rad + 3) & ~3;
        for (d = 0; d <= order; d++) {
                for (lam = 0; lam < n_rad_pad; lam++) {
                        phi[d][lam] = 0.0;
                }
                const uint32_t e0 = rs->phi_off[d];
                const uint32_t e1 = rs->phi_off[d + 1];
                uint32_t e;
                for (e = e0; e < e1; e++) {
                        phi[d][SH_PHI_LAM[e]] +=
                                SH_PHI_VAL[e] * s_pows[SH_PHI_SP[e]] * M[SH_PHI_MI[e]];
                }
        }
        return 1;
}
#endif

static int lmax_for_opset(int os_id, int lb, int lk)
{
        const int idx = lb * 4 + lk;
        if (os_id <= 2) {
                return SH_OP_T[os_id][idx].L_max;
        }
        if (os_id == SH_OPSET_SD) {
                const int l0 = SH_OP_T[0][idx].L_max;
                const int l1 = SH_OP_T[1][idx].L_max;
                return (l0 > l1) ? l0 : l1;
        }
        int lm = SH_OP_T[0][idx].L_max;
        if (SH_OP_T[1][idx].L_max > lm) lm = SH_OP_T[1][idx].L_max;
        if (SH_OP_T[2][idx].L_max > lm) lm = SH_OP_T[2][idx].L_max;
        return lm;
}

void sh_eval_geom(
        int order, int Lmax,
        double rx, double ry, double rz,
        double H[TAD_SH_MAX_NGAM][5],
        double sh[9][17])
{
        if (order > 0) {
                eval_H_matrix(order, rx, ry, rz, H);
        } else {
                H[0][0] = 1.0;
        }
        eval_solid_harmonics(rx, ry, rz, Lmax, sh);
}

void sh_flip_geom(
        int order, int Lmax,
        const double H_pos[TAD_SH_MAX_NGAM][5],
        const double sh_pos[9][17],
        double H_neg[TAD_SH_MAX_NGAM][5],
        double sh_neg[9][17])
{
        const int ngam = SH_NGAM[order];
        const int ord1 = order + 1;
        int gi, d, L, m;

        for (gi = 0; gi < ngam; gi++) {
                const double sgn = (SH_GAM_DEG[gi] & 1) ? -1.0 : 1.0;
                for (d = 0; d < ord1; d++) {
                        H_neg[gi][d] = sgn * H_pos[gi][d];
                }
        }
        for (L = 0; L <= Lmax; L++) {
                const double sgn = (L & 1) ? -1.0 : 1.0;
                const int dL = 2 * L + 1;
                for (m = 0; m < dL; m++) {
                        sh_neg[L][m] = sgn * sh_pos[L][m];
                }
        }
}

int sh_eval_radial_only(
        int order, int os_id, int lb, int lk, double r2,
        int npi, const double *ea, const double *ca,
        int npj, const double *eb, const double *cb,
        double phi[5][TAD_SH_MAX_NRAD],
        int use_avx2)
{
        const SHRadialSpec *rs = &SH_RAD_SPEC[os_id][lb * 4 + lk];
#if TAD_SH_HAVE_AVX2
        if (use_avx2) {
                return eval_radial_avx2(order, rs, r2, npi, ea, ca, npj, eb, cb, phi);
        }
#else
        (void)use_avx2;
#endif
        return eval_radial_scalar(order, rs, r2, npi, ea, ca, npj, eb, cb, phi);
}

int sh_eval_radial_and_geom(
        int order, int os_id, int lb, int lk,
        double rx, double ry, double rz,
        int npi, const double *ea, const double *ca,
        int npj, const double *eb, const double *cb,
        double phi[5][TAD_SH_MAX_NRAD],
        double H[TAD_SH_MAX_NGAM][5],
        double sh[9][17],
        int use_avx2)
{
        const double r2 = rx * rx + ry * ry + rz * rz;
        if (!sh_eval_radial_only(order, os_id, lb, lk, r2,
                                 npi, ea, ca, npj, eb, cb, phi, use_avx2)) {
                return 0;
        }
        sh_eval_geom(order, lmax_for_opset(os_id, lb, lk), rx, ry, rz, H, sh);
        return 1;
}

/* =========================================================================
 * Angular-radial streaming contraction:
 *   Given w_ang[0..n_ang-1] over channels with L_chan[0..n_rad-1] and
 *   ang_off[0..n_rad-1], compute c_vec[0..nsym(order)-1] via factored
 *   P[d] = dot(h_row, phi[d]) + H[gi, d] * P[d] (stack <= 250 B!).
 * ========================================================================= */

static void contract_w_ang_scalar(
        int order, int n_rad,
        const uint8_t *L_chan, const uint8_t *ang_off,
        const double *w_ang,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17],
        double c_vec[16])
{
        const int nsym = SH_SYM_COUNT[order];
        const int nbeta = SH_NGAM[order];
        double h_row[TAD_SH_MAX_NRAD];
        double P[5];
        int s, bi, lam, d, m, e, li;

        for (s = 0; s < nsym; s++) c_vec[s] = 0.0;

        for (bi = 0; bi < nbeta; bi++) {
                const int bdeg = SH_GAM_DEG[bi];
                const int max_d = order - bdeg;
                int any_h = 0;

                if (bi == 0) {
                        for (lam = 0; lam < n_rad; lam++) {
                                const int L = L_chan[lam];
                                const double *wa = w_ang + ang_off[lam];
                                const double *sl = sh[L];
                                const int dL = 2 * L + 1;
                                double acc = 0.0;
                                for (m = 0; m < dL; m++) {
                                        acc += wa[m] * sl[m];
                                }
                                h_row[lam] = acc;
                        }
                        any_h = 1;
                } else {
                        for (lam = 0; lam < n_rad; lam++) {
                                const int L = L_chan[lam];
                                if (bdeg > L) {
                                        h_row[lam] = 0.0;
                                        continue;
                                }
                                const int len = SH_DMAT_LEN[L][bi];
                                if (len == 0) {
                                        h_row[lam] = 0.0;
                                        continue;
                                }
                                const int off = SH_DMAT_OFF[L][bi];
                                const double *wa = w_ang + ang_off[lam];
                                const double *slp = sh[L - bdeg];
                                double acc = 0.0;
                                for (e = off; e < off + len; e++) {
                                        acc += SH_DMAT_VAL[e] * wa[SH_DMAT_ML[e]] *
                                               slp[SH_DMAT_MLP[e]];
                                }
                                h_row[lam] = acc;
                                any_h = 1;
                        }
                }
                if (!any_h) continue;

                for (d = 0; d <= max_d; d++) {
                        double dot = 0.0;
                        for (lam = 0; lam < n_rad; lam++) {
                                dot += h_row[lam] * phi[d][lam];
                        }
                        P[d] = dot;
                }

                const int li0 = SH_LEIB_OFF[order][bi];
                const int li1 = SH_LEIB_OFF[order][bi + 1];
                for (li = li0; li < li1; li++) {
                        const int gi = SH_LEIB_G[li];
                        double hp = 0.0;
                        for (d = 0; d <= max_d; d++) {
                                hp += H[gi][d] * P[d];
                        }
                        c_vec[SH_LEIB_A[li]] += SH_LEIB_C[li] * hp;
                }
        }
}

#if TAD_SH_HAVE_AVX2
static __attribute__((noinline, target("avx2,fma")))
void contract_w_ang_avx2(
        int order, int n_rad,
        const uint8_t *L_chan, const uint8_t *ang_off,
        const double *w_ang,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17],
        double c_vec[16])
{
        const int nsym = SH_SYM_COUNT[order];
        const int nbeta = SH_NGAM[order];
        const int n_rad_pad = (n_rad + 3) & ~3;
        double h_row[TAD_SH_MAX_NRAD];
        double P[5];
        int s, bi, lam, d, m, e, li;

        for (s = 0; s < nsym; s++) c_vec[s] = 0.0;
        for (lam = n_rad; lam < n_rad_pad; lam++) h_row[lam] = 0.0;

        for (bi = 0; bi < nbeta; bi++) {
                const int bdeg = SH_GAM_DEG[bi];
                const int max_d = order - bdeg;
                int any_h = 0;

                if (bi == 0) {
                        for (lam = 0; lam < n_rad; lam++) {
                                const int L = L_chan[lam];
                                const double *wa = w_ang + ang_off[lam];
                                const double *sl = sh[L];
                                const int dL = 2 * L + 1;
                                double acc = 0.0;
                                for (m = 0; m < dL; m++) {
                                        acc += wa[m] * sl[m];
                                }
                                h_row[lam] = acc;
                        }
                        any_h = 1;
                } else {
                        for (lam = 0; lam < n_rad; lam++) {
                                const int L = L_chan[lam];
                                if (bdeg > L) {
                                        h_row[lam] = 0.0;
                                        continue;
                                }
                                const int len = SH_DMAT_LEN[L][bi];
                                if (len == 0) {
                                        h_row[lam] = 0.0;
                                        continue;
                                }
                                const int off = SH_DMAT_OFF[L][bi];
                                const double *wa = w_ang + ang_off[lam];
                                const double *slp = sh[L - bdeg];
                                double acc = 0.0;
                                for (e = off; e < off + len; e++) {
                                        acc += SH_DMAT_VAL[e] * wa[SH_DMAT_ML[e]] *
                                               slp[SH_DMAT_MLP[e]];
                                }
                                h_row[lam] = acc;
                                any_h = 1;
                        }
                }
                if (!any_h) continue;

                for (d = 0; d <= max_d; d++) {
                        __m256d vacc = _mm256_setzero_pd();
                        const double *prow = phi[d];
                        for (lam = 0; lam < n_rad_pad; lam += 4) {
                                vacc = _mm256_fmadd_pd(
                                        _mm256_loadu_pd(h_row + lam),
                                        _mm256_loadu_pd(prow + lam),
                                        vacc);
                        }
                        __m128d lo = _mm256_castpd256_pd128(vacc);
                        __m128d hi = _mm256_extractf128_pd(vacc, 1);
                        __m128d sum2 = _mm_add_pd(lo, hi);
                        __m128d sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
                        P[d] = _mm_cvtsd_f64(sum1);
                }

                const int li0 = SH_LEIB_OFF[order][bi];
                const int li1 = SH_LEIB_OFF[order][bi + 1];
                for (li = li0; li < li1; li++) {
                        const int gi = SH_LEIB_G[li];
                        double hp = 0.0;
                        for (d = 0; d <= max_d; d++) {
                                hp += H[gi][d] * P[d];
                        }
                        c_vec[SH_LEIB_A[li]] += SH_LEIB_C[li] * hp;
                }
        }
}
#endif

static inline void contract_w_ang(
        int order, int n_rad,
        const uint8_t *L_chan, const uint8_t *ang_off,
        const double *w_ang,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17],
        double c_vec[16],
        int use_avx2)
{
#if TAD_SH_HAVE_AVX2
        if (use_avx2) {
                contract_w_ang_avx2(order, n_rad, L_chan, ang_off, w_ang,
                                    phi, H, sh, c_vec);
                return;
        }
#else
        (void)use_avx2;
#endif
        contract_w_ang_scalar(order, n_rad, L_chan, ang_off, w_ang,
                              phi, H, sh, c_vec);
}

/* =========================================================================
 * Sparse T helpers: W_loc -> w_ang and A_ang -> blk
 * ========================================================================= */

static inline void apply_op_T_fwd(const SHSingleOpT *ot,
                                  const double *W_loc, double *w_ang_dst)
{
        const uint32_t t0 = ot->t_off;
        const uint32_t t1 = t0 + ot->t_len;
        uint32_t e;
        int k;
        for (k = 0; k < ot->n_ang; k++) w_ang_dst[k] = 0.0;
        for (e = t0; e < t1; e++) {
                w_ang_dst[SH_T_DST[e]] += SH_T_VAL[e] * W_loc[SH_T_SRC[e]];
        }
}

static inline void apply_op_T_bwd(const SHSingleOpT *ot, int n_blk,
                                  const double *A_ang_src, double *blk)
{
        const uint32_t t0 = ot->t_off;
        const uint32_t t1 = t0 + ot->t_len;
        uint32_t e;
        int k;
        for (k = 0; k < n_blk; k++) blk[k] = 0.0;
        for (e = t0; e < t1; e++) {
                blk[SH_T_SRC[e]] += SH_T_VAL[e] * A_ang_src[SH_T_DST[e]];
        }
}

/*
 * Vectorized multi-component sparse backward transform:
 *   blk_T[SH_T_SRC[e] * nsym_pad + s] += SH_T_VAL[e] * A_ang_T[SH_T_DST[e] * nsym_pad + s]
 * Reads SH_T tables ONCE across all nsym_pad (4, 8, 12, or 16) derivative lanes.
 */
static void apply_op_T_bwd_vec_scalar(
        const SHSingleOpT *ot, int n_blk, int nsym_pad,
        const double *A_ang_T, double *blk_T)
{
        const uint32_t t0 = ot->t_off;
        const uint32_t t1 = t0 + ot->t_len;
        uint32_t e;
        int s;
        memset(blk_T, 0, sizeof(double) * (size_t)n_blk * (size_t)nsym_pad);
        for (e = t0; e < t1; e++) {
                const double val = SH_T_VAL[e];
                const double *src = A_ang_T + (size_t)SH_T_DST[e] * (size_t)nsym_pad;
                double *dst = blk_T + (size_t)SH_T_SRC[e] * (size_t)nsym_pad;
                for (s = 0; s < nsym_pad; s++) {
                        dst[s] += val * src[s];
                }
        }
}

#if TAD_SH_HAVE_AVX2
static __attribute__((noinline, target("avx2,fma")))
void apply_op_T_bwd_vec_avx2(
        const SHSingleOpT *ot, int n_blk, int nsym_pad,
        const double *A_ang_T, double *blk_T)
{
        const uint32_t t0 = ot->t_off;
        const uint32_t t1 = t0 + ot->t_len;
        uint32_t e;
        memset(blk_T, 0, sizeof(double) * (size_t)n_blk * (size_t)nsym_pad);
        if (nsym_pad == 4) {
                for (e = t0; e < t1; e++) {
                        const __m256d vv = _mm256_set1_pd(SH_T_VAL[e]);
                        const double *src = A_ang_T + (size_t)SH_T_DST[e] * 4;
                        double *dst = blk_T + (size_t)SH_T_SRC[e] * 4;
                        _mm256_storeu_pd(dst, _mm256_fmadd_pd(
                                vv, _mm256_loadu_pd(src), _mm256_loadu_pd(dst)));
                }
        } else if (nsym_pad == 8) {
                for (e = t0; e < t1; e++) {
                        const __m256d vv = _mm256_set1_pd(SH_T_VAL[e]);
                        const double *src = A_ang_T + (size_t)SH_T_DST[e] * 8;
                        double *dst = blk_T + (size_t)SH_T_SRC[e] * 8;
                        _mm256_storeu_pd(dst + 0, _mm256_fmadd_pd(
                                vv, _mm256_loadu_pd(src + 0), _mm256_loadu_pd(dst + 0)));
                        _mm256_storeu_pd(dst + 4, _mm256_fmadd_pd(
                                vv, _mm256_loadu_pd(src + 4), _mm256_loadu_pd(dst + 4)));
                }
        } else if (nsym_pad == 12) {
                for (e = t0; e < t1; e++) {
                        const __m256d vv = _mm256_set1_pd(SH_T_VAL[e]);
                        const double *src = A_ang_T + (size_t)SH_T_DST[e] * 12;
                        double *dst = blk_T + (size_t)SH_T_SRC[e] * 12;
                        _mm256_storeu_pd(dst + 0, _mm256_fmadd_pd(
                                vv, _mm256_loadu_pd(src + 0), _mm256_loadu_pd(dst + 0)));
                        _mm256_storeu_pd(dst + 4, _mm256_fmadd_pd(
                                vv, _mm256_loadu_pd(src + 4), _mm256_loadu_pd(dst + 4)));
                        _mm256_storeu_pd(dst + 8, _mm256_fmadd_pd(
                                vv, _mm256_loadu_pd(src + 8), _mm256_loadu_pd(dst + 8)));
                }
        } else {
                for (e = t0; e < t1; e++) {
                        const __m256d vv = _mm256_set1_pd(SH_T_VAL[e]);
                        const double *src = A_ang_T + (size_t)SH_T_DST[e] * (size_t)nsym_pad;
                        double *dst = blk_T + (size_t)SH_T_SRC[e] * (size_t)nsym_pad;
                        int s;
                        for (s = 0; s < nsym_pad; s += 4) {
                                _mm256_storeu_pd(dst + s, _mm256_fmadd_pd(
                                        vv, _mm256_loadu_pd(src + s), _mm256_loadu_pd(dst + s)));
                        }
                }
        }
}
#endif

static inline void apply_op_T_bwd_vec(
        const SHSingleOpT *ot, int n_blk, int nsym_pad,
        const double *A_ang_T, double *blk_T, int use_avx2)
{
#if TAD_SH_HAVE_AVX2
        if (use_avx2 && (nsym_pad & 3) == 0) {
                apply_op_T_bwd_vec_avx2(ot, n_blk, nsym_pad, A_ang_T, blk_T);
                return;
        }
#else
        (void)use_avx2;
#endif
        apply_op_T_bwd_vec_scalar(ot, n_blk, nsym_pad, A_ang_T, blk_T);
}

/* =========================================================================
 * Single-op C-SH-eta position contraction, Mode-2 block, and AO scatter
 * ========================================================================= */

void sh_contract_single_w(
        int order, int op_id, int lb, int lk,
        int di, int dj, int i0, int j0, int hermitian,
        const double *W_bw, ptrdiff_t w_sc, ptrdiff_t w_si, ptrdiff_t w_sj,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17],
        double c_vec[16],
        int use_avx2)
{
        static const int OP_COP[3] = {1, 3, 6};
        const int cop = OP_COP[op_id];
        const SHSingleOpT *ot = &SH_OP_T[op_id][lb * 4 + lk];
        double W_loc[6 * 49];
        double w_ang[96];
        int c, i, j;

        for (c = 0; c < cop; c++) {
                const double *wc = W_bw + c * w_sc;
                double *dst = W_loc + c * di * dj;
                if (hermitian) {
                        for (i = 0; i < di; i++) {
                                const ptrdiff_t ii = i0 + i;
                                for (j = 0; j < dj; j++) {
                                        const ptrdiff_t jj = j0 + j;
                                        dst[i * dj + j] =
                                                wc[ii * w_si + jj * w_sj] +
                                                wc[jj * w_si + ii * w_sj];
                                }
                        }
                } else {
                        for (i = 0; i < di; i++) {
                                const double *wrow = wc + (i0 + i) * w_si + j0 * w_sj;
                                for (j = 0; j < dj; j++) {
                                        dst[i * dj + j] = wrow[j * w_sj];
                                }
                        }
                }
        }

        apply_op_T_fwd(ot, W_loc, w_ang);
        contract_w_ang(order, ot->n_rad, ot->L_chan, ot->ang_off,
                       w_ang, phi, H, sh, c_vec, use_avx2);
}

/*
 * Build A_ang[0..n_ang-1] from u_beta[0..ngam-1][0..order], phi, and sh
 * for channels described by (L_chan[0..n_rad-1], ang_off[0..n_rad-1]).
 */
static void eval_A_ang_from_ubeta(
        int order, int n_rad, int n_ang,
        const uint8_t *L_chan, const uint8_t *ang_off,
        const double u_beta[SH_MAX_NGAM][5],
        const double phi[5][TAD_SH_MAX_NRAD],
        const double sh[9][17],
        double *A_ang)
{
        const int nbeta = SH_NGAM[order];
        int k, bi, lam, d, m, e;

        for (k = 0; k < n_ang; k++) A_ang[k] = 0.0;

        for (bi = 0; bi < nbeta; bi++) {
                const int bdeg = SH_GAM_DEG[bi];
                const int max_d = order - bdeg;
                const double *ub = u_beta[bi];
                int any_u = 0;
                for (d = 0; d <= max_d; d++) {
                        if (ub[d] != 0.0) { any_u = 1; break; }
                }
                if (!any_u) continue;

                if (bi == 0) {
                        for (lam = 0; lam < n_rad; lam++) {
                                double c_lam = 0.0;
                                for (d = 0; d <= max_d; d++) {
                                        c_lam += ub[d] * phi[d][lam];
                                }
                                if (c_lam == 0.0) continue;
                                const int L = L_chan[lam];
                                const int dL = 2 * L + 1;
                                double *dst = A_ang + ang_off[lam];
                                const double *sl = sh[L];
                                for (m = 0; m < dL; m++) {
                                        dst[m] += c_lam * sl[m];
                                }
                        }
                } else {
                        for (lam = 0; lam < n_rad; lam++) {
                                const int L = L_chan[lam];
                                if (bdeg > L) continue;
                                const int len = SH_DMAT_LEN[L][bi];
                                if (len == 0) continue;
                                double c_lam = 0.0;
                                for (d = 0; d <= max_d; d++) {
                                        c_lam += ub[d] * phi[d][lam];
                                }
                                if (c_lam == 0.0) continue;
                                const int off = SH_DMAT_OFF[L][bi];
                                double *dst = A_ang + ang_off[lam];
                                const double *slp = sh[L - bdeg];
                                for (e = off; e < off + len; e++) {
                                        dst[SH_DMAT_ML[e]] +=
                                                c_lam * SH_DMAT_VAL[e] * slp[SH_DMAT_MLP[e]];
                                }
                        }
                }
        }
}

static void build_u_beta_from_T(
        int order, const double *T_vec,
        const double H[TAD_SH_MAX_NGAM][5],
        double u_beta[SH_MAX_NGAM][5])
{
        const int nbeta = SH_NGAM[order];
        int bi, d, li;

        for (bi = 0; bi < nbeta; bi++) {
                const int bdeg = SH_GAM_DEG[bi];
                const int max_d = order - bdeg;
                for (d = 0; d <= max_d; d++) u_beta[bi][d] = 0.0;
                const int li0 = SH_LEIB_OFF[order][bi];
                const int li1 = SH_LEIB_OFF[order][bi + 1];
                for (li = li0; li < li1; li++) {
                        const double tv = T_vec[SH_LEIB_A[li]];
                        if (tv == 0.0) continue;
                        const double w = SH_LEIB_C[li] * tv;
                        const double *hr = H[SH_LEIB_G[li]];
                        for (d = 0; d <= max_d; d++) {
                                u_beta[bi][d] += w * hr[d];
                        }
                }
        }
}

/*
 * Precompute R_phi[gi][lam] = sum_d H[gi][d] * phi[d][lam] ONCE for all
 * multi-indices gi = 0..SH_NGAM[max_order]-1 and radial channels 0..n_rad-1.
 * Because H[gi][d] is nonzero only for ceil(deg(gi)/2) <= d <= deg(gi) and is
 * independent of the Leibniz derivative order, one table serves order k,
 * k - 1, and k - 2 simultaneously.
 */
static void precompute_R_phi(
        int max_order, int n_rad,
        const double H[TAD_SH_MAX_NGAM][5],
        const double phi[5][TAD_SH_MAX_NRAD],
        double R_phi[SH_MAX_NGAM][TAD_SH_MAX_NRAD])
{
        const int ngam = SH_NGAM[max_order];
        int gi, lam, d;
        for (gi = 0; gi < ngam; gi++) {
                const int gdeg = SH_GAM_DEG[gi];
                const int dmin = (gdeg + 1) >> 1;
                const double *hr = H[gi];
                double *dst = R_phi[gi];
                for (lam = 0; lam < n_rad; lam++) {
                        double acc = 0.0;
                        for (d = dmin; d <= gdeg; d++) {
                                acc += hr[d] * phi[d][lam];
                        }
                        dst[lam] = acc;
                }
        }
}

/*
 * Build transposed A_ang_T[ang * nsym_pad + s] for ALL symmetric derivative
 * components s = 0..SH_SYM_COUNT[order]-1 (zero-padded to nsym_pad) in a
 * single pass over bi = 0..SH_NGAM[order]-1.
 * Each (bi, L) angular derivative D^{(bi)}_L S_L is computed ONCE per unique L
 * present in L_chan, exact-zero D_sh[L][m] entries are skipped, and only
 * nonzero Leibniz entries SH_LEIB_OFF[order][bi..bi+1] are visited.
 */
static void eval_A_ang_all_s_T(
        int order, int nsym_pad, int n_rad,
        const uint8_t *L_chan, const uint8_t *ang_off,
        const double R_phi[SH_MAX_NGAM][TAD_SH_MAX_NRAD],
        const double sh[9][17],
        double *A_ang_T)
{
        const int nbeta = SH_NGAM[order];
        double D_sh[9][17];
        double w_s[16];
        uint16_t L_mask = 0;
        int Lmax_chan = 0;
        int lam, bi, L, m, e, li, s;

        for (lam = 0; lam < n_rad; lam++) {
                const int lval = L_chan[lam];
                L_mask |= (uint16_t)(1u << lval);
                if (lval > Lmax_chan) Lmax_chan = lval;
        }

        /* bi == 0 visits every s in [0, nsym) once with SH_LEIB_C == 1.0,
         * initializing all n_ang * nsym_pad entries (including 0.0 padding). */
        {
                const int li0 = SH_LEIB_OFF[order][0];
                const int li1 = SH_LEIB_OFF[order][1];
                for (lam = 0; lam < n_rad; lam++) {
                        for (s = 0; s < nsym_pad; s++) w_s[s] = 0.0;
                        for (li = li0; li < li1; li++) {
                                w_s[SH_LEIB_A[li]] = R_phi[SH_LEIB_G[li]][lam];
                        }
                        const int lval = L_chan[lam];
                        const int dL = 2 * lval + 1;
                        const double *sl = sh[lval];
                        double *base = A_ang_T + (size_t)ang_off[lam] * (size_t)nsym_pad;
                        for (m = 0; m < dL; m++) {
                                const double sm = sl[m];
                                double *dst = base + (size_t)m * (size_t)nsym_pad;
                                for (s = 0; s < nsym_pad; s++) {
                                        dst[s] = sm * w_s[s];
                                }
                        }
                }
        }

        for (bi = 1; bi < nbeta; bi++) {
                const int bdeg = SH_GAM_DEG[bi];
                if (bdeg > Lmax_chan) continue;

                uint16_t active_L = 0;
                for (L = bdeg; L <= Lmax_chan; L++) {
                        if (!(L_mask & (1u << L))) continue;
                        const int len = SH_DMAT_LEN[L][bi];
                        if (len == 0) continue;
                        active_L |= (uint16_t)(1u << L);
                        const int dL = 2 * L + 1;
                        double *drow = D_sh[L];
                        for (m = 0; m < dL; m++) drow[m] = 0.0;
                        const int off = SH_DMAT_OFF[L][bi];
                        const double *slp = sh[L - bdeg];
                        for (e = off; e < off + len; e++) {
                                drow[SH_DMAT_ML[e]] +=
                                        SH_DMAT_VAL[e] * slp[SH_DMAT_MLP[e]];
                        }
                }
                if (active_L == 0) continue;

                const int li0 = SH_LEIB_OFF[order][bi];
                const int li1 = SH_LEIB_OFF[order][bi + 1];
                for (lam = 0; lam < n_rad; lam++) {
                        const int lval = L_chan[lam];
                        if (!(active_L & (1u << lval))) continue;
                        int any_w = 0;
                        for (s = 0; s < nsym_pad; s++) w_s[s] = 0.0;
                        for (li = li0; li < li1; li++) {
                                const double v = SH_LEIB_C[li] * R_phi[SH_LEIB_G[li]][lam];
                                if (v != 0.0) {
                                        w_s[SH_LEIB_A[li]] = v;
                                        any_w = 1;
                                }
                        }
                        if (!any_w) continue;
                        const int dL = 2 * lval + 1;
                        const double *drow = D_sh[lval];
                        double *base = A_ang_T + (size_t)ang_off[lam] * (size_t)nsym_pad;
                        for (m = 0; m < dL; m++) {
                                const double dm = drow[m];
                                if (dm == 0.0) continue;
                                double *dst = base + (size_t)m * (size_t)nsym_pad;
                                for (s = 0; s < nsym_pad; s++) {
                                        dst[s] += dm * w_s[s];
                                }
                        }
                }
        }
}

void sh_eval_single_block_T(
        int order, int op_id, int lb, int lk,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17],
        double *buf_T, int nsym_pad)
{
        static const int OP_COP[3] = {1, 3, 6};
        const int cop = OP_COP[op_id];
        const int di = 2 * lb + 1;
        const int dj = 2 * lk + 1;
        const SHSingleOpT *ot = &SH_OP_T[op_id][lb * 4 + lk];
        const int n_blk = cop * di * dj;
        const int use_avx2 = sh_cpu_has_avx2_fma();
        double R_phi[SH_MAX_NGAM][TAD_SH_MAX_NRAD];
        double A_ang_T[96 * 16];
        double blk_T[6 * 49 * 16];
        int c, i, j;

        precompute_R_phi(order, ot->n_rad, H, phi, R_phi);
        eval_A_ang_all_s_T(order, nsym_pad, ot->n_rad,
                           ot->L_chan, ot->ang_off, R_phi, sh, A_ang_T);
        apply_op_T_bwd_vec(ot, n_blk, nsym_pad, A_ang_T, blk_T, use_avx2);

        /* Permute C-order blk_T[((c*di+i)*dj+j)*nsym_pad]
         *      -> F-order buf_T[((c*dj+j)*di+i)*nsym_pad]. */
        const size_t row_bytes = sizeof(double) * (size_t)nsym_pad;
        for (c = 0; c < cop; c++) {
                const double *src_c = blk_T + (size_t)c * di * dj * nsym_pad;
                double *dst_c = buf_T + (size_t)c * di * dj * nsym_pad;
                for (j = 0; j < dj; j++) {
                        for (i = 0; i < di; i++) {
                                memcpy(dst_c + (size_t)(j * di + i) * nsym_pad,
                                       src_c + (size_t)(i * dj + j) * nsym_pad,
                                       row_bytes);
                        }
                }
        }
}

void sh_accum_single_ao(
        int order, int op_id, int lb, int lk,
        int di, int dj, int i0, int j0,
        size_t nao, size_t nao2, double *out,
        const int *nz_bo, const double *nz_T, size_t n_nz_bo,
        int nsym_pad, int flip_sign,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17])
{
        static const int OP_COP[3] = {1, 3, 6};
        const int cop = OP_COP[op_id];
        const int nsym = SH_SYM_COUNT[order];
        const SHSingleOpT *ot = &SH_OP_T[op_id][lb * 4 + lk];
        const int n_blk = cop * di * dj;
        double u_beta[SH_MAX_NGAM][5];
        double T_use[SH_MAX_NSYM];
        double A_ang[96];
        double blk[6 * 49];
        size_t iz;
        int s, c, i, j;

        for (iz = 0; iz < n_nz_bo; iz++) {
                const double *tptr = nz_T + iz * nsym_pad;
                if (flip_sign) {
                        for (s = 0; s < nsym; s++) T_use[s] = -tptr[s];
                } else {
                        for (s = 0; s < nsym; s++) T_use[s] = tptr[s];
                }
                build_u_beta_from_T(order, T_use, H, u_beta);
                eval_A_ang_from_ubeta(order, ot->n_rad, ot->n_ang,
                                      ot->L_chan, ot->ang_off,
                                      u_beta, phi, sh, A_ang);
                apply_op_T_bwd(ot, n_blk, A_ang, blk);

                double *out_bo = out + (size_t)nz_bo[iz] * cop * nao2;
                for (c = 0; c < cop; c++) {
                        const double *src_c = blk + c * di * dj;
                        double *dst_c = out_bo + (size_t)c * nao2 + (size_t)j0 * nao + i0;
                        for (j = 0; j < dj; j++) {
                                double *dcol = dst_c + (size_t)j * nao;
                                for (i = 0; i < di; i++) {
                                        dcol[i] = src_c[i * dj + j];
                                }
                        }
                }
        }
}

/* =========================================================================
 * Fused canonical-triangle (ish < jsh) S+D / S+D+Q position & AO kernels
 * ========================================================================= */

static inline void build_concat_channels(
        int max_order, int lb, int lk,
        uint8_t L_chan[SH_MAX_NRAD], uint8_t ang_off[SH_MAX_NRAD],
        int *out_nrad_s, int *out_nrad_sd, int *out_nrad_tot,
        int *out_nang_s, int *out_nang_sd)
{
        const int idx = lb * 4 + lk;
        const SHSingleOpT *os = &SH_OP_T[0][idx];
        const SHSingleOpT *od = &SH_OP_T[1][idx];
        int lam, n_rad = 0, a_off = 0;

        for (lam = 0; lam < os->n_rad; lam++) {
                L_chan[n_rad] = os->L_chan[lam];
                ang_off[n_rad] = (uint8_t)(a_off + os->ang_off[lam]);
                n_rad++;
        }
        *out_nrad_s = n_rad;
        a_off += os->n_ang;
        *out_nang_s = a_off;

        for (lam = 0; lam < od->n_rad; lam++) {
                L_chan[n_rad] = od->L_chan[lam];
                ang_off[n_rad] = (uint8_t)(a_off + od->ang_off[lam]);
                n_rad++;
        }
        *out_nrad_sd = n_rad;
        a_off += od->n_ang;
        *out_nang_sd = a_off;

        if (max_order == 2) {
                const SHSingleOpT *oq = &SH_OP_T[2][idx];
                for (lam = 0; lam < oq->n_rad; lam++) {
                        L_chan[n_rad] = oq->L_chan[lam];
                        ang_off[n_rad] = (uint8_t)(a_off + oq->ang_off[lam]);
                        n_rad++;
                }
        }
        *out_nrad_tot = n_rad;
}

/*
 * Helper to populate Y_0 into w_ang[0..n_ang_tot-1] using bounded stack.
 * Note: marked noinline only if needed; its stack frame (Y_tmp[6*49] = 2.35 KB)
 * does not overlap with h_row/t_tmp, keeping peak stack <= 7.5 KB.
 */
static void fill_moments_y0_w_ang(
        int max_order, int lb, int lk,
        double rx, double ry, double rz,
        int di, int dj, int i0, int j0,
        const double *WS, ptrdiff_t ws_si, ptrdiff_t ws_sj,
        const double *WD, ptrdiff_t wd_sc, ptrdiff_t wd_si, ptrdiff_t wd_sj,
        const double *WQ, ptrdiff_t wq_sc, ptrdiff_t wq_si, ptrdiff_t wq_sj,
        int nang_s, int nang_sd,
        double w_ang[SH_MAX_NANG])
{
        const int idx = lb * 4 + lk;
        const SHSingleOpT *os = &SH_OP_T[0][idx];
        const SHSingleOpT *od = &SH_OP_T[1][idx];
        const int dij = di * dj;
        double Y_tmp[6 * 49];
        int i, j, p;

        const double rx2 = rx * rx, ry2 = ry * ry, rz2 = rz * rz;
        const double rxy = rx * ry, rxz = rx * rz, ryz = ry * rz;

        /* 1. Y_{0, S} (size di*dj <= 49) */
        for (i = 0; i < di; i++) {
                const ptrdiff_t ii = i0 + i;
                for (j = 0; j < dj; j++) {
                        const ptrdiff_t jj = j0 + j;
                        double v = 0.0;
                        if (WS != NULL) {
                                v += WS[ii * ws_si + jj * ws_sj] +
                                     WS[jj * ws_si + ii * ws_sj];
                        }
                        if (WD != NULL) {
                                const ptrdiff_t off_ji = jj * wd_si + ii * wd_sj;
                                v += rx * WD[0 * wd_sc + off_ji] +
                                     ry * WD[1 * wd_sc + off_ji] +
                                     rz * WD[2 * wd_sc + off_ji];
                        }
                        if (max_order == 2 && WQ != NULL) {
                                const ptrdiff_t off_ji = jj * wq_si + ii * wq_sj;
                                v += rx2 * WQ[0 * wq_sc + off_ji] +
                                     rxy * WQ[1 * wq_sc + off_ji] +
                                     ry2 * WQ[2 * wq_sc + off_ji] +
                                     rxz * WQ[3 * wq_sc + off_ji] +
                                     ryz * WQ[4 * wq_sc + off_ji] +
                                     rz2 * WQ[5 * wq_sc + off_ji];
                        }
                        Y_tmp[i * dj + j] = v;
                }
        }
        apply_op_T_fwd(os, Y_tmp, w_ang);

        /* 2. Y_{0, D} (size 3*di*dj <= 147) */
        if (WD != NULL || (max_order == 2 && WQ != NULL)) {
                for (i = 0; i < di; i++) {
                        const ptrdiff_t ii = i0 + i;
                        for (j = 0; j < dj; j++) {
                                const ptrdiff_t jj = j0 + j;
                                double vx = 0.0, vy = 0.0, vz = 0.0;
                                if (WD != NULL) {
                                        const ptrdiff_t oij = ii * wd_si + jj * wd_sj;
                                        const ptrdiff_t oji = jj * wd_si + ii * wd_sj;
                                        vx += WD[0 * wd_sc + oij] + WD[0 * wd_sc + oji];
                                        vy += WD[1 * wd_sc + oij] + WD[1 * wd_sc + oji];
                                        vz += WD[2 * wd_sc + oij] + WD[2 * wd_sc + oji];
                                }
                                if (max_order == 2 && WQ != NULL) {
                                        const ptrdiff_t oji = jj * wq_si + ii * wq_sj;
                                        const double q0 = WQ[0 * wq_sc + oji];
                                        const double q1 = WQ[1 * wq_sc + oji];
                                        const double q2 = WQ[2 * wq_sc + oji];
                                        const double q3 = WQ[3 * wq_sc + oji];
                                        const double q4 = WQ[4 * wq_sc + oji];
                                        const double q5 = WQ[5 * wq_sc + oji];
                                        vx += 2.0 * rx * q0 + ry * q1 + rz * q3;
                                        vy += rx * q1 + 2.0 * ry * q2 + rz * q4;
                                        vz += rx * q3 + ry * q4 + 2.0 * rz * q5;
                                }
                                Y_tmp[0 * dij + i * dj + j] = vx;
                                Y_tmp[1 * dij + i * dj + j] = vy;
                                Y_tmp[2 * dij + i * dj + j] = vz;
                        }
                }
                apply_op_T_fwd(od, Y_tmp, w_ang + nang_s);
        } else {
                memset(w_ang + nang_s, 0, sizeof(double) * (size_t)od->n_ang);
        }

        /* 3. Y_{0, Q} (size 6*di*dj <= 294) */
        if (max_order == 2) {
                const SHSingleOpT *oq = &SH_OP_T[2][idx];
                if (WQ != NULL) {
                        for (p = 0; p < 6; p++) {
                                const double *wqp = WQ + p * wq_sc;
                                double *dst = Y_tmp + p * dij;
                                for (i = 0; i < di; i++) {
                                        const ptrdiff_t ii = i0 + i;
                                        for (j = 0; j < dj; j++) {
                                                const ptrdiff_t jj = j0 + j;
                                                dst[i * dj + j] =
                                                        wqp[ii * wq_si + jj * wq_sj] +
                                                        wqp[jj * wq_si + ii * wq_sj];
                                        }
                                }
                        }
                        apply_op_T_fwd(oq, Y_tmp, w_ang + nang_sd);
                } else {
                        memset(w_ang + nang_sd, 0, sizeof(double) * (size_t)oq->n_ang);
                }
        }
}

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
        int use_avx2)
{
        const int idx = lb * 4 + lk;
        const SHSingleOpT *os = &SH_OP_T[0][idx];
        const SHSingleOpT *od = &SH_OP_T[1][idx];
        const int dij = di * dj;
        uint8_t L_chan[SH_MAX_NRAD];
        uint8_t ang_off[SH_MAX_NRAD];
        int nrad_s, nrad_sd, nrad_tot, nang_s, nang_sd;
        double w_ang[SH_MAX_NANG];
        double Y_sub[3 * 49];
        double t_tmp[16];
        int a, p, i, j, b_idx;

        build_concat_channels(max_order, lb, lk, L_chan, ang_off,
                              &nrad_s, &nrad_sd, &nrad_tot, &nang_s, &nang_sd);

        /* Step 1: Y_0 (order k, all channels S+D(+Q)) -> c_vec */
        fill_moments_y0_w_ang(max_order, lb, lk, rx, ry, rz, di, dj, i0, j0,
                              WS, ws_si, ws_sj, WD, wd_sc, wd_si, wd_sj,
                              WQ, wq_sc, wq_si, wq_sj, nang_s, nang_sd, w_ang);
        contract_w_ang(order, nrad_tot, L_chan, ang_off,
                       w_ang, phi, H, sh, c_vec, use_avx2);

        const int has_q = (max_order == 2 && WQ != NULL);
        if (WD == NULL && !has_q) {
                return;
        }

        /* Step 2: Y_1[a] (order k - 1, a = 0..2, only S or S+D channels!) */
        const int nsym_m1 = SH_SYM_COUNT[order - 1];
        for (a = 0; a < 3; a++) {
                /* Y_{1, a, S} */
                for (i = 0; i < di; i++) {
                        const ptrdiff_t ii = i0 + i;
                        for (j = 0; j < dj; j++) {
                                const ptrdiff_t jj = j0 + j;
                                double v = 0.0;
                                if (WD != NULL) {
                                        v += WD[a * wd_sc + jj * wd_si + ii * wd_sj];
                                }
                                if (has_q) {
                                        const ptrdiff_t oji = jj * wq_si + ii * wq_sj;
                                        if (a == 0) {
                                                v += 2.0 * rx * WQ[0 * wq_sc + oji]
                                                   + ry * WQ[1 * wq_sc + oji]
                                                   + rz * WQ[3 * wq_sc + oji];
                                        } else if (a == 1) {
                                                v += rx * WQ[1 * wq_sc + oji]
                                                   + 2.0 * ry * WQ[2 * wq_sc + oji]
                                                   + rz * WQ[4 * wq_sc + oji];
                                        } else {
                                                v += rx * WQ[3 * wq_sc + oji]
                                                   + ry * WQ[4 * wq_sc + oji]
                                                   + 2.0 * rz * WQ[5 * wq_sc + oji];
                                        }
                                }
                                Y_sub[i * dj + j] = v;
                        }
                }
                apply_op_T_fwd(os, Y_sub, w_ang);

                int nrad_use = nrad_s;
                if (has_q) {
                        for (i = 0; i < di; i++) {
                                const ptrdiff_t ii = i0 + i;
                                for (j = 0; j < dj; j++) {
                                        const ptrdiff_t jj = j0 + j;
                                        const ptrdiff_t oji = jj * wq_si + ii * wq_sj;
                                        if (a == 0) {
                                                Y_sub[0 * dij + i * dj + j] = 2.0 * WQ[0 * wq_sc + oji];
                                                Y_sub[1 * dij + i * dj + j] = WQ[1 * wq_sc + oji];
                                                Y_sub[2 * dij + i * dj + j] = WQ[3 * wq_sc + oji];
                                        } else if (a == 1) {
                                                Y_sub[0 * dij + i * dj + j] = WQ[1 * wq_sc + oji];
                                                Y_sub[1 * dij + i * dj + j] = 2.0 * WQ[2 * wq_sc + oji];
                                                Y_sub[2 * dij + i * dj + j] = WQ[4 * wq_sc + oji];
                                        } else {
                                                Y_sub[0 * dij + i * dj + j] = WQ[3 * wq_sc + oji];
                                                Y_sub[1 * dij + i * dj + j] = WQ[4 * wq_sc + oji];
                                                Y_sub[2 * dij + i * dj + j] = 2.0 * WQ[5 * wq_sc + oji];
                                        }
                                }
                        }
                        apply_op_T_fwd(od, Y_sub, w_ang + nang_s);
                        nrad_use = nrad_sd;
                }

                contract_w_ang(order - 1, nrad_use, L_chan, ang_off,
                               w_ang, phi, H, sh, t_tmp, use_avx2);
                for (b_idx = 0; b_idx < nsym_m1; b_idx++) {
                        c_vec[SH_IDX_PLUS1[order][b_idx][a]] +=
                                (double)SH_MULT_PLUS1[order][b_idx][a] * t_tmp[b_idx];
                }
        }

        /* Step 3: Y_2[p] (order k - 2, p = 0..5 in packed jj order, S channels only!) */
        if (has_q && order >= 2) {
                const int nsym_m2 = SH_SYM_COUNT[order - 2];
                for (p = 0; p < 6; p++) {
                        const double *wqp = WQ + p * wq_sc;
                        for (i = 0; i < di; i++) {
                                const ptrdiff_t ii = i0 + i;
                                for (j = 0; j < dj; j++) {
                                        const ptrdiff_t jj = j0 + j;
                                        Y_sub[i * dj + j] = wqp[jj * wq_si + ii * wq_sj];
                                }
                        }
                        apply_op_T_fwd(os, Y_sub, w_ang);
                        contract_w_ang(order - 2, nrad_s, L_chan, ang_off,
                                       w_ang, phi, H, sh, t_tmp, use_avx2);
                        for (b_idx = 0; b_idx < nsym_m2; b_idx++) {
                                c_vec[SH_IDX_PLUS2[order][b_idx][p]] +=
                                        (double)SH_MULT_PLUS2[order][b_idx][p] * t_tmp[b_idx];
                        }
                }
        }
}

void sh_eval_moments_buf_T(
        int order, int max_order, int lb, int lk,
        double rx, double ry, double rz,
        const double phi[5][TAD_SH_MAX_NRAD],
        const double H[TAD_SH_MAX_NGAM][5],
        const double sh[9][17],
        double *buf_M, int nsym_pad)
{
        const int idx = lb * 4 + lk;
        const SHSingleOpT *os = &SH_OP_T[0][idx];
        const SHSingleOpT *od = &SH_OP_T[1][idx];
        const int di = 2 * lb + 1;
        const int dj = 2 * lk + 1;
        const int dij = di * dj;
        const int use_avx2 = sh_cpu_has_avx2_fma();
        uint8_t L_chan[SH_MAX_NRAD];
        uint8_t ang_off[SH_MAX_NRAD];
        int nrad_s, nrad_sd, nrad_tot, nang_s, nang_sd;
        double R_phi[SH_MAX_NGAM][TAD_SH_MAX_NRAD];
        double A_ang_T[SH_MAX_NANG * 16];
        double dS_T[49 * 12];
        double dD_T[3 * 49 * 12];
        int s, b, g, a, p, q;

        build_concat_channels(max_order, lb, lk, L_chan, ang_off,
                              &nrad_s, &nrad_sd, &nrad_tot, &nang_s, &nang_sd);
        precompute_R_phi(order, nrad_tot, H, phi, R_phi);

        double *buf_S = buf_M;
        double *buf_D_ij = buf_M + (size_t)1 * dij * nsym_pad;
        double *buf_D_ji = buf_M + (size_t)4 * dij * nsym_pad;
        double *buf_Q_ij = buf_M + (size_t)7 * dij * nsym_pad;
        double *buf_Q_ji = buf_M + (size_t)13 * dij * nsym_pad;

        const double rv[3] = {rx, ry, rz};
        const double rx2 = rx * rx, ry2 = ry * ry, rz2 = rz * rz;
        const double rxy = rx * ry, rxz = rx * rz, ryz = ry * rz;

        /* Step 1: Order k direct blocks (vectorized across all nsym_pad lanes
         * with a single pass over SH_T) + 0th-order parallel-axis mirror terms. */
        eval_A_ang_all_s_T(order, nsym_pad, nrad_tot,
                           L_chan, ang_off, R_phi, sh, A_ang_T);
        apply_op_T_bwd_vec(os, dij, nsym_pad, A_ang_T, buf_S, use_avx2);
        apply_op_T_bwd_vec(od, 3 * dij, nsym_pad,
                           A_ang_T + (size_t)nang_s * (size_t)nsym_pad,
                           buf_D_ij, use_avx2);

        /* Looping s = 0..nsym_pad-1 also zero-initializes padding lanes. */
        for (a = 0; a < 3; a++) {
                const double ra = rv[a];
                for (q = 0; q < dij; q++) {
                        const double *src_s = buf_S + (size_t)q * nsym_pad;
                        const double *src_d = buf_D_ij + (size_t)(a * dij + q) * nsym_pad;
                        double *dst_d = buf_D_ji + (size_t)(a * dij + q) * nsym_pad;
                        for (s = 0; s < nsym_pad; s++) {
                                dst_d[s] = src_d[s] + ra * src_s[s];
                        }
                }
        }
        if (max_order == 2) {
                const SHSingleOpT *oq = &SH_OP_T[2][idx];
                apply_op_T_bwd_vec(oq, 6 * dij, nsym_pad,
                                   A_ang_T + (size_t)nang_sd * (size_t)nsym_pad,
                                   buf_Q_ij, use_avx2);
                for (q = 0; q < dij; q++) {
                        const double *sp = buf_S + (size_t)q * nsym_pad;
                        const double *dx = buf_D_ij + (size_t)(0 * dij + q) * nsym_pad;
                        const double *dy = buf_D_ij + (size_t)(1 * dij + q) * nsym_pad;
                        const double *dz = buf_D_ij + (size_t)(2 * dij + q) * nsym_pad;
                        const double *q0 = buf_Q_ij + (size_t)(0 * dij + q) * nsym_pad;
                        const double *q1 = buf_Q_ij + (size_t)(1 * dij + q) * nsym_pad;
                        const double *q2 = buf_Q_ij + (size_t)(2 * dij + q) * nsym_pad;
                        const double *q3 = buf_Q_ij + (size_t)(3 * dij + q) * nsym_pad;
                        const double *q4 = buf_Q_ij + (size_t)(4 * dij + q) * nsym_pad;
                        const double *q5 = buf_Q_ij + (size_t)(5 * dij + q) * nsym_pad;
                        double *o0 = buf_Q_ji + (size_t)(0 * dij + q) * nsym_pad;
                        double *o1 = buf_Q_ji + (size_t)(1 * dij + q) * nsym_pad;
                        double *o2 = buf_Q_ji + (size_t)(2 * dij + q) * nsym_pad;
                        double *o3 = buf_Q_ji + (size_t)(3 * dij + q) * nsym_pad;
                        double *o4 = buf_Q_ji + (size_t)(4 * dij + q) * nsym_pad;
                        double *o5 = buf_Q_ji + (size_t)(5 * dij + q) * nsym_pad;
                        for (s = 0; s < nsym_pad; s++) {
                                const double sv = sp[s];
                                o0[s] = q0[s] + 2.0 * rx * dx[s] + rx2 * sv;
                                o1[s] = q1[s] + ry * dx[s] + rx * dy[s] + rxy * sv;
                                o2[s] = q2[s] + 2.0 * ry * dy[s] + ry2 * sv;
                                o3[s] = q3[s] + rz * dx[s] + rx * dz[s] + rxz * sv;
                                o4[s] = q4[s] + rz * dy[s] + ry * dz[s] + ryz * sv;
                                o5[s] = q5[s] + 2.0 * rz * dz[s] + rz2 * sv;
                        }
                }
        }

        /* Step 2: Order k - 1 mirror Leibniz terms for D_ji and Q_ji. */
        const int ord1 = order - 1;
        const int nsym_m1 = SH_SYM_COUNT[ord1];
        const int pad_m1 = (nsym_m1 == 1) ? 1 : ((nsym_m1 + 3) & ~3);
        const int nr_m1 = (max_order == 2) ? nrad_sd : nrad_s;
        eval_A_ang_all_s_T(ord1, pad_m1, nr_m1,
                           L_chan, ang_off, R_phi, sh, A_ang_T);
        if (pad_m1 == 1) {
                apply_op_T_bwd(os, dij, A_ang_T, dS_T);
                if (max_order == 2) {
                        apply_op_T_bwd(od, 3 * dij, A_ang_T + nang_s, dD_T);
                }
        } else {
                apply_op_T_bwd_vec(os, dij, pad_m1, A_ang_T, dS_T, use_avx2);
                if (max_order == 2) {
                        apply_op_T_bwd_vec(od, 3 * dij, pad_m1,
                                           A_ang_T + (size_t)nang_s * (size_t)pad_m1,
                                           dD_T, use_avx2);
                }
        }
        for (b = 0; b < nsym_m1; b++) {
                for (a = 0; a < 3; a++) {
                        const int s_dst = SH_IDX_PLUS1[order][b][a];
                        const double mult = (double)SH_MULT_PLUS1[order][b][a];
                        for (q = 0; q < dij; q++) {
                                const double sv = mult * dS_T[(size_t)q * pad_m1 + b];
                                buf_D_ji[(size_t)(a * dij + q) * nsym_pad + s_dst] += sv;
                                if (max_order == 2) {
                                        const double dx = mult * dD_T[(size_t)(0 * dij + q) * pad_m1 + b];
                                        const double dy = mult * dD_T[(size_t)(1 * dij + q) * pad_m1 + b];
                                        const double dz = mult * dD_T[(size_t)(2 * dij + q) * pad_m1 + b];
                                        if (a == 0) {
                                                buf_Q_ji[(size_t)(0 * dij + q) * nsym_pad + s_dst] += 2.0 * (dx + rx * sv);
                                                buf_Q_ji[(size_t)(1 * dij + q) * nsym_pad + s_dst] += dy + ry * sv;
                                                buf_Q_ji[(size_t)(3 * dij + q) * nsym_pad + s_dst] += dz + rz * sv;
                                        } else if (a == 1) {
                                                buf_Q_ji[(size_t)(1 * dij + q) * nsym_pad + s_dst] += dx + rx * sv;
                                                buf_Q_ji[(size_t)(2 * dij + q) * nsym_pad + s_dst] += 2.0 * (dy + ry * sv);
                                                buf_Q_ji[(size_t)(4 * dij + q) * nsym_pad + s_dst] += dz + rz * sv;
                                        } else {
                                                buf_Q_ji[(size_t)(3 * dij + q) * nsym_pad + s_dst] += dx + rx * sv;
                                                buf_Q_ji[(size_t)(4 * dij + q) * nsym_pad + s_dst] += dy + ry * sv;
                                                buf_Q_ji[(size_t)(5 * dij + q) * nsym_pad + s_dst] += 2.0 * (dz + rz * sv);
                                        }
                                }
                        }
                }
        }

        /* Step 3: Order k - 2 mirror Leibniz terms for Q_ji (S channels only). */
        if (max_order == 2 && order >= 2) {
                const int ord2 = order - 2;
                const int nsym_m2 = SH_SYM_COUNT[ord2];
                const int pad_m2 = (nsym_m2 == 1) ? 1 : ((nsym_m2 + 3) & ~3);
                eval_A_ang_all_s_T(ord2, pad_m2, nrad_s,
                                   L_chan, ang_off, R_phi, sh, A_ang_T);
                if (pad_m2 == 1) {
                        apply_op_T_bwd(os, dij, A_ang_T, dS_T);
                } else {
                        apply_op_T_bwd_vec(os, dij, pad_m2, A_ang_T, dS_T, use_avx2);
                }
                for (g = 0; g < nsym_m2; g++) {
                        for (p = 0; p < 6; p++) {
                                const int s_dst = SH_IDX_PLUS2[order][g][p];
                                const double mult = (double)SH_MULT_PLUS2[order][g][p];
                                double *dst_p = buf_Q_ji + (size_t)p * dij * nsym_pad + s_dst;
                                for (q = 0; q < dij; q++) {
                                        dst_p[(size_t)q * nsym_pad] += mult * dS_T[(size_t)q * pad_m2 + g];
                                }
                        }
                }
        }
}

/*
 * Helper to scatter direct (ish, jsh) + 0th-order mirror (jsh, ish) blocks
 * using pure writes (=) to avoid Linux COW zero-page double faults on freshly
 * zero-allocated output buffers.
 */
static void scatter_moments_order0_blocks(
        int max_order, int lb, int lk,
        double rx, double ry, double rz,
        int di, int dj, int i0, int j0,
        size_t nao, size_t nao2,
        double *out_s_bo, double *out_d_bo, double *out_q_bo,
        int nang_s, int nang_sd,
        const double A_ang[SH_MAX_NANG])
{
        const int idx = lb * 4 + lk;
        const SHSingleOpT *os = &SH_OP_T[0][idx];
        const SHSingleOpT *od = &SH_OP_T[1][idx];
        const int dij = di * dj;
        const int is_diag = (i0 == j0 && di == dj);
        double dS[49];
        double dD[3 * 49];
        double dQ[6 * 49];
        int i, j, c;

        apply_op_T_bwd(os, dij, A_ang, dS);
        apply_op_T_bwd(od, 3 * dij, A_ang + nang_s, dD);
        if (max_order == 2) {
                const SHSingleOpT *oq = &SH_OP_T[2][idx];
                apply_op_T_bwd(oq, 6 * dij, A_ang + nang_sd, dQ);
        }

        const double rx2 = rx * rx, ry2 = ry * ry, rz2 = rz * rz;
        const double rxy = rx * ry, rxz = rx * rz, ryz = ry * rz;

        /* S: direct (ish, jsh) and mirror (jsh, ish) */
        if (out_s_bo != NULL) {
                for (j = 0; j < dj; j++) {
                        double *dcol = out_s_bo + (size_t)(j0 + j) * nao + i0;
                        for (i = 0; i < di; i++) dcol[i] = dS[i * dj + j];
                }
                if (!is_diag) {
                        for (i = 0; i < di; i++) {
                                double *mcol = out_s_bo + (size_t)(i0 + i) * nao + j0;
                                for (j = 0; j < dj; j++) mcol[j] = dS[i * dj + j];
                        }
                }
        }

        /* D: direct (ish, jsh) and parallel-axis shifted mirror (jsh, ish) */
        if (out_d_bo != NULL) {
                const double rv[3] = {rx, ry, rz};
                for (c = 0; c < 3; c++) {
                        double *dc = out_d_bo + (size_t)c * nao2;
                        const double *src = dD + c * dij;
                        for (j = 0; j < dj; j++) {
                                double *dcol = dc + (size_t)(j0 + j) * nao + i0;
                                for (i = 0; i < di; i++) dcol[i] = src[i * dj + j];
                        }
                        if (!is_diag) {
                                const double rc = rv[c];
                                for (i = 0; i < di; i++) {
                                        double *mcol = dc + (size_t)(i0 + i) * nao + j0;
                                        for (j = 0; j < dj; j++) {
                                                mcol[j] = src[i * dj + j] + rc * dS[i * dj + j];
                                        }
                                }
                        }
                }
        }

        /* Q6: direct (ish, jsh) and parallel-axis shifted mirror (jsh, ish) */
        if (max_order == 2 && out_q_bo != NULL) {
                for (c = 0; c < 6; c++) {
                        double *qc = out_q_bo + (size_t)c * nao2;
                        const double *src = dQ + c * dij;
                        for (j = 0; j < dj; j++) {
                                double *dcol = qc + (size_t)(j0 + j) * nao + i0;
                                for (i = 0; i < di; i++) dcol[i] = src[i * dj + j];
                        }
                }
                if (!is_diag) {
                        double *q0 = out_q_bo + 0 * nao2;
                        double *q1 = out_q_bo + 1 * nao2;
                        double *q2 = out_q_bo + 2 * nao2;
                        double *q3 = out_q_bo + 3 * nao2;
                        double *q4 = out_q_bo + 4 * nao2;
                        double *q5 = out_q_bo + 5 * nao2;
                        for (i = 0; i < di; i++) {
                                const size_t moff = (size_t)(i0 + i) * nao + j0;
                                for (j = 0; j < dj; j++) {
                                        const int qij = i * dj + j;
                                        const double sv = dS[qij];
                                        const double dx = dD[0 * dij + qij];
                                        const double dy = dD[1 * dij + qij];
                                        const double dz = dD[2 * dij + qij];
                                        q0[moff + j] = dQ[0 * dij + qij] + 2.0 * rx * dx + rx2 * sv;
                                        q1[moff + j] = dQ[1 * dij + qij] + ry * dx + rx * dy + rxy * sv;
                                        q2[moff + j] = dQ[2 * dij + qij] + 2.0 * ry * dy + ry2 * sv;
                                        q3[moff + j] = dQ[3 * dij + qij] + rz * dx + rx * dz + rxz * sv;
                                        q4[moff + j] = dQ[4 * dij + qij] + rz * dy + ry * dz + ryz * sv;
                                        q5[moff + j] = dQ[5 * dij + qij] + 2.0 * rz * dz + rz2 * sv;
                                }
                        }
                }
        }
}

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
        const double sh[9][17])
{
        const int idx = lb * 4 + lk;
        const SHSingleOpT *os = &SH_OP_T[0][idx];
        const SHSingleOpT *od = &SH_OP_T[1][idx];
        const int nsym = SH_SYM_COUNT[order];
        const int nsym_m1 = SH_SYM_COUNT[order - 1];
        const int dij = di * dj;
        uint8_t L_chan[SH_MAX_NRAD];
        uint8_t ang_off[SH_MAX_NRAD];
        int nrad_s, nrad_sd, nrad_tot, nang_s, nang_sd;
        double u_beta[SH_MAX_NGAM][5];
        double T_use[SH_MAX_NSYM];
        double T_sub[SH_MAX_NSYM];
        double A_ang[SH_MAX_NANG];
        double blk_tmp[3 * 49];
        size_t iz;
        int s, a, p, i, j;

        build_concat_channels(max_order, lb, lk, L_chan, ang_off,
                              &nrad_s, &nrad_sd, &nrad_tot, &nang_s, &nang_sd);
        const int nang_tot = (max_order == 2)
                           ? (nang_sd + SH_OP_T[2][idx].n_ang)
                           : nang_sd;
        const int need_q = (max_order == 2 && out_q != NULL);

        for (iz = 0; iz < n_nz_bo; iz++) {
                const int bo = nz_bo[iz];
                const double *tptr = nz_T + iz * nsym_pad;
                if (flip_sign) {
                        for (s = 0; s < nsym; s++) T_use[s] = -tptr[s];
                } else {
                        for (s = 0; s < nsym; s++) T_use[s] = tptr[s];
                }

                double *os_bo = (out_s != NULL) ? (out_s + (size_t)bo * nao2) : NULL;
                double *od_bo = (out_d != NULL) ? (out_d + (size_t)bo * 3 * nao2) : NULL;
                double *oq_bo = need_q ? (out_q + (size_t)bo * 6 * nao2) : NULL;

                /* Step A: Order k (direct + 0th-order mirror shift).
                 * Pure-write scatter avoids Linux COW zero-page double faults
                 * on freshly zero-allocated output buffers; Steps B/C then
                 * accumulate into the writable mirror block. */
                build_u_beta_from_T(order, T_use, H, u_beta);
                eval_A_ang_from_ubeta(order, nrad_tot, nang_tot,
                                      L_chan, ang_off, u_beta, phi, sh, A_ang);
                scatter_moments_order0_blocks(
                        max_order, lb, lk, rx, ry, rz, di, dj, i0, j0,
                        nao, nao2, os_bo, od_bo, oq_bo, nang_s, nang_sd,
                        A_ang);

                /* Step B: Order k - 1 (mirror shift for D and Q) */
                if (od_bo != NULL || oq_bo != NULL) {
                        for (a = 0; a < 3; a++) {
                                int any_nz = 0;
                                for (s = 0; s < nsym_m1; s++) {
                                        const double v = (double)SH_MULT_PLUS1[order][s][a] *
                                                         T_use[SH_IDX_PLUS1[order][s][a]];
                                        T_sub[s] = v;
                                        if (v != 0.0) any_nz = 1;
                                }
                                if (!any_nz) continue;

                                build_u_beta_from_T(order - 1, T_sub, H, u_beta);
                                const int nr_u = (oq_bo != NULL) ? nrad_sd : nrad_s;
                                const int na_u = (oq_bo != NULL) ? nang_sd : nang_s;
                                eval_A_ang_from_ubeta(order - 1, nr_u, na_u,
                                                      L_chan, ang_off, u_beta, phi, sh, A_ang);

                                /* dS1[a] */
                                apply_op_T_bwd(os, dij, A_ang, blk_tmp);
                                if (od_bo != NULL) {
                                        double *da = od_bo + (size_t)a * nao2;
                                        for (i = 0; i < di; i++) {
                                                double *mcol = da + (size_t)(i0 + i) * nao + j0;
                                                for (j = 0; j < dj; j++) {
                                                        mcol[j] += blk_tmp[i * dj + j];
                                                }
                                        }
                                }
                                if (oq_bo != NULL) {
                                        double *q0 = oq_bo + 0 * nao2;
                                        double *q1 = oq_bo + 1 * nao2;
                                        double *q2 = oq_bo + 2 * nao2;
                                        double *q3 = oq_bo + 3 * nao2;
                                        double *q4 = oq_bo + 4 * nao2;
                                        double *q5 = oq_bo + 5 * nao2;
                                        for (i = 0; i < di; i++) {
                                                const size_t moff = (size_t)(i0 + i) * nao + j0;
                                                for (j = 0; j < dj; j++) {
                                                        const double sv = blk_tmp[i * dj + j];
                                                        if (a == 0) {
                                                                q0[moff + j] += 2.0 * rx * sv;
                                                                q1[moff + j] += ry * sv;
                                                                q3[moff + j] += rz * sv;
                                                        } else if (a == 1) {
                                                                q1[moff + j] += rx * sv;
                                                                q2[moff + j] += 2.0 * ry * sv;
                                                                q4[moff + j] += rz * sv;
                                                        } else {
                                                                q3[moff + j] += rx * sv;
                                                                q4[moff + j] += ry * sv;
                                                                q5[moff + j] += 2.0 * rz * sv;
                                                        }
                                                }
                                        }

                                        /* dD1[a] */
                                        apply_op_T_bwd(od, 3 * dij, A_ang + nang_s, blk_tmp);
                                        for (i = 0; i < di; i++) {
                                                const size_t moff = (size_t)(i0 + i) * nao + j0;
                                                for (j = 0; j < dj; j++) {
                                                        const int qij = i * dj + j;
                                                        const double dx = blk_tmp[0 * dij + qij];
                                                        const double dy = blk_tmp[1 * dij + qij];
                                                        const double dz = blk_tmp[2 * dij + qij];
                                                        if (a == 0) {
                                                                q0[moff + j] += 2.0 * dx;
                                                                q1[moff + j] += dy;
                                                                q3[moff + j] += dz;
                                                        } else if (a == 1) {
                                                                q1[moff + j] += dx;
                                                                q2[moff + j] += 2.0 * dy;
                                                                q4[moff + j] += dz;
                                                        } else {
                                                                q3[moff + j] += dx;
                                                                q4[moff + j] += dy;
                                                                q5[moff + j] += 2.0 * dz;
                                                        }
                                                }
                                        }
                                }
                        }
                }

                /* Step C: Order k - 2 (mirror shift for Q, S channels only!) */
                if (oq_bo != NULL && order >= 2) {
                        const int nsym_m2 = SH_SYM_COUNT[order - 2];
                        for (p = 0; p < 6; p++) {
                                int any_nz = 0;
                                for (s = 0; s < nsym_m2; s++) {
                                        const double v = (double)SH_MULT_PLUS2[order][s][p] *
                                                         T_use[SH_IDX_PLUS2[order][s][p]];
                                        T_sub[s] = v;
                                        if (v != 0.0) any_nz = 1;
                                }
                                if (!any_nz) continue;

                                build_u_beta_from_T(order - 2, T_sub, H, u_beta);
                                eval_A_ang_from_ubeta(order - 2, nrad_s, nang_s,
                                                      L_chan, ang_off, u_beta, phi, sh, A_ang);
                                apply_op_T_bwd(os, dij, A_ang, blk_tmp);

                                double *qp = oq_bo + (size_t)p * nao2;
                                for (i = 0; i < di; i++) {
                                        double *mcol = qp + (size_t)(i0 + i) * nao + j0;
                                        for (j = 0; j < dj; j++) {
                                                mcol[j] += blk_tmp[i * dj + j];
                                        }
                                }
                        }
                }
        }
}

/* =========================================================================
 * Primal (k = 0) drivers: GTOint2c_sh (single-op) & GTOint2c_moments (fused)
 * ========================================================================= */

static void eval_single_primal_pair(
        int op_id, int ish, int jsh,
        double *mat, size_t naoi, size_t naoj, size_t i0, size_t j0,
        int *atm, int *bas, double *env, int use_avx2)
{
        static const int OP_COP[3] = {1, 3, 6};
        const int cop = OP_COP[op_id];
        const int ai = bas[ish * BAS_SLOTS + ATOM_OF];
        const int aj = bas[jsh * BAS_SLOTS + ATOM_OF];
        const int lb = bas[ish * BAS_SLOTS + ANG_OF];
        const int lk = bas[jsh * BAS_SLOTS + ANG_OF];
        const int di = 2 * lb + 1;
        const int dj = 2 * lk + 1;
        const int npi = bas[ish * BAS_SLOTS + NPRIM_OF];
        const int npj = bas[jsh * BAS_SLOTS + NPRIM_OF];
        const double *ea = env + bas[ish * BAS_SLOTS + PTR_EXP];
        const double *ca = env + bas[ish * BAS_SLOTS + PTR_COEFF];
        const double *eb = env + bas[jsh * BAS_SLOTS + PTR_EXP];
        const double *cb = env + bas[jsh * BAS_SLOTS + PTR_COEFF];
        const double *ri = env + atm[ai * ATM_SLOTS + PTR_COORD];
        const double *rj = env + atm[aj * ATM_SLOTS + PTR_COORD];

        const double rx = rj[0] - ri[0];
        const double ry = rj[1] - ri[1];
        const double rz = rj[2] - ri[2];

        double phi[5][TAD_SH_MAX_NRAD];
        double H[TAD_SH_MAX_NGAM][5];
        double sh[9][17];
        const size_t nmat = naoi * naoj;
        int c, i, j;

        if (!sh_eval_radial_and_geom(0, op_id, lb, lk, rx, ry, rz,
                                     npi, ea, ca, npj, eb, cb,
                                     phi, H, sh, use_avx2)) {
                for (c = 0; c < cop; c++) {
                        double *dst = mat + (size_t)c * nmat + j0 * naoi + i0;
                        for (j = 0; j < dj; j++) {
                                memset(dst + (size_t)j * naoi, 0, sizeof(double) * (size_t)di);
                        }
                }
                return;
        }

        const SHSingleOpT *ot = &SH_OP_T[op_id][lb * 4 + lk];
        double A_ang[96];
        double blk[6 * 49];
        int lam, m;

        for (lam = 0; lam < ot->n_rad; lam++) {
                const int L = ot->L_chan[lam];
                const int dL = 2 * L + 1;
                const double pv = phi[0][lam];
                double *dst = A_ang + ot->ang_off[lam];
                const double *sl = sh[L];
                for (m = 0; m < dL; m++) dst[m] = pv * sl[m];
        }
        apply_op_T_bwd(ot, cop * di * dj, A_ang, blk);

        for (c = 0; c < cop; c++) {
                const double *src = blk + c * di * dj;
                double *dst = mat + (size_t)c * nmat + j0 * naoi + i0;
                for (j = 0; j < dj; j++) {
                        double *dcol = dst + (size_t)j * naoi;
                        for (i = 0; i < di; i++) {
                                dcol[i] = src[i * dj + j];
                        }
                }
        }
}

int GTOint2c_sh(int op_id, int hermitian, double *mat, int *shls_slice,
                const int *pairs, int npairs, int *ao_loc,
                int *atm, int natm, int *bas, int nbas, double *env)
{
        static const int OP_COP[3] = {1, 3, 6};
        (void)natm;
        if (!sh_int2c_supported(1, op_id, 0, bas, nbas)) {
                return 0;
        }
        const int use_avx2 = sh_cpu_has_avx2_fma();
        const int ish0 = shls_slice[0];
        const int ish1 = shls_slice[1];
        const int jsh0 = shls_slice[2];
        const int jsh1 = shls_slice[3];
        const int nish = ish1 - ish0;
        const int njsh = jsh1 - jsh0;
        const size_t naoi = (size_t)(ao_loc[ish1] - ao_loc[ish0]);
        const size_t naoj = (size_t)(ao_loc[jsh1] - ao_loc[jsh0]);

        if (pairs == NULL) {
                int ij;
#pragma omp parallel for schedule(dynamic, 4)
                for (ij = 0; ij < nish * njsh; ij++) {
                        const int li = ij / njsh;
                        const int lj = ij % njsh;
                        if (hermitian && li > lj) continue;
                        const int ish = li + ish0;
                        const int jsh = lj + jsh0;
                        eval_single_primal_pair(
                                op_id, ish, jsh, mat, naoi, naoj,
                                (size_t)(ao_loc[ish] - ao_loc[ish0]),
                                (size_t)(ao_loc[jsh] - ao_loc[jsh0]),
                                atm, bas, env, use_avx2);
                }
        } else {
                int n;
#pragma omp parallel for schedule(dynamic, 4)
                for (n = 0; n < npairs; n++) {
                        const int ish = pairs[2 * n];
                        const int jsh = pairs[2 * n + 1];
                        if (hermitian && ish > jsh) continue;
                        eval_single_primal_pair(
                                op_id, ish, jsh, mat, naoi, naoj,
                                (size_t)(ao_loc[ish] - ao_loc[ish0]),
                                (size_t)(ao_loc[jsh] - ao_loc[jsh0]),
                                atm, bas, env, use_avx2);
                }
        }

        if (hermitian) {
                const int cop = OP_COP[op_id];
                int c;
                for (c = 0; c < cop; c++) {
                        NPdsymm_triu((int)naoi, mat + (size_t)c * naoi * naoi, SH_HERMITIAN);
                }
        }
        return 1;
}

static void eval_moments_primal_pair(
        int max_order, int ish, int jsh,
        double *out_s, double *out_d, double *out_q,
        size_t nao, size_t nao2,
        const int *ao_loc, const int *atm, const int *bas, const double *env,
        int use_avx2)
{
        const int ai = bas[ish * BAS_SLOTS + ATOM_OF];
        const int aj = bas[jsh * BAS_SLOTS + ATOM_OF];
        const int lb = bas[ish * BAS_SLOTS + ANG_OF];
        const int lk = bas[jsh * BAS_SLOTS + ANG_OF];
        const int i0 = ao_loc[ish];
        const int j0 = ao_loc[jsh];
        const int di = ao_loc[ish + 1] - i0;
        const int dj = ao_loc[jsh + 1] - j0;
        const int npi = bas[ish * BAS_SLOTS + NPRIM_OF];
        const int npj = bas[jsh * BAS_SLOTS + NPRIM_OF];
        const double *ea = env + bas[ish * BAS_SLOTS + PTR_EXP];
        const double *ca = env + bas[ish * BAS_SLOTS + PTR_COEFF];
        const double *eb = env + bas[jsh * BAS_SLOTS + PTR_EXP];
        const double *cb = env + bas[jsh * BAS_SLOTS + PTR_COEFF];
        const double *ri = env + atm[ai * ATM_SLOTS + PTR_COORD];
        const double *rj = env + atm[aj * ATM_SLOTS + PTR_COORD];

        const double rx = rj[0] - ri[0];
        const double ry = rj[1] - ri[1];
        const double rz = rj[2] - ri[2];

        double phi[5][TAD_SH_MAX_NRAD];
        double H[TAD_SH_MAX_NGAM][5];
        double sh[9][17];
        const int os_id = (max_order == 2) ? SH_OPSET_SDQ6 : SH_OPSET_SD;

        if (!sh_eval_radial_and_geom(0, os_id, lb, lk, rx, ry, rz,
                                     npi, ea, ca, npj, eb, cb,
                                     phi, H, sh, use_avx2)) {
                return;
        }

        uint8_t L_chan[SH_MAX_NRAD];
        uint8_t ang_off[SH_MAX_NRAD];
        int nrad_s, nrad_sd, nrad_tot, nang_s, nang_sd;
        double A_ang[SH_MAX_NANG];
        int lam, m;

        build_concat_channels(max_order, lb, lk, L_chan, ang_off,
                              &nrad_s, &nrad_sd, &nrad_tot, &nang_s, &nang_sd);
        for (lam = 0; lam < nrad_tot; lam++) {
                const int L = L_chan[lam];
                const int dL = 2 * L + 1;
                const double pv = phi[0][lam];
                double *dst = A_ang + ang_off[lam];
                const double *sl = sh[L];
                for (m = 0; m < dL; m++) dst[m] = pv * sl[m];
        }

        scatter_moments_order0_blocks(
                max_order, lb, lk, rx, ry, rz, di, dj, i0, j0,
                nao, nao2, out_s, out_d, out_q, nang_s, nang_sd,
                A_ang);
}

int GTOint2c_moments(int max_order,
                     double *out_s, double *out_d, double *out_q,
                     const int *pairs, int npairs,
                     int *ao_loc, int *atm, int natm,
                     int *bas, int nbas, double *env)
{
        (void)natm;
        if (!sh_moments_supported(max_order, bas, nbas)) {
                return 0;
        }
        if (nbas == 0) {
                return 1;
        }
        const int use_avx2 = sh_cpu_has_avx2_fma();
        const size_t nao = (size_t)ao_loc[nbas];
        const size_t nao2 = nao * nao;

        if (pairs == NULL) {
                const int64_t ntri = ((int64_t)nbas * (nbas + 1)) / 2;
                int64_t idx;
#pragma omp parallel for schedule(dynamic, 4)
                for (idx = 0; idx < ntri; idx++) {
                        /* Map triangular index idx in [0, nbas*(nbas+1)/2) -> ish <= jsh */
                        int ish = (int)((-1.0 + sqrt(1.0 + 8.0 * (double)idx)) * 0.5);
                        int64_t tri = ((int64_t)ish * (ish + 1)) / 2;
                        while (tri + ish < idx) {
                                ish++;
                                tri += ish;
                        }
                        while (tri > idx) {
                                ish--;
                                tri -= (ish + 1);
                        }
                        /* Now 0 <= jsh_rev <= ish; flip to upper triangle (jsh_rev, ish). */
                        const int a_sh = (int)(idx - tri);
                        const int b_sh = ish;
                        eval_moments_primal_pair(
                                max_order, a_sh, b_sh,
                                out_s, out_d, out_q, nao, nao2,
                                ao_loc, atm, bas, env, use_avx2);
                }
        } else {
                int n;
#pragma omp parallel for schedule(dynamic, 4)
                for (n = 0; n < npairs; n++) {
                        const int ish = pairs[2 * n];
                        const int jsh = pairs[2 * n + 1];
                        if (ish > jsh) continue;
                        eval_moments_primal_pair(
                                max_order, ish, jsh,
                                out_s, out_d, out_q, nao, nao2,
                                ao_loc, atm, bas, env, use_avx2);
                }
        }
        return 1;
}
