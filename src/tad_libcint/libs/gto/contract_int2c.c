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
 * Direct shell-pair contractions for position derivatives of orders k = 1..4
 * of translation-invariant one-electron integrals (ovlp, j, jj) and 4th-order
 * derivative integral entry points (int1e_ipipipip{ovlp,j,jj}_{sph,cart}).
 *
 * Each shell pair evaluates only the C(k+2, 2) unique symmetric bra-derivative
 * components using libcint's min-exponent translation-invariant 1D recurrence
 * (CINTg1e_ovlp_ipk_ti), hoists the (bo, br) contractions to canonical atom
 * pairs with factored B_red reduction, and dispatches hot inner loops to
 * AVX2+FMA at runtime on capable x86_64 CPUs with a portable scalar fallback.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TAD_HAVE_AVX2_DISPATCH 1
#else
#define TAD_HAVE_AVX2_DISPATCH 0
#endif

#include "config.h"
#include "cint.h"
#include "cint_bas.h"
#include "g1e.h"
#include "cint1e.h"
#include "cart2sph.h"
#include "optimizer.h"
#include "np_helper/np_helper.h"
#include "gto/gto.h"
#include "gto/sh_int2c.h"

#define HERMITIAN 1
#define MAX_ORDER 4
#define MAX_NSYM 15
#define MAX_NSYM_PAD 16
#define MAX_COP 9

/*
 * Canonical symmetric multi-indices (dx, dy, dz) with dx + dy + dz = k:
 *   k = 1 (3):  (1,0,0), (0,1,0), (0,0,1)
 *   k = 2 (6):  (2,0,0), (1,1,0), (1,0,1), (0,2,0), (0,1,1), (0,0,2)
 *   k = 3 (10): (3,0,0), (2,1,0), (2,0,1), (1,2,0), (1,1,1),
 *               (1,0,2), (0,3,0), (0,2,1), (0,1,2), (0,0,3)
 *   k = 4 (15): (4,0,0), (3,1,0), (3,0,1), (2,2,0), (2,1,1),
 *               (2,0,2), (1,3,0), (1,2,1), (1,1,2), (1,0,3),
 *               (0,4,0), (0,3,1), (0,2,2), (0,1,3), (0,0,4)
 */
static const int SYM_COUNT[MAX_ORDER + 1] = {1, 3, 6, 10, 15};
static const int SYM_PAD[MAX_ORDER + 1]   = {4, 4, 8, 12, 16};

static const int SYM_1[3][3] = {
        {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
};
static const int SYM_2[6][3] = {
        {2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2},
};
static const int SYM_3[10][3] = {
        {3, 0, 0}, {2, 1, 0}, {2, 0, 1}, {1, 2, 0}, {1, 1, 1},
        {1, 0, 2}, {0, 3, 0}, {0, 2, 1}, {0, 1, 2}, {0, 0, 3},
};
static const int SYM_4[15][3] = {
        {4, 0, 0}, {3, 1, 0}, {3, 0, 1}, {2, 2, 0}, {2, 1, 1},
        {2, 0, 2}, {1, 3, 0}, {1, 2, 1}, {1, 1, 2}, {1, 0, 3},
        {0, 4, 0}, {0, 3, 1}, {0, 2, 2}, {0, 1, 3}, {0, 0, 4},
};

/*
 * Ket-centered operator shifts (sx, sy, sz) in units of g_stride_j:
 *   op_id = 0: ovlp (cop = 1, j_inc = 0)
 *   op_id = 1: j    (cop = 3, j_inc = 1)
 *   op_id = 2: jj   packed lower triangle xx, yx, yy, zx, zy, zz (cop = 6, j_inc = 2)
 *   op_id = 3: jj   full 3x3 row-major (cop = 9, j_inc = 2)
 */
static const int OP_COP[4]  = {1, 3, 6, 9};
static const int OP_JINC[4] = {0, 1, 2, 2};

static const int OP_SHIFT_0[1][3] = {
        {0, 0, 0},
};
static const int OP_SHIFT_1[3][3] = {
        {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
};
static const int OP_SHIFT_2[6][3] = {
        {2, 0, 0}, {1, 1, 0}, {0, 2, 0}, {1, 0, 1}, {0, 1, 1}, {0, 0, 2},
};
static const int OP_SHIFT_3[9][3] = {
        {2, 0, 0}, {1, 1, 0}, {1, 0, 1},
        {1, 1, 0}, {0, 2, 0}, {0, 1, 1},
        {1, 0, 1}, {0, 1, 1}, {0, 0, 2},
};

static inline const int (*sym_table(int order))[3]
{
        switch (order) {
        case 1: return SYM_1;
        case 2: return SYM_2;
        case 3: return SYM_3;
        case 4: return SYM_4;
        default: return NULL;
        }
}

static inline const int (*op_shift_table(int op_id))[3]
{
        switch (op_id) {
        case 0: return OP_SHIFT_0;
        case 1: return OP_SHIFT_1;
        case 2: return OP_SHIFT_2;
        case 3: return OP_SHIFT_3;
        default: return NULL;
        }
}

/* =========================================================================
 * Packed symmetric bra-derivative gout kernel (scalar + runtime AVX2+FMA)
 * ========================================================================= */

static void gout_ipk_packed_scalar(double *gout, double *g, FINT *idx,
                                   CINTEnvVars *envs, FINT gout_empty,
                                   int order, int op_id)
{
        const FINT nf = envs->nf;
        const FINT g_size = envs->g_size;
        const FINT sj = envs->g_stride_j;
        const int j_inc = OP_JINC[op_id];
        const int cop = OP_COP[op_id];
        const int nsym = SYM_COUNT[order];
        const int ncomp = nsym * cop;
        const int (*sym)[3] = sym_table(order);
        const int (*sh)[3] = op_shift_table(op_id);

        CINTg1e_ovlp_ipk_ti(g, envs, order, j_inc);

        const double *gp[MAX_ORDER + 1];
        int m;
        for (m = 0; m <= order; m++) {
                gp[m] = g + (size_t)m * g_size * 3;
        }

        FINT n;
        if (gout_empty) {
                for (n = 0; n < nf; n++) {
                        const FINT ix = idx[0 + n * 3];
                        const FINT iy = idx[1 + n * 3];
                        const FINT iz = idx[2 + n * 3];
                        double *dst = gout + (size_t)n * ncomp;
                        int s, c;
                        for (s = 0; s < nsym; s++) {
                                const double *gx = gp[sym[s][0]];
                                const double *gy = gp[sym[s][1]];
                                const double *gz = gp[sym[s][2]];
                                for (c = 0; c < cop; c++) {
                                        dst[s * cop + c] =
                                                gx[ix + sh[c][0] * sj] *
                                                gy[iy + sh[c][1] * sj] *
                                                gz[iz + sh[c][2] * sj];
                                }
                        }
                }
        } else {
                for (n = 0; n < nf; n++) {
                        const FINT ix = idx[0 + n * 3];
                        const FINT iy = idx[1 + n * 3];
                        const FINT iz = idx[2 + n * 3];
                        double *dst = gout + (size_t)n * ncomp;
                        int s, c;
                        for (s = 0; s < nsym; s++) {
                                const double *gx = gp[sym[s][0]];
                                const double *gy = gp[sym[s][1]];
                                const double *gz = gp[sym[s][2]];
                                for (c = 0; c < cop; c++) {
                                        dst[s * cop + c] +=
                                                gx[ix + sh[c][0] * sj] *
                                                gy[iy + sh[c][1] * sj] *
                                                gz[iz + sh[c][2] * sj];
                                }
                        }
                }
        }
}

#if TAD_HAVE_AVX2_DISPATCH
static __attribute__((noinline, target("avx2,fma")))
void gout_ipk_packed_avx2(double *gout, double *g, FINT *idx,
                          CINTEnvVars *envs, FINT gout_empty,
                          int order, int op_id)
{
        const FINT nf = envs->nf;
        const FINT g_size = envs->g_size;
        const FINT sj = envs->g_stride_j;
        const int j_inc = OP_JINC[op_id];
        const int cop = OP_COP[op_id];
        const int nsym = SYM_COUNT[order];
        const int ncomp = nsym * cop;
        const int (*sym)[3] = sym_table(order);
        const int (*sh)[3] = op_shift_table(op_id);

        CINTg1e_ovlp_ipk_ti(g, envs, order, j_inc);

        const double *gp[MAX_ORDER + 1];
        int m;
        for (m = 0; m <= order; m++) {
                gp[m] = g + (size_t)m * g_size * 3;
        }

        double vx_arr[MAX_NSYM * MAX_COP];
        double vy_arr[MAX_NSYM * MAX_COP];
        double vz_arr[MAX_NSYM * MAX_COP];
        FINT n;
        for (n = 0; n < nf; n++) {
                const FINT ix = idx[0 + n * 3];
                const FINT iy = idx[1 + n * 3];
                const FINT iz = idx[2 + n * 3];
                double *dst = gout + (size_t)n * ncomp;
                int s, c, k = 0;
                for (s = 0; s < nsym; s++) {
                        const double *gx = gp[sym[s][0]];
                        const double *gy = gp[sym[s][1]];
                        const double *gz = gp[sym[s][2]];
                        for (c = 0; c < cop; c++, k++) {
                                vx_arr[k] = gx[ix + sh[c][0] * sj];
                                vy_arr[k] = gy[iy + sh[c][1] * sj];
                                vz_arr[k] = gz[iz + sh[c][2] * sj];
                        }
                }
                if (gout_empty) {
                        for (k = 0; k + 4 <= ncomp; k += 4) {
                                __m256d ax = _mm256_loadu_pd(vx_arr + k);
                                __m256d ay = _mm256_loadu_pd(vy_arr + k);
                                __m256d az = _mm256_loadu_pd(vz_arr + k);
                                __m256d p = _mm256_mul_pd(_mm256_mul_pd(ax, ay), az);
                                _mm256_storeu_pd(dst + k, p);
                        }
                        for (; k < ncomp; k++) {
                                dst[k] = vx_arr[k] * vy_arr[k] * vz_arr[k];
                        }
                } else {
                        for (k = 0; k + 4 <= ncomp; k += 4) {
                                __m256d ax = _mm256_loadu_pd(vx_arr + k);
                                __m256d ay = _mm256_loadu_pd(vy_arr + k);
                                __m256d az = _mm256_loadu_pd(vz_arr + k);
                                __m256d cur = _mm256_loadu_pd(dst + k);
                                __m256d xy = _mm256_mul_pd(ax, ay);
                                _mm256_storeu_pd(dst + k, _mm256_fmadd_pd(xy, az, cur));
                        }
                        for (; k < ncomp; k++) {
                                dst[k] += vx_arr[k] * vy_arr[k] * vz_arr[k];
                        }
                }
        }
}
#endif

#define DEFINE_GOUT_PACKED(ORDER, OP_ID) \
static void gout_ip##ORDER##_op##OP_ID##_scalar( \
        double *gout, double *g, FINT *idx, CINTEnvVars *envs, FINT gout_empty) \
{ \
        gout_ipk_packed_scalar(gout, g, idx, envs, gout_empty, ORDER, OP_ID); \
}

DEFINE_GOUT_PACKED(1, 0)
DEFINE_GOUT_PACKED(1, 1)
DEFINE_GOUT_PACKED(1, 2)
DEFINE_GOUT_PACKED(1, 3)
DEFINE_GOUT_PACKED(2, 0)
DEFINE_GOUT_PACKED(2, 1)
DEFINE_GOUT_PACKED(2, 2)
DEFINE_GOUT_PACKED(2, 3)
DEFINE_GOUT_PACKED(3, 0)
DEFINE_GOUT_PACKED(3, 1)
DEFINE_GOUT_PACKED(3, 2)
DEFINE_GOUT_PACKED(3, 3)
DEFINE_GOUT_PACKED(4, 0)
DEFINE_GOUT_PACKED(4, 1)
DEFINE_GOUT_PACKED(4, 2)
DEFINE_GOUT_PACKED(4, 3)

#if TAD_HAVE_AVX2_DISPATCH
#define DEFINE_GOUT_PACKED_AVX2(ORDER, OP_ID) \
static void gout_ip##ORDER##_op##OP_ID##_avx2( \
        double *gout, double *g, FINT *idx, CINTEnvVars *envs, FINT gout_empty) \
{ \
        gout_ipk_packed_avx2(gout, g, idx, envs, gout_empty, ORDER, OP_ID); \
}

DEFINE_GOUT_PACKED_AVX2(1, 0)
DEFINE_GOUT_PACKED_AVX2(1, 1)
DEFINE_GOUT_PACKED_AVX2(1, 2)
DEFINE_GOUT_PACKED_AVX2(1, 3)
DEFINE_GOUT_PACKED_AVX2(2, 0)
DEFINE_GOUT_PACKED_AVX2(2, 1)
DEFINE_GOUT_PACKED_AVX2(2, 2)
DEFINE_GOUT_PACKED_AVX2(2, 3)
DEFINE_GOUT_PACKED_AVX2(3, 0)
DEFINE_GOUT_PACKED_AVX2(3, 1)
DEFINE_GOUT_PACKED_AVX2(3, 2)
DEFINE_GOUT_PACKED_AVX2(3, 3)
DEFINE_GOUT_PACKED_AVX2(4, 0)
DEFINE_GOUT_PACKED_AVX2(4, 1)
DEFINE_GOUT_PACKED_AVX2(4, 2)
DEFINE_GOUT_PACKED_AVX2(4, 3)
#endif

typedef void (*gout_fn_t)(double *, double *, FINT *, CINTEnvVars *, FINT);

static gout_fn_t get_packed_gout(int order, int op_id, int use_avx2)
{
        static const gout_fn_t table_scalar[4][4] = {
                {gout_ip1_op0_scalar, gout_ip1_op1_scalar, gout_ip1_op2_scalar, gout_ip1_op3_scalar},
                {gout_ip2_op0_scalar, gout_ip2_op1_scalar, gout_ip2_op2_scalar, gout_ip2_op3_scalar},
                {gout_ip3_op0_scalar, gout_ip3_op1_scalar, gout_ip3_op2_scalar, gout_ip3_op3_scalar},
                {gout_ip4_op0_scalar, gout_ip4_op1_scalar, gout_ip4_op2_scalar, gout_ip4_op3_scalar},
        };
#if TAD_HAVE_AVX2_DISPATCH
        static const gout_fn_t table_avx2[4][4] = {
                {gout_ip1_op0_avx2, gout_ip1_op1_avx2, gout_ip1_op2_avx2, gout_ip1_op3_avx2},
                {gout_ip2_op0_avx2, gout_ip2_op1_avx2, gout_ip2_op2_avx2, gout_ip2_op3_avx2},
                {gout_ip3_op0_avx2, gout_ip3_op1_avx2, gout_ip3_op2_avx2, gout_ip3_op3_avx2},
                {gout_ip4_op0_avx2, gout_ip4_op1_avx2, gout_ip4_op2_avx2, gout_ip4_op3_avx2},
        };
        if (use_avx2 && (SYM_COUNT[order] * OP_COP[op_id] >= 4)) {
                return table_avx2[order - 1][op_id];
        }
#else
        (void)use_avx2;
#endif
        return table_scalar[order - 1][op_id];
}

static inline int gbits_for_order(int order)
{
        /* (1 << gbits) + 1 >= order + 1 */
        if (order <= 1) return 0; /* 2 slots */
        if (order == 2) return 1; /* 3 slots */
        return 2;                 /* 5 slots, covers order 3 and 4 */
}

static CACHE_SIZE_T eval_ipk_packed(int order, int op_id, int spherical,
                                    int use_avx2,
                                    double *out, FINT *shls,
                                    FINT *atm, FINT natm,
                                    FINT *bas, FINT nbas,
                                    double *env, double *cache)
{
        const int ncomp = SYM_COUNT[order] * OP_COP[op_id];
        FINT ng[8] = {
                order, OP_JINC[op_id], 0, 0,
                gbits_for_order(order), 1, 1, ncomp
        };
        CINTEnvVars envs;
        CINTinit_int1e_ipk_ti_EnvVars(&envs, ng, shls, atm, natm, bas, nbas, env);
        envs.f_gout = get_packed_gout(order, op_id, use_avx2);
        return CINT1e_drv(out, NULL, &envs, cache,
                          spherical ? &c2s_sph_1e : &c2s_cart_1e,
                          INT1E_TYPE_OVLP_TI);
}

static size_t ipk_max_cache_size(int order, int op_id, int spherical,
                                 int *atm, int natm, int *bas, int nbas,
                                 double *env)
{
        size_t max_size = 0;
        int sh, i, j;
        int best_sh = 0;
        long best_score = -1;
        for (sh = 0; sh < nbas; sh++) {
                int l = bas[sh * BAS_SLOTS + ANG_OF];
                int np = bas[sh * BAS_SLOTS + NPRIM_OF];
                long score = (long)(l + 1) * (l + 1) * 1000L + np;
                if (score > best_score) {
                        best_score = score;
                        best_sh = sh;
                }
        }
        for (sh = 0; sh < nbas; sh++) {
                FINT shls_pair[2] = {sh, best_sh};
                CACHE_SIZE_T c1 = eval_ipk_packed(
                        order, op_id, spherical, 0, NULL, shls_pair,
                        atm, natm, bas, nbas, env, NULL);
                if ((size_t)c1 > max_size) max_size = (size_t)c1;

                FINT shls_rev[2] = {best_sh, sh};
                CACHE_SIZE_T c2 = eval_ipk_packed(
                        order, op_id, spherical, 0, NULL, shls_rev,
                        atm, natm, bas, nbas, env, NULL);
                if ((size_t)c2 > max_size) max_size = (size_t)c2;

                FINT shls_diag[2] = {sh, sh};
                CACHE_SIZE_T c3 = eval_ipk_packed(
                        order, op_id, spherical, 0, NULL, shls_diag,
                        atm, natm, bas, nbas, env, NULL);
                if ((size_t)c3 > max_size) max_size = (size_t)c3;
        }
        int max_np_sh = 0;
        int max_np = -1;
        for (sh = 0; sh < nbas; sh++) {
                if (bas[sh * BAS_SLOTS + NPRIM_OF] > max_np) {
                        max_np = bas[sh * BAS_SLOTS + NPRIM_OF];
                        max_np_sh = sh;
                }
        }
        for (i = 0; i < 2; i++) {
                for (j = 0; j < 2; j++) {
                        FINT shls_pair[2] = {
                                i ? max_np_sh : best_sh,
                                j ? max_np_sh : best_sh
                        };
                        CACHE_SIZE_T c = eval_ipk_packed(
                                order, op_id, spherical, 0, NULL, shls_pair,
                                atm, natm, bas, nbas, env, NULL);
                        if ((size_t)c > max_size) max_size = (size_t)c;
                }
        }
        return max_size;
}

static int max_shell_dim(const int *ao_loc, int nbas)
{
        int sh, m = 0;
        for (sh = 0; sh < nbas; sh++) {
                int d = ao_loc[sh + 1] - ao_loc[sh];
                if (d > m) m = d;
        }
        return m;
}

static int max_shell_ang(const int *bas, int nbas)
{
        int sh, m = 0;
        for (sh = 0; sh < nbas; sh++) {
                int l = bas[sh * BAS_SLOTS + ANG_OF];
                if (l > m) m = l;
        }
        return m;
}

/* =========================================================================
 * Symmetric tensor contractions and helpers
 * ========================================================================= */

static inline int is_zero3(const double v[3])
{
        return (v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0);
}

static inline void sym_prod_2_pos(double p[6],
                                  const double a[3], const double b[3])
{
        p[0] = a[0] * b[0];
        p[1] = a[0] * b[1] + a[1] * b[0];
        p[2] = a[0] * b[2] + a[2] * b[0];
        p[3] = a[1] * b[1];
        p[4] = a[1] * b[2] + a[2] * b[1];
        p[5] = a[2] * b[2];
}

static inline void sym_prod_3_from_2(double q[10],
                                     const double p[6], const double c[3])
{
        q[0] = p[0] * c[0];
        q[1] = p[0] * c[1] + p[1] * c[0];
        q[2] = p[0] * c[2] + p[2] * c[0];
        q[3] = p[1] * c[1] + p[3] * c[0];
        q[4] = p[1] * c[2] + p[2] * c[1] + p[4] * c[0];
        q[5] = p[2] * c[2] + p[5] * c[0];
        q[6] = p[3] * c[1];
        q[7] = p[3] * c[2] + p[4] * c[1];
        q[8] = p[4] * c[2] + p[5] * c[1];
        q[9] = p[5] * c[2];
}

static inline void sym_prod_3_pos(double q[10],
                                  const double a[3], const double b[3],
                                  const double c[3])
{
        double p[6];
        sym_prod_2_pos(p, a, b);
        sym_prod_3_from_2(q, p, c);
}

static inline void sym_prod_4_from_3(double r[15],
                                     const double q[10], const double d[3])
{
        r[0]  = q[0] * d[0];
        r[1]  = q[0] * d[1] + q[1] * d[0];
        r[2]  = q[0] * d[2] + q[2] * d[0];
        r[3]  = q[1] * d[1] + q[3] * d[0];
        r[4]  = q[1] * d[2] + q[2] * d[1] + q[4] * d[0];
        r[5]  = q[2] * d[2] + q[5] * d[0];
        r[6]  = q[3] * d[1] + q[6] * d[0];
        r[7]  = q[3] * d[2] + q[4] * d[1] + q[7] * d[0];
        r[8]  = q[4] * d[2] + q[5] * d[1] + q[8] * d[0];
        r[9]  = q[5] * d[2] + q[9] * d[0];
        r[10] = q[6] * d[1];
        r[11] = q[6] * d[2] + q[7] * d[1];
        r[12] = q[7] * d[2] + q[8] * d[1];
        r[13] = q[8] * d[2] + q[9] * d[1];
        r[14] = q[9] * d[2];
}

static inline void sym_prod_4_pos(double r[15],
                                  const double a[3], const double b[3],
                                  const double c[3], const double d[3])
{
        double q[10];
        sym_prod_3_pos(q, a, b, c);
        sym_prod_4_from_3(r, q, d);
}

/*
 * Contract symmetric 3rd-order tensor c[0..9] with vector a[0..2] into a
 * symmetric 3x3 matrix m[0..5] (with sign -1 for order=3), accumulating into m.
 */
static inline void accum_c3_v1_neg(double m[6], const double c[10],
                                   const double a[3])
{
        m[0] -= c[0] * a[0] + c[1] * a[1] + c[2] * a[2];
        m[1] -= c[1] * a[0] + c[3] * a[1] + c[4] * a[2];
        m[2] -= c[2] * a[0] + c[4] * a[1] + c[5] * a[2];
        m[3] -= c[3] * a[0] + c[6] * a[1] + c[7] * a[2];
        m[4] -= c[4] * a[0] + c[7] * a[1] + c[8] * a[2];
        m[5] -= c[5] * a[0] + c[8] * a[1] + c[9] * a[2];
}

/*
 * Contract symmetric 4th-order tensor c[0..14] with symmetric 2nd-order
 * product p[0..5] into symmetric 3x3 matrix m[0..5] (+1 for order=4).
 */
static inline void accum_c4_s2_pos(double m[6], const double c[15],
                                   const double p[6])
{
        m[0] += c[0] * p[0] + c[1] * p[1] + c[2] * p[2]
              + c[3] * p[3] + c[4] * p[4] + c[5] * p[5];
        m[1] += c[1] * p[0] + c[3] * p[1] + c[4] * p[2]
              + c[6] * p[3] + c[7] * p[4] + c[8] * p[5];
        m[2] += c[2] * p[0] + c[4] * p[1] + c[5] * p[2]
              + c[7] * p[3] + c[8] * p[4] + c[9] * p[5];
        m[3] += c[3] * p[0] + c[6] * p[1] + c[7] * p[2]
              + c[10] * p[3] + c[11] * p[4] + c[12] * p[5];
        m[4] += c[4] * p[0] + c[7] * p[1] + c[8] * p[2]
              + c[11] * p[3] + c[12] * p[4] + c[13] * p[5];
        m[5] += c[5] * p[0] + c[8] * p[1] + c[9] * p[2]
              + c[12] * p[3] + c[13] * p[4] + c[14] * p[5];
}

/*
 * Contract c[0..n_sym(order)-1] against acc[0..n_sym(order-1)-1] into f[0..2]
 * with sign (-1)^order.
 */
static inline void contract_sym_grad(int order, const double *c,
                                     const double *acc, double f[3])
{
        if (order == 1) {
                f[0] = -c[0] * acc[0];
                f[1] = -c[1] * acc[0];
                f[2] = -c[2] * acc[0];
        } else if (order == 2) {
                f[0] = c[0] * acc[0] + c[1] * acc[1] + c[2] * acc[2];
                f[1] = c[1] * acc[0] + c[3] * acc[1] + c[4] * acc[2];
                f[2] = c[2] * acc[0] + c[4] * acc[1] + c[5] * acc[2];
        } else if (order == 3) {
                f[0] = -(c[0] * acc[0] + c[1] * acc[1] + c[2] * acc[2]
                       + c[3] * acc[3] + c[4] * acc[4] + c[5] * acc[5]);
                f[1] = -(c[1] * acc[0] + c[3] * acc[1] + c[4] * acc[2]
                       + c[6] * acc[3] + c[7] * acc[4] + c[8] * acc[5]);
                f[2] = -(c[2] * acc[0] + c[4] * acc[1] + c[5] * acc[2]
                       + c[7] * acc[3] + c[8] * acc[4] + c[9] * acc[5]);
        } else {
                f[0] = c[0] * acc[0] + c[1] * acc[1] + c[2] * acc[2]
                     + c[3] * acc[3] + c[4] * acc[4] + c[5] * acc[5]
                     + c[6] * acc[6] + c[7] * acc[7] + c[8] * acc[8]
                     + c[9] * acc[9];
                f[1] = c[1] * acc[0] + c[3] * acc[1] + c[4] * acc[2]
                     + c[6] * acc[3] + c[7] * acc[4] + c[8] * acc[5]
                     + c[10] * acc[6] + c[11] * acc[7] + c[12] * acc[8]
                     + c[13] * acc[9];
                f[2] = c[2] * acc[0] + c[4] * acc[1] + c[5] * acc[2]
                     + c[7] * acc[3] + c[8] * acc[4] + c[9] * acc[5]
                     + c[11] * acc[6] + c[12] * acc[7] + c[13] * acc[8]
                     + c[14] * acc[9];
        }
}

static inline void load_pair_disp(double du[3], const double *u,
                                  int bidx, int ai, int aj, int natm)
{
        const double *ui = u + ((size_t)bidx * natm + ai) * 3;
        const double *uj = u + ((size_t)bidx * natm + aj) * 3;
        du[0] = ui[0] - uj[0];
        du[1] = ui[1] - uj[1];
        du[2] = ui[2] - uj[2];
}

/* =========================================================================
 * Shell-pair weight contraction & AO scatter kernels (scalar + AVX2+FMA)
 * ========================================================================= */

/*
 * Transpose buf[nsym, cop, dj, di] -> buf_T[cop * dj * di, nsym_pad] with
 * zero-padded lanes up to nsym_pad (a multiple of 4).
 */
static void transpose_buf_to_T(double *buf_T, const double *buf,
                               int nsym, int nsym_pad, int cop,
                               int di, int dj)
{
        const size_t dij = (size_t)di * dj;
        const size_t m_tot = (size_t)cop * dij;
        int c, s;
        size_t q;
        for (c = 0; c < cop; c++) {
                double *dst_c = buf_T + (size_t)c * dij * nsym_pad;
                for (q = 0; q < dij; q++) {
                        double *dst = dst_c + q * nsym_pad;
                        for (s = 0; s < nsym; s++) {
                                dst[s] = buf[(size_t)(s * cop + c) * dij + q];
                        }
                        for (; s < nsym_pad; s++) {
                                dst[s] = 0.0;
                        }
                }
        }
        (void)m_tot;
}

static void contract_pair_weights_T_scalar(
        double c_vec[MAX_NSYM_PAD],
        const double *buf_T, int nsym, int nsym_pad, int cop,
        int di, int dj, int i0, int j0,
        int hermitian,
        const double *W_bw, ptrdiff_t w_sc, ptrdiff_t w_si, ptrdiff_t w_sj)
{
        int s, c, j, i;
        for (s = 0; s < nsym; s++) c_vec[s] = 0.0;
        const double *bptr = buf_T;
        for (c = 0; c < cop; c++) {
                const double *wc = W_bw + c * w_sc;
                if (hermitian) {
                        for (j = 0; j < dj; j++) {
                                const ptrdiff_t jj = j0 + j;
                                for (i = 0; i < di; i++, bptr += nsym_pad) {
                                        const ptrdiff_t ii = i0 + i;
                                        const double wij = wc[ii * w_si + jj * w_sj]
                                                         + wc[jj * w_si + ii * w_sj];
                                        for (s = 0; s < nsym; s++) {
                                                c_vec[s] += wij * bptr[s];
                                        }
                                }
                        }
                } else {
                        for (j = 0; j < dj; j++) {
                                const double *wcol = wc + (j0 + j) * w_sj
                                                   + i0 * w_si;
                                for (i = 0; i < di; i++, bptr += nsym_pad) {
                                        const double wij = wcol[i * w_si];
                                        for (s = 0; s < nsym; s++) {
                                                c_vec[s] += wij * bptr[s];
                                        }
                                }
                        }
                }
        }
}

#if TAD_HAVE_AVX2_DISPATCH
static __attribute__((noinline, target("avx2,fma")))
void contract_pair_weights_T_avx2(
        double c_vec[MAX_NSYM_PAD],
        const double *buf_T, int nsym_pad, int cop,
        int di, int dj, int i0, int j0,
        int hermitian,
        const double *W_bw, ptrdiff_t w_sc, ptrdiff_t w_si, ptrdiff_t w_sj)
{
        int c, j, i;
        const double *bptr = buf_T;

        if (nsym_pad == 4) {
                __m256d a0 = _mm256_setzero_pd();
                for (c = 0; c < cop; c++) {
                        const double *wc = W_bw + c * w_sc;
                        if (hermitian) {
                                for (j = 0; j < dj; j++) {
                                        const ptrdiff_t jj = j0 + j;
                                        for (i = 0; i < di; i++, bptr += 4) {
                                                const ptrdiff_t ii = i0 + i;
                                                const double wij = wc[ii * w_si + jj * w_sj]
                                                                 + wc[jj * w_si + ii * w_sj];
                                                a0 = _mm256_fmadd_pd(_mm256_set1_pd(wij),
                                                                     _mm256_loadu_pd(bptr), a0);
                                        }
                                }
                        } else {
                                for (j = 0; j < dj; j++) {
                                        const double *wcol = wc + (j0 + j) * w_sj + i0 * w_si;
                                        for (i = 0; i < di; i++, bptr += 4) {
                                                a0 = _mm256_fmadd_pd(_mm256_set1_pd(wcol[i * w_si]),
                                                                     _mm256_loadu_pd(bptr), a0);
                                        }
                                }
                        }
                }
                _mm256_storeu_pd(c_vec, a0);
        } else if (nsym_pad == 8) {
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                for (c = 0; c < cop; c++) {
                        const double *wc = W_bw + c * w_sc;
                        if (hermitian) {
                                for (j = 0; j < dj; j++) {
                                        const ptrdiff_t jj = j0 + j;
                                        for (i = 0; i < di; i++, bptr += 8) {
                                                const ptrdiff_t ii = i0 + i;
                                                __m256d vw = _mm256_set1_pd(
                                                        wc[ii * w_si + jj * w_sj] +
                                                        wc[jj * w_si + ii * w_sj]);
                                                a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr), a0);
                                                a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 4), a1);
                                        }
                                }
                        } else {
                                for (j = 0; j < dj; j++) {
                                        const double *wcol = wc + (j0 + j) * w_sj + i0 * w_si;
                                        for (i = 0; i < di; i++, bptr += 8) {
                                                __m256d vw = _mm256_set1_pd(wcol[i * w_si]);
                                                a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr), a0);
                                                a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 4), a1);
                                        }
                                }
                        }
                }
                _mm256_storeu_pd(c_vec, a0);
                _mm256_storeu_pd(c_vec + 4, a1);
        } else if (nsym_pad == 12) {
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd();
                for (c = 0; c < cop; c++) {
                        const double *wc = W_bw + c * w_sc;
                        if (hermitian) {
                                for (j = 0; j < dj; j++) {
                                        const ptrdiff_t jj = j0 + j;
                                        for (i = 0; i < di; i++, bptr += 12) {
                                                const ptrdiff_t ii = i0 + i;
                                                __m256d vw = _mm256_set1_pd(
                                                        wc[ii * w_si + jj * w_sj] +
                                                        wc[jj * w_si + ii * w_sj]);
                                                a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr), a0);
                                                a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 4), a1);
                                                a2 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 8), a2);
                                        }
                                }
                        } else {
                                for (j = 0; j < dj; j++) {
                                        const double *wcol = wc + (j0 + j) * w_sj + i0 * w_si;
                                        for (i = 0; i < di; i++, bptr += 12) {
                                                __m256d vw = _mm256_set1_pd(wcol[i * w_si]);
                                                a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr), a0);
                                                a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 4), a1);
                                                a2 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 8), a2);
                                        }
                                }
                        }
                }
                _mm256_storeu_pd(c_vec, a0);
                _mm256_storeu_pd(c_vec + 4, a1);
                _mm256_storeu_pd(c_vec + 8, a2);
        } else {
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd();
                __m256d a3 = _mm256_setzero_pd();
                for (c = 0; c < cop; c++) {
                        const double *wc = W_bw + c * w_sc;
                        if (hermitian) {
                                for (j = 0; j < dj; j++) {
                                        const ptrdiff_t jj = j0 + j;
                                        for (i = 0; i < di; i++, bptr += 16) {
                                                const ptrdiff_t ii = i0 + i;
                                                __m256d vw = _mm256_set1_pd(
                                                        wc[ii * w_si + jj * w_sj] +
                                                        wc[jj * w_si + ii * w_sj]);
                                                a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr), a0);
                                                a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 4), a1);
                                                a2 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 8), a2);
                                                a3 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 12), a3);
                                        }
                                }
                        } else {
                                for (j = 0; j < dj; j++) {
                                        const double *wcol = wc + (j0 + j) * w_sj + i0 * w_si;
                                        for (i = 0; i < di; i++, bptr += 16) {
                                                __m256d vw = _mm256_set1_pd(wcol[i * w_si]);
                                                a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr), a0);
                                                a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 4), a1);
                                                a2 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 8), a2);
                                                a3 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 12), a3);
                                        }
                                }
                        }
                }
                _mm256_storeu_pd(c_vec, a0);
                _mm256_storeu_pd(c_vec + 4, a1);
                _mm256_storeu_pd(c_vec + 8, a2);
                _mm256_storeu_pd(c_vec + 12, a3);
        }
}
#endif

static inline void contract_pair_weights_T(
        double c_vec[MAX_NSYM_PAD],
        const double *buf_T, int nsym, int nsym_pad, int cop,
        int di, int dj, int i0, int j0,
        int hermitian, int use_avx2,
        const double *W_bw, ptrdiff_t w_sc, ptrdiff_t w_si, ptrdiff_t w_sj)
{
#if TAD_HAVE_AVX2_DISPATCH
        if (use_avx2) {
                contract_pair_weights_T_avx2(
                        c_vec, buf_T, nsym_pad, cop, di, dj, i0, j0,
                        hermitian, W_bw, w_sc, w_si, w_sj);
                return;
        }
#else
        (void)use_avx2;
#endif
        contract_pair_weights_T_scalar(
                c_vec, buf_T, nsym, nsym_pad, cop, di, dj, i0, j0,
                hermitian, W_bw, w_sc, w_si, w_sj);
}

/*
 * Accumulate one shell pair's AO block:
 *   out[bo, c, j0+j, i0+i] += sum_{s=0}^{nsym-1} T[s] * buf_T[(c*dj+j)*di+i, s]
 * Reads/writes each output element exactly once instead of nsym times.
 */
static void accum_ao_block_scalar(
        double *out_bo, size_t nao, size_t nao2,
        const double *buf_T, const double *T_pad,
        int nsym, int nsym_pad, int cop,
        int di, int dj, int i0, int j0)
{
        int c, j, i, s;
        const double *bptr = buf_T;
        for (c = 0; c < cop; c++) {
                double *dst_c = out_bo + (size_t)c * nao2 + (size_t)j0 * nao + i0;
                for (j = 0; j < dj; j++) {
                        double *dcol = dst_c + (size_t)j * nao;
                        for (i = 0; i < di; i++, bptr += nsym_pad) {
                                double sum = 0.0;
                                for (s = 0; s < nsym; s++) {
                                        sum += T_pad[s] * bptr[s];
                                }
                                dcol[i] = sum;
                        }
                }
        }
}

#if TAD_HAVE_AVX2_DISPATCH
static __attribute__((noinline, target("avx2,fma")))
void accum_ao_block_avx2(
        double *out_bo, size_t nao, size_t nao2,
        const double *buf_T, const double *T_pad,
        int nsym_pad, int cop,
        int di, int dj, int i0, int j0)
{
        int c, j, i;
        const double *bptr = buf_T;
        const __m256d t0 = _mm256_loadu_pd(T_pad);
        const __m256d t1 = (nsym_pad >= 8)  ? _mm256_loadu_pd(T_pad + 4)  : _mm256_setzero_pd();
        const __m256d t2 = (nsym_pad >= 12) ? _mm256_loadu_pd(T_pad + 8)  : _mm256_setzero_pd();
        const __m256d t3 = (nsym_pad >= 16) ? _mm256_loadu_pd(T_pad + 12) : _mm256_setzero_pd();

        for (c = 0; c < cop; c++) {
                double *dst_c = out_bo + (size_t)c * nao2 + (size_t)j0 * nao + i0;
                for (j = 0; j < dj; j++) {
                        double *dcol = dst_c + (size_t)j * nao;
                        for (i = 0; i < di; i++, bptr += nsym_pad) {
                                __m256d s = _mm256_mul_pd(t0, _mm256_loadu_pd(bptr));
                                if (nsym_pad >= 8)  s = _mm256_fmadd_pd(t1, _mm256_loadu_pd(bptr + 4), s);
                                if (nsym_pad >= 12) s = _mm256_fmadd_pd(t2, _mm256_loadu_pd(bptr + 8), s);
                                if (nsym_pad >= 16) s = _mm256_fmadd_pd(t3, _mm256_loadu_pd(bptr + 12), s);
                                __m128d lo = _mm256_castpd256_pd128(s);
                                __m128d hi = _mm256_extractf128_pd(s, 1);
                                __m128d sum2 = _mm_add_pd(lo, hi);
                                __m128d sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
                                dcol[i] = _mm_cvtsd_f64(sum1);
                        }
                }
        }
}

static __attribute__((noinline, target("avx2,fma")))
void add_vec_avx2(double *dst, const double *src, size_t n)
{
        size_t q = 0;
        for (; q + 4 <= n; q += 4) {
                __m256d a = _mm256_loadu_pd(dst + q);
                __m256d b = _mm256_loadu_pd(src + q);
                _mm256_storeu_pd(dst + q, _mm256_add_pd(a, b));
        }
        for (; q < n; q++) {
                dst[q] += src[q];
        }
}
#endif

static inline void accum_ao_block(
        double *out_bo, size_t nao, size_t nao2,
        const double *buf_T, const double *T_pad,
        int nsym, int nsym_pad, int cop,
        int di, int dj, int i0, int j0, int use_avx2)
{
#if TAD_HAVE_AVX2_DISPATCH
        if (use_avx2) {
                accum_ao_block_avx2(out_bo, nao, nao2, buf_T, T_pad,
                                    nsym_pad, cop, di, dj, i0, j0);
                return;
        }
#else
        (void)use_avx2;
#endif
        accum_ao_block_scalar(out_bo, nao, nao2, buf_T, T_pad,
                              nsym, nsym_pad, cop, di, dj, i0, j0);
}

static inline void add_vec(double *dst, const double *src, size_t n, int use_avx2)
{
#if TAD_HAVE_AVX2_DISPATCH
        if (use_avx2) {
                add_vec_avx2(dst, src, n);
                return;
        }
#else
        (void)use_avx2;
#endif
        size_t q;
        for (q = 0; q < n; q++) {
                dst[q] += src[q];
        }
}

/* =========================================================================
 * Batch-map analysis (constancy along bo + exact B_red grouping)
 * ========================================================================= */

static int map_is_const_bo(const int *map, int B_out, int B_red)
{
        if (map == NULL || B_out <= 1) {
                return 1;
        }
        int bo;
        const size_t row_bytes = (size_t)B_red * sizeof(int);
        for (bo = 1; bo < B_out; bo++) {
                if (memcmp(map + (size_t)bo * B_red, map, row_bytes) != 0) {
                        return 0;
                }
        }
        return 1;
}

/*
 * Partition br in [0, B_red) into G <= B_red equivalence classes such that
 * map[bo * B_red + br] depends only on (bo, grp_of_br[br]) for ALL bo.
 * Sets *out_G, allocates *out_grp_of_br (len B_red), and if G < B_red
 * allocates *out_map_compact (len B_out * G) with *out_owns_compact = 1;
 * otherwise *out_map_compact = map (or NULL if map == NULL) and owns = 0.
 */
static void factor_br_groups(
        const int *map, int B_out, int B_red,
        int *out_G, int **out_grp_of_br,
        const int **out_map_compact, int *out_owns_compact)
{
        int *grp_of_br = (int *)malloc(sizeof(int) * (size_t)B_red);
        int br, bo;

        if (map == NULL) {
                for (br = 0; br < B_red; br++) grp_of_br[br] = 0;
                *out_G = 1;
                *out_grp_of_br = grp_of_br;
                *out_map_compact = NULL;
                *out_owns_compact = 0;
                return;
        }
        if (B_red <= 1) {
                grp_of_br[0] = 0;
                *out_G = 1;
                *out_grp_of_br = grp_of_br;
                *out_map_compact = map;
                *out_owns_compact = 0;
                return;
        }

        int min_v = map[0], max_v = map[0];
        for (br = 1; br < B_red; br++) {
                if (map[br] < min_v) min_v = map[br];
                if (map[br] > max_v) max_v = map[br];
        }
        int G = B_red;
        int *rep_br = NULL;
        if (max_v >= min_v && (long)max_v - (long)min_v < 65536L) {
                const int span = max_v - min_v + 1;
                int *val_to_grp = (int *)malloc(sizeof(int) * (size_t)span);
                rep_br = (int *)malloc(sizeof(int) * (size_t)B_red);
                for (br = 0; br < span; br++) val_to_grp[br] = -1;
                G = 0;
                for (br = 0; br < B_red; br++) {
                        int key = map[br] - min_v;
                        int g = val_to_grp[key];
                        if (g < 0) {
                                g = G++;
                                val_to_grp[key] = g;
                                rep_br[g] = br;
                        }
                        grp_of_br[br] = g;
                }
                free(val_to_grp);
        }

        /* Verify equivalence classes hold across every bo = 1..B_out-1. */
        if (G < B_red) {
                int valid = 1;
                for (bo = 1; bo < B_out && valid; bo++) {
                        const int *row = map + (size_t)bo * B_red;
                        for (br = 0; br < B_red; br++) {
                                if (row[br] != row[rep_br[grp_of_br[br]]]) {
                                        valid = 0;
                                        break;
                                }
                        }
                }
                if (valid) {
                        int *compact = (int *)malloc(
                                sizeof(int) * (size_t)B_out * (size_t)G);
                        int g;
                        for (bo = 0; bo < B_out; bo++) {
                                const int *row = map + (size_t)bo * B_red;
                                int *dst = compact + (size_t)bo * G;
                                for (g = 0; g < G; g++) {
                                        dst[g] = row[rep_br[g]];
                                }
                        }
                        free(rep_br);
                        *out_G = G;
                        *out_grp_of_br = grp_of_br;
                        *out_map_compact = compact;
                        *out_owns_compact = 1;
                        return;
                }
        }

        free(rep_br);
        for (br = 0; br < B_red; br++) grp_of_br[br] = br;
        *out_G = B_red;
        *out_grp_of_br = grp_of_br;
        *out_map_compact = map;
        *out_owns_compact = 0;
}

/*
 * Deduplicate map_W[0..B_red-1] into unique bw values uniq_bw[0..n_ubw-1]
 * and br_to_ubw[0..B_red-1].
 */
static void dedup_bw_row(const int *map_W, int B_w, int B_red,
                         int *out_n_ubw, int **out_uniq_bw, int **out_br_to_ubw)
{
        int *br_to_ubw = (int *)malloc(sizeof(int) * (size_t)B_red);
        int br;
        if (B_w == 1 || map_W == NULL) {
                int *uniq_bw = (int *)malloc(sizeof(int));
                uniq_bw[0] = 0;
                for (br = 0; br < B_red; br++) br_to_ubw[br] = 0;
                *out_n_ubw = 1;
                *out_uniq_bw = uniq_bw;
                *out_br_to_ubw = br_to_ubw;
                return;
        }
        int *bw_to_idx = (int *)malloc(sizeof(int) * (size_t)B_w);
        int *uniq_bw = (int *)malloc(sizeof(int) * (size_t)(B_red < B_w ? B_red : B_w));
        for (br = 0; br < B_w; br++) bw_to_idx[br] = -1;
        int n_ubw = 0;
        for (br = 0; br < B_red; br++) {
                int bw = map_W[br];
                int u = bw_to_idx[bw];
                if (u < 0) {
                        u = n_ubw++;
                        bw_to_idx[bw] = u;
                        uniq_bw[u] = bw;
                }
                br_to_ubw[br] = u;
        }
        free(bw_to_idx);
        *out_n_ubw = n_ubw;
        *out_uniq_bw = uniq_bw;
        *out_br_to_ubw = br_to_ubw;
}

/* =========================================================================
 * Canonical unordered atom-pair grouping for shell pairs
 * ========================================================================= */

typedef struct {
        int a;
        int b;
        int ish;
        int jsh;
} ShellPairKey;

typedef struct {
        /* Mode 1 (pairs == NULL): CSR of shells per atom */
        int use_csr;
        int natm;
        int *atom_off;
        int *atom_sh;
        /* Canonical active unordered atom pairs (ap_a[ap] < ap_b[ap]) */
        size_t n_ap;
        int *ap_a;
        int *ap_b;
        /* Mode 2 (pairs != NULL): CSR of surviving shell pairs per atom pair */
        size_t *ap_off;
        int *sp_i;
        int *sp_j;
} AtomPairGroups;

static int cmp_sp_key(const void *p1, const void *p2)
{
        const ShellPairKey *x = (const ShellPairKey *)p1;
        const ShellPairKey *y = (const ShellPairKey *)p2;
        if (x->b != y->b) return (x->b < y->b) ? -1 : 1;
        if (x->ish != y->ish) return (x->ish < y->ish) ? -1 : 1;
        return (x->jsh < y->jsh) ? -1 : (x->jsh > y->jsh);
}

static void free_atom_pair_groups(AtomPairGroups *g)
{
        free(g->atom_off);
        free(g->atom_sh);
        free(g->ap_a);
        free(g->ap_b);
        free(g->ap_off);
        free(g->sp_i);
        free(g->sp_j);
        memset(g, 0, sizeof(*g));
}

static void build_atom_pair_groups(
        AtomPairGroups *g,
        const int *pairs, int npairs, int hermitian,
        const int *bas, int nbas, int natm)
{
        memset(g, 0, sizeof(*g));
        g->natm = natm;
        if (natm <= 1 || nbas == 0) {
                return;
        }

        if (pairs == NULL) {
                g->use_csr = 1;
                int *cnt = (int *)calloc((size_t)natm, sizeof(int));
                int sh, a, b;
                for (sh = 0; sh < nbas; sh++) {
                        cnt[bas[sh * BAS_SLOTS + ATOM_OF]]++;
                }
                g->atom_off = (int *)malloc(sizeof(int) * (size_t)(natm + 1));
                g->atom_off[0] = 0;
                for (a = 0; a < natm; a++) {
                        g->atom_off[a + 1] = g->atom_off[a] + cnt[a];
                        cnt[a] = g->atom_off[a];
                }
                g->atom_sh = (int *)malloc(sizeof(int) * (size_t)nbas);
                for (sh = 0; sh < nbas; sh++) {
                        a = bas[sh * BAS_SLOTS + ATOM_OF];
                        g->atom_sh[cnt[a]++] = sh;
                }
                free(cnt);

                /* Count non-empty canonical unordered atom pairs a < b. */
                size_t n_ap = 0;
                for (a = 0; a < natm; a++) {
                        if (g->atom_off[a + 1] == g->atom_off[a]) continue;
                        for (b = a + 1; b < natm; b++) {
                                if (g->atom_off[b + 1] > g->atom_off[b]) n_ap++;
                        }
                }
                if (n_ap == 0) {
                        return;
                }
                g->n_ap = n_ap;
                g->ap_a = (int *)malloc(sizeof(int) * n_ap);
                g->ap_b = (int *)malloc(sizeof(int) * n_ap);
                size_t idx = 0;
                for (a = 0; a < natm; a++) {
                        if (g->atom_off[a + 1] == g->atom_off[a]) continue;
                        for (b = a + 1; b < natm; b++) {
                                if (g->atom_off[b + 1] > g->atom_off[b]) {
                                        g->ap_a[idx] = a;
                                        g->ap_b[idx] = b;
                                        idx++;
                                }
                        }
                }
                return;
        }

        /* pairs != NULL: filter and bucket surviving shell pairs by (a_min, a_max). */
        g->use_csr = 0;
        if (npairs <= 0) {
                return;
        }
        size_t *bucket_cnt = (size_t *)calloc((size_t)natm, sizeof(size_t));
        size_t n_surv = 0;
        int p;
        for (p = 0; p < npairs; p++) {
                const int ish = pairs[2 * p];
                const int jsh = pairs[2 * p + 1];
                if (hermitian && ish >= jsh) continue;
                const int ai = bas[ish * BAS_SLOTS + ATOM_OF];
                const int aj = bas[jsh * BAS_SLOTS + ATOM_OF];
                if (ai == aj) continue;
                const int a_min = (ai < aj) ? ai : aj;
                bucket_cnt[a_min]++;
                n_surv++;
        }
        if (n_surv == 0) {
                free(bucket_cnt);
                return;
        }

        size_t *bucket_off = (size_t *)malloc(sizeof(size_t) * (size_t)(natm + 1));
        int a;
        bucket_off[0] = 0;
        for (a = 0; a < natm; a++) {
                bucket_off[a + 1] = bucket_off[a] + bucket_cnt[a];
                bucket_cnt[a] = bucket_off[a];
        }
        ShellPairKey *keys = (ShellPairKey *)malloc(sizeof(ShellPairKey) * n_surv);
        for (p = 0; p < npairs; p++) {
                const int ish = pairs[2 * p];
                const int jsh = pairs[2 * p + 1];
                if (hermitian && ish >= jsh) continue;
                const int ai = bas[ish * BAS_SLOTS + ATOM_OF];
                const int aj = bas[jsh * BAS_SLOTS + ATOM_OF];
                if (ai == aj) continue;
                const int a_min = (ai < aj) ? ai : aj;
                const int a_max = (ai < aj) ? aj : ai;
                size_t pos = bucket_cnt[a_min]++;
                keys[pos].a = a_min;
                keys[pos].b = a_max;
                keys[pos].ish = ish;
                keys[pos].jsh = jsh;
        }
        free(bucket_cnt);

        /* Sort each a_min bucket by a_max. */
        for (a = 0; a < natm; a++) {
                size_t s0 = bucket_off[a];
                size_t len = bucket_off[a + 1] - s0;
                if (len > 1) {
                        qsort(keys + s0, len, sizeof(ShellPairKey), cmp_sp_key);
                }
        }
        free(bucket_off);

        /* Count distinct (a_min, a_max) runs and populate CSR. */
        size_t n_ap = 1;
        size_t k;
        for (k = 1; k < n_surv; k++) {
                if (keys[k].a != keys[k - 1].a || keys[k].b != keys[k - 1].b) {
                        n_ap++;
                }
        }
        g->n_ap = n_ap;
        g->ap_a = (int *)malloc(sizeof(int) * n_ap);
        g->ap_b = (int *)malloc(sizeof(int) * n_ap);
        g->ap_off = (size_t *)malloc(sizeof(size_t) * (n_ap + 1));
        g->sp_i = (int *)malloc(sizeof(int) * n_surv);
        g->sp_j = (int *)malloc(sizeof(int) * n_surv);

        size_t ap = 0;
        g->ap_a[0] = keys[0].a;
        g->ap_b[0] = keys[0].b;
        g->ap_off[0] = 0;
        for (k = 0; k < n_surv; k++) {
                if (k > 0 && (keys[k].a != keys[k - 1].a ||
                              keys[k].b != keys[k - 1].b)) {
                        ap++;
                        g->ap_a[ap] = keys[k].a;
                        g->ap_b[ap] = keys[k].b;
                        g->ap_off[ap] = k;
                }
                g->sp_i[k] = keys[k].ish;
                g->sp_j[k] = keys[k].jsh;
        }
        g->ap_off[n_ap] = n_surv;
        free(keys);
}

/*
 * Fill (sp_i_loc, sp_j_loc) for canonical atom pair `ap`, returning count.
 * When g->use_csr == 0, simply returns a pointer into g->sp_i/g->sp_j.
 */
static size_t get_atom_pair_shells(
        const AtomPairGroups *g, size_t ap, int hermitian,
        int *buf_i, int *buf_j,
        const int **out_i, const int **out_j)
{
        if (!g->use_csr) {
                const size_t s0 = g->ap_off[ap];
                *out_i = g->sp_i + s0;
                *out_j = g->sp_j + s0;
                return g->ap_off[ap + 1] - s0;
        }
        const int a = g->ap_a[ap];
        const int b = g->ap_b[ap];
        const int sa0 = g->atom_off[a], sa1 = g->atom_off[a + 1];
        const int sb0 = g->atom_off[b], sb1 = g->atom_off[b + 1];
        size_t n = 0;
        int ia, ib;
        for (ia = sa0; ia < sa1; ia++) {
                const int ish = g->atom_sh[ia];
                for (ib = sb0; ib < sb1; ib++) {
                        const int jsh = g->atom_sh[ib];
                        if (!hermitian || ish < jsh) {
                                buf_i[n] = ish;
                                buf_j[n] = jsh;
                                n++;
                        }
                }
        }
        for (ib = sb0; ib < sb1; ib++) {
                const int ish = g->atom_sh[ib];
                for (ia = sa0; ia < sa1; ia++) {
                        const int jsh = g->atom_sh[ia];
                        if (!hermitian || ish < jsh) {
                                buf_i[n] = ish;
                                buf_j[n] = jsh;
                                n++;
                        }
                }
        }
        *out_i = buf_i;
        *out_j = buf_j;
        return n;
}

static int max_shells_per_atom(const AtomPairGroups *g)
{
        if (!g->use_csr) return 0;
        int a, m = 0;
        for (a = 0; a < g->natm; a++) {
                int c = g->atom_off[a + 1] - g->atom_off[a];
                if (c > m) m = c;
        }
        return m;
}

/* =========================================================================
 * Shared operator-agnostic helpers for pos/ao single-op & moments drivers
 * ========================================================================= */

typedef struct {
        double rx_ab, ry_ab, rz_ab, r2_ab;
        int geom_dir;
} SHAtomPairGeom;

static inline void sh_init_atom_pair_geom(
        SHAtomPairGeom *g, int a, int b, const int *atm, const double *env)
{
        const double *ra = env + atm[a * ATM_SLOTS + PTR_COORD];
        const double *rb = env + atm[b * ATM_SLOTS + PTR_COORD];
        g->rx_ab = rb[0] - ra[0];
        g->ry_ab = rb[1] - ra[1];
        g->rz_ab = rb[2] - ra[2];
        g->r2_ab = g->rx_ab * g->rx_ab + g->ry_ab * g->ry_ab + g->rz_ab * g->rz_ab;
        g->geom_dir = 0;
}

/*
 * Evaluate C-SH-eta radial screening for (ish, jsh) and lazily populate or
 * parity-flip (H_sh, sh_sh) for direction dir = (atom(ish) == a) ? +1 : -1.
 * Returns dir (+1 or -1) if radial primitives survived, 0 if screened out.
 */
static inline int sh_prepare_shell_pair(
        int order, int os_id, int Lmax_sh,
        int ish, int jsh, int a,
        const int *bas, const double *env,
        SHAtomPairGeom *g,
        double phi_sh[5][TAD_SH_MAX_NRAD],
        double H_sh[TAD_SH_MAX_NGAM][5],
        double sh_sh[9][17],
        int use_avx2)
{
        const int lb = bas[ish * BAS_SLOTS + ANG_OF];
        const int lk = bas[jsh * BAS_SLOTS + ANG_OF];
        if (!sh_eval_radial_only(
                order, os_id, lb, lk, g->r2_ab,
                bas[ish * BAS_SLOTS + NPRIM_OF],
                env + bas[ish * BAS_SLOTS + PTR_EXP],
                env + bas[ish * BAS_SLOTS + PTR_COEFF],
                bas[jsh * BAS_SLOTS + NPRIM_OF],
                env + bas[jsh * BAS_SLOTS + PTR_EXP],
                env + bas[jsh * BAS_SLOTS + PTR_COEFF],
                phi_sh, use_avx2)) {
                return 0;
        }
        const int ai = bas[ish * BAS_SLOTS + ATOM_OF];
        const int dir = (ai == a) ? 1 : -1;
        if (g->geom_dir == 0) {
                sh_eval_geom(order, Lmax_sh,
                             dir * g->rx_ab, dir * g->ry_ab, dir * g->rz_ab,
                             H_sh, sh_sh);
                g->geom_dir = dir;
        } else if (g->geom_dir != dir) {
                sh_flip_geom(order, Lmax_sh, H_sh, sh_sh, H_sh, sh_sh);
                g->geom_dir = dir;
        }
        return dir;
}

typedef struct {
        int cbo_idx[MAX_ORDER];
        int vary_idx[MAX_ORDER];
        int n_u_cbo;
        int n_u_vary;
        int cbo_stride;
} UMapAnalysis;

static void analyze_u_maps(
        UMapAnalysis *um, int nvec,
        const int *const *map_us, int B_out, int B_red)
{
        int r;
        um->n_u_cbo = 0;
        um->n_u_vary = 0;
        for (r = 0; r < nvec; r++) {
                if (map_is_const_bo(map_us[r], B_out, B_red)) {
                        um->cbo_idx[um->n_u_cbo++] = r;
                } else {
                        um->vary_idx[um->n_u_vary++] = r;
                }
        }
        um->cbo_stride = (um->n_u_cbo == 0) ? 1 : SYM_COUNT[um->n_u_cbo];
}

static int filter_active_br(
        const UMapAnalysis *um, int B_red,
        const double *const *us, const int *const *map_us,
        int a, int b, int natm,
        int *active_br, double *cbo_prod)
{
        const int n_u_cbo = um->n_u_cbo;
        if (n_u_cbo == 0) {
                return B_red;
        }
        const int cbo_stride = um->cbo_stride;
        double du[MAX_ORDER][3];
        int br, k, n_act = 0;
        for (br = 0; br < B_red; br++) {
                int zero_any = 0;
                for (k = 0; k < n_u_cbo; k++) {
                        const int rc = um->cbo_idx[k];
                        const int bi = (map_us[rc] == NULL) ? 0 : map_us[rc][br];
                        load_pair_disp(du[k], us[rc], bi, a, b, natm);
                        if (is_zero3(du[k])) {
                                zero_any = 1;
                                break;
                        }
                }
                if (zero_any) continue;
                double *dst_p = cbo_prod + (size_t)n_act * cbo_stride;
                if (n_u_cbo == 1) {
                        dst_p[0] = du[0][0];
                        dst_p[1] = du[0][1];
                        dst_p[2] = du[0][2];
                } else if (n_u_cbo == 2) {
                        sym_prod_2_pos(dst_p, du[0], du[1]);
                } else if (n_u_cbo == 3) {
                        sym_prod_3_pos(dst_p, du[0], du[1], du[2]);
                } else {
                        sym_prod_4_pos(dst_p, du[0], du[1], du[2], du[3]);
                }
                active_br[n_act++] = br;
        }
        return n_act;
}

static inline int load_vary_du(
        const UMapAnalysis *um, const double *const *us,
        const int *const *map_us, size_t flat,
        int a, int b, int natm, double du[MAX_ORDER][3])
{
        int kv;
        for (kv = 0; kv < um->n_u_vary; kv++) {
                const int rv = um->vary_idx[kv];
                const int bi = (map_us[rv] == NULL) ? 0 : map_us[rv][flat];
                load_pair_disp(du[kv], us[rv], bi, a, b, natm);
                if (is_zero3(du[kv])) {
                        return 0;
                }
        }
        return 1;
}

static inline void combine_u_sym_prod(
        int total_vecs, int n_u_cbo, int cbo_stride,
        const double *cbo_row, const double du[MAX_ORDER][3],
        double *dst)
{
        const int n_u_vary = total_vecs - n_u_cbo;
        if (total_vecs == 0) {
                dst[0] = 1.0;
        } else if (n_u_vary == 0) {
                memcpy(dst, cbo_row, sizeof(double) * (size_t)cbo_stride);
        } else if (n_u_cbo == 0) {
                if (total_vecs == 1) {
                        dst[0] = du[0][0];
                        dst[1] = du[0][1];
                        dst[2] = du[0][2];
                } else if (total_vecs == 2) {
                        sym_prod_2_pos(dst, du[0], du[1]);
                } else if (total_vecs == 3) {
                        sym_prod_3_pos(dst, du[0], du[1], du[2]);
                } else {
                        sym_prod_4_pos(dst, du[0], du[1], du[2], du[3]);
                }
        } else if (total_vecs == 2) {
                sym_prod_2_pos(dst, cbo_row, du[0]);
        } else if (total_vecs == 3) {
                if (n_u_cbo == 2) {
                        sym_prod_3_from_2(dst, cbo_row, du[0]);
                } else {
                        sym_prod_3_pos(dst, cbo_row, du[0], du[1]);
                }
        } else {
                if (n_u_cbo == 3) {
                        sym_prod_4_from_3(dst, cbo_row, du[0]);
                } else if (n_u_cbo == 2) {
                        double q3[10];
                        sym_prod_3_from_2(q3, cbo_row, du[0]);
                        sym_prod_4_from_3(dst, q3, du[1]);
                } else {
                        sym_prod_4_pos(dst, cbo_row, du[0], du[1], du[2]);
                }
        }
}

static int init_ubw_needed(
        int n_ubw, int nsym, int n_u_cbo, int n_act,
        const int *active_br, const int *br_to_ubw,
        unsigned char *ubw_needed, double *C_atom_w)
{
        int ia, u_i, s, n_ubw_act = 0;
        if (n_u_cbo > 0) {
                memset(ubw_needed, 0, (size_t)n_ubw);
                for (ia = 0; ia < n_act; ia++) {
                        ubw_needed[br_to_ubw[active_br[ia]]] = 1;
                }
        } else {
                memset(ubw_needed, 1, (size_t)n_ubw);
        }
        for (u_i = 0; u_i < n_ubw; u_i++) {
                if (ubw_needed[u_i]) {
                        double *dst_c = C_atom_w + (size_t)u_i * nsym;
                        for (s = 0; s < nsym; s++) dst_c[s] = 0.0;
                        n_ubw_act++;
                }
        }
        return n_ubw_act;
}

static void precontract_buf_eff(
        int order, int nsym_pad, size_t m_tot, int n_act, int cbo_stride,
        double psign, const double *buf_src, const double *cbo_prod,
        double **buf_eff_p, size_t *buf_eff_cap_p)
{
        const size_t need = (size_t)n_act * m_tot * 4;
        if (need > *buf_eff_cap_p) {
                free(*buf_eff_p);
                *buf_eff_p = (double *)malloc(sizeof(double) * need);
                *buf_eff_cap_p = need;
        }
        double *buf_eff = *buf_eff_p;
        int ia;
        size_t m;
        for (ia = 0; ia < n_act; ia++) {
                const double *aptr = cbo_prod + (size_t)ia * cbo_stride;
                double *be = buf_eff + (size_t)ia * m_tot * 4;
                for (m = 0; m < m_tot; m++) {
                        double fv[3];
                        contract_sym_grad(order, buf_src + m * nsym_pad, aptr, fv);
                        be[m * 4 + 0] = psign * fv[0];
                        be[m * 4 + 1] = psign * fv[1];
                        be[m * 4 + 2] = psign * fv[2];
                        be[m * 4 + 3] = 0.0;
                }
        }
}

static void scatter_pos_mode0(
        int order, int nsym, int acc_len,
        int a, int b, int natm, int B_out, int B_red,
        const UMapAnalysis *um, int n_act,
        const int *active_br, const double *cbo_prod,
        int n_ubw, int w_unbatched, const int *br_to_ubw,
        const double *c_atom, const double *C_atom_w,
        int G, const int *grp_of_br, const int *map_v_compact,
        const double *u_vary_ptr,
        double *M_grp, double *P_grp, int *cnt_grp, int *nz_g,
        double *out_loc)
{
        const int n_u_cbo = um->n_u_cbo;
        const int cbo_stride = um->cbo_stride;
        double acc[MAX_NSYM];
        double f[3];

        if (um->n_u_vary == 0) {
                double f0 = 0.0, f1 = 0.0, f2 = 0.0;
                int ia;
                if (n_ubw == 1) {
                        if (n_u_cbo == 0) {
                                double sc = (double)B_red;
                                contract_sym_grad(order, c_atom, &sc, f);
                                f0 = f[0]; f1 = f[1]; f2 = f[2];
                        } else {
                                int k;
                                for (k = 0; k < acc_len; k++) acc[k] = 0.0;
                                for (ia = 0; ia < n_act; ia++) {
                                        const double *p = cbo_prod + (size_t)ia * cbo_stride;
                                        for (k = 0; k < acc_len; k++) acc[k] += p[k];
                                }
                                contract_sym_grad(order, c_atom, acc, f);
                                f0 = f[0]; f1 = f[1]; f2 = f[2];
                        }
                } else {
                        for (ia = 0; ia < n_act; ia++) {
                                const int br = (n_u_cbo > 0) ? active_br[ia] : ia;
                                const double *cw = C_atom_w + (size_t)br_to_ubw[br] * nsym;
                                double one = 1.0;
                                const double *aptr = (n_u_cbo > 0)
                                                   ? (cbo_prod + (size_t)ia * cbo_stride)
                                                   : &one;
                                contract_sym_grad(order, cw, aptr, f);
                                f0 += f[0]; f1 += f[1]; f2 += f[2];
                        }
                }
                if (f0 != 0.0 || f1 != 0.0 || f2 != 0.0) {
                        int bo;
                        for (bo = 0; bo < B_out; bo++) {
                                double *oi = out_loc + ((size_t)bo * natm + a) * 3;
                                double *oj = out_loc + ((size_t)bo * natm + b) * 3;
                                oi[0] += f0; oi[1] += f1; oi[2] += f2;
                                oj[0] -= f0; oj[1] -= f1; oj[2] -= f2;
                        }
                }
                return;
        }

        /* n_u_vary == 1 (order in {2, 3, 4}): reduce br into G symmetric 3x3
         * matrices M_grp[g, 0..5], skip zero groups, then contract over bo. */
        int g, ia, bo, k;
        memset(M_grp, 0, sizeof(double) * (size_t)G * 6);
        if (w_unbatched) {
                if (n_u_cbo == 0) {
                        memset(cnt_grp, 0, sizeof(int) * (size_t)G);
                        for (ia = 0; ia < B_red; ia++) cnt_grp[grp_of_br[ia]]++;
                        for (g = 0; g < G; g++) {
                                if (cnt_grp[g] == 0) continue;
                                const double sc = (double)cnt_grp[g];
                                double *mg = M_grp + (size_t)g * 6;
                                for (k = 0; k < 6; k++) mg[k] = sc * c_atom[k];
                        }
                } else {
                        memset(P_grp, 0, sizeof(double) * (size_t)G * cbo_stride);
                        for (ia = 0; ia < n_act; ia++) {
                                g = grp_of_br[active_br[ia]];
                                double *pg = P_grp + (size_t)g * cbo_stride;
                                const double *src = cbo_prod + (size_t)ia * cbo_stride;
                                for (k = 0; k < cbo_stride; k++) pg[k] += src[k];
                        }
                        for (g = 0; g < G; g++) {
                                const double *pg = P_grp + (size_t)g * cbo_stride;
                                int nz = 0;
                                for (k = 0; k < cbo_stride; k++) {
                                        if (pg[k] != 0.0) { nz = 1; break; }
                                }
                                if (!nz) continue;
                                double *mg = M_grp + (size_t)g * 6;
                                if (order == 3) accum_c3_v1_neg(mg, c_atom, pg);
                                else accum_c4_s2_pos(mg, c_atom, pg);
                        }
                }
        } else {
                for (ia = 0; ia < n_act; ia++) {
                        const int br = (n_u_cbo > 0) ? active_br[ia] : ia;
                        g = grp_of_br[br];
                        const double *cw = (n_ubw == 1)
                                         ? c_atom
                                         : (C_atom_w + (size_t)br_to_ubw[br] * nsym);
                        double *mg = M_grp + (size_t)g * 6;
                        if (order == 2) {
                                for (k = 0; k < 6; k++) mg[k] += cw[k];
                        } else if (order == 3) {
                                accum_c3_v1_neg(mg, cw, cbo_prod + (size_t)ia * cbo_stride);
                        } else {
                                accum_c4_s2_pos(mg, cw, cbo_prod + (size_t)ia * cbo_stride);
                        }
                }
        }

        int n_nz_g = 0;
        for (g = 0; g < G; g++) {
                const double *mg = M_grp + (size_t)g * 6;
                if (mg[0] != 0.0 || mg[1] != 0.0 || mg[2] != 0.0 ||
                    mg[3] != 0.0 || mg[4] != 0.0 || mg[5] != 0.0) {
                        nz_g[n_nz_g++] = g;
                }
        }
        if (n_nz_g == 0) {
                return;
        }

        if (n_nz_g == 1 && G == 1) {
                const double *mg = M_grp;
                const double m0 = mg[0], m1 = mg[1], m2 = mg[2];
                const double m3 = mg[3], m4 = mg[4], m5 = mg[5];
                for (bo = 0; bo < B_out; bo++) {
                        const int bi = (map_v_compact == NULL) ? 0 : map_v_compact[bo];
                        double dv[3];
                        load_pair_disp(dv, u_vary_ptr, bi, a, b, natm);
                        if (is_zero3(dv)) continue;
                        const double f0 = m0 * dv[0] + m1 * dv[1] + m2 * dv[2];
                        const double f1 = m1 * dv[0] + m3 * dv[1] + m4 * dv[2];
                        const double f2 = m2 * dv[0] + m4 * dv[1] + m5 * dv[2];
                        double *oi = out_loc + ((size_t)bo * natm + a) * 3;
                        double *oj = out_loc + ((size_t)bo * natm + b) * 3;
                        oi[0] += f0; oi[1] += f1; oi[2] += f2;
                        oj[0] -= f0; oj[1] -= f1; oj[2] -= f2;
                }
        } else {
                for (bo = 0; bo < B_out; bo++) {
                        const int *mrow = (map_v_compact == NULL)
                                        ? NULL
                                        : (map_v_compact + (size_t)bo * G);
                        double f0 = 0.0, f1 = 0.0, f2 = 0.0;
                        int ig;
                        for (ig = 0; ig < n_nz_g; ig++) {
                                g = nz_g[ig];
                                const int bi = (mrow == NULL) ? 0 : mrow[g];
                                double dv[3];
                                load_pair_disp(dv, u_vary_ptr, bi, a, b, natm);
                                if (is_zero3(dv)) continue;
                                const double *mg = M_grp + (size_t)g * 6;
                                f0 += mg[0] * dv[0] + mg[1] * dv[1] + mg[2] * dv[2];
                                f1 += mg[1] * dv[0] + mg[3] * dv[1] + mg[4] * dv[2];
                                f2 += mg[2] * dv[0] + mg[4] * dv[1] + mg[5] * dv[2];
                        }
                        if (f0 != 0.0 || f1 != 0.0 || f2 != 0.0) {
                                double *oi = out_loc + ((size_t)bo * natm + a) * 3;
                                double *oj = out_loc + ((size_t)bo * natm + b) * 3;
                                oi[0] += f0; oi[1] += f1; oi[2] += f2;
                                oj[0] -= f0; oj[1] -= f1; oj[2] -= f2;
                        }
                }
        }
}

static void scatter_pos_mode1(
        int order, int nvec, int acc_len,
        int a, int b, int natm, int B_out, int B_red,
        const UMapAnalysis *um, int n_act,
        const int *active_br, const double *cbo_prod,
        const double *const *us, const int *const *map_us,
        const double *c_atom, double *out_loc)
{
        const int n_u_cbo = um->n_u_cbo;
        const int cbo_stride = um->cbo_stride;
        double du[MAX_ORDER][3];
        double acc[MAX_NSYM];
        double tmp[MAX_NSYM];
        double f[3];
        int bo, ia, k;

        for (bo = 0; bo < B_out; bo++) {
                int any_acc = 0;
                for (k = 0; k < acc_len; k++) acc[k] = 0.0;
                for (ia = 0; ia < n_act; ia++) {
                        const int br = (n_u_cbo > 0) ? active_br[ia] : ia;
                        const size_t flat = (size_t)bo * B_red + br;
                        if (!load_vary_du(um, us, map_us, flat, a, b, natm, du)) {
                                continue;
                        }
                        const double *cp = (n_u_cbo > 0)
                                         ? (cbo_prod + (size_t)ia * cbo_stride)
                                         : NULL;
                        combine_u_sym_prod(nvec, n_u_cbo, cbo_stride, cp, du, tmp);
                        for (k = 0; k < acc_len; k++) acc[k] += tmp[k];
                        any_acc = 1;
                }
                if (!any_acc) continue;
                contract_sym_grad(order, c_atom, acc, f);
                double *oi = out_loc + ((size_t)bo * natm + a) * 3;
                double *oj = out_loc + ((size_t)bo * natm + b) * 3;
                oi[0] += f[0]; oi[1] += f[1]; oi[2] += f[2];
                oj[0] -= f[0]; oj[1] -= f[1]; oj[2] -= f[2];
        }
}

static size_t build_ao_nz_bo(
        int order, int nsym, int nsym_pad, double sign,
        int a, int b, int natm, int B_out, int B_red,
        const UMapAnalysis *um, int n_act,
        const int *active_br, const double *cbo_prod,
        int factored_br, int G, const int *grp_of_br,
        const int *map_v_compact, const double *u_vary_ptr,
        const double *const *us, const int *const *map_us,
        double *P_grp, int *cnt_grp, int *nz_g,
        int **nz_bo_p, double **nz_T_p, size_t *nz_cap_p)
{
        const int n_u_cbo = um->n_u_cbo;
        const int cbo_stride = um->cbo_stride;
        double du[MAX_ORDER][3];
        double T[MAX_NSYM_PAD];
        double tmp[MAX_NSYM];
        size_t n_nz_bo = 0;
        int s, bo, ia;

        if (um->n_u_vary == 0) {
                for (s = 0; s < nsym_pad; s++) T[s] = 0.0;
                for (ia = 0; ia < n_act; ia++) {
                        const double *p = cbo_prod + (size_t)ia * cbo_stride;
                        for (s = 0; s < nsym; s++) T[s] += p[s];
                }
                int any_nz = 0;
                for (s = 0; s < nsym; s++) {
                        T[s] *= sign;
                        if (T[s] != 0.0) any_nz = 1;
                }
                if (!any_nz) return 0;
                if ((size_t)B_out > *nz_cap_p) {
                        *nz_cap_p = (size_t)B_out;
                        *nz_bo_p = (int *)realloc(*nz_bo_p, sizeof(int) * (*nz_cap_p));
                        *nz_T_p = (double *)realloc(*nz_T_p, sizeof(double) * (*nz_cap_p) * nsym_pad);
                }
                for (bo = 0; bo < B_out; bo++) {
                        (*nz_bo_p)[n_nz_bo] = bo;
                        memcpy(*nz_T_p + n_nz_bo * nsym_pad, T, sizeof(double) * nsym_pad);
                        n_nz_bo++;
                }
                return n_nz_bo;
        }

        if (factored_br) {
                int g, k, n_nz_g = 0;
                if (n_u_cbo == 0) {
                        memset(cnt_grp, 0, sizeof(int) * (size_t)G);
                        for (ia = 0; ia < B_red; ia++) cnt_grp[grp_of_br[ia]]++;
                        for (g = 0; g < G; g++) {
                                if (cnt_grp[g] > 0) nz_g[n_nz_g++] = g;
                        }
                } else {
                        memset(P_grp, 0, sizeof(double) * (size_t)G * cbo_stride);
                        for (ia = 0; ia < n_act; ia++) {
                                g = grp_of_br[active_br[ia]];
                                double *pg = P_grp + (size_t)g * cbo_stride;
                                const double *src = cbo_prod + (size_t)ia * cbo_stride;
                                for (k = 0; k < cbo_stride; k++) pg[k] += src[k];
                        }
                        for (g = 0; g < G; g++) {
                                const double *pg = P_grp + (size_t)g * cbo_stride;
                                for (k = 0; k < cbo_stride; k++) {
                                        if (pg[k] != 0.0) { nz_g[n_nz_g++] = g; break; }
                                }
                        }
                }
                if (n_nz_g == 0) return 0;

                for (bo = 0; bo < B_out; bo++) {
                        const int *mrow = (map_v_compact == NULL)
                                        ? NULL
                                        : (map_v_compact + (size_t)bo * G);
                        int any_nz = 0;
                        for (s = 0; s < nsym_pad; s++) T[s] = 0.0;
                        int ig;
                        for (ig = 0; ig < n_nz_g; ig++) {
                                g = nz_g[ig];
                                const int bi = (mrow == NULL) ? 0 : mrow[g];
                                double dv[3];
                                load_pair_disp(dv, u_vary_ptr, bi, a, b, natm);
                                if (is_zero3(dv)) continue;
                                if (order == 1) {
                                        const double sc = (double)cnt_grp[g];
                                        T[0] += sc * dv[0];
                                        T[1] += sc * dv[1];
                                        T[2] += sc * dv[2];
                                } else if (order == 2) {
                                        sym_prod_2_pos(tmp, P_grp + (size_t)g * cbo_stride, dv);
                                        for (s = 0; s < 6; s++) T[s] += tmp[s];
                                } else if (order == 3) {
                                        sym_prod_3_from_2(tmp, P_grp + (size_t)g * cbo_stride, dv);
                                        for (s = 0; s < 10; s++) T[s] += tmp[s];
                                } else {
                                        sym_prod_4_from_3(tmp, P_grp + (size_t)g * cbo_stride, dv);
                                        for (s = 0; s < 15; s++) T[s] += tmp[s];
                                }
                                any_nz = 1;
                        }
                        if (!any_nz) continue;
                        any_nz = 0;
                        for (s = 0; s < nsym; s++) {
                                T[s] *= sign;
                                if (T[s] != 0.0) any_nz = 1;
                        }
                        if (!any_nz) continue;
                        if (n_nz_bo == *nz_cap_p) {
                                *nz_cap_p *= 2;
                                *nz_bo_p = (int *)realloc(*nz_bo_p, sizeof(int) * (*nz_cap_p));
                                *nz_T_p = (double *)realloc(*nz_T_p, sizeof(double) * (*nz_cap_p) * nsym_pad);
                        }
                        (*nz_bo_p)[n_nz_bo] = bo;
                        memcpy(*nz_T_p + n_nz_bo * nsym_pad, T, sizeof(double) * nsym_pad);
                        n_nz_bo++;
                }
                return n_nz_bo;
        }

        /* General B_red == 1 or n_u_vary >= 2 with zero short-circuit. */
        for (bo = 0; bo < B_out; bo++) {
                int any_nz = 0;
                for (s = 0; s < nsym_pad; s++) T[s] = 0.0;
                for (ia = 0; ia < n_act; ia++) {
                        const int br = (n_u_cbo > 0) ? active_br[ia] : ia;
                        const size_t flat = (size_t)bo * B_red + br;
                        if (!load_vary_du(um, us, map_us, flat, a, b, natm, du)) {
                                continue;
                        }
                        const double *cp = (n_u_cbo > 0)
                                         ? (cbo_prod + (size_t)ia * cbo_stride)
                                         : NULL;
                        combine_u_sym_prod(order, n_u_cbo, cbo_stride, cp, du, tmp);
                        for (s = 0; s < nsym; s++) T[s] += tmp[s];
                        any_nz = 1;
                }
                if (!any_nz) continue;
                any_nz = 0;
                for (s = 0; s < nsym; s++) {
                        T[s] *= sign;
                        if (T[s] != 0.0) any_nz = 1;
                }
                if (!any_nz) continue;
                if (n_nz_bo == *nz_cap_p) {
                        *nz_cap_p *= 2;
                        *nz_bo_p = (int *)realloc(*nz_bo_p, sizeof(int) * (*nz_cap_p));
                        *nz_T_p = (double *)realloc(*nz_T_p, sizeof(double) * (*nz_cap_p) * nsym_pad);
                }
                (*nz_bo_p)[n_nz_bo] = bo;
                memcpy(*nz_T_p + n_nz_bo * nsym_pad, T, sizeof(double) * nsym_pad);
                n_nz_bo++;
        }
        return n_nz_bo;
}

/* Thresholds on n_nz_bo for switching AO scatter from direct per-bo SH
 * evaluation to hoisted buf_T / buf_M + AVX2 matvec accumulation. */
static const size_t SINGLE_AO_BUF_THRESH[MAX_ORDER + 1] = {1, 2, 2, 3, 3};
static const size_t MOM_AO_BUF_THRESH[MAX_ORDER + 1]    = {1, 2, 2, 2, 2};

/* =========================================================================
 * Direct atom-pair-hoisted position contraction (orders k = 1..4)
 * ========================================================================= */

void GTOint2c_pos_contract(
        int order, int op_id, int spherical, int hermitian,
        double *out,
        const double *W, ptrdiff_t w_sb, ptrdiff_t w_sc,
        ptrdiff_t w_si, ptrdiff_t w_sj,
        int B_out, int B_red,
        const int *map_W, int B_w,
        const double *const *us,
        const int *const *map_us,
        const int *pairs, int npairs,
        int *ao_loc,
        int *atm, int natm,
        int *bas, int nbas,
        double *env)
{
        if (nbas == 0 || natm <= 1 || B_out == 0 || B_red == 0 || B_w == 0) {
                return;
        }

        AtomPairGroups apg;
        build_atom_pair_groups(&apg, pairs, npairs, hermitian, bas, nbas, natm);
        if (apg.n_ap == 0) {
                free_atom_pair_groups(&apg);
                return;
        }

        const int use_avx2 = sh_cpu_has_avx2_fma();
        const int use_sh = sh_int2c_supported(spherical, op_id, order, bas, nbas);
        const int Lmax_sh = use_sh ? (2 * max_shell_ang(bas, nbas) + op_id) : 0;
        const int nsym = SYM_COUNT[order];
        const int nsym_pad = SYM_PAD[order];
        const int cop = OP_COP[op_id];
        const int max_d = max_shell_dim(ao_loc, nbas);
        const size_t buf_size = use_sh ? 0 : (size_t)nsym * cop * max_d * max_d;
        const size_t buf_T_size = (size_t)cop * max_d * max_d * nsym_pad;
        const size_t cache_size = use_sh
                                ? 0
                                : ipk_max_cache_size(
                                        order, op_id, spherical, atm, natm,
                                        bas, nbas, env);
        const size_t out_len = (size_t)B_out * natm * 3;
        const int nvec = order - 1;
        const int acc_len = SYM_COUNT[nvec];
        const double odd_flip = (order & 1) ? -1.0 : 1.0;

        /* Analyze batch maps once outside OpenMP. */
        const int w_c_bo = (B_w == 1) || map_is_const_bo(map_W, B_out, B_red);
        UMapAnalysis um;
        analyze_u_maps(&um, nvec, map_us, B_out, B_red);
        const int n_u_cbo = um.n_u_cbo;
        const int n_u_vary = um.n_u_vary;
        const int cbo_stride = um.cbo_stride;

        /* Execution mode:
         *   mode == 0: w_c_bo && n_u_vary <= 1 (hoisted + factored B_red!)
         *   mode == 1: B_w == 1 && n_u_vary >= 2 (hoisted C_atom)
         *   mode == 2: !w_c_bo (varying W with active-br filtering + AVX2 buf_T)
         */
        const int mode = (w_c_bo && n_u_vary <= 1) ? 0
                       : ((B_w == 1) ? 1 : 2);

        int n_ubw = 1;
        int *uniq_bw = NULL;
        int *br_to_ubw = NULL;
        int G = 1;
        int *grp_of_br = NULL;
        const int *map_v_compact = NULL;
        int owns_map_v_compact = 0;
        const double *u_vary_ptr = NULL;

        if (mode == 0) {
                dedup_bw_row(map_W, B_w, B_red, &n_ubw, &uniq_bw, &br_to_ubw);
                if (n_u_vary == 1) {
                        const int rv = um.vary_idx[0];
                        u_vary_ptr = us[rv];
                        factor_br_groups(map_us[rv], B_out, B_red,
                                         &G, &grp_of_br,
                                         &map_v_compact, &owns_map_v_compact);
                }
        }
        const int need_buf_T = (!use_sh) || (mode == 2) || (mode == 0 && n_ubw > 1);

        const int max_sh_atm = max_shells_per_atom(&apg);
        const size_t sp_cap = apg.use_csr
                            ? (size_t)2 * max_sh_atm * max_sh_atm
                            : 0;

#pragma omp parallel
{
        int nthreads = 1;
#ifdef _OPENMP
        nthreads = omp_get_num_threads();
#endif
        double *cache = cache_size ? (double *)malloc(sizeof(double) * cache_size) : NULL;
        double *buf = buf_size ? (double *)malloc(sizeof(double) * buf_size) : NULL;
        double *buf_T = need_buf_T ? (double *)malloc(sizeof(double) * buf_T_size) : NULL;
        double *out_loc = (nthreads > 1)
                        ? (double *)calloc(out_len, sizeof(double))
                        : out;
        int *sp_i_buf = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;
        int *sp_j_buf = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;

        int *active_br = (n_u_cbo > 0)
                       ? (int *)malloc(sizeof(int) * (size_t)B_red)
                       : NULL;
        double *cbo_prod = (n_u_cbo > 0)
                         ? (double *)malloc(sizeof(double) * (size_t)B_red * cbo_stride)
                         : NULL;

        double *C_atom_w = (mode == 0 && n_ubw > 1)
                         ? (double *)malloc(sizeof(double) * (size_t)n_ubw * nsym)
                         : NULL;
        unsigned char *ubw_needed = (mode == 0 && n_ubw > 1)
                                  ? (unsigned char *)malloc((size_t)n_ubw)
                                  : NULL;
        double *M_grp = (mode == 0 && n_u_vary == 1)
                      ? (double *)malloc(sizeof(double) * (size_t)G * 6)
                      : NULL;
        double *P_grp = (mode == 0 && n_u_vary == 1 && B_w == 1 && n_u_cbo > 0)
                      ? (double *)malloc(sizeof(double) * (size_t)G * cbo_stride)
                      : NULL;
        int *cnt_grp = (mode == 0 && n_u_vary == 1 && B_w == 1 && n_u_cbo == 0)
                     ? (int *)malloc(sizeof(int) * (size_t)G)
                     : NULL;
        int *nz_g = (mode == 0 && n_u_vary == 1)
                  ? (int *)malloc(sizeof(int) * (size_t)G)
                  : NULL;

        double *buf_eff = NULL;
        size_t buf_eff_cap = 0;

        double phi_sh[5][TAD_SH_MAX_NRAD];
        double H_sh[TAD_SH_MAX_NGAM][5];
        double sh_sh[9][17];

        double c_vec[MAX_NSYM_PAD];
        double c_atom[MAX_NSYM];
        double acc[MAX_NSYM];
        double du[MAX_ORDER][3];
        double f[3];
        size_t ap;

#pragma omp for schedule(dynamic, 4)
        for (ap = 0; ap < apg.n_ap; ap++) {
                const int a = apg.ap_a[ap];
                const int b = apg.ap_b[ap];

                const int n_act = filter_active_br(
                        &um, B_red, us, map_us, a, b, natm, active_br, cbo_prod);
                if (n_act == 0) continue;

                const int *sp_i_ptr = NULL;
                const int *sp_j_ptr = NULL;
                const size_t n_sp = get_atom_pair_shells(
                        &apg, ap, hermitian, sp_i_buf, sp_j_buf,
                        &sp_i_ptr, &sp_j_ptr);
                if (n_sp == 0) continue;

                SHAtomPairGeom sh_geom = {0.0, 0.0, 0.0, 0.0, 0};
                if (use_sh) {
                        sh_init_atom_pair_geom(&sh_geom, a, b, atm, env);
                }

                if (mode == 0) {
                        int s, any_sp = 0;
                        size_t isp;
                        if (n_ubw == 1) {
                                for (s = 0; s < nsym; s++) c_atom[s] = 0.0;
                                for (isp = 0; isp < n_sp; isp++) {
                                        const int ish = sp_i_ptr[isp];
                                        const int jsh = sp_j_ptr[isp];
                                        const int i0 = ao_loc[ish];
                                        const int j0 = ao_loc[jsh];
                                        const int di = ao_loc[ish + 1] - i0;
                                        const int dj = ao_loc[jsh + 1] - j0;
                                        const int ai = bas[ish * BAS_SLOTS + ATOM_OF];
                                        const double psign = (ai == a) ? 1.0 : odd_flip;
                                        if (use_sh) {
                                                if (!sh_prepare_shell_pair(
                                                        order, op_id, Lmax_sh, ish, jsh, a,
                                                        bas, env, &sh_geom,
                                                        phi_sh, H_sh, sh_sh, use_avx2)) {
                                                        continue;
                                                }
                                                sh_contract_single_w(
                                                        order, op_id,
                                                        bas[ish * BAS_SLOTS + ANG_OF],
                                                        bas[jsh * BAS_SLOTS + ANG_OF],
                                                        di, dj, i0, j0, hermitian,
                                                        W + (ptrdiff_t)uniq_bw[0] * w_sb,
                                                        w_sc, w_si, w_sj,
                                                        phi_sh, H_sh, sh_sh,
                                                        c_vec, use_avx2);
                                        } else {
                                                FINT shls[2] = {ish, jsh};
                                                if (!eval_ipk_packed(
                                                        order, op_id, spherical, use_avx2,
                                                        buf, shls, atm, natm, bas, nbas,
                                                        env, cache)) {
                                                        continue;
                                                }
                                                transpose_buf_to_T(buf_T, buf, nsym,
                                                                   nsym_pad, cop, di, dj);
                                                contract_pair_weights_T(
                                                        c_vec, buf_T, nsym, nsym_pad, cop,
                                                        di, dj, i0, j0, hermitian, use_avx2,
                                                        W + (ptrdiff_t)uniq_bw[0] * w_sb,
                                                        w_sc, w_si, w_sj);
                                        }
                                        for (s = 0; s < nsym; s++) {
                                                c_atom[s] += psign * c_vec[s];
                                        }
                                        any_sp = 1;
                                }
                        } else {
                                int u_i;
                                const int n_ubw_act = init_ubw_needed(
                                        n_ubw, nsym, n_u_cbo, n_act,
                                        active_br, br_to_ubw, ubw_needed, C_atom_w);
                                if (n_ubw_act == 0) continue;
                                for (isp = 0; isp < n_sp; isp++) {
                                        const int ish = sp_i_ptr[isp];
                                        const int jsh = sp_j_ptr[isp];
                                        const int i0 = ao_loc[ish];
                                        const int j0 = ao_loc[jsh];
                                        const int di = ao_loc[ish + 1] - i0;
                                        const int dj = ao_loc[jsh + 1] - j0;
                                        const int ai = bas[ish * BAS_SLOTS + ATOM_OF];
                                        const double psign = (ai == a) ? 1.0 : odd_flip;
                                        int use_buf = !use_sh;
                                        if (use_sh) {
                                                if (!sh_prepare_shell_pair(
                                                        order, op_id, Lmax_sh, ish, jsh, a,
                                                        bas, env, &sh_geom,
                                                        phi_sh, H_sh, sh_sh, use_avx2)) {
                                                        continue;
                                                }
                                                const int lb = bas[ish * BAS_SLOTS + ANG_OF];
                                                const int lk = bas[jsh * BAS_SLOTS + ANG_OF];
                                                if (n_ubw_act > 1) {
                                                        sh_eval_single_block_T(
                                                                order, op_id, lb, lk,
                                                                phi_sh, H_sh, sh_sh,
                                                                buf_T, nsym_pad);
                                                        use_buf = 1;
                                                } else {
                                                        for (u_i = 0; u_i < n_ubw; u_i++) {
                                                                if (!ubw_needed[u_i]) continue;
                                                                sh_contract_single_w(
                                                                        order, op_id, lb, lk,
                                                                        di, dj, i0, j0, hermitian,
                                                                        W + (ptrdiff_t)uniq_bw[u_i] * w_sb,
                                                                        w_sc, w_si, w_sj,
                                                                        phi_sh, H_sh, sh_sh,
                                                                        c_vec, use_avx2);
                                                                double *dst_c = C_atom_w + (size_t)u_i * nsym;
                                                                for (s = 0; s < nsym; s++) {
                                                                        dst_c[s] += psign * c_vec[s];
                                                                }
                                                        }
                                                }
                                        } else {
                                                FINT shls[2] = {ish, jsh};
                                                if (!eval_ipk_packed(
                                                        order, op_id, spherical, use_avx2,
                                                        buf, shls, atm, natm, bas, nbas,
                                                        env, cache)) {
                                                        continue;
                                                }
                                                transpose_buf_to_T(buf_T, buf, nsym,
                                                                   nsym_pad, cop, di, dj);
                                        }
                                        if (use_buf) {
                                                for (u_i = 0; u_i < n_ubw; u_i++) {
                                                        if (!ubw_needed[u_i]) continue;
                                                        contract_pair_weights_T(
                                                                c_vec, buf_T, nsym, nsym_pad,
                                                                cop, di, dj, i0, j0,
                                                                hermitian, use_avx2,
                                                                W + (ptrdiff_t)uniq_bw[u_i] * w_sb,
                                                                w_sc, w_si, w_sj);
                                                        double *dst_c = C_atom_w + (size_t)u_i * nsym;
                                                        for (s = 0; s < nsym; s++) {
                                                                dst_c[s] += psign * c_vec[s];
                                                        }
                                                }
                                        }
                                        any_sp = 1;
                                }
                        }
                        if (!any_sp) continue;

                        scatter_pos_mode0(
                                order, nsym, acc_len, a, b, natm, B_out, B_red,
                                &um, n_act, active_br, cbo_prod,
                                n_ubw, (B_w == 1), br_to_ubw, c_atom, C_atom_w,
                                G, grp_of_br, map_v_compact, u_vary_ptr,
                                M_grp, P_grp, cnt_grp, nz_g, out_loc);
                } else if (mode == 1) {
                        int s, any_sp = 0;
                        size_t isp;
                        for (s = 0; s < nsym; s++) c_atom[s] = 0.0;
                        for (isp = 0; isp < n_sp; isp++) {
                                const int ish = sp_i_ptr[isp];
                                const int jsh = sp_j_ptr[isp];
                                const int i0 = ao_loc[ish];
                                const int j0 = ao_loc[jsh];
                                const int di = ao_loc[ish + 1] - i0;
                                const int dj = ao_loc[jsh + 1] - j0;
                                const int ai = bas[ish * BAS_SLOTS + ATOM_OF];
                                const double psign = (ai == a) ? 1.0 : odd_flip;
                                if (use_sh) {
                                        if (!sh_prepare_shell_pair(
                                                order, op_id, Lmax_sh, ish, jsh, a,
                                                bas, env, &sh_geom,
                                                phi_sh, H_sh, sh_sh, use_avx2)) {
                                                continue;
                                        }
                                        sh_contract_single_w(
                                                order, op_id,
                                                bas[ish * BAS_SLOTS + ANG_OF],
                                                bas[jsh * BAS_SLOTS + ANG_OF],
                                                di, dj, i0, j0, hermitian,
                                                W, w_sc, w_si, w_sj,
                                                phi_sh, H_sh, sh_sh,
                                                c_vec, use_avx2);
                                } else {
                                        FINT shls[2] = {ish, jsh};
                                        if (!eval_ipk_packed(
                                                order, op_id, spherical, use_avx2,
                                                buf, shls, atm, natm, bas, nbas,
                                                env, cache)) {
                                                continue;
                                        }
                                        transpose_buf_to_T(buf_T, buf, nsym,
                                                           nsym_pad, cop, di, dj);
                                        contract_pair_weights_T(
                                                c_vec, buf_T, nsym, nsym_pad, cop,
                                                di, dj, i0, j0, hermitian, use_avx2,
                                                W, w_sc, w_si, w_sj);
                                }
                                for (s = 0; s < nsym; s++) {
                                        c_atom[s] += psign * c_vec[s];
                                }
                                any_sp = 1;
                        }
                        if (!any_sp) continue;

                        scatter_pos_mode1(
                                order, nvec, acc_len, a, b, natm, B_out, B_red,
                                &um, n_act, active_br, cbo_prod,
                                us, map_us, c_atom, out_loc);
                } else {
                        /* Mode 2: !w_c_bo (W varies with bo). */
                        size_t isp;
                        for (isp = 0; isp < n_sp; isp++) {
                                const int ish = sp_i_ptr[isp];
                                const int jsh = sp_j_ptr[isp];
                                const int i0 = ao_loc[ish];
                                const int j0 = ao_loc[jsh];
                                const int di = ao_loc[ish + 1] - i0;
                                const int dj = ao_loc[jsh + 1] - j0;
                                const int ai = bas[ish * BAS_SLOTS + ATOM_OF];
                                const double psign = (ai == a) ? 1.0 : odd_flip;
                                if (use_sh) {
                                        if (!sh_prepare_shell_pair(
                                                order, op_id, Lmax_sh, ish, jsh, a,
                                                bas, env, &sh_geom,
                                                phi_sh, H_sh, sh_sh, use_avx2)) {
                                                continue;
                                        }
                                        sh_eval_single_block_T(
                                                order, op_id,
                                                bas[ish * BAS_SLOTS + ANG_OF],
                                                bas[jsh * BAS_SLOTS + ANG_OF],
                                                phi_sh, H_sh, sh_sh,
                                                buf_T, nsym_pad);
                                } else {
                                        FINT shls[2] = {ish, jsh};
                                        if (!eval_ipk_packed(
                                                order, op_id, spherical, use_avx2,
                                                buf, shls, atm, natm, bas, nbas,
                                                env, cache)) {
                                                continue;
                                        }
                                        transpose_buf_to_T(buf_T, buf, nsym, nsym_pad,
                                                           cop, di, dj);
                                }

                                if (n_u_vary == 0 && order >= 2 &&
                                    B_out >= 8 && n_act <= 64) {
                                        const size_t m_tot = (size_t)cop * di * dj;
                                        precontract_buf_eff(
                                                order, nsym_pad, m_tot, n_act, cbo_stride,
                                                psign, buf_T, cbo_prod,
                                                &buf_eff, &buf_eff_cap);
                                        int bo, ia;
                                        for (bo = 0; bo < B_out; bo++) {
                                                double fi0 = 0.0, fi1 = 0.0, fi2 = 0.0;
                                                for (ia = 0; ia < n_act; ia++) {
                                                        const int br = active_br[ia];
                                                        const size_t flat = (size_t)bo * B_red + br;
                                                        const int bw = (map_W == NULL) ? 0 : map_W[flat];
                                                        contract_pair_weights_T(
                                                                c_vec,
                                                                buf_eff + (size_t)ia * m_tot * 4,
                                                                3, 4, cop, di, dj, i0, j0,
                                                                hermitian, use_avx2,
                                                                W + (ptrdiff_t)bw * w_sb,
                                                                w_sc, w_si, w_sj);
                                                        fi0 += c_vec[0];
                                                        fi1 += c_vec[1];
                                                        fi2 += c_vec[2];
                                                }
                                                if (fi0 != 0.0 || fi1 != 0.0 || fi2 != 0.0) {
                                                        double *oi = out_loc + ((size_t)bo * natm + a) * 3;
                                                        double *oj = out_loc + ((size_t)bo * natm + b) * 3;
                                                        oi[0] += fi0; oi[1] += fi1; oi[2] += fi2;
                                                        oj[0] -= fi0; oj[1] -= fi1; oj[2] -= fi2;
                                                }
                                        }
                                } else {
                                        int prev_bw = -1;
                                        int bo, ia;
                                        for (bo = 0; bo < B_out; bo++) {
                                                double fi0 = 0.0, fi1 = 0.0, fi2 = 0.0;
                                                for (ia = 0; ia < n_act; ia++) {
                                                        const int br = (n_u_cbo > 0) ? active_br[ia] : ia;
                                                        const size_t flat = (size_t)bo * B_red + br;
                                                        if (!load_vary_du(&um, us, map_us, flat,
                                                                          a, b, natm, du)) {
                                                                continue;
                                                        }
                                                        const int bw = (map_W == NULL)
                                                                     ? 0 : map_W[flat];
                                                        if (bw != prev_bw) {
                                                                contract_pair_weights_T(
                                                                        c_vec, buf_T, nsym, nsym_pad,
                                                                        cop, di, dj, i0, j0,
                                                                        hermitian, use_avx2,
                                                                        W + (ptrdiff_t)bw * w_sb,
                                                                        w_sc, w_si, w_sj);
                                                                prev_bw = bw;
                                                        }
                                                        const double *cp = (n_u_cbo > 0)
                                                                         ? (cbo_prod + (size_t)ia * cbo_stride)
                                                                         : NULL;
                                                        combine_u_sym_prod(nvec, n_u_cbo, cbo_stride, cp, du, acc);
                                                        contract_sym_grad(order, c_vec, acc, f);
                                                        fi0 += psign * f[0];
                                                        fi1 += psign * f[1];
                                                        fi2 += psign * f[2];
                                                }
                                                if (fi0 != 0.0 || fi1 != 0.0 || fi2 != 0.0) {
                                                        double *oi = out_loc + ((size_t)bo * natm + a) * 3;
                                                        double *oj = out_loc + ((size_t)bo * natm + b) * 3;
                                                        oi[0] += fi0; oi[1] += fi1; oi[2] += fi2;
                                                        oj[0] -= fi0; oj[1] -= fi1; oj[2] -= fi2;
                                                }
                                        }
                                }
                        }
                }
        }

        if (nthreads > 1) {
#pragma omp critical
                {
                        add_vec(out, out_loc, out_len, use_avx2);
                }
                free(out_loc);
        }
        free(buf_eff);
        free(nz_g);
        free(cnt_grp);
        free(P_grp);
        free(M_grp);
        free(ubw_needed);
        free(C_atom_w);
        free(cbo_prod);
        free(active_br);
        free(sp_j_buf);
        free(sp_i_buf);
        free(buf_T);
        free(buf);
        free(cache);
}

        if (owns_map_v_compact) {
                free((void *)map_v_compact);
        }
        free(grp_of_br);
        free(br_to_ubw);
        free(uniq_bw);
        free_atom_pair_groups(&apg);
}

/* =========================================================================
 * Direct atom-pair-hoisted AO contraction (orders k = 1..4)
 * ========================================================================= */

void GTOint2c_ao_contract(
        int order, int op_id, int spherical, int hermitian,
        double *out,
        int B_out, int B_red,
        const double *const *us,
        const int *const *map_us,
        const int *pairs, int npairs,
        int *ao_loc,
        int *atm, int natm,
        int *bas, int nbas,
        double *env)
{
        if (nbas == 0 || natm <= 1 || B_out == 0 || B_red == 0) {
                return;
        }

        AtomPairGroups apg;
        build_atom_pair_groups(&apg, pairs, npairs, hermitian, bas, nbas, natm);
        if (apg.n_ap == 0) {
                free_atom_pair_groups(&apg);
                return;
        }

        const int use_avx2 = sh_cpu_has_avx2_fma();
        const int use_sh = sh_int2c_supported(spherical, op_id, order, bas, nbas);
        const int Lmax_sh = use_sh ? (2 * max_shell_ang(bas, nbas) + op_id) : 0;
        const int nsym = SYM_COUNT[order];
        const int nsym_pad = SYM_PAD[order];
        const int cop = OP_COP[op_id];
        const size_t nao = (size_t)ao_loc[nbas];
        const size_t nao2 = nao * nao;
        const int max_d = max_shell_dim(ao_loc, nbas);
        const size_t ao_buf_thresh = SINGLE_AO_BUF_THRESH[order];
        const size_t buf_size = use_sh ? 0 : (size_t)nsym * cop * max_d * max_d;
        const size_t buf_T_size = (!use_sh || (size_t)B_out >= ao_buf_thresh)
                                ? (size_t)cop * max_d * max_d * nsym_pad
                                : 0;
        const size_t cache_size = use_sh
                                ? 0
                                : ipk_max_cache_size(
                                        order, op_id, spherical, atm, natm,
                                        bas, nbas, env);
        const double sign = (order & 1) ? -1.0 : 1.0;

        UMapAnalysis um;
        analyze_u_maps(&um, order, map_us, B_out, B_red);
        const int n_u_cbo = um.n_u_cbo;
        const int cbo_stride = um.cbo_stride;

        const int factored_br = (um.n_u_vary == 1 && B_red > 1);
        int G = 1;
        int *grp_of_br = NULL;
        const int *map_v_compact = NULL;
        int owns_map_v_compact = 0;
        const double *u_vary_ptr = NULL;
        if (factored_br) {
                const int rv = um.vary_idx[0];
                u_vary_ptr = us[rv];
                factor_br_groups(map_us[rv], B_out, B_red,
                                 &G, &grp_of_br,
                                 &map_v_compact, &owns_map_v_compact);
        }

        const int max_sh_atm = max_shells_per_atom(&apg);
        const size_t sp_cap = apg.use_csr
                            ? (size_t)2 * max_sh_atm * max_sh_atm
                            : 0;

#pragma omp parallel
{
        double *cache = cache_size ? (double *)malloc(sizeof(double) * cache_size) : NULL;
        double *buf = buf_size ? (double *)malloc(sizeof(double) * buf_size) : NULL;
        double *buf_T = buf_T_size ? (double *)malloc(sizeof(double) * buf_T_size) : NULL;
        int *sp_i_buf = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;
        int *sp_j_buf = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;

        int *active_br = (n_u_cbo > 0)
                       ? (int *)malloc(sizeof(int) * (size_t)B_red)
                       : NULL;
        double *cbo_prod = (n_u_cbo > 0)
                         ? (double *)malloc(sizeof(double) * (size_t)B_red * cbo_stride)
                         : NULL;

        double *P_grp = (factored_br && n_u_cbo > 0)
                      ? (double *)malloc(sizeof(double) * (size_t)G * cbo_stride)
                      : NULL;
        int *cnt_grp = (factored_br && n_u_cbo == 0)
                     ? (int *)malloc(sizeof(int) * (size_t)G)
                     : NULL;
        int *nz_g = factored_br ? (int *)malloc(sizeof(int) * (size_t)G) : NULL;

        size_t nz_cap = (size_t)(B_out < 256 ? B_out : 256);
        int *nz_bo = (int *)malloc(sizeof(int) * nz_cap);
        double *nz_T = (double *)malloc(sizeof(double) * nz_cap * nsym_pad);

        double phi_sh[5][TAD_SH_MAX_NRAD];
        double H_sh[TAD_SH_MAX_NGAM][5];
        double sh_sh[9][17];
        double T_scaled[MAX_NSYM_PAD];
        size_t ap;

#pragma omp for schedule(dynamic, 4)
        for (ap = 0; ap < apg.n_ap; ap++) {
                const int a = apg.ap_a[ap];
                const int b = apg.ap_b[ap];

                const int n_act = filter_active_br(
                        &um, B_red, us, map_us, a, b, natm, active_br, cbo_prod);
                if (n_act == 0) continue;

                const size_t n_nz_bo = build_ao_nz_bo(
                        order, nsym, nsym_pad, sign, a, b, natm, B_out, B_red,
                        &um, n_act, active_br, cbo_prod,
                        factored_br, G, grp_of_br, map_v_compact, u_vary_ptr,
                        us, map_us, P_grp, cnt_grp, nz_g,
                        &nz_bo, &nz_T, &nz_cap);
                if (n_nz_bo == 0) continue;

                const int *sp_i_ptr = NULL;
                const int *sp_j_ptr = NULL;
                const size_t n_sp = get_atom_pair_shells(
                        &apg, ap, hermitian, sp_i_buf, sp_j_buf,
                        &sp_i_ptr, &sp_j_ptr);
                SHAtomPairGeom sh_geom = {0.0, 0.0, 0.0, 0.0, 0};
                if (use_sh) {
                        sh_init_atom_pair_geom(&sh_geom, a, b, atm, env);
                }
                size_t isp, iz;
                int s;
                for (isp = 0; isp < n_sp; isp++) {
                        const int ish = sp_i_ptr[isp];
                        const int jsh = sp_j_ptr[isp];
                        const int i0 = ao_loc[ish];
                        const int j0 = ao_loc[jsh];
                        const int di = ao_loc[ish + 1] - i0;
                        const int dj = ao_loc[jsh + 1] - j0;
                        const int ai = bas[ish * BAS_SLOTS + ATOM_OF];
                        const int flip_pair = (ai != a && (order & 1));
                        if (use_sh) {
                                if (!sh_prepare_shell_pair(
                                        order, op_id, Lmax_sh, ish, jsh, a,
                                        bas, env, &sh_geom,
                                        phi_sh, H_sh, sh_sh, use_avx2)) {
                                        continue;
                                }
                                const int lb = bas[ish * BAS_SLOTS + ANG_OF];
                                const int lk = bas[jsh * BAS_SLOTS + ANG_OF];
                                if (n_nz_bo < ao_buf_thresh) {
                                        sh_accum_single_ao(
                                                order, op_id, lb, lk,
                                                di, dj, i0, j0, nao, nao2, out,
                                                nz_bo, nz_T, n_nz_bo, nsym_pad, flip_pair,
                                                phi_sh, H_sh, sh_sh);
                                        continue;
                                }
                                sh_eval_single_block_T(
                                        order, op_id, lb, lk,
                                        phi_sh, H_sh, sh_sh,
                                        buf_T, nsym_pad);
                        } else {
                                FINT shls[2] = {ish, jsh};
                                if (!eval_ipk_packed(
                                        order, op_id, spherical, use_avx2,
                                        buf, shls, atm, natm, bas, nbas, env, cache)) {
                                        continue;
                                }
                                transpose_buf_to_T(buf_T, buf, nsym, nsym_pad,
                                                   cop, di, dj);
                        }
                        for (iz = 0; iz < n_nz_bo; iz++) {
                                const double *tptr = nz_T + iz * nsym_pad;
                                const double *tuse = tptr;
                                if (flip_pair) {
                                        for (s = 0; s < nsym; s++) T_scaled[s] = -tptr[s];
                                        for (; s < nsym_pad; s++) T_scaled[s] = 0.0;
                                        tuse = T_scaled;
                                }
                                double *out_bo = out + (size_t)nz_bo[iz] * cop * nao2;
                                accum_ao_block(out_bo, nao, nao2, buf_T, tuse,
                                               nsym, nsym_pad, cop,
                                               di, dj, i0, j0, use_avx2);
                        }
                }
        }

        free(nz_T);
        free(nz_bo);
        free(nz_g);
        free(cnt_grp);
        free(P_grp);
        free(cbo_prod);
        free(active_br);
        free(sp_j_buf);
        free(sp_i_buf);
        free(buf_T);
        free(buf);
        free(cache);
}

        if (owns_map_v_compact) {
                free((void *)map_v_compact);
        }
        free(grp_of_br);
        free_atom_pair_groups(&apg);

        if (hermitian) {
                size_t m;
                const size_t nmats = (size_t)B_out * cop;
                for (m = 0; m < nmats; m++) {
                        NPdsymm_triu(nao, out + m * nao2, HERMITIAN);
                }
        }
}

/* =========================================================================
 * Fused canonical-triangle (ish < jsh) S+D / S+D+Q position & AO contractions
 * ========================================================================= */

typedef struct {
        int bws;
        int bwd;
        int bwq;
        int br;
} MomentsBwKey;

static int cmp_moments_bw_key(const void *p1, const void *p2)
{
        const MomentsBwKey *x = (const MomentsBwKey *)p1;
        const MomentsBwKey *y = (const MomentsBwKey *)p2;
        if (x->bws != y->bws) return (x->bws < y->bws) ? -1 : 1;
        if (x->bwd != y->bwd) return (x->bwd < y->bwd) ? -1 : 1;
        if (x->bwq != y->bwq) return (x->bwq < y->bwq) ? -1 : 1;
        return (x->br < y->br) ? -1 : (x->br > y->br);
}

static void dedup_moments_bw_row(
        const double *WS, const int *map_WS, int B_ws,
        const double *WD, const int *map_WD, int B_wd,
        const double *WQ, const int *map_WQ, int B_wq,
        int B_red,
        int *out_n_ubw,
        int **out_ubws, int **out_ubwd, int **out_ubwq,
        int **out_br_to_ubw)
{
        int *br_to_ubw = (int *)malloc(sizeof(int) * (size_t)B_red);
        int br;
        const int trivial =
                (WS == NULL || B_ws <= 1 || map_WS == NULL) &&
                (WD == NULL || B_wd <= 1 || map_WD == NULL) &&
                (WQ == NULL || B_wq <= 1 || map_WQ == NULL);
        if (trivial) {
                int *us = (int *)calloc(1, sizeof(int));
                int *ud = (int *)calloc(1, sizeof(int));
                int *uq = (int *)calloc(1, sizeof(int));
                for (br = 0; br < B_red; br++) br_to_ubw[br] = 0;
                *out_n_ubw = 1;
                *out_ubws = us;
                *out_ubwd = ud;
                *out_ubwq = uq;
                *out_br_to_ubw = br_to_ubw;
                return;
        }
        MomentsBwKey *keys = (MomentsBwKey *)malloc(sizeof(MomentsBwKey) * (size_t)B_red);
        for (br = 0; br < B_red; br++) {
                keys[br].bws = (WS != NULL && map_WS != NULL) ? map_WS[br] : 0;
                keys[br].bwd = (WD != NULL && map_WD != NULL) ? map_WD[br] : 0;
                keys[br].bwq = (WQ != NULL && map_WQ != NULL) ? map_WQ[br] : 0;
                keys[br].br = br;
        }
        qsort(keys, (size_t)B_red, sizeof(MomentsBwKey), cmp_moments_bw_key);
        int *us = (int *)malloc(sizeof(int) * (size_t)B_red);
        int *ud = (int *)malloc(sizeof(int) * (size_t)B_red);
        int *uq = (int *)malloc(sizeof(int) * (size_t)B_red);
        int n_u = 0;
        for (br = 0; br < B_red; br++) {
                if (br == 0 ||
                    keys[br].bws != keys[br - 1].bws ||
                    keys[br].bwd != keys[br - 1].bwd ||
                    keys[br].bwq != keys[br - 1].bwq) {
                        us[n_u] = keys[br].bws;
                        ud[n_u] = keys[br].bwd;
                        uq[n_u] = keys[br].bwq;
                        n_u++;
                }
                br_to_ubw[keys[br].br] = n_u - 1;
        }
        free(keys);
        *out_n_ubw = n_u;
        *out_ubws = us;
        *out_ubwd = ud;
        *out_ubwq = uq;
        *out_br_to_ubw = br_to_ubw;
}

/*
 * Contract a precomputed canonical-triangle moments derivative buffer
 * buf_M[m_cop * di * dj, nsym_pad] (from sh_eval_moments_buf_T) against
 * arbitrary strided (WS, WD, WQ) weight slices, skipping any NULL weight.
 *
 * buf_M layout (all blocks C-order (i, j) with inner stride nsym_pad):
 *   offset  0 * dij_s : S_ij   (contracted against WS[i,j] + WS[j,i])
 *   offset  1 * dij_s : D_ij   (3 comps, contracted against WD[c, i, j])
 *   offset  4 * dij_s : D_ji^T (3 comps, contracted against WD[c, j, i])
 *   offset  7 * dij_s : Q_ij   (6 comps, contracted against WQ[c, i, j])
 *   offset 13 * dij_s : Q_ji^T (6 comps, contracted against WQ[c, j, i])
 */
static void contract_moments_buf_T_scalar(
        double c_vec[MAX_NSYM_PAD],
        const double *buf_M, int max_order,
        int nsym, int nsym_pad,
        int di, int dj, int i0, int j0,
        const double *WS, ptrdiff_t ws_si, ptrdiff_t ws_sj,
        const double *WD, ptrdiff_t wd_sc, ptrdiff_t wd_si, ptrdiff_t wd_sj,
        const double *WQ, ptrdiff_t wq_sc, ptrdiff_t wq_si, ptrdiff_t wq_sj)
{
        int i, j, c, s;
        const size_t dij_s = (size_t)di * (size_t)dj * (size_t)nsym_pad;
        for (s = 0; s < nsym_pad; s++) c_vec[s] = 0.0;

        if (WS != NULL) {
                const double *bptr = buf_M;
                for (i = 0; i < di; i++) {
                        const ptrdiff_t ii = i0 + i;
                        for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                const ptrdiff_t jj = j0 + j;
                                const double w = WS[ii * ws_si + jj * ws_sj] +
                                                 WS[jj * ws_si + ii * ws_sj];
                                for (s = 0; s < nsym; s++) {
                                        c_vec[s] += w * bptr[s];
                                }
                        }
                }
        }
        if (WD != NULL) {
                const double *b_ij = buf_M + 1 * dij_s;
                const double *b_ji = buf_M + 4 * dij_s;
                for (c = 0; c < 3; c++) {
                        const double *wc = WD + c * wd_sc;
                        const double *bptr = b_ij + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                const double *wrow = wc + (i0 + i) * wd_si + j0 * wd_sj;
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        const double w = wrow[j * wd_sj];
                                        for (s = 0; s < nsym; s++) {
                                                c_vec[s] += w * bptr[s];
                                        }
                                }
                        }
                        bptr = b_ji + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                const double *wcol = wc + (i0 + i) * wd_sj + j0 * wd_si;
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        const double w = wcol[j * wd_si];
                                        for (s = 0; s < nsym; s++) {
                                                c_vec[s] += w * bptr[s];
                                        }
                                }
                        }
                }
        }
        if (max_order == 2 && WQ != NULL) {
                const double *b_ij = buf_M + 7 * dij_s;
                const double *b_ji = buf_M + 13 * dij_s;
                for (c = 0; c < 6; c++) {
                        const double *wc = WQ + c * wq_sc;
                        const double *bptr = b_ij + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                const double *wrow = wc + (i0 + i) * wq_si + j0 * wq_sj;
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        const double w = wrow[j * wq_sj];
                                        for (s = 0; s < nsym; s++) {
                                                c_vec[s] += w * bptr[s];
                                        }
                                }
                        }
                        bptr = b_ji + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                const double *wcol = wc + (i0 + i) * wq_sj + j0 * wq_si;
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        const double w = wcol[j * wq_si];
                                        for (s = 0; s < nsym; s++) {
                                                c_vec[s] += w * bptr[s];
                                        }
                                }
                        }
                }
        }
}

#if TAD_HAVE_AVX2_DISPATCH
#define MOM_CONTRACT_AVX2_LOOP(STEP, FMADD_BODY) do { \
        const size_t dij_s = (size_t)di * (size_t)dj * (size_t)(STEP); \
        if (WS != NULL) { \
                const double *bptr = buf_M; \
                for (i = 0; i < di; i++) { \
                        const ptrdiff_t ii = i0 + i; \
                        for (j = 0; j < dj; j++, bptr += (STEP)) { \
                                const ptrdiff_t jj = j0 + j; \
                                __m256d vw = _mm256_set1_pd( \
                                        WS[ii * ws_si + jj * ws_sj] + \
                                        WS[jj * ws_si + ii * ws_sj]); \
                                FMADD_BODY; \
                        } \
                } \
        } \
        if (WD != NULL) { \
                const double *b_ij = buf_M + 1 * dij_s; \
                const double *b_ji = buf_M + 4 * dij_s; \
                for (c = 0; c < 3; c++) { \
                        const double *wc = WD + c * wd_sc; \
                        const double *bptr = b_ij + (size_t)c * dij_s; \
                        for (i = 0; i < di; i++) { \
                                const double *wrow = wc + (i0 + i) * wd_si + j0 * wd_sj; \
                                for (j = 0; j < dj; j++, bptr += (STEP)) { \
                                        __m256d vw = _mm256_set1_pd(wrow[j * wd_sj]); \
                                        FMADD_BODY; \
                                } \
                        } \
                        bptr = b_ji + (size_t)c * dij_s; \
                        for (i = 0; i < di; i++) { \
                                const double *wcol = wc + (i0 + i) * wd_sj + j0 * wd_si; \
                                for (j = 0; j < dj; j++, bptr += (STEP)) { \
                                        __m256d vw = _mm256_set1_pd(wcol[j * wd_si]); \
                                        FMADD_BODY; \
                                } \
                        } \
                } \
        } \
        if (max_order == 2 && WQ != NULL) { \
                const double *b_ij = buf_M + 7 * dij_s; \
                const double *b_ji = buf_M + 13 * dij_s; \
                for (c = 0; c < 6; c++) { \
                        const double *wc = WQ + c * wq_sc; \
                        const double *bptr = b_ij + (size_t)c * dij_s; \
                        for (i = 0; i < di; i++) { \
                                const double *wrow = wc + (i0 + i) * wq_si + j0 * wq_sj; \
                                for (j = 0; j < dj; j++, bptr += (STEP)) { \
                                        __m256d vw = _mm256_set1_pd(wrow[j * wq_sj]); \
                                        FMADD_BODY; \
                                } \
                        } \
                        bptr = b_ji + (size_t)c * dij_s; \
                        for (i = 0; i < di; i++) { \
                                const double *wcol = wc + (i0 + i) * wq_sj + j0 * wq_si; \
                                for (j = 0; j < dj; j++, bptr += (STEP)) { \
                                        __m256d vw = _mm256_set1_pd(wcol[j * wq_si]); \
                                        FMADD_BODY; \
                                } \
                        } \
                } \
        } \
} while (0)

static __attribute__((noinline, target("avx2,fma")))
void contract_moments_buf_T_avx2(
        double c_vec[MAX_NSYM_PAD],
        const double *buf_M, int max_order,
        int nsym_pad,
        int di, int dj, int i0, int j0,
        const double *WS, ptrdiff_t ws_si, ptrdiff_t ws_sj,
        const double *WD, ptrdiff_t wd_sc, ptrdiff_t wd_si, ptrdiff_t wd_sj,
        const double *WQ, ptrdiff_t wq_sc, ptrdiff_t wq_si, ptrdiff_t wq_sj)
{
        int i, j, c;
        if (nsym_pad == 4) {
                __m256d a0 = _mm256_setzero_pd();
                MOM_CONTRACT_AVX2_LOOP(4, {
                        a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr), a0);
                });
                _mm256_storeu_pd(c_vec, a0);
        } else if (nsym_pad == 8) {
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                MOM_CONTRACT_AVX2_LOOP(8, {
                        a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr), a0);
                        a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 4), a1);
                });
                _mm256_storeu_pd(c_vec, a0);
                _mm256_storeu_pd(c_vec + 4, a1);
        } else if (nsym_pad == 12) {
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd();
                MOM_CONTRACT_AVX2_LOOP(12, {
                        a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr), a0);
                        a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 4), a1);
                        a2 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 8), a2);
                });
                _mm256_storeu_pd(c_vec, a0);
                _mm256_storeu_pd(c_vec + 4, a1);
                _mm256_storeu_pd(c_vec + 8, a2);
        } else {
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd();
                __m256d a3 = _mm256_setzero_pd();
                MOM_CONTRACT_AVX2_LOOP(16, {
                        a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr), a0);
                        a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 4), a1);
                        a2 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 8), a2);
                        a3 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(bptr + 12), a3);
                });
                _mm256_storeu_pd(c_vec, a0);
                _mm256_storeu_pd(c_vec + 4, a1);
                _mm256_storeu_pd(c_vec + 8, a2);
                _mm256_storeu_pd(c_vec + 12, a3);
        }
}
#undef MOM_CONTRACT_AVX2_LOOP
#endif

static inline void contract_moments_buf_T(
        double c_vec[MAX_NSYM_PAD],
        const double *buf_M, int max_order,
        int nsym, int nsym_pad,
        int di, int dj, int i0, int j0,
        const double *WS, ptrdiff_t ws_si, ptrdiff_t ws_sj,
        const double *WD, ptrdiff_t wd_sc, ptrdiff_t wd_si, ptrdiff_t wd_sj,
        const double *WQ, ptrdiff_t wq_sc, ptrdiff_t wq_si, ptrdiff_t wq_sj,
        int use_avx2)
{
#if TAD_HAVE_AVX2_DISPATCH
        if (use_avx2) {
                contract_moments_buf_T_avx2(
                        c_vec, buf_M, max_order, nsym_pad, di, dj, i0, j0,
                        WS, ws_si, ws_sj,
                        WD, wd_sc, wd_si, wd_sj,
                        WQ, wq_sc, wq_si, wq_sj);
                return;
        }
#else
        (void)use_avx2;
#endif
        contract_moments_buf_T_scalar(
                c_vec, buf_M, max_order, nsym, nsym_pad, di, dj, i0, j0,
                WS, ws_si, ws_sj,
                WD, wd_sc, wd_si, wd_sj,
                WQ, wq_sc, wq_si, wq_sj);
}

/*
 * Scatter one (bo, T_pad) contraction of buf_M into direct (ish, jsh) and
 * mirror (jsh, ish) F-order AO blocks of out_s_bo, out_d_bo, out_q_bo.
 */
static void accum_moments_ao_buf_T_scalar(
        double *out_s_bo, double *out_d_bo, double *out_q_bo,
        size_t nao, size_t nao2,
        const double *buf_M, int max_order,
        const double *T_pad, int nsym, int nsym_pad,
        int di, int dj, int i0, int j0)
{
        int i, j, c, s;
        const size_t dij_s = (size_t)di * (size_t)dj * (size_t)nsym_pad;

        if (out_s_bo != NULL) {
                const double *bptr = buf_M;
                for (i = 0; i < di; i++) {
                        const size_t ii = (size_t)(i0 + i);
                        double *mcol = out_s_bo + ii * nao + j0;
                        for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                double sum = 0.0;
                                for (s = 0; s < nsym; s++) sum += T_pad[s] * bptr[s];
                                out_s_bo[(size_t)(j0 + j) * nao + ii] = sum;
                                mcol[j] = sum;
                        }
                }
        }
        if (out_d_bo != NULL) {
                const double *b_ij = buf_M + 1 * dij_s;
                const double *b_ji = buf_M + 4 * dij_s;
                for (c = 0; c < 3; c++) {
                        double *dc = out_d_bo + (size_t)c * nao2;
                        const double *bptr = b_ij + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                const size_t ii = (size_t)(i0 + i);
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        double sum = 0.0;
                                        for (s = 0; s < nsym; s++) sum += T_pad[s] * bptr[s];
                                        dc[(size_t)(j0 + j) * nao + ii] = sum;
                                }
                        }
                        bptr = b_ji + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                double *mcol = dc + (size_t)(i0 + i) * nao + j0;
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        double sum = 0.0;
                                        for (s = 0; s < nsym; s++) sum += T_pad[s] * bptr[s];
                                        mcol[j] = sum;
                                }
                        }
                }
        }
        if (max_order == 2 && out_q_bo != NULL) {
                const double *b_ij = buf_M + 7 * dij_s;
                const double *b_ji = buf_M + 13 * dij_s;
                for (c = 0; c < 6; c++) {
                        double *qc = out_q_bo + (size_t)c * nao2;
                        const double *bptr = b_ij + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                const size_t ii = (size_t)(i0 + i);
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        double sum = 0.0;
                                        for (s = 0; s < nsym; s++) sum += T_pad[s] * bptr[s];
                                        qc[(size_t)(j0 + j) * nao + ii] = sum;
                                }
                        }
                        bptr = b_ji + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                double *mcol = qc + (size_t)(i0 + i) * nao + j0;
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        double sum = 0.0;
                                        for (s = 0; s < nsym; s++) sum += T_pad[s] * bptr[s];
                                        mcol[j] = sum;
                                }
                        }
                }
        }
}

#if TAD_HAVE_AVX2_DISPATCH
#define MOM_DOT_AVX2(OUT_VAL, PTR) do { \
        __m256d _s = _mm256_mul_pd(t0, _mm256_loadu_pd((PTR))); \
        if (nsym_pad >= 8)  _s = _mm256_fmadd_pd(t1, _mm256_loadu_pd((PTR) + 4), _s); \
        if (nsym_pad >= 12) _s = _mm256_fmadd_pd(t2, _mm256_loadu_pd((PTR) + 8), _s); \
        if (nsym_pad >= 16) _s = _mm256_fmadd_pd(t3, _mm256_loadu_pd((PTR) + 12), _s); \
        __m128d _lo = _mm256_castpd256_pd128(_s); \
        __m128d _hi = _mm256_extractf128_pd(_s, 1); \
        __m128d _s2 = _mm_add_pd(_lo, _hi); \
        __m128d _s1 = _mm_add_sd(_s2, _mm_unpackhi_pd(_s2, _s2)); \
        (OUT_VAL) = _mm_cvtsd_f64(_s1); \
} while (0)

static __attribute__((noinline, target("avx2,fma")))
void accum_moments_ao_buf_T_avx2(
        double *out_s_bo, double *out_d_bo, double *out_q_bo,
        size_t nao, size_t nao2,
        const double *buf_M, int max_order,
        const double *T_pad, int nsym_pad,
        int di, int dj, int i0, int j0)
{
        int i, j, c;
        const size_t dij_s = (size_t)di * (size_t)dj * (size_t)nsym_pad;
        const __m256d t0 = _mm256_loadu_pd(T_pad);
        const __m256d t1 = (nsym_pad >= 8)  ? _mm256_loadu_pd(T_pad + 4)  : _mm256_setzero_pd();
        const __m256d t2 = (nsym_pad >= 12) ? _mm256_loadu_pd(T_pad + 8)  : _mm256_setzero_pd();
        const __m256d t3 = (nsym_pad >= 16) ? _mm256_loadu_pd(T_pad + 12) : _mm256_setzero_pd();

        if (out_s_bo != NULL) {
                const double *bptr = buf_M;
                for (i = 0; i < di; i++) {
                        const size_t ii = (size_t)(i0 + i);
                        double *mcol = out_s_bo + ii * nao + j0;
                        for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                double sum;
                                MOM_DOT_AVX2(sum, bptr);
                                out_s_bo[(size_t)(j0 + j) * nao + ii] = sum;
                                mcol[j] = sum;
                        }
                }
        }
        if (out_d_bo != NULL) {
                const double *b_ij = buf_M + 1 * dij_s;
                const double *b_ji = buf_M + 4 * dij_s;
                for (c = 0; c < 3; c++) {
                        double *dc = out_d_bo + (size_t)c * nao2;
                        const double *bptr = b_ij + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                const size_t ii = (size_t)(i0 + i);
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        double sum;
                                        MOM_DOT_AVX2(sum, bptr);
                                        dc[(size_t)(j0 + j) * nao + ii] = sum;
                                }
                        }
                        bptr = b_ji + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                double *mcol = dc + (size_t)(i0 + i) * nao + j0;
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        double sum;
                                        MOM_DOT_AVX2(sum, bptr);
                                        mcol[j] = sum;
                                }
                        }
                }
        }
        if (max_order == 2 && out_q_bo != NULL) {
                const double *b_ij = buf_M + 7 * dij_s;
                const double *b_ji = buf_M + 13 * dij_s;
                for (c = 0; c < 6; c++) {
                        double *qc = out_q_bo + (size_t)c * nao2;
                        const double *bptr = b_ij + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                const size_t ii = (size_t)(i0 + i);
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        double sum;
                                        MOM_DOT_AVX2(sum, bptr);
                                        qc[(size_t)(j0 + j) * nao + ii] = sum;
                                }
                        }
                        bptr = b_ji + (size_t)c * dij_s;
                        for (i = 0; i < di; i++) {
                                double *mcol = qc + (size_t)(i0 + i) * nao + j0;
                                for (j = 0; j < dj; j++, bptr += nsym_pad) {
                                        double sum;
                                        MOM_DOT_AVX2(sum, bptr);
                                        mcol[j] = sum;
                                }
                        }
                }
        }
}
#undef MOM_DOT_AVX2
#endif

static inline void accum_moments_ao_buf_T(
        double *out_s_bo, double *out_d_bo, double *out_q_bo,
        size_t nao, size_t nao2,
        const double *buf_M, int max_order,
        const double *T_pad, int nsym, int nsym_pad,
        int di, int dj, int i0, int j0, int use_avx2)
{
#if TAD_HAVE_AVX2_DISPATCH
        if (use_avx2) {
                accum_moments_ao_buf_T_avx2(
                        out_s_bo, out_d_bo, out_q_bo, nao, nao2,
                        buf_M, max_order, T_pad, nsym_pad, di, dj, i0, j0);
                return;
        }
#else
        (void)use_avx2;
#endif
        accum_moments_ao_buf_T_scalar(
                out_s_bo, out_d_bo, out_q_bo, nao, nao2,
                buf_M, max_order, T_pad, nsym, nsym_pad, di, dj, i0, j0);
}

typedef struct {
        int a;
        int b;
        int i0;
        int j0;
        int di;
        int dj;
        double neg_psign;
        size_t off_M;
} MomSpEntry;

int GTOint2c_moments_pos_contract(
        int order, int max_order,
        double *out,
        const double *WS, ptrdiff_t ws_sb, ptrdiff_t ws_si, ptrdiff_t ws_sj,
        const int *map_WS, int B_ws,
        const double *WD, ptrdiff_t wd_sb, ptrdiff_t wd_sc,
        ptrdiff_t wd_si, ptrdiff_t wd_sj,
        const int *map_WD, int B_wd,
        const double *WQ, ptrdiff_t wq_sb, ptrdiff_t wq_sc,
        ptrdiff_t wq_si, ptrdiff_t wq_sj,
        const int *map_WQ, int B_wq,
        int B_out, int B_red,
        const double *const *us,
        const int *const *map_us,
        const int *pairs, int npairs,
        int *ao_loc,
        int *atm, int natm,
        int *bas, int nbas,
        double *env)
{
        if (!sh_moments_supported(max_order, bas, nbas) ||
            order < 1 || order > MAX_ORDER) {
                return 0;
        }
        if (nbas == 0 || natm <= 1 || B_out == 0 || B_red == 0) {
                return 1;
        }
        if (max_order < 2) {
                WQ = NULL;
                B_wq = 0;
        }
        if (WS == NULL && WD == NULL && WQ == NULL) {
                return 1;
        }

        /* Canonical upper-triangle inter-atomic shell pairs (ish < jsh). */
        AtomPairGroups apg;
        build_atom_pair_groups(&apg, pairs, npairs, /*hermitian=*/1, bas, nbas, natm);
        if (apg.n_ap == 0) {
                free_atom_pair_groups(&apg);
                return 1;
        }

        const int use_avx2 = sh_cpu_has_avx2_fma();
        const int eff_max_order = (max_order == 2 && WQ != NULL) ? 2 : 1;
        const int os_id = (eff_max_order == 2) ? 4 : 3; /* SH_OPSET_SDQ6 / SH_OPSET_SD */
        const int Lmax_sh = 2 * max_shell_ang(bas, nbas) + eff_max_order;
        const int nsym = SYM_COUNT[order];
        const int nsym_pad = SYM_PAD[order];
        const int max_d = max_shell_dim(ao_loc, nbas);
        const int m_cop = (eff_max_order == 2) ? 19 : 7;
        const size_t out_len = (size_t)B_out * natm * 3;
        const int nvec = order - 1;
        const int acc_len = SYM_COUNT[nvec];
        const double odd_flip = (order & 1) ? -1.0 : 1.0;

        const int ws_c_bo = (WS == NULL || B_ws <= 1) || map_is_const_bo(map_WS, B_out, B_red);
        const int wd_c_bo = (WD == NULL || B_wd <= 1) || map_is_const_bo(map_WD, B_out, B_red);
        const int wq_c_bo = (WQ == NULL || B_wq <= 1) || map_is_const_bo(map_WQ, B_out, B_red);
        const int w_c_bo = ws_c_bo && wd_c_bo && wq_c_bo;
        const int w_unbatched =
                (WS == NULL || B_ws <= 1) &&
                (WD == NULL || B_wd <= 1) &&
                (WQ == NULL || B_wq <= 1);

        UMapAnalysis um;
        analyze_u_maps(&um, nvec, map_us, B_out, B_red);
        const int n_u_cbo = um.n_u_cbo;
        const int n_u_vary = um.n_u_vary;
        const int cbo_stride = um.cbo_stride;

        const int mode = (w_c_bo && n_u_vary <= 1) ? 0
                       : (w_unbatched ? 1 : 2);

        int n_ubw = 1;
        int *uniq_bws = NULL, *uniq_bwd = NULL, *uniq_bwq = NULL;
        int *br_to_ubw = NULL;
        int G = 1;
        int *grp_of_br = NULL;
        const int *map_v_compact = NULL;
        int owns_map_v_compact = 0;
        const double *u_vary_ptr = NULL;

        if (mode == 0) {
                dedup_moments_bw_row(
                        WS, map_WS, B_ws, WD, map_WD, B_wd, WQ, map_WQ, B_wq,
                        B_red, &n_ubw, &uniq_bws, &uniq_bwd, &uniq_bwq, &br_to_ubw);
                if (n_u_vary == 1) {
                        const int rv = um.vary_idx[0];
                        u_vary_ptr = us[rv];
                        factor_br_groups(map_us[rv], B_out, B_red,
                                         &G, &grp_of_br,
                                         &map_v_compact, &owns_map_v_compact);
                }
        }

        const int max_sh_atm = max_shells_per_atom(&apg);
        const size_t sp_cap = apg.use_csr
                            ? (size_t)2 * max_sh_atm * max_sh_atm
                            : 0;
        const int use_bo_outer = (mode == 2 && order == 1 && B_out >= 8);

        if (use_bo_outer) {
                /*
                 * Mode 2 order-1 batched VJP fast path:
                 * Evaluate buf_M in parallel for a super-chunk of atom pairs
                 * (capped at <= 20 MB shared read-only across threads; holds
                 * all of C60 in 1 super-chunk), then parallelize over bo tiles
                 * so each WS[bo]/WD[bo]/WQ[bo] slice is streamed ONCE from DRAM
                 * with zero out_loc reduction overhead and L1D reuse of buf_M.
                 */
                const size_t arena_budget = 2621440; /* 20 MB of doubles */

                int *scan_i = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;
                int *scan_j = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;
                size_t *ap_sp_off = (size_t *)malloc(sizeof(size_t) * apg.n_ap);
                size_t *ap_arena_off = (size_t *)malloc(sizeof(size_t) * apg.n_ap);

                double *arena_M = NULL;
                size_t arena_cap = 0;
                MomSpEntry *cand_list = NULL;
                MomSpEntry *sp_list = NULL;
                unsigned char *cand_active = NULL;
                size_t cand_cap = 0;

                size_t ap_cur = 0;
                while (ap_cur < apg.n_ap) {
                        size_t ap_end = ap_cur;
                        size_t n_cand_sp = 0;
                        size_t arena_total = 0;
                        while (ap_end < apg.n_ap) {
                                const int *si_p = NULL;
                                const int *sj_p = NULL;
                                const size_t n_sp = get_atom_pair_shells(
                                        &apg, ap_end, /*hermitian=*/1, scan_i, scan_j,
                                        &si_p, &sj_p);
                                size_t ap_dbls = 0;
                                size_t isp;
                                for (isp = 0; isp < n_sp; isp++) {
                                        const int ish = si_p[isp];
                                        const int jsh = sj_p[isp];
                                        const int di = ao_loc[ish + 1] - ao_loc[ish];
                                        const int dj = ao_loc[jsh + 1] - ao_loc[jsh];
                                        ap_dbls += (size_t)m_cop * (size_t)di * (size_t)dj * 4;
                                }
                                if (ap_end > ap_cur && arena_total + ap_dbls > arena_budget) {
                                        break;
                                }
                                ap_sp_off[ap_end - ap_cur] = n_cand_sp;
                                ap_arena_off[ap_end - ap_cur] = arena_total;
                                n_cand_sp += n_sp;
                                arena_total += ap_dbls;
                                ap_end++;
                        }

                        const size_t n_chunk_ap = ap_end - ap_cur;
                        if (n_cand_sp == 0) {
                                ap_cur = ap_end;
                                continue;
                        }
                        if (arena_total > arena_cap) {
                                free(arena_M);
                                arena_M = (double *)malloc(sizeof(double) * arena_total);
                                arena_cap = arena_total;
                        }
                        if (n_cand_sp > cand_cap) {
                                free(cand_list);
                                free(sp_list);
                                free(cand_active);
                                cand_list = (MomSpEntry *)malloc(sizeof(MomSpEntry) * n_cand_sp);
                                sp_list = (MomSpEntry *)malloc(sizeof(MomSpEntry) * n_cand_sp);
                                cand_active = (unsigned char *)malloc(n_cand_sp);
                                cand_cap = n_cand_sp;
                        }

                        size_t n_act_sp = 0;

#pragma omp parallel
{
                        int *sp_i_buf = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;
                        int *sp_j_buf = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;
                        double phi_sh[5][TAD_SH_MAX_NRAD];
                        double H_sh[TAD_SH_MAX_NGAM][5];
                        double sh_sh[9][17];
                        double c_vec[MAX_NSYM_PAD];
                        size_t loc_ap;

#pragma omp for schedule(dynamic, 16)
                        for (loc_ap = 0; loc_ap < n_chunk_ap; loc_ap++) {
                                const size_t ap = ap_cur + loc_ap;
                                const int a = apg.ap_a[ap];
                                const int b = apg.ap_b[ap];
                                const int *sp_i_ptr = NULL;
                                const int *sp_j_ptr = NULL;
                                const size_t n_sp = get_atom_pair_shells(
                                        &apg, ap, /*hermitian=*/1, sp_i_buf, sp_j_buf,
                                        &sp_i_ptr, &sp_j_ptr);
                                if (n_sp == 0) continue;

                                SHAtomPairGeom sh_geom;
                                sh_init_atom_pair_geom(&sh_geom, a, b, atm, env);
                                size_t sp_idx = ap_sp_off[loc_ap];
                                size_t a_off = ap_arena_off[loc_ap];
                                size_t isp;

                                for (isp = 0; isp < n_sp; isp++) {
                                        const int ish = sp_i_ptr[isp];
                                        const int jsh = sp_j_ptr[isp];
                                        const int i0 = ao_loc[ish];
                                        const int j0 = ao_loc[jsh];
                                        const int di = ao_loc[ish + 1] - i0;
                                        const int dj = ao_loc[jsh + 1] - j0;
                                        const size_t blk_sz = (size_t)m_cop * (size_t)di * (size_t)dj * 4;
                                        const int dir = sh_prepare_shell_pair(
                                                1, os_id, Lmax_sh, ish, jsh, a,
                                                bas, env, &sh_geom,
                                                phi_sh, H_sh, sh_sh, use_avx2);
                                        if (dir == 0) {
                                                cand_active[sp_idx] = 0;
                                                sp_idx++;
                                                a_off += blk_sz;
                                                continue;
                                        }
                                        sh_eval_moments_buf_T(
                                                1, eff_max_order,
                                                bas[ish * BAS_SLOTS + ANG_OF],
                                                bas[jsh * BAS_SLOTS + ANG_OF],
                                                dir * sh_geom.rx_ab,
                                                dir * sh_geom.ry_ab,
                                                dir * sh_geom.rz_ab,
                                                phi_sh, H_sh, sh_sh,
                                                arena_M + a_off, 4);
                                        cand_list[sp_idx].a = a;
                                        cand_list[sp_idx].b = b;
                                        cand_list[sp_idx].i0 = i0;
                                        cand_list[sp_idx].j0 = j0;
                                        cand_list[sp_idx].di = di;
                                        cand_list[sp_idx].dj = dj;
                                        cand_list[sp_idx].neg_psign = (dir > 0) ? -1.0 : 1.0;
                                        cand_list[sp_idx].off_M = a_off;
                                        cand_active[sp_idx] = 1;
                                        sp_idx++;
                                        a_off += blk_sz;
                                }
                        }

#pragma omp single
                        {
                                size_t q, cnt = 0;
                                for (q = 0; q < n_cand_sp; q++) {
                                        if (cand_active[q]) {
                                                sp_list[cnt++] = cand_list[q];
                                        }
                                }
                                n_act_sp = cnt;
                        }

                        if (n_act_sp > 0) {
                                int bo;
#pragma omp for schedule(static)
                                for (bo = 0; bo < B_out; bo++) {
                                        double *out_bo = out + (size_t)bo * natm * 3;
                                        int br;
                                        for (br = 0; br < B_red; br++) {
                                                const size_t flat = (size_t)bo * B_red + br;
                                                const int bws = (WS && map_WS) ? map_WS[flat] : 0;
                                                const int bwd = (WD && map_WD) ? map_WD[flat] : 0;
                                                const int bwq = (WQ && map_WQ) ? map_WQ[flat] : 0;
                                                const double *wsu = WS ? (WS + (ptrdiff_t)bws * ws_sb) : NULL;
                                                const double *wdu = WD ? (WD + (ptrdiff_t)bwd * wd_sb) : NULL;
                                                const double *wqu = WQ ? (WQ + (ptrdiff_t)bwq * wq_sb) : NULL;
                                                size_t k;
                                                for (k = 0; k < n_act_sp; k++) {
                                                        const MomSpEntry *e = &sp_list[k];
                                                        contract_moments_buf_T(
                                                                c_vec, arena_M + e->off_M, eff_max_order,
                                                                3, 4, e->di, e->dj, e->i0, e->j0,
                                                                wsu, ws_si, ws_sj,
                                                                wdu, wd_sc, wd_si, wd_sj,
                                                                wqu, wq_sc, wq_si, wq_sj,
                                                                use_avx2);
                                                        const double ps = e->neg_psign;
                                                        const double f0 = ps * c_vec[0];
                                                        const double f1 = ps * c_vec[1];
                                                        const double f2 = ps * c_vec[2];
                                                        double *oi = out_bo + (size_t)e->a * 3;
                                                        double *oj = out_bo + (size_t)e->b * 3;
                                                        oi[0] += f0; oi[1] += f1; oi[2] += f2;
                                                        oj[0] -= f0; oj[1] -= f1; oj[2] -= f2;
                                                }
                                        }
                                }
                        }

                        free(sp_j_buf);
                        free(sp_i_buf);
}
                        ap_cur = ap_end;
                }

                free(cand_active);
                free(sp_list);
                free(cand_list);
                free(arena_M);
                free(ap_arena_off);
                free(ap_sp_off);
                free(scan_j);
                free(scan_i);
        } else {
        const size_t buf_M_size = (mode == 2 || (mode == 0 && n_ubw > 1))
                                ? (size_t)m_cop * max_d * max_d * nsym_pad
                                : 0;

#pragma omp parallel
{
        int nthreads = 1;
#ifdef _OPENMP
        nthreads = omp_get_num_threads();
#endif
        double *out_loc = (nthreads > 1)
                        ? (double *)calloc(out_len, sizeof(double))
                        : out;
        double *buf_M = buf_M_size ? (double *)malloc(sizeof(double) * buf_M_size) : NULL;
        double *buf_eff = NULL;
        size_t buf_eff_cap = 0;
        int *sp_i_buf = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;
        int *sp_j_buf = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;

        int *active_br = (n_u_cbo > 0)
                       ? (int *)malloc(sizeof(int) * (size_t)B_red)
                       : NULL;
        double *cbo_prod = (n_u_cbo > 0)
                         ? (double *)malloc(sizeof(double) * (size_t)B_red * cbo_stride)
                         : NULL;

        double *C_atom_w = (mode == 0 && n_ubw > 1)
                         ? (double *)malloc(sizeof(double) * (size_t)n_ubw * nsym)
                         : NULL;
        unsigned char *ubw_needed = (mode == 0 && n_ubw > 1)
                                  ? (unsigned char *)malloc((size_t)n_ubw)
                                  : NULL;
        double *M_grp = (mode == 0 && n_u_vary == 1)
                      ? (double *)malloc(sizeof(double) * (size_t)G * 6)
                      : NULL;
        double *P_grp = (mode == 0 && n_u_vary == 1 && w_unbatched && n_u_cbo > 0)
                      ? (double *)malloc(sizeof(double) * (size_t)G * cbo_stride)
                      : NULL;
        int *cnt_grp = (mode == 0 && n_u_vary == 1 && w_unbatched && n_u_cbo == 0)
                     ? (int *)malloc(sizeof(int) * (size_t)G)
                     : NULL;
        int *nz_g = (mode == 0 && n_u_vary == 1)
                  ? (int *)malloc(sizeof(int) * (size_t)G)
                  : NULL;

        double phi_sh[5][TAD_SH_MAX_NRAD];
        double H_sh[TAD_SH_MAX_NGAM][5];
        double sh_sh[9][17];
        double c_vec[MAX_NSYM_PAD];
        double c_atom[MAX_NSYM];
        double acc[MAX_NSYM];
        double du[MAX_ORDER][3];
        double f[3];
        size_t ap;

#pragma omp for schedule(dynamic, 4)
        for (ap = 0; ap < apg.n_ap; ap++) {
                const int a = apg.ap_a[ap];
                const int b = apg.ap_b[ap];

                const int n_act = filter_active_br(
                        &um, B_red, us, map_us, a, b, natm, active_br, cbo_prod);
                if (n_act == 0) continue;

                const int *sp_i_ptr = NULL;
                const int *sp_j_ptr = NULL;
                const size_t n_sp = get_atom_pair_shells(
                        &apg, ap, /*hermitian=*/1, sp_i_buf, sp_j_buf,
                        &sp_i_ptr, &sp_j_ptr);
                if (n_sp == 0) continue;

                SHAtomPairGeom sh_geom;
                sh_init_atom_pair_geom(&sh_geom, a, b, atm, env);

                if (mode == 0) {
                        int s, any_sp = 0;
                        size_t isp;
                        if (n_ubw == 1) {
                                const double *ws0 = WS ? (WS + (ptrdiff_t)uniq_bws[0] * ws_sb) : NULL;
                                const double *wd0 = WD ? (WD + (ptrdiff_t)uniq_bwd[0] * wd_sb) : NULL;
                                const double *wq0 = WQ ? (WQ + (ptrdiff_t)uniq_bwq[0] * wq_sb) : NULL;
                                for (s = 0; s < nsym; s++) c_atom[s] = 0.0;
                                for (isp = 0; isp < n_sp; isp++) {
                                        const int ish = sp_i_ptr[isp];
                                        const int jsh = sp_j_ptr[isp];
                                        const int dir = sh_prepare_shell_pair(
                                                order, os_id, Lmax_sh, ish, jsh, a,
                                                bas, env, &sh_geom,
                                                phi_sh, H_sh, sh_sh, use_avx2);
                                        if (dir == 0) continue;
                                        const int i0 = ao_loc[ish];
                                        const int j0 = ao_loc[jsh];
                                        sh_contract_moments_w(
                                                order, eff_max_order,
                                                bas[ish * BAS_SLOTS + ANG_OF],
                                                bas[jsh * BAS_SLOTS + ANG_OF],
                                                dir * sh_geom.rx_ab,
                                                dir * sh_geom.ry_ab,
                                                dir * sh_geom.rz_ab,
                                                ao_loc[ish + 1] - i0,
                                                ao_loc[jsh + 1] - j0,
                                                i0, j0,
                                                ws0, ws_si, ws_sj,
                                                wd0, wd_sc, wd_si, wd_sj,
                                                wq0, wq_sc, wq_si, wq_sj,
                                                phi_sh, H_sh, sh_sh, c_vec, use_avx2);
                                        const double psign = (dir > 0) ? 1.0 : odd_flip;
                                        for (s = 0; s < nsym; s++) {
                                                c_atom[s] += psign * c_vec[s];
                                        }
                                        any_sp = 1;
                                }
                        } else {
                                int u_i;
                                const int n_ubw_act = init_ubw_needed(
                                        n_ubw, nsym, n_u_cbo, n_act,
                                        active_br, br_to_ubw, ubw_needed, C_atom_w);
                                if (n_ubw_act == 0) continue;
                                for (isp = 0; isp < n_sp; isp++) {
                                        const int ish = sp_i_ptr[isp];
                                        const int jsh = sp_j_ptr[isp];
                                        const int dir = sh_prepare_shell_pair(
                                                order, os_id, Lmax_sh, ish, jsh, a,
                                                bas, env, &sh_geom,
                                                phi_sh, H_sh, sh_sh, use_avx2);
                                        if (dir == 0) continue;
                                        const int lb = bas[ish * BAS_SLOTS + ANG_OF];
                                        const int lk = bas[jsh * BAS_SLOTS + ANG_OF];
                                        const int i0 = ao_loc[ish];
                                        const int j0 = ao_loc[jsh];
                                        const int di = ao_loc[ish + 1] - i0;
                                        const int dj = ao_loc[jsh + 1] - j0;
                                        const double psign = (dir > 0) ? 1.0 : odd_flip;
                                        if (n_ubw_act > 1) {
                                                sh_eval_moments_buf_T(
                                                        order, eff_max_order, lb, lk,
                                                        dir * sh_geom.rx_ab,
                                                        dir * sh_geom.ry_ab,
                                                        dir * sh_geom.rz_ab,
                                                        phi_sh, H_sh, sh_sh,
                                                        buf_M, nsym_pad);
                                                for (u_i = 0; u_i < n_ubw; u_i++) {
                                                        if (!ubw_needed[u_i]) continue;
                                                        const double *wsu = WS ? (WS + (ptrdiff_t)uniq_bws[u_i] * ws_sb) : NULL;
                                                        const double *wdu = WD ? (WD + (ptrdiff_t)uniq_bwd[u_i] * wd_sb) : NULL;
                                                        const double *wqu = WQ ? (WQ + (ptrdiff_t)uniq_bwq[u_i] * wq_sb) : NULL;
                                                        contract_moments_buf_T(
                                                                c_vec, buf_M, eff_max_order,
                                                                nsym, nsym_pad, di, dj, i0, j0,
                                                                wsu, ws_si, ws_sj,
                                                                wdu, wd_sc, wd_si, wd_sj,
                                                                wqu, wq_sc, wq_si, wq_sj,
                                                                use_avx2);
                                                        double *dst_c = C_atom_w + (size_t)u_i * nsym;
                                                        for (s = 0; s < nsym; s++) {
                                                                dst_c[s] += psign * c_vec[s];
                                                        }
                                                }
                                        } else {
                                                for (u_i = 0; u_i < n_ubw; u_i++) {
                                                        if (!ubw_needed[u_i]) continue;
                                                        const double *wsu = WS ? (WS + (ptrdiff_t)uniq_bws[u_i] * ws_sb) : NULL;
                                                        const double *wdu = WD ? (WD + (ptrdiff_t)uniq_bwd[u_i] * wd_sb) : NULL;
                                                        const double *wqu = WQ ? (WQ + (ptrdiff_t)uniq_bwq[u_i] * wq_sb) : NULL;
                                                        sh_contract_moments_w(
                                                                order, eff_max_order, lb, lk,
                                                                dir * sh_geom.rx_ab,
                                                                dir * sh_geom.ry_ab,
                                                                dir * sh_geom.rz_ab,
                                                                di, dj, i0, j0,
                                                                wsu, ws_si, ws_sj,
                                                                wdu, wd_sc, wd_si, wd_sj,
                                                                wqu, wq_sc, wq_si, wq_sj,
                                                                phi_sh, H_sh, sh_sh, c_vec, use_avx2);
                                                        double *dst_c = C_atom_w + (size_t)u_i * nsym;
                                                        for (s = 0; s < nsym; s++) {
                                                                dst_c[s] += psign * c_vec[s];
                                                        }
                                                }
                                        }
                                        any_sp = 1;
                                }
                        }
                        if (!any_sp) continue;

                        scatter_pos_mode0(
                                order, nsym, acc_len, a, b, natm, B_out, B_red,
                                &um, n_act, active_br, cbo_prod,
                                n_ubw, w_unbatched, br_to_ubw, c_atom, C_atom_w,
                                G, grp_of_br, map_v_compact, u_vary_ptr,
                                M_grp, P_grp, cnt_grp, nz_g, out_loc);
                } else if (mode == 1) {
                        int s, any_sp = 0;
                        size_t isp;
                        for (s = 0; s < nsym; s++) c_atom[s] = 0.0;
                        for (isp = 0; isp < n_sp; isp++) {
                                const int ish = sp_i_ptr[isp];
                                const int jsh = sp_j_ptr[isp];
                                const int dir = sh_prepare_shell_pair(
                                        order, os_id, Lmax_sh, ish, jsh, a,
                                        bas, env, &sh_geom,
                                        phi_sh, H_sh, sh_sh, use_avx2);
                                if (dir == 0) continue;
                                const int i0 = ao_loc[ish];
                                const int j0 = ao_loc[jsh];
                                sh_contract_moments_w(
                                        order, eff_max_order,
                                        bas[ish * BAS_SLOTS + ANG_OF],
                                        bas[jsh * BAS_SLOTS + ANG_OF],
                                        dir * sh_geom.rx_ab,
                                        dir * sh_geom.ry_ab,
                                        dir * sh_geom.rz_ab,
                                        ao_loc[ish + 1] - i0,
                                        ao_loc[jsh + 1] - j0,
                                        i0, j0,
                                        WS, ws_si, ws_sj,
                                        WD, wd_sc, wd_si, wd_sj,
                                        WQ, wq_sc, wq_si, wq_sj,
                                        phi_sh, H_sh, sh_sh, c_vec, use_avx2);
                                const double psign = (dir > 0) ? 1.0 : odd_flip;
                                for (s = 0; s < nsym; s++) c_atom[s] += psign * c_vec[s];
                                any_sp = 1;
                        }
                        if (!any_sp) continue;

                        scatter_pos_mode1(
                                order, nvec, acc_len, a, b, natm, B_out, B_red,
                                &um, n_act, active_br, cbo_prod,
                                us, map_us, c_atom, out_loc);
                } else {
                        /* Mode 2: varying W along bo. */
                        size_t isp;
                        for (isp = 0; isp < n_sp; isp++) {
                                const int ish = sp_i_ptr[isp];
                                const int jsh = sp_j_ptr[isp];
                                const int dir = sh_prepare_shell_pair(
                                        order, os_id, Lmax_sh, ish, jsh, a,
                                        bas, env, &sh_geom,
                                        phi_sh, H_sh, sh_sh, use_avx2);
                                if (dir == 0) continue;
                                const int i0 = ao_loc[ish];
                                const int j0 = ao_loc[jsh];
                                const int di = ao_loc[ish + 1] - i0;
                                const int dj = ao_loc[jsh + 1] - j0;
                                const double psign = (dir > 0) ? 1.0 : odd_flip;
                                sh_eval_moments_buf_T(
                                        order, eff_max_order,
                                        bas[ish * BAS_SLOTS + ANG_OF],
                                        bas[jsh * BAS_SLOTS + ANG_OF],
                                        dir * sh_geom.rx_ab,
                                        dir * sh_geom.ry_ab,
                                        dir * sh_geom.rz_ab,
                                        phi_sh, H_sh, sh_sh,
                                        buf_M, nsym_pad);

                                if (n_u_vary == 0 && order >= 2 &&
                                    B_out >= 8 && n_act <= 64) {
                                        const size_t m_tot = (size_t)m_cop * (size_t)di * (size_t)dj;
                                        precontract_buf_eff(
                                                order, nsym_pad, m_tot, n_act, cbo_stride,
                                                psign, buf_M, cbo_prod,
                                                &buf_eff, &buf_eff_cap);
                                        int bo, ia;
                                        for (bo = 0; bo < B_out; bo++) {
                                                double fi0 = 0.0, fi1 = 0.0, fi2 = 0.0;
                                                for (ia = 0; ia < n_act; ia++) {
                                                        const int br = active_br[ia];
                                                        const size_t flat = (size_t)bo * B_red + br;
                                                        const int bws = (WS && map_WS) ? map_WS[flat] : 0;
                                                        const int bwd = (WD && map_WD) ? map_WD[flat] : 0;
                                                        const int bwq = (WQ && map_WQ) ? map_WQ[flat] : 0;
                                                        contract_moments_buf_T(
                                                                c_vec,
                                                                buf_eff + (size_t)ia * m_tot * 4,
                                                                eff_max_order, 3, 4,
                                                                di, dj, i0, j0,
                                                                WS ? (WS + (ptrdiff_t)bws * ws_sb) : NULL,
                                                                ws_si, ws_sj,
                                                                WD ? (WD + (ptrdiff_t)bwd * wd_sb) : NULL,
                                                                wd_sc, wd_si, wd_sj,
                                                                WQ ? (WQ + (ptrdiff_t)bwq * wq_sb) : NULL,
                                                                wq_sc, wq_si, wq_sj,
                                                                use_avx2);
                                                        fi0 += c_vec[0];
                                                        fi1 += c_vec[1];
                                                        fi2 += c_vec[2];
                                                }
                                                if (fi0 != 0.0 || fi1 != 0.0 || fi2 != 0.0) {
                                                        double *oi = out_loc + ((size_t)bo * natm + a) * 3;
                                                        double *oj = out_loc + ((size_t)bo * natm + b) * 3;
                                                        oi[0] += fi0; oi[1] += fi1; oi[2] += fi2;
                                                        oj[0] -= fi0; oj[1] -= fi1; oj[2] -= fi2;
                                                }
                                        }
                                } else {
                                        int prev_bws = -1, prev_bwd = -1, prev_bwq = -1;
                                        int bo, ia;
                                        for (bo = 0; bo < B_out; bo++) {
                                                double fi0 = 0.0, fi1 = 0.0, fi2 = 0.0;
                                                for (ia = 0; ia < n_act; ia++) {
                                                        const int br = (n_u_cbo > 0) ? active_br[ia] : ia;
                                                        const size_t flat = (size_t)bo * B_red + br;
                                                        if (!load_vary_du(&um, us, map_us, flat,
                                                                          a, b, natm, du)) {
                                                                continue;
                                                        }
                                                        const int bws = (WS && map_WS) ? map_WS[flat] : 0;
                                                        const int bwd = (WD && map_WD) ? map_WD[flat] : 0;
                                                        const int bwq = (WQ && map_WQ) ? map_WQ[flat] : 0;
                                                        if (bws != prev_bws || bwd != prev_bwd || bwq != prev_bwq) {
                                                                contract_moments_buf_T(
                                                                        c_vec, buf_M, eff_max_order,
                                                                        nsym, nsym_pad, di, dj, i0, j0,
                                                                        WS ? (WS + (ptrdiff_t)bws * ws_sb) : NULL,
                                                                        ws_si, ws_sj,
                                                                        WD ? (WD + (ptrdiff_t)bwd * wd_sb) : NULL,
                                                                        wd_sc, wd_si, wd_sj,
                                                                        WQ ? (WQ + (ptrdiff_t)bwq * wq_sb) : NULL,
                                                                        wq_sc, wq_si, wq_sj,
                                                                        use_avx2);
                                                                prev_bws = bws;
                                                                prev_bwd = bwd;
                                                                prev_bwq = bwq;
                                                        }
                                                        const double *cp = (n_u_cbo > 0)
                                                                         ? (cbo_prod + (size_t)ia * cbo_stride)
                                                                         : NULL;
                                                        combine_u_sym_prod(nvec, n_u_cbo, cbo_stride, cp, du, acc);
                                                        contract_sym_grad(order, c_vec, acc, f);
                                                        fi0 += psign * f[0];
                                                        fi1 += psign * f[1];
                                                        fi2 += psign * f[2];
                                                }
                                                if (fi0 != 0.0 || fi1 != 0.0 || fi2 != 0.0) {
                                                        double *oi = out_loc + ((size_t)bo * natm + a) * 3;
                                                        double *oj = out_loc + ((size_t)bo * natm + b) * 3;
                                                        oi[0] += fi0; oi[1] += fi1; oi[2] += fi2;
                                                        oj[0] -= fi0; oj[1] -= fi1; oj[2] -= fi2;
                                                }
                                        }
                                }
                        }
                }
        }

        if (nthreads > 1) {
#pragma omp critical
                {
                        add_vec(out, out_loc, out_len, use_avx2);
                }
                free(out_loc);
        }
        free(buf_eff);
        free(buf_M);
        free(nz_g);
        free(cnt_grp);
        free(P_grp);
        free(M_grp);
        free(ubw_needed);
        free(C_atom_w);
        free(cbo_prod);
        free(active_br);
        free(sp_j_buf);
        free(sp_i_buf);
}
        }

        if (owns_map_v_compact) {
                free((void *)map_v_compact);
        }
        free(grp_of_br);
        free(br_to_ubw);
        free(uniq_bwq);
        free(uniq_bwd);
        free(uniq_bws);
        free_atom_pair_groups(&apg);
        return 1;
}

int GTOint2c_moments_ao_contract(
        int order, int max_order,
        double *out_s, double *out_d, double *out_q,
        int B_out, int B_red,
        const double *const *us,
        const int *const *map_us,
        const int *pairs, int npairs,
        int *ao_loc,
        int *atm, int natm,
        int *bas, int nbas,
        double *env)
{
        if (!sh_moments_supported(max_order, bas, nbas) ||
            order < 1 || order > MAX_ORDER) {
                return 0;
        }
        if (nbas == 0 || natm <= 1 || B_out == 0 || B_red == 0) {
                return 1;
        }
        if (max_order < 2) {
                out_q = NULL;
        }
        if (out_s == NULL && out_d == NULL && out_q == NULL) {
                return 1;
        }

        AtomPairGroups apg;
        build_atom_pair_groups(&apg, pairs, npairs, /*hermitian=*/1, bas, nbas, natm);
        if (apg.n_ap == 0) {
                free_atom_pair_groups(&apg);
                return 1;
        }

        const int use_avx2 = sh_cpu_has_avx2_fma();
        const int eff_max_order = (max_order == 2 && out_q != NULL) ? 2 : 1;
        const int os_id = (eff_max_order == 2) ? 4 : 3;
        const int Lmax_sh = 2 * max_shell_ang(bas, nbas) + eff_max_order;
        const int nsym = SYM_COUNT[order];
        const int nsym_pad = SYM_PAD[order];
        const int max_d = max_shell_dim(ao_loc, nbas);
        const int m_cop = (eff_max_order == 2) ? 19 : 7;
        const size_t mom_buf_thresh = MOM_AO_BUF_THRESH[order];
        const size_t buf_M_size = ((size_t)B_out >= mom_buf_thresh)
                                ? (size_t)m_cop * max_d * max_d * nsym_pad
                                : 0;
        const size_t nao = (size_t)ao_loc[nbas];
        const size_t nao2 = nao * nao;
        const double sign = (order & 1) ? -1.0 : 1.0;

        UMapAnalysis um;
        analyze_u_maps(&um, order, map_us, B_out, B_red);
        const int n_u_cbo = um.n_u_cbo;
        const int cbo_stride = um.cbo_stride;

        const int factored_br = (um.n_u_vary == 1 && B_red > 1);
        int G = 1;
        int *grp_of_br = NULL;
        const int *map_v_compact = NULL;
        int owns_map_v_compact = 0;
        const double *u_vary_ptr = NULL;
        if (factored_br) {
                const int rv = um.vary_idx[0];
                u_vary_ptr = us[rv];
                factor_br_groups(map_us[rv], B_out, B_red,
                                 &G, &grp_of_br,
                                 &map_v_compact, &owns_map_v_compact);
        }

        const int max_sh_atm = max_shells_per_atom(&apg);
        const size_t sp_cap = apg.use_csr
                            ? (size_t)2 * max_sh_atm * max_sh_atm
                            : 0;

#pragma omp parallel
{
        double *buf_M = buf_M_size ? (double *)malloc(sizeof(double) * buf_M_size) : NULL;
        int *sp_i_buf = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;
        int *sp_j_buf = sp_cap ? (int *)malloc(sizeof(int) * sp_cap) : NULL;
        int *active_br = (n_u_cbo > 0)
                       ? (int *)malloc(sizeof(int) * (size_t)B_red)
                       : NULL;
        double *cbo_prod = (n_u_cbo > 0)
                         ? (double *)malloc(sizeof(double) * (size_t)B_red * cbo_stride)
                         : NULL;
        double *P_grp = (factored_br && n_u_cbo > 0)
                      ? (double *)malloc(sizeof(double) * (size_t)G * cbo_stride)
                      : NULL;
        int *cnt_grp = (factored_br && n_u_cbo == 0)
                     ? (int *)malloc(sizeof(int) * (size_t)G)
                     : NULL;
        int *nz_g = factored_br ? (int *)malloc(sizeof(int) * (size_t)G) : NULL;

        size_t nz_cap = (size_t)(B_out < 256 ? B_out : 256);
        int *nz_bo = (int *)malloc(sizeof(int) * nz_cap);
        double *nz_T = (double *)malloc(sizeof(double) * nz_cap * nsym_pad);

        double phi_sh[5][TAD_SH_MAX_NRAD];
        double H_sh[TAD_SH_MAX_NGAM][5];
        double sh_sh[9][17];
        double T_scaled[MAX_NSYM_PAD];
        size_t ap;

#pragma omp for schedule(dynamic, 4)
        for (ap = 0; ap < apg.n_ap; ap++) {
                const int a = apg.ap_a[ap];
                const int b = apg.ap_b[ap];

                const int n_act = filter_active_br(
                        &um, B_red, us, map_us, a, b, natm, active_br, cbo_prod);
                if (n_act == 0) continue;

                const size_t n_nz_bo = build_ao_nz_bo(
                        order, nsym, nsym_pad, sign, a, b, natm, B_out, B_red,
                        &um, n_act, active_br, cbo_prod,
                        factored_br, G, grp_of_br, map_v_compact, u_vary_ptr,
                        us, map_us, P_grp, cnt_grp, nz_g,
                        &nz_bo, &nz_T, &nz_cap);
                if (n_nz_bo == 0) continue;

                const int *sp_i_ptr = NULL;
                const int *sp_j_ptr = NULL;
                const size_t n_sp = get_atom_pair_shells(
                        &apg, ap, /*hermitian=*/1, sp_i_buf, sp_j_buf,
                        &sp_i_ptr, &sp_j_ptr);
                SHAtomPairGeom sh_geom;
                sh_init_atom_pair_geom(&sh_geom, a, b, atm, env);
                size_t isp;
                for (isp = 0; isp < n_sp; isp++) {
                        const int ish = sp_i_ptr[isp];
                        const int jsh = sp_j_ptr[isp];
                        const int dir = sh_prepare_shell_pair(
                                order, os_id, Lmax_sh, ish, jsh, a,
                                bas, env, &sh_geom,
                                phi_sh, H_sh, sh_sh, use_avx2);
                        if (dir == 0) continue;
                        const int lb = bas[ish * BAS_SLOTS + ANG_OF];
                        const int lk = bas[jsh * BAS_SLOTS + ANG_OF];
                        const int i0 = ao_loc[ish];
                        const int j0 = ao_loc[jsh];
                        const int di = ao_loc[ish + 1] - i0;
                        const int dj = ao_loc[jsh + 1] - j0;
                        const int flip_pair = (dir < 0 && (order & 1));
                        if (n_nz_bo >= mom_buf_thresh) {
                                size_t iz;
                                sh_eval_moments_buf_T(
                                        order, eff_max_order, lb, lk,
                                        dir * sh_geom.rx_ab,
                                        dir * sh_geom.ry_ab,
                                        dir * sh_geom.rz_ab,
                                        phi_sh, H_sh, sh_sh,
                                        buf_M, nsym_pad);
                                for (iz = 0; iz < n_nz_bo; iz++) {
                                        const int bo = nz_bo[iz];
                                        const double *tptr = nz_T + iz * nsym_pad;
                                        const double *tuse = tptr;
                                        if (flip_pair) {
                                                int s_i;
                                                for (s_i = 0; s_i < nsym; s_i++) T_scaled[s_i] = -tptr[s_i];
                                                for (; s_i < nsym_pad; s_i++) T_scaled[s_i] = 0.0;
                                                tuse = T_scaled;
                                        }
                                        double *os_bo = out_s ? (out_s + (size_t)bo * nao2) : NULL;
                                        double *od_bo = out_d ? (out_d + (size_t)bo * 3 * nao2) : NULL;
                                        double *oq_bo = (eff_max_order == 2 && out_q)
                                                      ? (out_q + (size_t)bo * 6 * nao2) : NULL;
                                        accum_moments_ao_buf_T(
                                                os_bo, od_bo, oq_bo, nao, nao2,
                                                buf_M, eff_max_order, tuse,
                                                nsym, nsym_pad, di, dj, i0, j0,
                                                use_avx2);
                                }
                        } else {
                                sh_accum_moments_ao(
                                        order, eff_max_order, lb, lk,
                                        dir * sh_geom.rx_ab,
                                        dir * sh_geom.ry_ab,
                                        dir * sh_geom.rz_ab,
                                        di, dj, i0, j0, nao, nao2,
                                        out_s, out_d, out_q,
                                        nz_bo, nz_T, n_nz_bo, nsym_pad, flip_pair,
                                        phi_sh, H_sh, sh_sh);
                        }
                }
        }

        free(nz_T);
        free(nz_bo);
        free(nz_g);
        free(cnt_grp);
        free(P_grp);
        free(cbo_prod);
        free(active_br);
        free(sp_j_buf);
        free(sp_i_buf);
        free(buf_M);
}

        if (owns_map_v_compact) {
                free((void *)map_v_compact);
        }
        free(grp_of_br);
        free_atom_pair_groups(&apg);
        return 1;
}

/* =========================================================================
 * Standard 4th-order libcint-compatible entry points:
 *   int1e_ipipipip{ovlp,j,jj}_{sph,cart} and int1e_ipipipip{ovlp,j,jj}_optimizer.
 * Uses libcint's min-exponent stable CINTgout1e_ipk_ti_full kernel.
 * ========================================================================= */

#define DEFINE_IP4_INTOR(NAME, JINC, NCOMP) \
static void CINTgout1e_int1e_ipipipip##NAME( \
        double *gout, double *g, FINT *idx, CINTEnvVars *envs, FINT gout_empty) \
{ \
        CINTgout1e_ipk_ti_full(gout, g, idx, envs, gout_empty, 4, JINC, 1.0); \
} \
void int1e_ipipipip##NAME##_optimizer( \
        CINTOpt **opt, FINT *atm, FINT natm, FINT *bas, FINT nbas, double *env) \
{ \
        FINT ng[] = {4, JINC, 0, 0, 2, 1, 1, NCOMP}; \
        CINTall_1e_optimizer(opt, ng, atm, natm, bas, nbas, env); \
} \
CACHE_SIZE_T int1e_ipipipip##NAME##_cart( \
        double *out, FINT *dims, FINT *shls, \
        FINT *atm, FINT natm, FINT *bas, FINT nbas, \
        double *env, CINTOpt *opt, double *cache) \
{ \
        FINT ng[] = {4, JINC, 0, 0, 2, 1, 1, NCOMP}; \
        CINTEnvVars envs; \
        CINTinit_int1e_ipk_ti_EnvVars(&envs, ng, shls, atm, natm, bas, nbas, env); \
        envs.f_gout = &CINTgout1e_int1e_ipipipip##NAME; \
        return CINT1e_drv(out, dims, &envs, cache, &c2s_cart_1e, INT1E_TYPE_OVLP_TI); \
} \
CACHE_SIZE_T int1e_ipipipip##NAME##_sph( \
        double *out, FINT *dims, FINT *shls, \
        FINT *atm, FINT natm, FINT *bas, FINT nbas, \
        double *env, CINTOpt *opt, double *cache) \
{ \
        FINT ng[] = {4, JINC, 0, 0, 2, 1, 1, NCOMP}; \
        CINTEnvVars envs; \
        CINTinit_int1e_ipk_ti_EnvVars(&envs, ng, shls, atm, natm, bas, nbas, env); \
        envs.f_gout = &CINTgout1e_int1e_ipipipip##NAME; \
        return CINT1e_drv(out, dims, &envs, cache, &c2s_sph_1e, INT1E_TYPE_OVLP_TI); \
}

DEFINE_IP4_INTOR(ovlp, 0, 81)
DEFINE_IP4_INTOR(j,    1, 243)
DEFINE_IP4_INTOR(jj,   2, 729)
