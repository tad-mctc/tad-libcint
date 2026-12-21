/* Copyright 2021 The PySCF Developers. All Rights Reserved.

   Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.
 */

#include <stddef.h>

int GTOmax_shell_dim(const int *ao_loc, const int *shls, int ncenter);
int GTOmax_cache_size(int (*intor)(), int *shls_slice, int ncenter,
                      int *atm, int natm, int *bas, int nbas, double *env);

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
        double *env);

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
        double *env);

int GTOint2c_sh(
        int op_id, int hermitian, double *mat, int *shls_slice,
        const int *pairs, int npairs,
        int *ao_loc,
        int *atm, int natm,
        int *bas, int nbas,
        double *env);

int GTOint2c_moments(
        int max_order,
        double *out_s, double *out_d, double *out_q,
        const int *pairs, int npairs,
        int *ao_loc,
        int *atm, int natm,
        int *bas, int nbas,
        double *env);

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
        double *env);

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
        double *env);
