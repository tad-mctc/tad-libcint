# This file is part of tad-libcint.
#
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2024 Grimme Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Exact symbolic generator for ``sh_tables.h``.

Computes all compile-time constants for the pole-free monomial-compressed
solid-harmonic radial-angular kernel (``C-SH-eta``) for spherical molecular
two-centre integrals (``ovlp``, ``j``, ``jj`` packed, and fused ``SD``/``SDQ6``)
with ``l_bra, l_ket <= 3`` and derivative orders ``k = 0..4``.

Every table entry is computed from exact symbolic polynomials (:mod:`sympy`)
and exact rational arithmetic (:class:`fractions.Fraction`), evaluated to 50
decimal digits (:mod:`mpmath`) before rounding to IEEE-754 ``double`` (0.5 ULP
accuracy, deterministic).

Usage
-----
Regenerate ``sh_tables.h`` in-place::

    python src/tad_libcint/libs/gto/gen_sh_tables.py

Verify that the checked-in ``sh_tables.h`` matches byte-for-byte::

    python src/tad_libcint/libs/gto/gen_sh_tables.py --check
"""

from __future__ import annotations

import argparse
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import mpmath as mp
import sympy as sp

DEFAULT_OUT_PATH = Path(__file__).resolve().parent / "sh_tables.h"


def multi_indices(deg: int) -> list[tuple[int, int, int]]:
    """Canonical symmetric multi-indices ``(dx, dy, dz)`` with sum ``deg``."""
    out: list[tuple[int, int, int]] = []
    for dx in range(deg, -1, -1):
        rem = deg - dx
        for dy in range(rem, -1, -1):
            out.append((dx, dy, rem - dy))
    return out


def all_multi_indices_upto(k: int) -> list[tuple[int, int, int]]:
    """All canonical symmetric multi-indices of total degree ``0..k``."""
    out: list[tuple[int, int, int]] = []
    for deg in range(k + 1):
        out.extend(multi_indices(deg))
    return out


def build_symbolic_solid_harmonics(
    lmax: int,
) -> tuple[sp.Symbol, sp.Symbol, sp.Symbol, list[list[sp.Expr]]]:
    """
    Exact Racah-normalized real regular solid harmonics ``S_{L, M}(x, y, z)``
    for ``L = 0..lmax``, ``M = -L..+L`` (matching libcint ``PYPZPX=ON``).
    """
    x, y, z = sp.symbols("x y z")
    r2 = x * x + y * y + z * z
    c_tab: dict[tuple[int, int], sp.Expr] = {(0, 0): sp.Integer(1)}
    s_tab: dict[tuple[int, int], sp.Expr] = {(0, 0): sp.Integer(0)}
    for l in range(1, lmax + 1):
        fac = sp.sqrt(sp.Rational(2 * l - 1, 2 * l))
        c_tab[(l, l)] = sp.expand(
            fac * (x * c_tab[(l - 1, l - 1)] - y * s_tab[(l - 1, l - 1)])
        )
        s_tab[(l, l)] = sp.expand(
            fac * (y * c_tab[(l - 1, l - 1)] + x * s_tab[(l - 1, l - 1)])
        )
        for m in range(l):
            inv_d = sp.Integer(1) / sp.sqrt(sp.Integer(l * l - m * m))
            cv = (2 * l - 1) * z * c_tab[(l - 1, m)]
            sv = (2 * l - 1) * z * s_tab[(l - 1, m)] if m > 0 else sp.Integer(0)
            if l - 2 >= m:
                c2 = sp.sqrt(sp.Integer((l - 1) * (l - 1) - m * m))
                cv = cv - c2 * r2 * c_tab[(l - 2, m)]
                if m > 0:
                    sv = sv - c2 * r2 * s_tab[(l - 2, m)]
            c_tab[(l, m)] = sp.expand(cv * inv_d)
            s_tab[(l, m)] = sp.expand(sv * inv_d) if m > 0 else sp.Integer(0)

    rt2 = sp.sqrt(2)
    sh: list[list[sp.Expr]] = []
    for l in range(lmax + 1):
        row: list[sp.Expr] = []
        for m in range(-l, l + 1):
            if m < 0:
                row.append(sp.expand(rt2 * s_tab[(l, -m)]))
            elif m == 0:
                row.append(sp.expand(c_tab[(l, 0)]))
            else:
                row.append(sp.expand(rt2 * c_tab[(l, m)]))
        sh.append(row)
    return x, y, z, sh


def poly_to_mp_vec(
    expr: sp.Expr,
    gens: tuple[sp.Symbol, ...],
    mono_map: dict[tuple[int, int, int], int],
) -> list[mp.mpf]:
    """Convert a homogeneous sympy polynomial in ``(x, y, z)`` to mpmath."""
    poly = sp.Poly(sp.expand(expr), *gens)
    vec = [mp.mpf(0)] * len(mono_map)
    for mon, coeff in poly.terms():
        if coeff == 0:
            continue
        vec[mono_map[mon]] = mp.mpf(str(sp.N(coeff, 60)))
    return vec


def solve_poly_decomp_mp(
    targets: list[sp.Expr],
    basis_exprs: list[sp.Expr],
    deg: int,
    gens: tuple[sp.Symbol, ...],
) -> list[list[mp.mpf]]:
    """
    Solve ``basis_mat @ X = target_mat`` in 50-digit mpmath arithmetic for exact
    homogeneous polynomials of degree ``deg``.
    """
    monos = multi_indices(deg)
    mono_map = {m: i for i, m in enumerate(monos)}
    nb = len(basis_exprs)
    nm = len(monos)
    nt = len(targets)

    b_mat = mp.matrix(nm, nb)
    for j, be in enumerate(basis_exprs):
        v = poly_to_mp_vec(be, gens, mono_map)
        for i in range(nm):
            b_mat[i, j] = v[i]

    y_mat = mp.matrix(nm, nt)
    for j, te in enumerate(targets):
        v = poly_to_mp_vec(te, gens, mono_map)
        for i in range(nm):
            y_mat[i, j] = v[i]

    bt = b_mat.T
    gram = bt * b_mat
    rhs = bt * y_mat
    x_mat = (gram**-1) * rhs

    res = b_mat * x_mat - y_mat
    max_res = max(abs(res[i, j]) for i in range(nm) for j in range(nt))
    assert max_res < mp.mpf(
        "1e-40"
    ), f"Poly decomposition residual too large: {max_res}"

    out: list[list[mp.mpf]] = []
    for i in range(nt):
        row = []
        for j in range(nb):
            val = x_mat[j, i]
            if abs(val) < mp.mpf("1e-35"):
                val = mp.mpf(0)
            row.append(val)
        out.append(row)
    return out


def build_deriv_mats(
    lmax: int,
    x: sp.Symbol,
    y: sp.Symbol,
    z: sp.Symbol,
    sh: list[list[sp.Expr]],
) -> dict[tuple[int, int], list[list[mp.mpf]]]:
    """Compute exact ``D^{(beta)}_L`` for ``L = 0..lmax`` and ``|beta| <= 4``."""
    gens = (x, y, z)
    d1: dict[int, list[list[list[mp.mpf]]]] = {}
    for l in range(1, lmax + 1):
        mats = []
        for var in gens:
            derivs = [sp.diff(s, var) for s in sh[l]]
            m_mat = solve_poly_decomp_mp(derivs, sh[l - 1], l - 1, gens)
            mats.append(m_mat)
        d1[l] = mats

    def matmul_mp(
        a_mat: list[list[mp.mpf]], b_mat: list[list[mp.mpf]]
    ) -> list[list[mp.mpf]]:
        m, k, n = len(a_mat), len(b_mat), len(b_mat[0])
        c_mat = [[mp.mpf(0)] * n for _ in range(m)]
        for i in range(m):
            for r in range(k):
                a_val = a_mat[i][r]
                if a_val == 0:
                    continue
                for j in range(n):
                    c_mat[i][j] += a_val * b_mat[r][j]
        for i in range(m):
            for j in range(n):
                if abs(c_mat[i][j]) < mp.mpf("1e-35"):
                    c_mat[i][j] = mp.mpf(0)
        return c_mat

    betas = all_multi_indices_upto(4)
    dmats: dict[tuple[int, int], list[list[mp.mpf]]] = {}
    for l in range(lmax + 1):
        for bi, (bx, by, bz) in enumerate(betas):
            bdeg = bx + by + bz
            if bdeg > l or bdeg == 0:
                continue
            d = 2 * l + 1
            m_mat = [
                [mp.mpf(1) if i == j else mp.mpf(0) for j in range(d)]
                for i in range(d)
            ]
            cur_l = l
            for ax, cnt in ((0, bx), (1, by), (2, bz)):
                for _ in range(cnt):
                    m_mat = matmul_mp(m_mat, d1[cur_l][ax])
                    cur_l -= 1
            dmats[(l, bi)] = m_mat
    return dmats


def build_gaunt_and_ket_ops(
    x: sp.Symbol,
    y: sp.Symbol,
    z: sp.Symbol,
    sh: list[list[sp.Expr]],
) -> tuple[
    dict[
        tuple[int, int], tuple[list[int], dict[int, list[list[list[mp.mpf]]]]]
    ],
    dict[tuple[int, str], list[tuple[int, int, list[list[list[mp.mpf]]]]]],
]:
    """Exact symbolic overlap Gaunt ``C_dict[l1, l2p][L]`` and ket ops."""
    gens = (x, y, z)
    r2 = x * x + y * y + z * z

    gaunt: dict[
        tuple[int, int], tuple[list[int], dict[int, list[list[list[mp.mpf]]]]]
    ] = {}
    for l1 in range(4):
        for l2p in range(6):
            l_list = list(range(abs(l1 - l2p), l1 + l2p + 1, 2))
            deg = l1 + l2p
            basis_exprs = []
            for l in l_list:
                r2_pow = r2 ** ((deg - l) // 2)
                for s in sh[l]:
                    basis_exprs.append(sp.expand(r2_pow * s))
            s1, s2 = 2 * l1 + 1, 2 * l2p + 1
            targets = [
                sp.expand(sh[l1][i] * sh[l2p][j])
                for i in range(s1)
                for j in range(s2)
            ]
            x_sol = solve_poly_decomp_mp(targets, basis_exprs, deg, gens)
            c_dict: dict[int, list[list[list[mp.mpf]]]] = {}
            off = 0
            for l in l_list:
                dl = 2 * l + 1
                c_l = [
                    [
                        [x_sol[i * s2 + j][off + m] for m in range(dl)]
                        for j in range(s2)
                    ]
                    for i in range(s1)
                ]
                c_dict[l] = c_l
                off += dl
            gaunt[(l1, l2p)] = (l_list, c_dict)

    op_polys = {
        "S": (0, [sp.Integer(1)]),
        "D": (1, [x, y, z]),
        "Q6": (2, [x * x, y * x, y * y, z * x, z * y, z * z]),
    }
    ket_decomp: dict[
        tuple[int, str], list[tuple[int, int, list[list[list[mp.mpf]]]]]
    ] = {}
    for lk in range(4):
        s2 = 2 * lk + 1
        for op_name, (e, ops) in op_polys.items():
            deg = lk + e
            q_l2p = [
                (q, lk + e - 2 * q) for q in range(e + 1) if lk + e - 2 * q >= 0
            ]
            basis_exprs = []
            for q, l2p in q_l2p:
                r2_pow = r2**q
                for s in sh[l2p]:
                    basis_exprs.append(sp.expand(r2_pow * s))
            n_op = len(ops)
            targets = [
                sp.expand(ops[c] * sh[lk][j])
                for c in range(n_op)
                for j in range(s2)
            ]
            x_sol = solve_poly_decomp_mp(targets, basis_exprs, deg, gens)
            decomp = []
            off = 0
            for q, l2p in q_l2p:
                dp = 2 * l2p + 1
                m_q = [
                    [
                        [x_sol[c * s2 + j][off + p] for p in range(dp)]
                        for j in range(s2)
                    ]
                    for c in range(n_op)
                ]
                decomp.append((q, l2p, m_q))
                off += dp
            ket_decomp[(lk, op_name)] = decomp

    return gaunt, ket_decomp


def laguerre_coeffs_exact(p: int, two_nu: int) -> list[Fraction]:
    """Exact rational coefficients of generalized Laguerre ``L_p^{(nu)}(x)``."""
    nu = Fraction(two_nu, 2)
    coeffs: list[Fraction] = []
    for j in range(p + 1):
        num = Fraction(1)
        for r in range(p - j):
            num *= p + nu - r
        val = (
            Fraction((-1) ** j)
            * math.factorial(p)
            * num
            / (math.factorial(j) * math.factorial(p - j))
        )
        coeffs.append(val)
    return coeffs


def precompute_channel_poly_u_exact(
    l1: int, l2p: int, q: int, l_tot: int
) -> tuple[int, list[tuple[int, int, int, list[tuple[Fraction, int]]]]]:
    """
    Exact rational pole-cancelled polynomial specs for
    ``Phi^{(q)}_{l1, l2', L}(s)``.
    """
    p0 = (l1 + l2p - l_tot) // 2
    sign = Fraction((-1) ** (l2p - p0))
    e_b = (l_tot + l2p - l1) // 2
    e_a = (l_tot + l1 - l2p) // 2
    spec_j = []
    for j in range(p0 + q + 1):
        poly_t = [Fraction(0)] * (q + 1)
        for r in range(q + 1):
            p_cur = p0 + r
            if j > p_cur:
                continue
            c_q = Fraction((-1) ** r) * math.comb(q, r)
            for m in range(r, q):
                c_q *= Fraction(2 * l2p + 3 + 2 * m, 2)
            lc = laguerre_coeffs_exact(p_cur, 2 * l_tot + 1)[j]
            poly_t[r] = c_q * lc

        poly_u = [
            Fraction((-1) ** m)
            * sum(math.comb(r, m) * poly_t[r] for r in range(m, q + 1))
            for m in range(q + 1)
        ]
        need_cancel = max(0, q - e_a - j)
        for m in range(need_cancel):
            assert (
                poly_u[m] == 0
            ), f"Exact pole cancellation failed: {poly_u[m]}"
        terms = []
        for m in range(need_cancel, q + 1):
            if poly_u[m] != 0:
                terms.append((sign * poly_u[m], e_a + j - q + m))
        if terms:
            spec_j.append((j, p0 + q - j, e_b + j, terms))
    return p0 + q, spec_j


def fmt_double(v: float) -> str:
    """Format an IEEE-754 double literal with full round-trip precision."""
    if v == 0.0:
        return "0.0"
    s = f"{v:.17g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def fmt_array(
    name: str,
    ctype: str,
    vals: list[Any],
    per_line: int = 12,
    is_double: bool = False,
) -> str:
    """Format a static const C array declaration."""
    lines = [f"static const {ctype} {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = vals[i : i + per_line]
        if is_double:
            s = ", ".join(fmt_double(float(x)) for x in chunk)
        else:
            s = ", ".join(str(int(x)) for x in chunk)
        lines.append(f"        {s},")
    lines.append("};")
    return "\n".join(lines)


def generate_header() -> str:
    """Generate the complete ``sh_tables.h`` source string deterministically."""
    with mp.workdps(50):
        x, y, z, sh = build_symbolic_solid_harmonics(8)
        dmats = build_deriv_mats(8, x, y, z, sh)
        gaunt, ket_decomp = build_gaunt_and_ket_ops(x, y, z, sh)

        gammas4 = all_multi_indices_upto(4)
        gmap4 = {g: i for i, g in enumerate(gammas4)}

        # 1. Global H(R) table for gi = 0..34
        h_off = [0]
        h_px: list[int] = []
        h_py: list[int] = []
        h_pz: list[int] = []
        h_d: list[int] = []
        h_val: list[float] = []
        for gx, gy, gz in gammas4:
            gtot = gx + gy + gz
            for jx in range(gx // 2 + 1):
                cx = Fraction(
                    math.factorial(gx),
                    math.factorial(jx) * math.factorial(gx - 2 * jx),
                )
                for jy in range(gy // 2 + 1):
                    cy = Fraction(
                        math.factorial(gy),
                        math.factorial(jy) * math.factorial(gy - 2 * jy),
                    )
                    for jz in range(gz // 2 + 1):
                        cz = Fraction(
                            math.factorial(gz),
                            math.factorial(jz) * math.factorial(gz - 2 * jz),
                        )
                        h_px.append(gx - 2 * jx)
                        h_py.append(gy - 2 * jy)
                        h_pz.append(gz - 2 * jz)
                        h_d.append(gtot - jx - jy - jz)
                        h_val.append(float(cx * cy * cz))
            h_off.append(len(h_val))

        # 2. Global Leibniz tables grouped by bi for each order 0..4
        leib_a_all: list[int] = []
        leib_g_all: list[int] = []
        leib_c_all: list[float] = []
        leib_off_by_order: list[list[int]] = []
        for k in range(5):
            alphas = multi_indices(k)
            ng = len(all_multi_indices_upto(k))
            by_bi: list[list[tuple[int, int, float]]] = [[] for _ in range(ng)]
            for a_idx, (ax, ay, az) in enumerate(alphas):
                for bx in range(ax + 1):
                    cx = math.comb(ax, bx)
                    for by in range(ay + 1):
                        cxy = cx * math.comb(ay, by)
                        for bz in range(az + 1):
                            cxyz = cxy * math.comb(az, bz)
                            bi = gmap4[(bx, by, bz)]
                            gi = gmap4[(ax - bx, ay - by, az - bz)]
                            by_bi[bi].append((a_idx, gi, float(cxyz)))
            offs = []
            for bi in range(36):
                offs.append(len(leib_a_all))
                if bi < ng:
                    for a_idx, gi, cxyz in by_bi[bi]:
                        leib_a_all.append(a_idx)
                        leib_g_all.append(gi)
                        leib_c_all.append(cxyz)
            leib_off_by_order.append(offs)

        # 3. Global D^{(beta)}_L sparse table
        dmat_off = [[0] * 35 for _ in range(9)]
        dmat_len = [[0] * 35 for _ in range(9)]
        dmat_ml: list[int] = []
        dmat_mlp: list[int] = []
        dmat_val: list[float] = []
        for l in range(9):
            for bi in range(1, 35):
                if (l, bi) not in dmats:
                    continue
                m_mat = dmats[(l, bi)]
                dmat_off[l][bi] = len(dmat_val)
                for r_i, row in enumerate(m_mat):
                    for c_i, val in enumerate(row):
                        if val != 0:
                            dmat_ml.append(r_i)
                            dmat_mlp.append(c_i)
                            dmat_val.append(float(val))
                dmat_len[l][bi] = len(dmat_val) - dmat_off[l][bi]

        # 4. Single-op T tables (S=0, D=1, Q6=2) for all 16 (lb, lk)
        single_ops = ("S", "D", "Q6")
        t_src: list[int] = []
        t_dst: list[int] = []
        t_val: list[float] = []
        op_channels: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
        op_t_meta: list[list[dict[str, Any]]] = [
            [{} for _ in range(16)] for _ in range(3)
        ]

        for op_id, op_name in enumerate(single_ops):
            for lb in range(4):
                for lk in range(4):
                    s1, s2 = 2 * lb + 1, 2 * lk + 1
                    norm_fac = mp.sqrt(mp.mpf(s1 * s2)) / (4 * mp.pi)
                    decomp = ket_decomp[(lk, op_name)]
                    cop = len(decomp[0][2])

                    chan_map: dict[tuple[int, int, int], int] = {}
                    channels: list[tuple[int, int, int]] = []
                    entries: list[tuple[int, list[Any]]] = []

                    for q, l2p, m_q in decomp:
                        l_list, c_dict = gaunt[(lb, l2p)]
                        dp = 2 * l2p + 1
                        for l in l_list:
                            dl = 2 * l + 1
                            c_l = c_dict[l]
                            t_sub = [
                                [
                                    [
                                        [
                                            sum(
                                                (
                                                    m_q[c][j][p] * c_l[i][p][m]
                                                    for p in range(dp)
                                                ),
                                                mp.mpf(0),
                                            )
                                            for m in range(dl)
                                        ]
                                        for j in range(s2)
                                    ]
                                    for i in range(s1)
                                ]
                                for c in range(cop)
                            ]
                            mx = max(
                                abs(t_sub[c][i][j][m])
                                for c in range(cop)
                                for i in range(s1)
                                for j in range(s2)
                                for m in range(dl)
                            )
                            if mx > mp.mpf("1e-30"):
                                key = (q, l2p, l)
                                if key not in chan_map:
                                    chan_map[key] = len(channels)
                                    channels.append(key)
                                entries.append((chan_map[key], t_sub))

                    op_channels[(op_id, lb, lk)] = channels
                    n_rad = len(channels)
                    l_chan = [l for (_, _, l) in channels]
                    ang_off = []
                    off = 0
                    for l in l_chan:
                        ang_off.append(off)
                        off += 2 * l + 1
                    n_ang = off
                    l_max = max(l_chan) if l_chan else 0

                    nrows = cop * s1 * s2
                    t_full = [[mp.mpf(0)] * n_ang for _ in range(nrows)]
                    for lam, t_sub in entries:
                        a0 = ang_off[lam]
                        dl = 2 * l_chan[lam] + 1
                        for c in range(cop):
                            for i in range(s1):
                                for j in range(s2):
                                    row_idx = (c * s1 + i) * s2 + j
                                    for m in range(dl):
                                        t_full[row_idx][a0 + m] += (
                                            norm_fac * t_sub[c][i][j][m]
                                        )

                    t0 = len(t_val)
                    for r_idx in range(nrows):
                        for a_idx in range(n_ang):
                            v = t_full[r_idx][a_idx]
                            if abs(v) > mp.mpf("1e-30"):
                                t_src.append(r_idx)
                                t_dst.append(a_idx)
                                t_val.append(float(v))
                    t_len = len(t_val) - t0

                    op_t_meta[op_id][lb * 4 + lk] = {
                        "n_rad": n_rad,
                        "n_ang": n_ang,
                        "L_max": l_max,
                        "L_chan": l_chan,
                        "ang_off": ang_off,
                        "t_off": t0,
                        "t_len": t_len,
                    }

        # 5. Compressed radial mu-chain & phi-combine specs for all 5 op-sets
        op_set_defs = (
            ("S", (0,)),
            ("D", (1,)),
            ("Q6", (2,)),
            ("SD", (0, 1)),
            ("SDQ6", (0, 1, 2)),
        )
        phi_sp: list[int] = []
        phi_lam: list[int] = []
        phi_mi: list[int] = []
        phi_val: list[float] = []
        rad_meta: list[list[dict[str, Any]]] = [
            [{} for _ in range(16)] for _ in range(5)
        ]

        for os_id, (_os_name, op_ids) in enumerate(op_set_defs):
            for lb in range(4):
                for lk in range(4):
                    channels = []
                    for oid in op_ids:
                        channels.extend(op_channels[(oid, lb, lk)])
                    n_rad = len(channels)
                    poly_specs = [
                        precompute_channel_poly_u_exact(lb, l2p, q, l)
                        for (q, l2p, l) in channels
                    ]
                    max_j = max(p for p, _ in poly_specs) if poly_specs else 0

                    keys0 = sorted(
                        {
                            (po, pe_b, pe_a)
                            for _, sj in poly_specs
                            for (_, po, pe_b, terms) in sj
                            for (_, pe_a) in terms
                        }
                    )
                    chains_dict: dict[
                        tuple[int, int], list[tuple[int, int, int]]
                    ] = {}
                    for c, b, a in keys0:
                        chains_dict.setdefault((c + b, a - b), []).append(
                            (c, b, a)
                        )

                    chains = []
                    mono_idx: dict[tuple[int, int, int], int] = {}
                    off_m = 0
                    max_po = max_pb = max_pa = 0
                    for ch_k in sorted(
                        chains_dict.values(), key=lambda v: v[0]
                    ):
                        ch_k.sort(key=lambda t: t[1])
                        c0, b0, a0 = ch_k[0]
                        rmax0 = ch_k[-1][1] - b0
                        assert len(ch_k) == rmax0 + 1, f"Gap in chain: {ch_k}"
                        assert c0 >= 0 and b0 >= 0 and a0 >= 0
                        max_po = max(max_po, c0)
                        max_pb = max(max_pb, b0)
                        max_pa = max(max_pa, a0)
                        chains.append((c0, b0, a0, rmax0, off_m))
                        for r in range(rmax0 + 5):
                            mono_idx[(c0 - r, b0 + r, a0 + r)] = off_m + r
                        off_m += rmax0 + 5

                    assert len(chains) <= 6
                    assert off_m <= 52

                    c_mono = [
                        [
                            [[Fraction(0)] * off_m for _ in range(n_rad)]
                            for _ in range(max_j + 1)
                        ]
                        for _ in range(5)
                    ]
                    for lam, (_, sj) in enumerate(poly_specs):
                        for j, po, pe_b, terms in sj:
                            for cv, pe_a in terms:
                                for d in range(5):
                                    for r in range(min(d, j) + 1):
                                        m = d - r
                                        sp_pow = j - r
                                        comb_f = Fraction(
                                            math.comb(d, r)
                                            * (
                                                math.factorial(j)
                                                // math.factorial(j - r)
                                            )
                                        )
                                        mi = mono_idx[
                                            (po - m, pe_b + m, pe_a + m)
                                        ]
                                        c_mono[d][sp_pow][lam][mi] += (
                                            cv * comb_f * Fraction((-1) ** m)
                                        )

                    phi_off = [len(phi_val)]
                    for d in range(5):
                        for sp_pow in range(max_j + 1):
                            for lam in range(n_rad):
                                for mi in range(off_m):
                                    val = c_mono[d][sp_pow][lam][mi]
                                    if val != 0:
                                        phi_sp.append(sp_pow)
                                        phi_lam.append(lam)
                                        phi_mi.append(mi)
                                        phi_val.append(float(val))
                        phi_off.append(len(phi_val))

                    rad_meta[os_id][lb * 4 + lk] = {
                        "n_rad": n_rad,
                        "n_chains": len(chains),
                        "n_mono4": off_m,
                        "max_j": max_j,
                        "max_po": max_po,
                        "max_pB": max_pb,
                        "max_pA": max_pa,
                        "chains": chains,
                        "phi_off": phi_off,
                    }

    # Emit C header sh_tables.h
    out_lines: list[str] = []
    out_lines.append("""/* This file is part of tad-libcint.
 *
 * SPDX-License-Identifier: Apache-2.0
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

/* clang-format off */

/*
 * AUTO-GENERATED exact compile-time tables for the pole-free monomial-compressed
 * solid-harmonic radial-angular kernel (C-SH-eta) for spherical molecular
 * two-centre integrals (ovlp, j, jj packed, and fused S+D / S+D+Q) with
 * l_bra, l_ket <= 3 and derivative orders k = 0..4.
 *
 * Generated using exact symbolic polynomials (sympy) and exact rational
 * arithmetic (fractions.Fraction), evaluated at 50 decimal digits (mpmath)
 * before rounding to IEEE-754 double precision.
 *
 * Regenerate with:
 *   python src/tad_libcint/libs/gto/gen_sh_tables.py
 * Verify consistency with:
 *   python src/tad_libcint/libs/gto/gen_sh_tables.py --check
 *
 * Conventions:
 *   - Real solid harmonics S_{L, M}(R) ordered M = -L..+L, matching libcint's
 *     PYPZPX=ON spherical basis ordering (p = (py, pz, px)).
 *   - Gaunt/multipole coupling tables include exact Racah/libcint normalization
 *     sqrt((2*lb + 1) * (2*lk + 1)) / (4*pi).
 *   - T_src indexes C-order weights/blocks as (c * di + i) * dj + j.
 */

#ifndef TAD_SH_TABLES_H
#define TAD_SH_TABLES_H

#include <stdint.h>

#define SH_MAX_L       3
#define SH_MAX_LMAX    8
#define SH_MAX_ORDER   4
#define SH_MAX_NSYM    15
#define SH_MAX_NGAM    35
#define SH_MAX_NRAD    24
#define SH_MAX_NANG    172
#define SH_MAX_NMONO   52
#define SH_MAX_NCHAINS 6
#define SH_MAX_RLEN    9
#define SH_MAX_J       4

/* Operator set indices into SH_RAD_SPEC */
#define SH_OPSET_S     0
#define SH_OPSET_D     1
#define SH_OPSET_Q6    2
#define SH_OPSET_SD    3
#define SH_OPSET_SDQ6  4

static const int SH_SYM_COUNT[5] = {1, 3, 6, 10, 15};
static const int SH_NGAM[5]      = {1, 4, 10, 20, 35};
""")

    gam_deg = [sum(g) for g in gammas4]
    out_lines.append(fmt_array("SH_GAM_DEG", "uint8_t", gam_deg, per_line=15))
    out_lines.append("")

    # H(R) arrays
    out_lines.append(fmt_array("SH_H_OFF", "uint16_t", h_off, per_line=12))
    out_lines.append(fmt_array("SH_H_PX", "uint8_t", h_px, per_line=16))
    out_lines.append(fmt_array("SH_H_PY", "uint8_t", h_py, per_line=16))
    out_lines.append(fmt_array("SH_H_PZ", "uint8_t", h_pz, per_line=16))
    out_lines.append(fmt_array("SH_H_D", "uint8_t", h_d, per_line=16))
    out_lines.append(
        fmt_array("SH_H_VAL", "double", h_val, per_line=8, is_double=True)
    )
    out_lines.append("")

    # Leibniz arrays
    out_lines.append("static const uint16_t SH_LEIB_OFF[5][36] = {")
    for k in range(5):
        s = ", ".join(str(v) for v in leib_off_by_order[k])
        out_lines.append(f"        {{{s}}},")
    out_lines.append("};")
    out_lines.append(fmt_array("SH_LEIB_A", "uint8_t", leib_a_all, per_line=16))
    out_lines.append(fmt_array("SH_LEIB_G", "uint8_t", leib_g_all, per_line=16))
    out_lines.append(
        fmt_array("SH_LEIB_C", "double", leib_c_all, per_line=8, is_double=True)
    )
    out_lines.append("")

    # Symmetric multi-index +1 and +2 shift tables
    sym_by_k = [multi_indices(k) for k in range(5)]
    sym_map_by_k = [{m: i for i, m in enumerate(sym_by_k[k])} for k in range(5)]

    idx_p1 = [[[0] * 3 for _ in range(10)] for _ in range(5)]
    mult_p1 = [[[0] * 3 for _ in range(10)] for _ in range(5)]
    for k in range(1, 5):
        for bi, (bx, by, bz) in enumerate(sym_by_k[k - 1]):
            b_t = (bx, by, bz)
            for ax in range(3):
                nxt = list(b_t)
                nxt[ax] += 1
                idx_p1[k][bi][ax] = sym_map_by_k[k][tuple(nxt)]
                mult_p1[k][bi][ax] = b_t[ax] + 1

    jj_deltas = (
        (2, 0, 0),
        (1, 1, 0),
        (0, 2, 0),
        (1, 0, 1),
        (0, 1, 1),
        (0, 0, 2),
    )
    idx_p2 = [[[0] * 6 for _ in range(6)] for _ in range(5)]
    mult_p2 = [[[0] * 6 for _ in range(6)] for _ in range(5)]
    for k in range(2, 5):
        for gi, (gx, gy, gz) in enumerate(sym_by_k[k - 2]):
            for p, (dx, dy, dz) in enumerate(jj_deltas):
                nxt_t = (gx + dx, gy + dy, gz + dz)
                idx_p2[k][gi][p] = sym_map_by_k[k][nxt_t]
                if p == 0:
                    mult_p2[k][gi][p] = (gx + 1) * (gx + 2)
                elif p == 1:
                    mult_p2[k][gi][p] = (gx + 1) * (gy + 1)
                elif p == 2:
                    mult_p2[k][gi][p] = (gy + 1) * (gy + 2)
                elif p == 3:
                    mult_p2[k][gi][p] = (gx + 1) * (gz + 1)
                elif p == 4:
                    mult_p2[k][gi][p] = (gy + 1) * (gz + 1)
                else:
                    mult_p2[k][gi][p] = (gz + 1) * (gz + 2)

    out_lines.append("static const uint8_t SH_IDX_PLUS1[5][10][3] = {")
    for k in range(5):
        rows = ", ".join(
            "{" + ",".join(str(v) for v in idx_p1[k][bi]) + "}"
            for bi in range(10)
        )
        out_lines.append(f"        {{{rows}}},")
    out_lines.append("};")
    out_lines.append("static const uint8_t SH_MULT_PLUS1[5][10][3] = {")
    for k in range(5):
        rows = ", ".join(
            "{" + ",".join(str(v) for v in mult_p1[k][bi]) + "}"
            for bi in range(10)
        )
        out_lines.append(f"        {{{rows}}},")
    out_lines.append("};")
    out_lines.append("static const uint8_t SH_IDX_PLUS2[5][6][6] = {")
    for k in range(5):
        rows = ", ".join(
            "{" + ",".join(str(v) for v in idx_p2[k][gi]) + "}"
            for gi in range(6)
        )
        out_lines.append(f"        {{{rows}}},")
    out_lines.append("};")
    out_lines.append("static const uint8_t SH_MULT_PLUS2[5][6][6] = {")
    for k in range(5):
        rows = ", ".join(
            "{" + ",".join(str(v) for v in mult_p2[k][gi]) + "}"
            for gi in range(6)
        )
        out_lines.append(f"        {{{rows}}},")
    out_lines.append("};")
    out_lines.append("")

    # D^{(beta)}_L arrays
    out_lines.append("static const uint16_t SH_DMAT_OFF[9][35] = {")
    for l in range(9):
        s = ", ".join(str(v) for v in dmat_off[l])
        out_lines.append(f"        {{{s}}},")
    out_lines.append("};")
    out_lines.append("static const uint8_t SH_DMAT_LEN[9][35] = {")
    for l in range(9):
        s = ", ".join(str(v) for v in dmat_len[l])
        out_lines.append(f"        {{{s}}},")
    out_lines.append("};")
    out_lines.append(fmt_array("SH_DMAT_ML", "uint8_t", dmat_ml, per_line=16))
    out_lines.append(fmt_array("SH_DMAT_MLP", "uint8_t", dmat_mlp, per_line=16))
    out_lines.append(
        fmt_array("SH_DMAT_VAL", "double", dmat_val, per_line=4, is_double=True)
    )
    out_lines.append("")

    # Single-op T tables (S, D, Q6)
    out_lines.append("""typedef struct {
        uint8_t n_rad;
        uint8_t n_ang;
        uint8_t L_max;
        uint8_t L_chan[10];
        uint8_t ang_off[10];
        uint32_t t_off;
        uint16_t t_len;
} SHSingleOpT;
""")
    out_lines.append(fmt_array("SH_T_SRC", "uint16_t", t_src, per_line=16))
    out_lines.append(fmt_array("SH_T_DST", "uint8_t", t_dst, per_line=16))
    out_lines.append(
        fmt_array("SH_T_VAL", "double", t_val, per_line=4, is_double=True)
    )
    out_lines.append("")

    out_lines.append("static const SHSingleOpT SH_OP_T[3][16] = {")
    for op_id in range(3):
        out_lines.append("        {")
        for idx in range(16):
            m = op_t_meta[op_id][idx]
            lc = m["L_chan"] + [0] * (10 - len(m["L_chan"]))
            ao = m["ang_off"] + [0] * (10 - len(m["ang_off"]))
            lc_s = ", ".join(str(v) for v in lc)
            ao_s = ", ".join(str(v) for v in ao)
            out_lines.append(
                f"                {{{m['n_rad']}, {m['n_ang']}, {m['L_max']}, "
                f"{{{lc_s}}}, {{{ao_s}}}, {m['t_off']}u, {m['t_len']}u}},"
            )
        out_lines.append("        },")
    out_lines.append("};")
    out_lines.append("")

    # Radial mu-chain & phi-combine specs
    out_lines.append("""typedef struct {
        uint8_t c0;
        uint8_t b0;
        uint8_t a0;
        uint8_t rmax0;
        uint8_t mono_off;
} SHChain;

typedef struct {
        uint8_t n_rad;
        uint8_t n_chains;
        uint8_t n_mono4;
        uint8_t max_j;
        uint8_t max_po;
        uint8_t max_pB;
        uint8_t max_pA;
        SHChain chains[SH_MAX_NCHAINS];
        uint32_t phi_off[6];
} SHRadialSpec;
""")
    out_lines.append(fmt_array("SH_PHI_SP", "uint8_t", phi_sp, per_line=16))
    out_lines.append(fmt_array("SH_PHI_LAM", "uint8_t", phi_lam, per_line=16))
    out_lines.append(fmt_array("SH_PHI_MI", "uint8_t", phi_mi, per_line=16))
    out_lines.append(
        fmt_array("SH_PHI_VAL", "double", phi_val, per_line=4, is_double=True)
    )
    out_lines.append("")

    out_lines.append("static const SHRadialSpec SH_RAD_SPEC[5][16] = {")
    for os_id in range(5):
        out_lines.append("        {")
        for idx in range(16):
            m = rad_meta[os_id][idx]
            chs = list(m["chains"]) + [(0, 0, 0, 0, 0)] * (6 - len(m["chains"]))
            ch_s = ", ".join(
                f"{{{c0},{b0},{a0},{rm},{mo}}}" for c0, b0, a0, rm, mo in chs
            )
            po_s = ", ".join(f"{v}u" for v in m["phi_off"])
            out_lines.append(
                f"                {{{m['n_rad']}, {m['n_chains']}, "
                f"{m['n_mono4']}, {m['max_j']}, {m['max_po']}, "
                f"{m['max_pB']}, {m['max_pA']}, {{{ch_s}}}, {{{po_s}}}}},"
            )
        out_lines.append("        },")
    out_lines.append("};")
    out_lines.append("")
    out_lines.append("/* clang-format on */")
    out_lines.append("")
    out_lines.append("#endif /* TAD_SH_TABLES_H */")
    out_lines.append("")
    return "\n".join(out_lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to generate or verify ``sh_tables.h``."""
    parser = argparse.ArgumentParser(
        description="Generate or verify exact C-SH-eta tables in sh_tables.h."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Path to sh_tables.h (default: %(default)s).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if --out differs from the generated output.",
    )
    args = parser.parse_args(argv)

    generated = generate_header()
    if args.check:
        if not args.out.is_file():
            print(f"Missing table header: {args.out}", file=sys.stderr)
            return 1
        existing = args.out.read_text(encoding="utf-8")
        if existing != generated:
            print(
                f"{args.out} is out of date; regenerate with "
                "python src/tad_libcint/libs/gto/gen_sh_tables.py",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {args.out} matches byte-for-byte.")
        return 0

    args.out.write_text(generated, encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
