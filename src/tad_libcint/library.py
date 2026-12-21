# This file is part of tad-libcint, modified from diffqc/dqc.
#
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2024 Grimme Group
#
# Original file licensed under the Apache License, Version 2.0 by diffqc/dqc.
# Modifications made by Grimme Group.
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
Library
=======

The boundary to the compiled *libcint* code. Everything that touches
:mod:`ctypes` lives here: lazy loading of the shared objects, the slot layout
constants of libcint's ``atm``/``bas``/``env`` arrays, and the one raw driver
call that evaluates a two-centre integral. Nothing above this module handles
C pointers.

The shared objects are expected next to this module and are loaded when the
first symbol is accessed.

Example
-------
>>> from tad_libcint.library import CINT
>>> CINT.int1e_ovlp_sph.__name__
'int1e_ovlp_sph'
"""

from __future__ import annotations

import ctypes
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "ATM_SLOTS",
    "BAS_SLOTS",
    "CGTO",
    "CINT",
    "FRAC_CHARGE_NUC",
    "LazySharedLibrary",
    "PTR_ENV_START",
    "has_symbol",
    "int2c",
    "int2c_ao_contract",
    "int2c_lattice",
    "int2c_moments",
    "int2c_moments_ao_contract",
    "int2c_moments_pos_contract",
    "int2c_pos_contract",
]


# Slot layout of libcint's input arrays (see libcint's ``cint.h``).

PTR_ENV_START = 20
"""Number of reserved global slots at the start of ``env``."""

ATM_SLOTS = 6
"""Number of integer slots per atom in ``atm``."""

BAS_SLOTS = 8
"""Number of integer slots per shell in ``bas``."""

FRAC_CHARGE_NUC = 3
"""Nuclear model for (fractional) point charges read from ``env``."""


_SUFFIX = ".dll" if sys.platform == "win32" else ".so"
"""File suffix of the libraries (``.so`` also on macOS, see CMakeLists.txt)."""


class LazySharedLibrary:
    """Shared object that is only loaded once one of its symbols is accessed"""

    def __init__(self, name: str, directory: Path) -> None:
        self.path = directory / f"lib{name}{_SUFFIX}"
        self._lib: ctypes.CDLL | None = None

    def __getattr__(self, symbol: str) -> Any:
        if self._lib is None:
            self._lib = ctypes.cdll.LoadLibrary(str(self.path))
        return getattr(self._lib, symbol)


_HERE = Path(__file__).parent.resolve()

# The libraries carry a suffix to avoid clashing with PySCF's libraries of the
# same name (see `TAD_LIBRARY_SUFFIX` in libs/CMakeLists.txt).

CINT = LazySharedLibrary("cint_tad", _HERE)
"""The *libcint* integral library."""

CGTO = LazySharedLibrary("cgto_tad", _HERE)
"""PySCF's ``libcgto`` with the drivers that fill whole integral matrices."""


def _get_symbol(symbol: str) -> Any:
    """Look up an integral or optimizer symbol in CINT or CGTO."""
    try:
        return getattr(CINT, symbol)
    except AttributeError:
        return getattr(CGTO, symbol)


def has_symbol(symbol: str) -> bool:
    """Check whether *libcint* or *libcgto* exports the given symbol"""
    try:
        _get_symbol(symbol)
    except AttributeError:
        return False
    return True


def _ptr(array: np.ndarray) -> ctypes.c_void_p:
    return array.ctypes.data_as(ctypes.c_void_p)


def _system(
    atm: np.ndarray, bas: np.ndarray, env: np.ndarray, ao_loc: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The arrays of libcint's system in its memory layout and types"""
    return (
        np.ascontiguousarray(atm, dtype=np.int32),
        np.ascontiguousarray(bas, dtype=np.int32),
        np.ascontiguousarray(env, dtype=np.float64),
        np.ascontiguousarray(ao_loc, dtype=np.int32),
    )


def _block_nao(
    ao_loc: np.ndarray, shls_slice: tuple[int, int, int, int]
) -> tuple[int, int]:
    """Number of AOs of the bra and of the ket shells of a block"""
    ish0, ish1, jsh0, jsh1 = shls_slice
    return int(ao_loc[ish1] - ao_loc[ish0]), int(ao_loc[jsh1] - ao_loc[jsh0])


def _component_map(
    comp_shape: tuple[int, ...], components: Sequence[int] | None
) -> tuple[np.ndarray | None, tuple[int, ...]]:
    """
    The flat indices of the components to keep for libcint (``None`` for
    all), and the shape of the kept components
    """
    if components is None:
        return None, comp_shape
    ncomp = math.prod(comp_shape)
    comp_map = np.asarray(components, dtype=np.int32)
    if ((comp_map < 0) | (comp_map >= ncomp)).any():
        raise ValueError(f"Components {components} out of {ncomp}.")
    return comp_map, (len(comp_map),)


_SH_PRIMAL_OPS: dict[tuple[str, tuple[int, ...] | None], tuple[int, bool]] = {
    ("int1e_ovlp_sph", None): (0, False),
    ("int1e_j_sph", None): (1, False),
    ("int1e_jj_sph", (0, 3, 4, 6, 7, 8)): (2, False),
    ("int1e_jj_sph", None): (2, True),
}
_UNPACK_JJ = (0, 1, 3, 1, 2, 4, 3, 4, 5)


def int2c(
    symbol: str,
    comp_shape: tuple[int, ...],
    hermitian: bool,
    *,
    shls_slice: tuple[int, int, int, int],
    pairs: np.ndarray | None = None,
    components: Sequence[int] | None = None,
    atm: np.ndarray,
    bas: np.ndarray,
    env: np.ndarray,
    ao_loc: np.ndarray,
) -> np.ndarray:
    """
    Evaluate a block of a two-centre integral with libcint.

    Parameters
    ----------
    symbol : str
        Name of the libcint function, e.g. ``"int1e_ovlp_sph"``.
    comp_shape : tuple[int, ...]
        Shape of the integral's components, e.g. ``(3,)`` for a dipole.
    hermitian : bool
        Only compute the lower triangle and mirror it. Must only be set for
        integrals that are symmetric under exchange of bra and ket, and for
        blocks with the same bra and ket shells.
    shls_slice : tuple[int, int, int, int]
        First and last (exclusive) shell of the bra and of the ket.
    pairs : np.ndarray | None, optional
        Bra and ket shells of the shell pairs to evaluate, shape
        ``(npairs, 2)``. The elements of all other shell pairs are zero.
        Defaults to all shell pairs of the slice.
    components : Sequence[int] | None, optional
        Flat indices of the components to keep, in this order. The others
        are never stored, not even temporarily for the whole block. Defaults
        to all components.
    atm : np.ndarray
        Atom slots, shape ``(nat, ATM_SLOTS)``, ``int32``.
    bas : np.ndarray
        Shell slots, shape ``(nsh, BAS_SLOTS)``, ``int32``.
    env : np.ndarray
        Floating point environment, ``float64``.
    ao_loc : np.ndarray
        Offset of each shell's first AO, shape ``(nsh + 1,)``, ``int32``.

    Returns
    -------
    np.ndarray
        Integral of shape ``(*comp_shape, nao_bra, nao_ket)``, or
        ``(len(components), nao_bra, nao_ket)``.
    """
    atm, bas, env, ao_loc = _system(atm, bas, env, ao_loc)

    nat, nsh = len(atm), len(bas)
    nao_bra, nao_ket = _block_nao(ao_loc, shls_slice)
    ncomp = math.prod(comp_shape)
    comp_map, out_shape = _component_map(comp_shape, components)

    # libcint fills each component in column-major order
    shape = (math.prod(out_shape), nao_ket, nao_bra)
    out = np.empty(shape) if pairs is None else np.zeros(shape)

    sh_key = (symbol, None if components is None else tuple(components))
    sh_spec = _SH_PRIMAL_OPS.get(sh_key)
    if sh_spec is not None:
        sh_op, unpack_jj = sh_spec
        sh_buf = (
            np.zeros((6, nao_ket, nao_bra), dtype=np.float64)
            if unpack_jj
            else out
        )
        _pairs = (
            None
            if pairs is None
            else np.ascontiguousarray(pairs, dtype=np.int32)
        )
        _shls = (ctypes.c_int * 4)(*shls_slice)
        if CGTO.GTOint2c_sh(
            ctypes.c_int(sh_op),
            ctypes.c_int(int(hermitian)),
            _ptr(sh_buf),
            _shls,
            None if _pairs is None else _ptr(_pairs),
            ctypes.c_int(0 if _pairs is None else len(_pairs)),
            _ptr(ao_loc),
            _ptr(atm),
            ctypes.c_int(nat),
            _ptr(bas),
            ctypes.c_int(nsh),
            _ptr(env),
        ):
            if unpack_jj:
                out[...] = sh_buf[_UNPACK_JJ, :, :]
            return out.swapaxes(-1, -2).reshape(*out_shape, nao_bra, nao_ket)

    # optimizer with precomputed, geometry-dependent data (must not outlive
    # the `env` it was created from)
    opt = ctypes.c_void_p()
    optimizer = _get_symbol(symbol.rsplit("_", 1)[0] + "_optimizer")
    optimizer(ctypes.byref(opt), _ptr(atm), nat, _ptr(bas), nsh, _ptr(env))

    block = (
        _get_symbol(symbol),
        _ptr(out),
        ncomp,
        None if comp_map is None else _ptr(comp_map),
        0 if comp_map is None else len(comp_map),
        int(hermitian),
        (ctypes.c_int * 4)(*shls_slice),
    )
    system = (_ptr(ao_loc), opt, _ptr(atm), nat, _ptr(bas), nsh, _ptr(env))
    try:
        if pairs is None:
            CGTO.GTOint2c(*block, *system)
        else:
            pairs = np.ascontiguousarray(pairs, dtype=np.int32)
            CGTO.GTOint2c_pairs(*block, _ptr(pairs), len(pairs), *system)
    finally:
        CINT.CINTdel_optimizer(ctypes.byref(opt))

    return out.swapaxes(-1, -2).reshape(*out_shape, nao_bra, nao_ket)


def int2c_lattice(
    symbol: str,
    comp_shape: tuple[int, ...],
    *,
    shls_slice: tuple[int, int, int, int],
    pairs: np.ndarray,
    translations: np.ndarray,
    weights: np.ndarray,
    components: Sequence[int] | None = None,
    atm: np.ndarray,
    bas: np.ndarray,
    env: np.ndarray,
    ao_loc: np.ndarray,
) -> np.ndarray:
    """
    Evaluate weighted lattice sums of a block of a two-centre integral.

    For each weight row ``w``, the sum over the shell pairs and images
    ``(ish, jsh, L)`` of ``weights[w, L] * (ish | op | jsh + T_L)``, with
    the ket shell moved by the translation ``T_L``. The ket shells must
    belong to atoms of their own, not to atoms of a bra shell.

    Parameters
    ----------
    symbol : str
        Name of the libcint function, e.g. ``"int1e_ovlp_sph"``.
    comp_shape : tuple[int, ...]
        Shape of the integral's components, e.g. ``(3,)`` for a dipole.
    shls_slice : tuple[int, int, int, int]
        First and last (exclusive) shell of the bra and of the ket.
    pairs : np.ndarray
        Bra shell, ket shell and image of each term, shape ``(nterms, 3)``,
        sorted by bra shell, then ket shell. The elements of all other
        shell pairs are zero.
    translations : np.ndarray
        Translation of each image in Bohr, shape ``(nimg, 3)``.
    weights : np.ndarray
        Weight of each image in each sum, shape ``(nw, nimg)``.
    components : Sequence[int] | None, optional
        Flat indices of the components to keep, in this order. Defaults to
        all components.
    atm : np.ndarray
        Atom slots, shape ``(nat, ATM_SLOTS)``, ``int32``.
    bas : np.ndarray
        Shell slots, shape ``(nsh, BAS_SLOTS)``, ``int32``.
    env : np.ndarray
        Floating point environment, ``float64``.
    ao_loc : np.ndarray
        Offset of each shell's first AO, shape ``(nsh + 1,)``, ``int32``.

    Returns
    -------
    np.ndarray
        Sums of shape ``(nw, *comp_shape, nao_bra, nao_ket)``, or
        ``(nw, len(components), nao_bra, nao_ket)``.
    """
    atm, bas, env, ao_loc = _system(atm, bas, env, ao_loc)
    translations = np.ascontiguousarray(translations, dtype=np.float64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)

    nat, nsh = len(atm), len(bas)
    nw, nimg = weights.shape
    if translations.shape != (nimg, 3):
        raise ValueError(
            f"Expected translations of shape ({nimg}, 3), got "
            f"{translations.shape}."
        )
    nao_bra, nao_ket = _block_nao(ao_loc, shls_slice)
    ncomp = math.prod(comp_shape)
    comp_map, out_shape = _component_map(comp_shape, components)

    # the images of each shell pair: consecutive terms of the same pair
    pairs = np.ascontiguousarray(pairs, dtype=np.int32)
    first = np.ones(len(pairs), dtype=bool)
    first[1:] = (pairs[1:, :2] != pairs[:-1, :2]).any(-1)
    pair_loc = np.append(np.flatnonzero(first), len(pairs)).astype(np.int32)
    shell_pairs = np.ascontiguousarray(pairs[first, :2])
    images = np.ascontiguousarray(pairs[:, 2])
    if len(images) > 0 and (images.min() < 0 or images.max() >= nimg):
        raise ValueError(f"Image indices out of {nimg} images.")

    # libcint fills each component in column-major order
    out = np.zeros((nw, math.prod(out_shape), nao_ket, nao_bra))
    CGTO.GTOint2c_lattice(
        _get_symbol(symbol),
        _ptr(out),
        ncomp,
        None if comp_map is None else _ptr(comp_map),
        0 if comp_map is None else len(comp_map),
        (ctypes.c_int * 4)(*shls_slice),
        _ptr(shell_pairs),
        len(shell_pairs),
        _ptr(pair_loc),
        _ptr(images),
        _ptr(translations),
        _ptr(weights),
        nimg,
        nw,
        _ptr(ao_loc),
        _ptr(atm),
        nat,
        _ptr(bas),
        nsh,
        _ptr(env),
        len(env),
    )
    return out.swapaxes(-1, -2).reshape(nw, *out_shape, nao_bra, nao_ket)


_OP_IDS: dict[tuple[str, bool], int] = {
    ("ovlp", False): 0,
    ("j", False): 1,
    ("jj", True): 2,
    ("jj", False): 3,
}
_OP_COP = (1, 3, 6, 9)


def _contract_op_id(op: str, packed: bool) -> int:
    """Return the C ``op_id`` for a translation-invariant central operator."""
    key = (op, packed if op == "jj" else False)
    if key not in _OP_IDS:
        raise ValueError(
            f"Unsupported direct-contraction operator '{op}' (packed={packed})."
        )
    return _OP_IDS[key]


def _pack_u_arrays(
    us: Sequence[np.ndarray],
    map_us: Sequence[np.ndarray | None],
) -> tuple[
    list[np.ndarray],
    list[np.ndarray | None],
    Any,
    Any,
]:
    """Convert displacement vectors and index maps to C pointer arrays."""
    nvec = len(us)
    if nvec == 0:
        return [], [], None, None

    u_arrs = [np.ascontiguousarray(u, dtype=np.float64) for u in us]
    m_arrs = [
        None if m is None else np.ascontiguousarray(m, dtype=np.int32)
        for m in map_us
    ]
    u_ptrs = (ctypes.c_void_p * nvec)(*(_ptr(u) for u in u_arrs))
    m_ptrs = (ctypes.c_void_p * nvec)(
        *(None if m is None else _ptr(m) for m in m_arrs)
    )
    return u_arrs, m_arrs, u_ptrs, m_ptrs


def int2c_pos_contract(
    op: str,
    packed: bool,
    order: int,
    spherical: bool,
    hermitian: bool,
    *,
    weights: np.ndarray,
    b_out: int,
    b_red: int,
    map_weights: np.ndarray | None,
    us: Sequence[np.ndarray],
    map_us: Sequence[np.ndarray | None],
    pairs: np.ndarray | None,
    atm: np.ndarray,
    bas: np.ndarray,
    env: np.ndarray,
    ao_loc: np.ndarray,
) -> np.ndarray:
    """
    Contract packed symmetric position derivatives of order 1..4 directly
    over shell pairs into per-atom vectors of shape ``(b_out, nat, 3)``.
    """
    atm, bas, env, ao_loc = _system(atm, bas, env, ao_loc)
    nat, nsh = len(atm), len(bas)
    out = np.zeros((b_out, nat, 3), dtype=np.float64)
    if nsh == 0 or b_out == 0 or b_red == 0:
        return out

    op_id = _contract_op_id(op, packed)
    if weights.dtype != np.float64:
        weights = weights.astype(np.float64, copy=False)
    b_w = weights.shape[0]
    w_sb, w_sc, w_si, w_sj = (s // weights.itemsize for s in weights.strides)
    map_w = (
        None
        if map_weights is None
        else np.ascontiguousarray(map_weights, dtype=np.int32)
    )
    unused_u_arrs, unused_m_arrs, u_ptrs, m_ptrs = _pack_u_arrays(us, map_us)
    pairs_c = (
        None if pairs is None else np.ascontiguousarray(pairs, dtype=np.int32)
    )

    CGTO.GTOint2c_pos_contract(
        ctypes.c_int(order),
        ctypes.c_int(op_id),
        ctypes.c_int(int(spherical)),
        ctypes.c_int(int(hermitian)),
        _ptr(out),
        _ptr(weights),
        ctypes.c_ssize_t(w_sb),
        ctypes.c_ssize_t(w_sc),
        ctypes.c_ssize_t(w_si),
        ctypes.c_ssize_t(w_sj),
        ctypes.c_int(b_out),
        ctypes.c_int(b_red),
        None if map_w is None else _ptr(map_w),
        ctypes.c_int(b_w),
        u_ptrs,
        m_ptrs,
        None if pairs_c is None else _ptr(pairs_c),
        ctypes.c_int(0 if pairs_c is None else len(pairs_c)),
        _ptr(ao_loc),
        _ptr(atm),
        ctypes.c_int(nat),
        _ptr(bas),
        ctypes.c_int(nsh),
        _ptr(env),
    )
    return out


def int2c_ao_contract(
    op: str,
    packed: bool,
    order: int,
    spherical: bool,
    hermitian: bool,
    *,
    b_out: int,
    b_red: int,
    us: Sequence[np.ndarray],
    map_us: Sequence[np.ndarray | None],
    pairs: np.ndarray | None,
    atm: np.ndarray,
    bas: np.ndarray,
    env: np.ndarray,
    ao_loc: np.ndarray,
) -> np.ndarray:
    """
    Contract packed symmetric position derivatives of order 1..4 directly
    over shell pairs into AO matrices of shape ``(b_out, cop, nao, nao)``.
    """
    atm, bas, env, ao_loc = _system(atm, bas, env, ao_loc)
    nat, nsh = len(atm), len(bas)
    nao = int(ao_loc[-1])
    op_id = _contract_op_id(op, packed)
    cop = _OP_COP[op_id]

    out = np.zeros((b_out, cop, nao, nao), dtype=np.float64)
    if nsh == 0 or b_out == 0 or b_red == 0:
        return out.swapaxes(-1, -2)

    unused_u_arrs, unused_m_arrs, u_ptrs, m_ptrs = _pack_u_arrays(us, map_us)
    pairs_c = (
        None if pairs is None else np.ascontiguousarray(pairs, dtype=np.int32)
    )

    CGTO.GTOint2c_ao_contract(
        ctypes.c_int(order),
        ctypes.c_int(op_id),
        ctypes.c_int(int(spherical)),
        ctypes.c_int(int(hermitian)),
        _ptr(out),
        ctypes.c_int(b_out),
        ctypes.c_int(b_red),
        u_ptrs,
        m_ptrs,
        None if pairs_c is None else _ptr(pairs_c),
        ctypes.c_int(0 if pairs_c is None else len(pairs_c)),
        _ptr(ao_loc),
        _ptr(atm),
        ctypes.c_int(nat),
        _ptr(bas),
        ctypes.c_int(nsh),
        _ptr(env),
    )
    return out.swapaxes(-1, -2)


def int2c_moments(
    max_order: int,
    *,
    pairs: np.ndarray | None,
    atm: np.ndarray,
    bas: np.ndarray,
    env: np.ndarray,
    ao_loc: np.ndarray,
) -> tuple[np.ndarray, ...] | None:
    """
    Evaluate spherical overlap and ket-centred dipole (and packed quadrupole
    when ``max_order == 2``) in one canonical upper-triangle pass.

    Returns ``None`` if the basis is outside the C-SH-eta fast path
    (``max_l > 3`` or ``nctr > 1``).
    """
    _atm, _bas, _env, _ao_loc = _system(atm, bas, env, ao_loc)
    nat, nsh = len(_atm), len(_bas)
    nao = int(_ao_loc[-1])

    out_s = np.zeros((nao, nao), dtype=np.float64)
    out_d = np.zeros((3, nao, nao), dtype=np.float64)
    out_q = (
        np.zeros((6, nao, nao), dtype=np.float64) if max_order == 2 else None
    )
    if nsh == 0:
        if out_q is None:
            return (out_s, out_d)
        return (out_s, out_d, out_q)

    _pairs = (
        None if pairs is None else np.ascontiguousarray(pairs, dtype=np.int32)
    )
    ok = CGTO.GTOint2c_moments(
        ctypes.c_int(max_order),
        _ptr(out_s),
        _ptr(out_d),
        None if out_q is None else _ptr(out_q),
        None if _pairs is None else _ptr(_pairs),
        ctypes.c_int(0 if _pairs is None else len(_pairs)),
        _ptr(_ao_loc),
        _ptr(_atm),
        ctypes.c_int(nat),
        _ptr(_bas),
        ctypes.c_int(nsh),
        _ptr(_env),
    )
    if not ok:
        return None
    if out_q is None:
        return (out_s.swapaxes(-1, -2), out_d.swapaxes(-1, -2))
    return (
        out_s.swapaxes(-1, -2),
        out_d.swapaxes(-1, -2),
        out_q.swapaxes(-1, -2),
    )


def _prep_moments_weight(
    weights: np.ndarray | None,
    map_weights: np.ndarray | None,
    has_comp: bool,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    Any,
    tuple[int, ...],
    Any,
    int,
]:
    """Prepare one optional weight array and its batch map for C FFI."""
    if weights is None:
        zeros = (0, 0, 0, 0) if has_comp else (0, 0, 0)
        return None, None, None, zeros, None, 0
    _w = (
        weights
        if weights.dtype == np.float64
        else weights.astype(np.float64, copy=False)
    )
    _m = (
        None
        if map_weights is None
        else np.ascontiguousarray(map_weights, dtype=np.int32)
    )
    strides = tuple(s // _w.itemsize for s in _w.strides)
    return (
        _w,
        _m,
        _ptr(_w),
        strides,
        None if _m is None else _ptr(_m),
        int(_w.shape[0]),
    )


def int2c_moments_pos_contract(
    max_order: int,
    order: int,
    *,
    weights_s: np.ndarray | None,
    map_weights_s: np.ndarray | None,
    weights_d: np.ndarray | None,
    map_weights_d: np.ndarray | None,
    weights_q: np.ndarray | None,
    map_weights_q: np.ndarray | None,
    b_out: int,
    b_red: int,
    us: Sequence[np.ndarray],
    map_us: Sequence[np.ndarray | None],
    pairs: np.ndarray | None,
    atm: np.ndarray,
    bas: np.ndarray,
    env: np.ndarray,
    ao_loc: np.ndarray,
) -> np.ndarray:
    """
    Fused canonical-triangle position contraction of orders 1..4 for spherical
    ``(S, D)`` or ``(S, D, Q)`` into per-atom vectors ``(b_out, nat, 3)``.

    Requires ``max_order in (1, 2)``, ``1 <= order <= 4``, ``max_l <= 3``, and
    ``nctr == 1`` for every shell in ``bas``.

    Raises
    ------
    ValueError
        If ``max_order``, ``order``, or ``bas`` is outside the supported
        C-SH-eta moments domain.
    """
    _atm, _bas, _env, _ao_loc = _system(atm, bas, env, ao_loc)
    nat, nsh = len(_atm), len(_bas)
    if max_order not in (1, 2) or not 1 <= order <= 4:
        raise ValueError(
            "int2c_moments_pos_contract requires max_order in (1, 2), "
            "1 <= order <= 4, max_l <= 3, and nctr == 1; "
            f"got max_order={max_order}, order={order}."
        )
    out = np.zeros((b_out, nat, 3), dtype=np.float64)
    if nsh == 0 or b_out == 0 or b_red == 0:
        if nsh > 0 and (
            int(_bas[:, 1].max()) > 3
            or int(_bas[:, 1].min()) < 0
            or bool((_bas[:, 3] != 1).any())
        ):
            raise ValueError(
                "int2c_moments_pos_contract requires max_order in (1, 2), "
                "1 <= order <= 4, max_l <= 3, and nctr == 1."
            )
        return out

    unused_ws, unused_ms, ws_p, ws_st, ms_p, b_ws = _prep_moments_weight(
        weights_s, map_weights_s, False
    )
    unused_wd, unused_md, wd_p, wd_st, md_p, b_wd = _prep_moments_weight(
        weights_d, map_weights_d, True
    )
    unused_wq, unused_mq, wq_p, wq_st, mq_p, b_wq = _prep_moments_weight(
        weights_q if max_order == 2 else None,
        map_weights_q if max_order == 2 else None,
        True,
    )
    unused_u_arrs, unused_m_arrs, u_ptrs, m_ptrs = _pack_u_arrays(us, map_us)
    _pairs = (
        None if pairs is None else np.ascontiguousarray(pairs, dtype=np.int32)
    )

    fn = CGTO.GTOint2c_moments_pos_contract
    fn.restype = ctypes.c_int
    ok = fn(
        ctypes.c_int(order),
        ctypes.c_int(max_order),
        _ptr(out),
        ws_p,
        ctypes.c_ssize_t(ws_st[0]),
        ctypes.c_ssize_t(ws_st[1]),
        ctypes.c_ssize_t(ws_st[2]),
        ms_p,
        ctypes.c_int(b_ws),
        wd_p,
        ctypes.c_ssize_t(wd_st[0]),
        ctypes.c_ssize_t(wd_st[1]),
        ctypes.c_ssize_t(wd_st[2]),
        ctypes.c_ssize_t(wd_st[3]),
        md_p,
        ctypes.c_int(b_wd),
        wq_p,
        ctypes.c_ssize_t(wq_st[0]),
        ctypes.c_ssize_t(wq_st[1]),
        ctypes.c_ssize_t(wq_st[2]),
        ctypes.c_ssize_t(wq_st[3]),
        mq_p,
        ctypes.c_int(b_wq),
        ctypes.c_int(b_out),
        ctypes.c_int(b_red),
        u_ptrs,
        m_ptrs,
        None if _pairs is None else _ptr(_pairs),
        ctypes.c_int(0 if _pairs is None else len(_pairs)),
        _ptr(_ao_loc),
        _ptr(_atm),
        ctypes.c_int(nat),
        _ptr(_bas),
        ctypes.c_int(nsh),
        _ptr(_env),
    )
    if not ok:
        raise ValueError(
            "int2c_moments_pos_contract requires max_order in (1, 2), "
            "1 <= order <= 4, max_l <= 3, and nctr == 1; "
            f"got max_order={max_order}, order={order}."
        )
    return out


def int2c_moments_ao_contract(
    max_order: int,
    order: int,
    *,
    need_s: bool,
    need_d: bool,
    need_q: bool,
    b_out: int,
    b_red: int,
    us: Sequence[np.ndarray],
    map_us: Sequence[np.ndarray | None],
    pairs: np.ndarray | None,
    atm: np.ndarray,
    bas: np.ndarray,
    env: np.ndarray,
    ao_loc: np.ndarray,
) -> tuple[np.ndarray | None, ...]:
    """
    Fused canonical-triangle AO contraction of orders 1..4 for spherical
    ``(S, D)`` or ``(S, D, Q)``. Unrequested outputs are ``None``.

    Requires ``max_order in (1, 2)``, ``1 <= order <= 4``, ``max_l <= 3``, and
    ``nctr == 1`` for every shell in ``bas``.

    Raises
    ------
    ValueError
        If ``max_order``, ``order``, or ``bas`` is outside the supported
        C-SH-eta moments domain.
    """
    _atm, _bas, _env, _ao_loc = _system(atm, bas, env, ao_loc)
    nat, nsh = len(_atm), len(_bas)
    if max_order not in (1, 2) or not 1 <= order <= 4:
        raise ValueError(
            "int2c_moments_ao_contract requires max_order in (1, 2), "
            "1 <= order <= 4, max_l <= 3, and nctr == 1; "
            f"got max_order={max_order}, order={order}."
        )
    nao = int(_ao_loc[-1])
    want_q = need_q and max_order == 2

    out_s = np.zeros((b_out, nao, nao), dtype=np.float64) if need_s else None
    out_d = np.zeros((b_out, 3, nao, nao), dtype=np.float64) if need_d else None
    out_q = np.zeros((b_out, 6, nao, nao), dtype=np.float64) if want_q else None

    if nsh > 0 and b_out > 0 and b_red > 0 and (need_s or need_d or want_q):
        unused_u_arrs, unused_m_arrs, u_ptrs, m_ptrs = _pack_u_arrays(
            us, map_us
        )
        _pairs = (
            None
            if pairs is None
            else np.ascontiguousarray(pairs, dtype=np.int32)
        )
        fn = CGTO.GTOint2c_moments_ao_contract
        fn.restype = ctypes.c_int
        ok = fn(
            ctypes.c_int(order),
            ctypes.c_int(max_order),
            None if out_s is None else _ptr(out_s),
            None if out_d is None else _ptr(out_d),
            None if out_q is None else _ptr(out_q),
            ctypes.c_int(b_out),
            ctypes.c_int(b_red),
            u_ptrs,
            m_ptrs,
            None if _pairs is None else _ptr(_pairs),
            ctypes.c_int(0 if _pairs is None else len(_pairs)),
            _ptr(_ao_loc),
            _ptr(_atm),
            ctypes.c_int(nat),
            _ptr(_bas),
            ctypes.c_int(nsh),
            _ptr(_env),
        )
        if not ok:
            raise ValueError(
                "int2c_moments_ao_contract requires max_order in (1, 2), "
                "1 <= order <= 4, max_l <= 3, and nctr == 1; "
                f"got max_order={max_order}, order={order}."
            )
    elif nsh > 0 and (
        int(_bas[:, 1].max()) > 3
        or int(_bas[:, 1].min()) < 0
        or bool((_bas[:, 3] != 1).any())
    ):
        raise ValueError(
            "int2c_moments_ao_contract requires max_order in (1, 2), "
            "1 <= order <= 4, max_l <= 3, and nctr == 1."
        )

    res_s = None if out_s is None else out_s.swapaxes(-1, -2)
    res_d = None if out_d is None else out_d.swapaxes(-1, -2)
    if max_order == 1:
        return (res_s, res_d)
    res_q = None if out_q is None else out_q.swapaxes(-1, -2)
    return (res_s, res_d, res_q)
