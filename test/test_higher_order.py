# This file is part of tad-libcint.
#
# SPDX-Identifier: Apache-2.0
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
Test higher-order position derivatives (k = 1..4), direct C shell-pair
contractions, memory-safe graph retention, and fallback chunking.
"""

from __future__ import annotations

import ctypes
import importlib.util
from dataclasses import replace
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from tad_mctc.io.structure import Structure, pack_structures
from tad_mctc.tools.testing import requires_compile
from torch import Tensor
from torch.func import grad, jacfwd, jacrev, jvp, vjp, vmap

from tad_libcint import (
    Basis,
    Shell,
    int1e,
    integrals,
    library,
    moments,
    overlap,
)

from .data import DIMER, OH, WATER, element_shells


def _integral_fn(
    name: str, basis: Basis, structure: Structure, packed: bool = True
) -> Any:
    """Return a pure position-to-integral callable for `structure`."""

    def evaluate(positions: Tensor) -> Tensor:
        return int1e(
            name, basis, structure.replace(positions=positions), packed=packed
        )

    return evaluate


def _nonlinear_loss(
    name: str, basis: Basis, structure: Structure, packed: bool = True
) -> Any:
    """Return a nonlinear scalar objective of `int1e(name, ...)`."""
    evaluate = _integral_fn(name, basis, structure, packed=packed)

    def loss(positions: Tensor) -> Tensor:
        val = evaluate(positions)
        return val.pow(2).sum() + 0.1 * val.pow(3).sum()

    return loss


@pytest.mark.parametrize(
    "name, packed",
    [("ovlp", False), ("j", False), ("jj", True), ("jj", False)],
)
def test_third_order_all_modes(name: str, packed: bool, basis: Basis) -> None:
    """All four reverse/forward k=3 stacks match each other via direct C."""
    _ = basis.alphas, basis.coeffs
    loss = _nonlinear_loss(name, basis, OH, packed=packed)
    pos = OH.positions

    ref = jacrev(jacrev(grad(loss)))(pos)
    for fn in (
        jacfwd(jacfwd(grad(loss))),
        jacfwd(jacrev(grad(loss))),
        jacrev(jacfwd(grad(loss))),
    ):
        torch.testing.assert_close(fn(pos), ref, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(
    "name, packed",
    [("ovlp", False), ("j", False), ("jj", True), ("jj", False)],
)
def test_fourth_order_directional_and_eager(
    name: str, packed: bool, basis: Basis
) -> None:
    """Order-4 derivatives agree across jvp^4, mixed rev/fwd, eager AD, and FD."""
    _ = basis.alphas, basis.coeffs
    loss = _nonlinear_loss(name, basis, WATER, packed=packed)
    pos = WATER.positions

    gen = torch.Generator().manual_seed(11)
    v1 = torch.randn(pos.shape, dtype=pos.dtype, generator=gen)
    v2 = torch.randn(pos.shape, dtype=pos.dtype, generator=gen)
    v3 = torch.randn(pos.shape, dtype=pos.dtype, generator=gen)
    v4 = torch.randn(pos.shape, dtype=pos.dtype, generator=gen)

    def d1(p: Tensor) -> Tensor:
        return jvp(loss, (p,), (v1,))[1]

    def d2(p: Tensor) -> Tensor:
        return jvp(d1, (p,), (v2,))[1]

    def d3(p: Tensor) -> Tensor:
        return jvp(d2, (p,), (v3,))[1]

    val_jvp4 = jvp(d3, (pos,), (v4,))[1]

    g1 = grad(loss)

    def jg1(p: Tensor) -> Tensor:
        return jvp(g1, (p,), (v1,))[1]

    def jjg1(p: Tensor) -> Tensor:
        return jvp(jg1, (p,), (v2,))[1]

    val_jjjg = (jvp(jjg1, (pos,), (v3,))[1] * v4).sum()
    val_rev_d3 = (grad(d3)(pos) * v4).sum()

    p_ag = pos.clone().requires_grad_(True)
    ag1 = torch.autograd.grad(loss(p_ag), p_ag, create_graph=True)[0]
    ag2 = torch.autograd.grad((ag1 * v1).sum(), p_ag, create_graph=True)[0]
    ag3 = torch.autograd.grad((ag2 * v2).sum(), p_ag, create_graph=True)[0]
    ag4 = torch.autograd.grad((ag3 * v3).sum(), p_ag)[0]
    val_ag4 = (ag4 * v4).sum()

    eps = 1e-4
    val_fd4 = (d3(pos + eps * v4) - d3(pos - eps * v4)) / (2.0 * eps)

    torch.testing.assert_close(val_jjjg, val_jvp4, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(val_rev_d3, val_jvp4, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(val_ag4, val_jvp4, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(val_jvp4, val_fd4, rtol=1e-4, atol=1e-4)


def test_fourth_order_full_tensor_oh() -> None:
    """Full order-4 tensor matches across jacfwd^3(grad) and jacrev(jacfwd^2(grad))."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    loss = _nonlinear_loss("ovlp", basis, OH, packed=False)
    pos = OH.positions

    t_fff = jacfwd(jacfwd(jacfwd(grad(loss))))(pos)
    t_rff = jacrev(jacfwd(jacfwd(grad(loss))))(pos)
    torch.testing.assert_close(t_fff, t_rff, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(
    "name, packed", [("ovlp", False), ("j", False), ("jj", True)]
)
def test_ip4_direct_symbol(name: str, packed: bool, basis: Basis) -> None:
    """Direct int1e('ipipipip<op>') matches central FD of int1e('ipipip<op>')."""
    pos = OH.positions
    got = int1e(f"ipipipip{name}", basis, OH, packed=packed)
    assert got.shape[:4] == (3, 3, 3, 3)

    eps = 1e-4
    p_plus = pos.clone()
    p_plus[0, 0] += eps
    p_minus = pos.clone()
    p_minus[0, 0] -= eps
    fd_x = -(
        int1e(
            f"ipipip{name}", basis, OH.replace(positions=p_plus), packed=packed
        )
        - int1e(
            f"ipipip{name}", basis, OH.replace(positions=p_minus), packed=packed
        )
    ) / (2.0 * eps)

    ao_to_atom = basis.layout(OH.numbers).ao_to_atom
    a0, a1 = ao_to_atom == 0, ao_to_atom == 1
    torch.testing.assert_close(
        got[0, ..., a0, :][..., a1],
        fd_x[..., a0, :][..., a1],
        rtol=1e-4,
        atol=1e-5,
    )


def test_fifth_order_raises_not_implemented() -> None:
    """Order-5 position derivatives raise NotImplementedError cleanly."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    loss = _nonlinear_loss("ovlp", basis, OH, packed=False)
    pos = OH.positions.clone().requires_grad_(True)
    v = torch.ones_like(pos)

    g = torch.autograd.grad(loss(pos), pos, create_graph=True)[0]
    for _ in range(3):
        g = torch.autograd.grad((g * v).sum(), pos, create_graph=True)[0]

    with pytest.raises(NotImplementedError, match="above order 4"):
        torch.autograd.grad((g * v).sum(), pos)


def test_no_derivative_integral_saved_for_backward() -> None:
    """Direct C path never saves (3^k, cop, nao, nao) tensors across k=1..4."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    layout = basis.layout(WATER.numbers)
    max_allowed = 6 * layout.nao * layout.nao  # at most the primal jj matrix

    saved_numels: list[int] = []

    def pack(tensor: Tensor) -> Tensor:
        saved_numels.append(tensor.numel())
        return tensor

    def unpack(tensor: Tensor) -> Tensor:
        return tensor

    pos = WATER.positions.clone().requires_grad_(True)
    v = torch.ones_like(pos)
    loss = _nonlinear_loss("jj", basis, WATER, packed=True)

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        g = torch.autograd.grad(loss(pos), pos, create_graph=True)[0]
        for _ in range(3):
            g = torch.autograd.grad((g * v).sum(), pos, create_graph=True)[0]

    assert max(saved_numels) <= max_allowed


def test_direct_path_screening_chunking_and_float32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Screening, batch chunking, and float32 work on the direct C path."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    loss = _nonlinear_loss("jj", basis, DIMER, packed=True)
    pos = DIMER.positions

    ref_h = jacrev(grad(loss))(pos)
    monkeypatch.setattr(integrals, "_SCREENING_MIN_PAIRS", 0)
    monkeypatch.setattr(integrals, "_POS_CHUNK_OUT", 1)
    monkeypatch.setattr(integrals, "_POS_CHUNK_MAP", 1)
    got_h = jacrev(grad(loss))(pos)
    torch.testing.assert_close(got_h, ref_h, rtol=1e-12, atol=1e-12)

    basis32 = basis.to(dtype=torch.float32)
    _ = basis32.alphas, basis32.coeffs
    water32 = WATER.to(dtype=torch.float32)
    loss32 = _nonlinear_loss("j", basis32, water32, packed=False)
    h32 = jacrev(grad(loss32))(water32.positions)
    assert h32.dtype == torch.float32
    assert torch.isfinite(h32).all()


def test_fallback_chunk_budget_and_direct_call_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback _working_elements scales with AO matrix size, not just 3*nat."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    func0 = integrals._StructureIntegral(  # pylint: disable=protected-access
        integrals.IntegralName.parse("r0"), basis
    )
    func1 = (
        integrals._VectorJacobianProduct(  # pylint: disable=protected-access
            func0, (False, True, False, False)
        )
    )
    tensors = (WATER.numbers, WATER.positions, basis.alphas, basis.coeffs)
    work = integrals._working_elements(  # pylint: disable=protected-access
        func1, WATER.numbers, tensors
    )
    nao = basis.layout(WATER.numbers).nao
    assert work >= 3 * 3 * nao * nao

    # Direct C path uses zero library.int2c derivative calls for Hessian of jj.
    int2c_syms: list[str] = []
    orig_int2c = library.int2c

    def record(symbol: str, *args: Any, **kwargs: Any) -> Any:
        int2c_syms.append(symbol)
        return orig_int2c(symbol, *args, **kwargs)

    monkeypatch.setattr(library, "int2c", record)
    loss = _nonlinear_loss("jj", basis, WATER, packed=True)
    jacfwd(grad(loss))(WATER.positions)
    assert int2c_syms == ["int1e_jj_sph"]


def test_reduce_dims_broadcast_backward() -> None:
    """Backward expands gradients cleanly when a single reduced input has B>1."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    func0 = integrals._StructureIntegral(  # pylint: disable=protected-access
        integrals.IntegralName.parse("ovlp"), basis
    )
    nao = basis.layout(OH.numbers).nao
    gen = torch.Generator().manual_seed(5)

    # Case 1: only u has size 4 along reduced dim 0 in _PosContract
    w_1 = torch.randn((1, nao, nao), dtype=OH.positions.dtype, generator=gen)
    u_4 = torch.randn(
        (4, len(OH.numbers), 3), dtype=OH.positions.dtype, generator=gen
    ).requires_grad_(True)
    meta = integrals._ContractMeta(  # pylint: disable=protected-access
        func0, order=2, reduce_dims=(True,)
    )
    out = integrals._PosContract.apply(  # pylint: disable=protected-access
        meta,
        OH.numbers,
        OH.numbers,
        OH.positions,
        basis.alphas,
        basis.coeffs,
        w_1,
        u_4,
    )
    (gu,) = torch.autograd.grad(out.sum(), u_4)
    assert gu.shape == u_4.shape
    for b in range(1, 4):
        torch.testing.assert_close(gu[b], gu[0])

    # Case 2: only W has size 4 along reduced dim 0 in _PosContract
    w_4 = torch.randn(
        (4, nao, nao), dtype=OH.positions.dtype, generator=gen
    ).requires_grad_(True)
    u_1 = torch.randn(
        (1, len(OH.numbers), 3), dtype=OH.positions.dtype, generator=gen
    )
    out_w = integrals._PosContract.apply(  # pylint: disable=protected-access
        meta,
        OH.numbers,
        OH.numbers,
        OH.positions,
        basis.alphas,
        basis.coeffs,
        w_4,
        u_1,
    )
    (gw,) = torch.autograd.grad(out_w.sum(), w_4)
    assert gw.shape == w_4.shape
    for b in range(1, 4):
        torch.testing.assert_close(gw[b], gw[0])


def test_mixed_jacfwd_over_grad_pos_params() -> None:
    """Mixed jacfwd(grad_pos, argnums=coeffs/alphas) routes cleanly to fallback."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    pos = OH.positions
    alphas = basis.alphas.detach().clone()
    coeffs = basis.coeffs.detach().clone()

    def energy_c(p: Tensor, c: Tensor) -> Tensor:
        val = int1e("ovlp", basis, OH.replace(positions=p), coeffs=c)
        return val.pow(2).sum()

    def energy_a(p: Tensor, a: Tensor) -> Tensor:
        val = int1e("ovlp", basis, OH.replace(positions=p), alphas=a)
        return val.pow(2).sum()

    # Mixed d^2 / (dpos dcoeffs): jacfwd(grad_pos, argnums=1) == jacrev(grad_c, argnums=0).mT
    d_fwd_c = jacfwd(grad(energy_c, argnums=0), argnums=1)(pos, coeffs)
    d_rev_c = jacrev(grad(energy_c, argnums=0), argnums=1)(pos, coeffs)
    torch.testing.assert_close(d_fwd_c, d_rev_c, rtol=1e-11, atol=1e-12)

    # Mixed d^2 / (dpos dalphas)
    d_fwd_a = jacfwd(grad(energy_a, argnums=0), argnums=1)(pos, alphas)
    d_rev_a = jacrev(grad(energy_a, argnums=0), argnums=1)(pos, alphas)
    torch.testing.assert_close(d_fwd_a, d_rev_a, rtol=1e-11, atol=1e-12)

    # Mixed jacfwd(jacfwd(energy_c, argnums=0), argnums=1)
    d_ff_c = jacfwd(jacfwd(energy_c, argnums=0), argnums=1)(pos, coeffs)
    torch.testing.assert_close(d_ff_c, d_rev_c, rtol=1e-11, atol=1e-12)

    # Mixed jacfwd over vjp pullback (leaves dead grad-tracking wrapper on saved
    # alphas/coeffs when pullback executes under outer jacfwd)
    def grad_via_vjp_c(c: Tensor) -> Tensor:
        _, pb = torch.func.vjp(lambda p: energy_c(p, c), pos)
        return pb(torch.ones((), dtype=pos.dtype))[0]

    def grad_via_vjp_a(a: Tensor) -> Tensor:
        _, pb = torch.func.vjp(lambda p: energy_a(p, a), pos)
        return pb(torch.ones((), dtype=pos.dtype))[0]

    torch.testing.assert_close(
        jacfwd(grad_via_vjp_c)(coeffs), d_rev_c, rtol=1e-11, atol=1e-12
    )
    torch.testing.assert_close(
        jacfwd(grad_via_vjp_a)(alphas), d_rev_a, rtol=1e-11, atol=1e-12
    )


def test_eager_param_grad_through_func_pos_grad() -> None:
    """Eager requires_grad on coeffs survives inside torch.func.grad w.r.t. pos."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    pos = OH.positions
    coeffs = basis.coeffs.detach().clone().requires_grad_(True)

    def energy(p: Tensor, c: Tensor) -> Tensor:
        return (
            int1e("ovlp", basis, OH.replace(positions=p), coeffs=c).pow(2).sum()
        )

    g_pos = grad(lambda p: energy(p, coeffs))(pos)
    (dg_dc,) = torch.autograd.grad(g_pos.sum(), coeffs)

    ref = jacrev(grad(energy, argnums=0), argnums=1)(
        pos, basis.coeffs.detach().clone()
    ).sum((0, 1))
    torch.testing.assert_close(dg_dc, ref, rtol=1e-11, atol=1e-12)


def test_jacfwd_over_grad_pos_with_const_param_uses_direct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-differentiated coeffs under outer jacfwd still uses direct C contraction."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    pos = OH.positions
    coeffs = basis.coeffs.detach().clone()

    def energy(p: Tensor, c: Tensor) -> Tensor:
        return (
            int1e("ovlp", basis, OH.replace(positions=p), coeffs=c).pow(2).sum()
        )

    calls = 0
    real_pos = library.int2c_pos_contract

    def counted_pos(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return real_pos(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(library, "int2c_pos_contract", counted_pos)
    h_fwd = jacfwd(grad(energy, argnums=0), argnums=0)(pos, coeffs)
    assert calls > 0
    h_rev = jacrev(grad(energy, argnums=0), argnums=0)(pos, coeffs)
    torch.testing.assert_close(h_fwd, h_rev, rtol=1e-11, atol=1e-12)


def test_vmap_nested_jacfwd_direct() -> None:
    """vmap over nested jacfwd works cleanly with @nested_jvp and custom vmap."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    pos_batch = torch.stack([OH.positions, 1.07 * OH.positions])

    def energy(p: Tensor) -> Tensor:
        return (
            int1e("jj", basis, OH.replace(positions=p), packed=True)
            .pow(2)
            .sum()
        )

    h_batched = torch.vmap(jacfwd(jacfwd(energy)))(pos_batch)
    h_ref = torch.stack([jacrev(grad(energy))(p) for p in pos_batch])
    torch.testing.assert_close(h_batched, h_ref, rtol=1e-11, atol=1e-12)


def test_jacrev_over_jacfwd_linear_zerotensor() -> None:
    """Linear losses under jacrev(jacfwd) pass ZeroTensor cotangents (torch 2.13+)."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    nao = basis.layout(OH.numbers).nao
    gen = torch.Generator().manual_seed(17)
    ws = torch.randn((nao, nao), dtype=OH.positions.dtype, generator=gen)
    wd = torch.randn((3, nao, nao), dtype=OH.positions.dtype, generator=gen)
    wq = torch.randn((6, nao, nao), dtype=OH.positions.dtype, generator=gen)

    def linear_obj(pos: Tensor) -> Tensor:
        st = OH.replace(positions=pos)
        return (
            (ws * int1e("ovlp", basis, st)).sum()
            + (wd * int1e("j", basis, st)).sum()
            + (wq * int1e("jj", basis, st, packed=True)).sum()
        )

    h_rf = jacrev(jacfwd(linear_obj))(OH.positions)
    h_ref = jacrev(grad(linear_obj))(OH.positions)
    torch.testing.assert_close(h_rf, h_ref, rtol=1e-11, atol=1e-12)

    # Higher order through ZeroTensor cotangents (order 3)
    t_rrf = jacrev(jacrev(jacfwd(linear_obj)))(OH.positions)
    t_frf = jacfwd(jacrev(jacfwd(linear_obj)))(OH.positions)
    t_ref = jacrev(jacrev(grad(linear_obj)))(OH.positions)
    torch.testing.assert_close(t_rrf, t_ref, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(t_frf, t_ref, rtol=1e-11, atol=1e-12)


def _dec_1d_ovlp_deriv(
    la: int,
    lb: int,
    *,
    alpha: float,
    beta: float,
    center_a: float,
    center_b: float,
    order: int,
    ket_power: int,
) -> Decimal:
    """Exact 60-digit 1D Gaussian bra-derivative integral via stdlib decimal."""
    pi_60 = Decimal(
        "3.1415926535897932384626433832795028841971693993751058209749445923"
    )
    with localcontext() as ctx:
        ctx.prec = 60
        a = Decimal(repr(alpha))
        b = Decimal(repr(beta))
        r_ab = Decimal(repr(center_b)) - Decimal(repr(center_a))
        aij = a + b
        rpi = (b / aij) * r_ab
        rpj = -(a / aij) * r_ab
        inv2 = Decimal("0.5") / aij
        pref = (pi_60 / aij).sqrt() * (-(a * b / aij) * r_ab * r_ab).exp()

        imax = la + order
        jmax = lb + ket_power
        g = [[Decimal(0)] * (jmax + 1) for _ in range(imax + 1)]
        g[0][0] = pref
        for i in range(imax):
            g[i + 1][0] = rpi * g[i][0] + (
                i * inv2 * g[i - 1][0] if i > 0 else Decimal(0)
            )
        for j in range(jmax):
            for i in range(imax + 1):
                val = rpj * g[i][j]
                if i > 0:
                    val += i * inv2 * g[i - 1][j]
                if j > 0:
                    val += j * inv2 * g[i][j - 1]
                g[i][j + 1] = val

        cur = g
        for m in range(1, order + 1):
            nxt = [[Decimal(0)] * (jmax + 1) for _ in range(imax - m + 1)]
            for i in range(imax - m + 1):
                for j in range(jmax + 1):
                    v = -2 * a * cur[i + 1][j]
                    if i > 0:
                        v += i * cur[i - 1][j]
                    nxt[i][j] = v
            cur = nxt
        return cur[la][lb + ket_power]


def test_int1e_cache_size_ff_jj_k4() -> None:
    """int1e_cache_size avoids nf^2 bloat: ff packed jj k=4 stays < 250 KB."""
    f_shell = Shell(
        angmom=3,
        alphas=torch.tensor([1.5, 0.5, 0.15], dtype=torch.float64),
        coeffs=torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64),
    )
    basis = Basis(shells={6: [f_shell]}, spherical=True)
    struct = Structure(
        numbers=torch.tensor([6, 6]),
        positions=torch.tensor(
            [[0.0, 0.0, 0.0], [2.0, 0.5, -0.3]], dtype=torch.float64
        ),
    )
    layout = basis.layout(struct.numbers)
    atm = layout.atm(struct.numbers)
    bas = layout.bas
    env = layout.env(
        struct.numbers, struct.positions, basis.alphas, basis.coeffs
    )
    shls = (ctypes.c_int * 2)(0, 1)

    class _EnvBuf(ctypes.Structure):
        _fields_ = [("raw", ctypes.c_byte * 4096)]

    env_buf = _EnvBuf()
    ng = (ctypes.c_int * 8)(4, 2, 0, 0, 2, 1, 1, 90)  # packed jj k=4: 15*6=90
    library.CINT.CINTinit_int1e_ipk_ti_EnvVars(
        ctypes.byref(env_buf),
        ng,
        shls,
        atm.ctypes.data_as(ctypes.c_void_p),
        len(atm),
        bas.ctypes.data_as(ctypes.c_void_p),
        len(bas),
        env.ctypes.data_as(ctypes.c_void_p),
    )
    cache_fn = library.CINT.int1e_cache_size
    cache_fn.restype = ctypes.c_size_t
    packed_doubles = int(cache_fn(ctypes.byref(env_buf)))
    assert packed_doubles * 8 < 250 * 1024

    # Direct unpacked k=4 ovlp and k=3 jj also stay free of nf^2 bloat.
    for lib, sym, limit_kb in (
        (library.CGTO, "int1e_ipipipipovlp_sph", 250),
        (library.CINT, "int1e_ipipipjj_sph", 512),
    ):
        fn = getattr(lib, sym)
        fn.restype = ctypes.c_size_t
        csz = int(
            fn(
                None,
                None,
                shls,
                atm.ctypes.data_as(ctypes.c_void_p),
                len(atm),
                bas.ctypes.data_as(ctypes.c_void_p),
                len(bas),
                env.ctypes.data_as(ctypes.c_void_p),
                None,
                None,
            )
        )
        assert csz * 8 < limit_kb * 1024


def _make_linear_obj(
    op_name: str, weight: Tensor, basis_obj: Basis, struct_obj: Structure
) -> Any:
    """Return a linear scalar contraction of `int1e(op_name, ...)`."""

    def obj(p: Tensor) -> Tensor:
        return (
            int1e(
                op_name,
                basis_obj,
                struct_obj.replace(positions=p),
                packed=False,
            )
            * weight
        ).sum()

    return obj


@pytest.mark.parametrize("ratio, tol", [(65414.0, 1e-11), (1e6, 1e-10)])
def test_extreme_exponent_ratio_ipk_accuracy(ratio: float, tol: float) -> None:
    """Direct libcint ip1..ip4 and contract_int2c avoid extreme-ratio cancellation."""
    pi_60 = Decimal(
        "3.1415926535897932384626433832795028841971693993751058209749445923"
    )
    origin = [100.0, -250.0, 42.5]
    a_vec = list(origin)
    b_vec = [origin[0] + 0.7, origin[1] - 0.5, origin[2] + 0.3]

    for flip in (False, True):
        ai = ratio * 0.1 if not flip else 0.1
        aj = 0.1 if not flip else ratio * 0.1
        for l_a, l_b in ((0, 0), (1, 1)):
            sh_i = Shell(
                angmom=l_a,
                alphas=torch.tensor([ai], dtype=torch.float64),
                coeffs=torch.tensor([1.0], dtype=torch.float64),
            )
            sh_j = Shell(
                angmom=l_b,
                alphas=torch.tensor([aj], dtype=torch.float64),
                coeffs=torch.tensor([1.0], dtype=torch.float64),
            )
            basis_cart = Basis(shells={6: [sh_i], 8: [sh_j]}, spherical=False)
            basis_sph = Basis(shells={6: [sh_i], 8: [sh_j]}, spherical=True)
            struct = Structure(
                numbers=torch.tensor([6, 8]),
                positions=torch.tensor([a_vec, b_vec], dtype=torch.float64),
            )
            layout = basis_cart.layout(struct.numbers)
            env = layout.env(
                struct.numbers,
                struct.positions,
                basis_cart.alphas,
                basis_cart.coeffs,
            )
            bas = layout.bas
            c_i = float(env[int(bas[0, 6])])
            c_j = float(env[int(bas[1, 6])])
            with localcontext() as ctx:
                ctx.prec = 60
                sp_fac = {
                    0: Decimal(1) / (4 * pi_60).sqrt(),
                    1: (Decimal(3) / (4 * pi_60)).sqrt(),
                }
                scale = (
                    Decimal(repr(c_i))
                    * Decimal(repr(c_j))
                    * sp_fac[l_a]
                    * sp_fac[l_b]
                )
            nfi = (l_a + 1) * (l_a + 2) // 2

            for op, j_inc in (("ovlp", 0), ("j", 1), ("jj", 2)):
                refs: list[float] = []
                for k in (1, 2, 3, 4):
                    with localcontext() as ctx:
                        ctx.prec = 60
                        ref_val = float(
                            scale
                            * _dec_1d_ovlp_deriv(
                                l_a,
                                l_b,
                                alpha=ai,
                                beta=aj,
                                center_a=a_vec[0],
                                center_b=b_vec[0],
                                order=k,
                                ket_power=j_inc,
                            )
                            * _dec_1d_ovlp_deriv(
                                0,
                                0,
                                alpha=ai,
                                beta=aj,
                                center_a=a_vec[1],
                                center_b=b_vec[1],
                                order=0,
                                ket_power=0,
                            )
                            * _dec_1d_ovlp_deriv(
                                0,
                                0,
                                alpha=ai,
                                beta=aj,
                                center_a=a_vec[2],
                                center_b=b_vec[2],
                                order=0,
                                ket_power=0,
                            )
                        )
                    refs.append(ref_val)

                    # Direct libcint ip^k (cart)
                    val_cart = int1e(
                        "ip" * k + op, basis_cart, struct, packed=False
                    )
                    got_cart = float(
                        val_cart[(0,) * (val_cart.ndim - 2) + (0, nfi)]
                    )
                    rel_cart = abs(got_cart - ref_val) / max(
                        abs(ref_val), 1e-300
                    )
                    assert rel_cart <= tol

                    # Spherical p orders (py, pz, px) -> px is index 2 for l=1
                    px_i = 2 if l_a == 1 else 0
                    px_j = (3 if l_a == 1 else 1) + (2 if l_b == 1 else 0)
                    val_sph = int1e(
                        "ip" * k + op, basis_sph, struct, packed=False
                    )
                    got_sph = float(
                        val_sph[(0,) * (val_sph.ndim - 2) + (px_i, px_j)]
                    )
                    rel_sph = abs(got_sph - ref_val) / max(abs(ref_val), 1e-300)
                    assert rel_sph <= tol

                # Direct contract_int2c (_PosContract AD orders 1..4)
                val0 = int1e(op, basis_cart, struct, packed=False).detach()
                w = torch.zeros_like(val0)
                w[(0,) * (w.ndim - 2) + (0, nfi)] = 1.0

                obj = _make_linear_obj(op, w, basis_cart, struct)

                v_dir = torch.zeros_like(struct.positions)
                v_dir[0, 0] = 1.0
                pos = struct.positions.clone().requires_grad_(True)
                g = torch.autograd.grad(obj(pos), pos, create_graph=True)[0]
                for idx_k, ref_val in enumerate(refs, start=1):
                    got_c = float(g[0, 0].detach())
                    ref_da = ((-1) ** idx_k) * ref_val
                    rel_c = abs(got_c - ref_da) / max(abs(ref_da), 1e-300)
                    assert rel_c <= tol
                    if idx_k < 4:
                        g = torch.autograd.grad(
                            (g * v_dir).sum(), pos, create_graph=(idx_k < 3)
                        )[0]


def test_non_ti_operators_unaffected() -> None:
    """Non-TI operators (nuc, r0, r0r0) and ket-ip commutators stay exact."""
    basis = Basis(shells=element_shells(), spherical=True)
    pos = OH.positions
    shift = torch.tensor([1.7, -0.9, 2.3], dtype=pos.dtype)

    # Origin-centered r0 and r0r0 transform with global shift; j does not.
    r0_0 = int1e("r0", basis, OH)
    r0_s = int1e("r0", basis, OH.replace(positions=pos + shift))
    ovlp = int1e("ovlp", basis, OH)
    torch.testing.assert_close(
        r0_s, r0_0 + shift[:, None, None] * ovlp, rtol=1e-13, atol=1e-13
    )

    nao_oh = ovlp.shape[-1]
    r0r0_0 = int1e("r0r0", basis, OH, packed=False).reshape(
        3, 3, nao_oh, nao_oh
    )
    r0r0_s = int1e(
        "r0r0", basis, OH.replace(positions=pos + shift), packed=False
    ).reshape(3, 3, nao_oh, nao_oh)
    expected_r0r0_s = (
        r0r0_0
        + shift[:, None, None, None] * r0_0[None, :, :, :]
        + shift[None, :, None, None] * r0_0[:, None, :, :]
        + (shift[:, None] * shift[None, :])[:, :, None, None] * ovlp
    )
    torch.testing.assert_close(r0r0_s, expected_r0r0_s, rtol=1e-13, atol=1e-13)

    # Exact commutator:
    # <i | (r - R_j) | nabla j> = -<nabla i | (r - R_j) | j> - delta * <i | j>
    jip = int1e("jip", basis, OH)
    ipj = int1e("ipj", basis, OH)
    eye3 = torch.eye(3, dtype=pos.dtype)[:, :, None, None]
    torch.testing.assert_close(
        jip, -ipj.transpose(0, 1) - eye3 * ovlp, rtol=1e-13, atol=1e-13
    )

    # Central FD sanity on ipr0, ipr0r0, and nuclear attraction nuc
    eps = 1e-5
    p_plus = pos.clone()
    p_minus = pos.clone()
    p_plus[0, 1] += eps
    p_minus[0, 1] -= eps
    ao_to_atom = basis.layout(OH.numbers).ao_to_atom
    a0, a1 = ao_to_atom == 0, ao_to_atom == 1

    for name, ip_name in (("r0", "ipr0"), ("r0r0", "ipr0r0")):
        fd = -(
            int1e(name, basis, OH.replace(positions=p_plus), packed=False)
            - int1e(name, basis, OH.replace(positions=p_minus), packed=False)
        ) / (2.0 * eps)
        got_ip = int1e(ip_name, basis, OH, packed=False)[1]
        torch.testing.assert_close(
            got_ip[..., a0, :][..., a1],
            fd[..., a0, :][..., a1],
            rtol=1e-6,
            atol=1e-7,
        )

    nuc = int1e("nuc", basis, OH)
    nuc_s = int1e("nuc", basis, OH.replace(positions=pos + shift))
    torch.testing.assert_close(nuc_s, nuc, rtol=1e-13, atol=1e-13)


def test_hoisted_factored_contract_omp_vmap_ad_zerotensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hoisted atom-pair + factored B_red matches across OMP=1/4, vmap, AD, ZeroTensor."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs

    # 1. Explicit B_red factorization check on _PosContract and _AoContract:
    #    batch_shape = (5, 4, 3), keep_axes = [0], red_axes = [1, 2] (B_red = 12)
    #    u0: (1, 4, 1), u1: (1, 4, 3), u2: (5, 1, 3) -> u2 has G=3 groups in B_red=12
    func_jj = integrals._StructureIntegral(  # pylint: disable=protected-access
        replace(integrals.IntegralName.parse("jj"), packed=True), basis
    )
    nao = basis.layout(WATER.numbers).nao
    nat = len(WATER.numbers)
    gen = torch.Generator().manual_seed(29)
    w_single = torch.randn(
        (1, 1, 1, 6, nao, nao), dtype=torch.float64, generator=gen
    )
    w_cbo = torch.randn(
        (1, 4, 3, 6, nao, nao), dtype=torch.float64, generator=gen
    )
    u0 = torch.randn((1, 4, 1, nat, 3), dtype=torch.float64, generator=gen)
    u1 = torch.randn((1, 4, 3, nat, 3), dtype=torch.float64, generator=gen)
    u2 = torch.randn((5, 1, 3, nat, 3), dtype=torch.float64, generator=gen)
    meta_pos4 = integrals._ContractMeta(  # pylint: disable=protected-access
        func_jj, order=4, reduce_dims=(False, True, True)
    )
    meta_ao3 = integrals._ContractMeta(  # pylint: disable=protected-access
        func_jj, order=3, reduce_dims=(False, True, True)
    )
    meta_pos1 = integrals._ContractMeta(  # pylint: disable=protected-access
        func_jj, order=4, reduce_dims=(False,)
    )
    meta_ao1 = integrals._ContractMeta(  # pylint: disable=protected-access
        func_jj, order=3, reduce_dims=(False,)
    )

    # Reference via explicit unreduced loop over (r1, r2) with B_red = 1
    def _ref_pos(w_in: Tensor) -> Tensor:
        acc_out = torch.zeros((5, nat, 3), dtype=torch.float64)
        for r1 in range(4):
            for r2 in range(3):
                w_sl = w_in[
                    0,
                    0 if w_in.shape[1] == 1 else r1,
                    0 if w_in.shape[2] == 1 else r2,
                ]
                acc_out = (
                    acc_out
                    + integrals._PosContract.apply(  # pylint: disable=protected-access
                        meta_pos1,
                        WATER.numbers,
                        WATER.numbers,
                        WATER.positions,
                        basis.alphas,
                        basis.coeffs,
                        w_sl.unsqueeze(0),
                        u0[:, r1, 0],
                        u1[:, r1, r2],
                        u2[:, 0, r2],
                    )
                )
        return acc_out

    ref_pos_1w = _ref_pos(w_single)
    ref_pos_mw = _ref_pos(w_cbo)
    ref_ao = torch.zeros((5, 6, nao, nao), dtype=torch.float64)
    for r1 in range(4):
        for r2 in range(3):
            ref_ao = (
                ref_ao
                + integrals._AoContract.apply(  # pylint: disable=protected-access
                    meta_ao1,
                    WATER.numbers,
                    WATER.numbers,
                    WATER.positions,
                    basis.alphas,
                    basis.coeffs,
                    u0[:, r1, 0],
                    u1[:, r1, r2],
                    u2[:, 0, r2],
                )
            )

    orig_threads = torch.get_num_threads()
    try:
        for nthreads in (1, 4):
            torch.set_num_threads(nthreads)
            got_pos_1w = integrals._PosContract.apply(  # pylint: disable=protected-access
                meta_pos4,
                WATER.numbers,
                WATER.numbers,
                WATER.positions,
                basis.alphas,
                basis.coeffs,
                w_single,
                u0,
                u1,
                u2,
            )
            got_pos_mw = integrals._PosContract.apply(  # pylint: disable=protected-access
                meta_pos4,
                WATER.numbers,
                WATER.numbers,
                WATER.positions,
                basis.alphas,
                basis.coeffs,
                w_cbo,
                u0,
                u1,
                u2,
            )
            got_ao = (
                integrals._AoContract.apply(  # pylint: disable=protected-access
                    meta_ao3,
                    WATER.numbers,
                    WATER.numbers,
                    WATER.positions,
                    basis.alphas,
                    basis.coeffs,
                    u0,
                    u1,
                    u2,
                )
            )
            torch.testing.assert_close(
                got_pos_1w, ref_pos_1w, rtol=1e-11, atol=1e-11
            )
            torch.testing.assert_close(
                got_pos_mw, ref_pos_mw, rtol=1e-11, atol=1e-11
            )
            torch.testing.assert_close(got_ao, ref_ao, rtol=1e-11, atol=1e-11)

        # 2. OMP=1 vs OMP=4 parity on nonlinear k=3, screened DIMER k=2,
        #    vmap, and ZeroTensor cotangents
        nlin_water = _nonlinear_loss("jj", basis, WATER, packed=True)
        w_lin = torch.randn((6, nao, nao), dtype=torch.float64, generator=gen)

        def lin_water(p: Tensor) -> Tensor:
            return (
                int1e("jj", basis, WATER.replace(positions=p), packed=True)
                * w_lin
            ).sum()

        torch.set_num_threads(1)
        t3_ref = jacrev(jacrev(grad(nlin_water)))(WATER.positions)
        t3_zero_ref = jacrev(jacrev(jacfwd(lin_water)))(WATER.positions)
        pos_batch = torch.stack([OH.positions, 1.05 * OH.positions])
        nlin_oh = _nonlinear_loss("ovlp", basis, OH, packed=False)
        vmap_ref = torch.vmap(jacrev(grad(nlin_oh)))(pos_batch)

        monkeypatch.setattr(integrals, "_SCREENING_MIN_PAIRS", 0)
        nlin_dimer = _nonlinear_loss("jj", basis, DIMER, packed=True)
        dimer_ref = jacrev(grad(nlin_dimer))(DIMER.positions)

        torch.set_num_threads(4)
        torch.testing.assert_close(
            jacrev(jacrev(grad(nlin_water)))(WATER.positions),
            t3_ref,
            rtol=1e-11,
            atol=1e-11,
        )
        torch.testing.assert_close(
            jacrev(jacrev(jacfwd(lin_water)))(WATER.positions),
            t3_zero_ref,
            rtol=1e-11,
            atol=1e-11,
        )
        torch.testing.assert_close(
            torch.vmap(jacrev(grad(nlin_oh)))(pos_batch),
            vmap_ref,
            rtol=1e-11,
            atol=1e-11,
        )
        torch.testing.assert_close(
            jacrev(grad(nlin_dimer))(DIMER.positions),
            dimer_ref,
            rtol=1e-11,
            atol=1e-11,
        )
    finally:
        torch.set_num_threads(orig_threads)


def _raw_libcint_int2c(
    symbol: str,
    ncomp: int,
    hermitian: bool,
    *,
    atm: np.ndarray,
    bas: np.ndarray,
    env: np.ndarray,
    ao_loc: np.ndarray,
) -> np.ndarray:
    """Call raw libcint/GTOint2c directly (bypassing C-SH-eta) for ground truth."""
    nat, nsh, nao = len(atm), len(bas), int(ao_loc[-1])
    out = np.zeros((ncomp, nao, nao), dtype=np.float64)
    lib_src = library.CINT if hasattr(library.CINT, symbol) else library.CGTO
    opt_sym = symbol.rsplit("_", 1)[0] + "_optimizer"
    opt = ctypes.c_void_p()
    getattr(lib_src, opt_sym)(
        ctypes.byref(opt),
        atm.ctypes.data_as(ctypes.c_void_p),
        nat,
        bas.ctypes.data_as(ctypes.c_void_p),
        nsh,
        env.ctypes.data_as(ctypes.c_void_p),
    )
    try:
        library.CGTO.GTOint2c(
            getattr(lib_src, symbol),
            out.ctypes.data_as(ctypes.c_void_p),
            ncomp,
            None,
            0,
            int(hermitian),
            (ctypes.c_int * 4)(0, nsh, 0, nsh),
            ao_loc.ctypes.data_as(ctypes.c_void_p),
            opt,
            atm.ctypes.data_as(ctypes.c_void_p),
            nat,
            bas.ctypes.data_as(ctypes.c_void_p),
            nsh,
            env.ctypes.data_as(ctypes.c_void_p),
        )
    finally:
        library.CINT.CINTdel_optimizer(ctypes.byref(opt))
    return out.swapaxes(-1, -2)


def _spdf_diatomic() -> tuple[Basis, Structure]:
    """Diatomic with K=3 s/p/d/f shells covering all 16 (l_i, l_j) pairs."""
    shells_a = [
        Shell(
            angmom=l,
            alphas=torch.tensor(
                [3.1 + 0.7 * l, 0.8 + 0.2 * l, 0.21 + 0.05 * l],
                dtype=torch.float64,
            ),
            coeffs=torch.tensor([0.25, 0.55, 0.35], dtype=torch.float64),
        ).normalized()
        for l in range(4)
    ]
    shells_b = [
        Shell(
            angmom=l,
            alphas=torch.tensor(
                [4.3 + 0.5 * l, 1.1 + 0.3 * l, 0.33 + 0.04 * l],
                dtype=torch.float64,
            ),
            coeffs=torch.tensor([0.30, 0.45, 0.40], dtype=torch.float64),
        ).normalized()
        for l in range(4)
    ]
    basis = Basis(shells={1: shells_a, 2: shells_b}, spherical=True)
    pos = torch.tensor(
        [[0.1, -0.2, 0.3], [1.4, 0.8, -0.6]], dtype=torch.float64
    )
    return basis, Structure(numbers=torch.tensor([1, 2]), positions=pos)


def test_sh_eta_and_moments_all_16_shell_pairs_k0_to_k4() -> None:
    """C-SH-eta & fused moments match raw libcint to <1e-13 across s/p/d/f."""
    basis, struct = _spdf_diatomic()
    layout = basis.layout(struct.numbers)
    atm = layout.atm(struct.numbers)
    bas = layout.bas
    env = layout.env(
        struct.numbers, struct.positions, basis.alphas, basis.coeffs
    )
    ao_loc = layout.ao_loc
    a_ao = layout.ao_to_atom.numpy()
    nao = layout.nao
    nat = len(atm)
    pack_idx = [0, 3, 4, 6, 7, 8]

    # 1. k=0 primal vs raw libcint CINT1e_drv (all 16 (li, lj) pairs)
    s_lc = _raw_libcint_int2c(
        "int1e_ovlp_sph", 1, True, atm=atm, bas=bas, env=env, ao_loc=ao_loc
    )[0]
    d_lc = _raw_libcint_int2c(
        "int1e_j_sph", 3, False, atm=atm, bas=bas, env=env, ao_loc=ao_loc
    )
    q_lc = _raw_libcint_int2c(
        "int1e_jj_sph", 9, False, atm=atm, bas=bas, env=env, ao_loc=ao_loc
    )[pack_idx]

    s_sh, d_sh, q_sh = moments(basis, struct, max_order=2)
    s_sd, d_sd = moments(basis, struct, max_order=1)
    assert np.abs(s_sh.numpy() - s_lc).max() < 1e-13
    assert np.abs(d_sh.numpy() - d_lc).max() < 1e-13
    assert np.abs(q_sh.numpy() - q_lc).max() < 1e-13
    torch.testing.assert_close(s_sd, s_sh, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(d_sd, d_sh, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(
        overlap(basis, struct), s_sh, rtol=1e-14, atol=1e-14
    )
    torch.testing.assert_close(
        int1e("j", basis, struct), d_sh, rtol=1e-14, atol=1e-14
    )
    torch.testing.assert_close(
        int1e("jj", basis, struct, packed=True), q_sh, rtol=1e-14, atol=1e-14
    )

    # 2. k=1..4 single-op C-SH-eta vs raw libcint ip1..ip4
    for k, prefix in ((1, "ip"), (2, "ipip"), (3, "ipipip"), (4, "ipipipip")):
        for op, ncop, keep in (
            ("ovlp", 1, None),
            ("j", 3, None),
            ("jj", 9, pack_idx),
        ):
            ref_raw = _raw_libcint_int2c(
                f"int1e_{prefix}{op}_sph",
                (3**k) * ncop,
                False,
                atm=atm,
                bas=bas,
                env=env,
                ao_loc=ao_loc,
            ).reshape((3,) * k + (ncop, nao, nao))
            if keep is not None:
                ref_raw = ref_raw[..., keep, :, :]
            rng = np.random.default_rng(200 + 10 * k + ncop)
            w_np = rng.normal(size=(ref_raw.shape[k], nao, nao))
            us_np = [rng.normal(size=(nat, 3)) for _ in range(k - 1)]
            got = library.int2c_pos_contract(
                op,
                op == "jj",
                k,
                True,
                op == "ovlp",
                weights=w_np[None],
                b_out=1,
                b_red=1,
                map_weights=None,
                us=[u[None] for u in us_np],
                map_us=[None] * (k - 1),
                pairs=None,
                atm=atm,
                bas=bas,
                env=env,
                ao_loc=ao_loc,
            )[0]
            exp_f = np.zeros((nat, 3), dtype=np.float64)
            for a0, a1 in ((0, 1), (1, 0)):
                mi = np.where(a_ao == a0)[0]
                mj = np.where(a_ao == a1)[0]
                blk = ref_raw[..., mi[:, None], mj[None, :]]
                wblk = w_np[:, mi[:, None], mj[None, :]]
                t_ten = np.einsum(
                    "...x,x->...",
                    blk.reshape((3,) * k + (-1,)),
                    wblk.reshape(-1),
                )
                for u_vec in us_np:
                    t_ten = np.tensordot(
                        t_ten, u_vec[a0] - u_vec[a1], axes=([-1], [0])
                    )
                f_vec = ((-1.0) ** k) * t_ten
                exp_f[a0] += f_vec
                exp_f[a1] -= f_vec
            rel = np.abs(got - exp_f).max() / max(np.abs(exp_f).max(), 1e-15)
            assert rel < 1e-13

    # 3. Fused moments AD (k=1..4) vs separate overlap/j/unpacked-jj (eval_ipk_packed)
    pos = struct.positions
    gen = torch.Generator().manual_seed(71)
    u1 = torch.randn(pos.shape, dtype=pos.dtype, generator=gen)
    u2 = torch.randn(pos.shape, dtype=pos.dtype, generator=gen)
    u3 = torch.randn(pos.shape, dtype=pos.dtype, generator=gen)

    def nl_mom(p: Tensor) -> Tensor:
        s, d, q = moments(basis, struct.replace(positions=p), max_order=2)
        return (s**2).sum() + 0.5 * (d**2).sum() + 0.3 * (q**2).sum()

    def nl_sep(p: Tensor) -> Tensor:
        s = overlap(basis, struct.replace(positions=p))
        d = int1e("j", basis, struct.replace(positions=p))
        q = int1e("jj", basis, struct.replace(positions=p), packed=False)[
            pack_idx
        ]
        return (s**2).sum() + 0.5 * (d**2).sum() + 0.3 * (q**2).sum()

    # k=1, k=2 (jacfwd & jacrev over grad), k=3 (full), k=4 (nonlinear directional)
    torch.testing.assert_close(
        grad(nl_mom)(pos), grad(nl_sep)(pos), rtol=1e-12, atol=1e-12
    )
    h_ref = jacfwd(grad(nl_sep))(pos)
    torch.testing.assert_close(
        jacfwd(grad(nl_mom))(pos), h_ref, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        jacrev(grad(nl_mom))(pos), h_ref, rtol=1e-12, atol=1e-12
    )

    def d4_dir(fn: Any, p0: Tensor) -> Tensor:
        return grad(
            lambda p: (
                grad(
                    lambda q: (
                        grad(lambda r: (grad(fn)(r) * u1).sum())(q) * u2
                    ).sum()
                )(p)
                * u3
            ).sum()
        )(p0)

    torch.testing.assert_close(
        d4_dir(nl_mom, pos), d4_dir(nl_sep, pos), rtol=1e-11, atol=1e-11
    )

    # Direct jacfwd, jacrev, and jacfwd^2 on the moments tuple itself
    def mom_fn(p: Tensor) -> tuple[Tensor, ...]:
        return moments(basis, struct.replace(positions=p), max_order=2)

    def sep_fn(p: Tensor) -> tuple[Tensor, ...]:
        return (
            overlap(basis, struct.replace(positions=p)),
            int1e("j", basis, struct.replace(positions=p)),
            int1e("jj", basis, struct.replace(positions=p), packed=False)[
                pack_idx
            ],
        )

    jf_m = jacfwd(mom_fn)(pos)
    jf_r = jacfwd(sep_fn)(pos)
    jr_m = jacrev(mom_fn)(pos)
    jf2_m = jacfwd(jacfwd(mom_fn))(pos)
    jf2_r = jacfwd(jacfwd(sep_fn))(pos)
    for got_t, ref_t in zip(jf_m, jf_r):
        torch.testing.assert_close(got_t, ref_t, rtol=1e-12, atol=1e-12)
    for got_t, ref_t in zip(jr_m, jf_r):
        torch.testing.assert_close(got_t, ref_t, rtol=1e-12, atol=1e-12)
    for got_t, ref_t in zip(jf2_m, jf2_r):
        torch.testing.assert_close(got_t, ref_t, rtol=1e-12, atol=1e-12)

    # max_order validation & 5th-order error
    with pytest.raises(ValueError, match="max_order"):
        moments(basis, struct, max_order=3)
    with pytest.raises(NotImplementedError):
        grad(lambda p: (d4_dir(nl_mom, p) * u1).sum())(pos)


def _dec_c2s_matrix(
    angmom: int, pi_d: Decimal
) -> tuple[list[tuple[int, int, int]], list[list[Decimal]]]:
    """Exact high-precision Cartesian-to-spherical matrix for l in {0, 2, 3}."""
    d0, d1 = Decimal(0), Decimal(1)
    nf = (Decimal(2 * angmom + 1) / (Decimal(4) * pi_d)).sqrt()
    if angmom == 0:
        return [(0, 0, 0)], [[nf]]
    if angmom == 2:
        monos = [
            (2, 0, 0),
            (1, 1, 0),
            (1, 0, 1),
            (0, 2, 0),
            (0, 1, 1),
            (0, 0, 2),
        ]
        s3 = Decimal(3).sqrt()
        half = Decimal("0.5")
        rows = [
            [d0, s3, d0, d0, d0, d0],
            [d0, d0, d0, d0, s3, d0],
            [-half, d0, d0, -half, d0, d1],
            [d0, d0, s3, d0, d0, d0],
            [s3 * half, d0, d0, -s3 * half, d0, d0],
        ]
        return monos, [[nf * v for v in r] for r in rows]
    # angmom == 3
    monos = [
        (3, 0, 0),
        (2, 1, 0),
        (2, 0, 1),
        (1, 2, 0),
        (1, 1, 1),
        (1, 0, 2),
        (0, 3, 0),
        (0, 2, 1),
        (0, 1, 2),
        (0, 0, 3),
    ]
    s5_8 = (Decimal(5) / Decimal(8)).sqrt()
    s3_8 = (Decimal(3) / Decimal(8)).sqrt()
    s15 = Decimal(15).sqrt()
    h = Decimal("0.5")
    d3, d4 = Decimal(3), Decimal(4)
    rows = [
        [d0, d3 * s5_8, d0, d0, d0, d0, -s5_8, d0, d0, d0],
        [d0, d0, d0, d0, s15, d0, d0, d0, d0, d0],
        [d0, -s3_8, d0, d0, d0, d0, -s3_8, d0, d4 * s3_8, d0],
        [d0, d0, -d3 * h, d0, d0, d0, d0, -d3 * h, d0, d1],
        [-s3_8, d0, d0, -s3_8, d0, d4 * s3_8, d0, d0, d0, d0],
        [d0, d0, s15 * h, d0, d0, d0, d0, -s15 * h, d0, d0],
        [s5_8, d0, d0, -d3 * s5_8, d0, d0, d0, d0, d0, d0],
    ]
    return monos, [[nf * v for v in r] for r in rows]


def _dec_1d_os_derivs(
    a: Decimal,
    b: Decimal,
    ax: Decimal,
    bx: Decimal,
    *,
    max_i: int,
    max_j: int,
    max_k: int,
    pi_d: Decimal,
) -> list[list[list[Decimal]]]:
    """Exact high-precision (d/dAx)^k <x_A^i | x_B^j> for k = 0..max_k."""
    p = a + b
    mu = a * b / p
    xab = ax - bx
    px = (a * ax + b * bx) / p
    pa, pb = px - ax, px - bx
    inv2p = Decimal(1) / (Decimal(2) * p)
    n_i = max_i + max_k
    tab = [[Decimal(0)] * (max_j + 1) for _ in range(n_i + 1)]
    tab[0][0] = (pi_d / p).sqrt() * (-mu * xab * xab).exp()
    for i in range(1, n_i + 1):
        val = pa * tab[i - 1][0]
        if i > 1:
            val += Decimal(i - 1) * inv2p * tab[i - 2][0]
        tab[i][0] = val
    for j in range(1, max_j + 1):
        for i in range(n_i + 1):
            val = pb * tab[i][j - 1]
            if i > 0:
                val += Decimal(i) * inv2p * tab[i - 1][j - 1]
            if j > 1:
                val += Decimal(j - 1) * inv2p * tab[i][j - 2]
            tab[i][j] = val
    derivs = [tab]
    for k in range(1, max_k + 1):
        prev = derivs[-1]
        cur_i = n_i - k
        cur = [[Decimal(0)] * (max_j + 1) for _ in range(cur_i + 1)]
        for i in range(cur_i + 1):
            for j in range(max_j + 1):
                v = Decimal(2) * a * prev[i + 1][j]
                if i > 0:
                    v -= Decimal(i) * prev[i - 1][j]
                cur[i][j] = v
        derivs.append(cur)
    return derivs


def _dec_ref_sph_deriv_z(
    li: int,
    lj: int,
    *,
    ai: float,
    aj: float,
    r_vec: tuple[float, float, float],
    max_k: int,
) -> dict[tuple[str, int], np.ndarray]:
    """Exact 60-digit (d/dA_z)^k of spherical S/D/Q6 blocks for k=0..max_k."""
    pi_str = (
        "3.1415926535897932384626433832795028841971693993751058209749445923"
    )
    op_shifts = {
        "S": ((0, 0, 0),),
        "D": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        "Q6": (
            (2, 0, 0),
            (1, 1, 0),
            (0, 2, 0),
            (1, 0, 1),
            (0, 1, 1),
            (0, 0, 2),
        ),
    }
    with localcontext() as ctx:
        ctx.prec = 60
        pi_d = Decimal(pi_str)
        a_d, b_d = Decimal(repr(ai)), Decimal(repr(aj))
        d0 = Decimal(0)
        bx, by, bz = (Decimal(repr(v)) for v in r_vec)
        dx = _dec_1d_os_derivs(
            a_d, b_d, d0, bx, max_i=li, max_j=lj + 2, max_k=0, pi_d=pi_d
        )
        dy = _dec_1d_os_derivs(
            a_d, b_d, d0, by, max_i=li, max_j=lj + 2, max_k=0, pi_d=pi_d
        )
        dz = _dec_1d_os_derivs(
            a_d, b_d, d0, bz, max_i=li, max_j=lj + 2, max_k=max_k, pi_d=pi_d
        )
        mon_i, m_i = _dec_c2s_matrix(li, pi_d)
        mon_j, m_j = _dec_c2s_matrix(lj, pi_d)
        di, dj = 2 * li + 1, 2 * lj + 1
        out: dict[tuple[str, int], np.ndarray] = {}
        for op_name, shifts in op_shifts.items():
            for k in range(max_k + 1):
                arr = np.zeros((len(shifts), di, dj), dtype=np.float64)
                for ci, (ex, ey, ez) in enumerate(shifts):
                    cblk = [
                        [
                            dx[0][ax][bx_ + ex]
                            * dy[0][ay][by_ + ey]
                            * dz[k][az][bz_ + ez]
                            for (bx_, by_, bz_) in mon_j
                        ]
                        for (ax, ay, az) in mon_i
                    ]
                    tmp = [
                        [
                            sum(
                                m_i[r][ii] * cblk[ii][jj]
                                for ii in range(len(mon_i))
                            )
                            for jj in range(len(mon_j))
                        ]
                        for r in range(di)
                    ]
                    for r in range(di):
                        for c in range(dj):
                            arr[ci, r, c] = float(
                                sum(
                                    tmp[r][jj] * m_j[c][jj]
                                    for jj in range(len(mon_j))
                                )
                            )
                out[(op_name, k)] = arr
    return out


def test_sh_eta_extreme_ratios_r0_and_small_r_unequal_l() -> None:
    """Pole-free C-SH-eta holds <1e-13 vs 60-digit Decimal at extreme cases."""
    e_az = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float64)

    def _wrap_jvp(prev_fn: Any) -> Any:
        def wrapped(p: Tensor) -> tuple[Tensor, ...]:
            out = jvp(prev_fn, (p,), (e_az,))[1]
            return out

        return wrapped

    def _check_case(
        li: int,
        lj: int,
        ai: float,
        aj: float,
        r_vec: tuple[float, float, float],
    ) -> None:
        si = Shell(
            angmom=li,
            alphas=torch.tensor([ai], dtype=torch.float64),
            coeffs=torch.tensor([1.0], dtype=torch.float64),
        )
        sj = Shell(
            angmom=lj,
            alphas=torch.tensor([aj], dtype=torch.float64),
            coeffs=torch.tensor([1.0], dtype=torch.float64),
        )
        basis = Basis(shells={1: [si], 2: [sj]}, spherical=True)
        pos = torch.tensor([[0.0, 0.0, 0.0], list(r_vec)], dtype=torch.float64)
        st = Structure(numbers=torch.tensor([1, 2]), positions=pos)
        di = 2 * li + 1
        refs = _dec_ref_sph_deriv_z(li, lj, ai=ai, aj=aj, r_vec=r_vec, max_k=4)

        def f0(p: Tensor) -> tuple[Tensor, ...]:
            return moments(basis, st.replace(positions=p), max_order=2)

        fn: Any = f0
        for k in range(5):
            if k > 0:
                fn = _wrap_jvp(fn)
            s_g, d_g, q_g = fn(pos)
            for op_name, got in (
                ("S", s_g[None, :di, di:]),
                ("D", d_g[:, :di, di:]),
                ("Q6", q_g[:, :di, di:]),
            ):
                ref = refs[(op_name, k)]
                err = np.abs(got.numpy() - ref).max()
                rel = err / max(np.abs(ref).max(), 1e-30)
                assert rel < 1e-13, (
                    f"({li},{lj}) ai={ai} aj={aj} R={r_vec} "
                    f"{op_name} k={k}: rel={rel:.2e}"
                )

    # 1. Extreme exponent ratios (65,414 & 1e6), both ai > aj and ai < aj, R=0 & general R
    for ratio in (65414.0, 1e6):
        for li, lj in ((0, 2), (2, 0), (0, 3), (3, 0), (2, 2)):
            for ai, aj in ((ratio * 0.01, 0.01), (0.01, ratio * 0.01)):
                _check_case(li, lj, ai, aj, (0.0, 0.0, 0.0))
                _check_case(li, lj, ai, aj, (0.17, -0.23, 0.31))

    # 2. Unequal-l (ds & fs) at tiny separations |R| = 1e-6 and 1e-8 (no 1/R^L pole)
    for r_mag in (1e-6, 1e-8):
        r_vec = (0.3 * r_mag, -0.5 * r_mag, 0.8 * r_mag)
        for li, lj in ((2, 0), (0, 2), (3, 0), (0, 3)):
            _check_case(li, lj, 1.7, 0.6, r_vec)


def test_moments_omp_vmap_partial_outputs_zerotensor_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test OMP=1/4, vmap, partial outputs, ZeroTensor, Mode-0/1/2 & fallbacks."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    nao = basis.layout(WATER.numbers).nao
    nat = len(WATER.numbers)
    gen = torch.Generator().manual_seed(43)
    ws = torch.randn((nao, nao), dtype=torch.float64, generator=gen)
    wd = torch.randn((3, nao, nao), dtype=torch.float64, generator=gen)
    wq = torch.randn((6, nao, nao), dtype=torch.float64, generator=gen)

    # 1. Partial unused outputs (S only, D only, Q only, S+Q without D) + ZeroTensor
    def _part_loss(mask: tuple[bool, bool, bool]) -> Any:
        def fn(p: Tensor) -> Tensor:
            s, d, q = moments(basis, WATER.replace(positions=p), max_order=2)
            out = p.new_zeros(())
            if mask[0]:
                out = out + (ws * s).sum()
            if mask[1]:
                out = out + (wd * d).sum()
            if mask[2]:
                out = out + (wq * q).sum()
            return out

        return fn

    def _sep_part_loss(mask: tuple[bool, bool, bool]) -> Any:
        def fn(p: Tensor) -> Tensor:
            out = p.new_zeros(())
            if mask[0]:
                out = (
                    out
                    + (ws * overlap(basis, WATER.replace(positions=p))).sum()
                )
            if mask[1]:
                out = (
                    out
                    + (wd * int1e("j", basis, WATER.replace(positions=p))).sum()
                )
            if mask[2]:
                out = (
                    out
                    + (
                        wq * int1e("jj", basis, WATER.replace(positions=p))
                    ).sum()
                )
            return out

        return fn

    for mask in (
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, False, True),
    ):
        lm = _part_loss(mask)
        ls = _sep_part_loss(mask)
        torch.testing.assert_close(
            jacrev(grad(lm))(WATER.positions),
            jacrev(grad(ls))(WATER.positions),
            rtol=1e-12,
            atol=1e-12,
        )
        # ZeroTensor cotangents via jacrev(jacrev(jacfwd(linear)))
        torch.testing.assert_close(
            jacrev(jacrev(jacfwd(lm)))(WATER.positions),
            jacrev(jacrev(jacfwd(ls)))(WATER.positions),
            rtol=1e-11,
            atol=1e-11,
        )

    # 2. OMP=1 vs OMP=4 on moments primal, nonlinear k=3, screened DIMER, and packed vmap
    def nl_water_mom(p: Tensor) -> Tensor:
        s, d, q = moments(basis, WATER.replace(positions=p), max_order=2)
        return (s**2).sum() + 0.4 * (d**2).sum() + 0.2 * (q**2).sum()

    packed_batch = pack_structures([OH, WATER])
    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        m_1t = moments(basis, WATER, max_order=2)
        t3_1t = jacrev(jacrev(grad(nl_water_mom)))(WATER.positions)
        batched_1t = moments(basis, packed_batch, max_order=2)
        vmap_grad_1t = torch.vmap(
            lambda n, p: grad(
                lambda q: sum(
                    (x**2).sum()
                    for x in moments(
                        basis, Structure(numbers=n, positions=q), max_order=2
                    )
                )
            )(p)
        )(packed_batch.numbers, packed_batch.positions)

        torch.set_num_threads(4)
        m_4t = moments(basis, WATER, max_order=2)
        t3_4t = jacrev(jacrev(grad(nl_water_mom)))(WATER.positions)
        batched_4t = moments(basis, packed_batch, max_order=2)
        vmap_grad_4t = torch.vmap(
            lambda n, p: grad(
                lambda q: sum(
                    (x**2).sum()
                    for x in moments(
                        basis, Structure(numbers=n, positions=q), max_order=2
                    )
                )
            )(p)
        )(packed_batch.numbers, packed_batch.positions)

        for a, b in zip(m_1t, m_4t):
            torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(t3_4t, t3_1t, rtol=1e-11, atol=1e-11)
        for a, b in zip(batched_1t, batched_4t):
            torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(
            vmap_grad_4t, vmap_grad_1t, rtol=1e-12, atol=1e-12
        )

        # Verify packed batch matches separate int1e calls
        ref_packed = (
            overlap(basis, packed_batch),
            int1e("j", basis, packed_batch),
            int1e("jj", basis, packed_batch),
        )
        for got_b, ref_b in zip(batched_1t, ref_packed):
            torch.testing.assert_close(got_b, ref_b, rtol=1e-13, atol=1e-13)

        # Screened pairs path
        monkeypatch.setattr(integrals, "_SCREENING_MIN_PAIRS", 0)

        def nl_dimer(p: Tensor) -> Tensor:
            s, d, q = moments(basis, DIMER.replace(positions=p), max_order=2)
            return (s**2).sum() + (d**2).sum() + (q**2).sum()

        def nl_dimer_sep(p: Tensor) -> Tensor:
            s = overlap(basis, DIMER.replace(positions=p))
            d = int1e("j", basis, DIMER.replace(positions=p))
            q = int1e("jj", basis, DIMER.replace(positions=p))
            return (s**2).sum() + (d**2).sum() + (q**2).sum()

        torch.testing.assert_close(
            jacrev(grad(nl_dimer))(DIMER.positions),
            jacrev(grad(nl_dimer_sep))(DIMER.positions),
            rtol=1e-11,
            atol=1e-11,
        )
    finally:
        torch.set_num_threads(orig_threads)

    # 3. Mode 0 (multi-W), Mode 1, Mode 2 (varying-W), & heterogeneous w_reduce
    func_m = integrals._StructureMoments(  # pylint: disable=protected-access
        basis, max_order=2
    )
    ws_b = torch.randn((3, 2, nao, nao), dtype=torch.float64, generator=gen)
    wd_b = torch.randn((1, 2, 3, nao, nao), dtype=torch.float64, generator=gen)
    wq_b = torch.randn((3, 1, 6, nao, nao), dtype=torch.float64, generator=gen)
    u_a = torch.randn((3, 2, nat, 3), dtype=torch.float64, generator=gen)
    u_b = torch.randn((1, 2, nat, 3), dtype=torch.float64, generator=gen)
    meta_m = integrals._MomentsPosMeta(  # pylint: disable=protected-access
        func_m, order=3, has_w=(True, True, True), reduce_dims=(False, True)
    )
    ws_g = ws_b.clone().requires_grad_(True)
    wd_g = wd_b.clone().requires_grad_(True)
    wq_g = wq_b.clone().requires_grad_(True)
    out_m = (
        integrals._MomentsPosContract.apply(  # pylint: disable=protected-access
            meta_m,
            WATER.numbers,
            WATER.numbers,
            WATER.positions,
            basis.alphas,
            basis.coeffs,
            ws_g,
            wd_g,
            wq_g,
            u_a,
            u_b,
        )
    )
    # Reference via unreduced per-element single-op _PosContract calls
    ref_m = torch.zeros((3, nat, 3), dtype=torch.float64)
    for bo in range(3):
        for br in range(2):
            for op, w_sl in (
                ("ovlp", ws_b[bo, br][None, None]),
                ("j", wd_b[0, br][None]),
                ("jj", wq_b[bo, 0][None]),
            ):
                f_op = integrals._StructureIntegral(  # pylint: disable=protected-access
                    replace(
                        integrals.IntegralName.parse(op), packed=(op == "jj")
                    ),
                    basis,
                )
                c_m = (
                    integrals._ContractMeta(  # pylint: disable=protected-access
                        f_op, order=3
                    )
                )
                ref_m[
                    bo
                ] += integrals._PosContract.apply(  # pylint: disable=protected-access
                    c_m,
                    WATER.numbers,
                    WATER.numbers,
                    WATER.positions,
                    basis.alphas,
                    basis.coeffs,
                    w_sl.squeeze(0),
                    u_a[bo, br],
                    u_b[0, br],
                )
    torch.testing.assert_close(out_m, ref_m, rtol=1e-11, atol=1e-11)
    # Heterogeneous w_reduce backward across ws, wd, and wq
    g_ws, g_wd, g_wq = torch.autograd.grad(out_m.sum(), (ws_g, wd_g, wq_g))
    assert g_ws.shape == ws_b.shape
    assert g_wd.shape == wd_b.shape
    assert g_wq.shape == wq_b.shape

    # 4. Fallbacks: max_order=0, g-shell, Cartesian, packed=False, PBC, param AD
    assert len(moments(basis, WATER, max_order=0)) == 1
    torch.testing.assert_close(
        moments(basis, WATER, max_order=0)[0],
        overlap(basis, WATER),
        rtol=1e-14,
        atol=1e-14,
    )

    # l=4 g-shell fallback
    g_sh = Shell(
        angmom=4,
        alphas=torch.tensor([0.9, 0.3], dtype=torch.float64),
        coeffs=torch.tensor([0.4, 0.6], dtype=torch.float64),
    ).normalized()
    s_sh = Shell(
        angmom=0,
        alphas=torch.tensor([1.2], dtype=torch.float64),
        coeffs=torch.tensor([1.0], dtype=torch.float64),
    ).normalized()
    g_basis = Basis(shells={1: [s_sh], 8: [g_sh]}, spherical=True)
    mg = moments(g_basis, OH, max_order=2)
    torch.testing.assert_close(
        mg[0], overlap(g_basis, OH), rtol=1e-13, atol=1e-13
    )
    torch.testing.assert_close(
        mg[2], int1e("jj", g_basis, OH), rtol=1e-13, atol=1e-13
    )
    torch.testing.assert_close(
        grad(lambda p: moments(g_basis, OH.replace(positions=p), 2)[2].sum())(
            OH.positions
        ),
        grad(lambda p: int1e("jj", g_basis, OH.replace(positions=p)).sum())(
            OH.positions
        ),
        rtol=1e-12,
        atol=1e-12,
    )

    # Cartesian fallback
    cart_basis = Basis(shells=element_shells(), spherical=False)
    mc = moments(cart_basis, OH, max_order=2)
    torch.testing.assert_close(
        mc[1], int1e("j", cart_basis, OH), rtol=1e-13, atol=1e-13
    )

    # packed=False fallback (9-component quadrupole)
    mu = moments(basis, OH, max_order=2, packed=False)
    assert mu[2].shape == (
        9,
        basis.layout(OH.numbers).nao,
        basis.layout(OH.numbers).nao,
    )
    torch.testing.assert_close(
        mu[2], int1e("jj", basis, OH, packed=False), rtol=1e-13, atol=1e-13
    )

    # PBC fallback
    cell = OH.replace(
        lattice=torch.diag(torch.tensor([8.0, 8.0, 8.0], dtype=torch.float64))
    )
    mp_res = moments(basis, cell, max_order=2)
    torch.testing.assert_close(
        mp_res[0], int1e("ovlp", basis, cell), rtol=1e-13, atol=1e-13
    )
    torch.testing.assert_close(
        mp_res[2], int1e("jj", basis, cell), rtol=1e-13, atol=1e-13
    )

    # Basis-parameter AD fallback (alphas & coeffs grad + mixed jacfwd(grad_pos, alphas))
    g_al_m, g_cf_m = grad(
        lambda a, c: sum(
            x.sum() for x in moments(basis, OH, max_order=2, alphas=a, coeffs=c)
        ),
        argnums=(0, 1),
    )(basis.alphas, basis.coeffs)
    g_al_r, g_cf_r = grad(
        lambda a, c: (
            overlap(basis, OH, alphas=a, coeffs=c).sum()
            + int1e("j", basis, OH, alphas=a, coeffs=c).sum()
            + int1e("jj", basis, OH, alphas=a, coeffs=c).sum()
        ),
        argnums=(0, 1),
    )(basis.alphas, basis.coeffs)
    torch.testing.assert_close(g_al_m, g_al_r, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(g_cf_m, g_cf_r, rtol=1e-12, atol=1e-12)

    mixed_m = jacfwd(
        lambda a: grad(
            lambda p: sum(
                x.sum()
                for x in moments(basis, OH.replace(positions=p), 2, alphas=a)
            )
        )(OH.positions)
    )(basis.alphas)
    mixed_r = jacfwd(
        lambda a: grad(
            lambda p: (
                overlap(basis, OH.replace(positions=p), alphas=a).sum()
                + int1e("j", basis, OH.replace(positions=p), alphas=a).sum()
                + int1e("jj", basis, OH.replace(positions=p), alphas=a).sum()
            )
        )(OH.positions)
    )(basis.alphas)
    torch.testing.assert_close(mixed_m, mixed_r, rtol=1e-12, atol=1e-12)


def test_moments_batched_buf_m_paths() -> None:
    """Test Mode 0 (n_ubw>1), Mode 2 (bo-outer & buf_eff), and AO buf_M paths."""
    basis = Basis(shells=element_shells(), spherical=True)
    _ = basis.alphas, basis.coeffs
    nao = basis.layout(WATER.numbers).nao
    nat = len(WATER.numbers)
    gen = torch.Generator().manual_seed(71)

    func_m = integrals._StructureMoments(  # pylint: disable=protected-access
        basis, max_order=2
    )
    func_ops = {
        op: integrals._StructureIntegral(  # pylint: disable=protected-access
            replace(integrals.IntegralName.parse(op), packed=op == "jj"),
            basis,
        )
        for op in ("ovlp", "j", "jj")
    }

    def _ref_pos(
        order: int,
        w_tup: tuple[Tensor | None, Tensor | None, Tensor | None],
        u_list: tuple[Tensor, ...],
        b_out: int,
        b_red: int,
    ) -> Tensor:
        ws_in, wd_in, wq_in = w_tup
        out_ref = torch.zeros((b_out, nat, 3), dtype=torch.float64)
        for bo in range(b_out):
            for br in range(b_red):
                u_sl = tuple(
                    u[
                        0 if u.shape[0] == 1 else bo,
                        0 if u.shape[1] == 1 else br,
                    ]
                    for u in u_list
                )
                for op, w_in in (
                    ("ovlp", ws_in),
                    ("j", wd_in),
                    ("jj", wq_in),
                ):
                    if w_in is None:
                        continue
                    w_sl = w_in[
                        0 if w_in.shape[0] == 1 else bo,
                        0 if w_in.shape[1] == 1 else br,
                    ]
                    cm = integrals._ContractMeta(  # pylint: disable=protected-access
                        func_ops[op], order=order
                    )
                    out_ref[
                        bo
                    ] += integrals._PosContract.apply(  # pylint: disable=protected-access
                        cm,
                        WATER.numbers,
                        WATER.numbers,
                        WATER.positions,
                        basis.alphas,
                        basis.coeffs,
                        w_sl,
                        *u_sl,
                    )
        return out_ref

    orig_threads = torch.get_num_threads()
    try:
        # 1. Mode 2 bo-outer fast path (order=1, B_out=10, B_red=2) & partial W
        ws1 = torch.randn((10, 2, nao, nao), dtype=torch.float64, generator=gen)
        wd1 = torch.randn(
            (10, 1, 3, nao, nao), dtype=torch.float64, generator=gen
        )
        wq1 = torch.randn(
            (10, 2, 6, nao, nao), dtype=torch.float64, generator=gen
        )
        ref1_all = _ref_pos(1, (ws1, wd1, wq1), (), 10, 2)
        ref1_noq = _ref_pos(1, (ws1, wd1, None), (), 10, 2)
        meta1_all = (
            integrals._MomentsPosMeta(  # pylint: disable=protected-access
                func_m,
                order=1,
                has_w=(True, True, True),
                reduce_dims=(False, True),
            )
        )
        meta1_noq = (
            integrals._MomentsPosMeta(  # pylint: disable=protected-access
                func_m,
                order=1,
                has_w=(True, True, False),
                reduce_dims=(False, True),
            )
        )

        # 2. Mode 2 buf_eff path (order=2, n_u_vary=0, B_out=10, B_red=2)
        u_cbo = torch.randn((1, 2, nat, 3), dtype=torch.float64, generator=gen)
        ref2 = _ref_pos(2, (ws1, wd1, wq1), (u_cbo,), 10, 2)
        meta2 = integrals._MomentsPosMeta(  # pylint: disable=protected-access
            func_m,
            order=2,
            has_w=(True, True, True),
            reduce_dims=(False, True),
        )

        # 3. Mode 0 multi-W path (n_ubw > 1, order=2, B_out=4, B_red=3)
        ws0 = torch.randn((1, 3, nao, nao), dtype=torch.float64, generator=gen)
        wd0 = torch.randn(
            (1, 3, 3, nao, nao), dtype=torch.float64, generator=gen
        )
        wq0 = torch.randn(
            (1, 3, 6, nao, nao), dtype=torch.float64, generator=gen
        )
        u_var = torch.randn((4, 3, nat, 3), dtype=torch.float64, generator=gen)
        ref0 = _ref_pos(2, (ws0, wd0, wq0), (u_var,), 4, 3)

        # 4. AO contraction with n_nz_bo > nsym (order=1,2, B_out=10)
        u_ao1 = torch.randn((10, 1, nat, 3), dtype=torch.float64, generator=gen)
        u_ao2 = torch.randn((1, 1, nat, 3), dtype=torch.float64, generator=gen)
        meta_ao2 = integrals._MomentsAoMeta(  # pylint: disable=protected-access
            func_m,
            order=2,
            need_out=(True, True, True),
            reduce_dims=(False, True),
        )
        ref_ao2 = tuple(
            integrals._AoContract.apply(  # pylint: disable=protected-access
                integrals._ContractMeta(  # pylint: disable=protected-access
                    func_ops[op], order=2, reduce_dims=(False, True)
                ),
                WATER.numbers,
                WATER.numbers,
                WATER.positions,
                basis.alphas,
                basis.coeffs,
                u_ao1,
                u_ao2,
            )
            for op in ("ovlp", "j", "jj")
        )

        for nthreads in (1, 4):
            torch.set_num_threads(nthreads)
            got1_all = integrals._MomentsPosContract.apply(  # pylint: disable=protected-access
                meta1_all,
                WATER.numbers,
                WATER.numbers,
                WATER.positions,
                basis.alphas,
                basis.coeffs,
                ws1,
                wd1,
                wq1,
            )
            got1_noq = integrals._MomentsPosContract.apply(  # pylint: disable=protected-access
                meta1_noq,
                WATER.numbers,
                WATER.numbers,
                WATER.positions,
                basis.alphas,
                basis.coeffs,
                ws1,
                wd1,
            )
            got2 = integrals._MomentsPosContract.apply(  # pylint: disable=protected-access
                meta2,
                WATER.numbers,
                WATER.numbers,
                WATER.positions,
                basis.alphas,
                basis.coeffs,
                ws1,
                wd1,
                wq1,
                u_cbo,
            )
            got0 = integrals._MomentsPosContract.apply(  # pylint: disable=protected-access
                meta2,
                WATER.numbers,
                WATER.numbers,
                WATER.positions,
                basis.alphas,
                basis.coeffs,
                ws0,
                wd0,
                wq0,
                u_var,
            )
            got_ao2 = integrals._MomentsAoContract.apply(  # pylint: disable=protected-access
                meta_ao2,
                WATER.numbers,
                WATER.numbers,
                WATER.positions,
                basis.alphas,
                basis.coeffs,
                u_ao1,
                u_ao2,
            )
            torch.testing.assert_close(
                got1_all, ref1_all, rtol=1e-11, atol=1e-11
            )
            torch.testing.assert_close(
                got1_noq, ref1_noq, rtol=1e-11, atol=1e-11
            )
            torch.testing.assert_close(got2, ref2, rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(got0, ref0, rtol=1e-11, atol=1e-11)
            for got_o, ref_o in zip(got_ao2, ref_ao2):
                torch.testing.assert_close(got_o, ref_o, rtol=1e-11, atol=1e-11)
    finally:
        torch.set_num_threads(orig_threads)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_moments_compile_backward() -> None:
    """Compiled `moments` `.backward()` and inner `autograd.grad` match eager."""
    basis = Basis(shells=element_shells(), spherical=True)

    def ref_loss(positions: Tensor) -> Tensor:
        struct = OH.replace(positions=positions)
        s = overlap(basis, struct)
        d = int1e("j", basis, struct)
        q = int1e("jj", basis, struct)
        return (s**2).sum() + (d**2).sum() + (q**2).sum()

    def moments_loss(positions: Tensor) -> Tensor:
        s, d, q = moments(basis, OH.replace(positions=positions), max_order=2)
        return (s**2).sum() + (d**2).sum() + (q**2).sum()

    def inner_grad(positions: Tensor) -> Tensor:
        loss = moments_loss(positions)
        return torch.autograd.grad(loss, positions)[0]

    expected = grad(ref_loss)(OH.positions)

    compiled_loss = torch.compile(moments_loss, backend="aot_eager")
    pos1 = OH.positions.clone().requires_grad_(True)
    compiled_loss(pos1).backward()
    assert pos1.grad is not None
    torch.testing.assert_close(pos1.grad, expected, rtol=1e-12, atol=1e-12)

    pos2 = OH.positions.clone().requires_grad_(True)
    (got_ag,) = torch.autograd.grad(compiled_loss(pos2), pos2)
    torch.testing.assert_close(got_ag, expected, rtol=1e-12, atol=1e-12)

    compiled_inner = torch.compile(inner_grad, backend="aot_eager")
    pos3 = OH.positions.clone().requires_grad_(True)
    got_inner = compiled_inner(pos3)
    torch.testing.assert_close(got_inner, expected, rtol=1e-12, atol=1e-12)


def test_moments_toggled_alphas_create_graph() -> None:
    """Toggling `alphas.requires_grad_(True)` before backward keeps exact AD."""
    basis = Basis(shells=element_shells(), spherical=True)
    a_ref = basis.alphas.detach().clone().requires_grad_(True)
    pos_ref = OH.positions.clone().requires_grad_(True)
    struct_ref = OH.replace(positions=pos_ref)
    loss_ref = (
        overlap(basis, struct_ref, alphas=a_ref).sum()
        + int1e("j", basis, struct_ref, alphas=a_ref).sum()
        + int1e("jj", basis, struct_ref, alphas=a_ref).sum()
    )
    (g_pos_ref,) = torch.autograd.grad(loss_ref, pos_ref, create_graph=True)
    (g_a_ref,) = torch.autograd.grad(g_pos_ref.sum(), a_ref)

    a_tog = basis.alphas.detach().clone()
    pos_tog = OH.positions.clone().requires_grad_(True)
    s, d, q = moments(
        basis, OH.replace(positions=pos_tog), max_order=2, alphas=a_tog
    )
    a_tog.requires_grad_(True)
    (g_pos_got,) = torch.autograd.grad(
        s.sum() + d.sum() + q.sum(), pos_tog, create_graph=True
    )
    (g_a_got,) = torch.autograd.grad(g_pos_got.sum(), a_tog)

    torch.testing.assert_close(g_pos_got, g_pos_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(g_a_got, g_a_ref, rtol=1e-12, atol=1e-12)


def test_fresh_basis_nested_transform_no_cache_poisoning() -> None:
    """Fresh `Basis` under 2nd-order transforms does not poison cached params."""

    def make_loss(basis: Basis) -> Any:
        def loss(positions: Tensor) -> Tensor:
            s, d, q = moments(
                basis, OH.replace(positions=positions), max_order=2
            )
            return s.sum() + d.sum() + q.sum()

        return loss

    def make_scalar_x(basis: Basis) -> Any:
        def scalar_fn(x: Tensor) -> Tensor:
            delta = torch.zeros_like(OH.positions)
            delta[0, 0] = x
            s, d, q = moments(
                basis, OH.replace(positions=OH.positions + delta), max_order=2
            )
            return s.sum() + d.sum() + q.sum()

        return scalar_fn

    ref_basis = Basis(shells=element_shells(), spherical=True)
    ref_grad = grad(make_loss(ref_basis))(OH.positions)

    # Four nested 2nd-order transforms on fresh un-warmed Basis instances
    for kind in ("jacrev_jacfwd", "jacrev_jacrev", "jacfwd_jacfwd", "grad2"):
        fresh = Basis(shells=element_shells(), spherical=True)
        loss_fn = make_loss(fresh)
        if kind == "jacrev_jacfwd":
            _ = jacrev(jacfwd(loss_fn))(OH.positions)
        elif kind == "jacrev_jacrev":
            _ = jacrev(jacrev(loss_fn))(OH.positions)
        elif kind == "jacfwd_jacfwd":
            _ = jacfwd(jacfwd(loss_fn))(OH.positions)
        else:
            _ = grad(grad(make_scalar_x(fresh)))(
                torch.tensor(0.0, dtype=torch.float64)
            )
        # Subsequent transforms on the same Basis must succeed cleanly
        torch.testing.assert_close(
            grad(loss_fn)(OH.positions), ref_grad, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            jacrev(loss_fn)(OH.positions), ref_grad, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            jacfwd(loss_fn)(OH.positions), ref_grad, rtol=1e-12, atol=1e-12
        )

    # Basis.uncontracted inside nested transform must not poison cache either
    fresh_u = Basis(shells=element_shells(), spherical=True)

    def unc_loss(positions: Tensor) -> Tensor:
        _ = fresh_u.uncontracted
        return overlap(fresh_u, OH.replace(positions=positions)).sum()

    _ = jacrev(jacrev(unc_loss))(OH.positions)
    _ = grad(unc_loss)(OH.positions)

    # Live AD through Shell.alphas / Shell.coeffs still works (not cached stale)
    a0 = torch.tensor([1.3, 0.4], dtype=torch.float64, requires_grad=True)
    c0 = torch.tensor([0.6, 0.4], dtype=torch.float64, requires_grad=True)
    sh = Shell(angmom=0, alphas=a0, coeffs=c0)
    b_live = Basis(shells={1: [sh], 8: [sh]}, spherical=True)
    loss_live = sum(x.sum() for x in moments(b_live, OH, max_order=2))
    g_a, g_c = torch.autograd.grad(loss_live, (a0, c0))
    assert float(g_a.abs().max()) > 0.0
    assert float(g_c.abs().max()) > 0.0

    def basis_energy(b_in: Basis) -> Tensor:
        return sum(x.sum() for x in moments(b_in, OH, max_order=2))

    b_plain = Basis(
        shells={
            1: [Shell(angmom=0, alphas=a0.detach(), coeffs=c0.detach())],
            8: [Shell(angmom=0, alphas=a0.detach(), coeffs=c0.detach())],
        },
        spherical=True,
    )
    g_basis = grad(basis_energy)(b_plain)
    torch.testing.assert_close(
        g_basis.shells[1][0].alphas + g_basis.shells[8][0].alphas,
        g_a,
        rtol=1e-12,
        atol=1e-12,
    )


def test_moments_pos_contract_jvp_and_bwd_dropped_batch_axes() -> None:
    """`_MomentsPosContract` JVP and backward preserve dropped-slot batch axes."""
    basis = Basis(shells=element_shells(), spherical=True)
    nao = basis.layout(OH.numbers).nao
    nat = len(OH.numbers)
    gen = torch.Generator().manual_seed(83)

    # 1. jacfwd / jvp over vmap over vjp with batched ws (4, nao, nao) & shared wd
    ws_batch = torch.randn((4, nao, nao), dtype=torch.float64, generator=gen)
    wd_shared = torch.randn((3, nao, nao), dtype=torch.float64, generator=gen)
    dw_d = torch.randn((3, nao, nao), dtype=torch.float64, generator=gen)

    def moments_sd(positions: Tensor) -> tuple[Tensor, Tensor]:
        s, d = moments(basis, OH.replace(positions=positions), max_order=1)
        return s, d

    def separate_sd(positions: Tensor) -> tuple[Tensor, Tensor]:
        struct = OH.replace(positions=positions)
        return overlap(basis, struct), int1e("j", basis, struct)

    def vmap_vjp_wd(wd_in: Tensor, fn: Any) -> Tensor:
        _, vjp_fn = vjp(fn, OH.positions)

        def one(ws_i: Tensor, wd_i: Tensor) -> Tensor:
            return vjp_fn((ws_i, wd_i))[0]

        # map ws_batch along dim 0, share wd_in (None)
        return vmap(one, in_dims=(0, None))(ws_batch, wd_in)

    def fused_of_wd(wd_in: Tensor) -> Tensor:
        return vmap_vjp_wd(wd_in, moments_sd)

    def sep_of_wd(wd_in: Tensor) -> Tensor:
        return vmap_vjp_wd(wd_in, separate_sd)

    _, got_jvp = jvp(fused_of_wd, (wd_shared,), (dw_d,))
    _, ref_jvp = jvp(sep_of_wd, (wd_shared,), (dw_d,))
    assert got_jvp.shape == (4, nat, 3)
    torch.testing.assert_close(got_jvp, ref_jvp, rtol=1e-11, atol=1e-11)

    got_jf = jacfwd(fused_of_wd)(wd_shared)
    ref_jf = jacfwd(sep_of_wd)(wd_shared)
    torch.testing.assert_close(got_jf, ref_jf, rtol=1e-11, atol=1e-11)

    # 2. Direct _MomentsPosContract with reduced axis carried ONLY by ws (None tangent)
    func_m = integrals._StructureMoments(  # pylint: disable=protected-access
        basis, max_order=1
    )
    meta = integrals._MomentsPosMeta(  # pylint: disable=protected-access
        func_m, order=1, has_w=(True, True, False), reduce_dims=(False, True)
    )
    ws_kr = torch.randn((3, 4, nao, nao), dtype=torch.float64, generator=gen)
    wd_11 = torch.randn((1, 1, 3, nao, nao), dtype=torch.float64, generator=gen)
    dwd_11 = torch.randn(
        (1, 1, 3, nao, nao), dtype=torch.float64, generator=gen
    )

    def pos_contract_wd(wd_in: Tensor) -> Tensor:
        out = integrals._MomentsPosContract.apply(  # pylint: disable=protected-access
            meta,
            OH.numbers,
            OH.numbers,
            OH.positions,
            basis.alphas,
            basis.coeffs,
            ws_kr,
            wd_in,
        )
        assert isinstance(out, Tensor)
        return out

    eps = 1e-6
    fd_jvp = (
        pos_contract_wd(wd_11 + eps * dwd_11)
        - pos_contract_wd(wd_11 - eps * dwd_11)
    ) / (2.0 * eps)
    _, got_red_jvp = jvp(pos_contract_wd, (wd_11,), (dwd_11,))
    assert got_red_jvp.shape == (3, nat, 3)
    torch.testing.assert_close(got_red_jvp, fd_jvp, rtol=1e-7, atol=1e-7)

    # Backward w.r.t. wd_11 must also include the 4x reduced-axis multiplicity
    cot = torch.randn((3, nat, 3), dtype=torch.float64, generator=gen)
    wd_req = wd_11.clone().requires_grad_(True)
    (g_wd,) = torch.autograd.grad((pos_contract_wd(wd_req) * cot).sum(), wd_req)
    vjp_dot = (g_wd * dwd_11).sum()
    jvp_dot = (got_red_jvp * cot).sum()
    torch.testing.assert_close(vjp_dot, jvp_dot, rtol=1e-11, atol=1e-11)


def test_library_moments_contract_invalid_raises() -> None:
    """`library.int2c_moments_{pos,ao}_contract` raise ValueError on invalid inputs."""
    g_sh = Shell(
        angmom=4,
        alphas=torch.tensor([0.9], dtype=torch.float64),
        coeffs=torch.tensor([1.0], dtype=torch.float64),
    )
    s_sh = Shell(
        angmom=0,
        alphas=torch.tensor([1.2], dtype=torch.float64),
        coeffs=torch.tensor([1.0], dtype=torch.float64),
    )
    g_basis = Basis(shells={1: [s_sh], 8: [g_sh]}, spherical=True)
    g_layout = g_basis.layout(OH.numbers)
    g_atm = g_layout.atm(OH.numbers)
    g_env = g_layout.env(
        OH.numbers, OH.positions, g_basis.alphas, g_basis.coeffs
    )
    g_ws = np.ones((1, g_layout.nao, g_layout.nao), dtype=np.float64)

    ok_basis = Basis(shells=element_shells(), spherical=True)
    ok_layout = ok_basis.layout(OH.numbers)
    ok_atm = ok_layout.atm(OH.numbers)
    ok_env = ok_layout.env(
        OH.numbers, OH.positions, ok_basis.alphas, ok_basis.coeffs
    )
    ok_ws = np.ones((1, ok_layout.nao, ok_layout.nao), dtype=np.float64)
    nctr2_bas = ok_layout.bas.copy()
    nctr2_bas[:, 3] = 2
    u1 = [np.ones((1, len(OH.numbers), 3), dtype=np.float64)]

    # 1. g-shell (l=4)
    with pytest.raises(ValueError, match="max_l <= 3"):
        library.int2c_moments_pos_contract(
            2,
            1,
            weights_s=g_ws,
            map_weights_s=None,
            weights_d=None,
            map_weights_d=None,
            weights_q=None,
            map_weights_q=None,
            b_out=1,
            b_red=1,
            us=(),
            map_us=(),
            pairs=None,
            atm=g_atm,
            bas=g_layout.bas,
            env=g_env,
            ao_loc=g_layout.ao_loc,
        )
    with pytest.raises(ValueError, match="max_l <= 3"):
        library.int2c_moments_ao_contract(
            2,
            1,
            need_s=True,
            need_d=False,
            need_q=False,
            b_out=1,
            b_red=1,
            us=u1,
            map_us=(None,),
            pairs=None,
            atm=g_atm,
            bas=g_layout.bas,
            env=g_env,
            ao_loc=g_layout.ao_loc,
        )

    # 2. nctr > 1
    with pytest.raises(ValueError, match="nctr == 1"):
        library.int2c_moments_pos_contract(
            1,
            1,
            weights_s=ok_ws,
            map_weights_s=None,
            weights_d=None,
            map_weights_d=None,
            weights_q=None,
            map_weights_q=None,
            b_out=1,
            b_red=1,
            us=(),
            map_us=(),
            pairs=None,
            atm=ok_atm,
            bas=nctr2_bas,
            env=ok_env,
            ao_loc=ok_layout.ao_loc,
        )
    with pytest.raises(ValueError, match="nctr == 1"):
        library.int2c_moments_ao_contract(
            1,
            1,
            need_s=True,
            need_d=False,
            need_q=False,
            b_out=1,
            b_red=1,
            us=u1,
            map_us=(None,),
            pairs=None,
            atm=ok_atm,
            bas=nctr2_bas,
            env=ok_env,
            ao_loc=ok_layout.ao_loc,
        )

    # 3. Invalid max_order=0 and order=5/0
    for bad_max, bad_ord in ((0, 1), (2, 5), (2, 0)):
        with pytest.raises(ValueError, match="max_order"):
            library.int2c_moments_pos_contract(
                bad_max,
                bad_ord,
                weights_s=ok_ws,
                map_weights_s=None,
                weights_d=None,
                map_weights_d=None,
                weights_q=None,
                map_weights_q=None,
                b_out=1,
                b_red=1,
                us=(),
                map_us=(),
                pairs=None,
                atm=ok_atm,
                bas=ok_layout.bas,
                env=ok_env,
                ao_loc=ok_layout.ao_loc,
            )
        with pytest.raises(ValueError, match="max_order"):
            library.int2c_moments_ao_contract(
                bad_max,
                bad_ord,
                need_s=True,
                need_d=False,
                need_q=False,
                b_out=1,
                b_red=1,
                us=u1,
                map_us=(None,),
                pairs=None,
                atm=ok_atm,
                bas=ok_layout.bas,
                env=ok_env,
                ao_loc=ok_layout.ao_loc,
            )


def test_pos_contract_mode0_multi_ubw_buf_t() -> None:
    """`GTOint2c_pos_contract` Mode 0 (`n_ubw > 1`) matches reference at 1T/4T."""
    basis = Basis(shells=element_shells(), spherical=True)
    nao = basis.layout(WATER.numbers).nao
    nat = len(WATER.numbers)
    gen = torch.Generator().manual_seed(97)
    u0 = torch.randn((1, 5, nat, 3), dtype=torch.float64, generator=gen)
    u1 = torch.randn((4, 5, nat, 3), dtype=torch.float64, generator=gen)

    orig_threads = torch.get_num_threads()
    try:
        for op, cop in (("ovlp", 1), ("j", 3), ("jj", 6)):
            func_op = integrals._StructureIntegral(  # pylint: disable=protected-access
                replace(integrals.IntegralName.parse(op), packed=op == "jj"),
                basis,
            )
            w_shape = (1, 5, nao, nao) if cop == 1 else (1, 5, cop, nao, nao)
            w_in = torch.randn(w_shape, dtype=torch.float64, generator=gen)
            meta_red = (
                integrals._ContractMeta(  # pylint: disable=protected-access
                    func_op, order=3, reduce_dims=(False, True)
                )
            )
            meta_1 = (
                integrals._ContractMeta(  # pylint: disable=protected-access
                    func_op, order=3, reduce_dims=(False,)
                )
            )

            ref = torch.zeros((4, nat, 3), dtype=torch.float64)
            for br in range(5):
                ref += integrals._PosContract.apply(  # pylint: disable=protected-access
                    meta_1,
                    WATER.numbers,
                    WATER.numbers,
                    WATER.positions,
                    basis.alphas,
                    basis.coeffs,
                    w_in[:, br],
                    u0[:, br],
                    u1[:, br],
                )

            for nthreads in (1, 4):
                torch.set_num_threads(nthreads)
                got = integrals._PosContract.apply(  # pylint: disable=protected-access
                    meta_red,
                    WATER.numbers,
                    WATER.numbers,
                    WATER.positions,
                    basis.alphas,
                    basis.coeffs,
                    w_in,
                    u0,
                    u1,
                )
                torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)
    finally:
        torch.set_num_threads(orig_threads)


def test_sh_tables_header_matches_generator() -> None:
    """Checked-in `sh_tables.h` matches `gen_sh_tables.py` byte-for-byte."""
    pytest.importorskip("sympy")
    pytest.importorskip("mpmath")

    gto_dir = Path(library.__file__).resolve().parent / "libs" / "gto"
    gen_path = gto_dir / "gen_sh_tables.py"
    hdr_path = gto_dir / "sh_tables.h"
    spec = importlib.util.spec_from_file_location("gen_sh_tables", gen_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert hdr_path.read_text(encoding="utf-8") == mod.generate_header()
