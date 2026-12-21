"""DPLUR / DP2M implicit time stepping kernels.

Pure-move split from :mod:`multiblock`; the names are re-exported there.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import digitalfilter
from .blocks import BlockSet, _device_metrics
from .errors import SetupError
from .kernels import BlockKernels, flux_mu_t_kernel
from .solver import (dplur_error, dplur_pack, dplur_pad_delta, dplur_relax,
                     dplur_relax_transport, dplur_residual, dplur_transport_pack,
                     dplur_zero_fixed_inner)


class DplurKernels:
    """DPLUR / DP2M 隐式推进的逐块 jit 内核与参数。

    数学核在 :mod:`solver`（:func:`solver.flux_jacobian_vec`、:func:`solver.dplur_pack`、
    :func:`solver.dplur_residual`、:func:`solver.dplur_relax`），这里只做逐块封装与调度：
    每块有 setup（对角预条件 + 残差 + δU^(0)）、pad（δU 补物理边界鬼胞）、relax（一次松弛）、
    apply（U^p + δU 后重新 prepare）和 rho_mean。带涡黏回调的块另用 :func:`flux_mu_t_kernel`
    （同一次 viscous_fluxes 返回 Ev 和内区 μ_t），把 μ_t 并入对角谱半径 μ_eff = μ + μ_t。
    单块走 :func:`whole_step_dplur` 整步 jit，多块走 :func:`dplur_step` 宿主逐段调度；
    两边调用的是同一批内核，数值逐位一致。
    """

    def __init__(self, built: BlockSet, kernels: BlockKernels, *, variant="dp2",
                 residual="bdf2", m_max=4, p_max=20, eps=1e-5):
        if variant not in ("dp2m", "dp2"):
            raise SetupError(f"unknown DPLUR variant {variant!r}; options: ('dp2m', 'dp2')")
        if residual not in ("bdf2", "cn"):
            raise SetupError(f"unknown DPLUR residual {residual!r}; options: ('bdf2', 'cn')")
        self.kernels = kernels
        self.built = built
        self.variant = variant
        self.residual = residual
        self.m_max = int(m_max)
        self.p_max = int(p_max)
        self.eps = float(eps)
        self.blocks = built.blocks
        self.names = list(kernels.names)
        self.count = len(self.blocks)
        self.gamma = built.gamma
        self.viscous = kernels.vis_order is not None
        self.hybrid = kernels.theta_nodes is not None
        self.metrics = [_device_metrics(built, block) for block in self.blocks]
        self.prepare = kernels.prepare
        self.rhs = kernels.rhs
        # 数字滤波入口：最多一块带 inlet（Inlet 在 kernels.digital），该块的 prepare
        # 每步要拿本步 t^{n+1} 的入口鬼层历史；别的块仍走单参 prepare。
        self.digital = kernels.digital
        self.digital_block = next(
            (number for number, block in enumerate(self.blocks)
             if getattr(block.execution, "digital", None) is not None), None)
        if self.digital is not None and self.digital_block is None:
            raise SetupError("kernels.digital is set but no block carries a digital-filter inlet")
        self.flux = kernels.flux if self.viscous else []
        # 有涡黏回调的块用 flux_mu_t_kernel：同一段 viscous_fluxes 顺带交回内区 μ_t，
        # 供对角谱半径 μ_eff = μ + μ_t；层流块仍走 kernels.flux（不额外算 μ_t）。
        self.mu_t_fns = list(kernels.mu_t_fns)
        self.flux_mu = [flux_mu_t_kernel(block, kernels.vis_order, built,
                                         mu_t_fn=self.mu_t_fns[number], prt=kernels.prt)
                        if self.viscous and self.mu_t_fns[number] is not None else None
                        for number, block in enumerate(self.blocks)]
        self.divsum = kernels.divergence_sum if self.viscous else []
        self.sources = kernels.sources
        self.has_source = kernels.has_source
        self.theta_nodes = kernels.theta_nodes
        self.swap = kernels.swap
        self.swap_ev = kernels.swap_ev
        self.swap_delta = kernels.swap_delta
        # 挂了边界回调/特殊边界脚本时，普通切口层共享点要在 prepare 后同步（和 RK3 一样）；
        # 没有回调时是 None，路径不变。
        self.sync = kernels.sync
        # 湍流输运方程（SA 1 行、SST 2 行）：DPLUR 里各自用标量对角预条件与标量邻点松弛，
        # 不并入 Euler 的 5 行 A·δU 块；回调来自 kernels.tur_fns（带 diag_fields 方法）。
        self.tur_rhs = list(kernels.tur_rhs)
        self.tur_fns = list(kernels.tur_fns)
        self.nvars = [block.grid.nvars for block in self.blocks]
        for number, block in enumerate(self.blocks):
            if block.grid.nvars > 5 and not self.tur_rhs:
                raise SetupError(
                    f"block {block.name!r} has {block.grid.nvars} variables but no turbulence "
                    "transport RHS was compiled; build the kernels with tur_rhs")
            if block.grid.nvars > 5 and not hasattr(self.tur_fns[number], "diag_fields"):
                raise SetupError(
                    f"block {block.name!r} needs a turbulence callback with diag_fields for DPLUR")
        self.setup = [self._setup_kernel(block, number)
                      for number, block in enumerate(self.blocks)]
        self.pad = [self._pad_kernel(block) for block in self.blocks]
        self.relax = [self._relax_kernel(block) for block in self.blocks]
        self.apply = [self._apply_kernel(block, number)
                      for number, block in enumerate(self.blocks)]
        self.rho_mean = [self._rho_mean_kernel(block) for block in self.blocks]

    def _setup_kernel(self, block, number):
        inner = block.grid.inner()
        spatial = inner[1:]
        nvars = block.grid.nvars
        gamma = self.gamma
        metrics = self.metrics[number]
        phys = block.execution.phys
        viscous = self.viscous
        residual = self.residual
        grid = block.grid
        axes = block.axes
        dxs = block.dxs
        tur_fn = self.tur_fns[number] if nvars > 5 else None
        ntrans = max(nvars - 5, 0)

        def setup(rhs_full, state_full, un_inner, uprev_inner, rhs_n_inner, mu_t_inner,
                  dt, first, dt_eff, c0):
            res5 = dplur_residual(rhs_full[:5][inner], state_full[:5][inner], un_inner[:5],
                                  uprev_inner[:5], dt, first, residual, rhs_n_inner[:5])
            inv_D, pack = dplur_pack(state_full[:5], grid, gamma, metrics, dxs, axes,
                                     dt_eff, c0, phys, viscous=viscous, mu_t=mu_t_inner)
            delta5 = res5 * inv_D[None]
            if ntrans == 0:
                return res5, delta5, (inv_D, pack, ())
            res_t = dplur_residual(rhs_full[5:][inner], state_full[5:][inner], un_inner[5:],
                                   uprev_inner[5:], dt, first, residual, rhs_n_inner[5:])
            diag = tur_fn.diag_fields(state_full)
            inv_ds, packs_t, deltas = [], [], []
            for row in range(ntrans):
                D_eff, slope = diag[row]
                inv_Dt, pack_t = dplur_transport_pack(
                    state_full[:5], grid, gamma, metrics, dxs, axes, dt_eff, c0, D_eff, slope)
                inv_ds.append(inv_Dt)
                packs_t.append(pack_t)
                deltas.append(res_t[row] * inv_Dt)
            res = jnp.concatenate([res5, res_t], axis=0)
            delta = jnp.concatenate([delta5, jnp.stack(deltas)], axis=0)
            return res, delta, (inv_D, pack, tuple(zip(inv_ds, packs_t)))

        return jax.jit(setup)

    def _pad_kernel(self, block):
        grid = block.grid
        faces = tuple(block.faces)
        callback = getattr(block.execution, "callback", None) is not None

        def pad(delta_inner):
            return dplur_pad_delta(delta_inner, faces, grid, callback=callback)

        return jax.jit(pad)

    def _relax_kernel(self, block):
        grid = block.grid
        gamma = self.gamma
        axes = block.axes
        faces = tuple(block.faces)
        nvars = block.grid.nvars
        callback = getattr(block.execution, "callback", None) is not None

        def relax(delta_full, res_inner, state_full, pack):
            out5 = dplur_relax(delta_full[:5], res_inner[:5], state_full[:5],
                               (pack[0], pack[1]), grid, gamma, axes)
            if nvars == 5:
                return dplur_zero_fixed_inner(out5, faces, grid, callback=callback)
            rows = [out5]
            for index, row in enumerate(range(5, nvars)):
                inv_Dt, pack_t = pack[2][index]
                out_r = dplur_relax_transport(
                    delta_full, row, res_inner[row], inv_Dt, pack_t, grid, axes)
                rows.append(out_r[None])
            out = jnp.concatenate(rows, axis=0)
            return dplur_zero_fixed_inner(out, faces, grid, callback=callback)

        return jax.jit(relax)

    def _apply_kernel(self, block, number):
        inner = block.grid.inner()
        prepare = self.prepare[number]
        if number == self.digital_block:
            # 数字滤波块的 prepare 要带本物理步的入口鬼层历史（t^{n+1}）。
            def apply(state_full, delta_inner, history):
                updated = state_full.at[inner].add(delta_inner)
                return updated if prepare is None else prepare(updated, history)
            return jax.jit(apply)

        def apply(state_full, delta_inner):
            updated = state_full.at[inner].add(delta_inner)
            if prepare is not None:
                updated = prepare(updated)
            return updated

        return jax.jit(apply)

    def _rho_mean_kernel(self, block):
        inner = block.grid.inner()

        def mean_rho(state_full):
            return jnp.mean(state_full[inner][0])

        return jax.jit(mean_rho)

    def _rhs_full(self, states):
        """一次空间残差 L(U)（无粘 + 粘性 + 源项），states 是已准备并交换过的各块状态。

        返回 ``(du, mu_ts)``：``du`` 是各块含鬼胞的右端项；``mu_ts`` 是各块内区 μ_t
        （层流或粘性关闭时该块为 ``None``），供对角谱半径把 μ_t 并入 μ_eff。
        """
        if self.hybrid:
            nodes = self.theta_nodes(states)
            du = [rhs(q, field) for rhs, q, field in zip(self.rhs, states, nodes)]
        else:
            du = [rhs(q) for rhs, q in zip(self.rhs, states)]
        mu_ts = [None] * self.count
        if self.viscous:
            ev = []
            for number, (flux, flux_mu, q) in enumerate(
                    zip(self.flux, self.flux_mu, states)):
                if flux_mu is not None:
                    ev_n, mu_ts[number] = flux_mu(q)
                else:
                    ev_n = flux(q)
                ev.append(ev_n)
            moved = self.swap_ev(*ev)
            du = [total(ev_b, du_b)
                  for total, ev_b, du_b in zip(self.divsum, moved, du)]
        if self.has_source:
            for number, terms in enumerate(self.sources):
                inner = self.blocks[number].grid.inner()
                for term in terms:
                    added = jnp.zeros_like(states[number]).at[inner].set(
                        term(states[number])[inner])
                    du[number] = du[number] + added
            du = [item.astype(jnp.float32) for item in du]
        if self.tur_rhs:
            # 湍流输运行（SA 第 5 行、SST 第 5/6 行）：真实半离散 RHS（dt=None，不用 RK3 的
            # 显式点隐式缩放）；破坏项的刚性由输运行对角里的 Patankar 斜率吸收。
            for number, fn in enumerate(self.tur_rhs):
                state = states[number]
                if state.shape[0] <= 5:
                    continue
                extra = fn(state, None)
                if not isinstance(extra, (tuple, list)):
                    extra = (extra,)
                full = jnp.zeros_like(state, dtype=du[number].dtype)
                full = full.at[:5].set(du[number][:5])
                for offset, field in enumerate(extra):
                    full = full.at[5 + offset].add(field)
                du[number] = full
        return du, mu_ts


def dplur_step(dplur: DplurKernels, cons: dict, hist: dict, dt, first, inlet=None):
    """多块 DPLUR 一个物理步（宿主逐段调度，与单块 whole_step_dplur 同一批内核）。

    cons 是 {块名: U^n}（带鬼胞），hist 是 {块名: U^{n-1}}（内区守恒量）。
    返回 (final, hist_new, converged, iters)：final 是收敛后的 U^{n+1}（已 prepare +
    跨块交换），hist_new 是下一步要用的 U^{n-1}（即本步起点的内区 U^n），
    converged 是内迭代是否在 p_max 内收敛，iters 是实际内迭代次数。

    带数字滤波入口时（dplur.digital 不是 None）：inlet 是 t^n 的入口状态，步首推进两次
    dt/2 得到 t^{n+1} 的入口状态，内迭代全程用终点的入口历史 prepare；返回
    (final, hist_new, converged, iters, inlet_end, cold)。否则返回 4 元组。
    """
    names = list(dplur.names)
    blocks = dplur.blocks
    inners = [block.grid.inner() for block in blocks]
    sizes = [block.grid.nk * block.grid.nj * block.grid.ni for block in blocks]
    digital = dplur.digital
    if digital is None:
        if inlet is not None:
            raise SetupError("an inlet state was given but this block set has no digital-filter "
                             "block")
        history = inlet_end = cold = None
    else:
        if inlet is None:
            raise SetupError("the DPLUR block set has a digital-filter inlet: pass its state")
        middle, _, bad_mid = digitalfilter.advance_compiled(digital, inlet, dt / 2)
        end, _, bad_end = digitalfilter.advance_compiled(digital, middle, dt / 2)
        inlet_end = end
        cold = (digitalfilter.temperature_count(bad_mid, bad_end)
                if digital.temperature != 0.0 else None)
        history = end.history
    states = [cons[name] for name in names]
    states = [prepare(q, history) if number == dplur.digital_block else
              (prepare(q) if prepare is not None else q)
              for number, (prepare, q) in enumerate(zip(dplur.prepare, states))]
    if dplur.sync is not None:
        states = list(dplur.sync(*states))
    states = list(dplur.swap(*states))
    un = [q[inner] for q, inner in zip(states, inners)]
    rhs_n_fixed = None
    if dplur.residual == "cn" and digital is not None:
        # CN 残差里的 L(U^n) 必须按 t^n 的入口历史准备原始状态算；内迭代的状态用
        # t^{n+1} 的 end.history 准备，两边的边界时刻不能混。
        before = [cons[name] for name in names]
        before = [prepare(q, inlet.history) if number == dplur.digital_block else
                  (prepare(q) if prepare is not None else q)
                  for number, (prepare, q) in enumerate(zip(dplur.prepare, before))]
        before = list(dplur.swap(*before))
        prev_rhs, _prev_mu = dplur._rhs_full(before)
        rhs_n_fixed = [jnp.array(item[inner]) for item, inner in zip(prev_rhs, inners)]
        del before, prev_rhs, _prev_mu
    means = [float(fn(q)) for fn, q in zip(dplur.rho_mean, states)]
    rho0 = jnp.asarray(sum(m * n for m, n in zip(means, sizes)) / sum(sizes),
                       dtype=jnp.float32)
    dt_f = jnp.asarray(dt, dtype=jnp.float32)
    first_flag = jnp.asarray(first, dtype=jnp.int32)
    c0 = jnp.where(first_flag > 0, jnp.float32(1.0), jnp.float32(1.5))
    half = 0.5 if dplur.variant == "dp2m" else 1.0
    dt_eff = jnp.where(first_flag > 0, dt_f, dt_f * jnp.float32(half))
    rhs_n = rhs_n_fixed
    converged = False
    iters = 0
    for p in range(dplur.p_max):
        rhs, mu_ts = dplur._rhs_full(states)
        if dplur.residual == "cn":
            if p == 0 and rhs_n is None:
                rhs_n = [jnp.array(item[inner]) for item, inner in zip(rhs, inners)]
            rhs_n_arg = rhs_n
        else:
            rhs_n_arg = un
        setup_out = [fn(rhs[i], states[i], un[i], hist[names[i]], rhs_n_arg[i], mu_ts[i],
                        dt_f, first_flag, dt_eff, c0)
                     for i, fn in enumerate(dplur.setup)]
        del mu_ts                      # 内区 μ_t 已并入 pack，松弛阶段不再需要
        res = [item[0] for item in setup_out]
        delta = [item[1] for item in setup_out]
        packs = [item[2] for item in setup_out]
        for _m in range(dplur.m_max):
            filled = [pad(d) for pad, d in zip(dplur.pad, delta)]
            moved = list(dplur.swap_delta(*filled))
            delta = [relax(mv, res[i], states[i], packs[i])
                     for i, (relax, mv) in enumerate(zip(dplur.relax, moved))]
        err = (sum(float(dplur_error(d, rho0, (d[5:], un[i][5:]) if d.shape[0] > 5 else None))
                   * n for i, (d, n) in enumerate(zip(delta, sizes))) / sum(sizes))
        if digital is None:
            states = [apply(q, d) for apply, q, d in zip(dplur.apply, states, delta)]
        else:
            states = [apply(q, d, history) if number == dplur.digital_block else apply(q, d)
                      for number, (apply, q, d) in enumerate(
                          zip(dplur.apply, states, delta))]
        if dplur.sync is not None:
            states = list(dplur.sync(*states))
        states = list(dplur.swap(*states))
        iters = p + 1
        if err <= dplur.eps:
            converged = True
            break
    final = dict(zip(names, states))
    hist_new = dict(zip(names, un))
    if digital is None:
        return final, hist_new, converged, iters
    return final, hist_new, converged, iters, inlet_end, cold


def whole_step_dplur(dplur: DplurKernels):
    """单块 DPLUR 整步 jit：step(cons, hist, dt, first) -> (cons_new, hist_new, converged, iters)。

    整步在设备上一次调度：p 循环用 lax.while_loop（收敛即停），每次内迭代的
    m_max 次松弛用 lax.fori_loop，不重算通量。输入 cons 的缓冲捐出。
    hist 是内区 U^{n-1}（5, nk, nj, ni）；first 非零表示首步 BDF1。

    带数字滤波入口（dplur.digital 不是 None）时函数是
    step(cons, hist, dt, first, inlet) -> (cons_new, hist_new, converged, iters,
    inlet_end, cold)：步首把入口状态推进两次 dt/2，内迭代全程用终点的入口历史 prepare。
    """
    if dplur.count != 1:
        raise SetupError("whole_step_dplur needs a single-block block set")
    if dplur.sync is not None:
        raise SetupError("whole_step_dplur needs a single-block block set without interface sync")
    block = dplur.blocks[0]
    inner = block.grid.inner()
    prepare = dplur.prepare[0]
    setup = dplur.setup[0]
    pad = dplur.pad[0]
    relax = dplur.relax[0]
    apply = dplur.apply[0]
    digital = dplur.digital
    m_max = int(dplur.m_max)
    p_max = int(dplur.p_max)
    eps = jnp.asarray(dplur.eps, dtype=jnp.float32)
    half = jnp.asarray(0.5 if dplur.variant == "dp2m" else 1.0, dtype=jnp.float32)
    cn = dplur.residual == "cn"

    def step(cons, hist, dt, first, inlet):
        un_inner = cons[inner]
        dt32 = jnp.asarray(dt, dtype=jnp.float32)
        first_flag = jnp.asarray(first, dtype=jnp.int32)
        c0 = jnp.where(first_flag > 0, jnp.float32(1.0), jnp.float32(1.5))
        dt_eff = jnp.where(first_flag > 0, dt32, dt32 * half)
        rho0 = jnp.mean(un_inner[0])
        if digital is None:
            history = inlet_end = cold = None
            state0 = prepare(cons) if prepare is not None else cons
            rhs_n_fixed = None
        else:
            if inlet is None:
                raise SetupError("the DPLUR run has a digital-filter inlet: pass its state")
            middle, _, bad_mid = digitalfilter.advance_compiled(digital, inlet, dt / 2)
            end, _, bad_end = digitalfilter.advance_compiled(digital, middle, dt / 2)
            history = end.history
            inlet_end = end
            cold = (digitalfilter.temperature_count(bad_mid, bad_end)
                    if digital.temperature != 0.0 else None)
            state0 = prepare(cons, history) if prepare is not None else cons
            rhs_n_fixed = None
            if cn:
                before = prepare(cons, inlet.history) if prepare is not None else cons
                prev_rhs, _prev_mu = dplur._rhs_full([before])
                rhs_n_fixed = jnp.array(prev_rhs[0][inner])
                del before, prev_rhs, _prev_mu
        if cn:
            carry = (state0, jnp.int32(0), jnp.bool_(False), jnp.int32(0),
                     jnp.zeros_like(hist) if rhs_n_fixed is None else rhs_n_fixed)
        else:
            carry = (state0, jnp.int32(0), jnp.bool_(False), jnp.int32(0))

        def cond(carry):
            return jnp.logical_not(carry[2]) & (carry[1] < p_max)

        def body(carry):
            state, p, _done, iters = carry[:4]
            rhs_n = carry[4] if cn else None
            rhs_list, mu_ts = dplur._rhs_full([state])
            rhs_full = rhs_list[0]
            mu_t_inner = mu_ts[0]
            if cn:
                first_rhs = rhs_full[inner] if rhs_n_fixed is None else rhs_n_fixed
                rhs_n = jnp.where(p == 0, first_rhs, rhs_n)
            res, delta, pack = setup(rhs_full, state, un_inner, hist,
                                     rhs_n if cn else un_inner, mu_t_inner,
                                     dt32, first_flag, dt_eff, c0)

            def relax_body(_i, delta_inner):
                filled = pad(delta_inner)
                return relax(filled, res, state, pack)

            delta = jax.lax.fori_loop(0, m_max, relax_body, delta)
            err = dplur_error(delta, rho0,
                              (delta[5:], un_inner[5:]) if delta.shape[0] > 5 else None)
            if digital is None:
                state_new = apply(state, delta)
            else:
                state_new = apply(state, delta, history)
            out = (state_new, p + 1, err <= eps, iters + 1)
            if cn:
                out = out + (rhs_n,)
            return out

        carry = jax.lax.while_loop(cond, body, carry)
        state_f, _p, done_f, iters_f = carry[:4]
        if digital is None:
            return state_f, un_inner, done_f, iters_f
        return state_f, un_inner, done_f, iters_f, inlet_end, cold

    if digital is None:
        return jax.jit(lambda cons, hist, dt, first: step(cons, hist, dt, first, None),
                       donate_argnums=(0,))
    return jax.jit(step, donate_argnums=(0,))
