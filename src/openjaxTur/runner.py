"""Startup: mesh selection, assembly, startup banner, restart, CFL report and warm-up.

Three steps shared by the CLI and the library interface:

- :func:`select_mesh` validates the CGNS mesh (one zone or several) through
  :func:`multiblock.enter`: release checks, zone selection, topology validation;
- :func:`prepare` stores the validated topology and reference scale and returns a
  :class:`Case`;
- :func:`start` assembles the blocks, prints the banner, restores a checkpoint if
  requested, reports CFL, warms up one step and returns :class:`advance.StartedRun`.

Time stepping lives only in :func:`advance.run`. A single-zone mesh runs as one
whole-step jit with donated buffers; multi-block meshes are scheduled block by
block stage by stage (:func:`kernels.solve_step`).
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from . import (config, digitalfilter, init, io, mesh, multiblock,
               runtime_config, slices, statistics)
from .advance import StartedRun
from .advance import run as advance
from .ana import invalid_point
from .cases import physical_params
from .errors import RuntimeExecutionError, SetupError
from .schemes import HYBRID_SCHEME, HYBRID_THETAS
from .solver import cfl_report, convective_cfl, largest_cfl
from . import turbulentModel
from .boundary import LAP

REF_T_WARNING = ("WARNING: Ref_T uses the default 288.15 K (air). Ref_T is the dimensional "
                 "reference temperature; it only affects the temperature curve of mu "
                 "(mu(T=1)=1/Re does not depend on it).")


@dataclass(frozen=True)
class Case:
    """Input of one run: parsed ``args``, the validated ``setup`` (``MultiSetup``) and,
    for a single-zone mesh, the library ``info`` (``MeshInfo``); multi-block gives None."""

    args: object
    info: object
    setup: object


# ---- Mesh selection and case preparation ----

def select_mesh(args):
    """Validate the CGNS mesh (one zone or several) and return ``MultiSetup``.

    Implementation is :func:`multiblock.enter`."""
    return multiblock.enter(args)


def prepare(args, selection) -> Case:
    """Turn the selected mesh into a runnable case.

    Only the validated topology and reference scale are stored; assembly happens
    at start. For a single-zone mesh the library ``info`` is built from the
    topology (:func:`multiblock.single_zone_info`) without computing metrics or
    re-reading the mesh.
    """
    zones = selection.topology.zones
    info = multiblock.single_zone_info(selection.topology) if len(zones) == 1 else None
    return Case(args=args, info=info, setup=selection)


def _set_initial_config(args):
    """把湍流初场的三个配置量交给 turbulentModel（None = 用模块缺省）。

    JSON 键 physics.sst_tu / physics.sst_nu_ratio / physics.sa_nu_ratio，
    命令行同名选项。缺省值由无量纲推导定（见 湍流模型无量纲化推导.md）：
    SST 用物理量给来流，k_inf = 1.5*Tu^2、omega_inf 按 mu_t/mu = R 反推。

    必须在初场装配（build_single / build_blocks）以前调用。
    """
    turbulentModel.set_initial_config(
        sst_tu=getattr(args, "sst_tu", None),
        sst_nu_ratio=getattr(args, "sst_nu_ratio", None),
        sa_nu_ratio=getattr(args, "sa_nu_ratio", None))


def _turbulence_for_cgns(args, built, order):
    """CGNS 网格的涡黏回调：返回**逐块**的列表，交给 ``compile_blocks``。

    ``BlockKernels`` 收单个回调或逐块列表（见它的 ``mu_t_fns``）；多块走列表，每块的
    壁面距离、度量、步长各按本块——BL/SST 的回调带几何，共用一份会把第 0 块的几何套到
    所有块上。单块运行也走这里，列表只有一个元素。
    """
    model = getattr(args, "turbulence", "laminar") or "laminar"
    if model in ("laminar", "dns"):
        return None, None
    if order is None:
        print(f"WARNING: turbulence={model} needs the viscous terms; they are off")
        return None, None
    # 逐块列表：``BlockKernels`` 现在收列表（每块的壁面距离、度量、步长各按本块）。
    return _mu_t_for_blocks(args, built, order), getattr(args, "prt", None)


def _block_device(block):
    """块设备上下文：装配期提前建的 jnp 常量落在块自己的设备上。

    单设备（``block.device`` 是 None）用空上下文，行为与以前完全一样。
    """
    device = getattr(block, "device", None)
    return nullcontext() if device is None else jax.default_device(device)


def _mu_t_for_blocks(args, built, order):
    """逐块的涡黏回调（存盘算 mu_t 用）：每块各造一份，几何按本块取。

    层流返回空列表。和 :func:`_turbulence_for_cgns` 的区别只在这里逐块：那个函数要交给
    ``compile_blocks``（只收一个），这个给存盘用，每块的壁面距离、度量、步长都对得上本块。
    """
    model = getattr(args, "turbulence", "laminar") or "laminar"
    if model in ("laminar", "dns") or order is None:
        return []
    prt = getattr(args, "prt", None)
    params = physical_params(args)
    out = []
    for block in built.blocks:
        # 回调在装配期就把滤波宽度、壁面距离等几何量算成 jnp 常量；放到块自己的设备上建，
        # 不让它们全部落在默认设备 0 上
        with _block_device(block):
            dxs, faces = block.dxs, block.faces
            if model == "bl":
                out.append(turbulentModel.bl_callback(
                    block.grid, params, faces=faces, dxs=dxs, metrics=block.metrics,
                    dif_bound=block.execution.band, order=order,
                    dif_axis_map=block.dif_axis_map,
                    coords=getattr(block, "coords", None)))
            elif model == "sa":
                out.append(turbulentModel.sa_mu_t_callback())
            elif model == "sst":
                out.append(turbulentModel.sst_mu_t_callback(
                    block.grid, params, faces=faces, dxs=dxs, metrics=block.metrics,
                    dif_bound=block.execution.band, order=order,
                    dif_axis_map=block.dif_axis_map,
                    coords=getattr(block, "coords", None)))
            else:
                out.append(turbulentModel.les_callback(
                    dxs, tuple(block.grid.shape[1:]), model=model, grid=block.grid,
                    params=params, faces=faces, metrics=block.metrics,
                    dif_bound=block.execution.band, order=order,
                    dif_axis_map=block.dif_axis_map,
                    coords=getattr(block, "coords", None)))
    return out


def _tur_rhs_for_cgns(args, built, order):
    # CGNS multi-block: one transport-RHS callback per block (geometry differs).
    model = getattr(args, "turbulence", "laminar") or "laminar"
    if model not in ("sa", "sst") or order is None:
        return None
    params = physical_params(args)
    out = []
    for block in built.blocks:
        with _block_device(block):
            common = dict(faces=block.faces, dxs=block.dxs, metrics=block.metrics,
                          dif_bound=block.execution.band,
                          dif_axis_map=block.dif_axis_map, order=order,
                          coords=getattr(block, "coords", None))
            if model == "sa":
                out.append(turbulentModel.sa_callback(block.grid, params, **common))
            elif model == "sst":
                out.append(turbulentModel.sst_callback(block.grid, params, **common))
    return out


def check_end_time(args):
    """end_time 和 dt 一样是运行必需的：有限、正。"""
    if args.end_time is None or not (np.isfinite(args.end_time) and args.end_time > 0.0):
        raise runtime_config.ConfigError(runtime_config.blame(
            getattr(args, "config_sources", None), "end_time",
            "end_time must be a positive finite number (time.end_time)"))


# ---- Library boundary function and source term ----

def _source_adapter(source, info):
    """把用户的 ``source(q, info)`` 包一层，交给块集；只有一块的网格收（:func:`_start_multi`）。

    用户的 ``source(q, info)`` 返回五个守恒变量的增量：形状必须和 ``q`` 相同，这里显式查——
    能广播的形状（比如 ``(5, 1, nj+8, 1)``）JAX 会不声不响地加上去。返回值归一到 ``q.dtype``：
    不让别的类型的数组把右端项提升精度，剖面在 FP32 算例里也按 FP32 加。形状不对在第一次
    取步、右端项预热时抛 ``ValueError``，外面套着 ``RuntimeExecutionError``。不是函数报
    ``SetupError``。
    """
    if not callable(source):
        raise SetupError(f"source must be a function source(q, info), got {source!r}")

    def adapted(q):
        got = jnp.asarray(source(q, info), dtype=q.dtype)
        if got.shape != q.shape:
            raise ValueError(
                f"source(q, info) must return the conservative increment with the shape of q "
                f"{tuple(q.shape)}, got {tuple(got.shape)}")
        return got

    return adapted


# ---- Startup ----

def _pair_single(stepper, name, digital=False):
    """two-float 模式的 ``step_once``：多拿一份 lo、多交回一份新的。

    整步 jit 的实参顺序是 ``stepper(cons, lo, dt)``（带数字滤波时 ``stepper(cons, lo, dt,
    inlet)``），见 :func:`kernels.whole_step`。
    """
    if digital:
        def step_once(q, c, dt, inlet):
            field, lo, new_inlet, cold = stepper(q[name], c[name], dt, inlet)
            return {name: field}, {name: lo}, new_inlet, cold
        return step_once

    def step_once(q, c, dt):
        field, lo = stepper(q[name], c[name], dt)
        return {name: field}, {name: lo}
    return step_once


def _pair_multi(kernels, *, prepared_input=False):
    """多块逐段调度那一边的 two-float 版 ``step_once``（:func:`kernels.solve_step` 的 lean 路径）。

    开了数字滤波（``kernels.digital`` 不是 ``None``）时多拿一个入口状态、多交回一份新的入口
    状态和温度标记，签名和单块的 ``_pair_single(..., digital=True)`` 一样。
    """
    if kernels.digital is not None:
        def step_once(q, c, dt, inlet):
            trace = multiblock.solve_step(
                kernels, q, dt, lean=True, lo=c, inlet=inlet,
                prepared_input=prepared_input)
            return trace.final, trace.lo, trace.inlet, trace.cold
        return step_once

    def step_once(q, c, dt):
        trace = multiblock.solve_step(
            kernels, q, dt, lean=True, lo=c, prepared_input=prepared_input)
        return trace.final, trace.lo
    return step_once


def check_output_intervals(args):
    """显示、存盘、快检的间隔必须是正数。内置网格的命令行在选网格以后、建算例以前查（``main.run``），
    库接口在启动时查；CGNS 网格在入口就查（:func:`multiblock.enter`）。"""
    for name in ("kstep_show", "kstep_save", "kstep_check"):
        default = 1 if name == "kstep_check" else 0
        value = getattr(args, name, default)
        if name == "kstep_check" and value is None:
            value = 1
        if value <= 0:
            raise runtime_config.ConfigError(runtime_config.blame(
                getattr(args, "config_sources", None), name,
                f"output interval {name} must be a positive number, got {getattr(args, name)}"))


def start(case: Case, *, boundary=None, source=None) -> StartedRun:
    """Prepare one run, from assembly to the point just before time stepping.

    ``boundary`` is the library boundary function and ``source`` the library source
    function (single-zone meshes only); the CLI passes neither. Assembly is
    :func:`_start_multi`, which returns a ``StartedRun`` sitting at the start point;
    from there on: restart, notes, CFL report, warm-up from the actual start and the
    final step number.
    """
    args = case.args
    started = _start_multi(args, case.setup, boundary, source)
    print(f"precision-plan={config.precision_plan()}")
    plan = slices.plan_for(args)          # 配了 collection 才有；块号和区间对着这一次的块核
    if plan is not None:
        slices.check(plan, started.blocks, getattr(args, "config_sources", None))
        started = replace(started, slices=plan)
    cons, t, step = started.cons, 0.0, 0
    lo_start = None
    migration = {}                           # 放行的迁移（身份或物性对不上、给了开关）：统计和补偿项要看它
    # 续算读回的湍流字段：mu_t 只读回、
    # 不回填——推进时每步由求解器自己算；这里把它挂到 StartedRun 上供下游取用。
    turbulence = {} if getattr(args, "restart", None) else None
    if getattr(args, "restart", None):            # 给了空字符串也算没给，从头算
        cons, t, step, messages, lo_start = io.restore_run(
            args, started.blocks, started.params, single=False,
            mesh=started.checkpoint_mesh, identity=started.mesh_identity, report=migration,
            turbulence=turbulence)
        started = replace(started, restart_turbulence=turbulence)
        # 续出来的起点是 NumPy 数组，留在主机上，不提前上传：多块逐段的 jit 不捐缓冲，传上去只是白占
        # 显存；单块第一次取步时才传上去，那份缓冲被整步的 jit 捐掉
        _print_restart(args, t, step, messages)
    migrated = bool(migration.get("identity") or migration.get("physics"))
    running = None                          # 时间平均：配了 statistics 才有
    statistics_plan = statistics.plan_for(args)
    if statistics_plan is not None:
        acc = statistics.Accumulator()
        if getattr(args, "restart", None) and not getattr(args, "resetmean", False):
            # 续算默认接着平均：累加状态从检查点读回来；time.resetmean 为 true 时不读，从零开始
            acc = statistics.restore(args.restart, started.blocks, acc,
                                     getattr(args, "config_sources", None))
            if acc.samples == 0:
                print("note: the restart checkpoint holds no time averages; the averages start anew")
            elif migrated:
                # 迁移以后接着平均是默认行为，但这是跨网格或跨物性的平均，明说一句
                print("note: the restart checkpoint was accepted although it does not match this "
                      "run; the time averages continue from it; give time.resetmean to start them "
                      "anew")
        running = statistics.Running(statistics_plan, acc)
        started = replace(started, statistics=running)
    elif getattr(args, "restart", None) and io.has_mean(args.restart):
        # 检查点里有时间平均、这次没配 statistics：这次写出的检查点不再带它。提示一句
        print("note: the restart checkpoint holds time averages but statistics is not configured; "
              "the checkpoints this run writes will not hold them")
    # 数字滤波的入口状态跟着步走：先校搬动不超一层，再定起点（续算读到
    # 就用，读不到从种子起步并提示）；状态挂到 started.inlet 上，推进循环拿着它走。
    if started.digital is not None:
        digital = started.digital
        sources = getattr(args, "config_sources", None)
        gap = np.asarray(digital.plan.gap)                   # (3, nj, nk) 逐点的鬼胞间距
        shift = getattr(args, "digitalfilter_u0", 1.0) * args.dt / 2 / gap
        worst = float(shift.max())
        if worst > 1.0:
            layer, j, k = (int(v) for v in np.unravel_index(int(shift.argmax()), gap.shape))
            raise runtime_config.ConfigError(runtime_config.blame(
                sources, "digitalfilter_u0",
                f"the inlet history moves u0*dt/2 up to {worst:.6g} of the local ghost-cell "
                f"spacing per half step (at ghost layer {layer}, row {j}, column {k}, where "
                f"the spacing is {gap[layer, j, k]:.6g}); the history moves at most one layer "
                "per step, reduce time.dt or digitalfilter.u0", case=args.case))
        digital_block = next((block for block in started.blocks
                              if block.execution.digital is not None), None)
        with _block_device(digital_block):
            if getattr(args, "restart", None):
                try:
                    arrays, info = io.load_df(args.restart)
                except io.CheckpointError as exc:
                    raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
                if arrays is not None:
                    inlet = digitalfilter.restore(arrays, info, digital)
                    if info.get("seed") != args.digitalfilter_seed:
                        # 随机流由检查点里的 key 接着走，这次的 seed 只管新起步
                        print("note: the inlet continues the random stream saved in the restart "
                              "checkpoint; digitalfilter.seed only applies when the inlet starts "
                              "anew")
                else:
                    inlet = digitalfilter.initial_state(digital, args.digitalfilter_seed)
                    print("note: the restart checkpoint holds no digital-filter inlet state; "
                          "the inlet starts anew from the seed")
            else:
                inlet = digitalfilter.initial_state(digital, args.digitalfilter_seed)
        if digital_block is not None and digital_block.device is not None:
            inlet = jax.tree_util.tree_map(
                lambda value: jax.device_put(value, digital_block.device), inlet)
        started = replace(started, inlet=inlet)
        if digital.stream is not None:
            # 初场扰动：stream 只在从头算而且 initial > 0 的这条路径上
            # 不是 None，续算和 initial=0（缺省）都不到这里；"profile" 模式根本没有 digital。
            # 叠在算例原有的初场上，只动内区；在报告 CFL 和预热以前。
            [blk] = started.blocks
            cons = {**cons, blk.name: digitalfilter.initial_fluctuation(
                digital, cons[blk.name], args.digitalfilter_seed,
                getattr(args, "digitalfilter_initial", 0.0),
                where=f"block {blk.name}", case=args.case)}
            started = replace(started, cons=cons)
    # DPLUR 的历史 U^{n-1}：从头算从零起、首步 BDF1；续算从检查点 _hist 恢复、接着 BDF2。
    if started.dplur:
        hist = None
        dplur_first = 1
        if getattr(args, "restart", None):
            try:
                hist_arrays = io.load_hist(args.restart)
            except io.CheckpointError as exc:
                raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
            if hist_arrays is not None and migrated:
                print("note: the mesh or physics changed since the restart checkpoint was written; "
                      "its DPLUR history (U^{n-1}) is dropped and the first step uses BDF1")
                hist_arrays = None
            elif hist_arrays is None:
                print("note: the restart checkpoint holds no DPLUR history (U^{n-1}); "
                      "the first step after the restart uses BDF1")
            if hist_arrays is not None:
                if len(hist_arrays) != len(started.blocks):
                    raise SetupError(
                        "cannot restart from the checkpoint: it holds the DPLUR history of "
                        f"{len(hist_arrays)} block(s), this run has {len(started.blocks)}")
                for block, array in zip(started.blocks, hist_arrays):
                    shape = (block.grid.nvars, block.grid.nk, block.grid.nj, block.grid.ni)
                    if tuple(np.shape(array)) != shape:
                        raise SetupError(
                            "cannot restart from the checkpoint: the DPLUR history of block "
                            f"{block.name} has shape {tuple(np.shape(array))}, this run's "
                            f"interior is {shape}")
                hist = {block.name: multiblock._put_state(
                    np.asarray(array, dtype=np.float32), block.device)
                    for block, array in zip(started.blocks, hist_arrays)}
                dplur_first = 0
        if hist is None:
            hist = {block.name: multiblock._put_state(
                np.zeros((block.grid.nvars, block.grid.nk, block.grid.nj, block.grid.ni),
                         dtype=np.float32),
                block.device) for block in started.blocks}
        started = replace(started, hist=hist, dplur_first=dplur_first)
    paired = config.mode() == config.MODE_TWO_FLOAT
    # 状态一律按 FP32 存（两种模式都是）；two-float 另带一份 lo（pair 的低位）
    cons = {block.name: multiblock._put_state(cons[block.name], block.device)
            for block in started.blocks}
    # block.cons0 只在续算时当重建底版用；推进一开始就会被整步 jit 捐掉（单块）或被
    # 新状态换掉（多块），这里转成主机副本，设备上不再留一份重复的初场。
    started = replace(started, blocks=tuple(
        replace(block, cons0=np.asarray(block.cons0)) for block in started.blocks))
    lo = None
    if paired:
        lo = {name: jnp.zeros_like(q) for name, q in cons.items()}
        if lo_start is not None:
            if migrated and (migration["identity"]
                             or {"gamma", "Ama"} & set(migration["physics"])):
                print("note: the mesh or Cv changed since the restart checkpoint was written; its "
                      "pair low part is dropped and starts at zero")
            else:
                lo = {block.name: multiblock._put_state(lo_start[block.name], block.device)
                      for block in started.blocks}
        elif getattr(args, "restart", None) and not io.has_lo(args.restart):
            print("note: the restart checkpoint holds no pair low part; it starts at zero")
        started = replace(started, lo=lo)
    elif getattr(args, "restart", None):
        if io.has_lo(args.restart):
            print("note: the restart checkpoint holds a pair low part; this run does not "
                  "use it, it is dropped")
    # 起点的状态必须合法：初场和续算重建出来的都在这里查，坏状态不预热、不推进。
    # 先转成目标精度、再查实际交给求解器的那一份内区，然后才报 CFL、预热、推进：FP64 下合法、转成
    # FP32 后内能归零的状态要在这里拦住。守恒量这一遍在显卡上按实际推进的精度核
    # 通量分裂的热力学（src/ana.py 的 invalid_point）：和存盘前复查的是同一个判据。
    for block in started.blocks:
        # 只查前 5 个 Euler 分量：带输运方程的模型（SA 第 6 行、SST 第 6/7 行）
        # 多了几行，而 split_thermo 按 5 分量解包，传整块会报
        # "too many values to unpack (expected 5)"。
        state = cons[block.name][block.grid.inner()]
        bad = invalid_point(state[:5], conservative=True,
                            gamma=started.params.gamma,
                            device=getattr(block, "device", None))
        if bad is not None:
            raise SetupError(
                f"initialization failed: the state of block {block.name} is invalid {bad}; "
                f"rho and the internal energy must be finite and positive")
    _report_cfl(cons, started.blocks, started.params, args.dt)
    compile_started = time.time()
    _warm_up(started.step_once, cons, args.dt, args, t, started.where, inlet=started.inlet,
             lo=lo, blocks=started.blocks, aot=started.aot_compile,
             hist=started.hist if started.dplur else None,
             first=started.dplur_first)
    # 所有编译都在预热那一步完成（见 _warm_up）：它花的时间就是编译耗时，打出来
    print(f"compile-time={time.time() - compile_started:.2f}s")
    return replace(started, cons=cons, t=t, step=step, lo=lo,
                   total_steps=step + io.steps_to_end(t, args.end_time, args.dt))


def run(case: Case, *, boundary=None, source=None) -> None:
    """从头算到尾。命令行和测试用；库接口要拿流场，走 :func:`start` 和 :func:`advance`。"""
    for _ in advance(start(case, boundary=boundary, source=source)):
        pass


def _print_restart(args, t, step, messages):
    print(f"restart: file={args.restart} step={step} t={t}")
    for message in messages:
        print(f"note: {message}")
    if getattr(args, "specificboundary", None):
        print("note: with a special boundary script attached, the restarted run is not "
              "guaranteed to agree within tolerance with an uninterrupted run")


def _report_cfl(cons, blocks, params, dt):
    """报告起点的对流 CFL 数。续算以后才算；只报告，不改步长。算的是初场或检查点内区的状态（入口
    剖面和壁面点在首个右端项里才写）。只有一块时直接用那唯一的一项（没求解的方向是 NaN，输出里
    是短横线）；多块每个方向先在各块里取最大，再跨块取最大。"""
    parts = [convective_cfl(cons[block.name], block.grid, params, block.metrics, block.dxs,
                            dt, block.axes)
             for block in blocks]
    print(cfl_report(parts[0] if len(blocks) == 1 else largest_cfl(parts)))


def _device_line(blocks=()) -> str:
    """启动信息的第一行：计算设备的型号。"""
    used = [block.device for block in blocks if getattr(block, "device", None) is not None]
    device = used[0] if used else jax.local_devices()[0]
    return f"device={device.device_kind}"


def _scheme_text(args) -> str:
    """启动信息里格式那一项的开头；混合格式带上实际生效的两个阈值。

    阈值和编译入口用同一份回退（``getattr(args, "theta", HYBRID_THETAS)``）：显式解析器
    不带这个缺省，args 没有这个属性时这里不能直接读。
    """
    text = f"scheme={args.scheme}"
    if args.scheme == HYBRID_SCHEME:
        theta = getattr(args, "theta", HYBRID_THETAS)
        text += f" theta={theta[0]:g}/{theta[1]:g}"
    return text


def _check_dplur_args(args, built, kernels):
    """time.scheme=dplur 的适用范围检查（命令行与库接口共用）。"""
    sources = getattr(args, "config_sources", None)

    def stop(name, text):
        raise SetupError(runtime_config.blame(sources, name, text))

    if getattr(args, "specificboundary", None) or getattr(kernels, "has_callback", False):
        stop("specificboundary",
             "time.scheme=dplur does not support boundary callbacks or special boundary "
             "scripts yet")
    if config.mode() == config.MODE_TWO_FLOAT:
        stop("precision_plan",
             "time.scheme=dplur keeps a single FP32 state; numerics.precision_plan="
             "\"two-float\" is not supported")
    for name, minimum in (("m_max", 1), ("p_max", 1)):
        value = getattr(args, name, None)
        if value is None or value < minimum:
            stop(name, f"time.{name} must be at least {minimum}, got {value!r}")
    eps = getattr(args, "eps", None)
    if eps is None or not (eps > 0.0):
        stop("eps", f"time.eps must be a positive number, got {eps!r}")


def _warm_up(step_once, cons, dt, args, t, where, inlet=None, lo=None, blocks=None, aot=None,
             hist=None, first=0):
    """进循环以前完成编译，编译出的错和第一步跑出来的错分得开。

    单块（``aot`` 给了）：整步 jit 用 ``lower().compile()`` 只编译、不执行，起点状态
    原样不动、不复制。原先靠“各拷一份再空走一步”预热，那份副本在 10.14M 单块上多占
    约 730 MiB 峰值（预热时的拷贝 + 整步 jit 的临时量同时在场）；AOT 不占这份副本。
    多块：逐段调度不捐输入缓冲，直接把真实状态传进去空走一步即可，同样不复制。
    数字滤波的入口状态原样传进 ``step_once``（不捐），返回的新状态丢掉。
    ``blocks is None`` 是旧调用口径（库/测试），照旧各拷一份。"""
    def copy(value, block):
        device = None if block is None else getattr(block, "device", None)
        if device is not None:
            if isinstance(value, np.ndarray):
                return jax.device_put(np.array(value, copy=True), device)
            with jax.default_device(device):
                return jax.device_put(jnp.array(value, copy=True), device)
        return jnp.array(value, copy=True)

    try:
        if aot is not None:
            aot(cons, lo, dt, inlet)
            return
        if blocks is None:
            fresh = {name: jnp.array(q) for name, q in cons.items()}
        else:
            fresh = {block.name: cons[block.name] for block in blocks}
        if hist is not None:
            if blocks is None:
                fresh_hist = {name: jnp.array(q) for name, q in hist.items()}
            else:
                fresh_hist = {block.name: hist[block.name] for block in blocks}
            if inlet is None:
                step_once(fresh, fresh_hist, dt, first)
            else:
                step_once(fresh, fresh_hist, dt, first, inlet)
            return
        if lo is None:
            if inlet is None:
                step_once(fresh, dt)
            else:
                step_once(fresh, dt, inlet)
        else:
            if blocks is None:
                fresh_lo = {name: jnp.array(c) for name, c in lo.items()}
            else:
                fresh_lo = {block.name: lo[block.name] for block in blocks}
            if inlet is None:
                step_once(fresh, fresh_lo, dt)
            else:
                step_once(fresh, fresh_lo, dt, inlet)
    except Exception as exc:
        raise RuntimeExecutionError(
            "runtime error (RHS warm-up): "
            f"case={args.case} step=0 t={t} dt={dt} {where} "
            f"original exception={type(exc).__name__}: {exc}") from exc


def _report_geometry_range(built):
    """打印各块几何量的量程比；超过 1e4 时警告该算例可能需要 geometry_fp64=true。"""
    import numpy as np
    from . import config
    keys = ("Ajac", "Akx", "Aky", "Akz", "Aix", "Aiy", "Aiz", "Asx", "Asy", "Asz")
    worst = 0.0
    worst_key = ""
    for block in built.blocks:
        metrics = getattr(block, "metrics", None)
        if not metrics:
            continue
        for key in keys:
            value = np.abs(np.asarray(metrics[key], dtype=np.float64))
            positive = value[value > 0]
            if positive.size == 0:
                continue
            ratio = float(positive.max() / positive.min())
            if ratio > worst:
                worst, worst_key = ratio, key
    if worst > 0:
        print(f"geometry-range: max ratio {worst:.3g} ({worst_key}) "
              f"geometry_fp64={config.geometry_fp64()}")
        if worst > 1e4 and not config.geometry_fp64():
            print(f"WARNING: geometry range ratio {worst:.3g} exceeds 1e4; this mesh may need "
                  "numerics.geometry_fp64=true")


def _start_multi(args, setup, boundary, source=None) -> StartedRun:
    """CGNS 网格的装配：装配各块、挂回调、编译、启动信息。精度在这里设置（建任何 JAX 数组以前）；放行
    校验和拓扑校验（:func:`multiblock.enter`）在它之前，不受精度开关影响。``boundary`` 是库的边界
    函数（每块一次，只许改本块物理面的窗口，见 :func:`blocks.attach_boundaries`），``source``
    是库的源项函数（只有一块的网格收），命令行都不传。

    只有一块时不读网格旁边的旁记：按自己的尺寸当整块，检查点的清单里没有位置；块集照旧走整步
    jit、捐出缓冲（:func:`kernels.whole_step`）。交回的 ``StartedRun`` 停在起点上：续算、报
    CFL、预热和终点的步号由 :func:`start` 统一做。
    """
    one_block = len(setup.topology.zones) == 1
    if source is not None and not one_block:    # 多块不收源项：装配、加载脚本以前就拒
        raise SetupError("source= is only supported on a mesh with one block (a built-in "
                         "mesh or a CGNS file with one zone)")
    init.configure_runtime(args)
    try:
        # 守恒量个数由湍流模型定（层流 5，SA 6，SST 7）；多块 CGNS 的装配读这个开关。
        # **必须在 build_blocks 以前设好**：build_blocks 里按它给每块建 Grid（nvars 和
        # turbulence），设晚了每块都是 5 行，SA/SST 的运输行全丢。
        multiblock.set_turbulence_model(getattr(args, "turbulence", "laminar"))
        # 湍流初场（physics.sst_tu / sst_nu_ratio / sa_nu_ratio）：同样必须在
        # build_blocks 以前设好，_pad_block_transport 在那里读它。
        _set_initial_config(args)
        whole = None if one_block else multiblock._global_sizes(args.mesh)
        built = multiblock.build_blocks(setup.topology, args, whole)
        _report_geometry_range(built)
        script = getattr(args, "specificboundary", None)
        if script and boundary is not None:
            raise SetupError("the special boundary script in the config and the library boundary "
                             "function cannot be used together: remove specificboundary, or do "
                             "not pass boundary")
        if boundary is not None and not callable(boundary):
            raise SetupError(f"boundary must be a function boundary(q, info), got {boundary!r}")
        if script:
            built = multiblock.attach_script_boundaries(built, setup.topology, args)
        elif boundary is not None:
            built = multiblock.attach_boundaries(built, setup.topology, boundary)
        if source is not None:
            built = multiblock.attach_source(
                built, _source_adapter(source, multiblock.single_zone_info(setup.topology)))
        # external_flow 不强制粘性，生效的粘性就是 args.viscous；导数的阶数与内置网格同一张表
        vis_order = multiblock.CD_ORDER[args.vis_order] if args.viscous else None
        mu_t_fn, prt = _turbulence_for_cgns(args, built, vis_order)
        tur_rhs = _tur_rhs_for_cgns(args, built, vis_order)
        kernels = multiblock.compile_blocks(built, setup.flux_scale, vis_order, args.scheme,
                                             getattr(args, "theta", HYBRID_THETAS),
                                             mu_t_fn=mu_t_fn, prt=prt, tur_rhs=tur_rhs)
        dplur = None
        if getattr(args, "time_scheme", "rk3") == "dplur":
            _check_dplur_args(args, built, kernels)
            dplur = multiblock.DplurKernels(
                built, kernels,
                variant=getattr(args, "implicit_variant", runtime_config.DEFAULT_IMPLICIT_VARIANT),
                residual=getattr(args, "implicit_residual", "bdf2"),
                m_max=getattr(args, "m_max", 4),
                p_max=getattr(args, "p_max", 20),
                eps=getattr(args, "eps", 1e-5))
    except mesh.CgnsError as exc:       # 交换表建完后的自检
        raise SetupError(f"the CGNS mesh failed validation: {exc}") from exc
    except runtime_config.ConfigError:
        raise                                # 入口剖面的问题：照配置错误报
    except SetupError:
        raise                                # 特殊边界脚本加载、入口校验的错：原样报
    except Exception as exc:
        raise SetupError(f"CGNS mesh assembly failed: {exc}") from exc
    params = physical_params(args)
    prefix = getattr(args, "out_prefix", None) or args.case
    listing = multiblock._block_list(built.blocks,
                                     None if one_block else multiblock._sidecar(args.mesh))
    # 启动信息一项或一组一行，第一行是计算设备的型号
    lines = [
        _device_line(built.blocks),
        f"case={args.case} blocks={len(built.blocks)}",
        f"{_scheme_text(args)} viscous={vis_order is not None} precision={config.precision_name()}",
        f"flux_scale={tuple(setup.flux_scale)}"]
    if dplur is not None:
        lines.append(f"time-scheme=dplur variant={dplur.variant} residual={dplur.residual} "
                     f"m_max={dplur.m_max} p_max={dplur.p_max} eps={dplur.eps:g}")
    info = getattr(built, "parallel_info", None) or {}
    if any(block.device is not None for block in built.blocks):
        visible = jax.local_devices()
        lines.append("device-map=" + ", ".join(
            f"{block.name}->{block.device.platform}:{block.device.id}"
            for block in built.blocks))
        totals = info.get("totals") or {}
        total = sum(totals.values())
        if total:
            lines.append("device-load=" + ", ".join(
                f"{visible[index].platform}:{visible[index].id}={100.0 * load / total:.1f}%"
                for index, load in sorted(totals.items())))
        lines.append(
            f"parallel=assign={info.get('mode')} gpus={list(info.get('usable', []))} "
            f"cut-interfaces={info.get('cut_interfaces', 0)} "
            f"cut-points={info.get('cut_points', 0)}")
    if vis_order is not None:
        lines.append(f"vis-order={args.vis_order} Re={params.Re} Ama={params.Ama} "
                     f"Ref_T={params.Ref_T} Pr={params.Pr}")
    lines += [f"dt-mode=fixed({args.dt}) out-prefix={prefix}",
              f"config={runtime_config.config_origin(args)}"]
    print("\n".join(lines))
    if kernels.digital is not None:
        # 数字滤波的运行多打一行：半宽按截断误差自适应，启动时打出来
        print(f"digital-filter: half={kernels.digital.plan.half} u0={kernels.digital.plan.u0} "
              f"temperature={kernels.digital.temperature} seed={args.digitalfilter_seed} "
              f"initial={getattr(args, 'digitalfilter_initial', 0.0)} "
              f"target={args.digitalfilter_target}")
    if vis_order is not None and args.ref_t is None:
        print(REF_T_WARNING)

    prepared_step_once = None
    aot_compile = None
    if dplur is not None:
        # DPLUR 隐式推进：单块整步 jit，多块宿主逐段调度；状态单 FP32，没有 two-float 低位
        digital = kernels.digital is not None
        if one_block:
            [block] = built.blocks
            stepper = multiblock.whole_step_dplur(dplur)
            cons0 = {block.name: block.cons0}

            if digital:
                # 数字滤波：整步 jit 多拿入口状态、多交回 (inlet_end, cold)
                def step_once(q, hist, dt, first, inlet):
                    field, hist_new, converged, iters, inlet_new, cold = stepper(
                        q[block.name], hist[block.name], dt, first, inlet)
                    return ({block.name: field}, {block.name: hist_new},
                            converged, iters, inlet_new, cold)
            else:
                def step_once(q, hist, dt, first):
                    field, hist_new, converged, iters = stepper(
                        q[block.name], hist[block.name], dt, first)
                    return {block.name: field}, {block.name: hist_new}, converged, iters

            def aot_compile(cons, lo, dt, inlet):
                shape = lambda v: jax.ShapeDtypeStruct(v.shape, v.dtype)
                hist0 = jax.ShapeDtypeStruct(
                    (block.grid.nvars, block.grid.nk, block.grid.nj, block.grid.ni), jnp.float32)
                args = [shape(cons[block.name]), hist0, dt, 1]
                if digital:
                    args.append(jax.tree_util.tree_map(
                        lambda v: shape(v) if hasattr(v, "shape") else v, inlet))
                stepper.lower(*args).compile()
        else:
            cons0 = {block.name: block.cons0 for block in built.blocks}

            if digital:
                def step_once(q, hist, dt, first, inlet):
                    return multiblock.dplur_step(dplur, q, hist, dt, first, inlet)
            else:
                def step_once(q, hist, dt, first):
                    return multiblock.dplur_step(dplur, q, hist, dt, first)
    elif one_block:
        [block] = built.blocks
        stepper = multiblock.whole_step(kernels)
        # 起点直接用装配里的 cons0：整步 jit 会捐掉它，block.cons0 随后在 start() 里
        # 转成主机副本（只为续算保留），设备上不再留第二份初场。
        cons0 = {block.name: block.cons0}
        if config.mode() == config.MODE_TWO_FLOAT:
            step_once = _pair_single(stepper, block.name,
                                            digital=block.execution.digital is not None)
        elif block.execution.digital is None:
            step_once = lambda q, dt: {block.name: stepper(q[block.name], dt)}  # noqa: E731
        else:
            # 数字滤波：整步的 jit 多拿一个入口的状态，返回 (场, 新状态, 各行的最小温度)
            def step_once(q, dt, inlet):
                field, new_inlet, cold = stepper(q[block.name], dt, inlet)
                return {block.name: field}, new_inlet, cold
        # 预热只编译、不执行：整步 jit 会捐掉输入缓冲，原先靠“拷一份起点再空走一步”预热，
        # 那份副本在 10.14M 单块上让峰值多出约 730 MiB。AOT 编译不复制状态、不产生临时量。
        def aot_compile(cons, lo, dt, inlet):
            shape = lambda v: jax.ShapeDtypeStruct(v.shape, v.dtype)
            shapes = [shape(cons[block.name])]
            if config.mode() == config.MODE_TWO_FLOAT:
                shapes.append(shape(lo[block.name]))
            shapes.append(dt)
            if inlet is not None:
                shapes.append(jax.tree_util.tree_map(
                    lambda v: shape(v) if hasattr(v, "shape") else v, inlet))
            stepper.lower(*shapes).compile()
    else:
        cons0 = {block.name: block.cons0 for block in built.blocks}
        if config.mode() == config.MODE_TWO_FLOAT:
            step_once = _pair_multi(kernels)
            if not kernels.has_callback:
                prepared_step_once = _pair_multi(kernels, prepared_input=True)
        elif kernels.digital is not None:
            def step_once(q, dt, inlet):
                trace = multiblock.solve_step(kernels, q, dt, lean=True, inlet=inlet)
                return trace.final, trace.inlet, trace.cold
            if not kernels.has_callback:
                def prepared_step_once(q, dt, inlet):
                    trace = multiblock.solve_step(
                        kernels, q, dt, lean=True, inlet=inlet, prepared_input=True)
                    return trace.final, trace.inlet, trace.cold
        else:
            step_once = lambda q, dt: multiblock.solve_step(kernels, q, dt, lean=True).final  # noqa: E731
            if not kernels.has_callback:
                prepared_step_once = lambda q, dt: multiblock.solve_step(  # noqa: E731
                    kernels, q, dt, lean=True, prepared_input=True).final
    return StartedRun(
        args=args, blocks=built.blocks, params=params,
        cons=cons0, t=0.0, step=0, total_steps=0,
        prefix=prefix, step_once=step_once,
        prepared_step_once=prepared_step_once,
        diagnose_template="{name}: ",
        checkpoint_mesh={"format": "cgns", "file": args.mesh},
        checkpoint_listing=listing, checkpoint_ni=None,
        mesh_identity=io.mesh_identity(setup.topology.zones),
        effective_viscous=bool(args.viscous), where=f"blocks={len(built.blocks)}",
        digital=kernels.digital, mu_t_fn=kernels.mu_t_fns,
        effective_vis_order=vis_order or 6, aot_compile=aot_compile,
        dplur=dplur is not None)
