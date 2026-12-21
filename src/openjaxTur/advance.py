"""推进循环：单块和多块共用的一份。

判停、步长截短、计时、显示和存盘的节奏、运行期错误的包装、``done`` 行都在这里。每步还会快检内区物性（有限、rho>0、T>0）：出现非法值立即停算，把该步写成 ``<前缀>-bad-istep-XXXXXXXX.npz`` 再报错。
开了 ``output.rolling_plt`` 时，每个保存步存完 npz 顺手写一张 ``<前缀>-field.plt``（:mod:`tecplot`）；
配了 ``collection`` 时，到了取片的步每一种切片各写一个 npz（:mod:`slices`）。
``started`` 是启动函数的返回值，带着本次的 ``args``、有序的 ``blocks``、``params``、起点
``cons``（{块名: 数组}）、``t``、``step``、``total_steps``、``prefix``、``step_once(cons, dt)``
和检查点布局。单块的 ``step_once`` 在里面把数组拆开交给整步 jit，多块直接走
``solve_step``；这里只看见同一份块状态。``time.scheme=dplur`` 时 ``step_once(cons, hist, dt,
first)`` 多拿一份上一物理步内区守恒量 ``hist`` 和首步 BDF1 标志 ``first``，交回
``(cons, hist, converged, iters)``，收敛失败抛 ``RuntimeExecutionError``。

每算完一步交出 ``(step, t, cons)``：先更新时钟，再输出，再交场。命令行和库接口（``oj.run``、
``oj.steps``）走的都是这个循环。``cons`` 带鬼胞，到下一步开始以前有效：整步的 jit 可能把输入的
缓冲捐出去了。要留住这一步的流场，先拷走或者换成原始变量（库接口的 ``steps`` 就是这么做的）。
"""

from dataclasses import dataclass
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import config, digitalfilter, io, slices, statistics, tecplot, turbulentModel
from .ana import diagnostic_line, invalid_point
from .errors import RuntimeExecutionError
from .mesh import COORD_KEYS


@dataclass(frozen=True)
class StartedRun:
    """一次运行在推进以前所需的东西，由启动函数装配。

    ``blocks`` 按输出和交换的顺序排；``cons`` 的键是块名。``diagnose_template`` 是每块诊断行的
    前缀，单块为空，多块为 ``"{name}: "``。检查点布局三项 ``checkpoint_mesh``、
    ``checkpoint_listing``、``checkpoint_ni`` 决定 ``_meta`` 和 ``_blocks`` 的写法；单块也写一块的
    清单，旧检查点由读入口兼容。``mesh_identity`` 写进 ``_meta``，续算时拿来核网格的坐标和连接。
    """

    args: Any
    blocks: tuple
    params: Any
    cons: dict
    t: float
    step: int
    total_steps: int
    prefix: str
    step_once: Any
    diagnose_template: str
    checkpoint_mesh: dict
    checkpoint_listing: dict
    checkpoint_ni: int | None
    mesh_identity: object              # 网格身份（io.mesh_identity 的结果）；内置网格是 None
    effective_viscous: bool
    where: str
    slices: object = None              # 取片的计划（src/slices.py 的 Plan）；没配 collection 是 None
    statistics: object = None          # 采样计划和累加器（src/statistics.py 的 Running）；没配 statistics 是 None
    digital: object = None             # 数字滤波入口的 Inlet；没开是 None
    inlet: object = None               # 入口在 tₙ 的 State；由 start 填（initial_state 或 restore）
    lo: dict = None                    # two-float 模式的 pair 低位 {块名: 数组}；别的模式是 None
    hist: dict = None                  # DPLUR 的上一物理步内区守恒量 U^{n-1} {块名: 数组}；别的模式是 None
    dplur: bool = False                # time.scheme=dplur（隐式 DPLUR 推进）
    dplur_first: int = 1               # DPLUR 下一步是否走首步 BDF1（1 是、0 否）
    mu_t_fn: object = None             # 湍流涡黏回调（存盘时算 mu_t 用）；层流是 None
    effective_vis_order: int = 6       # 粘性导数的阶数（存盘时算 mu_t 用）
    restart_turbulence: dict = None    # 续算读回的湍流字段：mu_t/transport/model/recorded
    prepared_step_once: Any = None     # 多块第 2 步起省掉首阶段冗余跨卡交换的步进函数
    aot_compile: Any = None            # 单块：只编译整步 jit、不执行的预热函数（不复制状态）


def temperature_violation(count, first_flat, nj, nk):
    """数字滤波入口每步的温度检查。``count`` 是中点和终点两份入口面
    ``(2, nj, nk)`` 上温度非法（不大于 0 或不是有限数）的点的个数，``first_flat`` 是第一个
    非法点在这两份里展平的位置。``count > 0`` 时返回 ``(阶段号, 行号)``，没有非法点返回
    ``None``。"""
    if int(count) == 0:
        return None
    stage, rest = divmod(int(first_flat), nj * nk)
    return stage, rest // nk


def _valid_check(block, paired, cv=None):
    """一块的状态快检 jit：内区物性有限、rho > 0、T > 0，归约成一个布尔标量。

    每块按自己的网格形状编一次，每步只调度一次；原来那十来个逐元素 op 在宿主端逐个
    急切分发（多卡时每块在各自设备上跑）。two-float 时把高位与低位相加（lo 非 None）；
    T 的算法同 boundary.primitive。给出 ``cv`` 时直接闭包为常量，避免每步传主机标量。
    """
    inner = block.grid.inner()

    def compute(q, low, cv_val):
        data = q[inner]
        if low is not None:
            data = data + low[inner]
        rho = data[0]
        rho_safe = jnp.where(rho > 0.0, rho, 1.0)
        u = data[1] / rho_safe
        v = data[2] / rho_safe
        w = data[3] / rho_safe
        temp = ((data[4] - 0.5 * rho_safe * (u * u + v * v + w * w))
                / (rho_safe * cv_val))
        return (jnp.isfinite(data).all()
                & (rho > 0.0).all()
                & jnp.isfinite(temp).all()
                & (temp > 0.0).all())

    if cv is not None:
        fixed_cv = float(cv)
        if paired:
            return jax.jit(lambda q, low: compute(q, low, fixed_cv))
        return jax.jit(lambda q: compute(q, None, fixed_cv))
    if paired:
        return jax.jit(lambda q, low, cv_val: compute(q, low, cv_val))
    return jax.jit(lambda q, cv_val: compute(q, None, cv_val))


@jax.jit
def _reduce_flags(flags):
    return jnp.all(jnp.stack(flags))


@jax.jit
def _reduce_flags_with_cold(cold_count, flags):
    return (cold_count == 0) & jnp.all(jnp.stack(flags))


@jax.jit
def _sum_cold(counts):
    return jnp.sum(jnp.stack(counts))


def _collect_valid_flags(cons, lo, blocks, checks, target, cv=None):
    """按块执行快检并把布尔标量汇到 ``target`` 设备上。"""
    flags = []
    for index, block in enumerate(blocks):
        if lo is None:
            good = checks[index](cons[block.name]) if cv is None else checks[index](cons[block.name], cv)
        else:
            good = (checks[index](cons[block.name], lo[block.name]) if cv is None
                    else checks[index](cons[block.name], lo[block.name], cv))
        if target is not None:
            device = getattr(block, "device", None)
            if device is None or (device.platform, device.id) != (target.platform, target.id):
                good = jax.device_put(good, target)
        flags.append(good)
    return tuple(flags)


def _state_valid(cons, lo, blocks, params, checks, *, closed_cv=False):
    """每步快检各块内区：状态全部有限、rho > 0、T > 0。全部合法返回 True。

    ``checks`` 是 :func:`_valid_check` 编好的逐块快检（``advance.run`` 建一次）。
    各块的布尔标量汇到同一张卡相与，整步只取回主机一次（多卡时不同设备上的布尔量
    不能直接相与）；只查物性是否还可推进，不替代存盘步的完整检查。
    """
    if not blocks:
        return True
    target = next((device for device in (getattr(block, "device", None) for block in blocks)
                   if device is not None), None)
    flags = _collect_valid_flags(cons, lo, blocks, checks, target,
                                 cv=None if closed_cv else params.Cv)
    return bool(flags[0] if len(flags) == 1 else _reduce_flags(flags))


def _save_bad_state(started, cons, lo, t, step, dt, hist=None):
    """把非法状态这一步按检查点格式写成调试 npz，返回 (路径, 首个坏点文字)。

    文件名 ``<out_dir>/<prefix>-bad-istep-XXXXXXXX.npz``，不占正常检查点名、
    不会被续算入口当成最新检查点。写全部块的原始量、two-float 的 ``_loN``、
    湍流涡黏 ``_mu_tN`` 和 ``_meta``；附加字段算不出来时记进 meta，不拦写盘。
    """
    args, blocks, params = started.args, started.blocks, started.params
    path = f"{args.out_dir}/{started.prefix}-bad-istep-{step:08d}.npz"
    turbulence_model = (getattr(args, "turbulence", "laminar") or "laminar")
    fields = {}
    extra = {}
    detail = ""
    for index, block in enumerate(blocks):
        inner = block.grid.inner()
        if lo is not None:
            hi, low = io.primitive_pair(cons[block.name][inner], params,
                                        low=lo[block.name][inner])
            field = np.array(hi)
            extra[f"_lo{index}"] = np.array(low)
        else:
            field = np.array(io.primitive_array(cons[block.name][inner], params))
        fields[f"b{index}"] = field
        if hist is not None:
            extra[f"_hist{index}"] = np.asarray(hist[block.name], dtype=np.float32)
        if not detail:
            bad = invalid_point(field, wide=False)
            if bad is not None:
                detail = f"block {block.name} {bad}"
    meta = io.checkpoint_meta(
        args, params, t, step, dt, viscous=started.effective_viscous,
        mesh=started.checkpoint_mesh, ni=started.checkpoint_ni,
        identity=started.mesh_identity,
        turbulence=io.turbulence_meta(turbulence_model))
    meta["stop_reason"] = "invalid state: non-finite or non-positive rho/T"
    if turbulence_model:
        callbacks = started.mu_t_fn
        if isinstance(callbacks, (list, tuple)):
            callbacks = list(callbacks)
        else:
            callbacks = [callbacks] * len(blocks)
        try:
            for index, block in enumerate(blocks):
                extra.update(turbulentModel.checkpoint_fields(
                    index, turbulence_model, cons[block.name], block, params,
                    mu_t_fn=callbacks[index], order=started.effective_vis_order))
        except Exception as exc:
            meta["turbulence_error"] = f"{type(exc).__name__}: {exc}"
    try:
        io.save_checkpoint(path, fields, meta, blocks=started.checkpoint_listing,
                           extra=extra or None, atomic=True)
    except Exception as exc:
        raise RuntimeExecutionError(
            "runtime error (saving bad state): "
            f"case={args.case} step={step} t={t} dt={dt} {started.where} "
            f"output path={path} original exception={type(exc).__name__}: {exc}") from exc
    return path, detail

def run(started: StartedRun, converted_sink=None):
    """推进循环，每算完一步交出 ``(step, t, cons)``。

    只按步数判停：``started.total_steps`` 是终点的步号（见 :func:`io.steps_to_end`）。交出的 ``cons``
    带鬼胞，到下一步开始以前有效。诊断和存盘在这里各只有一个调用点，单块和多块看的是同一份块状态。

    ``converted_sink`` 是可选的回调：这一步存盘时，主机上换算好的各块原始量（{块号: 数组}，独立、
    可写的内存）在这一步的 npz、plt、切片都写完以后、``yield`` 以前交给它——库接口接住它当这一
    步的流场，不再换算第二次。只采样不存盘的步不出显卡，没有主机数组可交。缺省 ``None``，行为
    和不给一样。
    """
    args, blocks, params = started.args, started.blocks, started.params
    cons, t, step = started.cons, started.t, started.step
    inlet = started.inlet              # 数字滤波入口在 tₙ 的状态；没开是 None
    lo = started.lo                    # two-float 模式的 pair 低位；别的模式是 None
    hist = started.hist                # DPLUR 的上一物理步内区守恒量 U^{n-1}；别的模式是 None
    first = started.dplur_first        # DPLUR 下一步是否走首步 BDF1
    t0 = time.time()
    valid_checks = [_valid_check(block, lo is not None, cv=params.Cv) for block in blocks]
    digital_dev = next((getattr(block, "device", None) for block in blocks
                        if getattr(block.execution, "digital", None) is not None
                        and getattr(block, "device", None) is not None), None)
    check_target = digital_dev or next(
        (getattr(block, "device", None) for block in blocks
         if getattr(block, "device", None) is not None), None)
    kstep_check = getattr(args, "kstep_check", 1) or 1
    pending_colds = []
    prepared = False
    # 上一条显示行的时间和步号：两条显示行之间平均每步走多久。步号从起步的算起，续算时不是 0
    shown_at, shown_step = t0, step
    while step < started.total_steps:
        dt = min(args.dt, args.end_time - t)
        previous = t
        cold = None
        stepper = (started.prepared_step_once
                   if (prepared and started.prepared_step_once is not None)
                   else started.step_once)
        try:
            if started.dplur:
                # DPLUR：状态与历史一起走，交回 (U^{n+1}, U^n, 是否收敛, 内迭代次数)；
                # 数字滤波入口再交回新的入口状态和温度非法标记
                if inlet is None:
                    cons, hist, converged, _iters = stepper(cons, hist, dt, first)
                else:
                    cons, hist, converged, _iters, inlet, cold = stepper(
                        cons, hist, dt, first, inlet)
            elif lo is None:
                if inlet is None:
                    cons = stepper(cons, dt)
                else:
                    # 数字滤波：状态跟着步走；cold 是 (非法点的个数, 第一个的
                    # 展平位置)，由 temperature_violation 解出阶段和行
                    cons, inlet, cold = stepper(cons, dt, inlet)
            elif inlet is None:
                # two-float：lo 跟着步走，step_once 多拿一份 lo、多交回一份新的
                cons, lo = stepper(cons, lo, dt)
            else:
                cons, lo, inlet, cold = stepper(cons, lo, dt, inlet)
        except Exception as exc:
            raise RuntimeExecutionError(
                "runtime error (time stepping): "
                f"case={args.case} step={step + 1} t={t} dt={dt} {started.where} "
                f"original exception={type(exc).__name__}: {exc}") from exc
        if started.dplur:
            first = 0
            if not bool(converged):
                raise RuntimeExecutionError(
                    "runtime error (implicit solver): "
                    f"case={args.case} step={step + 1} t={t} dt={dt} {started.where} "
                    f"the DPLUR inner iteration did not converge within p_max="
                    f"{getattr(args, 'p_max', 20)} iterations (eps="
                    f"{getattr(args, 'eps', 1e-5):g}, m_max={getattr(args, 'm_max', 4)})")
        prepared = True
        if cold is not None:
            pending_colds.append((cold, step + 1, previous, dt))
        t += dt
        step += 1
        showing = step % args.kstep_show == 0
        saving = io.time_to_save(step, args.kstep_save, step >= started.total_steps)
        sample = (started.statistics is not None and not saving
                  and statistics.due(started.statistics.plan, step, t))
        slicing = started.slices is not None and slices.due(started.slices, t, previous)
        if (step % kstep_check == 0) or showing or saving or sample or slicing:
            flags = _collect_valid_flags(cons, lo, blocks, valid_checks, check_target)
            if pending_colds:
                counts = tuple(item[0][0] for item in pending_colds)
                cold_total = counts[0] if len(counts) == 1 else _sum_cold(counts)
                if check_target is not None and cold_total.devices() != {check_target}:
                    cold_total = jax.device_put(cold_total, check_target)
                ok = bool(_reduce_flags_with_cold(cold_total, flags))
            else:
                ok = True if not flags else bool(
                    flags[0] if len(flags) == 1 else _reduce_flags(flags))
            if not ok:
                for c_pair, c_step, c_t, c_dt in pending_colds:
                    violation = temperature_violation(
                        c_pair[0], c_pair[1],
                        started.digital.plan.nj, started.digital.plan.nk)
                    if violation is not None:
                        stage, row = violation
                        where = ("midpoint (t+dt/2)" if stage == 0 else "endpoint (t+dt)")
                        raise RuntimeExecutionError(
                            "runtime error (digital filter inflow): "
                            f"case={args.case} step={c_step} t={c_t} dt={c_dt} "
                            f"{started.where} the inlet temperature of row {row} is "
                            f"non-positive or non-finite in the {where} stage")
                path, detail = _save_bad_state(started, cons, lo, t, step, dt, hist=hist)
                print(f"invalid state at step {step} t={t:.6f}: "
                      f"{detail or 'non-finite or non-positive rho/T'}; saved {path}")
                raise RuntimeExecutionError(
                    "runtime error (invalid state): "
                    f"case={args.case} step={step} t={t} dt={dt} {started.where}; "
                    f"{detail or 'non-finite or non-positive rho/T'}; "
                    f"bad state saved to {path}")
            pending_colds.clear()
        if showing:
            # 先等这一步在显卡上真算完再取时间：不然排着的活记到下一段头上，前一段显示的偏小
            jax.block_until_ready(cons)
            now = time.time()
            seconds_per_step = (now - shown_at) / (step - shown_step)
            shown_at, shown_step = now, step
            for block in blocks:
                print(started.diagnose_template.format(name=block.name)
                      + diagnostic_line(cons[block.name], block.grid, t, step, seconds_per_step))
        # 原始量：存检查点、写 plt、取片、时间平均共用，用到才算。先在显卡上备一份（
        # primitive_array 新算出来的，本来就是一份独立的显存，不和下一步要捐出去的场共用缓冲，
        # 捐出去也不影响这一份和统计累加的和）：只采样的步就停在显卡上，统计直接用它，什么都不
        # 取回主机；存盘的步从这一份一次取回成主机上的 converted，供 npz、plt、切片和库接口。
        # 存盘和统计同一步时不再采样：存盘要 FP64 原始量，统计再要一份 FP64 会顶爆混合精度大网格。
        # 存盘步在 20 步的统计格点上，跳过它只少 9 个样本。
        stats_wide = False if sample else None
        # 按块转换、检查、累加/保存，然后立刻释放：一次性建四块的
        # on_device 会把四份原始量同时压在显存上，逐块做峰值只多一份。同一算术，只是释放时机变了。
        converted = None
        lo_prims = None
        on_device = None
        if saving or sample:
            converted = {} if saving else None
            lo_prims = {} if (saving and lo is not None) else None
            acc = started.statistics.acc if started.statistics is not None else None
            for index, block in enumerate(blocks):
                inner = block.grid.inner()
                try:
                    if saving and lo is not None:
                        # two-float：检查点存原始量的 (hi, lo) pair
                        hi, low = io.primitive_pair(cons[block.name][inner], params,
                                                    low=lo[block.name][inner])
                        field = hi
                    else:
                        field = io.primitive_array(cons[block.name][inner], params, wide=stats_wide)
                        low = None
                    if saving:
                        converted[index] = np.array(field)
                        if low is not None:
                            lo_prims[index] = np.array(low)
                except Exception as exc:
                    raise RuntimeExecutionError(
                        f"runtime error ({'saving checkpoint' if saving else 'statistics'}): "
                        f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                        f"original exception={type(exc).__name__}: {exc}") from exc
                # 这一块查完、累加/保存完就放手：下一块的临时量不必和它共存
                bad = invalid_point(converted[index] if saving else field, wide=stats_wide)
                if bad is None:
                    euler = cons[block.name][(slice(0, 5),) + inner[1:]]
                    bad = invalid_point(euler, conservative=True, gamma=params.gamma,
                                        device=getattr(block, "device", None))
                where = ""
                if bad is None and saving:
                    where = " when rebuilt from the values this checkpoint would write"
                    rebuilt = io.rebuilt_conservative(converted[index], params, np.float32)
                    bad = invalid_point(rebuilt, conservative=True, gamma=params.gamma,
                                        device=getattr(block, "device", None))
                if bad is not None:
                    raise RuntimeExecutionError(
                        f"runtime error ({'saving checkpoint' if saving else 'statistics'}): "
                        f"case={args.case} step={step} t={t} the state of block {block.name} is "
                        f"invalid {bad}{where}; rho and the internal energy must be finite and "
                        "positive; "
                        + ("the checkpoint is not written" if saving
                           else "the sample is not accumulated"))
                if sample:
                    try:
                        statistics.update(acc, {index: field}, t, count=False)
                    except Exception as exc:
                        raise RuntimeExecutionError(
                            "runtime error (statistics): "
                            f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                            f"original exception={type(exc).__name__}: {exc}") from exc
                del field, low, bad
            if sample:
                statistics.finish_sample(acc, t)
        acc = started.statistics.acc if started.statistics is not None else None
        if saving:
            path = f"{args.out_dir}/{io.checkpoint_name(started.prefix, step)}"
            turbulence_model = (getattr(args, "turbulence", "laminar") or "laminar")
            try:
                extra, info = statistics.to_checkpoint(acc) if acc is not None else (None, None)
                if lo_prims is not None:
                    # two-float 的 pair 低位（原始量）跟着检查点走：每块一个内区数组，写以前核有限性
                    terms = [lo_prims[index] for index in range(len(blocks))]
                    for block, term in zip(blocks, terms):
                        if not np.isfinite(term).all():
                            raise ValueError(
                                f"the pair low part of block {block.name} holds non-finite "
                                "values")
                    extra = {**(extra or {}),
                             **{f"_lo{index}": term for index, term in enumerate(terms)}}
                meta = io.checkpoint_meta(
                    args, params, t, step, dt, viscous=started.effective_viscous,
                    mesh=started.checkpoint_mesh, ni=started.checkpoint_ni,
                    identity=started.mesh_identity,
                    turbulence=io.turbulence_meta(turbulence_model))
                if info is not None:
                    meta["statistics"] = info
                if inlet is not None:
                    # 数字滤波的状态跟着检查点走：三个 _df_ 数组进 extra，
                    # _meta 里记一节决定滤波行为的配置（种子和目标文件另加）。
                    extra_df, info_df = digitalfilter.to_checkpoint(inlet, started.digital)
                    extra = {**(extra or {}), **extra_df}
                    meta["digitalfilter"] = {**info_df, "seed": args.digitalfilter_seed,
                                             "target": args.digitalfilter_target}
                if turbulence_model:
                    # 湍流字段：运输量（SA 的 rho*nu_tilde、SST 的
                    # rho*k/rho*omega）和这一刻的 mu_t 各写一个数组；层流只记 _meta 里的模型名，
                    # 两个数组都不写（没有湍流就没有 mu_t 可存）。
                    # started.mu_t_fn：单块是那一个回调，多块是逐块列表（几何各按本块）。
                    callbacks = started.mu_t_fn
                    if isinstance(callbacks, (list, tuple)):
                        callbacks = list(callbacks)
                    else:
                        callbacks = [callbacks] * len(blocks)
                    for index, block in enumerate(blocks):
                        fields = turbulentModel.checkpoint_fields(
                            index, turbulence_model, cons[block.name], block, params,
                            mu_t_fn=callbacks[index],
                            order=started.effective_vis_order)
                        extra = {**(extra or {}), **fields}
                if started.dplur and hist is not None:
                    # DPLUR 的 U^{n-1}（内区守恒量）跟着检查点走：续算直接接着 BDF2
                    hist_extra = {}
                    for index, block in enumerate(blocks):
                        term = np.array(hist[block.name], dtype=np.float32)
                        if not np.isfinite(term).all():
                            raise ValueError(
                                f"the DPLUR history of block {block.name} holds non-finite values")
                        hist_extra[f"_hist{index}"] = term
                    extra = {**(extra or {}), **hist_extra}
                io.save_checkpoint(path, {f"b{index}": field for index, field in converted.items()},
                                   meta, blocks=started.checkpoint_listing, extra=extra,
                                   atomic=True)
            except Exception as exc:
                raise RuntimeExecutionError(
                    "runtime error (saving checkpoint): "
                    f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                    f"output path={path} original exception={type(exc).__name__}: {exc}") from exc
            if acc is not None and acc.samples:
                # 存检查点的步写一次 <前缀>_FILEm.npz：就是这张检查点里的和除以
                # 样本数；没采过样本的存盘步不写。写不成就停算。
                try:
                    statistics.save(args.out_dir, started.prefix, step, acc, started.checkpoint_listing,
                                    started.statistics.plan)
                except Exception as exc:
                    raise RuntimeExecutionError(
                        "runtime error (saving statistics): "
                        f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                        f"output path={args.out_dir}/{started.prefix}_FILEm.npz "
                        f"original exception={type(exc).__name__}: {exc}") from exc
            if getattr(args, "rolling_plt", False):
                # 存完 npz 顺手写一张 plt：一块一个 zone，一律 float32，
                # 每次替换同一个文件。写不成就停算：npz 已经写好，旧的 plt 原样不动。
                path = f"{args.out_dir}/{started.prefix}-field.plt"
                try:
                    zones = [_field_zone(block, converted[index], params, t, step)
                             for index, block in enumerate(blocks)]
                    tecplot.write_plt(f"{args.case} step {step} t={t:g}", tecplot.VARIABLES, zones,
                                      path, precision="float32")
                except Exception as exc:
                    # 写盘失败时清不掉临时文件的那种：清不掉的事在异常的附注里，一起写出来
                    notes = "".join(f" {note}" for note in getattr(exc, "__notes__", ()))
                    raise RuntimeExecutionError(
                        "runtime error (saving plt): "
                        f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                        f"output path={path} original exception={type(exc).__name__}: {exc}"
                        f"{notes}") from exc
        if slicing:
            # 这一步越过了下一个取片的目标时刻：每一种切片各写一个 npz。
            # 写不成就停算；是哪一个文件写在异常的附注里，一起写出来。
            try:
                slices.save(args.out_dir, started.prefix, step, t, dt, cons, blocks, params,
                             started.slices, converted)
            except Exception as exc:
                notes = "".join(f" {note}" for note in getattr(exc, "__notes__", ()))
                raise RuntimeExecutionError(
                    "runtime error (saving slices): "
                    f"case={args.case} step={step} t={t} dt={dt} {started.where} "
                    f"original exception={type(exc).__name__}: {exc}{notes}") from exc
        if converted is not None and converted_sink is not None:
            # npz、plt、切片都写完，这一步的主机数组没人再读：交给回调（库接口接住它当这一步
            # 的流场）。数组是取回主机的新内存，调用的人怎么改都不影响推进。
            converted_sink(converted)
        yield step, t, cons
    print(f"done: t={t:.4f}, steps={step}, wall={time.time() - t0:.2f}s")


def _field_zone(block, field, params, t, step):
    """一块的流场写成 Tecplot 的一个 ORDERED zone，变量依次是 ``tecplot.VARIABLES``。

    ``field`` 是这一块内区的原始变量 (5, nk, nj, ni)，ρ、u、v、w、T；坐标取 ``block.coords``
    的内区。``p`` 和 ``Ma`` 按 ``params`` 的 gamma、Ama 现算：p = ρT/(γ·Ma∞²)，
    Ma = Ma∞·|V|/√T。``solution_time`` 是这一步的无量纲时间，辅助数据记步号和时间。
    """
    grid = block.grid
    inner = grid.inner()[1:]
    rho, u, v, w, temp = field
    gamma, mach = params.gamma, params.Ama
    arrays = [np.asarray(block.coords[key])[inner] for key in COORD_KEYS]
    arrays += [rho, u, v, w, temp, rho * temp / (gamma * mach * mach),
               mach * np.sqrt(u * u + v * v + w * w) / np.sqrt(temp)]
    data = np.concatenate([np.asarray(a, dtype=np.float64).ravel(order="C") for a in arrays])
    return {"name": block.name, "i": grid.ni, "j": grid.nj, "k": grid.nk,
            "solution_time": float(t), "strand": -1,
            "aux": [("step", str(step)), ("time", "%g" % t)], "data": data}
