"""IO：npz 快速读写（自用缓存/存档）和检查点。

快速格式：未压缩 npz（numpy 原生、零依赖、顺序读取快）。度量缓存走这里。
网格由 ``mesh.py`` 读。

检查点每个保存步一个未压缩的 NPZ，格式版本 1：

- ``_meta``：一个 uint8 数组，内容是 UTF-8 的 JSON 对象。版本 1 的必备项：
  ``format_version``（1）、``t``、``step``、``dt``、``case``、``scheme``、``gamma``、``Re``、
  ``Ama``、``Ref_T``、``Pr``（数）、``viscous``（真/假）、``vis_order``、``precision``、
  ``precision_plan``（字符串）、``state_representation``、``mesh``（对象）、``mesh_identity``
  （null，或带 ``sha256`` 的对象）。按需才有：``N``（单块）、``statistics``、``digitalfilter``。
  版本 1 的文件这些项逐项核：``dt``、``gamma``、``Re``、``Ama``、``Ref_T``、``Pr``
  是有限正数，``t`` 是有限数；``mesh.format`` 是 ``builtin``（带 ``file``、``zone`` 和三个正整数的
  ``size``）或 ``cgns``（带 ``file``）；CGNS 网格的 ``mesh_identity`` 一定记着（带 ``sha256`` 和
  ``zones``），内置网格是 null；``state_representation`` 带整数 ``version`` 和 ``state``
  （``fp32``、``fp32+pair`` 之一，与 ``precision``、``precision_plan`` 对得上）。
- ``_blocks``：块清单，编码与 ``_meta`` 相同。多块记每块的名字和尺寸，等价整块的顶点数、
  各块的起止下标要网格旁有旁记并且对得上才记（多块的 ``_meta.mesh`` 只有格式和文件）；
  单块只有一项，记名字和尺寸。
- ``b{块号}``：每块一个数组，形状 (5, nk, nj, ni)，第一根轴依次是原始变量 ρ、u、v、w、T，
  只有内区，各块用自己的形状；dtype 是 float32 或 float64。块号从 0 起连续，键名就是 ``b0``、``b1``……
  （``b00`` 这种写法算重复的块号）。
- 按需才有：``_mean{块号}``（时间平均的累加和，键名同样从 ``_mean0`` 起连续）、``_comp{块号}``
  （FP32 补偿项，float32）、``_df_`` 开头的三个数组（数字滤波入口的状态）、``_tur{块号}`` 和
  ``_mu_t{块号}``（湍流模型的运输量和涡黏，见下）、``_hist{块号}``（DPLUR 的上一物理步内区守恒量，
  float32，:func:`load_hist` 读取）。``_mean``、``_comp``、``_tur``、``_mu_t``、``_hist`` 前缀的键
  都归各自的读取函数管（:func:`load_mean`、:func:`load_comp`、:func:`turbulence_arrays`、
  :func:`load_hist`），主场读取把它们排除在外。
- 湍流：用了湍流模型时 ``_meta.turbulence`` 记一节
  ``{"model": 模型名, "transport": [运输量的名字, …]}``；``b{块号}`` **仍然是 5 行原始量**（ρ、u、v、w、T），
  运输量另存 ``_tur{块号}``（``len(transport)`` 行，守恒形式，与状态同一口径），涡黏另存
  ``_mu_t{块号}``（单行，就是求解器这一步实际用的那一份）。层流（``laminar``/``dns``）只记
  ``{"model": "laminar", "transport": []}``，两个数组都不写：没有湍流就没有 ``mu_t`` 可存。
  旧检查点没有这一节：不读运输量，续算的运输行取这一次的初场，并提示一句。

版本 1 的文件一定有 ``_blocks``。``_meta`` 里没有 ``format_version`` 的是早期版本写的
旧文件：按旧规则读（单块可以没有 ``_blocks``，更早的只有 ``cons_0`` 到 ``cons_4``），续算时提示
一句。记了别的版本号的文件读不了。同一份 NPZ 里重名的成员读不了（``np.load`` 取最后一份，读到的值
和文件名对不上）：各读入口在取值以前就按 ``data.files`` 拒；``_meta`` 和 ``_blocks`` 的
JSON 里同一对象内重复的键也拒。
"""

import hashlib
import json
import math
import os
import re
import tempfile
import zipfile

import numpy as np


class CheckpointError(ValueError):
    """检查点读不了、不是检查点、块清单或数组与它对不上。"""


class LegacyDecodeError(CheckpointError):
    """更早的 ``cons_0`` 到 ``cons_4`` 检查点没记 gamma/Ama，换不成原始变量。

    调用方有物性时可以带着物性再读一次（:func:`restore_run` 就是这么退一步的），并提示一句。
    """


#: 这一版读写的检查点格式版本（见模块 docstring）。
CHECKPOINT_FORMAT_VERSION = 1

_BLOCK_KEY = re.compile(r"b(\d+)\Z")


def checkpoint_name(prefix: str, step: int) -> str:
    """返回八位步号的 NPZ 文件名：``<prefix>-istep-00000001.npz``。

    步号超过八位时自然扩展，不截断；负步号或非整数直接报错。
    """
    if isinstance(step, bool) or not isinstance(step, int):
        raise TypeError(f"step must be an integer, got {type(step).__name__}")
    if step < 0:
        raise ValueError(f"step cannot be negative, got {step}")
    return f"{prefix}-istep-{step:08d}.npz"


def time_to_save(step: int, kstep_save: int, finished: bool) -> bool:
    """保存条件：步号是保存间隔的整数倍，或者到达了终止时间。"""
    return step % kstep_save == 0 or finished


def steps_to_end(t: float, end_time: float, dt: float) -> int:
    """从时刻 ``t`` 走到 ``end_time`` 还要走的整步数：向上取整，最后一步可以截短。

    ``t`` 离 ``end_time`` 不到 1e-9（相对 ``end_time``）时返回 0，算已经到了：``t`` 是一步步加出来的，
    长算例的末尾会比 ``end_time`` 小一点（25 万步差 2e-11），不然从末步的检查点再续，会多走一个
    零长度的步。剩下的时间是 dt 的整数倍时，商会因为舍入差一位（2.9999999999999996 或
    3.0000000000000004），减去一个相对 1e-9 的容差再取整，两种情况都得到 3。推进只按步数判停。
    """
    left = end_time - t
    if left <= 1e-9 * max(1.0, abs(end_time)):
        return 0
    ratio = left / dt
    return math.ceil(ratio - 1e-9 * max(1.0, ratio))


def primitive_array(cons, phys, wide=None):
    """内区的守恒量 (5, nk, nj, ni) 换成原始变量，交回显卡上的 (5, nk, nj, ni)：依次是 ρ、u、v、w、T。

    交回的数组**固定 float32**（输出一律单精度）。``cons`` 在显卡上时整个换算不出显卡：
    逐 op 地算（:func:`boundary.primitive`），五份在显卡上 ``jnp.stack`` 成一份，调用方一次取回。
    不整段 jit：融合会改运算的分组，逐位就不一样了。

    ``wide`` 控制换算本身用不用 FP64：缺省 True（先升 FP64 再换算，压力、温度和内能的恢复留
    精度，算完落到 float32）；统计采样传 False（不升精度，省显存）。
    """
    import jax.numpy as jnp

    from .boundary import primitive
    value = jnp.asarray(cons)
    use_wide = True if wide is None else bool(wide)
    if use_wide:
        value = value.astype(jnp.float64)
    rho, u, T = primitive(value, phys)
    return jnp.stack([rho, u[0], u[1], u[2], T]).astype(jnp.float32)


def primitive_pair(cons, phys, low=None):
    """把内区守恒量换算成原始量的 (hi, lo) 两个 float32 数组（two-float 检查点用）。

    ``low`` 是 pair 状态的低位（two-float 模式下运行的 ``lo``）。给了它就先在 FP64 里合成
    ``cons + low`` 再换算——这是必须的：只用 ``cons`` 的话，检查点里的 lo 只反映"守恒量→原始量"
    换算本身的舍入，运行中 pair 状态攒下的低位全丢了，续算的起点就和连续跑不一样
    。

    换算与合成都在 FP64 里做，再拆成两个 float32：hi + lo 约 48 位有效数字。
    """
    import jax.numpy as jnp

    from .boundary import primitive
    value = jnp.asarray(cons).astype(jnp.float64)
    if low is not None:
        value = value + jnp.asarray(low).astype(jnp.float64)
    rho, u, T = primitive(value, phys)
    wide = jnp.stack([rho, u[0], u[1], u[2], T])
    hi = wide.astype(jnp.float32)
    lo = (wide - hi.astype(jnp.float64)).astype(jnp.float32)
    return hi, lo


def primitive_of(cons, phys):
    """内区的守恒量 (5, nk, nj, ni) 换成原始变量 (5, nk, nj, ni)：依次是 ρ、u、v、w、T。

    交回独立、可写的主机数组：换算在显卡上做完（:func:`primitive_array`），一次取回。
    """
    return np.array(primitive_array(cons, phys))


def primitive_field(cons, grid, phys):
    """存盘用的一块内区原始变量 (5, nk, nj, ni)。

    ``cons`` 在显卡上时先在显卡上切内区、换算，只取回一次；交回独立、可写的主机数组，和
    下一步要捐出去的场不共用内存。
    """
    return np.array(primitive_array(cons[grid.inner()], phys))


def conservative_of(field, phys):
    """读回用：原始变量 (5, nk, nj, ni) 换成守恒量，第一根轴依次是 ρ、ρu、ρv、ρw、ρE。"""
    if isinstance(field, np.ndarray):
        rho, u, v, w, T = field[0], field[1], field[2], field[3], field[4]
        return np.stack([rho, rho * u, rho * v, rho * w,
                         rho * (phys.Cv * T + 0.5 * (u * u + v * v + w * w))], axis=0)
    from .cases import cons_from_state
    return cons_from_state(
        {"rho": field[0], "u": field[1], "v": field[2], "w": field[3], "T": field[4]}, phys)


def rebuilt_conservative(field, phys, dtype):
    """按续算的口径把一块内区的原始变量 (5, nk, nj, ni) 重建成交给求解器的守恒量（``dtype``）。

    续算（:func:`restore_run`）就是这样重建起点的；存盘前用它把将写出的 ``bN`` 复查一遍：写出去的
    原始量按同一物性重建后恢复不出内能的状态，续算会在启动检查里拒它，写出去就是一张自己续不上的
    检查点。「FP32 状态 + 补偿阶段更新」下先升到 FP64 再换算、算完落到 FP32，
    和续算一致；别的策略按目标 dtype 换算。
    """
    source = field.astype(np.float64)      # 换算留 FP64，算完落到目标精度
    return np.asarray(conservative_of(source, phys), dtype=dtype)


def phys_from_meta(meta, path=None):
    """按检查点自己记的物性搭一个物性参数；换算只用到 Cv。

    **先逐项核已经记着的值**：``gamma`` 必须大于 1、``Ama`` 必须是有限的正数，算出来的
    ``Cv`` 必须有限且为正（``Ama`` 太小或太大时 ``Ama·Ama`` 会下溢成 0 或溢出成 inf）。坏值报带路径的
    ``CheckpointError``，不落到 ``ZeroDivisionError``，也不解出非有限的温度——哪怕另一项缺着也一样拒。
    已经记着的值都合法、确实缺项的（更早的检查点没记物性）抛 :class:`LegacyDecodeError`，调用方
    （:func:`load_checkpoint`、:func:`restore_run`）据此退到这一次的物性并提示一句。
    """
    from .viscous import PhysParams
    where = f"{path}: " if path else ""
    for name in ("gamma", "Ama"):
        if name not in meta:
            continue
        value = meta[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise CheckpointError(
                f"{where}the checkpoint records {name} = {value!r}; it must be a finite positive "
                "number")
        if name == "gamma" and value <= 1:
            raise CheckpointError(
                f"{where}the checkpoint records gamma = {value!r}; it must be greater than 1")
    for name in ("gamma", "Ama"):
        if name not in meta:
            raise LegacyDecodeError(
                f"{where}the checkpoint's _meta has no {name!r}, cannot convert to primitive "
                "variables")
    # Cv = 1/(γ·(γ−1)·Ama²)：Ama 太小或太大时 Ama² 下溢成 0 或溢出成 inf，先核这一项再构造物性
    denominator = meta["gamma"] * (meta["gamma"] - 1.0) * meta["Ama"] * meta["Ama"]
    if not (math.isfinite(denominator) and denominator > 0):
        raise CheckpointError(
            f"{where}the checkpoint records gamma = {meta['gamma']!r} and Ama = {meta['Ama']!r}; "
            "the specific heat Cv = 1/(gamma·(gamma−1)·Ama²) they give is not a finite positive "
            "number")
    params = PhysParams(gamma=meta["gamma"], Ama=meta["Ama"])
    if not (math.isfinite(params.Cv) and params.Cv > 0):
        raise CheckpointError(
            f"{where}the checkpoint records gamma = {meta['gamma']!r} and Ama = {meta['Ama']!r}; "
            f"the specific heat Cv = {params.Cv!r} they give is not a finite positive number")
    return params


def mesh_identity(zones) -> dict:
    """CGNS 网格的身份：按文件顺序取各 zone 的名字、顶点数、单元数、三份坐标的字节和 1to1 连接，
    算一个 SHA-256。写进检查点的 ``_meta.mesh_identity``，续算时和这一次的网格比。

    只认坐标和连接：同一个网格换个路径、换个文件名，身份不变；坐标或连接改过的，身份就变。
    边条（BC 的类型和范围）不算在内。
    """
    digest = hashlib.sha256()

    def feed(*parts):
        for part in parts:
            digest.update(part if isinstance(part, bytes) else part.encode("utf-8"))
            digest.update(b"\x00")

    def ints(values):
        return json.dumps([int(value) for value in values])

    feed("opencfd-jax mesh identity", str(CHECKPOINT_FORMAT_VERSION))
    for zone in zones:
        feed("zone", zone.name, ints(zone.vertex_size), ints(zone.cell_size))
        for key in ("Axx", "Ayy", "Azz"):
            array = np.ascontiguousarray(zone.coords[key])
            feed("coord", key, str(array.dtype), ints(array.shape), array.tobytes())
        for conn in zone.connections:
            feed("connection", json.dumps([conn.name, conn.donor_zone,
                                          [ints(end) for end in conn.point_range],
                                          [ints(end) for end in conn.point_range_donor],
                                          ints(conn.transform)]))
    return {"sha256": digest.hexdigest(), "zones": len(zones)}


def save_checkpoint(path, fields, meta=None, blocks=None, extra=None, atomic=False):
    """检查点：fields 是 {b{块号}: 数组}；给了 ``blocks`` 就另写块清单 ``_blocks``，编码与 ``_meta`` 相同。

    ``extra`` 是别的数组；
    ``atomic=True`` 时先写同目录的临时文件、写完才替换：写到一半失败不会留下正式名字的坏文件，
    也不会毁掉同名的好文件。推进循环存主检查点和 ``_FILEm.npz`` 都用它。

    格式版本 1 的 CGNS 网格检查点必须带网格身份（``checkpoint_meta(identity=mesh_identity(zones))``），
    不带就在这里拒绝，不让写出读不回来的文件。
    """
    if (isinstance(meta, dict) and meta.get("format_version") == CHECKPOINT_FORMAT_VERSION
            and isinstance(meta.get("mesh"), dict) and meta["mesh"].get("format") == "cgns"
            and meta.get("mesh_identity") is None):
        raise ValueError(
            "a version-1 checkpoint of a CGNS mesh needs its mesh identity: pass "
            "identity=mesh_identity(zones) to checkpoint_meta")
    arrays = dict(fields)
    if blocks is not None:
        arrays["_blocks"] = _json_array(blocks)
    if extra:
        arrays.update(extra)
    save_npz(path, arrays, meta, atomic=atomic)


def _json_array(value):
    return np.frombuffer(json.dumps(value).encode("utf-8"), dtype=np.uint8)


#: 检查点里时间平均的累加状态：每个块一个数组和，名字是 ``_mean`` 加块号
_MEAN_KEY = re.compile(r"_mean(\d+)")
#: 累加状态键的前缀：带这个前缀的键都算累加状态（``_meanX`` 这种连块号都不是的也算，:func:`load_mean`
#: 读的时候照样报；主场读取 :func:`load_checkpoint` 把这一组键排除在外，和 ``_comp`` 一样）
_MEAN_PREFIX = "_mean"
#: 检查点里数字滤波入口的状态：三个 ``_df_`` 开头的数组也是附加数组
_DF_KEY = re.compile(r"_df_\w+")
#: 检查点里「FP32 状态 + 补偿阶段更新」的补偿项：每块一个内区数组，
#: 名字是 ``_comp`` 加块号，形状与 ``b{块号}`` 相同
_LO_KEY = re.compile(r"_lo(\d+)")
#: 补偿项键的前缀：带这个前缀的键都算补偿项（``_compX`` 这种连块号都不是的也算，:func:`load_comp`
#: 读的时候照样报；主场读取 :func:`load_checkpoint` 把这一组键排除在外）
_LO_PREFIX = "_lo"
#: 检查点里 DPLUR 的上一物理步守恒量 U^{n-1}：每块一个内区数组 (5, nk, nj, ni)，
#: 名字是 ``_hist`` 加块号；只在 ``time.scheme=dplur`` 的运行里写。
_HIST_KEY = re.compile(r"_hist(\d+)")
_HIST_PREFIX = "_hist"
#: 检查点里湍流模型的运输量（SA 的 rho*nu_tilde、SST 的 rho*k/rho*omega）：每块一个内区数组，
#: 行数跟着模型，名字是 ``_tur`` 加块号。``_meta.turbulence`` 记模型名和行名，读回时对得上才收。
_TUR_KEY = re.compile(r"_tur(\d+)")
#: 检查点里湍流模型的涡黏（每块一个内区单行数组），名字是 ``_mu_t`` 加块号
_MU_T_KEY = re.compile(r"_mu_t(\d+)")
#: 湍流字段键的前缀：主场读取把这两组键排除在外（和 ``_mean``、``_comp`` 一样）
_TUR_PREFIX = "_tur"
_MU_T_PREFIX = "_mu_t"


def _refuse_repeats(path, files):
    """同一份 NPZ 里重名的成员：``np.load`` 取最后一份，读到的值和文件名对不上。
    写入口（``np.savez``）写不出重名成员，只可能是文件被改过。读入口在取值以前先按 ``data.files``
    核一遍。"""
    repeated = sorted({name for name in files if files.count(name) > 1})
    if repeated:
        raise CheckpointError(
            f"{path} holds the repeated member(s) {repeated}: a checkpoint holds each array once; "
            "the file was modified after it was written")


def _json_object(path, what, raw):
    """固定格式的 JSON 对象（``_meta``、``_blocks``）解码。同一对象里重复的键拒绝：``json.loads`` 取最后
    一个，读到的值和文件名对不上。不是 JSON 的错包成带路径的 ``CheckpointError``。"""
    def no_repeats(pairs):
        found = {}
        for key, value in pairs:
            if key in found:
                raise CheckpointError(f"{path}: {what} holds the repeated key {key!r}")
            found[key] = value
        return found
    try:
        return json.loads(raw.tobytes().decode("utf-8"), object_pairs_hook=no_repeats)
    except CheckpointError:
        raise
    except ValueError as exc:          # JSONDecodeError、UnicodeDecodeError 都是它的子类
        raise CheckpointError(f"{path}: {what} is not JSON ({type(exc).__name__}: {exc})") from exc


def load_meta(path):
    """检查点 ``_meta`` 的内容（JSON 对象），不读别的数组。

    文件读不了、缺 ``_meta``、``_meta`` 不是一维 uint8 数组或不是 JSON 对象、有重名的成员，都报
    ``CheckpointError``。时间平均的续算（:func:`statistics.restore`）用它核 ``statistics`` 一节和
    检查点的时间 ``t``。
    """
    try:
        with np.load(path) as data:
            _refuse_repeats(path, list(data.files))
            if "_meta" not in data.files:
                raise CheckpointError(f"{path} is missing _meta")
            raw = data["_meta"]
            if raw.dtype != np.uint8 or raw.ndim != 1:
                raise CheckpointError(f"{path}: _meta is {raw.dtype} with {raw.ndim} dimension(s), "
                                      "expected a one-dimensional uint8 array")
            meta = _json_object(path, "_meta", raw)
            if not isinstance(meta, dict):
                raise CheckpointError(f"{path}: _meta is not an object")
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile) as exc:      # BadZipFile：写到一半中断的文件
        raise CheckpointError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc
    return meta


def load_lo(path):
    """检查点里的 pair 低位（two-float 模式写进去的）：按块号排的各个内区数组。

    没有这一项的检查点（fp32-exact-coeff 写的、这一项加进来以前写的）返回 ``None``。读盘和解码出的错
    包成带路径的 ``CheckpointError``。

    键名必须是 ``_lo0``、``_lo1``…… 连续无缺号（``_lo00`` 这种写法是重复的块号），每个数组
    是 FP32 且全部有限；不合这些的报 ``CheckpointError``，不把别的块号的数组静默配给这一块
    。``_lo`` 前缀的键都算低位：``_loX`` 这种连块号都不是，照样报。
    """
    try:
        with np.load(path) as data:
            files = list(data.files)
            _refuse_repeats(path, files)
            names = [name for name in files if name.startswith(_LO_PREFIX)]
            if not names:
                return None
            found = [(name, data[name]) for name in names]
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile) as exc:      # BadZipFile：写到一半中断的文件
        raise CheckpointError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc
    # 校验放在读盘那一段以外：自己抛的 CheckpointError（ValueError 的子类）不要被再包一层
    def refuse():
        raise CheckpointError(
            f"{path} holds the pair low parts {sorted(names)}: the block numbers must be "
            "_lo0, _lo1, ... without gaps or repeats")

    if any(not _LO_KEY.fullmatch(name) for name in names):
        refuse()                                   # _loX 这种：连块号都不是
    arrays = []
    for index, (name, array) in enumerate(
            sorted(found, key=lambda item: int(item[0][len(_LO_PREFIX):]))):
        if name != f"_lo{index}":
            refuse()
        if array.dtype != np.float32:
            raise CheckpointError(
                f"{path}: the pair low part {name} is {array.dtype}, this build reads float32")
        if not np.isfinite(array).all():
            raise CheckpointError(f"{path}: the pair low part {name} holds non-finite values")
        arrays.append(array)
    return arrays


def load_hist(path):
    """检查点里 DPLUR 的上一物理步守恒量 U^{n-1}：按块号排的各个内区数组。

    没有这一项（RK3 写的、或加这一项以前写的）返回 ``None``。键名必须是 ``_hist0``、
    ``_hist1``…… 连续无缺号；每个数组形状 (nvars, nk, nj, ni)（nvars 为 5、6 或 7）、
    float32 或 float64 且全部有限。
    读盘和解码出的错包成带路径的 ``CheckpointError``。
    """
    try:
        with np.load(path) as data:
            files = list(data.files)
            _refuse_repeats(path, files)
            names = [name for name in files if name.startswith(_HIST_PREFIX)]
            if not names:
                return None
            found = [(name, data[name]) for name in names]
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile) as exc:      # BadZipFile：写到一半中断的文件
        raise CheckpointError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc

    def refuse():
        raise CheckpointError(
            f"{path} holds the DPLUR history {sorted(names)}: the block numbers must be "
            "_hist0, _hist1, ... without gaps or repeats")

    if any(not _HIST_KEY.fullmatch(name) for name in names):
        refuse()
    arrays = []
    for index, (name, array) in enumerate(
            sorted(found, key=lambda item: int(item[0][len(_HIST_PREFIX):]))):
        if name != f"_hist{index}":
            refuse()
        if array.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise CheckpointError(
                f"{path}: the DPLUR history {name} is {array.dtype}, expected float32 or float64")
        if array.ndim != 4 or array.shape[0] not in (5, 6, 7):
            raise CheckpointError(
                f"{path}: the DPLUR history {name} has shape {array.shape}, expected "
                "(nvars, nk, nj, ni) with nvars in (5, 6, 7)")
        if not np.isfinite(array).all():
            raise CheckpointError(f"{path}: the DPLUR history {name} holds non-finite values")
        arrays.append(array)
    return arrays


def load_turbulence(path):
    """检查点里湍流模型的运输量和涡黏：``(按块号排的运输量, 按块号排的 mu_t, _meta 的 turbulence 一节)``。

    三样都没有（层流运行写的、这一项加进来以前写的）返回 ``(None, None, None)``。
    运输量每块一个数组、形状 ``(行数, nk, nj, ni)``（内区，守恒形式）；涡黏每块一个
    ``(nk, nj, ni)``。键名必须是 ``_tur0``、``_tur1``…… 和 ``_mu_t0``、``_mu_t1``…… 连续无缺号，
    两组各自连续无缺号、**不要求同时在场**：BL 和代数 LES 只有 ``_mu_t``，带输运方程的模型两组都有。有数组时 ``_meta`` 必须有 ``turbulence`` 一节（记模型名和行名），没有就是坏文件。数组是
    float32 或 float64 且全部有限。读盘和解码出的错包成带路径的 ``CheckpointError``。

    """
    try:
        with np.load(path) as data:
            files = list(data.files)
            _refuse_repeats(path, files)
            tur_names = [name for name in files if name.startswith(_TUR_PREFIX)]
            mu_names = [name for name in files if name.startswith(_MU_T_PREFIX)]
            if not tur_names and not mu_names:
                # 没有数组不等于没有这一节：层流和零方程模型只记 ``_meta.turbulence``
                # （模型名 + 空 transport），读回时要能拿到它，下游才知道 mu_t 全零、
                # 也知道这张检查点是哪个模型写的。
                if "_meta" not in files:
                    return None, None, None
                meta = _json_object(path, "_meta", data["_meta"])
                info = meta.get("turbulence") if isinstance(meta, dict) else None
                return None, None, (info if isinstance(info, dict) else None)
            # 两组不要求成对：BL 和代数 LES 没有运输量、只有 ``_mu_t``；带输运方程的模型
            # 两组都有。各自按块号连续核就行。
            meta = _json_object(path, "_meta", data["_meta"]) if "_meta" in files else None
            info = meta.get("turbulence") if isinstance(meta, dict) else None
            if not isinstance(info, dict):
                raise CheckpointError(
                    f"{path}: the file holds the turbulence arrays {sorted(tur_names + mu_names)} "
                    "but its _meta has no turbulence section; the file is damaged")
            found = []
            for prefix, key, names in (("_tur", _TUR_KEY, tur_names),
                                       ("_mu_t", _MU_T_KEY, mu_names)):
                if not names:
                    found.append(None)
                    continue
                if any(not key.fullmatch(name) for name in names):
                    raise CheckpointError(
                        f"{path} holds {sorted(names)}: the block numbers must be {prefix}0, "
                        f"{prefix}1, ... without gaps or repeats")
                ordered = sorted(names, key=lambda item: int(item[len(prefix):]))
                if ordered != [f"{prefix}{index}" for index in range(len(ordered))]:
                    raise CheckpointError(
                        f"{path} holds {sorted(names)}: the block numbers must be {prefix}0, "
                        f"{prefix}1, ... without gaps or repeats")
                arrays = [data[name] for name in ordered]
                for name, array in zip(ordered, arrays):
                    if array.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
                        raise CheckpointError(
                            f"{path}: the turbulence array {name} is {array.dtype}, this build "
                            "reads float32 or float64")
                    if not np.isfinite(array).all():
                        raise CheckpointError(
                            f"{path}: the turbulence array {name} holds non-finite values")
                found.append(arrays)
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile) as exc:      # BadZipFile：写到一半中断的文件
        raise CheckpointError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc
    transport, mu_t = found
    if transport is not None and mu_t is not None and len(transport) != len(mu_t):
        raise CheckpointError(
            f"{path}: the file holds the transport quantities of {len(transport)} block(s) but "
            f"the eddy viscosity of {len(mu_t)}")
    return transport, mu_t, info


def has_turbulence(path) -> bool:
    """检查点里有没有湍流字段（``_tur`` 或 ``_mu_t`` 前缀的键都算）。只看键名、不读数组。

    两个前缀都算：BL 和代数 LES 没有运输量，只写 ``_mu_t``，只认 ``_tur`` 会把它们判成层流。
    """
    with np.load(path) as data:
        return any(name.startswith((_TUR_PREFIX, _MU_T_PREFIX)) for name in data.files)


def load_mean(path):
    """检查点里时间平均的累加状态：(按块号排的各个和, ``_meta`` 里的 ``statistics`` 那一节)。

    没有这一项的检查点（没开统计的运行写的，或者 Step 6 以前写的）返回 ``None``。
    键名必须是 ``_mean0``、``_mean1``…… 连续无缺号（``_mean00`` 这种写法是重复的块号）；不合的报
    ``CheckpointError``，不把别的块号的数组静默配给这一块（和 :func:`load_comp` 一样）。
    ``_mean`` 前缀的键都算累加状态：``_meanX`` 这种连块号都不是，照样报。每个数组是 float32 或
    float64；重名的成员在取值以前就拒。
    ``_meta`` 不是对象时 ``statistics`` 那一节按没有给算。
    """
    try:
        with np.load(path) as data:
            files = list(data.files)
            _refuse_repeats(path, files)
            names = [name for name in files if name.startswith(_MEAN_PREFIX)]
            if not names:
                return None
            if any(not _MEAN_KEY.fullmatch(name) for name in names):
                raise CheckpointError(
                    f"{path} holds the time averages {sorted(names)}: the block numbers must be "
                    "_mean0, _mean1, ... without gaps or repeats")
            arrays = []
            for index, name in enumerate(sorted(names, key=lambda item: int(item[len(_MEAN_PREFIX):]))):
                if name != f"_mean{index}":
                    raise CheckpointError(
                        f"{path} holds the time averages {sorted(names)}: the block numbers must "
                        "be _mean0, _mean1, ... without gaps or repeats")
                array = data[name]
                if array.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
                    raise CheckpointError(
                        f"{path}: the time average {name} is {array.dtype}, this build reads "
                        "float32 or float64")
                arrays.append(array)
            info = None
            if "_meta" in files:
                meta = _json_object(path, "_meta", data["_meta"])
                info = meta.get("statistics") if isinstance(meta, dict) else None
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile) as exc:      # BadZipFile：写到一半中断的文件
        raise CheckpointError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc
    return arrays, info


def has_mean(path) -> bool:
    """检查点里有没有时间平均的累加状态（``_mean`` 前缀的键都算）。只看键名、不读数组。

    不用统计的运行续算时用它：那一路只提示不接着平均，累加状态不合格（:func:`load_mean` 会报的
    那些）不该拦住那次续算。
    """
    with np.load(path) as data:
        return any(name.startswith(_MEAN_PREFIX) for name in data.files)


def has_lo(path) -> bool:
    """检查点里有没有 pair 低位（``_lo`` 前缀的键都算）。只看键名、不读数组。

    不用低位的模式续算时用它：那一路只提示丢掉，低位不合格（:func:`load_lo` 会报的那些）
    不该拦住那次续算。
    """
    with np.load(path) as data:
        return any(name.startswith(_LO_PREFIX) for name in data.files)


def load_df(path):
    """检查点里数字滤波入口的状态：(三个 ``_df_`` 数组, ``_meta`` 的
    ``digitalfilter`` 一节)。

    只有 ``_meta`` 里没有 ``digitalfilter`` 这一节、三个 ``_df_`` 数组也都不在，才算旧文件，
    返回 ``(None, None)``；有数组却没有这一节、这一节不是字典、有这一节但缺数组，都是坏
    文件，抛 ``CheckpointError``。读盘和解码出的错包成带路径的 ``CheckpointError``。
    数组名见 ``digitalfilter.DF_ARRAYS``。"""
    from . import digitalfilter
    try:
        with np.load(path) as data:
            files = list(data.files)
            _refuse_repeats(path, files)
            names = set(files)
            meta = _json_object(path, "_meta", data["_meta"])
            arrays = {name: data[name] for name in digitalfilter.DF_ARRAYS if name in names}
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile) as exc:      # BadZipFile：写到一半中断的文件
        raise CheckpointError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc
    if not isinstance(meta, dict):
        raise CheckpointError(f"{path}: the _meta of the checkpoint is not an object "
                              f"(got {type(meta).__name__})")
    df_prefixed = {k for k in names if k.startswith("_df_")}
    if "digitalfilter" not in meta:
        if df_prefixed:
            raise CheckpointError(
                f"{path}: the file holds the digital-filter array(s) {sorted(df_prefixed)} "
                f"but its _meta has no digitalfilter section; the file is damaged")
        return None, None
    info = meta["digitalfilter"]
    if not isinstance(info, dict):
        raise CheckpointError(f"{path}: the digitalfilter section in _meta is not an object "
                              f"(got {type(info).__name__})")
    unknown_df = df_prefixed - set(digitalfilter.DF_ARRAYS)
    if unknown_df:
        raise CheckpointError(
            f"{path}: the file holds unknown digital-filter array(s) {sorted(unknown_df)}")
    missing = [name for name in digitalfilter.DF_ARRAYS if name not in arrays]
    if missing:
        raise CheckpointError(
            f"{path}: the checkpoint records a digital-filter inlet state but is missing "
            f"the array(s) {missing}")
    return arrays, info


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_size(value):
    """三个正整数的列表（块的尺寸）。"""
    return (isinstance(value, list) and len(value) == 3
            and all(_is_int(item) and item > 0 for item in value))


def _check_format(path, meta, blocks):
    """按格式版本核对 ``_meta`` 和块清单（格式见模块 docstring）。

    没有 ``format_version`` 的是旧文件，按旧规则读，不在这里查。记了版本的必须是这一版读的
    版本号，各必备项齐全、类型和取值对得上，并且带块清单；不合的报 ``CheckpointError``。
    """
    if "format_version" not in meta:
        return
    version = meta["format_version"]
    if (isinstance(version, bool) or not isinstance(version, int)
            or version != CHECKPOINT_FORMAT_VERSION):
        raise CheckpointError(
            f"{path}: the checkpoint records format version {version!r}; this build reads "
            f"version {CHECKPOINT_FORMAT_VERSION}")
    missing = [name for name in _META_REQUIRED if name not in meta]
    if missing:
        raise CheckpointError(
            f"{path}: a version-{CHECKPOINT_FORMAT_VERSION} checkpoint is missing {missing} "
            f"in _meta")

    def wrong(name, wanted):
        raise CheckpointError(f"{path}: _meta.{name} is {meta[name]!r}, expected {wanted}")

    for name in _META_NUMBERS:
        value = meta[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            wrong(name, "a finite number")
    for name in _META_POSITIVE:
        if meta[name] <= 0:
            wrong(name, "a positive number")
    step = meta["step"]
    if not _is_int(step) or step < 0:
        wrong("step", "a non-negative integer")
    for name in _META_STRINGS:
        if not isinstance(meta[name], str):
            wrong(name, "a string")
    if not isinstance(meta["viscous"], bool):
        wrong("viscous", "true or false")
    representation = meta["state_representation"]
    if (not isinstance(representation, dict) or not _is_int(representation.get("version"))
            or representation.get("state") not in _STATE_NAMES):
        wrong("state_representation",
              "an object with an integer version and state fp32 or fp32+pair")
    state, plan, precision = representation["state"], meta["precision_plan"], meta["precision"]
    if ((state == "fp32+pair") != (plan == "two-float")
            or precision != "float32"):
        wrong("state_representation",
              f"a state consistent with precision {precision!r} and plan {plan!r}")
    mesh = meta["mesh"]
    if not isinstance(mesh, dict) or mesh.get("format") != "cgns":
        wrong("mesh", "an object with format 'cgns'")
    if not isinstance(mesh.get("file"), str):
        wrong("mesh", "a cgns mesh with a file")
    identity = meta["mesh_identity"]
    if not (isinstance(identity, dict) and isinstance(identity.get("sha256"), str)
            and _is_int(identity.get("zones")) and identity["zones"] > 0):
        wrong("mesh_identity",
              "an object with a sha256 string and a positive zone count (a version-1 "
              "checkpoint of a CGNS mesh always records its mesh identity)")
    if not blocks:
        raise CheckpointError(
            f"{path}: a version-{CHECKPOINT_FORMAT_VERSION} checkpoint has no block list _blocks")
    entries = blocks.get("blocks")
    if not isinstance(entries, list) or not entries:
        raise CheckpointError(f"{path}: the block list has no blocks")
    names = []
    for entry in entries:
        if not (isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"]
                and _is_size(entry.get("size"))):
            raise CheckpointError(
                f"{path}: the block list holds a block without a name or without a size of three "
                f"positive integers: {entry!r}")
        names.append(entry["name"])
    if len(set(names)) != len(names):
        raise CheckpointError(f"{path}: the block names in the block list are not unique: {names}")
    if "global_vertices" in blocks and not _is_size(blocks["global_vertices"]):
        raise CheckpointError(
            f"{path}: the block list's global_vertices is {blocks['global_vertices']!r}, expected "
            "three positive integers")


#: 格式版本 1 的 ``_meta`` 必备项（``format_version`` 之外），按类型分三组查。
_META_REQUIRED = ("format_version", "t", "step", "dt", "case", "scheme", "gamma", "Re", "Ama",
                  "Ref_T", "Pr", "viscous", "vis_order", "precision", "precision_plan",
                  "state_representation", "mesh", "mesh_identity")
_META_NUMBERS = ("t", "dt", "gamma", "Re", "Ama", "Ref_T", "Pr")
_META_POSITIVE = ("dt", "gamma", "Re", "Ama", "Ref_T", "Pr")
_META_STRINGS = ("case", "scheme", "vis_order", "precision", "precision_plan")
_STATE_NAMES = ("fp32", "fp32+pair")


def load_checkpoint(path, phys=None, inner=None):
    """读回检查点，返回 (meta, 块清单, 各块的数组)。

    各块的数组是按块号排的列表，每项是那一块的 (5, nk, nj, ni) 原始变量；单块的列表
    只有一项。文件里没有块清单时（入口合并以前写的单块检查点），块清单是空字典；给了清单的，
    至少要有一块，块数和数组一样多，尺寸逐块对得上。
    更早的单块检查点（``cons_0`` 到 ``cons_4``）在这里换成原始变量：优先用它自己 ``_meta`` 里的
    ``gamma`` 和 ``Ama``（跨物性迁移时解出来的原始变量才和写文件的时候一致），没记才用调用方给的
    ``phys``；两样都没有报 :class:`LegacyDecodeError`。
    ``inner`` 给出时逐块核对形状，依次是各块内区的 (nk, nj, ni)；不同就报错，不做广播。
    记了格式版本的按版本核（:func:`_check_format`）；各块的数组只收 float32 和 float64，键名是
    ``b0``、``b1``……；``_meta`` 和 ``_blocks`` 都是一维的 uint8 数组。同一份 NPZ 里重名的成员在
    取值以前就拒（:func:`_refuse_repeats`）。
    """
    try:
        with np.load(path) as data:
            files = list(data.files)
            _refuse_repeats(path, files)
            if "_meta" not in files:
                raise CheckpointError(f"{path} is missing _meta")
            raw = data["_meta"]
            if raw.dtype != np.uint8 or raw.ndim != 1:
                raise CheckpointError(f"{path}: _meta is {raw.dtype} with {raw.ndim} dimension(s), "
                                      "expected a one-dimensional uint8 array")
            meta = _json_object(path, "_meta", raw)
            if not isinstance(meta, dict):
                raise CheckpointError(f"{path}: _meta is not an object")
            listed = "_blocks" in files
            keys = [name for name in files
                    if name not in ("_meta", "_blocks") and not name.startswith(_MEAN_PREFIX)
                    and not _DF_KEY.fullmatch(name) and not name.startswith(_LO_PREFIX)
                    and not name.startswith(_TUR_PREFIX) and not name.startswith(_MU_T_PREFIX)
                    and not name.startswith(_HIST_PREFIX)]
            if keys and all(_BLOCK_KEY.fullmatch(name) for name in keys):
                order = sorted(keys, key=lambda name: int(name[1:]))
                if order != [f"b{index}" for index in range(len(order))]:
                    raise CheckpointError(
                        f"{path}: the block arrays are named {sorted(keys)}; they must be b0, b1, "
                        "... without gaps, repeats or leading zeros")
                if not listed and len(order) != 1:
                    raise CheckpointError(
                        f"{path} has no block list but more than one array: {sorted(keys)}; "
                        "a single-block checkpoint can only have b0")
                fields = [data[name] for name in order]
            elif sorted(keys) == [f"cons_{i}" for i in range(5)] and not listed:
                cons = np.stack([data[f"cons_{i}"] for i in range(5)])
                # 换成文件自己的类型：换算在 float32 的运行里会降精度，续算要靠它提示。记着的物性逐项核
                # （坏值在这里拒，哪怕另一项缺着）；确实缺项的退到这一次的物性，由 restore_run 提示
                own = None
                if "gamma" in meta or "Ama" in meta:
                    try:
                        own = phys_from_meta(meta, path)
                    except LegacyDecodeError:
                        own = None
                if own is None and phys is None:
                    raise LegacyDecodeError(
                        f"{path}: the older checkpoint records no gamma/Ama, cannot convert its "
                        "conservative variables to primitive variables")
                fields = [primitive_of(cons, own if own is not None else phys).astype(cons.dtype)]
            else:
                raise CheckpointError(f"{path} is not a checkpoint: the arrays are named "
                                      f"{sorted(keys)}")
            blocks = {}
            if listed:
                raw_blocks = data["_blocks"]
                if raw_blocks.dtype != np.uint8 or raw_blocks.ndim != 1:
                    raise CheckpointError(
                        f"{path}: _blocks is {raw_blocks.dtype} with {raw_blocks.ndim} "
                        "dimension(s), expected a one-dimensional uint8 array")
                blocks = _json_object(path, "_blocks", raw_blocks)
            if not isinstance(blocks, dict):
                raise CheckpointError(f"{path}: the block list is not an object")
            if listed and not (isinstance(blocks.get("blocks"), list) and blocks["blocks"]):
                # 给了清单却没有块：多块的续算会因此跳过块名和尺寸的核对
                raise CheckpointError(f"{path}: the block list has no blocks")
            _check_format(path, meta, blocks)
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, TypeError, EOFError,
            zipfile.BadZipFile) as exc:          # BadZipFile：写到一半中断的文件
        raise CheckpointError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc
    _check_shapes(path, blocks, fields, inner)
    return meta, blocks, fields


def _check_shapes(path, blocks, fields, inner):
    """数组都是 (5, nk, nj, ni)；有块清单的逐块对照块数和尺寸；``inner`` 给出时与这一次的内区对照。"""
    shapes = []
    for index, field in enumerate(fields):
        if field.ndim != 4 or field.shape[0] != 5:
            raise CheckpointError(
                f"{path}: b{index} has shape {field.shape}, expected (5, nk, nj, ni)")
        if field.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise CheckpointError(
                f"{path}: b{index} is {field.dtype}, expected float32 or float64")
        shapes.append(tuple(int(value) for value in field.shape[1:]))
    entries = blocks.get("blocks", []) if blocks else []
    if blocks and (not isinstance(entries, list) or len(entries) != len(fields)):
        raise CheckpointError(f"{path}: the number of blocks in the block list does not match the "
                              f"number of arrays")
    for index, (entry, shape) in enumerate(zip(entries, shapes)):
        size = entry.get("size") if isinstance(entry, dict) else None
        if size != list(shape[::-1]):
            raise CheckpointError(
                f"{path}: block {index} in the block list records size={size!r}, "
                f"but the array interior (nk, nj, ni) is {shape}")
    if inner is not None:
        wanted = [tuple(int(value) for value in shape) for shape in inner]
        if wanted != shapes:
            raise CheckpointError(
                f"{path}: the block interiors (nk, nj, ni) have shapes {shapes}, "
                f"this run's mesh has {wanted}")


def block_window(entry, shift=0):
    """块清单里一块的范围在全局数组上的切片，轴序 (k, j, i)。起止是 (i, j, k)。"""
    k0, j0, i0 = (value + shift for value in entry["start"][::-1])
    k1, j1, i1 = (value + shift for value in entry["stop"][::-1])
    return (slice(k0, k1), slice(j0, j1), slice(i0, i1))


def assemble(note, pieces):
    """按块清单把各块内区的数组拼回等价单块的内区。

    ``pieces`` 是 {块名: 数组}，数组的最后三个轴是 (k, j, i)，长度是各块的内区；
    前面可以再带别的轴。切口那一层两块各有一份，后写的盖住先写的。块清单里没有
    位置时报错：那样的块清单拼不出全局场。
    """
    if ("global_vertices" not in note
            or any("start" not in entry or "stop" not in entry for entry in note["blocks"])):
        raise CheckpointError("the block list has no block positions, cannot assemble the global "
                              "field")
    nk, nj, ni = note["global_vertices"][::-1]
    first = next(iter(pieces.values()))
    lead = (slice(None),) * (first.ndim - 3)
    out = np.empty(first.shape[:-3] + (nk, nj, ni), dtype=first.dtype)
    for entry in note["blocks"]:
        window = block_window(entry)
        piece = pieces[entry["name"]]
        if tuple(piece.shape[-3:]) != tuple(s.stop - s.start for s in window):
            raise CheckpointError(
                f"{entry['name']!r} covers {entry['start']} to {entry['stop']} in the block list, "
                f"but the array interior (ni, nj, nk) is {piece.shape[-3:][::-1]}")
        out[lead + window] = piece
    return out


def restart_clock(meta) -> tuple[int, float]:
    """检查点 ``_meta`` 里的步号和时间。步号不是非负整数、时间不是有限数的报 ``CheckpointError``。"""
    step, t = meta.get("step"), meta.get("t")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise CheckpointError("step in _meta is not a non-negative integer")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not np.isfinite(t):
        raise CheckpointError("t in _meta is not a finite number")
    return int(step), float(t)


def clobber_step(restart, out_dir, prefix, step):
    """续算的检查点会不会被这次运行写出的文件覆盖；会就返回那一步的步号，不会返回 None。

    会覆盖的情形：检查点在输出目录里，文件名是这次运行的前缀加一个比它记的步号大的
    步号，比如被改过名。文件名与记的步号一致时不会发生：以后的文件步号都更大。
    """
    name = os.path.basename(str(restart))
    head, marker, tail = name.rpartition("-istep-")
    if not marker or head != str(prefix) or not tail.endswith(".npz"):
        return None
    digits = tail[:-4]
    if not digits.isdigit() or int(digits) <= step:
        return None
    target = os.path.join(str(out_dir), name)
    if os.path.normcase(os.path.abspath(target)) != os.path.normcase(os.path.abspath(str(restart))):
        return None
    return int(digits)


def check_mesh(meta, case, zones, blocks=None) -> tuple[list, list]:
    """Check that the checkpoint was written for this mesh: case name and zone names/sizes.

    ``zones`` is [(zone name, (ni, nj, nk))] in file order; ``blocks`` is the block list
    of the checkpoint when present. Only structure is compared (names and vertex
    counts), not coordinates. Returns (problems, unchecked).
    """
    problems, unchecked = [], []
    if "case" in meta:
        if meta["case"] != case:
            problems.append(f"case name differs: the checkpoint has {meta['case']!r}, "
                            f"this run has {case!r}")
    else:
        unchecked.append("case name")
    found_names = [entry.get("name") for entry in (blocks or [])]
    found_sizes = [entry.get("size") for entry in (blocks or [])]
    if blocks is not None:
        if found_names != [zone for zone, _ in zones]:
            problems.append(f"block names differ: the checkpoint has {found_names}, "
                            f"this run has {[zone for zone, _ in zones]}")
        if found_sizes != [list(size) for _, size in zones]:
            problems.append(f"block sizes differ: the checkpoint has {found_sizes}, "
                            f"this run has {[list(size) for _, size in zones]}")
    return problems, unchecked


def restore_run(args, blocks, params, *, single=False, mesh=None, identity=None, report=None,
                 turbulence=None):
    """读检查点，核对网格和物性，给出续算的起点、时间和步号。内置网格和 CGNS 网格共用。

    ``blocks`` 是这次运行有序的块（每块有 ``name``、``grid``、``cons0``）。``single`` 说明这次是内置网格
    的运行：检查点必须只有一个数组，按 ``_meta`` 里记的网格核对——``mesh`` 是这次的网格（格式、文件、
    zone、尺寸，内置网格的 zone 是空串）；清单里记了块名、``_meta`` 里记了 zone 名（内置网格是空串，清单里
    记 ``b0``）而对不上时，这张检查点是改坏的。多块运行的检查点不止一个数组，按块清单核对块名和尺寸。
    内置网格现在也写一块的清单，核对网格时不看它。文件里记了网格格式的，格式必须和这一次的运行一样
    （内置网格 ``builtin``、CGNS ``cgns``）；没记的旧文件不查。每块以自己的 ``cons0`` 为底，只把内区
    换成检查点的原始变量换算出的守恒量。

    网格身份（``identity``，:func:`mesh_identity` 的结果，正式入口对 CGNS 网格算好传来）：检查点和
    这一次都记了身份就比 ``sha256``，不同说明坐标或 1to1 连接变了，报配置错误；这一次有身份而
    检查点没记（旧文件），列进"没核对到的项"提示一句。内置网格没有坐标，不传。

    物性（gamma、Re、Ama、Ref_T、Pr）逐项和这一次的 ``params`` 比，不同报配置错误；检查点没记的
    列进"没核对到的项"。身份或物性对不上时给了 ``time.restart_allow_mismatch``（``args`` 上的
    ``restart_allow_mismatch``）才放行，并在启动提示里写明对不上的项。``report`` 给一个字典时，把
    这次放行的迁移写进去：``identity``（坐标或连接变了）和 ``physics``（对不上的物性名），另加
    ``representation_version``（检查点记的状态表示版本，没记是 ``None``）；启动函数拿它决定统计和
    补偿项怎么处理。

    多块的运行只有一块时，单块检查点的新旧写法
    都能续，核对见 :func:`_check_one_block`。

    报错分两类。``ConfigError``：这一次的输出会覆盖这张检查点、网格或物性对不上。``SetupError``：
    检查点读不了、给反了、自己前后不一致、场放不进这一次的内区。先核对网格和物性，再看场放不放得进。
    返回 ({块名: 起点}, t, step, 启动时要提示的事)。
    """
    from . import config, runtime_config
    from .errors import SetupError
    decoded_with_run = False
    try:
        # 旧式 cons_0..4 文件优先用它自己记的 gamma/Ama 解码（跨物性迁移时才对）；没记才退到这一次的物性
        meta, listed, fields = load_checkpoint(args.restart)
    except LegacyDecodeError:
        decoded_with_run = True
        try:
            meta, listed, fields = load_checkpoint(args.restart, params)
        except CheckpointError as exc:
            raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
    except CheckpointError as exc:
        raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
    try:
        step, t = restart_clock(meta)
    except CheckpointError as exc:
        raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
    if len(fields) == 1 and len(blocks) > 1:
        raise SetupError("cannot restart from the checkpoint: it is a single-block checkpoint, "
                         "a multi-block run can only restart from a multi-block checkpoint")
    if len(fields) != 1 and len(blocks) == 1:
        raise SetupError("cannot restart from the checkpoint: it is a multi-block checkpoint, a "
                         "single-block run can only restart from a single-block checkpoint")
    prefix = getattr(args, "out_prefix", None) or args.case
    clash = clobber_step(args.restart, args.out_dir, prefix, step)
    if clash is not None:
        raise runtime_config.ConfigError(
            f"the restart checkpoint {args.restart} would be overwritten by the file this run "
            f"writes at step {clash}"
            " (the step number in its file name is larger than the one it records); use another "
            "output directory, or move the checkpoint away")
    sizes = [(block.grid.ni, block.grid.nj, block.grid.nk) for block in blocks]
    problems, unchecked = check_mesh(
        meta, args.case, [(block.name, size) for block, size in zip(blocks, sizes)],
        listed["blocks"])
    recorded = meta.get("mesh")
    if isinstance(recorded, dict) and "format" in recorded:
        if recorded["format"] != "cgns":
            problems.append(f"mesh format differs: the checkpoint has {recorded['format']!r}, "
                            "this run has 'cgns'")
    recorded_identity = meta.get("mesh_identity")
    identity_problem = None
    if isinstance(recorded_identity, dict):
        if isinstance(identity, dict):
            if recorded_identity.get("sha256") != identity.get("sha256"):
                identity_problem = (
                    "mesh coordinates or connections differ: the checkpoint was written for another "
                    f"mesh (identity {str(recorded_identity.get('sha256'))[:12]}, this run "
                    f"{str(identity.get('sha256'))[:12]})")
        else:
            # 检查点记了身份，这一次没算（不是正式入口的调用）：不能悄悄不比
            unchecked.append("mesh coordinates and connections (this run computed no mesh identity)")
    elif identity is not None:
        # 这一次算得出网格身份，检查点没记（旧文件）：提示没核对到
        unchecked.append("mesh coordinates and connections")
    physics, changed = [], []
    for name in ("gamma", "Re", "Ama", "Ref_T", "Pr"):
        if name not in meta:
            unchecked.append(f"physical property {name}")
            continue
        value, mine = meta[name], getattr(params, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != mine:
            physics.append(f"{name} differs: the checkpoint has {value!r}, this run has {mine!r}")
            changed.append(name)
    if problems:
        raise runtime_config.ConfigError(
            "the restart checkpoint does not match the mesh of this run: " + "; ".join(problems))
    # 身份和物性对不上：默认报配置错误；给了 time.restart_allow_mismatch（有意迁移）才放行，并提示
    mismatches = []
    if identity_problem:
        mismatches.append(identity_problem)
    if physics:
        mismatches.append("physical properties differ: " + "; ".join(physics))
    if mismatches and not bool(getattr(args, "restart_allow_mismatch", False)):
        raise runtime_config.ConfigError(
            "the restart checkpoint does not match this run: " + "; ".join(mismatches)
            + "; give time.restart_allow_mismatch to continue anyway")
    if report is not None:
        report["identity"] = identity_problem is not None
        report["physics"] = changed
    start, changed, dtype, field_dtype = {}, [], None, None
    # 状态一律 FP32；two-float 模式下若检查点带 _lo（原始量低位），用 hi+lo 在 FP64 里重建守恒量
    # 再拆成 (hi, lo) pair
    from . import config as _config
    paired = _config.mode() == _config.MODE_TWO_FLOAT
    lo_fields = None
    if paired and has_lo(args.restart):
        try:
            lo_fields = load_lo(args.restart)
        except CheckpointError as exc:
            raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
        if lo_fields is not None and len(lo_fields) != len(fields):
            raise SetupError(
                "cannot restart from the checkpoint: it holds the pair low part of "
                f"{len(lo_fields)} block(s) but the field of {len(fields)} block(s)")
    lo_start = {}
    from .ana import invalid_point
    from . import turbulentModel
    # 湍流字段：运输量写回状态的运输行，mu_t 只读回、不回填。
    # 层流运行写的检查点没有这两样，读回是 None；带运输方程的模型没有这一项时提示一句。
    try:
        transport, mu_t_arrays, tur_info = load_turbulence(args.restart)
    except CheckpointError as exc:
        raise SetupError(f"cannot restart from the checkpoint: {exc}") from exc
    transport_notes = []
    if turbulence is not None:
        turbulence["mu_t"] = mu_t_arrays
        turbulence["transport"] = transport
        turbulence["model"] = (tur_info or {}).get("model")
        turbulence["recorded"] = tur_info is not None
    for index, (block, field) in enumerate(zip(blocks, fields)):
        dtype = np.float32
        field_dtype = field.dtype
        if len(blocks) == 1:
            inner = tuple(s.stop - s.start for s in block.grid.inner()[1:])
            if tuple(field.shape[1:]) != inner:
                raise SetupError(
                    "cannot restart from the checkpoint: the field does not fit the interior of "
                    "this run, the interior shapes differ, "
                    f"the checkpoint has {field.shape[1:]}, this run has {inner}")
        bad = invalid_point(field)       # 坏状态进不了续算：NaN、Inf、ρ≤0、T≤0
        if bad is not None:
            raise SetupError(
                f"cannot restart from the checkpoint: the state of block {block.name} is invalid "
                f"{bad}; rho and T must be finite and positive")
        changed.append(field_dtype != dtype)
        own = np.array(block.cons0, dtype=dtype)
        # 只写前 5 个 Euler 分量：带输运方程的模型（SA 第 6 行、SST 第 6/7 行）状态是
        # nvars 行，而 rebuilt_conservative 交回的是 5 行，直接写整块会广播失败
        # 。
        # 运输行由下面按 _tur{块号} 恢复；没有那一项时留 cons0 的初场。
        inner = block.grid.inner()
        if lo_fields is not None:
            wide_prim = field.astype(np.float64) + lo_fields[index].astype(np.float64)
            wide = np.asarray(conservative_of(wide_prim, params), dtype=np.float64)
            hi5 = wide.astype(np.float32)
            lo5 = (wide - hi5.astype(np.float64)).astype(np.float32)
            own[(slice(0, 5),) + inner[1:]] = hi5
            lo_own = np.zeros_like(own)
            lo_own[(slice(0, 5),) + inner[1:]] = lo5
            lo_start[block.name] = lo_own
        else:
            own[(slice(0, 5),) + inner[1:]] = rebuilt_conservative(field, params, dtype)
        model = getattr(block.grid, "turbulence", None)
        names = turbulentModel.transport_names(model) if model else ()
        if names:
            if transport is None:
                transport_notes.append(
                    f"the checkpoint holds no turbulence transport quantities; the transport "
                    f"rows of block {block.name} start from this run's initial field")
            else:
                wanted = tuple(tur_info.get("transport") or ())
                if wanted != tuple(names):
                    raise SetupError(
                        "cannot restart from the checkpoint: it records the turbulence transport "
                        f"quantities {list(wanted)} but this run's model {model!r} has "
                        f"{list(names)}")
                array = np.asarray(transport[index], dtype=dtype)
                shape = (len(names),) + tuple(s.stop - s.start for s in inner[1:])
                if tuple(array.shape) != shape:
                    raise SetupError(
                        "cannot restart from the checkpoint: the turbulence transport quantities "
                        f"of block {block.name} have shape {tuple(array.shape)}, this run's "
                        f"interior is {shape}")
                own[(slice(5, 5 + len(names)),) + inner[1:]] = array
        start[block.name] = own
    # 读回的 mu_t 按 transport 同一口径核一遍：块数要对得上，每块要是本块内区的单行数组。
    # 它只读回、不回填（推进时每步由求解器自己算），但核过才敢说读回来的就是这一份运行的
    # 那几块——块数或形状对不上说明文件被改过，静默收下只会让下游拿错块的涡黏。
    mu_t_notes = []
    if mu_t_arrays is not None:
        if len(mu_t_arrays) != len(blocks):
            raise SetupError(
                "cannot restart from the checkpoint: the file holds the eddy viscosity of "
                f"{len(mu_t_arrays)} block(s), this run has {len(blocks)}")
        for block, array in zip(blocks, mu_t_arrays):
            shape = tuple(s.stop - s.start for s in block.grid.inner()[1:])
            if tuple(np.shape(array)) != shape:
                raise SetupError(
                    "cannot restart from the checkpoint: the eddy viscosity of block "
                    f"{block.name} has shape {tuple(np.shape(array))}, but the interior of "
                    f"this run is {shape}")
        biggest = max(float(np.max(np.abs(array))) for array in mu_t_arrays) if mu_t_arrays else 0.0
        mu_t_notes.append(
            f"the checkpoint holds the eddy viscosity of {len(mu_t_arrays)} block(s), "
            f"largest |mu_t| = {biggest:.6e}; it is read back for inspection only and is not "
            "written into the state (the solver computes mu_t every step)")
    messages = list(transport_notes) + mu_t_notes
    for item in mismatches:
        messages.append("accepted although it does not match, because time.restart_allow_mismatch "
                        "is set: " + item)
    if unchecked:
        messages.append("checkpoint does not record these items; not checked: "
                        + ", ".join(unchecked))
    if "format_version" not in meta:
        messages.append("the checkpoint predates the fixed checkpoint format (its _meta has no "
                        "format_version); it is read with the legacy rules")
    if decoded_with_run:
        messages.append("the older checkpoint records no gamma/Ama; its conservative variables "
                        "were converted with this run's physical properties")
    recorded_plan = meta.get("precision_plan")
    plan_changed = recorded_plan is not None and recorded_plan != config.precision_plan()
    if plan_changed:
        # 检查点记了策略就必须和这一次的一样才对得上表示；不一样只提示，不静默改精度
        messages.append(f"precision plan changed: the checkpoint was written with "
                        f"{recorded_plan!r}, this run is {config.precision_plan()!r}; "
                        f"the restarted values will change accordingly")
    if recorded_plan is None:
        # 旧检查点没记策略（它的策略未知）：这一次按 FP32 守恒状态重建，明说
        messages.append("the checkpoint records no precision plan (its plan is unknown); this run "
                        "rebuilds the FP32 conservative state")
    elif any(changed):
        messages.append(f"precision changed: the checkpoint is {field_dtype}, this run is {dtype}, "
                        f"the restarted values will change accordingly")
    recorded_state = meta.get("state_representation")
    if isinstance(recorded_state, dict):
        # 记下来的表示也核一遍：版本不是这一版读的那一版只提示；策略没变而表示变了
        # （记了表示、没记策略的检查点）同样提示
        mine = state_representation()
        if recorded_state.get("version") != 1:
            messages.append(f"state representation version {recorded_state.get('version')!r} in "
                            f"the checkpoint; this build reads version 1, the restarted values "
                            f"may differ")
        elif not plan_changed and recorded_state.get("state") not in (None, mine):
            messages.append(f"state representation changed: the checkpoint was written with "
                            f"{recorded_state.get('state')!r}, this run is {mine!r}; "
                            f"the restarted values will change accordingly")
    if report is not None:
        # 启动函数要沿用检查点里的补偿项时，先确认这份补偿表示是这一版读的那一版
        report["representation_version"] = (recorded_state.get("version")
                                            if isinstance(recorded_state, dict) else None)
    return start, float(t), int(step), messages, (lo_start if paired else None)


def state_representation() -> str:
    """这次运行的状态表示（写进检查点的 _meta.state_representation.state）：
    fp32+pair（two-float）、fp32（fp32-exact-coeff）。"""
    from . import config
    return "fp32+pair" if config.mode() == config.MODE_TWO_FLOAT else "fp32"


def turbulence_meta(model):
    """检查点 ``_meta.turbulence`` 那一节：模型名和运输量的行名。

    层流（``laminar``/``dns``）只记模型名，``transport`` 是空列表：没有运输量，也没有
    ``mu_t`` 数组可写。读回时按 ``transport`` 的行名核 ``_tur{块号}`` 的行数，不把一种模型的
    运输量当成另一种的（行名和行数必须对得上，混了不报错只算错）。
    """
    from . import turbulentModel
    return {"model": model, "transport": list(turbulentModel.transport_names(model))}


def checkpoint_meta(args, params, t, step, dt, viscous, mesh, ni=None, identity=None,
                    turbulence=None):
    """检查点 ``_meta`` 的内容（格式版本 1，见模块 docstring）：格式版本、时间、步号、步长、算例、
    格式、物性、粘性开关、导数的阶数、精度、精度策略、状态的表示、网格和网格身份。
    单块给 ``ni``（记作 ``N``）；多块不给。

    精度策略和状态的表示版本：``precision_plan`` 是
    这次运行生效的策略名，``state_representation`` 记状态的表示（FP64，还是 FP32 状态加一份
    FP32 补偿项）和它的版本号；续算按记下来的表示恢复，不静默改精度。
    ``identity`` 是 :func:`mesh_identity` 的结果（CGNS 网格）；内置网格没有坐标，给 ``None``。
    状态的表示按实际的状态 dtype 记（:func:`state_representation`）：整条链 FP32 的运行记 ``fp32``，
    不再记成 ``fp64``。
    ``turbulence`` 是 :func:`turbulence_meta` 的结果（用了湍流模型时给；层流也给，记成
    ``{"model": "laminar", "transport": []}``，下游读到它就知道 ``mu_t`` 全零）；不给就不写这一节，
    和加这一项以前写的文件一样。
    """
    from . import config
    meta = {"format_version": CHECKPOINT_FORMAT_VERSION,
            "t": t, "step": step, "dt": dt, "case": args.case,
            "scheme": args.scheme, "time_scheme": getattr(args, "time_scheme", "rk3"),
            "gamma": params.gamma, "Re": params.Re,
            "Ama": params.Ama, "Ref_T": params.Ref_T, "Pr": params.Pr,
            "viscous": bool(viscous), "vis_order": args.vis_order,
            "precision": config.precision_name(), "precision_plan": config.precision_plan(),
            "state_representation": {"version": 1, "state": state_representation()},
            "mesh": mesh, "mesh_identity": identity}
    if ni is not None:
        meta["N"] = ni
    if turbulence is not None:
        meta["turbulence"] = turbulence
    return meta


def save_npz(path, fields: dict, meta: dict | None = None, *, atomic: bool = False):
    """未压缩 npz 存档。fields: {name: ndarray}; meta 任意可 json 化对象。

    ``atomic=True``（切片文件用）先在同一个目录里独占建一个临时文件，写完、关掉才替换 ``path``：
    写到一半出错时不留下正式名字的坏文件，原来的文件也不动；清不掉临时文件时把它作为附注带上
    （``__notes__``）。
    """
    arrays = {k: np.asarray(v) for k, v in fields.items()}
    if meta is not None:
        arrays["_meta"] = np.frombuffer(
            json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    if not atomic:
        np.savez(path, **arrays)
        return
    handle, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)),
                                   prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)
    except BaseException as exc:
        try:
            os.remove(tmp)
        except OSError as cleanup:       # 清不掉：留下它在哪，不盖住真正的原因
            exc.add_note(f"the temporary file {tmp} could not be removed: {cleanup}")
        raise


def load_npz(path) -> tuple[dict, dict | None]:
    """读 npz，返回 (fields, meta)。_meta 若存在则解析为 dict 并从 fields 剔除。"""
    data = np.load(path)
    fields = {}
    meta = None
    for k in data.files:
        if k == "_meta":
            meta = json.loads(data[k].tobytes().decode("utf-8"))
        else:
            fields[k] = data[k]
    return fields, meta
