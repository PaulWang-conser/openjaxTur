"""`input.json` run configuration: read, validate, merge and derive the output prefix.

Rules:

- JSON only carries run parameters; mesh dimensions come from the CGNS file
  `VertexSize`, and multi-zone files are read by :mod:`multiblock`;
- precedence is program default -> JSON -> explicit command line;
- relative paths in JSON resolve against the config file directory; the output
  prefix is the mesh file stem.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .schemes import HYBRID_SCHEME

SCHEMES = ("UP7", "NND2", "MUSCL3", "WENO5", "WENO7", "MPWENO5", "MPWENO7", HYBRID_SCHEME)
VIS_ORDERS = ("CD6", "CD8")
# 精度模式：整条求解链固定 FP32，两种状态模式：
#   two-float        = 状态存 (hi, lo) pair，RK 组合用 pair 算术（缺省）
#   fp32-exact-coeff = 状态单 FP32，RK 系数用 pair 精确表示
PRECISION_PLANS = ("fp32-exact-coeff", "two-float")
DEFAULT_PRECISION_PLAN = "two-float"
# 时间推进：rk3（缺省，显式 SSP-RK3）或 dplur（隐式 BDF2/DP2M + 对角预条件数据并行松弛）
TIME_SCHEMES = ("rk3", "dplur")
# DPLUR 变体：dp2（缺省，论文式 (22)，对角与残差同为 Δt，大步长下内迭代更稳）或 dp2m（式 (25)，
# 对角 Δt/2、残差 Δt·L(U^p)，适合中小 CFL 或配 residual="cn"）
# 注：DPLUR 的默认变体取 dp2，理由见 docs/dplur-derivation.zh.md 第 9 节（长跑实测）
IMPLICIT_VARIANTS = ("dp2m", "dp2")
DEFAULT_IMPLICIT_VARIANT = "dp2"
# DPLUR 残差固定点：bdf2（缺省，论文式 (25)）或 cn（式 (24) 的严格残差）
IMPLICIT_RESIDUALS = ("bdf2", "cn")
# 湍流模型的合法取值（turbulentModel.MODEL_TABLE 的另一份，避免循环导入）。
# laminar/dns: mu_t ≡ 0；bl: 零方程 RANS；les-*: 亚格子模型族，每种一个名字
# （les-sm 是静态 Smagorinsky，les-dsm 是 Germano-Lilly 动态 Smagorinsky）。
TURBULENCE_MODELS = ("laminar", "dns", "bl", "les-sm", "les-dsm", "sa", "sst")
from .cases import CASE_NAMES

MESH_FORMATS = ("cgns",)
# boundary.inflow 的两个合法值：定常剖面（缺省）或数字滤波的湍流入口
INFLOW_MODES = ("profile", "digital_filter")


class ConfigError(ValueError):
    """配置字段、类型或来源冲突错误；消息自带 JSON 字段路径。"""


# section -> field -> (kind, argparse dest)
_SCHEMA = {
    "mesh": {
        "format": ("str", "mesh_format"),
        "file": ("path", "mesh"),
    },
    "physics": {
        "Re": ("number", "Re"),
        "Ama": ("number", "Ama"),
        "ref_t": ("number", "ref_t"),
        "pr": ("number", "pr"),
        "tw": ("number", "tw"),
        # 湍流模型（V1.1）：laminar / dns / bl / les。laminar 按 dns 处理
        # ，都是 mu_t ≡ 0、5 个守恒量；bl 是零方程模型、
        # les 是 Smagorinsky 亚格子模型，同样 5 个守恒量。
        "turbulence": ("str", "turbulence"),
        # 湍流 Prandtl 数，只进热传导项；缺省 0.9
        "prt": ("number", "prt"),
        # ---- 湍流初场----
        # 远场湍流强度 Tu = u'/U_inf（无量纲小数，0.001 = 0.1%），k_inf = 1.5*Tu^2。
        # 缺省 sqrt(1e-4/1.5) = 0.008165（Tu = 0.8165%，与原 k=1e-4 等价）。
        "sst_tu": ("number", "sst_tu"),
        # 远场涡黏比 R = (mu_t/mu)_inf。SST 用它反推 omega_inf = k_inf/(nu_inf*R)，
        # 缺省 3.0（SU2 的 FREESTREAM_NU_FACTOR 同一量级）。
        "sst_nu_ratio": ("number", "sst_nu_ratio"),
        # SA 的远场 nu_tilde/nu 比值，缺省 5.0。
        "sa_nu_ratio": ("number", "sa_nu_ratio"),
    },
    "boundary": {
        "wall_temperature": ("number", "boundary_wall_temperature"),
        "aoa": ("number", "boundary_aoa"),
        "aoss": ("number", "boundary_aoss"),
        # 远场是否保留网格文件给的单侧差分带（缺省 false = 关带）
        "farfield_band": ("bool", "boundary_farfield_band"),
        "inflow_profile": ("path", "inflow_profile"),
        "inflow": ("str", "boundary_inflow"),
    },
    "numerics": {
        "scheme": ("str", "scheme"),
        # 三段式混合差分的两个阈值 [θ1, θ2]（V1.1）：只对 scheme="hybrid-up7w7w5JAM" 有用，
        # 其他格式下不生效；缺省是论文的 [0.02, 0.1]（见 schemes.HYBRID_THETAS）
        "theta": ("pair", "theta"),
        "vis_order": ("str", "vis_order"),
        "viscous": ("bool", "viscous"),
        # 精度模式：two-float（缺省）或 fp32-exact-coeff
        "precision_plan": ("str", "precision_plan"),
        # 几何量（度量与面积系数）在设备上是否 FP64：缺省 false（全 FP32）
        "geometry_fp64": ("bool", "geometry_fp64"),
        # 持久化编译缓存：开了以后同一台机器、同一套配置第二次
        # 起省掉编译；地址缺省是 <output.dir>/jax-cache
        "compile_cache": ("bool", "compile_cache"),
        "compile_cache_dir": ("outpath", "compile_cache_dir"),
    },
    "time": {
        "dt": ("dt", "dt"),
        "end_time": ("number", "end_time"),
        "restart": ("restart", "restart"),
        "resetmean": ("bool", "resetmean"),
        # 续算时网格身份（坐标、1to1 连接）或物性和检查点对不上，默认报错；有意迁移时显式放行
        "restart_allow_mismatch": ("bool", "restart_allow_mismatch"),
        # 时间推进：rk3（缺省，显式 SSP-RK3）或 dplur（隐式 BDF2/DP2M + 对角预条件数据并行松弛）
        "scheme": ("str", "time_scheme"),
        # DPLUR 变体：dp2（缺省，论文式 (22)）或 dp2m（式 (25)）
        "implicit_variant": ("str", "implicit_variant"),
        # DPLUR 残差：bdf2（缺省，纯 BDF2 固定点）或 cn（式 (24) 严格残差，与 dp2m 的 Δt/2 对角匹配）
        "implicit_residual": ("str", "implicit_residual"),
        # DPLUR 参数：每次内迭代的松弛次数、每个物理步最多内迭代次数、收敛容差（式 (26)）
        "m_max": ("int", "m_max"),
        "p_max": ("int", "p_max"),
        "eps": ("number", "eps"),
    },
    "case": {
        "name": ("str", "case"),
    },
    "output": {
        "dir": ("outpath", "out_dir"),
        "kstep_show": ("int", "kstep_show"),
        "kstep_save": ("int", "kstep_save"),
        "kstep_check": ("int", "kstep_check"),
        "rolling_plt": ("bool", "rolling_plt"),
    },
    # 切片保存：N_coll 种切片，每种一份块号和区间
    "collection": {
        "N_coll": ("int", "collection_n"),
        "time_coll": ("number", "collection_time"),
        "stridecoll": ("int", "collection_stride"),
        "slices": ("slices", "collection_slices"),
    },
    # 时间平均：几步采一个样本、从什么时候开始采
    "statistics": {
        "istride": ("int", "statistics_stride"),
        "time_mean": ("number", "statistics_start"),
    },
    # 数字滤波的湍流入口：目标列文件、随机数种子、温度脉动的系数和来流速度
    "digitalfilter": {
        "target": ("path", "digitalfilter_target"),          # 目标列文件
        "seed": ("seed", "digitalfilter_seed"),              # 随机数种子（非负整数）
        "temperature": ("number", "digitalfilter_temperature"),  # chi，缺省 0.0
        "u0": ("number", "digitalfilter_u0"),                # 来流速度，缺省 1.0，必须大于 0
        "period": ("number", "digitalfilter_period"),        # 展向周期的物理长度，可选，必须大于 0
        "initial": ("number", "digitalfilter_initial"),      # 初场扰动的幅度系数，缺省 0.0（不叠）
    },
    # 多 GPU（块级并行）：用哪几张可见设备（缺省全部）和块到设备的分配
    # （自动 / 按 zone 顺序的列表 / 块名→设备下标的对象）。块名和可见设备数到装配时核。
    "parallel": {
        "gpus": ("gpus", "parallel_gpus"),           # 可见设备下标列表，如 [0, 1]
        "assign": ("assign", "parallel_assign"),     # "auto"、[0, 0, 1, 1] 或 {"Zone1": 0, ...}
    },
}

# Fields only apply to the listed case; any other case is an error to avoid silent ignores.
_CASE_SCOPE = {
    "mesh.file": {"external_flow"},
    "boundary.wall_temperature": {"external_flow"},
    "boundary.aoa": {"external_flow"},
    "boundary.aoss": {"external_flow"},
    "boundary.inflow_profile": {"external_flow"},
    "boundary.inflow": {"external_flow"},
    "digitalfilter.target": {"external_flow"},
    "digitalfilter.seed": {"external_flow"},
    "digitalfilter.temperature": {"external_flow"},
    "digitalfilter.u0": {"external_flow"},
    "digitalfilter.period": {"external_flow"},
    "digitalfilter.initial": {"external_flow"},
}

# parameter name -> JSON key
_DEST_KEYS: dict[str, list[str]] = {}
for _section, _spec in _SCHEMA.items():
    for _name, (_, _dest) in _spec.items():
        _DEST_KEYS.setdefault(_dest, []).append(f"{_section}.{_name}")

_JSON_KEY = {_dest: _keys[0] for _dest, _keys in _DEST_KEYS.items() if len(_keys) == 1}
_JSON_KEY.update({"specificboundary": "specificboundary"})


def _json_key(name: str, case: str | None) -> str | None:
    """JSON key for a parameter; ``case`` is unused but kept for callers."""
    del case
    keys = _DEST_KEYS.get(name)
    if not keys:
        return _JSON_KEY.get(name)
    return keys[0]


def origins(name: str, case: str | None = None) -> list[str]:
    """参数的各个入口：``"命令行 <选项>"``、``"JSON <键>"``，没有的那一边不列。

    命令行选项从 ``main.build_parser`` 的选项表反查，JSON 键从 ``_SCHEMA`` 反查。
    ``--no-viscous`` 是把参数关掉的开关，和它关掉的参数算同一个。
    """
    from . import main                  # main 引用本模块，只能在用到时再导入
    negatives = tuple(negative for negative, positive in main._NEGATIVE_FLAGS
                      if positive == name)
    options = [option for action in main.build_parser()._actions
               if action.dest in (name, *negatives) for option in action.option_strings]
    key = _json_key(name, case)
    return [text for text in ("CLI " + ", ".join(options) if options else "",
                              f"JSON {key}" if key else "") if text]


def where(name: str, case: str | None = None) -> str:
    """参数的出处：``<参数名>（命令行 <选项>，JSON <键>）``，只有一边有的只写那一边。"""
    listed = origins(name, case)
    return f"{name} ({', '.join(listed)})" if listed else name


def given_by(sources, name: str) -> str:
    """这个参数的值是哪一边给的：``"命令行给的"`` 或 ``"JSON 给的"``。

    ``sources`` 是 ``args.config_sources`` 那样的“参数名 → 来源”表。取的是缺省值、
    或者没有这张表时返回空串。
    """
    source = (sources or {}).get(name)
    if source == "cli":
        return "from CLI"
    return "" if not source or source == "default" else "from JSON"


def blame(sources, name: str, reason: str, case: str | None = None) -> str:
    """配置错误的原因加上出处：``<出处>：<原因>``，值的来源查得到时在后面注明。"""
    who = given_by(sources, name)
    return f"{where(name, case)}: {reason}" + (f" ({who})" if who else "")


@dataclass
class Config:
    """一份已校验的配置。从 JSON 文件读来的，``path`` 是那个文件；直接给出的字典没有路径。"""

    path: Path | None
    values: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)


def _check_string(value: Any, dotted: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{dotted} needs a non-empty string, got {value!r}")
    return value


def _check_number(value: Any, dotted: str, *, minimum: float | None = None,
                  maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{dotted} needs a number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError:                       # 10**400 这种合法的大整数转不成 float
        result = math.inf
    if not math.isfinite(result):
        raise ConfigError(f"{dotted} needs a finite number, got {value!r}")
    if minimum is not None and result < minimum:
        raise ConfigError(f"{dotted} cannot be less than {minimum:g}, got {result:g}")
    if maximum is not None and result > maximum:
        raise ConfigError(f"{dotted} cannot be greater than {maximum:g}, got {result:g}")
    return result


def _check_int(value: Any, dotted: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{dotted} needs an integer, got {type(value).__name__}")
    if value < minimum:
        raise ConfigError(f"{dotted} cannot be less than {minimum}, got {value}")
    return value


def _check_bool(value: Any, dotted: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{dotted} needs a boolean true/false, got {value!r}")
    return value


def _resolve_path(value: str, directory: Path, dotted: str, *, check: bool = True) -> str:
    """相对路径按配置文件目录解析，绝对路径原样返回。``check`` 为假时不核对文件在不在。"""
    path = Path(value)
    resolved = path if path.is_absolute() else (directory / path)
    resolved = Path(os.path.normpath(str(resolved)))
    if not check:
        return str(resolved)
    if not resolved.exists():
        raise ConfigError(f"file pointed to by {dotted} does not exist: {resolved}")
    if not resolved.is_file():
        raise ConfigError(f"{dotted} is not a regular file: {resolved}")
    return str(resolved)


def _resolve_out_dir(value: str, directory: Path, dotted: str = "") -> str:
    """输出目录允许尚不存在，启动时再创建。

    含 NUL 的路径在这里就报配置错误：``Path.mkdir()`` 遇到它抛的是不带键名的 ``ValueError``，
    留到启动时才炸说不出是哪个参数。
    """
    if "\x00" in value:
        raise ConfigError(f"{dotted or 'the path'} contains a NUL character: {value!r}")
    path = Path(value)
    resolved = path if path.is_absolute() else (directory / path)
    return str(Path(os.path.normpath(str(resolved))))


def _validate_value(kind: str, value: Any, dotted: str, directory: Path) -> Any:
    if kind == "str":
        return _check_string(value, dotted)
    if kind == "path":
        return _resolve_path(_check_string(value, dotted), directory, dotted)
    if kind == "restart":
        # 空字符串等于没给，和命令行的 --restart "" 一致。其余按 path 解析相对路径，但不在
        # 这里核对存在：命令行给了 --restart 时 JSON 的这一个不生效，合并以后只核对生效的那个
        return (None if value == "" else
                _resolve_path(_check_string(value, dotted), directory, dotted, check=False))
    if kind == "outpath":
        return _resolve_out_dir(_check_string(value, dotted), directory, dotted)
    if kind == "number":
        return _check_number(value, dotted)
    if kind == "int":
        return _check_int(value, dotted)
    if kind == "seed":
        # 随机数种子：0 <= seed < 2**32（jax 的 key 装不下更大的整数）；越界在这里就报
        # （带出处），语义检查不重复。负数同理。
        checked = _check_int(value, dotted, minimum=0)
        if checked >= 2 ** 32:
            raise ConfigError(f"{dotted} must be below 4294967296, got {checked}")
        return checked
    if kind == "bool":
        return _check_bool(value, dotted)
    if kind == "dt":
        if value is None:
            return None
        return _check_number(value, dotted, minimum=1.0e-15)
    if kind == "pair":
        # 混合格式的阈值 [θ1, θ2]：两个有限数，0 ≤ θ1 ≤ θ2（相等就是两档：θ ≤ θ1 用 UP7，θ > θ1 用 WENO5）
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ConfigError(f"{dotted} needs two numbers [THETA1, THETA2], got {value!r}")
        low, high = (_check_number(value[k], f"{dotted}[{k}]") for k in range(2))
        if low < 0.0 or low > high:
            raise ConfigError(f"{dotted} needs 0 <= THETA1 <= THETA2, got {value!r}")
        return (low, high)
    if kind == "slices":
        # 切片的列表：每项一种切片，七个键——块号从 0 起，i、j、k 的起止下标从 1 起的闭区间
        if not isinstance(value, list):
            raise ConfigError(f"{dotted} needs a list with one object per slice, got {type(value).__name__}")
        return tuple(_check_slice(item, f"{dotted}[{index}]") for index, item in enumerate(value))
    if kind == "gpus":
        # 可用设备：可见设备下标列表，非负、不重复、至少一个；上界（设备数）到装配时核
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{dotted} needs a list of device indices such as [0, 1], "
                              f"got {type(value).__name__}")
        if not value:
            raise ConfigError(f"{dotted} needs at least one device index")
        out = []
        for index, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ConfigError(
                    f"{dotted}[{index}] needs a non-negative integer, got {item!r}")
            out.append(int(item))
        if len(set(out)) != len(out):
            raise ConfigError(f"{dotted} lists a device more than once: {value!r}")
        return tuple(out)
    if kind == "assign":
        # 块到设备："auto"、按 zone 顺序的设备列表、或块名→设备下标的对象
        if isinstance(value, str):
            if value != "auto":
                raise ConfigError(
                    f'{dotted} needs "auto", a list [dev0, dev1, ...] in zone order or an '
                    f'object {{"Zone1": dev, ...}}, got {value!r}')
            return "auto"
        if isinstance(value, (list, tuple)):
            if not value:
                raise ConfigError(f"{dotted} needs at least one device index")
            out = []
            for index, item in enumerate(value):
                if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                    raise ConfigError(
                        f"{dotted}[{index}] needs a non-negative integer, got {item!r}")
                out.append(int(item))
            return tuple(out)
        if isinstance(value, dict):
            if not value:
                raise ConfigError(f"{dotted} needs at least one block entry")
            out = {}
            for key, item in value.items():
                if not isinstance(key, str) or not key:
                    raise ConfigError(f"{dotted} keys must be block (zone) names, got {key!r}")
                if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                    raise ConfigError(
                        f"{dotted}.{key} needs a non-negative integer, got {item!r}")
                out[key] = int(item)
            return out
        raise ConfigError(
            f'{dotted} needs "auto", a list of device indices or an object mapping zone '
            f"names to device indices, got {type(value).__name__}")
    raise AssertionError(f"unimplemented field type {kind}")


_SLICE_KEYS = ("iblk", "ib", "ie", "jb", "je", "kb", "ke")
#: collection 那一组的参数名 → JSON 键
_COLLECTION = {"collection_n": "N_coll", "collection_time": "time_coll",
               "collection_stride": "stridecoll", "collection_slices": "slices"}
#: statistics 那一组的参数名 → JSON 键
_STATISTICS = {"statistics_stride": "istride", "statistics_start": "time_mean"}
#: digitalfilter 那一组的参数名 → JSON 键
_DIGITALFILTER = {"digitalfilter_target": "target", "digitalfilter_seed": "seed",
                  "digitalfilter_temperature": "temperature", "digitalfilter_u0": "u0",
                  "digitalfilter_period": "period", "digitalfilter_initial": "initial"}


def _check_slice(item: Any, dotted: str) -> dict[str, int]:
    """``collection.slices`` 里的一项：恰好七个键，都是整数；块号不小于 0，下标不小于 1。"""
    if not isinstance(item, dict):
        raise ConfigError(f"{dotted} needs an object with {', '.join(_SLICE_KEYS)}, got {type(item).__name__}")
    unknown = sorted(set(item) - set(_SLICE_KEYS))
    missing = [key for key in _SLICE_KEYS if key not in item]
    if unknown or missing:
        raise ConfigError(f"{dotted} needs exactly {', '.join(_SLICE_KEYS)}; missing {missing}, unknown {unknown}")
    return {key: _check_int(item[key], f"{dotted}.{key}", minimum=0 if key == "iblk" else 1)
            for key in _SLICE_KEYS}


def _validate_applicability(values: dict[str, Any], case: str,
                            sources: dict[str, str] | None = None) -> None:
    """Whether the fields given in JSON apply to the effective case."""
    for dotted, allowed in _CASE_SCOPE.items():
        section, name = dotted.split(".")
        dest = _SCHEMA[section][name][1]
        if dest in values and case not in allowed:
            raise ConfigError(blame(
                sources, dest,
                f"{section}.{name} only applies to cases {sorted(allowed)}, currently "
                f"{case!r}", case))


def _semantic_checks(values: dict[str, Any], sources: dict[str, str],
                     fallback_case: str = "external_flow") -> None:
    """Field domains and case applicability checks."""
    case = values.get("case", fallback_case)
    if case not in CASE_NAMES:
        raise ConfigError(blame(
            sources, "case", f"case.name needs one of {CASE_NAMES}, got {case!r}"))
    if "scheme" in values and values["scheme"] not in SCHEMES:
        raise ConfigError(blame(
            sources, "scheme",
            f"numerics.scheme does not support {values['scheme']!r}; options: {SCHEMES}"))

    if "vis_order" in values and values["vis_order"] not in VIS_ORDERS:
        raise ConfigError(blame(
            sources, "vis_order",
            f"numerics.vis_order does not support {values['vis_order']!r}; options: {VIS_ORDERS}"))
    if "precision_plan" in values and values["precision_plan"] not in PRECISION_PLANS:
        raise ConfigError(blame(
            sources, "precision_plan",
            f"numerics.precision_plan does not support {values['precision_plan']!r}; "
            f"options: {PRECISION_PLANS}"))
    if "time_scheme" in values and values["time_scheme"] not in TIME_SCHEMES:
        raise ConfigError(blame(
            sources, "time_scheme",
            f"time.scheme does not support {values['time_scheme']!r}; options: {TIME_SCHEMES}"))
    if "implicit_variant" in values and values["implicit_variant"] not in IMPLICIT_VARIANTS:
        raise ConfigError(blame(
            sources, "implicit_variant",
            f"time.implicit_variant does not support {values['implicit_variant']!r}; "
            f"options: {IMPLICIT_VARIANTS}"))
    if "implicit_residual" in values and values["implicit_residual"] not in IMPLICIT_RESIDUALS:
        raise ConfigError(blame(
            sources, "implicit_residual",
            f"time.implicit_residual does not support {values['implicit_residual']!r}; "
            f"options: {IMPLICIT_RESIDUALS}"))
    if "eps" in values and not (values["eps"] > 0.0):
        raise ConfigError(blame(
            sources, "eps", f"time.eps must be a positive number, got {values['eps']:g}"))
    if values.get("time_scheme") == "dplur":
        if values.get("precision_plan") == "two-float":
            raise ConfigError(blame(
                sources, "precision_plan",
                "time.scheme=dplur keeps a single FP32 state; numerics.precision_plan=\"two-float\" "
                "is not supported (omit it or use \"fp32-exact-coeff\")"))
        if values.get("turbulence") in ("sa", "sst"):
            raise ConfigError(blame(
                sources, "turbulence",
                f"time.scheme=dplur supports only the five Euler equations; turbulence="
                f"{values['turbulence']!r} adds transport equations and is not supported yet"))
        if values.get("boundary_inflow") == "digital_filter":
            raise ConfigError(blame(
                sources, "boundary_inflow",
                "time.scheme=dplur does not support boundary.inflow=\"digital_filter\" yet"))
        if values.get("specificboundary"):
            raise ConfigError(blame(
                sources, "specificboundary",
                "time.scheme=dplur does not support a special boundary script yet"))

    fmt = values.get("mesh_format")
    if fmt is not None and fmt not in MESH_FORMATS:
        raise ConfigError(blame(
            sources, "mesh_format", f"mesh.format needs one of {MESH_FORMATS}, got {fmt!r}"))
    if fmt is None:
        values["mesh_format"] = "cgns"
        sources["mesh_format"] = "mesh.format (inferred)"
    if "mesh" not in values:
        raise ConfigError(blame(sources, "mesh", "mesh.format=\"cgns\" needs mesh.file"))
    missing = [k for k in ("boundary_wall_temperature",) if k not in values]
    if missing:
        raise ConfigError(f"external_flow is missing boundary parameters: {missing}")

    _validate_applicability(values, case, sources)

    # 切片保存：四个键要么都给，要么都不给；slices 的项数等于 N_coll。块号和区间对着块核在启动时做
    # （src/slices.py），那时才知道有几块、各块多大。
    given = [key for key in _COLLECTION if key in values]
    if given and len(given) < 4:
        raise ConfigError(blame(
            sources, "collection_slices",
            "collection needs N_coll, time_coll, stridecoll and slices together; missing "
            f"{[_COLLECTION[key] for key in _COLLECTION if key not in given]}"))
    if "collection_time" in values and values["collection_time"] < 0.0:
        raise ConfigError(blame(sources, "collection_time", "collection.time_coll cannot be negative"))
    if given and len(values["collection_slices"]) != values["collection_n"]:
        raise ConfigError(blame(
            sources, "collection_slices",
            f"collection.slices has {len(values['collection_slices'])} slice(s) but N_coll is "
            f"{values['collection_n']}"))

    # 时间平均：istride 和 time_mean 一起给，time_mean 不为负
    given = [key for key in _STATISTICS if key in values]
    if given and len(given) < 2:
        raise ConfigError(blame(
            sources, "statistics_stride",
            "statistics needs istride and time_mean together; missing "
            f"{[_STATISTICS[key] for key in _STATISTICS if key not in given]}"))
    if "statistics_start" in values and values["statistics_start"] < 0.0:
        raise ConfigError(blame(sources, "statistics_start",
                               "statistics.time_mean cannot be negative"))

    # 数字滤波的湍流入口：模式二选一；选了 digital_filter 就要目标和种子（一起给）
    # 加均值剖面。inflow 写 profile（或者不写）时，digitalfilter 这一组不生效、按层流剖面跑——
    # 留着不报错；模式
    # 写错才报错。temperature 和 u0 没给时不补缺省值，用的人自己 getattr（缺省 0.0 和 1.0）；
    # initial 同样。
    if "boundary_inflow" in values and values["boundary_inflow"] not in INFLOW_MODES:
        raise ConfigError(blame(
            sources, "boundary_inflow",
            f"boundary.inflow needs \"profile\" or \"digital_filter\", got "
            f"{values['boundary_inflow']!r}"))
    if values.get("boundary_inflow") == "digital_filter":
        missing = [key for key in ("digitalfilter_target", "digitalfilter_seed")
                   if key not in values]
        if missing:
            raise ConfigError(blame(
                sources, missing[0],
                "boundary.inflow=\"digital_filter\" needs digitalfilter.target and "
                "digitalfilter.seed together; missing "
                f"{[_DIGITALFILTER[key] for key in missing]}"))
        if "inflow_profile" not in values:
            raise ConfigError(blame(
                sources, "inflow_profile",
                "boundary.inflow=\"digital_filter\" needs the mean inflow profile "
                "boundary.inflow_profile: the digital-filter inlet fluctuates around it"))
    if "digitalfilter_u0" in values and values["digitalfilter_u0"] <= 0.0:
        raise ConfigError(blame(
            sources, "digitalfilter_u0",
            f"digitalfilter.u0 must be a positive number, got {values['digitalfilter_u0']:g}"))
    if "digitalfilter_period" in values and values["digitalfilter_period"] <= 0.0:
        raise ConfigError(blame(
            sources, "digitalfilter_period",
            f"digitalfilter.period must be a positive number, "
            f"got {values['digitalfilter_period']:g}"))
    if "digitalfilter_initial" in values and values["digitalfilter_initial"] < 0.0:
        raise ConfigError(blame(
            sources, "digitalfilter_initial",
            f"digitalfilter.initial cannot be less than 0, "
            f"got {values['digitalfilter_initial']:g}"))

    # 湍流模型（V1.1）：取值域；粘性关掉时 bl 没有意义，直接报错而不是静默把
    # mu_t 置零。laminar / dns 都是 mu_t ≡ 0，任何时候都合法。
    if "turbulence" in values and values["turbulence"] not in TURBULENCE_MODELS:
        raise ConfigError(blame(
            sources, "turbulence",
            f"physics.turbulence needs one of {TURBULENCE_MODELS}, "
            f"got {values['turbulence']!r}"))
    if values.get("turbulence") in ("bl", "les") and values.get("viscous") is False:
        raise ConfigError(blame(
            sources, "turbulence",
            f"physics.turbulence={values['turbulence']!r} needs the viscous terms, but "
            "numerics.viscous is false; the model adds an eddy viscosity to the molecular "
            "one, there is nothing to add to"))
    if "prt" in values and values["prt"] <= 0.0:
        raise ConfigError(blame(
            sources, "prt",
            f"physics.prt must be a positive number, got {values['prt']:g}"))

    # 湍流初场的三个键：都必须是正数。
    # R = (mu_t/mu)_inf 是 omega_inf = k_inf/(nu_inf*R) 的分母，取 0 会让初场发散，
    # 所以在这里挡住而不是在 sst_freestream_omega 里静默兜底。
    for _key, _label in (("sst_nu_ratio", "physics.sst_nu_ratio (mu_t/mu at freestream)"),
                         ("sst_tu", "physics.sst_tu (turbulence intensity u'/U_inf)"),
                         ("sa_nu_ratio", "physics.sa_nu_ratio (nu_tilde/nu at freestream)")):
        if _key in values and not (values[_key] > 0.0):
            raise ConfigError(blame(
                sources, _key,
                f"{_label} must be a positive number, got {values[_key]:g}"))

    # 多 GPU：手动分配的设备下标必须落在 parallel.gpus 里（gpus 没给时按全部可见设备，
    # 上界到装配时核）
    if "parallel_assign" in values and values["parallel_assign"] != "auto":
        assign = values["parallel_assign"]
        used = sorted(set(assign.values() if isinstance(assign, dict) else assign))
        if "parallel_gpus" in values:
            outside = [value for value in used if value not in values["parallel_gpus"]]
            if outside:
                raise ConfigError(blame(
                    sources, "parallel_assign",
                    f"parallel.assign uses device index(es) {outside} that are not in "
                    f"parallel.gpus {list(values['parallel_gpus'])}"))


def load_config(path: str | os.PathLike[str],
                case: str | None = None) -> Config:
    """读取并校验 JSON；错误信息包含具体字段路径。

    ``case`` 是显式命令行给出的算例名，用于 JSON 省略 ``case.name`` 的
    部分配置：适用范围按“最终生效的算例”判断。
    """
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise ConfigError(f"reading JSON config: {config_path}: config file not found")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(
            f"reading JSON config: {config_path}: not valid UTF-8 JSON: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"reading JSON config: {config_path}: cannot read: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"reading JSON config: {config_path}: top level must be an object")
    return _checked_config(raw, config_path.resolve().parent, case, config_path)


def config_from_dict(raw: Any) -> Config:
    """校验一份直接给出的配置字典，结构和 ``input.json`` 相同，相对路径按当前目录解析。

    库的 ``oj.load`` 收字典时走这里，配置可以直接写在脚本里，不用另存一个 JSON 文件。
    校验和报错与读文件的是同一套。
    """
    if not isinstance(raw, dict):
        raise ConfigError(f"top level of the config dict must be an object, got "
                          f"{type(raw).__name__}")
    return _checked_config(raw, Path.cwd().resolve(), None, None)


def _checked_config(raw: dict[str, Any], directory: Path, case: str | None,
                    path: Path | None) -> Config:
    """校验 ``raw``（顶层已是对象）：逐字段查类型和取值域，路径按 ``directory`` 解析。"""
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    declared: dict[str, str] = {}          # 参数名 → 先读到的 JSON 键；一个参数两个键时用

    allowed_top = set(_SCHEMA) | {"precision", "specificboundary"}
    unknown = sorted(set(raw) - allowed_top)
    if unknown:
        raise ConfigError(f"unknown top-level fields: {unknown}")

    # specificboundary 是顶层字符串（src/special_boundaries/ 下的脚本名，
    # 4.n 规格）：不走节→字段机制，单独解析。
    if "specificboundary" in raw:
        value = raw["specificboundary"]
        sources["specificboundary"] = "specificboundary"
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(blame(
                sources, "specificboundary",
                "specificboundary must be a string naming a script under src/special_boundaries/"))
        values["specificboundary"] = value.strip()

    # 先把每个字段登记成 (section, name, kind, dest, dotted, value)，查重后再校验值：
    # 一个参数有两个 JSON 键（inflow_profile），查重必须走在路径校验的前面，否则错键的
    # 值会先在路径解析时报错，把"两个键同时给了"这件事盖住。
    entries = []
    for section, spec in _SCHEMA.items():
        block = raw.get(section)
        if block is None:
            continue
        if not isinstance(block, dict):
            raise ConfigError(f"{section} needs an object, got {type(block).__name__}")
        unknown_fields = sorted(set(block) - set(spec))
        if unknown_fields:
            text = f"unknown fields: {[f'{section}.{u}' for u in unknown_fields]}"
            if section == "boundary" and "farfield" in unknown_fields:
                # 已取消的字段：给出改法，免得照着旧 input.json 改半天。boundary.inflow 那时
                # 一起取消，Step 7 起这个名字改选入口的模式（给成对象时在取值校验里另报）。
                text += ("; boundary.farfield was removed, and boundary.inflow no longer holds the "
                         "inflow fields (it now selects the inlet mode); use boundary.aoa, "
                         "boundary.aoss and boundary.inflow_profile (README 1.3)")
            if section == "time" and "end_step" in unknown_fields:
                # 只看 end_time：老配置里的 end_step = N 换成 end_time = N·dt
                steps, dt, end_time = block.get("end_step"), block.get("dt"), block.get("end_time")
                numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool)
                              for v in (steps, dt)) and dt > 0
                if numbers:                # 原来时间先到的，停的还是那个时间
                    earlier = isinstance(end_time, (int, float)) and not isinstance(end_time, bool)
                    target = min(steps * dt, end_time) if earlier else steps * dt
                    how = f"replace end_step = {steps} by end_time = {target:.12g}"
                else:
                    how = "replace end_step = N by end_time = N * dt"
                text += ("; time.end_step was removed, the run stops at end_time only: "
                         + how)
            raise ConfigError(text)
        for name, value in block.items():
            kind, dest = spec[name]
            entries.append((section, name, kind, dest, f"{section}.{name}", value))

    for _section, _name, _kind, dest, dotted, _value in entries:
        if dest in declared:
            raise ConfigError(
                f"{where(dest)}: {declared[dest]} and {dotted} both give this parameter; give only "
                f"one")
        declared[dest] = dotted

    for section, name, kind, dest, dotted, value in entries:
        sources[dest] = dotted
        try:
            if dest == "boundary_inflow" and isinstance(value, dict):
                # boundary.inflow 以前是来流的五个场，取消了；现在这个名字改选入口的
                # 模式。照着旧 input.json 写的，说清剖面文件的新去处。
                raise ConfigError(
                    "boundary.inflow no longer holds the inflow fields; it now selects the inlet "
                    "mode, \"profile\" or \"digital_filter\"; give the inflow profile file as "
                    "boundary.inflow_profile (README 1.3)")
            values[dest] = _validate_value(kind, value, dotted, directory)
        except ConfigError as exc:
            raise ConfigError(blame(sources, dest, str(exc))) from exc

    if "case" in values and values["case"] not in CASE_NAMES:
        raise ConfigError(blame(
            sources, "case",
            f"case.name must be one of {', '.join(CASE_NAMES)}, got {values['case']!r}"))

    _semantic_checks(values, sources, case or "external_flow")
    return Config(path=path, values=values, sources=sources)


def derive_prefix(mesh_file: str | None, case_name: str) -> str:
    """输出前缀：网格文件名去最后一个扩展名，否则算例名。"""
    if mesh_file:
        name = os.path.basename(str(mesh_file))
        prefix, _ = os.path.splitext(name)
        prefix = prefix.strip()
        if not prefix or prefix in (".", "..") or prefix.startswith(".") \
                or "/" in prefix or "\\" in prefix:
            raise ConfigError(f"cannot derive the output prefix from the mesh file name: "
                              f"{mesh_file!r}")
        return prefix
    if not case_name:
        raise ConfigError("a case name must be given as the output prefix when there is no mesh "
                          "file")
    return str(case_name)


def resolve_args(explicit: Mapping[str, Any], config: Config | None,
                 defaults: argparse.Namespace) -> argparse.Namespace:
    """合并 默认值 → JSON → 显式 CLI，并记录每个参数的来源。"""
    merged = dict(vars(defaults))
    sources = {key: "default" for key in merged}
    if config is not None:
        merged.update(config.values)
        sources.update({key: config.sources[key] for key in config.values})
    merged.update(explicit)
    sources.update({key: "cli" for key in explicit})

    given = {**(config.values if config is not None else {}), **explicit}
    _validate_applicability(given, merged.get("case", "external_flow"), sources)

    fmt = merged.get("mesh_format")
    if fmt is None:
        merged["mesh_format"] = "cgns"
        sources["mesh_format"] = "mesh.format (inferred)"
    if fmt not in MESH_FORMATS:
        raise ConfigError(blame(
            sources, "mesh_format", f"mesh.format needs one of {MESH_FORMATS}, got {fmt!r}"))
    if not merged.get("mesh"):
        raise ConfigError(blame(sources, "mesh", "mesh.format=\"cgns\" needs mesh.file"))
    if merged.get("case", "external_flow") not in CASE_NAMES:
        raise ConfigError(blame(
            sources, "case", f"case.name needs one of {CASE_NAMES}, got {merged.get('case')!r}"))
    if merged.get("resetmean") and not merged.get("restart"):
        raise ConfigError(blame(
            sources, "resetmean",
            "time.resetmean only applies to a restart: give time.restart"))
    if merged.get("restart_allow_mismatch") and not merged.get("restart"):
        raise ConfigError(blame(
            sources, "restart_allow_mismatch",
            "time.restart_allow_mismatch only applies to a restart: give time.restart"))

    case_name = merged.get("case", "external_flow")
    merged["out_prefix"] = derive_prefix(merged.get("mesh"), case_name)
    sources["out_prefix"] = "mesh.file" if merged.get("mesh") else "case.name"

    ns = argparse.Namespace(**merged)
    ns.config_path = str(config.path) if config is not None and config.path is not None else None
    ns.config_dict = config is not None and config.path is None
    ns.config_sources = sources
    return ns


def config_origin(args) -> str:
    """启动信息里 ``config=`` 那一项：配置文件的路径；配置是字典给的写 ``dict``；都没有
    （纯命令行）写 ``cli``。"""
    path = getattr(args, "config_path", None)
    return path or ("dict" if getattr(args, "config_dict", False) else "cli")
