# openjaxTur

[English](README.md) | 中文

`openjaxTur` 是一个基于 JAX 的可压缩 Navier–Stokes 方程有限差分求解器，支持结构化 CGNS 网格（单块或多块）。程序求解五个守恒变量，采用显式 SSP-RK3 时间推进、WENO / UP7 / 混合格式重构、CD6/CD8 粘性项导数，支持多种湍流与亚格子模型以及数字滤波湍流入口。

**V1.0.0 版本。** 当前范围：只支持 CGNS 网格（不提供内置网格；示例算例的网格由脚本生成）。多块网格会自动把各块分配到当前可见的多张 GPU 上；单 zone 网格仍在一张设备上运行。

## 主要特性与优势

- **多块 CGNS 网格**：支持单 zone 或多 zone，zone 之间 1 对 1 接口在每个 RK 阶段同步交换鬼胞，支持块内周期轴，曲线坐标度量由网格坐标自动计算。
- **通过 JAX 在 GPU 上运行**：全部求解核函数 jit 编译；单 zone 网格整步编成一个 jit，多块按阶段调度。多 GPU 机器上各块按拓扑邻接与负载均衡自动分到可见设备，每块的状态和核函数都留在自己的设备上。
- **格式丰富**：无粘 `UP7`、`NND2`、`MUSCL3`、`WENO5`、`WENO7`、`MPWENO5`、`MPWENO7` 以及混合格式 `hybrid-up7w7w5JAM`；粘性项 CD6/CD8 导数；几何量可选 FP64。
- **湍流与亚格子模型**：`laminar`（及 `dns`）、`bl`、`les-sm`、`les-dsm`、`sa`、`sst`。
- **湍流入口**：数字滤波入口（配合目标剖面），以及定常入口剖面、等温壁、远场与出口边界。
- **固定 FP32 求解链上的精度**：两种状态表示，`two-float`（默认，hi/lo pair）与 `fp32-exact-coeff`。
- **完整 I/O**：检查点（NPZ）、续算、时间平均、切片采集、滚动 Tecplot 输出。
- **Python 库接口**（`import openjaxTur.library as oj`），支持自定义边界函数和源项函数，特殊边条可直接写在 run 脚本里。

## 安装

依赖：Python 3.10+、JAX 0.4.30 及以上（CPU 或 CUDA）、NumPy、h5py、SciPy。求解器在 Linux 上使用 Python 3.11 与 JAX 0.4.30、0.4.38、0.10.2（CPU）验证过；标准 JAX 发行版没有 `jax.lax.fma` 时，`two-float` 路径会自动退回 Dekker 分裂。

```bash
pip install -e .
```

在 GPU 机器上先安装 CUDA 版 JAX（见 JAX 官方安装说明），再执行上面的命令。

本 README 中的命令均使用 bash 语法。Linux 原生环境可直接运行；Windows 用户请在 WSL 中运行。

## 快速开始

一次运行由 `input.json` 和一张 CGNS 网格描述：

```json
{
  "case": {"name": "external_flow"},
  "mesh": {"format": "cgns", "file": "case/les-dsm-df-hybrid/plate_df_4blk.cgns"},
  "boundary": {"wall_temperature": 1.9, "aoa": 0, "aoss": 0},
  "physics": {"Re": 635000, "Ama": 2.25, "ref_t": 169.44, "pr": 0.7, "prt": 0.9, "turbulence": "les-dsm"},
  "numerics": {
    "scheme": "WENO7", "viscous": true, "vis_order": "CD6",
    "precision_plan": "two-float"
  },
  "time": {"dt": 0.00033, "end_time": 12},
  "output": {"dir": "output", "kstep_show": 500, "kstep_save": 6000}
}
```

示例算例的网格（209 MB）不随仓库提交，运行前先生成：

```bash
python case/les-dsm-df-hybrid/make_plate_df_cgns.py --out case/les-dsm-df-hybrid/plate_df_4blk.cgns
```

命令行运行：

```bash
python -m openjaxTur.main --config input.json
```

程序会打印启动信息（设备、格式、精度策略、CFL 数），每隔 `kstep_show` 步打印每块的诊断行，每隔 `kstep_save` 步写出检查点 `<网格文件名主干>-istep-XXXXXXXX.npz`。每隔 `kstep_check` 步（默认 `1`，且显示/存盘/统计采样/切片/末步必检）还会检查各块内区物性（有限、rho>0、T>0）：出现 T≤0、密度非正或非有限数立即停算，把该步写成 `<前缀>-bad-istep-XXXXXXXX.npz` 后报 `runtime error (invalid state)` 退出。

可在 Linux 原生环境或 WSL 的 bash 里后台启动：

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
nohup python -u -m openjaxTur.main --config input.json > run.log 2>&1 &
```

### 多 GPU 运行

对于多块网格且 JAX 能看到多张设备时，各块自动分到可见 GPU 上：邻近块尽量留在同一张卡，各卡负载尽量均匀。分配最小化跨卡接口权重（接口点数），并约束最大/平均负载比不超过 1.2（链状排布的块切成连续几段）。每块的状态、two-float 低位、度量/面积系数、数字滤波入口和统计累加和都留在自己的设备上；块间鬼胞按设备合并为每张源卡一次 gather jit、每对跨卡设备一次连续 `jax.device_put` 搬运、每张目标卡一次融合卡内与跨卡写入的 apply jit。单块和单设备运行仍走原来的单 jit 路径。

- 启动信息会打印 `device-map=Zone1->gpu:0, ...`、`device-load=gpu:0=50.0%, ...` 和 `parallel=assign=auto gpus=[0, 1] cut-interfaces=1 cut-points=...`。
- 启动 Python 前可用 `CUDA_VISIBLE_DEVICES` 控制设备，或在 `input.json` 的可选 `parallel` 组里指定：`parallel.gpus` 是可用可见设备下标（缺省为全部可见设备），`parallel.assign` 是 `"auto"`（缺省）、按 zone 顺序的设备下标列表（如 `[0, 0, 1, 1]`）或块名到设备下标的对象（如 `{"Zone1": 0, "Zone2": 0, "Zone3": 1, "Zone4": 1}`）；手动给的下标必须落在 `parallel.gpus` 里（给了这个键时）。单块网格给 `parallel.*` 会报错、固定在一张设备上；只用一张设备或 `parallel` 只选一张卡时仍走单 jit 交换路径。
- 每个块必须能放进一张 GPU：单 zone 内部不做区域分解。
- 显存环境变量默认值：导入本包时会设 `XLA_PYTHON_CLIENT_PREALLOCATE=false`（按需分配，不启动就预占一大块）和 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`（BFC 池上限由可用显存的 75% 提到 95%），你自己已设了就不覆盖；两者一起设是因为只提高 FRACTION 而保留预分配时，JAX 启动会按 95% 一次性预留（12 GiB 卡上申请 11.34 GiB 直接失败）。要改就自己设任一变量；设了新名 `XLA_CLIENT_MEM_FRACTION` 时不再写旧名（两个同时出现 jaxlib 会报错）。
- 显存说明：初场 `cons0` 按 FP32 分配（x64 只为可选的 FP64 几何与诊断开着），预热用 `lower().compile()` 只编译整步 jit、不再拷一份状态空走一步，所以设备上不会多留一份 FP64 初场或预热的 `cons`/`lo` 副本。无粘右端项与粘性通量默认是两个分开的 jit（见 `multiblock._FUSED_RHS`）：融合内核实测峰值更高（10.14M 点 8440 → 7637 MiB），数值与每步耗时相同。湍流模型回调里的场（mu_t、delta、metrics、壁面距离）都按 FP32 存，避免粘性通量链被抬成 FP64；`test_filter` 改用切片+拼接代替 `moveaxis + pad`，减少临时数组。
- 连续推进时多卡结果与相同网格和配置的单设备运行逐位一致；从检查点续算的结果在舍入误差内一致。

## 配置参考

除注明必填外均为可选；命令行选项优先于 JSON 中的值。

| 配置组 | 键 |
|---|---|
| `case` | `name`（`external_flow`，唯一算例名） |
| `mesh` | `format`（`cgns`）、`file`（CGNS 路径，必填） |
| `boundary` | `wall_temperature`（必填，> 0）、`aoa`、`aoss`（度）、`farfield_band`（布尔）、`inflow`（`profile` 或 `digital_filter`）、`inflow_profile`（网格有 BCInflow 面时必填） |
| `physics` | `Re`、`Ama`、`ref_t`（默认 288.15 K）、`pr`（0.7）、`prt`（0.9）、`turbulence`、`sst_tu`、`sst_nu_ratio`、`sa_nu_ratio` |
| `numerics` | `scheme`、`theta`（混合格式的 `[θ1, θ2]`）、`viscous`、`vis_order`（`CD6`/`CD8`）、`precision_plan`（`two-float`/`fp32-exact-coeff`）、`geometry_fp64`、`compile_cache`、`compile_cache_dir` |
| `time` | `dt`（必填）、`end_time`、`restart`、`resetmean`、`restart_allow_mismatch` |
| `output` | `dir`、`kstep_show`、`kstep_save`、`kstep_check`、`rolling_plt` |
| `statistics` | `istride`、`time_mean` |
| `collection` | `N_coll`、`time_coll`、`stridecoll`、`slices` |
| `digitalfilter` | `target`、`seed`、`temperature`、`u0`、`period`、`initial` |
| `parallel` | 仅多块网格：`gpus`（可见设备下标，缺省全部可见设备）、`assign`（`"auto"`、按 zone 顺序的设备下标列表，或块名到下标的对象） |

常用命令行选项：`--config`、`--mesh`、`--cgns-zone`、`--dt`、`--end-time`、`--scheme`、`--Re`、`--Ama`、`--ref-t`、`--turbulence`、`--vis-order`、`--viscous`/`--no-viscous`、`--kstep-show`、`--kstep-save`、`--kstep-check`、`--restart`、`--out-dir`、`--rolling-plt`、`--geometry-fp64`。完整列表见 `python -m openjaxTur.main --help`。

## 网格与边界约定

- CGNS 网格有一个或多个 zone，每个 zone 是一个块；zone 之间的 1 对 1 连接作为接口（每个 RK 阶段交换鬼胞），支持块内周期轴。
- `flux_scale` 是 WENO 格式 epsilon 的参考尺度，在启动时按等价单块全局顶点数自动计算：单 zone 用自己的顶点数，多 zone 用网格旁记 `<mesh>.json` 里的 `global_vertices`，每个方向取另外两轴 `(N - 1)` 的乘积。
- `boundary.inflow = "digital_filter"` 时必须给 `digitalfilter.target` 和 `digitalfilter.seed`，入口在 `boundary.inflow_profile` 附近脉动。

### CGNS 边条映射

面类型由 CGNS 的 `BCType`（SIDS 名称）确定，不支持的边条类型在读网格时直接拒绝。

| CGNS BCType | 求解器类型 | 处理方式 |
|---|---|---|
| `BCWall` | `wall` | 无滑移等温壁，壁温取 `boundary.wall_temperature`；鬼层清零，开单侧差分带 |
| `BCFarfield` | `farfield` | 远场，来流方向由 `boundary.aoa` / `boundary.aoss` 定；默认开带，`boundary.farfield_band` 可关 |
| `BCExtrapolate`、`BCOutflow`、`BCOutflowSubsonic` | `outflow` | 零梯度外推；开单侧差分带 |
| `BCOutflowSupersonic` | `nonreflecting` | 无反射出口（边界内点只保留一半分裂通量差） |
| `BCInflow` | `inflow` | 定常入口剖面取 `boundary.inflow_profile`；`boundary.inflow = "digital_filter"` 时为数字滤波入口 |
| `BCSymmetryPolar` | `periodic` | 块内周期轴，必须成对出现 |

zone 之间的接口不是物理边界：由 CGNS 的 1 对 1 连接（`GridConnectivity1to1_t`）识别，由求解器自动交换鬼胞。单个 zone 内部还可以有块内周期面（`BCSymmetryPolar` 成对），任意轴都可以。

### 在 run 脚本里加特殊边条

CGNS `BCType` 表里没有的边界（吹吸、运动壁、局部加热等），通过库接口传入一个 Python 回调函数。回调在每个 RK 阶段的常规边界处理之后调用，每块一次，拿到的 `q` 是守恒量（带鬼胞，形状 `(5, nk+8, nj+8, ni+8)`），`info` 是本块的网格信息：

```python
import jax.numpy as jnp
from openjaxTur import library as oj

XB, XE, ZB, ZE, AW = 0.5, 1.0, 0.0, 0.175, 0.02

def blow_suction(q, info):
    # 只处理带 j- 壁面的块。
    if info.faces.get("j-") != "wall" or info.coords is None:
        return q
    x = jnp.asarray(info.coords["x"])          # 内区 (nk, nj, ni)
    z = jnp.asarray(info.coords["z"])
    xw, zw = x[:, 0, :], z[:, 0, :]
    inside = (xw >= XB) & (xw <= XE) & (zw >= ZB) & (zw <= ZE)
    vn = AW * jnp.sin(2.0 * jnp.pi * (xw - XB) / (XE - XB)) \
            * jnp.sin(2.0 * jnp.pi * (zw - ZB) / (ZE - ZB))
    vn = jnp.where(inside, vn, 0.0)
    kz, jy, ix = info.edge("j-")               # 壁面点
    rho_w = q[0, kz, jy, ix]
    v = vn[:, None, :].astype(q.dtype)
    q = q.at[1, kz, jy, ix].set(0.0)
    q = q.at[2, kz, jy, ix].set(rho_w * v)     # 法向动量
    q = q.at[3, kz, jy, ix].set(0.0)
    q = q.at[4, kz, jy, ix].add(0.5 * rho_w * v * v)
    return q

case = oj.load("input.json")
final = oj.run(case, boundary=blow_suction)
```

回调规则：

- 签名固定为 `boundary(q, info)`，返回值形状、dtype 必须和 `q` 相同。只有物理面窗口（边界点一层和外侧鬼层）里的改动生效，改内区或接口会被丢弃。
- `info` 是 `openjaxTur.boundary.MeshInfo`：`info.faces` 是六个面到类型的映射（`"wall"`、`"farfield"`、`"outflow"`、`"inflow"`、`"periodic"`、`"interface"`）；`info.coords` 是内区坐标 `x`、`y`、`z`（形状 `(nk, nj, ni)`）；`info.inner`、`info.ghosts(side)`、`info.edge(side)` 给下标切片；`info.position` 是本块在等价整块里的窗口（旁记没记位置时为 `None`）。
- 回调每块每 RK 阶段调用一次，按块顺序；会被 JAX 追踪编译，里面只能做数组运算，不能按数组值做 Python 分支。
- 不传回调时库接口和命令行结果一致；传了回调就走库接口路径（`oj.run` / `oj.steps`）。

同样的机制也可以写成 `src/openjaxTur/special_boundaries/` 下的脚本：在 `input.json` 里写 `"specificboundary": "blow_suction_wall.py"`（或命令行 `--specificboundary blow_suction_wall.py`）。脚本必须定义 `build_special_boundary(case)`，返回带 `bc_apply(q, info)` 的对象，收到的 `case` 是 `{"blocks": {"iblk0": info, ...}, "params": params}`。完整示例见 `src/openjaxTur/special_boundaries/blow_suction_wall.py`。

## 输出文件

- `<前缀>-istep-XXXXXXXX.npz`：检查点，含每块原始变量（rho、u、v、w、T）和元数据，`--restart` / `time.restart` 使用。
- `<前缀>-bad-istep-XXXXXXXX.npz`：每步物性检查（T≤0 / rho≤0 / 非有限）触发时的现场快照，格式同检查点（含 `_loN`、`_mu_tN`），不占正常检查点序号。
- `<前缀>_FILEm.npz`：时间平均场，统计有样本后在存盘步写出。
- `<前缀>-slice-<种类号>.bin` + `.json`：配置了 `collection` 时的切片数据与索引（裸二进制追加，`np.memmap` 读取）。
- `<前缀>-field.plt`：开启 `output.rolling_plt` 时的滚动 Tecplot 二进制输出。

## 库用法

```python
from openjaxTur import library as oj

case = oj.load("input.json")
final = oj.run(case)          # {"iblk0": array, "iblk1": array, ...}

for step, t, field in oj.steps(case):
    ...
```

`oj.load` 也接受与 `input.json` 结构相同的字典。`oj.run(case, boundary=fn)` 挂载用户边界函数 `fn(q, info)`，每块每阶段调用一次；单块网格可用 `oj.run(case, source=fn)` 加源项 `fn(q, info)`，返回守恒量增量。`info` 带 `coords`、`faces`、`inner`、`ghosts(side)`、`edge(side)` 和 `position`。

## 仓库结构

```
src/openjaxTur/        求解器包
  runner.py            启动：网格校验、装配、续算、CFL 报告、预热
  advance.py           时间循环：推进、显示、检查点、统计、切片
  multiblock.py        拓扑、块装配、鬼胞交换、RK 阶段编排
  device_assign.py     按拓扑邻接与负载的块到设备分配
  boundary.py          边界条件与鬼层填充
  solver.py            无粘右端项、SSP-RK3、CFL 报告
  viscous.py           粘性通量与散度
  schemes.py           重构格式、混合切换、分裂热力学
  fluxsplit.py         通量分裂（Steger-Warming、Roe、HLLC、AUSMPW）
  turbulentModel.py    湍流与亚格子模型
  digitalfilter.py     数字滤波湍流入口
  mesh.py              CGNS 读取、边界条件映射、FaceBoundary 与曲线度量
  io.py                检查点读写、续算校验
  runtime_config.py    input.json 解析、校验与命令行合并
  main.py              命令行入口
  library.py           Python 库接口
  statistics.py        时间平均
  slices.py            切片采集
  tecplot.py           滚动 Tecplot 输出
  twofloat.py          two-float 算术辅助
  special_boundaries/  用户边界脚本
  utils/               求解链之外的辅助工具（见下）
case/                  示例算例（网格生成脚本、参考数据、结果图）
docs/                  方法与格式说明
examples/              最小示例配置
```

## 工具脚本（`openjaxTur.utils`）

`src/openjaxTur/utils/` 下的脚本不在求解链上，在仓库根目录按模块运行（或先 `pip install -e .`）：

| 模块 | 用途 |
|---|---|
| `clbl` | 可压层流平板边界层逐站推进（CLBL 的 Python 转写），写出入口剖面 `y rho u v T` |
| `wall_jets` | 壁面射流边界回调（`sine_jet`、`pressure_jet`、`jets`），交给 `oj.run(case, boundary=...)` |
| `digital_filter.make_target` | 从 Fluent 壁法向剖面生成数字滤波入口的 target 与入口剖面文件（使用同目录的 STREAmS `database_bl.dat`，已加入 `.gitignore`；来源与下载地址见 `src/openjaxTur/utils/digital_filter/README.md` 1.1 节） |
| `exact_riemann` | Sod 激波管问题的 Riemann 精确解（验证用） |
| `velocity_transforms` | 从切片计算 Griffin (2021) 系列速度变换，写 Tecplot ASCII `.dat` |
| `reynolds_stress` | 从切片计算密度加权雷诺应力（雷诺脉动），写 Tecplot ASCII `.dat` |
| `npz_to_plt` | 检查点 `.npz` 转 Tecplot 二进制 `.plt`（每块一个 zone） |
| `profile_common` | 剖面工具共用的切片平均与壁面法向导数 |
| `tecplot_dat` | 剖面工具用的 Tecplot ASCII `.dat` 写出器（POINT 格式） |

两个剖面工具读取切片（`<前缀>-slice-<种类号>.bin/.json`）和 CGNS 网格，做时间与展向平均，
每个切片站写一个 ordered zone：

```bash
python -m openjaxTur.utils.velocity_transforms --mesh mesh.cgns --out-dir output \
    --prefix <prefix> --re 635000 --ama 2.25 --ref-t 169.44 --pr 0.7 --out velocity_transforms.dat
python -m openjaxTur.utils.reynolds_stress --mesh mesh.cgns --out-dir output \
    --prefix <prefix> --re 635000 --ama 2.25 --ref-t 169.44 --pr 0.7 --out reynolds_stress.dat
python -m openjaxTur.utils.npz_to_plt --mesh mesh.cgns \
    --npz output/<prefix>-istep-00006000.npz --out field.plt
```

`velocity_transforms` 用 Favre 平均速度和壁面法向非均匀网格上的 5 点 Lagrange 导数计算
Van Driest、Trettel-Larsson (Eq. 2)、quasi-equilibrium (Eq. 1)、总应力 (Eq. 4)、
常剪应力 (Eq. 5)、Zhang 2012 与 HLPP 2023。
`reynolds_stress` 用雷诺脉动 `u' = u - u_bar`（不是 Favre 脉动），按
`rho_bar <u_i' u_j'> / (rho_w u_tau^2)` 标度。

## 示例算例

`case/les-dsm-df-hybrid/` 是一个完整的 Ma 2.25 平板 LES 算例：`input.json`、网格生成脚本
`make_plate_df_cgns.py`、速度变换与雷诺应力 `.dat` 剖面、文献与 DNS/SST 参考数据，以及对比图和
截面云图。209 MB 的网格和 349 MB 的末态 `.plt` 不随仓库提交：网格用脚本生成，`.plt` 用
`openjaxTur.utils.npz_to_plt` 从末态检查点生成。详见该目录下的 `README.md`。

## 验证与测试

```bash
pytest tests/
```

## 开发情况

V1.0 整套代码开发耗时约一个月，借助 AI 编程代理完成。整个开发过程 token 消耗约 68 亿（含缓存读取：输入约 2.24 亿、输出约 2300 万、缓存读取约 65.7 亿，共 121 个会话、181 小时活跃时长）。其中大部分用的是免费模型，因此实际花费低于 50 美元（同一用量按标价计远高于此）。

## 致谢

感谢 GPT、TRAE、GLM、DeepSeek 在开发过程中提供的 AI 编程协助，同时感谢以下开源项目：

- [OpenCFD-IMECH](https://github.com/OpenCFD-IMECH)：中国科学院力学研究所的高精度 CFD 程序 OpenCFD，本项目的数值方法、边界处理和验证算例均以其为参照。
- [the-very-pulse-of-that-machine](https://github.com/the-very-pulse-of-that-machine)：感谢好友。

感谢 [ouyangjiahong26](https://github.com/ouyangjiahong26)：Linux / JAX 兼容性修复和第一版块级多 GPU 运行时（PR #5、#6）。

感谢 [zhanghongfeix](https://github.com/zhanghongfeix)：多 GPU 交换融合、冗余边界交换跳过和设备隔离优化（PR #11）。

## 许可

MIT，见 [LICENSE](LICENSE)。
