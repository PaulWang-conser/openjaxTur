# openjaxTur

[English](README.md) | 中文

`openjaxTur` 是一个基于 JAX 的可压缩 Navier–Stokes 方程有限差分求解器，支持结构化 CGNS 网格（单块或多块）。程序求解五个守恒变量，采用显式 SSP-RK3 或可选的隐式 DPLUR/DP2M 时间推进、WENO / UP7 / UD7L / 混合格式重构、CD6/CD8 粘性项导数，支持多种湍流与亚格子模型以及数字滤波湍流入口。

**V1.1.5 版本。** 当前范围：只支持 CGNS 网格（不提供内置网格；示例算例的网格由脚本生成）。多块网格会自动把各块分配到当前可见的多张 GPU 上；单 zone 网格仍在一张设备上运行。1.1.5 版本新增隐式 DPLUR/DP2M 时间推进（含 SA/SST 输运、数字滤波入口与边界回调）、低耗散迎风格式 UD7L 与 WALE 亚格子模型，详见 [`docs/dplur-derivation.zh.md`](docs/dplur-derivation.zh.md) 及下文各节；v1.1.0 的 GPU 显存优化见 [v1.1.0 发布说明](https://github.com/PaulWang-conser/openjaxTur/releases/tag/v1.1.0)。

## 主要特性与优势

- **多块 CGNS 网格**：支持单 zone 或多 zone，zone 之间 1 对 1 接口在每个 RK 阶段同步交换鬼胞，支持块内周期轴，曲线坐标度量由网格坐标自动计算。
- **通过 JAX 在 GPU 上运行**：全部求解核函数 jit 编译；单 zone 网格整步编成一个 jit，多块按阶段调度。多 GPU 机器上各块按拓扑邻接与负载均衡自动分到可见设备，每块的状态和核函数都留在自己的设备上。
- **格式丰富**：无粘 `UP7`、`UD7L`、`NND2`、`MUSCL3`、`WENO5`、`WENO7`、`MPWENO5`、`MPWENO7` 以及混合格式 `hybrid-up7w7w5JAM`；粘性项 CD6/CD8 导数；几何量可选 FP64。
- **可选隐式时间推进**：`time.scheme="dplur"` 启用 BDF2/DP2M + 对角预条件数据并行松弛（DPLUR），支持大物理步长；单块整步 jit、多块宿主逐段调度，检查点保存 `U^{n-1}` 历史供续算。
- **湍流与亚格子模型**：`laminar`（及 `dns`）、`bl`、`les-sm`、`les-dsm`、`les-wale`、`sa`、`sst`；`les-wale` 为 WALE 模型（Nicoud & Ducros 1999，Cw=0.325，近壁 ν_t～y³、纯剪切流为零，默认壁面层置零）。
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

## 显存与网格规模上限

### 导入时设置的默认值

导入 `openjaxTur` 时会在创建任何设备之前设置两个 JAX 环境变量，你自己已经设过就不覆盖：`XLA_PYTHON_CLIENT_PREALLOCATE=false`（按需分配，不启动就预占一大块）和 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`（BFC 池上限由可用显存的 75% 提到 95%）。两者必须一起设：只提高 FRACTION 而保留预分配时，JAX 启动会按 95% 一次性预留（12 GiB 卡上申请 11.34 GiB，报 `CUDA_ERROR_NOT_READY` 失败）。在 shell 里设任一变量即可覆盖默认；设了新名 `XLA_CLIENT_MEM_FRACTION` 时不再写旧名 `XLA_PYTHON_CLIENT_MEM_FRACTION`（两个同时出现 jaxlib 会报错）。

### 常驻量与临时量

每个网格点常驻的是守恒量（5 行 FP32）、two-float 低位（缺省 `two-float` 档再加 5 行 FP32），以及每块的度量与面积系数（9 个 FP32 场，`geometry_fp64=true` 时为 9 个 FP64 场）。折合约每点 40–80 字节常驻数据。峰值几乎全部来自临时量：单阶段 jit 里的分裂通量与重构缓冲、12 平面的粘性通量 `Ev`，以及 RK 各阶段的状态。

以下数据用进程内 `jax.local_devices()[0].memory_stats()` 的 `peak_bytes_in_use` 测量，默认环境（`XLA_PYTHON_CLIENT_PREALLOCATE=false`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`）。

### 参考配置与实测峰值

参考机器：单张 12 GiB 消费级 GPU（RTX 5070 Ti Laptop，12227 MiB，WSL2）。参考配置：均匀盒子 DNS（mu_t = 0）、`scheme=WENO7`、`vis_order=CD6`、`precision_plan=two-float`、固定 `dt`、3 步。

| 网格 (nx x ny x nz) | 点数 | 块数 | 峰值 | 结果 |
|---|---|---|---|---|
| 600x22x768 | 10.14M | 1 | 6058 MiB（WENO7），5820 MiB（hybrid） | 可跑 |
| 660x26x832 | 14.28M | 4 | 6370 MiB | 可跑 |
| 668x26x840 | 14.59M | 4 | 6258 MiB | 可跑 |
| 680x26x864 | 15.28M | 4 | 6685 MiB | 可跑 |
| 700x28x896 | 17.56M | 4 | 7562 MiB | 可跑 |
| 720x28x912 | 18.39M | 4 | 7953 MiB | 可跑 |
| 740x28x928 | 19.23M | 4 | 8000 MiB | 可跑 |
| 760x30x960 | 21.89M | 4 | 9042 MiB | 可跑 |
| 800x32x1024 | 26.2M | 4 | — | OOM |

这张卡上的实际上限：默认 BFC 分配器下**约 21.9M 点**（4 块，每块约 5.5M 点）。单 zone 网格受单卡限制约 10–11M 点；多块网格能扩展是因为峰值按块算，不是全局。26.2M 点（4 块，每块约 6.5M 点）用 BFC 仍失败：步进 jit 需要一次性申请约 9.7 GiB 的大块，而此时前面的缓冲还在池里，分配器凑不出来。

这张卡上 DNS 参考配置的经验值：**单卡每百万点约 0.40–0.44 GiB** 峰值（17.56M：7562 MiB；21.89M：9042 MiB），另加每进程约 1.5–2 GiB 的几何、代码与池开销。上面测试中 4 块都在同一张卡上；当各块分到不同 GPU、每卡一块时，同一数值即按该块每百万点计。

### 湍流模型与多块

- 10.14M 单块 `les-dsm` 与 `sa`：峰值约 7.3–7.6 GiB，约 0.28–0.29 s/步。
- 10.14M 单块 `sst` 在默认 BFC 下仍 OOM（一次性要约 5.5 GiB）；`XLA_PYTHON_CLIENT_ALLOCATOR=platform` 可跑，但每步更慢。
- 4 x 48 GB 工作站（RTX 5880 Ada，hybrid-up7w7w5JAM + les-dsm + 数字滤波）：**250M 点**（每块约 62.5M 点，一块一卡）单步干净通过，platform 分配器下每卡峰值 45–47 GiB（见 issue #21 与 PR #22）。同样配置在旧的 75% BFC 池上限下只能到约 160–170M 点；新的 95% 默认值抬高了这一上限。

### 分配器怎么选

- **默认 BFC**（不设 `XLA_PYTHON_CLIENT_ALLOCATOR`）：每步最快，池上限由 `XLA_PYTHON_CLIENT_MEM_FRACTION` 控制（现在默认 0.95）。到上面那个实际上限之前都适用。
- **Platform**（`XLA_PYTHON_CLIENT_ALLOCATOR=platform`）：每个缓冲直接向 CUDA 申请，没有池上限和大块碎片，能触到真实 HBM 上限。10.14M 单块实测 A/B：BFC 266 ms/步，platform 340 ms/步（慢约 27%），峰值 9362 vs 8484 MiB（省约 9%）。只在差最后几 GiB 时用，不作默认。
- **`XLA_PYTHON_CLIENT_MEM_FRACTION`**：给显示/上下文留余地。这里默认 0.95；0.98–0.99 能再挤一点，但 BFC 池增长可能在大块上失败（见 issue #21）。
- `TF_GPU_ALLOCATOR=cuda_malloc_async` 在 26.2M 上实测没有帮助。

### 分块大小与余量

- 每个块必须放进一张 GPU；单 zone 内部不做区域分解（issue #14）。
- 实测峰值会随分配器顺序和块边界波动 1–3 GiB，生产运行每卡留 1 GiB 以上余量。
- 块大小要均衡：峰值由最大的块决定；示例网格里出口块比内部块多一个 i 单元。
- 实用建议：这张 12 GiB 卡上此 DNS 配置每块控制在约 5.5M 点以内；宁可多切几块（4–8 块），不要放大单块。

### 与显存相关的设置与改动

- `multiblock._FUSED_RHS = False`（默认）：无粘右端项与粘性通量是两个分开的 jit。融合内核实测临时量更多（10.14M 单块在其他改动之前 8440 vs 7637 MiB），结果与每步耗时相同。
- 初场 `cons0` 按 FP32 分配（x64 只为可选的 FP64 几何与诊断开着）；单块预热用 `lower().compile()` 只编译整步 jit、不再拷一份状态空走一步，多块预热也不再复制 `cons`/`lo`。
- `viscous.cd_along_axis`（CD6/CD8）用切片+端点复制拼接代替 `moveaxis + pad`（逐位一致；单变量临时量 6.8 → 0 MiB）。
- 湍流回调把壁面距离、metrics、delta 和壁面掩码都留在 FP32，避免粘性通量链被抬成 FP64；`test_filter` 用切片代替 `moveaxis + pad`；FP32 保护下限用 `1e-30` 而不是 `1e-300`（后者在 FP32 下溢成 0）。
- 多块 lean 路径提前释放已用完的阶段缓冲，RK 前两阶段只返回高位，无粘右端项捐给粘性散度 jit 复用缓冲。

## 配置参考

除注明必填外均为可选；命令行选项优先于 JSON 中的值。

| 配置组 | 键 |
|---|---|
| `case` | `name`（`external_flow`，唯一算例名） |
| `mesh` | `format`（`cgns`）、`file`（CGNS 路径，必填） |
| `boundary` | `wall_temperature`（必填，> 0）、`aoa`、`aoss`（度）、`farfield_band`（布尔）、`inflow`（`profile` 或 `digital_filter`）、`inflow_profile`（网格有 BCInflow 面时必填） |
| `physics` | `Re`、`Ama`、`ref_t`（默认 288.15 K）、`pr`（0.7）、`prt`（0.9）、`turbulence`、`sst_tu`、`sst_nu_ratio`、`sa_nu_ratio` |
| `numerics` | `scheme`、`theta`（混合格式的 `[θ1, θ2]`）、`ud7l_diss`（UD7L 耗散系数，0=8 阶中心、1=7 阶迎风，缺省 0.5）、`viscous`、`vis_order`（`CD6`/`CD8`）、`precision_plan`（`two-float`/`fp32-exact-coeff`）、`geometry_fp64`、`compile_cache`、`compile_cache_dir` |
| `time` | `dt`（必填）、`end_time`、`restart`、`resetmean`、`restart_allow_mismatch`、`scheme`（`rk3`/`dplur`）、`implicit_variant`（`dp2m`/`dp2`）、`implicit_residual`（`bdf2`/`cn`）、`m_max`、`p_max`、`eps` |
| `output` | `dir`、`kstep_show`、`kstep_save`、`kstep_check`、`rolling_plt` |
| `statistics` | `istride`、`time_mean` |
| `collection` | `N_coll`、`time_coll`、`stridecoll`、`slices` |
| `digitalfilter` | `target`、`seed`、`temperature`、`u0`、`period`、`initial` |
| `parallel` | 仅多块网格：`gpus`（可见设备下标，缺省全部可见设备）、`assign`（`"auto"`、按 zone 顺序的设备下标列表，或块名到下标的对象） |

常用命令行选项：`--config`、`--mesh`、`--cgns-zone`、`--dt`、`--end-time`、`--scheme`、`--time-scheme`、`--implicit-variant`、`--implicit-residual`、`--m-max`、`--p-max`、`--eps`、`--Re`、`--Ama`、`--ref-t`、`--turbulence`、`--vis-order`、`--viscous`/`--no-viscous`、`--kstep-show`、`--kstep-save`、`--kstep-check`、`--restart`、`--out-dir`、`--rolling-plt`、`--geometry-fp64`。完整列表见 `python -m openjaxTur.main --help`。

### 时间推进：显式 SSP-RK3 与隐式 DPLUR / DP2M

默认 `time.scheme = "rk3"`（显式 SSP-RK3）。可选 `time.scheme = "dplur"` 启用双时间步 BDF2/DP2M + 对角预条件数据并行松弛（DPLUR）隐式推进，适合近壁粘性/声速刚性大、显式步长受稳定性限制的可压缩算例；推导与参数见 [`docs/dplur-derivation.zh.md`](docs/dplur-derivation.zh.md)。

- 隐式离散：`time.implicit_variant = "dp2"`（默认，论文式 (22)，对角与残差同为 `Δt`，大步长下内迭代更稳）或 `"dp2m"`（式 (25)，对角 `Δt/2`、残差 `Δt·L(U^p)`，适合中小 CFL 或配 `time.implicit_residual = "cn"`）；`time.implicit_residual = "bdf2"`（默认，固定点纯 BDF2）或 `"cn"`（式 (24) 的严格残差）。首个物理步、续算缺历史或网格/物性迁移后首步用一阶后向 Euler（BDF1）。实测：`dp2m + bdf2` 在 CFL≈0.9 的粗网格粘性算例上内迭代会停滞不收敛，`dp2 + bdf2` 与 `dp2m + cn` 稳定收敛；遇到 `runtime error (implicit solver)` 时可换默认 `dp2` 或收紧/放宽 `eps`。
- 内迭代：每个物理步最多 `time.p_max`（默认 20）次内迭代，每次 1 次空间残差 + `time.m_max`（默认 4）次数据并行松弛（不重算通量）；收敛判据 `mean(|δρ|)/ρ0 ≤ time.eps`（默认 `1e-5`，论文推荐 `1e-6`）。达到 `p_max` 仍未收敛报 `runtime error (implicit solver)`。
- 步长：`time.dt` 仍为必填固定步长；启动时照常报告对流 CFL 数，但不再受显式稳定域限制。
- 状态与精度：DPLUR 的状态与 δU 都用单 FP32（`fp32-exact-coeff`）；指定 `time.scheme="dplur"` 时自动切到该档，显式写 `numerics.precision_plan="two-float"` 会被拒绝。
- 计算路径：单块网格整步编成一个 jit（`lax.while_loop` 跑内迭代、`lax.fori_loop` 跑松弛）；多块网格按块在宿主端逐段调度，接口上 δU 只交换 1 层鬼胞（δU 缓冲只有 1 层鬼胞），粘性通量 `Ev` 仍走整层交换。
- 检查点与续算：DPLUR 运行的检查点额外保存每块上一物理步守恒量 `_hist{块号}`（内区，float32）；续算从它恢复 `U^{n-1}` 接着走 BDF2。从 RK3 检查点续算到 DPLUR 时没有可用历史，会提示并从 BDF1 起步。
- 数字滤波入口：支持 `boundary.inflow="digital_filter"`。每个物理步开头把入口状态推进两次 `Δt/2`（与 RK3 相同），内迭代全程用 `t^{n+1}` 的入口鬼层历史 prepare 数字滤波块；`implicit_residual="cn"` 的 `L(U^n)` 用 `t^n` 的 `inlet.history` 单独准备原始状态计算，不混时刻；步末交回新入口状态与温度非法标记（`χ≠0` 时照常检查）。检查点同时保存 `_df_vf/_df_history/_df_key` 与 `_hist{块号}`，续算恢复入口随机流与历史。
- 湍流模型：`laminar`/`dns`/`bl`/`les-sm`/`les-dsm`/`les-wale`/`sa`/`sst` 均可用。Euler 5 行的对角预条件用 `μ_eff = μ + μ_t`（涡黏由 `viscous_fluxes` 同一次计算顺带返回）；`sa`/`sst` 的输运方程（SA 1 行 ρν̃，SST 2 行 ρk、ρω）不并入 Euler 的 5 行耦合块，而是在同一个内迭代里各自用标量对角预条件与标量邻点松弛（分块对角）：输运残差取真实半离散 RHS（`tur_rhs(..., dt=None)`），对角含对流谱半径、运动扩散系数 `D_eff`（SA `(μ+ρν̃)/(σρ)`，SST `(μ+σμ_t)/ρ`）与破坏项 Patankar 负斜率（SA `2·Cw1·fw·ν̃/dw²`，SST `β*ω`/`βω`），壁面 `dw≤0` 层不推进；`μ_t` 每 p 次从当前 `U^p` 刷新；收敛判据同时要求密度与各输运行相对变化 ≤ `eps`。
- 边界回调与特殊边界脚本：支持库 `boundary(q, info)` 回调与 `specificboundary` 脚本。回调仍在每次 `prepare` 末尾按写权掩码生效；回调块全部物理面/块内周期面边界点上的 δU 置零（近似 Dirichlet），每次 `apply` 后 `prepare` 重新运行回调刷新边界值；多块在 `prepare` 后按 RK3 同样顺序做切口层同步 `sync` 再跨块交换；无回调时不增开销。
- 当前限制：无其它限制（显式 `two-float` 仍被拒绝，见上）。空间格式与粘性项口径与 RK3 完全相同（包括混合格式与曲线度量）。

### 低耗散迎风格式 UD7L

`numerics.scheme = "UD7L"` 选 7 阶迎风重构（与 `UP7` 同一模板）和 8 阶中心重构的线性混合，耗散由 JSON 参数 `numerics.ud7l_diss`（0～1，缺省 0.5；命令行不给）控制：`0` 为 8 阶中心（CD8），`1` 为 7 阶迎风（与 `UP7` 逐位相同），中间值在保持 7 阶精度的同时降低耗散。边界带沿用与 `UP7`/WENO 相同的通用 WENO5 单侧宏；其他格式不读 `ud7l_diss`，默认格式仍为 `WENO7`。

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

- `<前缀>-istep-XXXXXXXX.npz`：检查点，含每块原始变量（rho、u、v、w、T）和元数据，`--restart` / `time.restart` 使用；`time.scheme="dplur"` 时另含每块上一物理步守恒量 `_hist{块号}`（内区 float32）。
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
  multiblock.py        入口：放行校验、拓扑装配流程；兼容导出下列模块的全部名字
  topology.py          CGNS 区域拓扑校验与网格旁记
  exchange.py          块交换表与共线审计
  blocks.py            块装配、边界挂载、设备辅助
  kernels.py           RK3 内核与阶段编排
  dplur.py             DPLUR / DP2M 隐式推进内核
  device_assign.py     按拓扑邻接与负载的块到设备分配
  boundary.py          边界条件与鬼层填充
  solver.py            无粘右端项、SSP-RK3、DPLUR/DP2M 数学核、CFL 报告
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

感谢 [ouyangjiahong26](https://github.com/ouyangjiahong26)：Linux / JAX 兼容性修复和第一版块级多 GPU 运行时（PR #5、#6），以及多块阶段显存优化和壁面 LES 的 FP32 修复（PR #22）。

感谢 [zhanghongfeix](https://github.com/zhanghongfeix)：多 GPU 交换融合、冗余边界交换跳过和设备隔离优化（PR #11）。

## 许可

MIT，见 [LICENSE](LICENSE)。
