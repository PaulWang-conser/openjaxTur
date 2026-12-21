# openjaxTur 多 GPU 开发笔记

本目录用于多 GPU（块级并行）方案讨论、环境诊断和开发记录。正式实现放在
`src/openjaxTur/`，测试放在 `tests/`，本目录保存设计文档与试验脚本。

## 1. 目标与范围

- 目标：在单进程 JAX 下把多块 CGNS 网格的各块分配到多张 GPU 上并行推进；默认自动分配
  （邻近块尽量同卡 + 各卡负载均衡），支持手动指定块到卡的映射。
- 显存：每张 GPU 只持有分到它的块的状态、几何量、临时缓冲和编译执行；不能把全部块或
  编译/计算都堆在 GPU0。
- 数值：多 GPU 结果与单 GPU 逐位一致（每个块的计算指令不变，只改变数据所在设备和接口
  交换方式）。
- 范围外：不做单块内部的域分解（一个 CGNS zone 整体在一张卡上）；单块网格维持现有
  `whole_step` 单设备路径；不改动数值格式和精度策略。

## 2. 现有代码结构（与多 GPU 相关的部分）

> 注：原 `multiblock.py` 已拆为 `topology.py`（拓扑/旁记）、`exchange.py`（交换表）、
> `blocks.py`（块装配/设备辅助）、`kernels.py`（RK3 内核与调度）、`dplur.py`（DPLUR）和
> `multiblock.py`（入口与兼容导出）；下面引用的旧行号与部分 `multiblock.` 名字需按模块名对应。

- `multiblock.py`（现为入口与兼容导出层）：
  - `Topology` / `Interface`（`multiblock.py:76`、`111`）：块（zone）与 1-to-1 接口
    （`zone`、`donor_zone`、`points` 等）；块间邻接图可直接从 `Topology.interfaces` 得到。
  - `Block`（`multiblock.py:534`）：每块持有 `grid`、`coords`、`metrics`、`faces`、
    `execution`、`cons0` 等。
  - `Exchange`（`multiblock.py:512`）与 `exchange()`（`multiblock.py:1517`）：接口鬼胞
    交换表，`slots`/`sources` 是 (3, N) 下标；守恒量、`Ev`、θ 共用。
  - `BlockKernels`（`multiblock.py:1600`）：按块编译的 `prepare`、`rhs`、`flux`、`rhs_flux`
    （默认关闭，`_FUSED_RHS = False`）、`divergence_sum`、`q1d/q2d/q3d`，以及跨全部块的
    `swap`、`swap_ev`、`sync`、`theta_nodes`（`_plain_kernels` 里的 `mover`，`multiblock.py:2118`）。
  - `solve_step()`（`multiblock.py:2353`）：宿主端逐阶段调度：各块 prepare → 全块交换
    守恒量鬼胞 → 各块无粘 RHS / 粘性通量（默认走分开的 `rhs` + `flux`） → 全块交换 Ev →
    各块散度并累加 → 湍流/源项 → RK 组合。多块正式推进走这条宿主端路径（`lean=True`，
    第 2 步起开启 `prepared_input=True` 省去首阶段幂等的跨块守恒量交换）。
  - `whole_step()`（`multiblock.py:2592`）：只有单块（无接口）时把整个 `solve_step`
    编成一个 jit。
  - `_device_metrics()` / `_device_area()`（`multiblock.py:1871` / `1890`）：
    直接通过 `_to_device` 放一份度量/面积到块所属设备并缓存在 `built.device`（缓存键带设备）。
- `runner.py`：
  - `_start_multi()`（`runner.py:535`）：装配块、挂回调、编译、构造 `StartedRun`；
    单块走 `whole_step`，多块走 `solve_step`（`_pair_multi`，`runner.py:235`）。
  - `_device_line()`（`runner.py:447`）打印实际参与计算的块设备型号。
  - 续算起点（`runner.py:285` 附近）是 NumPy 留在主机上，按块直接上传到各自设备，不经设备 0。
- 构建阶段生成的设备数组：数字滤波 `Inlet`（`multiblock.py:827` 的 `mean_array`，
  `digitalfilter.py:132`）和 `initial_state` / `restore` 直接落在入口块所属设备上。
- 输出/统计：`io.py`、`statistics.py`、`slices.py`、`tecplot.py` 在主机侧按块做
  转换/汇总；`statistics.py:78` 的 `jnp.asarray(primitive)` 对设备数组保持原设备。
  实现时要逐项确认没有跨设备汇总到 GPU0。

结论：多块路径本来就是“宿主端按块调各块的 jit”，天然适合按块分卡——只要把每块的持久
数组放到它的设备、让每块 jit 在该设备执行，并把目前跨全部块的 `swap`/`sync`/`theta_nodes`
拆成按设备交换。

## 3. 显存与 XLA 设备放置

现状为什么会全堆在 GPU0：

- `jnp.asarray` / 未指定设备的数组创建默认放在 `jax.devices()[0]`（GPU0）；
- 目前 `swap`、`sync`、`theta_nodes` 都是“一块 jit 吃下全部块数组”，多设备下会被
  拉到一个设备上执行；
- 度量/面积缓存、数字滤波 `Inlet` 等也是在默认设备上建的。

方案：

1. 启动时用 `jax.devices()` 取可用设备（GPU 平台；尊重 `CUDA_VISIBLE_DEVICES` 的编号
   顺序），按分配表建立 `block -> device`。
2. 每块的持久数组统一放到分到的设备：`cons0`、`lo`、`_device_metrics`、
   `_device_area`、`Inlet`/数字滤波状态、统计累加器、切片/检查点缓冲等。
   `jax.device_put(x, device)` 即可；`jnp.zeros_like(q)` 会自动继承 `q` 的设备。
3. 每块的 jit 函数以该块设备上的数组为输入；XLA 在该设备上分配临时缓冲并执行，不在
   GPU0 上执行别的块的核。不要构造一个跨设备的大 jit。
4. 跨块交换拆分（只在使用 ≥2 个设备时走新路径，单卡保持现有 `mover` 单 jit 以保逐位
   和性能）：
   - 对每个目标块：把各接口段从供体块的内区切片读出；同设备的直接切；跨设备的用
     `jax.device_put(slice, dst_device)` 搬运；再在目标块设备上跑一个只写鬼胞的 jit。
   - 合并搬运：同一 (供体块 → 目标设备) 的多个接口段可以打包成一次 `device_put`；
     交换读的都是交换前快照，顺序无关。
   - `sync`（挂了回调时）和混合格式的 `theta_nodes`（一层鬼节点）用同一套交换机制。
   - 接口鬼层只是块的一个面，数据量远小于块体；初期用 `jax.device_put`（主机中转/PCIe）
     足够，后续有需要再评估 P2P/NCCL。
5. `XLA_PYTHON_CLIENT_PREALLOCATE=false`（README 已写）避免每张 GPU 启动即预占 75%
   显存；JAX 初始化仍会在每个可见 GPU 上建 CUDA context（约几百 MB），这是正常的，
   不代表模型放在 GPU0。不要设置 `CUDA_VISIBLE_DEVICES` 隐藏要用到的卡。
6. 编译：每块的 jit 首次在该块设备上编译/加载；`numerics.compile_cache` 仍可缓存 HLO
   编译产物（需验证多设备下缓存命中与逐位结果）。编译期常量数组（farfield、数字滤波
   plan 等）要落在对应设备上或作为设备数组参数传入，避免把 GPU0 上的数组带进别的设备的 jit。
7. 保存与诊断：检查点/统计/切片/plt 仍按块从各自设备拷回主机汇总，不改变文件格式；
   `_device_line` 改为打印多设备与分配摘要。

## 4. 块到 GPU 的分配

### 4.1 自动还是手动

建议：**默认自动，支持手动覆盖**。

- 自动：按拓扑邻接 + 块负载做图划分，满足“邻近块尽量同卡、每卡尽量均匀”；
- 手动：配置文件里显式给映射，用于调试、性能调优或固定布局；
- 两者都输出同一份 `block -> gpu` 分配表，后续放置/交换逻辑不区分来源。

### 4.2 自动分配算法（初版）

输入：块列表及每块网格尺寸 `(ni, nj, nk)`、`Topology.interfaces` 的接口段
（`points`）、目标 GPU 列表。

- 块负载：`w_b = (ni-1)*(nj-1)*(nk-1)`（内区单元数；也可按节点数 `ni*nj*nk` 或加鬼层
  后的显存估算加权，同一算例各块 nvars 相同，先用单元数）。
- 边权：块间每条接口 `e=(A,B)` 权重 `points_e * LAP * nvars`（跨卡时需要搬运的鬼层
  元素量），同一对块的多条接口段累加；块内自连接（`kind=SELF`）不计。
- 目标：最小化跨卡接口权重之和（主要），同时约束各卡负载均衡（如
  `max_load / mean_load <= 1.2`，或最小化 `(max_load - min_load)/mean_load`）。
- 算法：块数通常不多（几个到几十个），可用确定性启发式：
  1. 块数 <= GPU 数：一块一卡（按块顺序/负载顺序分到前 B 张卡，避免空卡；是否把大块
     放前面可再讨论）。
  2. 块数 > GPU 数：贪心区域生长 + 局部交换：
     - 选负载最大或连接数最多的未分配块作为种子，按邻接优先把相邻块并入当前卡，
       直到接近目标负载；
     - 对每一块计算加入各卡的代价：`alpha * 新增跨卡边权 + beta * (负载偏离目标)^2`，
       选最小；
     - 再用块移动/交换做局部优化，直到跨卡边权和/或最大偏差不再下降；
     - 拓扑是链/树时可改用 DP 求连续切分的最优解（例如 4 块链、2 卡 → 2+2；
       4 卡 → 1+1+1+1；3 卡 → 2+1+1）。
- 启动时打印分配表：每块 → GPU、各卡负载占比、跨卡接口数/权重，便于核对。
- 已知 4 块平板算例：块大小接近（148/149/149/150），2 卡自动分为
  `Zone1,Zone2 | Zone3,Zone4`（只有 1 个跨卡接口），4 卡为每卡一块（无跨卡接口）。

### 4.3 手动指定与配置建议

沿用 `input.json` 分组风格，新增 `parallel` 组（缺省自动）：

```json
"parallel": {
  "gpus": [0, 1],
  "assign": "auto"
}
```

手动指定（块名 → 设备序号，序号指 `gpus` 列表/可见设备中的第几张卡）：

```json
"parallel": {
  "gpus": [0, 1],
  "assign": {"Zone1": 0, "Zone2": 0, "Zone3": 1, "Zone4": 1}
}
```

也支持按 zone 顺序的列表简写：`"assign": [0, 0, 1, 1]`（顺序同 CGNS 文件里的 zone
顺序）。

校验规则：`gpus` 里的设备序号必须在当前 JAX 可见 GPU 范围内且不重复；`assign` 必须
覆盖全部块且每个块只出现一次；手动给到的 GPU 必须在 `gpus` 里（建议明确要求，报错清楚）。
`gpus` 只给 1 张卡或 `assign` 全为同一张卡时走现有单卡路径。

待讨论：多 GPU 可见时是否默认自动用全部卡（建议是，`gpus` 用来限制），还是默认单卡、
需要显式开启 `parallel`。

## 5. 离线工作站与 JAX 多 GPU 前置问题

工作站情况（据《工作站系统配置说明》）：4 × RTX 3090（24 GB）、Windows 10 + WSL2
Ubuntu 24.04、WSL 内 `jax[cuda12] 0.12.1` 已完整安装、无外网。当前现象：

- 单卡：`CUDA_VISIBLE_DEVICES=0/1/2/3` 分别运行 JAX 都成功（`CudaDevice(id=0)`）；
- 多卡：可见 >=2 张卡时 JAX 在 `jax_plugins.xla_cuda12` 初始化崩溃，回退 CPU；
  `dmesg` 有 `dxgkio_reserve_gpu_va: Ioctl failed: -75`；全 4 卡可见时还有 GPU2/3
  被其他进程占显存导致的 `cuInit` OOM。

判断：

- 这是 WSL 多 GPU 虚拟化（dxg）/环境层问题，不是 openjaxTur 代码问题；单进程多设备方案
  依赖它可用。
- 建议先做一次性的工作站检查（离线、带日志回来）：
  1. 释放 GPU2/3 的显存，复测 `CUDA_VISIBLE_DEVICES=0,1` 与全可见；若双空闲卡仍崩，
     确认 dxg 多卡问题独立；
  2. 用 ctypes 对 `CUDA_VISIBLE_DEVICES=0,1` 调 `cuInit`/`cuDeviceGetCount`，
     看 driver 层是否也失败；
  3. 看本机是否有其他版本的 JAX/CUDA wheel 可离线换版本；Windows 侧 CUDA 12.8 且
     torch 可用 4 卡，若能拿到 Windows `jax[cuda12]` 离线 wheel，可试 Windows 原生多卡；
  4. 若都不可行：备选 Plan B 是**多进程每卡一进程**（每个进程
     `CUDA_VISIBLE_DEVICES=<单卡>`，已验证可用），块按分配表分到各进程，接口鬼层通过
     进程间通信交换。代价：IPC/同步、检查点汇总、库回调、数字滤波、统计/切片都要跨进程
     处理，改动大于单进程方案。
- 结论建议：**代码开发按单进程多设备推进**（本地可完整模拟和测试）；工作站先做一次
  环境检查/尝试修复，确认多卡可用后做最终验证；Plan B 只在确认 WSL 多卡无法修复且需要
  马上用 4 卡时启用，接口交换层可预留抽象以便替换。

### 5.1 本地能做的验证（减少离线往返）

本地有 1 × RTX 5070 Ti（12 GB）+ WSL JAX 0.12.1，无多 GPU，但可以：

- **CPU 多设备模拟**（已验证可用）：

  ```bash
  JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
      ~/venv-jax/bin/python ...
  ```

  得到 4 个 `CpuDevice`，`jax.device_put(x, devices[i])` 和 `jax.jit` 输出设备均按预期
  （cpu:0..3）。用它验证分配算法、每块放置、跨设备交换、混合格式 θ 交换、粘性 Ev 交换、
  数字滤波块等逻辑。
- **小算例**：用 `make_plate_df_cgns.py` 的小尺寸参数（如
  `--ramp-n 20 --study-n 10 --ny 15 --nz 15 --blocks 4`）生成 4 块小网格，跑 1–2 步，
  对比单设备 vs 4 设备的逐位结果。
- **本地单 GPU 回归**：1 张 5070 Ti 上单卡路径与当前 main 逐位一致、性能不退化。
- **环境检查脚本**（Phase 0 可加）：一个脚本打印 JAX 版本/设备/显存、分配表，并跑小算例
  单设备 vs 多设备对比；工作站只需跑一次并把输出带回，避免反复传数据。

## 6. 建议的实施阶段

- Phase 0（工作站一次性检查）：释放显存、跑多卡诊断（见 §5），带日志回来；决定单进程
  多设备 or Plan B。
- Phase 1（本地，纯 CPU）：新增 `parallel` 配置解析与校验、自动/手动分配算法及单元测试
  （链、星形、块数<卡数、手动非法输入等）。
- Phase 2（本地 CPU 多设备模拟）：实现每块设备放置、按设备拆分的交换（守恒量/Ev/θ/sync）、
  数字滤波入口设备放置；小算例 4 设备 vs 1 设备逐位一致。
- Phase 3（本地单 GPU 回归）：现有算例短步数逐位一致；单卡路径保持原有单 jit 交换。
- Phase 4（工作站验证）：4×3090 跑小算例逐位对比 + 实际算例的性能与每卡显存；确认无
  GPU0 堆积。
- Phase 5：README/docs 更新（配置表、限制、运行说明）、PR。

## 7. 待确认的问题

1. 工作站路线：是否同意“本地按单进程多设备开发 + 工作站先做一次环境检查；修不好再评估
   多进程 Plan B”？
2. 默认行为：多 GPU 可见时默认自动使用全部可见卡（`parallel.gpus` 限制），还是默认
   单卡、显式开启？倾向默认自动。
3. 手动指定格式：`{"Zone1": 0, ...}`（按块名）还是 `[0, 0, 1, 1]`（按 zone 顺序），
   或两者都支持？倾向两者都支持、块名映射为主。
4. 范围确认：只做块级分配（一个块整体在一张卡），单块网格保持单卡；是否同意？
5. 交换实现：初期用 `jax.device_put` 跨设备搬运（主机中转/PCIe），暂不做 NCCL/P2P；
   是否接受？
6. 是否需要在 Phase 1 就同时设计 Plan B（多进程）的接口，还是等工作站检查结果？

## 8. 相关代码位置

| 位置 | 作用 |
|---|---|
| `src/openjaxTur/multiblock.py:76` / `111` | `Interface` / `Topology` |
| `src/openjaxTur/multiblock.py:512` / `1517` | `Exchange` / `exchange()` |
| `src/openjaxTur/multiblock.py:1600` / `2353` / `2592` | `BlockKernels` / `solve_step` / `whole_step` |
| `src/openjaxTur/multiblock.py:1871` / `1890` | `_device_metrics` / `_device_area` |
| `src/openjaxTur/multiblock.py:1953` | `rhs_flux_kernel`（无粘 RHS + 粘性通量融合；默认关闭，`_FUSED_RHS`） |
| `src/openjaxTur/multiblock.py:2118` | `mover`（守恒量 / Ev / θ / 同步交换） |
| `src/openjaxTur/runner.py:447` / `535` | `_device_line` / `_start_multi` |
| `src/openjaxTur/runner.py:235` | `_pair_multi`（two-float 多块步进） |
| `src/openjaxTur/runtime_config.py:48` | `_SCHEMA`（配置字段定义） |
| `src/openjaxTur/digitalfilter.py:132` / `739` / `800` | `Inlet` / `advance_compiled` / `temperature_count` |

## 9. 实现状态（feat/multigpu）

按本笔记的方案在 `feat/multigpu` 分支实现，并合入 ouyangjiahong26 的 PR #6（块级多卡运行时），后续经交换融合、步间冗余交换消除与非零卡设备隔离进一步收口。

- 配置：`parallel.gpus`（可见设备下标，缺省全部可见设备）、`parallel.assign`（缺省 `"auto"`；
  按 zone 顺序的设备下标列表；块名→设备下标的对象）、`output.kstep_check`（内区物性快检步频，
  缺省 `1`，显示/存盘/统计采样/切片/末步必检）。手动下标必须在 `parallel.gpus` 里。
  单块网格给 `parallel.*` 报错；只用到默认设备 0（单卡，或 `parallel` 只选设备 0）时仍走原来的
  单 jit 路径；选到的单张设备不是 0 时所有数组直接落在该卡上（零设备 0 泄漏），全部块同卡时交换仍用单 jit。
- 自动分配（`src/openjaxTur/device_assign.py`）：块负载 `(ni-1)(nj-1)(nk-1)`，接口边权取
  接口点数；按 `(均衡违约, 跨卡权重, 最大-最小负载差)` 字典序最小，均衡上限 `max/mean <= 1.2`；
  邻接顺序（度最小的块起步 BFS，邻块按权重降序）上 DP 连续切分 + 块移动/交换局部优化；块数
  不超过卡数时一块一卡。链状 4 块平板：2 卡得 `Zone1,Zone2 | Zone3,Zone4`（1 个跨卡接口），
  4 卡一块一卡。
- 设备放置与零设备 0 泄漏：装配期提前解析块设备，各块度量计算（`compute_metrics_from_coords`）、
  来流 `farfield`、初场 `cons0`、`_to_device` 度量/面积缓存、边界回调掩码、DF 入口均值及状态初始化/续算、
  湍流回调与存盘 `checkpoint_fields` / `invalid_point` 全部直接落在各块所属设备上；当 `parallel.gpus`
  不含设备 0（如 `[1]` 或 `[1, 2]`）时，设备 0 上不产生任何求解数组。`_put_state` 对已在目标设备上的
  FP32 `jax.Array` 直接快速返回。
- 调度：粘性打开时每块每阶段的 `rhs`（`inviscid_rhs`）和 `flux`（`viscous_fluxes`）曾融成一个 jit（`rhs_flux_kernel`，`BlockKernels.rhs_flux`），同一阶段状态和度量/面积只取一遍；调度次数 4 设备 210→162→150、单设备 100→92→80（每次 −12），结果与分开调用逐位一致。**现在默认关闭**（`multiblock._FUSED_RHS = False`）：融合内核的临时量比分开两段高，10.14M 点单块显存峰值 8440 → 7637 MiB（−9.5%），14.59M 四块在默认 BFC 下从 OOM 变为可跑；数值逐位一致、每步耗时相同。需要时把 `_FUSED_RHS` 改回 True 即可恢复。
- 交换与推进优化：`mover` 多设备路径将每张源卡的跨卡切片按 `(源卡, 目标卡)` 合并成一次连续 `jax.device_put`，
  并将目标卡上的卡内交换与跨卡 scatter 融合为单个 `apply_jit`；一次性临时场（12 平面粘性通量 `Ev` 与
  混合格式 `θ`）启用 `donate_argnums` 原地复用接收块缓冲区。多块无回调运行自第 2 步起启用
  `prepared_input=True`，利用上一步末尾已完成的 `prepare + swap_all` 省去首阶段幂等的跨块守恒量交换
  （对带跨方向角鬼层读取的模型仅刷新本地周期/外推面，保持 100% 逐位一致）。`digitalfilter.temperature_count`
  编译为 `@jax.jit`，并在校验步与各块内区快检融合成单次宿主布尔同步。
- 启动打印 `device-map=Zone1->gpu:0, ...`、`device-load=gpu:0=..%...`、
  `parallel=assign=auto gpus=[..] cut-interfaces=.. cut-points=..`。
- 本地验证（4 个 CPU 设备：`JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4`，
  4 块小网格，`hybrid-up7w7w5JAM` + `les-dsm` + `CD6` + `digital_filter(temperature=1.0)` + `two-float`）：
  `[0]`、`[1]`、`[0, 1]`、`[1, 2]`、`[0, 1, 2, 3]`、交错分配 `[1, 2, 1, 2]` 及 `kstep_check > 1`
  检查点 `b0..b3`、`_lo0..3`、`_mean0..3`、`_mu_t0..3` 与优化前基线全部逐位一致（`max diff == 0.0`），
  非零设备运行时 `cpu:0` 存活数组数为 0。
