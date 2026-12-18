# SWTBLI-dsm-df-hybrid 网格划分设计（讨论稿）

复现论文：童福林、段俊亦、周桂宇、李新亮，《激波/湍流边界层干扰压力脉动特性数值研究》，
力学学报 2021, 53(7): 1829-1841，doi:10.6052/0459-1879-21-094。
算例方法沿用现有 `les-dsm-df-hybrid`：`les-dsm` + 数字滤波（DF）入口 +
`hybrid-up7w7w5JAM` 混合格式 + CD6 粘性，two-float 精度。

**坐标单位**：与 `les-dsm-df-hybrid` 一致，1 坐标单位 = 1 in = 25.4 mm。
因此论文的 `Re∞ = 2.5×10^4 mm^-1` 对应 `Re = 635000`（2.5e4 × 25.4）。

---

## 1. 论文条件与复现映射

| 量 | 论文值 | 本算例取值 / 说明 |
|---|---|---|
| 来流马赫数 | `M∞ = 2.25` | `Ama = 2.25` |
| 静温 | `T∞ = 169.44 K` | `ref_t = 169.44`（求解器 `T∞=1`） |
| 单位长度雷诺数 | `Re∞ = 2.5×10^4 mm^-1` | `Re = 635000`（每 in） |
| 壁面温度 | `T_w = 321.9 K = 1.9 T∞` | `wall_temperature = 1.9`，等温无滑移壁 |
| Pr / Prt | 论文未在正文给出 | 沿用现有算例 `pr=0.7, prt=0.9`（待确认） |
| 激波角 | `β = 33.2°` | 顶边 `x_in = 82.2 mm` 处产生入射激波 |
| 名义入射点 | `x_s = 101.6 mm` | 几何核对：`tan β = L_y/(x_s-x_in) = 12.7/(101.6-82.2) = 0.65464` → `33.21°` |
| 计算域 | `L_x×L_y×L_z = 137.6×12.7×4.4 mm` | `5.4173228 × 0.5 × 0.1732283 in` |
| 参考站位 | `x_ref = 94 mm = 3.7007874 in` | 上游充分发展湍流边界层 |
| 参考湍流边界层 | `Re_δ = 51087`，`Re_θ = 3567`，`C_f = 2.34×10^-3` | 对应 `δ = Re_δ/(Re/mm) = 2.0435 mm = 0.080452 in` |
| 论文 DNS 网格 | `3700×300×250`，`Δx+×Δy+×Δz+ = 5.6×0.66×6.6`（x_ref 处） | 本 LES 网格见 §3、§4 |

论文侧壁边界条件：入口为层流剖面并在上游壁面 `x_a=7.62 mm` 到 `x_b=20.32 mm`
加多频吹吸扰动触发转捩；顶边在 `x_in` 左侧给来流、右侧按 Rankine–Hugoniot 给
波后状态；出口超声速无反射+缓冲区；壁面无滑移等温；展向周期。

**本算例的对应改法**（用户指定仍用 les-dsm+DF+hybrid）：
- 入口改用**数字滤波湍流入口**（`boundary.inflow = "digital_filter"`），不再做
  层流入口 + 壁面吹吸转捩；因此需要重新生成与该网格 `nj=161` 对齐的入口剖面
  `*_inlet.dat` 和 DF 目标 `*_target.dat`（见 §5）；
- 顶边保持 `BCFarfield`（来流状态），另加**特殊边界脚本**在 `x ≥ x_in` 的顶边鬼层
  施加斜激波波后状态，产生入射激波（见 §5）；
- 出口用 `BCOutflowSupersonic`（无反射超声速出口）+ 下游缓冲区网格。

---

## 2. 首层 y+ 的问题：LES 是否要求第一层 y+ < 1？

结论：**取决于是否用壁面模型；我们没有用壁面模化 LES（WMLES），属于壁面解析
LES（WRLES），近壁第一层网格点应满足 y+ ≲ 1。** LES 本身不是"不需要 y+<1"，
只是 WMLES 把近壁模化掉、才能在 log 层放第一层网格（常见 y+ 30~300）。

- 壁面解析 LES（WRLES）：直接解析黏性底层，第一层网格点/首层间距 `y+ ≲ 1`
  （常取 0.5~1；高精度格式也建议靠近 1 而不是 2~5），同时流向/展向要有足够分辨率
  （常见指南 `Δx+ ≈ 50~150`、`Δz+ ≈ 15~40`）。壁面解析 LES 的费用随 Re 高次增长，
  一般只适合中低 Re 或需要精确壁面量的场景。
- 壁面模化 LES（WMLES）：壁面应力由壁面模型从 log 层给出，第一层网格放在
  log 层，典型 `y+ ≈ 30~300`，不需要也不应该小于 1。
- 参考资料（网上检索，2026-12-18）：
  - SimScale 知识库《How to Choose Between Wall Resolution and Wall Modelling?》：
    "For full resolution the y+ value should be kept below 1 ... When using a wall
    model the y+ value should be kept between 30 and 300."
    https://www.simscale.com/knowledge-base/wall-resolution-or-wall-modelling/
  - NovaSolver《Wall-Modeled LES (WMLES)》：WMLES 把近壁区交给模型，第一层在
    log 区；WRLES 需要解析近壁黏性尺度。
    https://novasolver.jp/en/fluid/turbulence-les/wmles.html
  - 另有经典推荐做法（Georgiadis, Rizzetta, Fureby 2010, AIAA J 48(8):1772-1784；
    Choi & Moin 2012 等）同样把 WRLES 的壁面法向首层尺度定在 `y+≈1` 量级；
    WMLES 才允许粗近壁网格。

**核对现有 `les-dsm-df-hybrid` 算例**：
- 网格 `dy0 = 2×10^-4`（in，网格为节点型有限差分，壁面在 `y=0` 节点，
  第一个内部节点距壁面 `dy0`，不是格心）；
- 在 `x=2.25` 处取本算例 `profiles/cf.csv`：`C_f≈2.197×10^-3`，壁面
  `ρ_w≈0.5308`（`plate_inlet.dat`），`μ_w≈2.670×10^-6`（求解器单位），
  `u_τ = sqrt(0.5 C_f ρ_e / ρ_w)≈0.0455`，`ℓ = μ_w/(ρ_w u_τ)≈1.072×10^-4 in≈2.72 μm`；
- 所以第一个内部节点 `y_1+ = dy0/ℓ ≈ 1.81`（若按格心 `dy0/2` 算则是 `0.90`，
  这是口径差异）。按节点型 WRLES 口径，现有算例首层 y+ 确实偏大（约 1.8），
  不是"LES 不要求<1"，而是它没有用壁面模型，严格按 WRLES 应压到 1 以下。
  高阶 CD6 和动态 Smagorinsky 让约 1.8 仍能给出合理的平均量，但对壁面压力脉动、
  分离/再附这类对近壁剪切和黏性底层敏感的问题，收紧到 y+≈0.7~1 更稳妥。

**本算例目标**：在 `x_ref=94 mm` 处第一个内部节点 `y_1+≈0.75`（见 §4），
与论文 DNS 的 `Δy+≈0.66` 同量级；上游（更小 `x`、`C_f` 略大）预计 `y_1+<1`，
生成入口剖面后再实测核对。

---

## 3. 计算域与 4 块划分（面向 4×RTX 3090）

### 3.1 区域、边界与块边界

域（in）：`x ∈ [0, 5.4173228]`，`y ∈ [0, 0.5]`，`z ∈ [0, 0.1732283]`（周期）。

- 上游段：`x ∈ [0, 3.0]` in = `0..76.2` mm（流向前 600 个单元，拉伸）；
- 干扰区：`x ∈ [3.0, 5.0]` in = `76.2..127` mm（流向均匀 768 个单元）；
- 出口缓冲区：`x ∈ [5.0, 5.4173228]` in = `127..137.6` mm（45 个单元，拉伸变粗）。
- 顶边激波起点 `x_in = 3.2362205` in（82.2 mm）；名义入射点 `x_s = 4.0` in（101.6 mm）；
  参考站位 `x_ref = 3.7007874` in（94 mm）。

**4 块沿 i（流向）等单元数切分**，每块完整覆盖 `j×k`；与 `les-dsm-df-hybrid` 的
4 块结构一致，可直接映射到 4 张 GPU（一块一卡，负载偏差 < 1%），块间用 1-to-1
接口（每个 RK 阶段同步交换鬼胞）。切分（全局节点下标 0 基）：

| 块 | 全局节点 i 区间 [start, stop) | i 节点 / 单元 | 覆盖 x（in / mm） | 三维节点 / 单元 | 备注 |
|---|---|---|---|---|---|
| Zone1 | [0, 353) | 353 / 352 | 0 .. 2.1666 in / 0 .. 55.03 mm | 6,876,793 / 6,758,400 | Ilo = BCInflow（DF） |
| Zone2 | [352, 707) | 355 / 354 | 2.1666 .. 3.2760 in / 55.03 .. 83.21 mm | 6,915,755 / 6,796,800 | 含 `x_in=3.2362` 顶边激波起点（靠块末端） |
| Zone3 | [706, 1060) | 354 / 353 | 3.2760 .. 4.1953 in / 83.21 .. 106.56 mm | 6,896,274 / 6,777,600 | 含壁面入射点 `x_s=4.0`（靠块末端） |
| Zone4 | [1059, 1414) | 355 / 354 | 4.1953 .. 5.4173 in / 106.56 .. 137.60 mm | 6,915,755 / 6,796,800 | Ihi = BCOutflowSupersonic；含下游再附/缓冲区 |

- 全局顶点数（sidecar `global_vertices`）：`[1414, 161, 121]`（i, j, k）。
  自动 `flux_scale`（启动时按等价单块全局顶点数算）：
  `s_i=(161-1)(121-1)=19200`，`s_j=1413×120=169560`，`s_k=1413×160=226080`
  → `(19200.0, 169560.0, 226080.0)`，`input.json` 不再需要写 `flux_scale`。
- 块切分按等单元数（每块约 6.76~6.80M 单元，偏差 0.3%），不专门对齐 `x_in/x_s`；
  顶边激波脚本按全局 `x` 坐标判断 `x ≥ x_in`，块边界穿过激波/干扰区没有数值问题
  （接口交换是守恒的 1-to-1 交换）。

### 3.2 CGNS 边条映射

| 面 | CGNS BCType | 说明 |
|---|---|---|
| Zone1 Ilo | `BCInflow` | 数字滤波入口，`boundary.inflow="digital_filter"`，配新 `swtbli_inlet.dat`/`swtbli_target.dat` |
| Zone4 Ihi | `BCOutflowSupersonic` | 超声速无反射出口（下游已有拉伸缓冲区） |
| 各块 Jlo | `BCWall` | 无滑移等温壁，`wall_temperature=1.9` |
| 各块 Jhi | `BCFarfield` | 自由来流远场；另加顶边激波特殊边界脚本在 `x≥x_in` 覆盖波后鬼层 |
| 各块 Klo/Khi | `BCSymmetryPolar` | `z` 向周期（成对） |
| 块间接口 | `GridConnectivity1to1` | 3 个流向切口，1-to-1 对齐 |

---

## 4. 网格分布与规模

### 4.1 流向（i，共 1413 单元 / 1414 节点）

| 段 | x 范围（in） | 单元数 | 分布 | 首/末间距（in） | 参考 `Δx+`（x_ref, ℓ=2.72 μm） |
|---|---|---|---|---|---|
| 上游拉伸段 | 0 .. 3.0 | 600 | 几何加密，`r=0.99801865` | `s0=0.0085431` → `0.00260417` | 入口约 80~90 / 末端 24.3 |
| 干扰区均匀段 | 3.0 .. 5.0 | 768 | 均匀 | `Δx=0.00260417`（66.15 μm） | `Δx+≈24.3` |
| 出口缓冲区 | 5.0 .. 5.4173228 | 45 | 几何增长，`g=1.05012219` | `0.00260417` → `0.02240` | 末端约 209（缓冲区，粗网格） |

注：干扰区 768 单元与现有 `les-dsm-df-hybrid` 研究区 `0.5 in/192=0.00260417 in`
的流向间距一致，便于复用经验；干扰区长度由 0.5 in 增加到论文的 2.0 in。

### 4.2 壁法向（j，161 节点 / 160 单元）

- 首层节点距壁面 `y1 = 8×10^-5 in = 2.032 μm`；
- 几何拉伸，`r = 1.03411`，`y_top = 0.5 in = 12.7 mm`，顶边末间距约 `0.0166 in = 0.42 mm`；
- `x_ref=94 mm`（`δ=2.0435 mm=0.08045 in`）处：`y1+≈0.75`；`y≤δ` 内约 **107 个节点**
  （论文 DNS 约 195 个，LES 约为其 55%，且首层 y+ 与 DNS 的 0.66 同量级）；
- 按入口更薄的边界层（若入口 `δ0≈0.6~1.0 mm`）仍有约 70~90 个节点落在入口边界层内；
  入口剖面生成后需实测入口处 `y1+`，目标仍 `<1`（预计 0.8~0.95）。

### 4.3 展向（k，121 节点 / 120 单元，周期）

- `L_z = 4.4 mm = 0.1732283 in`，均匀节点 `z_j = j·L_z/120`（节点 0 与 120 为周期对）；
- `Δz = 4.4/120 mm = 36.67 μm = 0.0014436 in`；
- `x_ref` 处 `Δz+≈13.5`（论文 DNS 为 6.6；LES 常用 15~40，13.5 足够解析展向条带）。

### 4.4 规模汇总与论文 DNS 对比

| 项目 | 论文 DNS | 本设计 LES |
|---|---|---|
| 节点数 `Nx×Ny×Nz` | 3700×300×250 = 277.5M | **1414×161×121 = 27.55M**（单元 27.13M） |
| `Δx+`（x_ref，干扰区） | 5.6 | ≈24.3（上游拉伸 80~90） |
| 首层 `Δy+`（节点距壁面） | 0.66 | ≈0.75 |
| `Δz+` | 6.6 | ≈13.5 |
| 边界层内节点数（x_ref） | ~195 | ~107 |
| 每块节点数（4 块） | — | 6.88~6.92M（单卡 24GB 可容纳；4 卡并行） |
| 网格文件大小 | — | 约 0.66 GB（HDF5 双精度坐标；不提交仓库） |

说明：
- 参考尺度 `ℓ=μ_w/(ρ_w u_τ)=2.72 μm` 由论文 `x_ref` 处 `C_f=2.34×10^-3`、
  `ρ_w≈0.5308`、`μ_w=2.670×10^-6`（求解器单位）算得；`Re_tau≈727`（x_ref），
  落在 STREAmS DF 数据库覆盖范围 `204.8~1113.4` 内。
- 该网格总计 27.55M 节点，约为论文 DNS 的 1/10；作为 4×3090 的第一版
  LES-DSM 网格是保守可行值（每块约 6.9M 节点，比现有 `les-dsm-df-hybrid` 单卡
  全网格 8.7M 节点/块还小，单张 3090 24GB 可运行；本机 5070 Ti 12GB 调试时用
  缩减版 smoke 网格）。
- 若后续需要更高统计分辨率，可先把 `nz` 从 121 增至 161（`Δz+≈10`，
  总节点约 36.7M），或把干扰区加到 1024 单元（`Δx+≈18`）；先按 27.55M 生成第一版。

---

## 5. 后续配套（网格生成以外）

1. **网格生成脚本**：`case/SWTBLI-dsm-df-hybrid/make_swtbli_df_cgns.py`，结构沿用
   `case/les-dsm-df-hybrid/make_plate_df_cgns.py`：
   - 输出 `SWTBLI_4blk.cgns` + 同名 `.json` sidecar（`global_vertices` 与各块窗口）；
   - 支持 `--smoke` 粗糙缩放（本地 12GB/CPU 冒烟测试）；`.gitignore` 已忽略 `*.cgns`，
     `.cgns` 本地生成、不入库；sidecar JSON 入库。
   - 顶边远场基态：`BCFarfield` 使用来流（`aoa=0, aoss=0`）。
2. **入射激波顶边脚本**：`src/openjaxTur/special_boundaries/incident_shock_top.py`
   （待在 `src/openjaxTur/` 正式实现）：
   - 在 `BCFarfield` 常规填充后，对 Jhi 顶边鬼层中 `x ≥ x_in=3.2362205 in` 的点，
     写入 `M∞=2.25, β=33.2°` 的 Rankine–Hugoniot 波后守恒量（`u,v` 按斜激波方向转）；
     `x < x_in` 保持来流；
   - 激波由顶边 `x_in` 斜向下传到壁面 `x_s=4.0 in`，与论文图 1 一致。
3. **数字滤波入口剖面与目标**（替换论文层流+吹吸转捩）：
   - 用 `openjaxTur.utils.digital_filter.make_target` 流程（Fluent RANS 剖面 +
     本网格入口 j 线 161 点 + STREAmS `database_bl.dat`）生成新
     `SWTBLI_inlet.dat` 与 `SWTBLI_target.dat`；
   - 目标：在 `x_ref=3.7007874 in` 附近形成 `Re_θ≈3567, δ≈2.0435 mm, C_f≈2.34×10^-3`
     的来流湍流边界层（入口 δ0 通过 Fluent RANS 站位/剖面调整，或用已有 LES 剖面作前驱）；
     不能直接复用旧的 121 行 `plate_inlet.dat`（行数和目标厚度都对不上）。
   - 入口剖面生成后核对入口处首层节点 `y1+<1`。
4. **`input.json` 草案**：
   ```json
   {
     "case": {"name": "external_flow"},
     "mesh": {"format": "cgns", "file": "SWTBLI_4blk.cgns"},
     "boundary": {"wall_temperature": 1.9, "aoa": 0, "aoss": 0,
                  "inflow": "digital_filter", "inflow_profile": "SWTBLI_inlet.dat"},
     "physics": {"Re": 635000, "Ama": 2.25, "ref_t": 169.44, "pr": 0.7, "prt": 0.9,
                 "turbulence": "les-dsm"},
     "numerics": {"scheme": "hybrid-up7w7w5JAM", "theta": [0.02, 0.1],
                  "viscous": true, "vis_order": "CD6",
                  "precision_plan": "two-float", "compile_cache": true},
     "digitalfilter": {"target": "SWTBLI_target.dat", "seed": 20261218,
                       "temperature": 0, "u0": 1},
     "time": {"dt": "<按网格和 CFL 定>", "end_time": "<按统计需求定>"},
     "output": {"dir": "output", "kstep_show": 500, "kstep_save": 6000},
     "statistics": {"istride": 20, "time_mean": "<待定>"},
     "collection": {"N_coll": 3, "time_coll": "<待定>", "stridecoll": 40,
                    "slices": ["<流向后处理需要的站/切片位置>"]}
   }
   ```
   `flux_scale` 自动由 `global_vertices=[1414,161,121]` 算出
   `(19200, 169560, 226080)`，配置里不写。

---

## 6. 待确认 / 风险

1. **网格规模**：按 27.55M 节点（4 块，每块 6.9M）先做第一版，还是先加密展向到
   `nz=161`（36.7M）？建议先按 27.55M 生成，后续按统计需求局部加密。
2. **入口剖面来源**：用 Fluent RANS 新算一条同工况平板边界层剖面（需要 Fluent 端配合），
   还是基于现有 `plate_inlet.dat` 重新标度并重新生成 target？前者更贴近论文
   `Re_θ=3567`；需要确认来源后再生成 161 行入口/目标文件。
3. **顶边激波脚本**：确认用 `BCFarfield` + 特殊边界脚本按 `x≥x_in` 覆盖鬼层的方式
   （而不是把计算域改成台阶/楔面几何）；这样网格仍是平直矩形块。
4. **物性参数**：`pr=0.7, prt=0.9` 沿用现有算例；如论文使用其他值请指出。
5. **时间步与总时长**：待网格生成后按 `Δx, Δy` 与 CFL 估算 `dt`，并在工作站上先做
   短步数冒烟/稳定性检查，再定统计采样时长。

---

## 7. 参考

- 论文：童福林, 段俊亦, 周桂宇, 李新亮. 激波/湍流边界层干扰压力脉动特性数值研究.
  力学学报, 2021, 53(7): 1829-1841. doi:10.6052/0459-1879-21-094.
- 壁面解析/壁面模化 LES 与 y+：
  - https://www.simscale.com/knowledge-base/wall-resolution-or-wall-modelling/
  - https://novasolver.jp/en/fluid/turbulence-les/wmles.html
  - N. J. Georgiadis, D. P. Rizzetta, C. Fureby. Large-Eddy Simulation: Current
    Capabilities, Recommended Practices, and Future Research. AIAA J. 48(8), 2010.
  - H. Choi, P. Moin. Grid-point and time-step requirements for DNS and LES.
    Phys. Fluids / J. Phys.: Conf. Ser. (2012).
