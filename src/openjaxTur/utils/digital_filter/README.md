# 数字滤波入口：从 Fluent 剖面生成 Target

这个目录里的 `make_target.py` 把三样东西拼成数字滤波（DF）入口需要的两个文件：

- **Fluent 的同工况 RANS 剖面**（入口站位的一条壁法向线：`y, u, v, w, T, rho`）；
- **CGNS 网格入口的 j 线**（第一块、`i=1, k=1` 的 j 方向坐标）；
- **STREAmS 的平板边界层 DNS 数据库** `database_bl.dat`（8 组 `Re_tau` 的 `uu/vv/ww/uv`）。文件在本目录（已加入 `.gitignore`，不随仓库提交），`--database` 缺省就用它；来源与下载地址见 1.1 节。

输出：

| 文件 | 列 | 接到 `input.json` 的哪里 |
| --- | --- | --- |
| `target.dat` | `y uu uv uw vv vw ww Lx Ly Lz` | `digitalfilter.target` |
| `flow1d-inlet.dat` | `y rho u v T` | `boundary.inflow_profile` |

两文件的行数都等于入口块的 `nj`，程序**不插值**，一行对一格点。

---

## 1. 前置条件

- Python 3.10+，`numpy`、`h5py`（`pip install -e .` 后可用）；
- 在仓库根目录下用模块方式运行：

```bash
python -m openjaxTur.utils.digital_filter.make_target --help
```

`make_target.py` 通过 `openjaxTur.mesh` 读网格，直接 `python make_target.py` 会因为相对导入失败。

### 1.1 数据库文件

`database_bl.dat` 放在本目录（已在 `.gitignore` 中忽略，不随仓库提交），`--database` 缺省就读它。文件来自采用 GPLv3 许可的 STREAmS 仓库；如果本地文件缺失或需要重新获取，用下面的地址下载到本目录：

```bash
curl -L -o database_bl.dat \
  https://raw.githubusercontent.com/matteobernardini/STREAmS/b604ecaa033457accd7d1739476fb2c407411ffe/examples/supersonic_sbli/database_bl.dat
```

从该地址下载的文件为 213,214 字节（LF 换行），SHA256：

```
61CFF1CB9E1A982A2D97B4B7E31F54D1F143F14C91117C05EFA6FA8397C6AA3D
```

`examples/hypersonic_boundary_layer/database_bl.dat` 内容相同，二选一即可。Windows 换行（CRLF）副本为 215,331 字节，SHA256 `2165D5BFB8686C25017E8F5CC7ABADEAFF6AB6A47FCF5C452A9466E117C27061`；本目录的本地副本就是 CRLF 版本，`read_database` 两种换行都能读。

来源与引用：STREAmS 的 `examples/supersonic_sbli/database_bl.dat`（commit `b604ecaa033457accd7d1739476fb2c407411ffe`），

> Bernardini, M., Modesti, D., Salvadore, F., & Pirozzoli, S. (2021). STREAmS: A high-fidelity accelerated solver for direct numerical simulation of compressible turbulent flows. *Computer Physics Communications*, 263, 107906. https://doi.org/10.1016/j.cpc.2021.107906

`--database` 不写时读本目录的 `database_bl.dat`（文件不存在时脚本会打印上面的下载地址）；要换别的数据库（比如另一个 `Re_tau` 范围）再显式给路径。

---

## 2. Fluent 怎么导出剖面

### 2.1 在入口站位建一条壁法向线

**二维**：`Surface -> Line/Rake`，起点 `(x_in, 0)`，终点 `(x_in, 1.5~2 delta99)`，点数建议 ≥ 200（或直接沿入口的 j 方向网格线取）。

**三维**：在入口平面上取一条沿壁法向的线：固定 `x = x_in`、`z = z_mid`，`y` 从 0 到 1.5~2 倍边界层厚度。DF 的 target 是**一维（只沿 j）**的，所以入口流场在展向要近似均匀；如果展向变化明显，应该先在 Fluent 里沿 z 做平均再导出。

线一定要从壁面开始，并且伸到 `1.5 delta99` 以外。线太短会把 `U_e` 和 `delta99` 读小，后面 `Re_tau`、长度尺度全跟着错。

### 2.2 导出 ASCII

`File -> Export -> Solution Data`：

- `File Type` 选 **ASCII**；
- `Surfaces` 选刚建的那条线；
- `Variables` 至少勾：
  - 壁法向坐标（平板沿 x、法向 y 时就是 `Y`）；
  - `X Velocity`、`Y Velocity`、`Z Velocity`；
  - `Static Temperature`；
  - `Density`（或者勾 `Static Pressure`，脚本用 `p/(R T)` 算密度）；
- 不要勾 `Location` 之外的额外表头；Fluent 会写一行
  `Variables: "Y" "X Velocity" ...`，脚本认这个头。

导出文件长这样（列顺序无所谓，脚本按列名找）：

```
Variables: "Y" "X Velocity" "Y Velocity" "Z Velocity" "Static Temperature" "Density"
0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 5.400000e+02 6.540000e-01
4.300000e-07 6.100000e+00 1.200000e-02 0.000000e+00 5.396000e+02 6.545000e-01
...
```

### 2.3 注意事项

1. **Fluent 只在单元中心采样**，壁面点 `y=0` 通常不在文件里。脚本检测到 `y[0] > 0` 会自动补一行 `y=0, u=0, v=0, w=0, T=T_w, rho=rho_w`；`T_w` 由 `--tw` 给（缺省用第一个剖面点的温度），`rho_w` 由 `p_inf/(R T_w)` 算。
2. **不要用 Fluent 的 `.prof` 格式**（文件里是 `((...))` 包起来的点列）。那个格式脚本不解析，请用上面的 ASCII 表格。
3. **单位**：Fluent 按 case 的单位导出。case 是 mm，导出的 y 就是 mm；case 是 m，就是 m。后面用 `--y-factor` 换算到 CGNS 的坐标单位。
4. **壁面温度**要和 `input.json` 的 `boundary.wall_temperature` 一致。如果 `wall_temperature` 是 `T_w/T_inf`，`--tw` 就给同一个数。
5. 如果入口是超声速边界层，Fluent 的出口/入口边界不要影响这条线上的剖面；最好在入口下游一点（比如 `x_in + 5 delta`）取线，避开入口边界层的启动段。

### 2.4 脚本支持的三种文件

| 格式 | 首行 | 列 |
| --- | --- | --- |
| A（推荐） | `Variables: "Y" "X Velocity" ...` | 按列名匹配 |
| B | `y,u,v,w,T,rho` 或空格分隔 | 按列名匹配 |
| C | 无表头 | 固定 6 列 `y u v w T rho` |

列名别名（大小写、`-`/`_`、括号里的单位都会先去掉）：

| 物理量 | 可用列名 |
| --- | --- |
| 壁法向坐标 | `y`、`Y`、`y-coordinate`、`Y Coordinate` |
| 流向速度 | `u`、`X Velocity`、`x-velocity` |
| 法向速度 | `v`、`Y Velocity` |
| 展向速度 | `w`、`Z Velocity`（缺省 0） |
| 温度 | `T`、`Static Temperature`、`Temperature` |
| 密度 | `rho`、`Density` |
| 压力 | `p`、`Static Pressure`（可替代密度或温度） |

缺列规则：有 `p` 和 `T` 没 `rho` 时 `rho = p/(R T)`；有 `p` 和 `rho` 没 `T` 时 `T = p/(rho R)`；`v`、`w` 缺省 0。

---

## 3. 无量纲换算

openjaxTur 的来流口径是 `rho=1, u=1, T=1`（见 `src/utils/clbl.py` 的说明），即：

- 速度单位是 `U_inf`；
- 长度单位是 **CGNS 坐标的单位**；
- `Re = rho_ref U_ref L_ref / mu_ref`，`mu(T=1)=1/Re`。

Fluent 给的是有量纲量，脚本按下面的表换：

| 量 | Fluent | 代码 | 参数 |
| --- | --- | --- | --- |
| `y` | m（或 mm） | CGNS 坐标 | `--y-factor`（乘） |
| `u,v,w` | m/s | `U_inf` | 除 `--u-ref` |
| `rho` | kg/m³ | `rho_inf` | 除 `--rho-ref` |
| `T` | K | `T_inf` | 除 `--t-ref` |
| `R_ij` | m²/s² | `U_inf²` | 除 `u_ref²` |

`--u-ref/--rho-ref/--t-ref` 不给时由理想气体算：

```
U_inf   = M sqrt(gamma R T_inf)
rho_inf = p_inf / (R T_inf)
T_inf   = --t-inf
```

所以最省事的给法是 `--mach --t-inf --p-inf`。

**`--l-ref` 是什么**：一个 CGNS 长度单位等于多少米。它只在两个地方用：

1. 没有 `--cf`、要靠壁面速度梯度算 `tau_w` 时：`tau_w = mu_w * (du/dy)_code * U_inf / l_ref`；
2. 打印 `Re/L = rho_inf U_inf / mu_inf`，方便和 `input.json` 的 `Re` 对照。

常见组合：

| Fluent 的 y | CGNS 的 y | `--y-factor` | `--l-ref` |
| --- | --- | --- | --- |
| m | m | 1 | 1 |
| mm | m | 0.001 | 1 |
| m | mm | 1000 | 0.001 |

`--l-ref` 和 `--y-factor` 是两件独立的事：`y-factor` 把 Fluent 的坐标搬到 CGNS 的坐标，`l-ref` 说明 CGNS 的一个单位在物理上多长。两个都设对，`Re_tau` 才是物理值。

程序启动会打印：

```
reference: U_inf=694.4 m/s, T_inf=288.15 K, rho_inf=1.225 kg/m^3, Re/L=...
```

拿 `Re/L` 乘你的参考长度（CGNS 单位），应该和 `input.json` 的 `physics.Re` 对得上；对不上就是 `l-ref` 或来流条件给错了。

---

## 4. `Re_tau` 和 `delta99`

### 4.1 `delta99`

`u = 0.99 U_e` 的位置，`U_e` 取剖面最后 10% 点的中位数。所以 Fluent 的线必须包住整个边界层。

### 4.2 `Re_tau`

默认 `--retau auto`：

- 给了 `--cf`：`tau_w = 0.5 Cf rho_e U_e^2`；
- 没给：`tau_w = mu_w (du/dy)_w`，壁面梯度用壁面点和前两个内点做二次拟合；
- `u_tau = sqrt(tau_w/rho_w)`；
- `Re_tau = delta99 * rho_w * u_tau / mu_w`。

**建议优先用 `--cf`**。Fluent 的 `Skin Friction Coefficient` 是基于参考密度/速度算的，和这里的 `0.5 rho_e U_e^2` 口径一致时最稳；壁面梯度对第一层网格高度非常敏感（`y+` 大于 1 时二阶拟合会明显偏低）。也可以直接 `--retau 350` 手动给。

### 4.3 数据库范围

`database_bl.dat` 只覆盖 `Re_tau = 204.8 ~ 1113.4`。超出时脚本 clamp 到端点并打印 warning：

```
warning: Re_tau=... is outside the database [...]; clamped to the nearest endpoint
```

形状会用最近的那个 `Re_tau`，幅值仍按你的 `u_tau` 标定。如果 RANS 给的 `Re_tau` 离这个区间很远（比如 5000），建议换一份覆盖该 `Re_tau` 的 DNS 数据，而不是硬 clamp。

---

## 5. Target 是怎么生成的

1. **数据库的 y 是 `y/delta`**：乘 `delta99`（代码单位）换成代码 y。
2. 每个 `Re_tau` 的 `uu/vv/ww/uv` 用六阶 Lagrange 插到入口 j 线上。
3. 在 `Re_tau` 上对相邻两组做线性插值（两端 clamp）。
4. **密度修正**：除以 `rho(y)/rho_w`。这是 STREAmS `target_reystress.F90` 的做法，认为数据库存的是密度加权量。可以用 `--no-density-correct` 关掉。
5. **剪切标定**：把 `max(-uv)` 标到 `(u_tau/U_inf)^2`。STREAmS 没有把数据库的归一化写死（是 `U_inf^2` 还是 `a_inf^2` 不明确），所以这里不猜它的绝对幅值，只用它的**形状**，幅值由 Fluent 的 `u_tau` 定。这样换数据库也不会把入口湍流强度整体搞错。
6. `uw = vw = 0`（数据库没有这两个分量）。
7. 壁面行（`y=0`）六个应力全 0。
8. **长度尺度**（`df_par.F90` 的 u 分量）：

   ```
   Lx = 0.80 delta
   Lz = [min(150/Re_tau, 0.40)  ->  0.40] 按 0.5(1+tanh((y/delta-0.2)/0.03)) 混合
   Ly = 0.7 Lz
   ```

   本仓库的 `Target` 只有**一套** `Lx/Ly/Lz`，而 STREAmS 按 u/v/w 分别给三套；这里取 u 分量（外区最大的一套），对 v/w 偏大，属于已知近似。如果后面 `digitalfilter.py` 改成按分量给长度尺度，这里再拆。

9. 每行做一次半正定检查/投影（`uu,vv,ww >= 0`，`|uv| < sqrt(uu vv)`），保证 `read_target` 的 Cholesky 不报错。

---

## 6. 插值：为什么在 `ln y` 里做

Fluent 的壁面网格是几何加密的：第一层可能 `1e-7 m`，上一层 `2e-7`，再往上 `5e-7`…… 直接在 `y` 上做七点六阶多项式，节点跨度差几个量级，节点之间会剧烈振荡（试算里 `u` 被插到 `9e4`）。

所以入口剖面的正 `y` 部分改成在 `ln y` 上做六阶 Lagrange：几何网格在 `ln y` 里近似均匀，模板条件数正常。`y=0` 单独用壁面值。

另外做了两层保险：

- 模板平移到 `[-1,1]` 再算重心权重，减小权重动态范围；
- 插值结果如果跑出模板值范围 25% 以上，自动降到四阶、再降到线性，不会插出非物理的尖峰。

数据库那一步仍在 `y` 上插值（`database_bl.dat` 的 `y/delta` 是均匀的，不需要换坐标）。

---

## 7. 运行

Linux / macOS（bash）：

```bash
python -m openjaxTur.utils.digital_filter.make_target \
  --mesh   /path/to/inlet.cgns \
  --zone   "block-1" \
  --fluent /path/to/inlet-profile.csv \
  --mach 2.28 --t-inf 288.15 --p-inf 101325 \
  --y-factor 1 --l-ref 1 \
  --cf 0.0021 \
  --out /path/to/target.dat \
  --mean-out /path/to/flow1d-inlet.dat
```

Windows（PowerShell，反引号续行）：

```powershell
python -m openjaxTur.utils.digital_filter.make_target `
  --mesh   "D:\...\inlet.cgns" `
  --zone   "block-1" `
  --fluent "D:\...\inlet-profile.csv" `
  --mach 2.28 --t-inf 288.15 --p-inf 101325 `
  --y-factor 1 --l-ref 1 `
  --cf 0.0021 `
  --out "D:\...\target.dat" `
  --mean-out "D:\...\flow1d-inlet.dat"
```

`--database` 缺省读本目录的 `database_bl.dat`（见 1.1 节）；要用别的数据库再加 `--database "..."`。

### 参数

| 参数 | 作用 | 缺省 |
| --- | --- | --- |
| `--mesh` | CGNS 网格 | 必填 |
| `--zone` | 入口所在的块名 | 只有一个块时可省 |
| `--i` / `--k` | 取哪条 j 线（**0 基**；`0` 就是网格里的 `i=1, k=1`） | `0` / `0` |
| `--fluent` | Fluent 剖面 | 必填 |
| `--coord` | 哪个坐标是壁法向 | `y` |
| `--database` | `database_bl.dat` | 本目录的 `database_bl.dat`（见 1.1 节） |
| `--out` | target 输出 | `target.dat` |
| `--mean-out` | 平均剖面输出 | 不写 |
| `--mach` | 来流马赫数 | 无（或用 `--u-ref`） |
| `--t-inf` / `--p-inf` | 来流温度/压力 | `288.15` / `101325` |
| `--gamma` / `--r-gas` | 气体常数 | `1.4` / `287.05` |
| `--u-ref` / `--rho-ref` / `--t-ref` | 直接给三个单位 | 由 Mach/来流算 |
| `--y-factor` | Fluent y 乘它得到 CGNS y | `1` |
| `--l-ref` | 一个 CGNS 长度单位多少米 | `1` |
| `--tw` | `T_w/T_inf` | 第一个剖面点 |
| `--cf` | 壁面摩擦系数 | 无（用壁面梯度） |
| `--retau` | `auto` 或数值 | `auto` |
| `--order` | Lagrange 阶数 | `6` |
| `--stress-scale` | `auto`、`none` 或数值 | `auto` |
| `--no-density-correct` | 不做 `rho/rho_w` 修正 | 关 |

---

## 8. 输出格式

### `target.dat`

```
# y uu uv uw vv vw ww Lx Ly Lz
0.0000000000e+00 0.0000000000e+00 ...
4.3000000000e-07 6.1399112900e-09 ...
```

- 第一行是表头，`read_target` 无条件跳过；
- 每行 10 个数，顺序 `y uu uv uw vv vw ww Lx Ly Lz`；
- `uu/uv/...` 是速度单位的平方（代码单位，`U_inf=1`）；
- `Lx/Ly/Lz` 必须是正数；
- 行数 = 入口块 `nj`，`y` 和网格逐行对齐（容差 `1e-4 max(1,|y|)`）。

### `flow1d-inlet.dat`

```
# y rho u v T
0.0000000000e+00 5.6320990e-01 0.0000000000e+00 0.0000000000e+00 1.7755370e+00
...
```

`inflow.py` 读 5 列 `y rho u v T`；`w` 取 0。

### 和 `input.json` 对接

```json
"digitalfilter": {
    "target": "target.dat",
    "seed": 1,
    "temperature": 1.0,
    "u0": 1.0,
    "period": 1.0,
    "initial": true
},
"boundary": {
    "inflow_profile": "flow1d-inlet.dat"
}
```

`digitalfilter.u0` 是 DF 的时间尺度（`Plan.tau = Lx/u0`），代码里速度单位是 `U_inf=1`，所以 `u0=1` 和这套 target 自洽；不要把它和 `--u-ref` 混了。

---

## 9. 常见问题

**行数不匹配**：`target.dat` / `flow1d-inlet.dat` 的行数必须等于入口块 `nj`。如果 CGNS 是 `--i/--k` 取错了线，或者 `--zone` 选错，行数会对不上。程序不插值。

**`y` 不从 0 开始或不单调**：入口 j 线必须从壁面 `y=0` 开始、严格递增。`make_target.py` 会直接报错。如果 CGNS 的入口块 j 方向是从上往下，先在网格生成里翻转，不要在这里硬改。

**`Re_tau` 超出 204.8–1113.4**：见 4.3。短时间可以用 clamp，正式算建议换数据库或调整工况让 `Re_tau` 落进区间。

**`target` 报 “not positive semidefinite”**：脚本已经做了投影；如果还报，检查是不是 `--stress-scale` 给了负数，或者数据库文件被改过。可以先用 `--stress-scale none` 看原始数据库能不能过。

**`delta99` 明显偏小**：Fluent 的线没有伸到 `1.5 delta99` 以外，`U_e` 取小了。把线拉长重新导出。

**单位错**：最常见的两个错是 `--y-factor` 和 `--l-ref`。先看程序打印的 `Re/L`，乘参考长度和 `input.json` 的 `Re` 对比；再检查 `delta99` 是不是和你预期的边界层厚度一个量级。

**壁面温度不一致**：`--tw` 要和 `input.json` 的 `boundary.wall_temperature` 一致，否则 `rho_w`、`T_w` 和求解器给的不一样，入口会有温度/密度跳变。

**入口是三维、展向不均匀**：这个 target 是一维的（只沿 j）。展向变化大时，先在 Fluent 里沿 z 平均，或者把入口块改成展向周期/均匀。

---

## 10. 物理口径提醒

- **RANS 只当“定标器”**：用它拿 `Re_tau`、`delta99`、`U(y)`、`rho(y)`、`T(y)`、`Cf`；**不要**用 SA/SST 的 `k` 去造 `R_ij`（各向异性是错的）。`R_ij` 来自同 `Re_tau` 的 DNS 数据库。
- **`delta99`、`U(y)`、`R_ij` 必须来自同一个状态**：如果 `delta99` 用 RANS、`R_ij` 用另一个 `Re_tau` 的数据库，入口的湍流强度和厚度会对不上。
- **层流的 CLBL 不能用来给湍流入口的 `delta99`**：`src/utils/clbl.py` 是二维可压层流边界层，没有涡黏；层流 `delta99 ~ 5.0 x/sqrt(Re_x)`，湍流 `~0.37 x/Re_x^{1/5}`，`Re_x=1e6` 时差约 4.7 倍。湍流入口的 `delta99` 用 Fluent RANS 或同 `Re_tau` 的 DNS 剖面。
- **入口 j 线要和 `inflow_profile` 同一站位、同一块**：两个文件都按这条 j 线逐行对齐，程序不插值。
