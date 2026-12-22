# DPLUR / DP2M 隐式时间推进：推导、推进流程与 SSP-RK3 对比

本文档推导 `openjaxTur` 计划加入的非定常隐式时间推进方法——**双时间步 BDF2/DP2M + 对角预条件数据并行松弛（DPLUR）**，并说明它如何嵌入现有求解器、与现有显式 SSP-RK3 的差异。公式与参数取自公开文献：

- M. P. Martín, G. V. Candler, *A parallel implicit method for the direct numerical simulation of wall-bounded compressible turbulence*, J. Comput. Phys. **215** (2006) 153–171.
- M. J. Wright, G. V. Candler, D. Bose, *Data-parallel lower-upper relaxation method for the Navier–Stokes equations*, AIAA J. **34** (1996) 1371–1377.
- S. Yoon, A. Jameson, *An LU-SSGS implicit algorithm for the Euler equations using a fully implicit residual*, AIAA J. **26** (1988) 1025–1026.
- G. V. Candler, M. J. Wright, J. D. McDonald, *Data-parallel lower-upper relaxation method for reacting flows*, AIAA J. **32** (1994) 2380–2386.

---

## 0. 一句话结论

显式 SSP-RK3 每步做 3 次空间残差求值，但步长受对流 CFL 与粘性 `ρΔx²/μ` 稳定性限制；DPLUR 把时间推进换成隐式 BDF2（或 DP2M），每个物理步用若干次**伪时间内迭代**解一个线性化隐式方程，每次内迭代只需 **1 次空间残差 + `m_max` 次便宜的邻点松弛 + 1 次对角标量除法**。它允许把 `Δt` 放大 10～40 倍（论文：壁面边界层 RK3 稳定极限 CFL=1，DP2 到 CFL=40 仍稳定、CFL=20 仍准确），以每步更高的代价换取总步数大幅减少。松弛过程完全数据并行、没有 LU-SGS 的串行前后扫，适合 GPU 和多块结构网格。

---

## 1. 记号与半离散方程

守恒变量（`openjaxTur` 的 5 个 Euler 分量）：

$$U = (\rho,\; \rho u,\; \rho v,\; \rho w,\; \rho E)^T$$

半离散方程写成

$$\frac{dU}{dt} = L(U), \qquad L(U) = -\left(\frac{\partial F}{\partial x} + \frac{\partial G}{\partial y} + \frac{\partial H}{\partial z}\right) + L_v(U)$$

其中 `F, G, H` 为无粘通量，`L_v` 为粘性项。在 `openjaxTur` 中：

- `L(U)` 由 `solver.inviscid_rhs`（无粘）与 `viscous.viscous_rhs`（粘性）相加得到；整步组装在 `kernels.solve_step`（单块整步 jit 走 `kernels.whole_step`）。
- 曲线结构网格上，无粘 RHS 的口径是

$$\left(\frac{dU}{dt}\right)^{inv}_{i} = -A_{jac}\,\frac{\hat F_{i+1/2} - \hat F_{i-1/2}}{h_\xi}$$

其中 `\hat F` 是**面积加权通量**（`solver.steger_warming` 用该方向余子式 `(A1,A2,A3)` 作“法向量”，自带面面积 `ss=|A|`），`A_{jac}=1/J`，`h_\xi` 是该计算方向步长 `dxs[axis]`。方向 `\alpha` 的谱半径（最大特征值）为

$$\Gamma_\alpha = |u\cdot A_\alpha| + c\,|A_\alpha|, \qquad |A_\alpha| = ss_\alpha = \sqrt{A_{1}^2+A_{2}^2+A_{3}^2}$$

这正是 `solver.convective_cfl` 使用的口径：`dt * |Ajac| * (|u·A_\alpha| + c·|A_\alpha|) / h_\alpha`。后面隐式对角项必须用同一套度量，才能和显式 RHS 的单位、尺度一致。

---

## 2. 现有显式 SSP-RK3 回顾

`solver.rk3_q1/q2/q3` 与 `kernels.solve_step` 实现的三阶强稳定 Runge–Kutta（SSP-RK3）：

$$U^{(1)} = U^n + \Delta t\,L(U^n)$$

$$U^{(2)} = \frac{3}{4}U^n + \frac{1}{4}\big(U^{(1)} + \Delta t\,L(U^{(1)})\big)$$

$$U^{n+1} = \frac{1}{3}U^n + \frac{2}{3}\big(U^{(2)} + \Delta t\,L(U^{(2)})\big)$$

特点：

- 时间三阶精度，局部截断误差 \(O(\Delta t^4)\)。
- 显式条件稳定：线性分析中 SSPRK(3,3) 的稳定域沿虚轴约到 \(\sqrt{3}\)、沿负实轴约到 \(2.512\)；计入非线性、边界、粘性与高阶空间格式后，实际算例通常取 CFL \(\lesssim 1\)（论文壁面边界层的 RK3 稳定极限就是 CFL = 1）。粘性项的特征值落在负实轴，量级 \(\Delta t \lesssim \rho\Delta x^2/\mu\)，近壁或小网格上 \(\Delta x^2\) 往往比对流限制更苛刻。
- 每步 3 次 `L(U)` 求值，每次含通量分裂、重构、边界准备、粘性导数、跨块 halo 交换。
- 全部数据并行；多块每阶段同步交换一次守恒量鬼胞。

---

## 3. 隐式时间离散：BDF2 与 DP2M

### 3.1 BDF2（论文式 (8)）

$$\frac{3U^{n+1} - 4U^n + U^{n-1}}{2\Delta t} + \frac{\partial F^{n+1}}{\partial x} + \frac{\partial G^{n+1}}{\partial y} + \frac{\partial H^{n+1}}{\partial z} = 0$$

时间二阶精度，需要 `U^n` 与 `U^{n-1}` 两份历史。用 `L(U)` 记号即

$$\frac{3U^{n+1} - 4U^n + U^{n-1}}{2\Delta t} - L(U^{n+1}) = 0$$

### 3.2 DP2M（论文式 (24)）

$$\frac{3U^{n+1} - 4U^n + U^{n-1}}{2\Delta t} + \frac{1}{2}\left(\frac{\partial F^n}{\partial x}+\frac{\partial G^n}{\partial y}+\frac{\partial H^n}{\partial z}\right) + \frac{1}{2}\left(\frac{\partial F^{n+1}}{\partial x}+\frac{\partial G^{n+1}}{\partial y}+\frac{\partial H^{n+1}}{\partial z}\right) = 0$$

即 BDF2 左端配 Crank–Nicolson 的平均通量。两者都是二阶；论文的一维行波测试显示 DP2（式 8）在较大 CFL、内迭代未完全收敛时出现色散振荡，DP2M 的数值耗散略大但把色散误差显著压低，壁面边界层测试中 DP2M 也更稳定、对 \(\epsilon\) 不敏感。论文因此推荐 DP2M；本实现两种变体都保留，默认取 `dp2`（原因见第 9 节：式 (25) 的对角 `Δt/2` 与残差 `Δt` 不匹配，高 CFL 下 `dp2m + bdf2` 内迭代不收敛，而 `dp2` 与 `dp2m + cn` 稳定）。

---

## 4. 线性化与通量雅可比分裂

### 4.1 通量线性化（论文式 (10)–(12)）

在第 `p` 次内迭代的状态 `U^p` 附近一阶展开：

$$F^{n+1} \approx F^p + A^p\,\delta U^p, \qquad A = \frac{\partial F}{\partial U}$$

`G, H` 同理，`\delta U^p = U^{n+1} - U^p`。

### 4.2 雅可比分裂（论文式 (13)–(16)、(19)）

$$A = S\Lambda S^{-1} = A^+ + A^-, \qquad A^+ = S\Lambda^+ S^{-1}, \quad A^- = S\Lambda^- S^{-1}$$

其中 `\Lambda^+`、`\Lambda^-` 是正、负特征波。空间导数用迎风差分：

$$\frac{\partial F^{n+1}}{\partial x} \approx \frac{\partial F^p}{\partial x} + A^p\frac{\partial(\delta U^p)}{\partial x} = \frac{\partial F^p}{\partial x} + \frac{1}{\Delta x}\big(A_+\nabla_x + A_-\Delta_x\big)^p\delta U^p$$

$$\nabla_x \delta U = \delta U_{i,j,k} - \delta U_{i-1,j,k}, \qquad \Delta_x \delta U = \delta U_{i+1,j,k} - \delta U_{i,j,k}$$

式 (19) 里的 `A` 是法向无粘通量对守恒量的 5×5 雅可比 `A = ∂F_n/∂U`，`A_± = ½(A ± Γ I)` 再作用到 `δU` 上；DPLUR 从不组装、也不求逆块七对角矩阵，但**需要做雅可比-向量乘** `A·δU`（不是把 `A` 当成标量）。对法向量 `n = (n_x, n_y, n_z)`（曲线网格上取该方向的余子式向量 `(A1, A2, A3)`，已含面面积 `ss = |n|`），

$$F_n = \big(\rho u_n,\; \rho u\,u_n + p n_x,\; \rho v\,u_n + p n_y,\; \rho w\,u_n + p n_z,\; (\rho E + p)\,u_n\big), \qquad u_n = u\cdot n$$

记 `δu = (δ(ρu) − u δρ)/ρ`、`δv`、`δw` 同理，`δu_n = n·δu`，则

$$\delta p = (\gamma-1)\big[\delta(\rho E) - u\cdot\delta(\rho\mathbf{u}) + \tfrac{1}{2}|\mathbf{u}|^2\,\delta\rho\big]$$

$$\delta F_n = \begin{pmatrix} u_n\,\delta\rho + \rho\,\delta u_n \\ u_n\,\delta(\rho u) + \rho u\,\delta u_n + n_x\,\delta p \\ u_n\,\delta(\rho v) + \rho v\,\delta u_n + n_y\,\delta p \\ u_n\,\delta(\rho w) + \rho w\,\delta u_n + n_z\,\delta p \\ u_n\,\big(\delta(\rho E) + \delta p\big) + (\rho E + p)\,\delta u_n \end{pmatrix}$$

于是 `A_± δU = ½(A δU ± Γ δU)`，谱半径 `Γ = |u·n| + c|n|`（单位法向时退化为论文式 (19) 的 `|u·\hat n| + c`；面面积 `|n|` 同时出现在 `u_n` 和 `Γ` 里，与 `inviscid_rhs` 的面积加权通量同口径）。

`fluxsplit.py` 目前只有 Steger–Warming 分裂和若干黎曼通量，没有雅可比-向量乘函数；实现时新增一个（如 `flux_jacobian_vec(cons, delta, gamma, normal)`），并用复步或中心差分核对 `A·δU` 与 `∂F_n/∂U` 一致。

---

## 5. 内迭代方程（论文式 (17)–(18)）

把 `U^{n+1} = U^p + \delta U^p` 代入 BDF2：

$$\frac{3}{2}(U^p + \delta U^p) - 2U^n + \frac{1}{2}U^{n-1} = -\Delta t\left(\frac{\partial F}{\partial x} + \frac{\partial G}{\partial y} + \frac{\partial H}{\partial z}\right)^p - \Delta t\left[\frac{1}{\Delta x}(A_+\nabla_x + A_-\Delta_x) + \cdots\right]^p \delta U^p$$

把含 `\delta U^p` 的对角部分（`\nabla_x` 与 `\Delta_x` 里与自身点相减产生的项）收集到左端，注意 `\nabla_x` 的 `\delta U_{i,j,k}` 与 `\Delta_x` 的 `-\delta U_{i,j,k}` 合起来给出 `(A_+ - A_-) = \Gamma_A I`，得到论文式 (20)：

$$\left[\frac{3}{2}I + \Delta t\left(\frac{\Gamma_A}{\Delta x} + \frac{\Gamma_B}{\Delta y} + \frac{\Gamma_C}{\Delta z}\right)^p I\right]\delta U^p = -\left(\frac{3}{2}U^p - 2U^n + \frac{1}{2}U^{n-1}\right) - \Delta t\left(\frac{\partial F}{\partial x}+\frac{\partial G}{\partial y}+\frac{\partial H}{\partial z}\right)^p$$

$$\quad - \frac{\Delta t}{\Delta x}\big(A_-\delta U_{i+1,j,k} - A_+\delta U_{i-1,j,k}\big)^p - \frac{\Delta t}{\Delta y}\big(B_-\delta U_{i,j+1,k} - B_+\delta U_{i,j-1,k}\big)^p - \frac{\Delta t}{\Delta z}\big(C_-\delta U_{i,j,k+1} - C_+\delta U_{i,j,k-1}\big)^p$$

左端是块七对角矩阵（对角 5×5 块 + 六个邻点 5×5 块）。直接求逆昂贵且难并行；DPLUR 把邻点项移到右端、只保留对角标量矩阵，用迭代把邻点贡献补回来。

**与 `openjaxTur` 的符号对齐**：仓库里 `L(U) = -(\partial F/\partial x + \partial G/\partial y + \partial H/\partial z) + L_v`，所以式 (20) 右端残差可写成

$$R_{res}(U^p) = \Delta t\,L(U^p) - \left(\frac{3}{2}U^p - 2U^n + \frac{1}{2}U^{n-1}\right)$$

（粘性打开时 `L(U^p)` 含 `L_v`，并把粘性谱半径并入对角，见第 8 节。）

---

## 6. 第一步：对角预条件得 `\delta U^{(0)}`（论文式 (21)）

忽略式 (20) 的全部邻点项，右端除以对角标量：

$$D = \frac{3}{2} + \Delta t\left(\frac{\Gamma_A}{\Delta x} + \frac{\Gamma_B}{\Delta y} + \frac{\Gamma_C}{\Delta z}\right)^p$$

$$\delta U^{(0)} = D^{-1}\left[\Delta t\,L(U^p) - \left(\frac{3}{2}U^p - 2U^n + \frac{1}{2}U^{n-1}\right)\right]$$

`D` 是逐点标量（每点一个数，对 5 个守恒分量相同），求逆就是逐点除法。这一步只算 **1 次 `L(U^p)`**，与 RK3 的一个阶段同价。

---

## 7. 第二步：`m_max` 次数据并行松弛（论文式 (22)）

对 `m = 1, \dots, m_{max}`：

$$\delta U^m = D^{-1}\Big[\Delta t\,L(U^p) - \left(\frac{3}{2}U^p - 2U^n + \frac{1}{2}U^{n-1}\right)$$

$$\qquad - \frac{\Delta t}{\Delta x}\big(A_-\delta U^{m-1}_{i+1,j,k} - A_+\delta U^{m-1}_{i-1,j,k}\big) - \frac{\Delta t}{\Delta y}\big(B_-\delta U^{m-1}_{i,j+1,k} - B_+\delta U^{m-1}_{i,j-1,k}\big) - \frac{\Delta t}{\Delta z}\big(C_-\delta U^{m-1}_{i,j,k+1} - C_+\delta U^{m-1}_{i,j,k-1}\big)\Big]$$

然后 `\delta U^p = \delta U^{m_{max}}`。论文取 `m_{max} = 4`。

关键性质：

- **不重算通量与残差**：松弛只做邻点 `\delta U` 的 `A_\pm` 乘加，`L(U^p)` 与对角 `D` 全程共享第 6 节算好的那一份。
- **无串行前后扫**：每个网格点同时读上一轮 `\delta U^{m-1}` 的邻点、写自己的 `\delta U^m`，与显式格式一样是纯数据并行，适合 GPU；多块/多卡时每次松弛只需交换 `\delta U` 的一层鬼胞（与 RK3 阶段的守恒量交换同一机制）。
- 这正区别于经典 LU-SGS（Yoon–Jameson）：LU-SGS 用 `i=1..N` 前扫、`i=N..1` 后扫，有沿网格的串行依赖；DPLUR 用 `m_{max}` 次 Jacobi 式松弛近似 LU 分解的传播效果，消除了数据依赖。

**曲线网格替换规则**：把上式中每方向算子统一写成

$$\frac{\Delta t}{\Delta x_\alpha}\,(A_\alpha^- \delta U_{+} - A_\alpha^+ \delta U_{-}) \;\longrightarrow\; \frac{\Delta t\,|A_{jac}|}{h_\alpha}\big(\hat A_\alpha^- \delta U_{+} - \hat A_\alpha^+ \delta U_{-}\big)$$

其中 `\hat A_\alpha^\pm = \frac{1}{2}(\hat A_\alpha \pm \Gamma_\alpha I)`，`\Gamma_\alpha = |u\cdot A_\alpha| + c|A_\alpha|`（含面面积），`|A_{jac}|/h_\alpha` 与 RHS 的差分口径一致；对角项对应为 `\Delta t\,|A_{jac}|\,\Gamma_\alpha/h_\alpha`。这样隐式算子与 `inviscid_rhs` 的尺度严格匹配，量纲和 CFL 报告一致。

---

## 8. 粘性项与粘性谱半径（论文式 (23)）

粘性流动中把 `L(U^p)` 换成含粘性的全残差 `L = L_{inv} + L_v`，并把谱半径改为

$$\Gamma_{Av} = \Gamma_A + \frac{2\gamma\mu}{\Pr\,\rho\,\Delta x}, \qquad \Gamma_{Bv} = \Gamma_B + \frac{2\gamma\mu}{\Pr\,\rho\,\Delta y}, \qquad \Gamma_{Cv} = \Gamma_C + \frac{2\gamma\mu}{\Pr\,\rho\,\Delta z}$$

其中 `\gamma` 比热比、`\mu` 动力粘性（`openjaxTur` 的 Sutherland 公式）、`\Pr` 层流普朗特数（`PhysParams.Pr`，缺省 0.7）。曲线网格上，粘性项在 `viscous.py` 里的离散是：先 `cov` 求协变导数（少一次 `Ajac`），`Ev` 乘 `Ajac·A_\alpha`，`viscous_divergence` 对 `Ev` 沿计算方向做 `cd_along_axis(..., dxs[axis])` 差分后再乘一次 `Ajac`。所以粘性算子的特征值量级为 `|Ajac|^2·|A_\alpha|^2·\mu/(\rho h_\alpha^2)`（`J^{-2} A^2/h^2`）；而隐式对角写成 `\Delta t\,|A_{jac}|\,\Gamma_{\alpha v}/h_\alpha` 时（对流项见第 1 节），要匹配它，`\Gamma_{\alpha v}` 里只需再带**一次** `|Ajac|`：

$$\Gamma_{\alpha v} = \Gamma_\alpha + \frac{2\gamma\mu}{\Pr\,\rho}\,\frac{|A_{jac}|\,|A_\alpha|^2}{h_\alpha}$$

直角网格（`Ajac=1`、`|A_\alpha|=1`、`h_\alpha=\Delta x`）退化为论文式 (23) 的 `2\gamma\mu/(\Pr\rho\Delta x)`；代入对角后得到 `\Delta t\,2\gamma\mu|A_{jac}|^2|A_\alpha|^2/(\Pr\rho h_\alpha^2)`，与粘性 RHS 特征值同阶。有涡黏的模型（`bl`/`les-sm`/`les-dsm`/`les-wale`）用 `\mu_{eff} = \mu + \mu_t`：`viscous_fluxes` 算 Ev 时本来就要算 `\mu_t`，DPLUR 用 `flux_mu_t_kernel`（`viscous_fluxes(..., return_mu_t=True)`）在同一次调用里把内区 `\mu_t` 顺带交回，传给 `dplur_pack(..., mu_t=...)` 并入 `\Gamma_{\alpha v}`。Pr 仍用层流普朗特数 `\Pr`（对含 `\mu_t` 的热扩散 `\mu/\Pr + \mu_t/\Pr_t` 仍是保守上界）；固定点不受影响，只改变预条件强弱。`les-sm`/`les-dsm` 小算例已验证：小步长与 RK3 对拍、CFL≈0.88 时 `p_max=20` 内收敛。

对角 `D` 与邻点系数相应换成 `\Gamma_{\alpha v}`。

---

## 9. DP2M 的内迭代形式（论文式 (25)）

把式 (24) 按同样步骤展开、把 `\delta U^p` 的对角项收进左端，得到论文式 (25)：

$$\left[\frac{3}{2}I + \frac{\Delta t}{2}\left(\frac{\Gamma_A}{\Delta x}+\frac{\Gamma_B}{\Delta y}+\frac{\Gamma_C}{\Delta z}\right)^p I\right]\delta U^m = -\left(\frac{3}{2}U^p - 2U^n + \frac{1}{2}U^{n-1}\right) - \Delta t\left(\frac{\partial F}{\partial x}+\frac{\partial G}{\partial y}+\frac{\partial H}{\partial z}\right)^p$$

$$\quad - \frac{\Delta t}{2\Delta x}\big(A_-\delta U_{i+1,j,k} - A_+\delta U_{i-1,j,k}\big)^{m-1} - \frac{\Delta t}{2\Delta y}\big(B_-\delta U_{i,j+1,k} - B_+\delta U_{i,j-1,k}\big)^{m-1} - \frac{\Delta t}{2\Delta z}\big(C_-\delta U_{i,j,k+1} - C_+\delta U_{i,j,k-1}\big)^{m-1}$$

与 DP2（式 (22)）的差别：

- 对角项：`\Delta t \to \Delta t/2`；
- 邻点松弛项：`\Delta t/\Delta x \to \Delta t/(2\Delta x)`；
- 残差项保持 `\Delta t\,L(U^p)`（按论文原文）。

用 `openjaxTur` 的 `L(U)` 记号写：

$$D_{2M} = \frac{3}{2} + \frac{\Delta t}{2}\sum_{\alpha}\frac{|A_{jac}|\,\Gamma_{\alpha v}}{h_\alpha}$$

$$\delta U^{(0)} = D_{2M}^{-1}\left[\Delta t\,L(U^p) - \left(\frac{3}{2}U^p - 2U^n + \frac{1}{2}U^{n-1}\right)\right]$$

$$\delta U^m = \delta U^{(0)} - D_{2M}^{-1}\frac{\Delta t}{2}\sum_{\alpha}\frac{|A_{jac}|}{h_\alpha}\big(\hat A_\alpha^-\delta U^{m-1}_{+\alpha} - \hat A_\alpha^+\delta U^{m-1}_{-\alpha}\big)$$

DP2 只需把 `\frac{1}{2}` 换成 `1`（`D = 3/2 + \Delta t\sum\cdots`，邻点系数 `\Delta t\sum\cdots`）。

> 注（固定点歧义及实现取舍）：论文式 (25) 的残差项按原文写的是 `-\Delta t(\partial F/\partial x)^p`，而式 (24) 严格展开后残差应为 `-\frac{\Delta t}{2}[(\partial F/\partial x)^n + (\partial F/\partial x)^p]`（Crank–Nicolson 的平均）。两者固定点不同：
>
> - 按论文式 (25)：`\delta U \to 0` 时 `3/2 U^p - 2U^n + 1/2 U^{n-1} = \Delta t\,L(U^p)`，即**纯 BDF2**（式 (8)）；
> - 按严格式 (24)：固定点为 `3/2 U^{n+1} - 2U^n + 1/2 U^{n-1} = \frac{\Delta t}{2}[L(U^n) + L(U^{n+1})]`，即 **CN-BDF2**（式 (24)）。
>
> 论文自己标注 DP2M 为式 (24)，式 (25) 应是其内迭代形式，原文这一处不一致；两种固定点都是时间二阶，但线性放大因子不同：对 `dU/dt = i\omega U`（`\theta = \omega\Delta t`），BDF2 的 `|G| \le 1` 且随 `\theta` 增大而衰减（`\theta=1` 时 0.933），CN-BDF2 的 `|G| > 1` 且随 `\theta` 增大而放大（`\theta=1` 时 1.182），后者对高频是中性偏放大的。因此：
> **实现与默认取值（长跑实测后修正）**：两种固定点都实现——`time.implicit_residual = "bdf2"` 用 `res = \Delta t L(U^p) - (\frac32 U^p - 2U^n + \frac12 U^{n-1})`；`time.implicit_residual = "cn"` 用严格式 (24) 的残差 `res = \frac{\Delta t}{2}(L(U^n) + L(U^p)) - (\frac32 U^p - 2U^n + \frac12 U^{n-1})`（`L(U^n)` 取本步 p=0 那次残差，首步 BDF1 仍走 `\Delta t L(U^p) - (U^p - U^n)`）。
>
> **默认 `time.implicit_variant = "dp2"`（式 (22)，对角与残差同为 `Δt`）**，`dp2m` 保留为可选项。原因：`dp2m + bdf2` 按论文式 (25) 对角是 `Δt/2` 而残差是 `Δt·L(U^p)`，两者不匹配——粗网格 3D 粘性算例 CFL≈0.9 时外层迭代矩阵谱半径约 1 甚至 >1，内迭代残差先降到 `1e-6` 再回升、20 次不收敛；同一算例 `dp2 + bdf2`（对角 `Δt`）与 `dp2m + cn`（固定点 CN-BDF2，与 `Δt/2` 对角匹配）都能在 4～12 次内收敛并长跑 100 步稳定。因此默认 `dp2 + bdf2`，`dp2m` 建议只在中小 CFL 或配 `residual="cn"` 时使用。测试覆盖 DP2/DP2M 与 BDF2/CN 四种组合同 RK3 小步长解的对拍。

---

## 10. 完整时间推进流程

每个物理步 `n \to n+1`：

```
输入：U^n, U^{n-1}, Δt, m_max（默认 4）, p_max（默认 20）, ε（默认 1e-5～1e-6）

1. p = 0:  U^p = U^n（先 prepare 写边界点/鬼层并做跨块交换）
   （当前实现不做外推初值，U^p 从 U^n 起步）

2. 对 p = 0, 1, ..., p_max-1:

   a. 算残差：R = L(U^p)   ← 1 次 inviscid_rhs + viscous_rhs + 源项（U^p 已是 prepare 后的状态）
   b. 算对角谱半径 Γ_{αv}（含粘性修正）与 D（逐点标量）
   c. 残差组合：res = Δt·R - (3/2·U^p - 2U^n + 1/2·U^{n-1})（BDF1/CN 见上文）
   d. δU = res / D                                   ← 对角预条件 δU^(0)
   e. 对 m = 1..m_max:
        固定边界（壁面/远场/入口）内区边界点上的 δU 置 0
        δU 放进只有 1 层鬼胞的缓冲并填物理边界鬼层（周期复制/出口零梯度/固定边界 0）
        跨块接口只交换这 1 层 δU 鬼胞（单块没有接口交换）
        用 δU 的邻点算松弛项，δU ← (res + 邻点项) / D  ← 数据并行（不重算通量）
        固定边界点上的 δU 再置 0
   f. 收敛判据（式 26）：
        err = mean(|δρ| / ρ0)   （δρ 取 δU 的密度分量，ρ0 为本步起点内区平均密度）
   g. 更新：U^{p+1} = prepare(U^p + δU)（含跨块交换）；若 err ≤ ε 退出

3. 若 p 达到 p_max 仍不收敛：`advance.run` 抛 `RuntimeExecutionError`
   （`runtime error (implicit solver): ... did not converge within p_max=...`）。

4. 收敛后：U^{n+1} = U^p（已 prepare 并跨块交换）
   保存历史：U^{n-1} ← U^n（内区守恒量），U^n ← U^{n+1}
   t ← t + Δt
```

### 10.1 首步起步

BDF2 需要 `U^{n-1}`。第一个物理步用一阶后向 Euler（BDF1）：

$$\frac{U^{n+1}-U^n}{\Delta t} - L(U^{n+1}) = 0$$

对应的内迭代为 `D_1 = 1 + \Delta t\sum|A_{jac}|\Gamma_{\alpha v}/h_\alpha`，`res = \Delta t L(U^p) - (U^p - U^n)`，邻点系数 `\Delta t |A_{jac}|/h_\alpha`（无 `1/2`，DP2M 也走这一支）。第一步局部误差 \(O(\Delta t^2)\)，不破坏整体二阶精度。续算时从检查点 `_hist{块号}` 恢复 `U^{n-1}` 接着走 BDF2；从 RK3 检查点续算到 DPLUR、或续算发生网格/物性迁移时没有可用历史，提示后从 BDF1 起步。

### 10.2 收敛判据（论文式 (26)）

$$\frac{1}{N_x N_y N_z}\sum_{i,j,k}\frac{|\delta\rho^p|}{\rho_0} \le \epsilon$$

`\rho_0` 为参考密度（可取初始场或来流密度）。它衡量的是**伪时间内迭代**的残差，不是物理时间残差；`ε` 太松会引入时间精度误差（论文：壁面边界层 `ε > 10^{-5}` 时误差超过 10%，推荐 `ε = 10^{-6}`），太紧则内迭代次数增加。论文推荐 `m_{max}=4`、`p_{max}=20`、`ε=10^{-6}`（DNS 压缩湍流）。

### 10.3 参数

| 参数 | 含义 | 论文推荐 | 说明 |
|---|---|---|---|
| `m_{max}` | 每次内迭代的松弛次数 | 4 | 太小则 LU 近似差、难收敛；太大则每步变贵 |
| `p_{max}` | 每个物理步最多内迭代次数 | 20 | 到 `p_{max}` 未收敛应报错 |
| `ε`（`time.eps`） | 密度 L1 相对变化的收敛容差 | \(10^{-6}\) | 精度与代价的折中，按算例调；配置缺省 `1e-5` |
| `CFL` | `Δt = CFL · Δt_{max}` | 5～20 | 由精度而非稳定性限制；论文压缩边界层 CFL=20 仍准确、CFL=40 略偏离 |

配置键：`time.scheme`（`rk3`/`dplur`，缺省 `rk3`）、`time.implicit_variant`（`dp2`/`dp2m`，缺省 `dp2`）、`time.implicit_residual`（`bdf2`/`cn`，缺省 `bdf2`）、`time.m_max`（缺省 4）、`time.p_max`（缺省 20）、`time.eps`（缺省 `1e-5`）；命令行对应 `--time-scheme`、`--implicit-variant`、`--implicit-residual`、`--m-max`、`--p-max`、`--eps`。

---

## 11. 与 SSP-RK3 的逐项对比

| 维度 | 显式 SSP-RK3（现状） | 隐式 BDF2/DP2M + DPLUR |
|---|---|---|
| 时间精度 | 三阶（局部 \(O(\Delta t^4)\)） | 二阶（局部 \(O(\Delta t^3)\)） |
| 稳定性 | 条件稳定：对流 CFL ≲ 1；粘性 \(\Delta t \lesssim \rho\Delta x^2/\mu\) | 近似隐式，线性意义下可用大 CFL；论文：RK3 极限 CFL=1，DP2 稳定到 CFL=40，DP2M 更稳 |
| 每步 RHS 求值 | 3 次 | `p` 次（`p` = 实际内迭代次数，通常 2～5） |
| 每步附加运算 | 无 | 每次内迭代 `m_{max}` 次邻点松弛 + 对角标量除法；不重算通量 |
| 每步成本量级 | `3 × cost(L)` | `p × (cost(L) + m_{max} × cost(邻点乘加))`，约为 `p` 次 RHS |
| 总成本 | 步数多 | 步数少 `Δt_{imp}/Δt_{RK3}` 倍；净收益 ≈ `(Δt_{imp}/Δt_{RK3}) / (p × 每步成本比)` |
| 论文实测 | 基准 | 各向同性湍流 CFL=2.8 vs RK4 CFL=0.7：快 2～3 倍；Ma=2.32 压缩边界层 CFL=20 vs RK3 CFL=1：DP2 约 17 倍、DP2M 约 6 倍（`IC_{DP2M}=0.16`）；不可压边界层 CFL=2.5：DP2M 反而比 RK3 CFL=0.8 贵 22%～29%，无明显收益 |
| 内存 | 状态 + 阶段增量（two-float 双份） | 额外保存 `U^n`、`U^{n-1}`、`δU` 当前与上一轮、谱半径/对角场；two-float 下更多 |
| 并行模式 | 纯数据并行，每阶段 1 次 halo 交换 | 松弛同样纯数据并行，但每次松弛（`m_{max}` 次/内迭代）与每次内迭代都要 halo 交换；没有 LU-SGS 串行扫 |
| 边界/入口/湍流 | 每阶段走 prepare，数字滤波、SA/SST、边界回调、检查点已接好 | 内迭代里复用同一套 prepare/边界/halo；数字滤波入口、SA/SST 湍流输运、边界回调/脚本、检查点历史已适配（见第 12 节） |
| 适用场景 | 对流主导、步长不受刚性限制；或不可压/低马赫数（隐式收益小） | 近壁粘性刚性大、声速大导致显式步长极小的可压缩湍流/边界层；想用大物理步长推进的非定常问题 |

**一句话**：RK3 是“每步便宜但步数多”；DPLUR 是“每步贵（内迭代）但步数少、且 `Δt` 可放大”。DPLUR 不改变空间离散与通量格式，只替换时间推进；收敛后的 `U^{n+1}` 满足隐式时间离散方程，时间二阶。对不可压/低马赫数流动，论文明确指出显式 RK 的步长限制不严，隐式没有明显成本优势，因此新方法应作为**可选时间推进**（默认仍为 `rk3`），只在可压缩、近壁刚性算例上启用。

---

## 12. 在 `openjaxTur` 中的实现落点

- **分支**：`feat/advanced-methods`（worktree `openjaxTur-wt-adv`），不新增 `.py` 源文件；测试新增 `tests/test_dplur.py`。
- **数学核（`solver.py`）**：`flux_jacobian_vec`（解析 `A·δU`，不组装 5×5 矩阵）、`dplur_pack`（对角 `D`、`Γ_{αv}`、各方向邻点系数，逐点标量场；`mu_t` 给出时用 `μ_eff = μ + μ_t`）、`dplur_residual`（BDF1/BDF2/CN 残差）、`dplur_relax`（一次数据并行松弛，邻点用 1 层鬼胞 δU）、`dplur_transport_pack` / `dplur_relax_transport`（输运行的标量对角与邻点松弛）、`dplur_pad_delta` / `dplur_zero_fixed_inner`（1 层鬼胞填充与固定边界扰动置零，按行数泛化）、`dplur_error`（收敛判据，可选含输运行）。
- **编排与 jit（`dplur.py`，由 `multiblock.py` 兼容导出）**：`DplurKernels` 封装逐块 jit（`setup`/`pad`/`relax`/`apply`/`rho_mean`）；带涡黏回调的块另用 `flux_mu_t_kernel`（同一次 `viscous_fluxes` 返回 `(Ev, 内区 μ_t)`），层流块仍用 `kernels.flux`；单块 `whole_step_dplur` 把整步编成一个 jit（`lax.while_loop` 跑 p 循环、`lax.fori_loop` 跑 m_max 次松弛，输入状态缓冲捐出）；多块 `dplur_step` 在宿主端逐块调度；δU 用只有 1 层鬼胞的缓冲，跨块交换复用 1 层交换表（`theta_tables` 的 1 层表，`swap_delta`），粘性通量 `Ev` 仍用整层 `swap_ev`。
- **残差复用**：`L(U)` 与 RK3 走同一套 `inviscid_rhs` / `viscous_fluxes` / `viscous_divergence` / 源项与 `prepare` 边界准备，空间离散、通量格式和曲线度量完全一致；混合格式的 θ 场同样复用。
- **推进循环（`advance.py` / `runner.py`）**：`StartedRun` 增加 `hist`、`dplur`、`dplur_first`；每步 `cons, hist, converged, iters = stepper(cons, hist, dt, first)`，未收敛抛 `RuntimeExecutionError`；单块用 `lower().compile()` 预热（不复制状态）；多块首步外每次内迭代重复 `prepare`+跨块交换。
- **配置与装配（`runtime_config.py` / `main.py` / `init.py`）**：`time` 段新增上述六个键与命令行选项；`time.scheme=dplur` 时强制单 FP32（`fp32-exact-coeff`），显式 `two-float` 在配置时拒绝；`m_max`/`p_max` 必须 ≥ 1、`eps > 0`。
- **数字滤波入口（`digital_filter`）**：配置与装配不再拒绝。每个物理步开头用 `digitalfilter.advance_compiled` 推进两次 `dt/2` 得 `middle/end`；内迭代全程用 `end.history`（`t^{n+1}`）prepare 数字滤波块，`DplurKernels` 为它单独编带 history 实参的 `apply`；`implicit_residual="cn"` 的 `rhs_n=L(U^n)` 在步首用 `inlet.history`（`t^n`）准备原始状态单独计算，不与 `end.history` 混用；步末返回 `inlet_end` 与 `cold`，`advance.run` 更新入口状态并复用温度非法检查；`whole_step_dplur`（单块整步 jit）与 `dplur_step`（多块宿主调度）都支持；检查点照常保存 `_df_vf/_df_history/_df_key` 与 `_hist{块号}`，续算恢复随机流与历史。小网格（单块/两块）验证：2 步 DPLUR 与 RK3 差约 `9.6e-4`（dt=1e-5，随 dt 近似线性缩小），续算相对差 `1e-7~3e-7`。
- **边界回调与特殊边界脚本（`specificboundary` / 库 `boundary=`）**：配置与装配不再拒绝。回调块全部物理面/块内周期面边界点上的 δU 置零（`dplur_zero_fixed_inner` / `dplur_pad_delta` 的 `callback=True`，近似 Dirichlet），每次 `apply` 后 `prepare` 重新运行回调刷新边界值；`DplurKernels` 保存 `kernels.sync`，多块 `dplur_step` 在初始和每次 `apply` 后按 `prepare → sync → swap` 顺序（单块 `whole_step_dplur` 无接口同步）；无回调时 `sync` 为 `None`，路径与开销不变。小网格验证：库回调单块/两块与 RK3 差 `2.7e-5~5.3e-5`（dt=1e-4/1e-3）、续算 `2.5e-7`；`blow_suction_wall.py` 脚本对拍 `1.4e-6`。
- **湍流输运方程（SA/SST，分块对角）**：Euler 5 行仍走 `flux_jacobian_vec` + `dplur_pack` + `dplur_relax`；输运行（SA 第 5 行、SST 第 5/6 行）在同一 p 循环里用 `dplur_transport_pack` 的标量对角 `D_t = c0 + Σ w_α Γ_{αt} + dt_eff·slope`（`Γ_{αt} = |u·A_α| + D_eff |Ajac| |A_α|²/h_α`，邻点系数 `c_± = ½w_α(Γ_{αt} ∓ u·A_α)`）与 `dplur_relax_transport` 的标量邻点松弛，不并入 5×5 块。`D_eff` 与破坏项斜率 `slope` 由 `turbulentModel` 的 SA/SST 回调 `diag_fields(cons)` 给出（与 `sa_rhs`/`sst_rhs` 的点隐式因子同口径，壁面 `dw≤0` 层 slope=0）；`tur_rhs` 传 `dt=None` 取真实半离散 RHS；`μ_t` 每 p 次由 `flux_mu_t_kernel` 从 `U^p` 刷新；`dplur_error` 取密度项与各输运行 `mean(|δq|)/max(mean(|q|),1e-12)` 的最大值；`dplur_pad_delta` 按 `delta_inner.shape[0]` 行数分配（5/6/7），固定边界行置零；`_hist` 按 `nvars` 行保存与恢复。小网格验证：SA/SST 与 RK3 小步长对拍相对差 `~4e-6`；单块 50 步、两块 50 步与续算一致（相对差 `1e-6~4e-6`）。
- **历史与检查点（`io.py` / `advance.py`）**：DPLUR 检查点额外写每块内区守恒量 `_hist{块号}`（float32）并在 `_meta` 记 `time_scheme`；`io.load_hist` 读取并核对块号连续、形状 `(nvars, nk, nj, ni)`（nvars 为 5/6/7）、有限；主检查点读取排除 `_hist` 前缀；续算恢复历史接着 BDF2，缺历史或迁移时从 BDF1 起步并提示。
- **测试（`tests/test_dplur.py`）**：解析 `A·δU` 对有限差分；对角/谱半径/粘性项对解析公式（含 `μ_t` 并入对角）；BDF1/BDF2/CN 残差公式；1 层 δU 填充（周期/节点周期/壁面/远场/出口）；单块整步 jit 对 RK3 小步长参考解、宿主多块路径与整步 jit 逐位一致；DP2 与 CN 残差对拍；含粘性壁面对拍；`les-sm` 涡黏进对角且对拍 RK3；两块接口交换对拍；配置校验；`_hist` 读写与错误；CGNS 端到端运行与检查点续算一致性；SA/SST 端到端对拍 RK3、输运行有限、`_hist` 6/7 行、SST 续算与不中断一致。
- **文档**：`README.md` / `README.zh.md` 补充配置与限制说明，`docs/README.md` 指向本文档。

---

## 13. 参考文献

1. M. P. Martín, G. V. Candler, *A parallel implicit method for the direct numerical simulation of wall-bounded compressible turbulence*, J. Comput. Phys. **215** (2006) 153–171.
2. M. J. Wright, G. V. Candler, D. Bose, *Data-parallel lower-upper relaxation method for the Navier–Stokes equations*, AIAA J. **34** (1996) 1371–1377.
3. S. Yoon, A. Jameson, *An LU-SGS implicit algorithm for the Euler equations using a fully implicit residual*, AIAA J. **26** (1988) 1025–1026.
4. G. V. Candler, M. J. Wright, J. D. McDonald, *Data-parallel lower-upper relaxation method for reacting flows*, AIAA J. **32** (1994) 2380–2386.
