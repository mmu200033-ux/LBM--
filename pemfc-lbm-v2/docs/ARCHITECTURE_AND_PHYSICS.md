# PEMFC 多尺度离散体素 LBM 交互式科研工作台 — 项目架构与物理计算逻辑说明（V2.1 / v6）

> 本文档完整说明 `pemfc-lbm-v2` 工程的**目录结构、自洽跨尺度多物理场求解逻辑、真物理时间步瞬态（含一维解析基准）、v6 单一反应率守恒水-氧双向耦合求解器（6 列守恒台账）、前端 WebGL2 双场体渲染机制、以及 29 项独立物理审计与复现方式**。
>
> - 项目根目录：`c:\Users\15263\Desktop\LBM\LBM project\pemfc-lbm-v2\`
> - 物理审计报告：[PHYSICS_AUDIT_REPORT.md](file:///c:/Users/15263/Desktop/LBM/LBM%20project/pemfc-lbm-v2/docs/PHYSICS_AUDIT_REPORT.md)（29 / 29 项全部 ✅ PASS）
> - 一键独立复检脚本：[verify_physics_audit.py](file:///c:/Users/15263/Desktop/LBM/LBM%20project/pemfc-lbm-v2/tools/verify_physics_audit.py)

---

## 一、项目目录结构与各文件夹职责

```text
c:\Users\15263\Desktop\LBM\LBM project\
├── .gitignore                          # Git 忽略规则（排除 .venv-gpu/、gpu_results/、__pycache__/）
├── src/ · test/ · tools/ · index.html  # 旧版 V1 原型工程（已冻结保留，未改动）
└── pemfc-lbm-v2/                       # 【本项目核心目录】PEMFC 多尺度 LBM 工作台 V2.1
    ├── index.html                      # 方案 A（浅灰白科研仪器风）四区单页入口
    ├── package.json                    # 项目脚本入口（serve / test / gpu:steady / gpu:coupled / audit:physics）
    ├── README.md                       # 快速启动与总览说明
    │
    ├── docs/                           # 【项目文档目录】逻辑说明与物理验收报告
    │   ├── ARCHITECTURE_AND_PHYSICS.md # 本文档：全栈架构、跨尺度数据流与 v6 守恒方程逻辑详解
    │   └── PHYSICS_AUDIT_REPORT.md     # 29 项独立物理审计与 Peer-Review 闭环复检报告
    │
    ├── tools/                          # 【离线 GPU/CPU 求解与本地服务工具】
    │   ├── gpu_reconstruct.py          # RTX 4070 三大论文级微结构重构（5.12M–8.18M 格，CL 商业配方 I/C=0.85）
    │   ├── gpu_solve_multiphysics.py   # 自洽跨尺度四场稳态（FP64 PCG）+ 真物理时间步瞬态 + 1D erfc 解析基准
    │   ├── gpu_solve_coupled_w_o2.py   # 【v6 核心】单一反应率守恒三维水-氧双向耦合 + 6 列实时台账求解器
    │   ├── gpu_solve_twophase.py       # D3Q19 Shan-Chen CUDA 伪势内核库与 2×2×2 抗锯齿池化模块
    │   ├── verify_physics_audit.py     # 29 项物理规律与独立守恒自动化审计脚本
    │   ├── serve.mjs                   # 轻量零依赖本地静态预览服务器（默认 http://127.0.0.1:8790/）
    │   ├── export-dat.mjs              # 导出课题组 CUDA 可读 .dat 体素文件（z→y→x 索引）
    │   └── precompute*.mjs             # 标准演示尺寸（demo）CPU 预计算脚本与 worker
    │
    ├── src/                            # 【前端交互引擎与 WebGL2 渲染器（纯 ES Modules）】
    │   ├── main.js                     # 全局状态机、四区联动、控制工况/台账提示与真物理瞬态响应显示
    │   ├── engine/                     # 物理单位、相编码、微结构重构、D3Q7 实时微求解器与导出
    │   ├── visual/                     # Three.js + WebGL2 GLSL3 三维可视化引擎（field-view.js 双场光线步进）
    │   └── ui/                         # 科研界面组件（cache-loader.js / charts.js / inspector.js / polarization.js）
    │
    ├── cache/                          # 【前端直接读取的预计算压缩缓存】
    │   ├── gpu-mp-summary.json         # 全套跨尺度有效物性、MPL/CL 界面边界、erfc 基准与瞬态响应汇总
    │   ├── gpu-*-struct.{json,bin.gz}  # 论文级 2×2×2 显示网格结构代理（带完整 GPU 尺寸元数据）
    │   ├── gpu-mp-*.{json,bin.gz}      # 稳态四场耦合 + 6 工况极化曲线（CL 另附本征常入口基准）
    │   ├── gpu-*-{o2,h2o,electron,proton}.{json,bin.gz} # 90 帧真物理时间步传递瞬态缓存（无假拼 100% 末帧）
    │   └── gpu-*-twophase.{json,bin.gz}# 【v6】90 帧同网格水-氧双向耦合缓存（含每帧 6 列守恒台账）
    │
    ├── gpu_results/                    # 【离线全分辨率未降采样 .npz 原始场（Git 忽略，本地留档）】
    │   ├── overview_fullres_peak.npz   # 284×200×144 峰值工况稳态四场全分辨率数据
    │   ├── ptl_fullres_steady.npz      # 230×168×168 PTL 稳态全分辨率数据
    │   ├── cl_fullres_peak.npz         # 200×160×160 CL 峰值工况稳态四场 + rhs_h2o 全分辨率数据
    │   └── *_coupled_w_o2_fullres.npz  # 三模型水-氧耦合末态全分辨率 (solid, phi_liquid, o2, o2_transport)
    │
    ├── cuda/                           # 原生 CUDA C++ 参考源码
    ├── test/                           # Node.js 单元测试套件（18 项全部通过）
    ├── vendor/                         # 本地打包的 Three.js 与 OrbitControls（离线零外网依赖）
    └── .venv-gpu/                      # 独立 Python 3.12 + CuPy CUDA 12.x 运行环境（Git 忽略）
```

---

## 二、双向自洽跨尺度数据流架构

系统采用 **“细尺度 CL 有效物性探针 → 1:1 向上传递至全栈总览 → 全栈总览 MPL/CL 界面条件向下驱动细尺度 CL”** 的闭环多尺度链路，彻底取消人工放大电导率和手写入口浓度：

```mermaid
flowchart LR
    subgraph MULTISCALE["RTX 4070 自洽多尺度计算链 (tools/)"]
        P["1. CL 5.12M 细尺度探针\n(I/C=0.85, por=38.0%)\nD_eff/D0=2.27% · kappa_eff=0.5569 S/m\nsigma_eff=211.4 S/m"]
        O["2. Overview 8.18M 全栈四场\n1:1 注入 CL kappa_eff (ratio=1.000x)\n6 工况 0.04 -> 1.39 A/cm2\n提取真实 MPL/CL 界面 (cO2, cH2O, phi_m)"]
        C["3. CL 5.12M 自洽耦合四场\n由 Overview 真实界面驱动\n+ 同步跑常入口干气本征基准"]
        W["4. v6 水-氧双向耦合 (6.35M-8.18M)\n单一反应率 k_eff(phi_w)*u\n守恒 FVM ADR + Voronoi 汇流 + 6 列台账"]
        P -->|"1:1 有效物性"| O
        O -->|"MPL/CL 实算界面 BC"| C
        O -->|"4 场 phi_m/phi_s"| W
        C -->|"CL 4 场 phi_m/TPB"| W
    end

    subgraph WEB["浏览器交互与 WebGL2 渲染层 (src/)"]
        L["cache-loader.js\nGzip 流式解压 + LRU"] --> M["main.js / field-view.js\n双场光线步进 + 控制工况/台账提示"]
    end

    O --> L
    C --> L
    W --> L
```

---

## 三、三大几何尺度与微结构参数

统一等温基准工况：$T = 348\text{ K}\ (75^\circ\text{C})$，$RH = 90\%$，$P = 1.40\text{ atm}$，$p_{\text{sat}} = 38.58\text{ kPa}$，$c_{\text{sat}} = 13.33\text{ mol/m}^3$，$c_{\text{O}_2,\text{in}} = 7.80\text{ mol/m}^3$，$c_{\text{H}_2\text{O},\text{in}} = 11.90\text{ mol/m}^3$。

| 模型 ID | 物理区域 | 稳态/结构 GPU 网格 | 水-氧耦合 GPU 网格 | 分辨率 $\Delta x$ | 关键结构特征 |
|---|---|---|---|---|---|
| **`overview`** | 极板(半脊/半沟) + GDL + MPL + CL + PEM | `284 × 200 × 144`（818 万格） | `284 × 200 × 144`（818 万格，1:1 同域） | `1.25 μm` | 厚度比 `100:200:30:10:15 μm`；GDL 孔隙率 `71.7%`；CL 有效电导率 `1:1` 继承自细尺度探针（`0.5569 S/m`）；耦合模式含 48% 固相疏水 MPL（`135°`）与 6 条微裂缝 |
| **`ptl`** | 气体流道 + GDL + MPL 组合层 | `230 × 168 × 168`（649 万格） | `278 × 168 × 168`（785 万格，含 46 格流道） | `1.00 μm` | 200 μm 碳纤维 GDL（`71.5%` 孔隙、`120°`）+ 30 μm 碳黑 MPL（`46.3%` 孔隙、`135°` + 4 条贯穿微裂缝） |
| **`cl`** | MPL 缓冲 + CL 催化层 + PEM | `200 × 160 × 160`（512 万格） | `248 × 160 × 160`（635 万格，含 54 格缓冲） | `5.0 nm` | 商业配方（`I/C=0.85, Pt/C=60%`）：孔隙 `38.0%`、离聚物 `26.1%`（连通迂曲度 `5.27`）、碳载体 `34.2%`、Pt `1.72%`，平均孔径 `52.0 nm` |

---

## 四、核心物理控制方程与求解逻辑

### 4.1 自洽跨尺度稳态四场耦合（[gpu_solve_multiphysics.py](file:///c:/Users/15263/Desktop/LBM/LBM%20project/pemfc-lbm-v2/tools/gpu_solve_multiphysics.py)）

1. **细尺度有效传输探针（`probe_cl_effective_props_gpu`）**：在 `5.12M` CL 微结构上以 `tol = 1e-9` 求解纯扩散/导电方程（剔除两端缓冲层压降），测得：
   - $D_{\text{O}_2,\text{eff}}/D_{\text{bulk}} = 2.27\%$（$6.45\times 10^{-7}\text{ m}^2/\text{s}$）
   - $\kappa_{\text{eff}} = 0.5569\text{ S/m}$（$4.96\%$ 体相电导，离聚物迂曲度 $\tau_{\text{ion}} = 5.265$）
   - $\sigma_{\text{eff}} = 211.45\text{ S/m}$，三项探针通量守恒误差均为 `0.000%`。
2. **全栈总览 `1:1` 向上传递**：`run_overview_gpu` 严格使用上述 `cl_eff['kappaEff'] / kappa_m`（比例 `1.0000×`，取消此前固定 `0.22` 的 31.4 倍放大），在 6 工况下收敛至 `0.042 → 1.390 A/cm²`（最大四场守恒误差 `0.394%`，浓差工况经单 `i_loc` 精修收紧至 `0.0000%`）。
3. **总览 → CL 自洽边界传递与本征对照**：将总览 6 工况实算的 MPL/CL 界面 `(cO2MplCl, cH2OMplCl, phiMPemCl - phiSMplCl)` 直接传入 `run_cl_gpu`，并同步在相同 $\phi_m$ 下计算**常入口干气本征基准**（$c_{\text{O}_2} = 7.80,\ c_{\text{H}_2\text{O}} = 11.90\text{ mol/m}^3$），显式拆分边界传入饱和度 `inletSwFromBc` 与 CL 内部新增饱和度 `deltaSwInternal`。
   - **重要定量发现（留待第 3 步实验标定）**：解除手写入口边界并改用 `I/C=0.85` 商业配方后，0.96 μm CL 在当前未标定动力学参数（`i0_pt=0.032, α_c=1.0`）下高载电流升至 `14.95 A/cm²`（常入口本征 `33.51 A/cm²`），极限点峰值 `57.2%` 含水饱和度中 `53.1%` 来自上游 MPL/CL 界面水浓度传入、仅 `+4.05%` 为 1 μm CL 内部新增（常入口本征为 `24.05%`）。这印证了 CL 局部动力学参数与极限电流必须结合实验极化曲线（如李兴论文材料标定）才能做定量预测。

### 4.2 真物理时间步瞬态求解器与 1D 解析基准（[gpu_solve_multiphysics.py](file:///c:/Users/15263/Desktop/LBM/LBM%20project/pemfc-lbm-v2/tools/gpu_solve_multiphysics.py)）

- 取消此前硬编码 `time_max_phys` 映射与人为追加 `100%` 稳态末帧的做法，直接求解带体素物理储存项的向后欧拉非稳态有限体积 PDE：
  $$\frac{C_{\text{stor},i}}{\Delta t_{\text{phys}}}\big(u_i^{n+1} - u_i^n\big) + \sum_{j} G_{ij,\text{phys}}\big(u_i^{n+1} - u_j^{n+1}\big) + K_{i,\text{phys}} u_i^{n+1} = Q_{i,\text{phys}}$$
  - 物种场（O₂ / H₂O）：$C_{\text{stor},i} = \varepsilon_i \Delta x^3$（CL 离聚物 O₂ 取 $1/H_i$ 溶解储能，总览 MPL/CL 取对应孔隙率），$\tau_{\text{unit}} = \Delta x^3 / g_{\text{scale}}$；
  - 电荷场（e⁻ / H⁺）：采用双电层传输线电容储存 $C_{\text{stor},i} = C_{\text{dl,v},i} \Delta x^3$（CL $C_{\text{dl,v}} = 2.0\times 10^7\text{ F/m}^3$，GDL/MPL $1.0\times 10^5\text{ F/m}^3$）；
  - 推进至真实收敛度 `prog >= 99.5%` 后自然终止（`fakeSteadyAppended = false`），直接记录真实物理响应时间 `t₅₀`、`t₉₀` 与终点时间。
- **一维阶跃扩散解析基准验证（`--erfc-bench`）**：同一 GPU 求解内核在 $L = 200\ \mu\text{m}$ 均质平板上与有限平板 Fourier 级数精确解及半无限 $\mathrm{erfc}(x/2\sqrt{Dt})$ 对比：`t₅₀ = 0.2801 vs 0.2757 ms`（误差 `1.59%`），`t₉₀ = 1.2244 vs 1.1885 ms`（误差 `3.02%`），`erfc(40 μm)` 误差 `4.83%`。

### 4.3 v6 单一反应率守恒水-氧双向耦合求解器（[gpu_solve_coupled_w_o2.py](file:///c:/Users/15263/Desktop/LBM/LBM%20project/pemfc-lbm-v2/tools/gpu_solve_coupled_w_o2.py)）

1. **单一反应率与守恒迎风有限体积 O₂ PDE**：
   - 在求解 O₂ PDE 之前统一构造湿态有效反应系数 $k_{\text{eff},i} = \lambda\, k_{\text{sink},i}\, f_{\text{avail}}(\phi_{w,i})$；
   - 采用**成对面通量严格抵消的守恒有限体积迎风离散**求解：
     $$\nabla \cdot \big(-D(\phi_w)\nabla u + \mathbf{u}_g u\big) + k_{\text{eff}}(\phi_w)\, u = 0$$
     其中液相阻断 `block_strength = 0.995`（200× / 99.5% 阻隔率），BiCGSTAB 与兜底 PCG 均使用 **IEEE FP64 内积归约 + 裁剪后全局通量平衡校验**，保证每帧边界净进氧通量 $J_{\text{in}}$ 与体积反应耗氧 $J_{\text{rxn}} = \sum k_{\text{eff}} u$ 严格吻合（三模型末态 `0.03%–0.50%`）。
2. **恒流控制与诚实工况标识**：
   - 外层恒流控制直接以 PDE 真实耗氧 $J_{\text{rxn}}$ 为目标（与反应汇项完全同一口径）；每帧显式标记 `controlRegime`（`galvanostatic` 或 `limiting-ceiling`）与电流保持率 `currentRetentionPct`，并统一 `reachedPlateau == frames[-1].quasiSteady`。
3. **守恒产水转移（区分反应位点与入孔位点，对应叶盛杰 2.2.5 节）**：
   - 总入水速率严格按计量比 $W_{\text{tot}} = \gamma_{\text{lbm}}\,(2 + 4 n_d)\, J_{\text{rxn}}$ 结算（$2\,\text{H}_2\text{O}$ 反应生成 + $4 n_d$ 跨膜电渗拖曳）；
   - `cl`：1:1 原位注入 TPB 孔隙（`0%` 非反应格点）；
   - `overview` / `ptl`：按 Voronoi 汇流映射将每个反应 $(z, y)$ 柱的产水 `100%` 守恒转入最近 MPL 裂缝/突破口（转移误差 `0.0000%`），并以均匀截面权重保证 LBM 注水接收率 `96.2%–100.0%`。
4. **6 列实时守恒台账**：每帧自动记录并由 CUDA 内核逐 LBM 步精确累加：① 边界净耗氧 `o2BoundaryIn`、② 体积反应耗氧 `o2ReactionConsumed`（`o2BalErr`）、③ 反应产水速率、④ 电渗拖曳产水速率（`waterTransferErr`）、⑤ 左边界实际排出液水量 `waterDrainedCum`、⑥ 域内液水量变化 `waterDomainDelta`（`waterMassBalErr = 0.006%–0.008%`）。
5. **严格等温水蒸气稀释与纯输运拆解**：
   - 按 `348 K, 90% RH, 1.40 atm` 等温热力学公式 $\alpha_{\text{vap,iso}} = (p_{\text{sat}} - RH\cdot p_{\text{sat}})/(P_{\text{tot}} - RH\cdot p_{\text{sat}}) = \mathbf{3.56\%}$（删除无温度场支撑的 18% / 82°C 假设）；
   - 每帧同时保存纯 PDE 干孔输运均氧 `meanO2Transport`（`o2TransportDropPct`）与含液相占位 + 3.56% 等温稀释的综合有效氧 `meanO2`（`o2DropPct`）。

---

## 五、常用运行、重算与 29 项独立复检命令

所有命令均在目录 **`c:\Users\15263\Desktop\LBM\LBM project\pemfc-lbm-v2\`** 下执行：

```powershell
# 1. 启动本地 Web 预览服务（浏览器访问 http://127.0.0.1:8790/）
node tools/serve.mjs

# 2. 运行前端核心模块单元测试（18/18 PASS）
cmd /c npm test

# 3. 一键运行 29 项独立物理与守恒审计（应输出 29/29 PASSED）
.\.venv-gpu\Scripts\python.exe tools\verify_physics_audit.py

# 4. 单独运行 1D 解析 erfc/Fourier 瞬态基准（约 1 秒）
.\.venv-gpu\Scripts\python.exe tools\gpu_solve_multiphysics.py --erfc-bench

# 5. 重算 RTX 4070 自洽多物理场稳态 + 真物理时间步瞬态
.\.venv-gpu\Scripts\python.exe -u tools\gpu_solve_multiphysics.py --only=ptl,overview,cl

# 6. 重算 RTX 4070 v6 单一反应率守恒水-氧双向耦合（6 列台账）
.\.venv-gpu\Scripts\python.exe -u tools\gpu_solve_coupled_w_o2.py --only=overview,ptl,cl
```
