# PEMFC 全链路孔尺度 LBM 三维仿真演示平台

基于课题组论文（李兴博士论文第 2 章、叶盛杰论文）与 CUDA/C 源码（`gdl（xin）.c`、`MPL重构.cu`、`carbon.c`/`pt.c`/`ionomer.c`/`pore.c`、`gdldaoqi_注释教学版本.cu`、`mass_transfer.cu`）构建的全链路三维格子玻尔兹曼（LBM）多物理场可视化演示系统。

## 核心物理机理

1. **五层完整电极串联与论文级微观结构重构**
   - **流道与极板脊（Flow Channel & Ribs）**：沟道气体流入与极板脊阻挡（形成脊下/沟道下浓度梯度）。
   - **气体扩散层（GDL）**：`src/engine/reconstruct-gdl.js` 复现 `gdl（xin）.c` 加权倾角随机圆柱碳纤维重构，同时保留精确圆柱几何用于 PBR 渲染与体素网格用于 LBM 求解。
   - **微孔层（MPL）**：`src/engine/reconstruct-mpl.js` 复现 `MPL重构.cu` 疏水碳黑聚集体球体生长。
   - **催化层（CL）**：`src/engine/reconstruct-cl.js` 复现 `carbon.c`/`pt.c`/`ionomer.c`/`pore.c` 四相重构（碳球核生长 → 碳表面 Pt 沉积 → 优先离聚物包覆 → 13 方向局部孔径 $d_p$）。
   - **质子交换膜（PEM）**：提供质子电势边界并阻隔气体渗透。
2. **多物理场耦合 LBM 求解器（Web Worker 后台实时运行）**
   - **流道 + GDL + MPL**：`src/engine/flow-d3q19.js` 采用 **D3Q19** 流动求解速度场 $\mathbf{u}$ 与 **D3Q7** 对流-扩散求解 $\mathrm{O_2}$ 浓度场，并在 MPL/CL 界面与催化层进行双向浓度/消耗通量耦合。
   - **CL 三场耦合 D3Q7 MRT**：`src/engine/cl-coupled-d3q7.js` 复现 `mass_transfer.cu`，同步求解 **$\mathrm{O_2}$ 浓度（Knudsen 扩散 + 孔隙-离聚物亨利常数 $H_i$ / 界面阻力 $k_{is}$ 共轭界面）**、**质子电势 $\phi_m$（$\kappa_m(\lambda(\mathrm{RH}), T)$）** 与 **电子电势 $\phi_s$**，在 Pt/离聚物三相界面通过 **Butler-Volmer 动力学**自洽驱动反应消耗与电流产生。
3. **面向 CO₂RR 与两相流的扩展预留**
   - 化学反应与物性参数已抽离至 `src/chemistry/presets.js`（已内置 `pemfc_orr` 与 `co2rr_gde` 扩展模板），后续可平滑迁移至 CO₂RR 气体扩散电极或叠加气液两相水淹模块。

## 本地运行与测试

```bash
# 启动本地演示服务 (默认 http://127.0.0.1:8780/)
npm run serve

# 运行 LBM 物理内核自动化单元测试
npm test
```
