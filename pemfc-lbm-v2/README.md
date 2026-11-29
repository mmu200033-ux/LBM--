# PEMFC 多尺度离散体素 LBM 与四场耦合工作台（V2）

独立工程，采用**两级网格架构（总览 1:1 真实厚度比例 + GDL/MPL/CL 分区原生精度 RVE）**与 **方案 A（浅灰白科研仪器风）** 四区科研工作台：

- **01 区 — 三维离散体素格点**：纯离散体素块渲染（烘焙角部 AO + 三轴剖切 + 逐阶段构建动画），在 `GDL / MPL / CL` 分区下支持切换至 **`时间步`** 模式，进入 $5\times5\times5$ 局部格点实时 6 子步解剖。
- **02 区 — D3Q7 七方向分布函数监测器**：实时显示所选体素的坐标、相类型、弛豫时间 $\tau$、局部扩散系数 $D$、6 邻域界面（迁移 / 反弹 / 共轭界面 / Pt 反应界面）及子步前后 $f_0 \dots f_6$ 数值。
- **03 区 — 三维多物理场全模型体渲染（WebGL2 GLSL3）**：
  - **全部四场稳态收敛求解**：`氧气 O₂`（Knudsen + 共轭界面 + 水淹阻塞）、`水 H₂O`（ORR 产水 + 电渗拖曳 + 饱和凝结线 $c_{\mathrm{sat}}$ + 液态水饱和度 $s_w$）、`电子 e⁻`（三维电子电势 $\phi_s$）、`质子 H⁺`（三维质子电势 $\phi_m$），以及 `O₂ 瞬态启动演化` 切换。
  - 配有**固相不透明度滑块**、可选**剖面切片**、同步**数值色阶对照表**与沿厚度一维浓度/电势曲线。
- **04 区 — PEMFC 极化曲线（I–V）、功率密度与四项电压损失拆解**：交互式 6 工况极化曲线（活化区 → 欧姆区 → 浓差/水淹极限），点击任意工况点即时联动上方 03 区四场三维分布，并精确拆解 $E_{\mathrm{rev}} = V_{\mathrm{cell}} + \eta_{\mathrm{act}} + \eta_{\mathrm{H^+}} + \eta_{\mathrm{e^-}} + \eta_{\mathrm{conc}}$。
- **CUDA GPU 算力闭环**：支持 **`导出 .dat`** 给 [cuda/pemfc_coupled_lbm.cu](cuda/pemfc_coupled_lbm.cu)（或课题组原版 `mass_transfer.cu`）在 RTX 4070 / RTX 5090 / 多卡 TITAN Xp 上运行大尺寸算例，再通过顶栏 **`导入 GPU 结果`** 直接载回网页进行 3D 可视化。

## 本地运行、重算与测试

```powershell
# 启动本地预览（默认 http://127.0.0.1:8790/）
node tools/serve.mjs

# 运行全部单元测试（结构重构、.dat 导出、D3Q7 MRT、四场守恒耦合）
node --test test

# 重算 V2 四场耦合稳态与极化曲线缓存（支持 --only=gdl,mpl,cl,overview）
node tools/precompute-v2.mjs

# 重算 O2 瞬态启动动画缓存
node tools/precompute.mjs

# 命令行导出指定分区体素为 CUDA 可读 .dat 文件
node tools/export-dat.mjs --model cl --size demo --seed 42 --out ./exports
```
