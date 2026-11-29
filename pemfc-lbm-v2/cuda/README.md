# PEMFC 4-Field Coupled CUDA LBM Companion (`pemfc_coupled_lbm.cu`)

与网页工作台 `pemfc-lbm-v2` 无缝闭环的独立 GPU 求解程序：

1. **导出结构**：在网页右上角切到 `CL (5 nm)`（演示尺寸或论文大尺寸），点击 **`导出 .dat`**，下载 `cl_c.dat` 和 `3Dporesize_c.dat`。
2. **编译（本机 RTX 4070 / 实验室 RTX 5090 / TITAN Xp 均适用）**：
   ```bash
   nvcc -O3 -std=c++17 pemfc_coupled_lbm.cu -o pemfc_coupled_lbm
   ```
3. **运行（自动监测收敛并停止）**：
   - 单卡（RTX 4070 / RTX 5090）：
     ```bash
     ./pemfc_coupled_lbm --device=0 --L=80 --H=40 --W=40 --phi_m=0.34 --tol=0.005 --out=gpu_cl
     ```
   - 三张 TITAN Xp 并行扫参（同时跑 3 个极化点）：
     ```bash
     ./pemfc_coupled_lbm --device=0 --L=160 --H=80 --W=80 --phi_m=0.28 --out=cl_low  &
     ./pemfc_coupled_lbm --device=1 --L=160 --H=80 --W=80 --phi_m=0.38 --out=cl_mid  &
     ./pemfc_coupled_lbm --device=2 --L=160 --H=80 --W=80 --phi_m=0.50 --out=cl_high &
     ```
4. **导回网页 3D 可视化**：
   - 点击网页顶栏 **`导入 GPU 结果`**，同时选中生成的 `gpu_cl.json` + `gpu_cl.bin`（也支持直接导入课题组原版 `mass_transfer.cu` 输出的 Tecplot `Concentration*.dat` 文件！），03 区会立即渲染四个真实物理场。

---

## D3Q19 MRT Shan-Chen 两相流液滴求解器（`pemfc_twophase_sc_lbm.cu`）

严格对应叶盛杰硕士论文（天津大学 2022）第 2.2.3 节（式 2-12 ~ 2-28）的 D3Q19 MRT 伪势多组分两相流 CUDA 程序（$\gamma = 0.137\text{ lu}$、疏水接触角 $\theta = 120^\circ/140^\circ$）：

```bash
nvcc -O3 -use_fast_math -std=c++17 pemfc_twophase_sc_lbm.cu -o pemfc_twophase_sc_lbm

# 论文图 3-2(a) GDL 液态水突破 (200×200×200, 390,000 lu)
./pemfc_twophase_sc_lbm --device=0 --mode=gdl --phase=gdl_200.dat --L=200 --H=200 --W=200 \
  --theta=120 --steps=390000 --save-every=20000 --out=gdl_twophase

# 论文图 4-2 CL 液态水形核突破 (850×125×125, 350,000 lu)
./pemfc_twophase_sc_lbm --device=1 --mode=cl --phase=cl_850.dat --L=850 --H=125 --W=125 \
  --theta=140 --steps=350000 --save-every=20000 --out=cl_twophase
```
