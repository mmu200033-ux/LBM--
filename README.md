# H1 催化层三场演化 · LBM 工作台 V4

**[下载 Windows x64 单文件 EXE（约 361 MB）](https://github.com/mmu200033-ux/LBM--/releases/download/v4.0.0/H1-Replay-v4.0.0-Windows-x64.exe)** · [81 秒演示视频](https://github.com/mmu200033-ux/LBM--/releases/download/v4.0.0/H1-Replay-v4.0.0.mp4) · [发布页与校验值](https://github.com/mmu200033-ux/LBM--/releases/tag/v4.0.0)

在同一块非均匀 PFSA 催化层中，观察氧气、质子与电子如何到达铂反应位点。工作台读取 **200 × 200 × 200 格、244 帧**三维计算记录，覆盖第 0 步至第 7,651,000 步。支持逐层剖切、旋转缩放、单场与同框显示，以及同一几何下的独立 FV 稳态对照。

![H1 三场回放：左侧供氧，右侧接质子交换膜](docs/overview.png)

## 直接使用

1. 从上方下载 `.exe`，不用下载 GitHub 自动生成的 Source code 压缩包。EXE 自带整套显示数据，无需安装 Python、CUDA 或运行本地服务器。
2. 在 Windows 10/11 x64 上双击打开。需要 .NET Framework 4.8、支持 WebGL 2 的显卡驱动和较新的 [Microsoft Edge WebView2 运行时](https://developer.microsoft.com/microsoft-edge/webview2/)。程序未做商业代码签名，可用 `Get-FileHash .\H1-Replay-v4.0.0-Windows-x64.exe -Algorithm SHA256` 与发布页的 `SHA256SUMS.txt` 核对。
3. 从「播放演化」开始，或直接点击「430 万交接」「765.1 万」。用左右方向键逐帧移动，拖动模型旋转，滚轮缩放。打开「剖面切片」后点击「正对切面」查看截面。点击「数据与判据」查看当前帧的守恒检查和单位。

**这是离线回放器，不是 CUDA 求解器。** 它不会连接远程工作站，也不能修改工况后重新计算。首次启动时会在 `%LOCALAPPDATA%\LBM-H1-Replay` 放置 WebView2 加载器和用户配置；三维数据直接从 EXE 读取。

## 怎样读图

| 场 | 参考端与有效区域 | 图例 |
|---|---|---|
| 氧气 | 左侧供氧端，气相、PFSA、孔内水 | 相对入口的气相等效浓度，% |
| 质子 | 右侧 PEM，连通的 PFSA 和水 | 相对膜侧的电势降，mV |
| 电子 | 左侧供氧端，连通的碳和 Pt | 相对供电子端的电势降，μV |

色标范围各不相同，不能用颜色深浅直接比较两种电势损失。选择「材料结构」可单独查看非均匀 PFSA、碳骨架、铂和孔内水。

![非均匀 PFSA 和孔内结构剖面](docs/materials.png)

## 数据范围与限制

- H1 非均匀成膜、逐孔喉侵入、连续 Pt 面片。局部样本边长 200 nm，格距 1 nm，348 K，恒流 0.40 A/cm²，TRT-D3Q7。初态为均匀入口等效氧量、两种电势降为零。
- 工作站第 0～4,250,000 步共 176 帧；云端第 4,300,000～7,651,000 步共 68 帧。交接处原始双精度三维场的 SHA-256 一致，只计一次。**7,300,000 步缺少体数据**，从 7,250,000 步直接跳至 7,350,000 步，不插帧。时间条按快照排列，曲线横轴为迭代步数，不是物理时间。
- 末帧电压 0.91350644 V；氧气、质子、电子归一化 L₁ 残差分别为 0.4028%、0.1886%、0.0098%。**末帧未通过严格稳态判据**。FV 只作对照，不参与 LBM 推进。以上为数值模拟结果，不是实验误差或整电池实测。
- [逐帧索引](docs/frames.csv)记录步数、来源、电压、残差、供耗比和原始场指纹。统计量来自 FP64 场，显示纹理为 8 位。压缩前后的 488 份显示纹理通过 [SHA-256 校验](docs/textures.sha256.json)，不包含原始 FP64 重启文件。

## 源码运行和重新打包

Git 保存工作台、Windows 外壳和构建工具。大体积数据随 Release 的 EXE 分发。以下命令从 EXE **只读提取数据，不运行 EXE**。在仓库根目录使用 Python 3.11+：

```powershell
python tools/frames.py --exe .\H1-Replay-v4.0.0-Windows-x64.exe --unpack
python -m http.server 8780 --bind 127.0.0.1
```

访问 `http://127.0.0.1:8780/`，不要直接双击源码里的 `index.html`。推荐新版 Chrome 或 Edge。可在另一终端运行以下命令：

```powershell
# 可选：独立解码核验与桌面端同款解码器核验
python -m pip install numpy
python tools/frames.py --verify
node tools/verify.mjs  # Node.js 22+，无需 npm 依赖

# Windows x64：首次构建从 NuGet 下载并校验固定版本的 WebView2 SDK
python tools/build.py
# 在可写目录运行冒烟测试，生成 H1-test.log、H1-test.png
Start-Process -FilePath .\dist\H1-Replay-v4.0.0-Windows-x64.exe -ArgumentList '--self-test' -Wait -WindowStyle Hidden
```

`tools/frames.py --html <原始离线HTML> --verify --unpack` 也可以从本算例原始 HTML 及其相邻的 `体数据/` 生成显示包。构建脚本固定校验 v4.0.0 发布数据的 SHA-256；换用其他压缩器版本或算例需重新核对内容及指纹。图形组件 [Three.js r170](vendor/THREE-LICENSE.txt)；桌面运行库许可见 [WebView2 LICENSE](notices/WebView2-LICENSE.txt) 和 [NOTICE](notices/WebView2-NOTICE.txt)。
