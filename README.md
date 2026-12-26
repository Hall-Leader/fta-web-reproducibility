# 网页化故障树分析系统——论文复现与公开存缴

本仓库为论文《网页化故障树分析系统设计与实现》的代码、离线单 HTML 版与试验数据存缴材料。

## 1. 内容清单

| 路径 | 说明 |
| --- | --- |
| `deploy/fault-tree-html/` | B/S 端最新部署代码（含依据公开算法独立编写的可调工作精度内核 `fta_algorithm.py`、Flask 路由、前端、模型校验、识图与启动脚本） |
| `standalone/fta-offline.html` | 免服务离线单 HTML 版，界面、Pyodide 运行时、依赖 wheel、OCR/YOLO 资源与业务代码全部内嵌，双击可用；已同步内嵌同一独立内核 |
| `experiments/run_experiments.py` | 独立内核的数值验证与计时脚本（精确有理数 2ⁿ 状态枚举、解析式对照、两处行为修复验证） |
| `data/independent_kernel_results.json` | 独立内核的全部试验原始输出（当前论文数据以此文件为准） |
| `data/tuning_set_recognition.json` | 9 张检测模型调参样图的人工真值标注与计数级识图诊断指标（非独立测试集；原图因版权未随仓库公开） |
| `data/*.json`（其余） | 历史版本试验输出，仅作溯源对照，不作为当前论文数据 |

`deploy/fault-tree-html/wheels/` 为约 221 MB 的平台二进制依赖包，未纳入本仓库；离线部署时可从原交付包获取，或按 `requirements.txt` 安装。`models/yolo_fta_best.pt`（6,206,762 B）保留在部署目录中。

## 2. 运行与复现

### B/S 端

```bash
cd deploy/fault-tree-html
python start.py        # 或 start.bat / start.sh
```

浏览器访问 `http://127.0.0.1:8000/index.html`。默认监听 `127.0.0.1`，可用 `FTA_HOST`、`FTA_PORT`、`FTA_API_TOKEN` 配置。推荐使用 CPython 3.12（Windows x64 或 Linux x86-64）。

### 单 HTML 版

用兼容浏览器直接打开 `standalone/fta-offline.html`。内嵌运行时为 **Pyodide 0.27.7（CPython 3.12, WebAssembly）**，通过 Web Worker 在浏览器后台线程执行计算与识图；内嵌主要依赖包括 numpy 2.0.2、opencv-python 4.10.0.84、Pillow 10.2.0、Shapely 2.0.6、PyYAML 6.0.2、pyclipper 1.3.0.post5、RapidOCR/rapidocr-onnxruntime 1.2.3 与 ONNX Runtime。文件大小 73,890,357 B，不联网、不起服务、不依赖 CDN。

### 工作精度模式

默认工作精度 `CS_MAX_SCALE = 28`。计算前调用：

```python
import fta_algorithm as algo
algo.set_cs_max_scale("auto", r=28)   # 按树结构自动选档（上限 512 位）
# 或 algo.set_cs_max_scale(96)        # 固定高精度档
# 或 algo.set_cs_max_scale(28)        # 恢复默认档
```

自动选档公式：`s = max(28, ceil(e) + ceil(log10(2^K - 1)) + r)`，其中 `e` 为**最小割集概率量级的负对数上界**（不是顶事件概率量级），`K = min(|最小割集|, |最小径集|)`，在构造树结构时以 O(|节点|) 递推得到。例如 k=12 串联模型在底事件概率 q=0.01/0.001/0.0001 下，最小割集概率为 q¹²，故 e=24/36/48、`ceil(log10(2¹²−1))=4`、r=28，得 s=56/68/80。

### 数值复现要点

运行 `python experiments/run_experiments.py` 可重生成 `data/independent_kernel_results.json`：

- **基准算例**：4 个算例 24 个字段与 `fractions.Fraction` 精确有理数 2ⁿ 状态枚举对照；`P(T)=0.1376=86/625`，Birnbaum 结构重要度 `Iφ(i)=3/8`（四者相等）；s=28 时 `Ic(X3)` 与 `Ic(X4)` 末位差 1×10⁻²⁸，属定点舍入误差而非算法错误。
- **两处行为修复**：28 位长小数 `0.1234567890123456789012345678` 由输入字符串直接构造 `Decimal` 逐位保留（不再先转 `float`）；`P(T)=0` 时临界重要度 `Ic(i)=q_i/P(T)·Ig(i)` 无定义，返回 `NaN（未定义）` 并附 warning 字段，不再误返回 0。
- **30 棵随机树**：由 `random.Random(20261125)` 单一随机流生成（`randint(6,10)`、`round(uniform(0.05,0.95),4)`、等概率相邻子树合并），精确参考值由 2ⁿ 状态有理数枚举得到；s=28 时 16/30 逐位相等（最大相对误差 8.429e-27），s=64 时 30/30 逐位相等；自动选档 21/30 逐位相等（最大相对误差 2.193e-31）。
- **k=12 小概率**：q=0.01/0.001/0.0001 下 s=28 在 q=0.001 已下溢为 `3.68e-26`；自动选档 s=56/68/80 相对误差分别为 `0 / 9.821953522e-37 / 4.299389472e-37`。
- **规模与耗时**：k=8~12 端到端 P(T) 中位耗时 5.626 / 14.164 / 35.717 / 95.842 / 289.947 ms；基于 ROBDD 的结构重要度约 0.5～1.9 ms，避免了 `2^(n−1)` 枚举的指数开销（计时随机器负载浮动，重跑脚本可更新）。

## 3. 许可、来源与合规说明

本仓库以 **Apache License, Version 2.0** 发布，完整条款见 `LICENSE`；第三方来源、权利范围与随包组件说明见 `NOTICE`。

`fta_algorithm.py` 及前端布局、业务逻辑为依据公开文献（NUREG-0492、Rauzy 1993、Bryant 1986）独立编写的原创实现，**不含任何第三方桌面软件的源代码、反编译产物或派生代码**，也不再与任何特定软件逐位兼容。精度核对以 `fractions.Fraction` 精确有理数枚举与解析值为独立参考基准。Apache-2.0 覆盖本仓库原创内容；随包第三方组件（含 `models/yolo_fta_best.pt`）按各自授权另行说明。

浏览器端识别依赖门符号颜色；灰度图上绿色掩码失效，全部门按或门处理，识别结果仅用于辅助录入，计算前须人工核对事件编号、连线、门类型和概率。
