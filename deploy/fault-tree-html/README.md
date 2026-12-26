# 故障树分析 HTML 版

启动后打开 `http://127.0.0.1:8000/index.html`。网页含编辑、演示树、识图和计算。每个浏览器会话的模型存放在服务进程内存中，服务应以单进程运行。默认监听 `127.0.0.1`，可用 `FTA_HOST`、`FTA_PORT`、`FTA_API_TOKEN` 配置原项目的部署行为。

Linux 最小化安装环境若缺少 OpenCV 的系统库，可在 Ubuntu 24.04 执行 `sudo apt install libgl1 libglib2.0-0t64`。OCR 权重随 RapidOCR wheel 提供。启动脚本默认启用 OpenCV 和 RapidOCR 本地识别。YOLO 权重随包交付，YOLO 运行时 `ultralytics` 是可选依赖。原视觉模型接口可通过 `FTA_OFFLINE=0` 与原项目的 `VLM_*` 环境变量启用。

## 前端和后端

| 路径 | 用途 |
| --- | --- |
| `templates/index.html` | 网页入口 |
| `static/app.js`、`static/style.css` | 前端请求、交互与样式 |
| `app.py` | Flask 路由、模型会话与版本管理 |
| `fta_model.py`、`fta_algorithm.py` | 模型校验与故障树计算 |
| `recognizer.py`、`security.py` | 图像识别及请求限制 |
| `server_prod.py` | Waitress 启动入口 |

## API

| 方法与路径 | 用途 |
| --- | --- |
| `GET /api/health` | 服务状态、识图后端和上传限制 |
| `GET /api/model` | 取得当前会话模型和版本 |
| `POST /api/model` | 保存模型，提交模型及当前版本 |
| `POST /api/demo` | 重置为演示树 |
| `POST /api/recognize` | 用 `multipart/form-data` 字段 `image` 上传故障树图片 |
| `POST /api/calculate/cutsets` | 割集 |
| `POST /api/calculate/mincutsets` | 最小割集 |
| `POST /api/calculate/topprobability` | 顶事件概率 |
| `POST /api/calculate/structure` | 结构重要度 |
| `POST /api/calculate/probimportance` | 概率重要度 |
| `POST /api/calculate/criticalimportance` | 关键重要度 |
| `POST /api/calculate/truthtable` | 真值表 |

计算可使用当前会话模型。调用示例和提交结构见 `static/app.js` 与 `app.py`，数据字段保留原项目定义。

## 运行

使用 Windows x64 或 Linux x86-64 的 CPython 3.12。Linux 使用 glibc 2.34 或更新版本，例如 Ubuntu 24.04。解压整个目录，从终端启动。

**Windows PowerShell**

```powershell
.\start.bat
```

如果 Python 安装在自定义路径，可使用 `.\start.bat "C:\path\python.exe"` 指定 3.12 解释器。

**Linux**

```bash
bash start.sh
```

Ubuntu 24.04 如果尚未安装 venv，可执行 `sudo apt install python3.12-venv`。

首次启动会在本目录创建 `.venv`，从 `wheels/` 安装当前系统的依赖。安装 Python 和操作系统组件后，启动与本地计算可离线进行。切换系统时在目标系统重新解压 ZIP。使用终端中的 Ctrl+C 停止服务。

## 工作精度模式

本存缴版本的 `fta_algorithm.py` 依据公开文献独立实现（NUREG-0492、Rauzy 1993、Bryant 1986），不含第三方桌面软件的源代码或反编译派生内容。默认 `CS_MAX_SCALE=28`；计算前调用 `fta_algorithm.set_cs_max_scale('auto', r=28)` 可按模型结构自动选择工作精度，调用 `fta_algorithm.set_cs_max_scale(28)` 恢复默认档。输入概率以十进制字符串直接构造 Decimal，不经浮点转换；`P(T)=0` 时临界重要度返回 `NaN` 并给出显式提示。
