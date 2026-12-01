<div align="center">

<img src="assets/logo.svg" alt="YOLO Soccer Track" width="600">

# YOLO Soccer Track

**基于 YOLOv12 / YOLOv8 的足球赛事实时目标检测与多目标跟踪系统**

*2024 IKCEST 第十届百度 & 西安交大大数据竞赛 · 初赛检测算法榜 TOP 2*

<p>
  <img src="https://img.shields.io/badge/IKCEST_2024-TOP_2_(2.33606)-f97316?style=flat-square" alt="IKCEST 2024 TOP 2"/>
  <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/Ultralytics-YOLOv12_%2F_YOLOv8-16a34a?style=flat-square" alt="Ultralytics YOLO"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-eab308?style=flat-square" alt="License: MIT"/></a>
  <img src="https://img.shields.io/badge/Status-Archived-64748b?style=flat-square" alt="Archived"/>
</p>

<p>
  <strong>简体中文</strong> | <a href="README_EN.md">English</a>
</p>

<p>
  <a href="#竞赛成绩与效果展示">成绩与展示</a> ·
  <a href="#核心特性与系统流程">系统流程</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#配置参数与-api">参数与 API</a> ·
  <a href="#项目结构">项目结构</a>
</p>

</div>

---

> [!NOTE]
> 本仓库为 IKCEST 2024 竞赛参赛作品及毕业设计归档，已停止功能更新，保留完整代码与流程作为足球视频多目标跟踪学习参考。

## 竞赛成绩与效果展示

针对足球赛事视频中的球员、裁判与足球目标，提供从 **多线程数据转换 → 多版本 YOLO / RT-DETR 训练 → ID 持久化跟踪 → Gradio 交互式演示** 的全流程方案。

<div align="center">
  <img src="Public/show.png" alt="足球赛事目标检测与跟踪效果展示" width="90%"/>
</div>

### 2024 IKCEST 国际大数据竞赛（百度 & 西安交大）

| 团队 | 综合总分 | IDF1 | HOTA | MOTA | 榜单位次 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tang 的团队** | **2.33606** | **0.76845** | **0.69111** | **0.87649** | **初赛检测算法榜 TOP 2** |

🔗 [赛事官网与排行榜（百度 AI Studio）](https://aistudio.baidu.com/competition/detail/1196/0/leaderboard) · [西交大赛事报道](https://nic.xjtu.edu.cn/info/1016/8675.htm)

---

## 核心特性与系统流程

```mermaid
flowchart LR
    A["原始足球比赛视频<br/>raw_data/"] --> B["多线程数据预处理<br/>data_processor.py"]
    B --> C["多模型训练<br/>train_model.py<br/>YOLOv12 / v8 / v10 / v11 / RT-DETR"]
    C --> D["视频推理与 ID 追踪<br/>inference.py"]
    C --> E["Gradio Web 实时交互<br/>user_interface.py"]
```

- **多模型兼容**：内置对 `YOLOv12n`（主模型）、`YOLOv8n`、`YOLO11n`、`YOLOv10x` 与 `RT-DETR-x` 的支持（详见 [`models/README.md`](models/README.md)）。
- **实时持久化跟踪**：基于 Ultralytics `track(persist=True)` 保持球员/裁判/足球跨帧 ID 稳定。
- **开箱即用 Web UI**：`Gradio` 交互界面支持本地视频上传与摄像头实时检测。
- **多线程预处理**：按 CPU 核心数并行完成原始标注向 YOLO 格式转换。

---

## 快速开始

### 环境要求

| 要求 | 推荐配置 |
| :--- | :--- |
| Python | >= 3.8 |
| CUDA / GPU | >= 11.7，显存 >= 4GB（推荐 RTX 系列） |
| 内存 | >= 8GB |

### 安装与运行

```bash
git clone https://github.com/Past-Tang/YOLO-Soccer-Track.git
cd YOLO-Soccer-Track
pip install -r requirements.txt
```

按需运行各环节脚本（运行前请先检查脚本内的本地数据集与权重路径）：

```bash
# 1. 将原始数据转换为 YOLO 格式
python data_processor.py

# 2. 训练模型（默认加载 YOLOv12n，imgsz=1024, epochs=50）
python train_model.py

# 3. 批量视频检测与跟踪推理
python inference.py

# 4. 启动 Gradio 交互式 Web 界面
python user_interface.py
```

---

## 配置参数与 API

### 最小 Python API 示例

```python
from ultralytics import YOLO

model = YOLO("models/model_yolov12n.pt")

# 单帧目标检测
results = model.predict(frame, conf=0.25)

# 视频多目标跟踪（带 ID 持久化）
results = model.track(frame, persist=True, conf=0.25)
```

<details>
<summary><b>展开查看：各模块默认配置参数表</b></summary>

#### 数据处理 (`data_processor.py`)
| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `train_ratio` | `0.8` | 训练集 / 验证集划分比例 |
| 线程数 | CPU 核心数 | 并行处理线程 |

#### 模型训练 (`train_model.py`)
| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `imgsz` | `1024` | 输入图像分辨率 |
| `epochs` | `50` | 训练轮数 |
| `batch` | 按显存调整 | 批大小 |

#### 推理跟踪 (`inference.py`)
| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `conf` | `0.25` | 置信度阈值 |
| `persist` | `True` | 跨帧 ID 持久化跟踪 |

</details>

---

## 项目结构

```text
YOLO-Soccer-Track/
├── data_processor.py        # 多线程数据预处理
├── train_model.py           # YOLOv12 模型训练脚本
├── inference.py             # 测试视频批量检测与跟踪
├── user_interface.py        # Gradio 交互式 Web 界面
├── models/                  # 模型权重与选型说明
├── raw_data/                # 原始数据集目录
├── processed_data/          # YOLO 格式处理后数据
├── IKCEST_initial/          # 竞赛初始框架文件
├── Public/                  # 效果截图与赛场纪念照
└── requirements.txt         # Python 依赖
```

---

## 致谢与许可

- [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLO 检测与跟踪框架
- IKCEST 挑战赛组委会、百度与西安交通大学 — 数据集与竞赛平台

本项目基于 [MIT License](LICENSE) 开源，仅供技术学习与研究参考。

<div align="center">
  <img src="Public/DSC4265.JPG" alt="2024 IKCEST 比赛现场" width="85%"/>
</div>
