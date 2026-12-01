<div align="center">

<img src="assets/logo.svg" alt="YOLO Soccer Track" width="600">

# YOLO Soccer Track

**Real-Time Soccer Object Detection & Multi-Object Tracking System (YOLOv12 / YOLOv8)**

*IKCEST 2024 Baidu & Xi'an Jiaotong University Big Data Competition · Preliminary Detection Leaderboard TOP 2*

<p>
  <img src="https://img.shields.io/badge/IKCEST_2024-TOP_2_(2.33606)-f97316?style=flat-square" alt="IKCEST 2024 TOP 2"/>
  <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/Ultralytics-YOLOv12_%2F_YOLOv8-16a34a?style=flat-square" alt="Ultralytics YOLO"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-eab308?style=flat-square" alt="License: MIT"/></a>
  <img src="https://img.shields.io/badge/Status-Archived-64748b?style=flat-square" alt="Archived"/>
</p>

<p>
  <a href="README.md">简体中文</a> | <strong>English</strong>
</p>

</div>

---

> [!NOTE]
> This repository archives our IKCEST 2024 competition solution and thesis implementation for learning and reference.

## Competition Results & Visual Showcase

End-to-end pipeline detecting and tracking players, referees, and soccer balls in match footage, covering multi-threaded dataset preparation, YOLO/RT-DETR training, persistent ID tracking, and a Gradio web demo.

<div align="center">
  <img src="Public/show.png" alt="Soccer detection and tracking showcase" width="90%"/>
</div>

| Team | Total Score | IDF1 | HOTA | MOTA | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tang's Team** | **2.33606** | **0.76845** | **0.69111** | **0.87649** | **TOP 2 (Preliminary)** |

🔗 [Competition Leaderboard (Baidu AI Studio)](https://aistudio.baidu.com/competition/detail/1196/0/leaderboard)

---

## Architecture

```mermaid
flowchart LR
    A["Raw Soccer Videos<br/>raw_data/"] --> B["Parallel Data Converter<br/>data_processor.py"]
    B --> C["Model Training<br/>train_model.py<br/>YOLOv12 / v8 / v10 / v11 / RT-DETR"]
    C --> D["Video Tracking<br/>inference.py"]
    C --> E["Gradio Web UI<br/>user_interface.py"]
```

---

## Quick Start

```bash
git clone https://github.com/Past-Tang/YOLO-Soccer-Track.git
cd YOLO-Soccer-Track
pip install -r requirements.txt

# Prepare YOLO dataset
python data_processor.py

# Train YOLOv12 model (update dataset/weight paths in script first)
python train_model.py

# Run video inference or launch Gradio demo
python inference.py
python user_interface.py
```

### Minimal Python API

```python
from ultralytics import YOLO

model = YOLO("models/model_yolov12n.pt")
results = model.track(frame, persist=True, conf=0.25)
```

---

## License

Released under the [MIT License](LICENSE).
