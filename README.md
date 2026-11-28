# Face Detection and Counting under Challenging Imaging Conditions

**Classical method (Haar Cascade) vs. YOLOv11n-face** · Digital Image Processing course project

Author: Melisa Uslu

This project detects and counts 48 faces in 25 original photos with two detectors and four image versions. The goal is to measure how lighting conditions and image enhancement affect face detection, and to answer one question:

> **Does an image that looks better to the human eye always give better face detection?**

---

## Key results

| Detector | Version | TP | FP | FN | Precision | Recall | **F1** | MAE | Time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Haar | Raw | 29 | 26 | 19 | 0.527 | 0.604 | **0.563** | 1.08 | 221.5 |
| Haar | Brightness / contrast | 31 | 17 | 17 | 0.646 | 0.646 | **0.646** | 0.80 | 214.3 |
| Haar | Histogram equalization | 34 | 29 | 14 | 0.540 | 0.708 | **0.613** | 1.16 | 313.7 |
| Haar | CLAHE | 33 | 44 | 15 | 0.429 | 0.688 | **0.528** | 1.56 | 269.7 |
| YOLO | Raw | 46 | 0 | 2 | 1.000 | 0.958 | **0.979** | 0.08 | 32.5 |
| YOLO | Brightness / contrast | 45 | 0 | 3 | 1.000 | 0.938 | **0.968** | 0.12 | 32.4 |
| YOLO | Histogram equalization | 48 | 0 | 0 | 1.000 | 1.000 | **1.000** | 0.00 | 31.6 |
| YOLO | CLAHE | 48 | 0 | 0 | 1.000 | 1.000 | **1.000** | 0.00 | 27.6 |

*25 photos, 48 ground-truth faces, IoU ≥ 0.50. Time: mean detector inference time only, on CPU.*

- **YOLO** is better in every experiment (F1 0.968–1.000), produces no false positives and runs about **7–10× faster**.
- **Haar** struggles most with small faces (raw F1 0.457) and low light (recall 0.50), and largely misses profile faces.
- **The effect of enhancement depends on the detector.** Histogram equalization and CLAHE recovered the two faces YOLO missed in the darkest photos. For Haar they reduced missed faces but also amplified wall texture and sensor noise, raising false positives from 26 to 44.
- **Answer to the research question: no.** The version with the most visible detail (CLAHE, entropy 7.20 bits) gave Haar's worst result; the version with the least detail (brightness/contrast, 6.10 bits) gave its best.

---

## Method

```mermaid
flowchart LR
    A[Photos<br/>data/raw] --> B[Preparation<br/>prepare_dataset.py]
    B --> C[Labeling<br/>label_tool.py]
    C --> D[Enhancement<br/>raw · brightness/contrast<br/>histogram eq. · CLAHE]
    D --> E[Detection<br/>Haar Cascade · YOLOv11n-face]
    E --> F[Evaluation<br/>IoU ≥ 0.50, one-to-one matching]
    F --> G[Results<br/>results/*.csv · figures/]
```

1. **Dataset:** 25 original photos in three conditions. The file name prefix gives the condition.

   | Prefix | Condition | Photos | Faces |
   |---|---|---:|---:|
   | `normal_` | Normal light | 11 | 20 |
   | `dusuk_` | Low light | 7 | 14 |
   | `kucuk_` | Challenging case: small faces | 7 | 14 |

2. **Preparation:** rotate by EXIF orientation, resize the long side to 1280 px, remove EXIF metadata (location, device).
3. **Labeling:** every visible face was boxed by hand with a project-specific tool (`label_tool.py`). Format: one face per line, `x1 y1 x2 y2` in pixels.
4. **Enhancement:** brightness/contrast and histogram equalization are implemented from scratch; CLAHE uses OpenCV.
5. **Detection:** 2 detectors × 4 versions = **8 controlled experiments.** Photos, labels and parameters are identical across experiments.
6. **Evaluation:** predictions are matched one-to-one (greedy) to ground-truth boxes with **IoU ≥ 0.50**. TP, FP, FN, precision, recall, F1, counting error (MAE) and runtime are reported.

---

## Installation

Requires Python 3.10 – 3.13.

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
```

> OpenCV is pinned to 4.x in `requirements.txt` because Haar Cascade was removed from the main OpenCV 5.x package.

### About the data

For privacy, **the photos (`data/`) and result files (`results/`) are not included in this repository** (`.gitignore`). To run the experiments, place the photos in `data/images/` and the label files in `data/labels/`.

---

## Usage

Run all commands from the project root.

```bash
python src/config.py             # check that the model files are in place
python src/run_experiments.py    # 8 experiments -> results/*.csv, results/run_info.json, results/vis/
python src/make_figures.py       # figures -> results/figures/
python src/verify_hist_eq.py     # compare the hand-written histogram equalization with cv2.equalizeHist
python src/flowchart.py          # flowchart -> docs/akis_semasi.png
```

To build the dataset from scratch:

```bash
python src/prepare_dataset.py    # data/raw -> data/images
python src/label_tool.py         # label faces -> data/labels/
```

### Single-photo demos

```bash
python src/demo_detect.py data/images/dusuk_04.jpg          # both detectors, face count and time
python src/demo_detect.py new_photo.jpg hepsi               # 4 versions × 2 detectors
python src/demo_enhance.py data/images/dusuk_04.jpg         # 4 versions and their histograms
python src/demo_metrics.py                                  # IoU and metric calculation example
```

### GUI

```bash
python src/arayuz.py
```

A Tkinter desktop interface:

- Load photos by **drag and drop** (one or more photos, or a folder) or with "Fotoğraf Aç". Supports JPG, PNG, JFIF, BMP and WEBP.
- Run Haar, YOLO or both side by side; switch between the four image versions.
- Adjust Haar (scaleFactor, minNeighbors, minSize), YOLO (conf, NMS IoU) and enhancement (α, β, CLAHE clip limit and tile size) parameters with sliders. "Varsayılan ayarlar" restores the values used in the report.
- For labeled photos in `data/images`, draw the ground-truth boxes and show TP / FP / FN, precision, recall and F1.
- Use `←` `→` to move between photos; save the result as PNG.

Drag and drop needs the `tkinterdnd2` package (listed in `requirements.txt`); without it the GUI still works with the "Fotoğraf Aç" button. GUI settings do not modify `config.py`.

---

## Project structure

```
├── README.md
├── requirements.txt
├── models/
│   ├── haarcascade_frontalface_default.xml   Haar Cascade model
│   └── yolov11n-face.pt                      YOLO face model
├── data/                       (not in the repository)
│   ├── images/                 photos used in the experiments
│   └── labels/                 ground-truth boxes, one .txt per photo
├── src/
│   ├── config.py               all fixed parameters
│   ├── dataset.py              photo and label I/O
│   ├── prepare_dataset.py      photo preparation
│   ├── label_tool.py           labeling tool
│   ├── enhance.py              image enhancement methods
│   ├── verify_hist_eq.py       histogram equalization check
│   ├── detectors.py            Haar Cascade and YOLOv11n-face
│   ├── metrics.py              IoU, matching, precision / recall / F1
│   ├── run_experiments.py      all experiments
│   ├── make_figures.py         figures
│   ├── flowchart.py            flowchart
│   ├── demo_detect.py          detection on a single photo
│   ├── demo_enhance.py         enhancement and histograms on a single photo
│   ├── demo_metrics.py         metric calculation example
│   └── arayuz.py               desktop GUI
├── results/                    (not in the repository) experiment outputs
└── docs/akis_semasi.png        flowchart
```

### Output files (`results/`)

| File | Contents |
|---|---|
| `summary.csv` | summary of the 8 experiments (precision, recall, F1, MAE, time) |
| `summary_by_condition.csv` | the same summary per condition |
| `per_image.csv` | ground-truth/predicted counts, TP/FP/FN, counting error and times for every photo and experiment |
| `predictions.csv` | every predicted box (`x1 y1 x2 y2`), its score, whether it matched, and its IoU |
| `image_stats.csv` | mean brightness, contrast (grayscale std) and entropy of every version |
| `run_info.json` | parameters, model sources, library versions, machine info |
| `vis/<detector>/<version>/` | images with boxes drawn (green: ground truth, blue: true positive, red: false positive, orange: missed face) |
| `figures/` | figures used in the report |

---

## Pretrained models

| Model | Details | Source |
|---|---|---|
| Haar Cascade (Viola–Jones) | `haarcascade_frontalface_default.xml` · 24×24 window, 25 stages, 2913 weak classifiers | [OpenCV](https://github.com/opencv/opencv/tree/4.x/data/haarcascades) |
| YOLOv11n-face | `yolov11n-face.pt` · release 1.0.0 · ≈2.6M parameters · single `face` class · trained on WIDER FACE | [akanametov/yolo-face](https://github.com/akanametov/yolo-face) |
| Ultralytics | library used to run YOLO models | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) |

Direct download of the YOLO model: <https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.pt>

## Fixed experiment settings (`src/config.py`)

| Parameter | Value |
|---|---|
| Image size | long side 1280 px (aspect ratio kept) |
| Brightness / contrast | `g = 1.4 · f + 30`, clipped to 0–255 (hand-written) |
| Histogram equalization | on the Y channel of YCrCb, CDF-based (hand-written, no `cv2.equalizeHist`) |
| CLAHE | on the Y channel of YCrCb, clip limit 2.0, 8×8 tiles (`cv2.createCLAHE`) |
| Haar Cascade | scaleFactor 1.1, minNeighbors 5, minSize 24×24, grayscale input |
| YOLOv11n-face | conf 0.25, NMS IoU 0.45, imgsz 640, CPU |
| Matching | IoU ≥ 0.50, one-to-one, greedy (sorted by IoU) |
| Timing | mean of 3 runs after a warm-up call; `infer_ms` = detector only, `e2e_ms` = enhancement + detector |

Parameters were not tuned on the test images; they are the same for every photo and every experiment. Both detectors are deterministic.

## Hand-written algorithms

Implemented in `src/enhance.py` without built-in functions:

- `equalize_hist_gray()`: histogram → cumulative distribution (CDF) → lookup table → pixel mapping. `src/verify_hist_eq.py` confirms the output is pixel-for-pixel identical to `cv2.equalizeHist`.
- `brightness_contrast()`: linear point operation `g = α·f + β`.

---

## Ethics and privacy

The photos show only the project author and one person who gave informed consent; no children are included. EXIF metadata was removed and the photos are not shared in this repository. No face recognition or identity labeling is performed; only "face present" boxes are drawn.
