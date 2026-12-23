# Pothole Detection: DETR vs YOLOv8 vs Deformable DETR

A comparative computer vision project investigating the accuracy, small-object performance, detection errors, and inference efficiency of three fine-tuned object detectors on a custom pothole dataset.

The experiments use Facebook Research's DETR-R50, Ultralytics YOLOv8l, and SenseTime Deformable DETR. All three were fine-tuned for 50 epochs. A Gradio demo compares DETR-R50 and YOLOv8l on user-uploaded road images.

## Results at a glance

| Model | mAP@50:95 | mAP@50 | mAP@75 | AP Small | AP Medium | AP Large | AR@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DETR-R50 | 47.59% | **78.82%** | 49.36% | 14.12% | 38.12% | 61.16% | 65.03% |
| YOLOv8l | 49.75% | 78.13% | 52.92% | 16.48% | 41.29% | 62.01% | 67.22% |
| Deformable DETR | **50.76%** | 76.64% | **54.88%** | **18.40%** | **43.06%** | **63.13%** | **69.64%** |

![Detection accuracy comparison](results/detection_accuracy.png)

Deformable DETR obtained the highest overall COCO AP and improved small-object AP by **4.28 percentage points** over DETR-R50 (approximately **30.3% relative**). DETR-R50 achieved the highest AP at IoU 0.50. These are validation-set results from the reported best checkpoints, not independently held-out test performance.

## Dataset and experimental setup

| Split | Images | Bounding boxes |
|---|---:|---:|
| Training | 714 | 2,021 |
| Validation | 153 | 388 |
| Total | 867 | 2,409 |

- Roboflow pothole dataset, COCO JSON export; images are 640 × 640 pixels.
- One foreground category: pothole (COCO category ID 1). Category ID 0 is a dataset placeholder.
- The original DETR pipeline uses two foreground label slots, with the actual pothole class at ID 1. YOLOv8l and Deformable DETR use class index 0, mapped to COCO category ID 1 during evaluation.
- Training began from pretrained object detection weights and ran for 50 epochs per model on cloud GPUs (Google Colab and/or Kaggle).
- Checkpoints were selected using validation AP. DETR-R50's best logged epoch was 48; Deformable DETR's was 46.
- A common COCO bounding-box evaluator used the same 153 images, category ID 1, and maxDets of 100 for aggregate AP. Model-specific preprocessing and postprocessing were retained. YOLO evaluation used 640-pixel input, NMS IoU 0.7, and a 0.001 confidence floor.
- Complete an independent test-set evaluation before generalizing these results to deployment.

**Dataset attribution:** The supplied COCO export identifies CC BY 4.0 licensing. Before public release, add the exact dataset creator, version and source URL from the original Roboflow export, and fulfill the attribution requirements. Raw dataset images are not included in this repository package.

## Small-object analysis

![Object-size performance](results/object_size_analysis.png)

All three detectors have substantially lower AP on small potholes than on large potholes. Deformable DETR performs best in each COCO size group in this experiment. The results are consistent with the motivation for multi-scale deformable attention, but they do not establish a causal architectural effect because the training and model pipelines differ.

## Error analysis

Predictions were matched to ground-truth bounding boxes at confidence 0.50 and IoU 0.50, using one-to-one score-ordered matching.

| Model | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| DETR-R50 | **316** | 205 | **72** | 60.65% | **81.44%** | 69.53% |
| YOLOv8l | 253 | **43** | 135 | **85.47%** | 65.21% | 73.98% |
| Deformable DETR | 262 | 55 | 126 | 82.65% | 67.53% | **74.33%** |

![Error analysis](results/error_analysis.png)

DETR-R50 recovered more annotated potholes at this operating point but also produced more false positives. YOLOv8l achieved the highest precision and the fewest false positives, with lower recall. Deformable DETR achieved the highest F1. Confidence calibration differs across models; conclusions at one threshold do not replace the full precision–recall evaluation.

## Inference efficiency

| Model | Parameters | FP32 parameter memory | Average latency | P95 latency | FPS |
|---|---:|---:|---:|---:|---:|
| DETR-R50 | 41.50 M | 158.32 MiB | 74.78 ms | 79.29 ms | 13.37 |
| YOLOv8l | 43.63 M | 166.44 MiB | **55.22 ms** | **56.57 ms** | **18.11** |
| Deformable DETR | **40.05 M** | **152.77 MiB** | 217.28 ms | 221.33 ms | 4.60 |

![Accuracy versus speed](results/accuracy_vs_speed.png)

Latency was measured on Tesla T4 GPU sessions with batch size 1. These are preliminary end-to-end prediction measurements (excluding image disk access), not controlled architecture-only benchmarks: cloud sessions and implementations differed, input resolutions were model-specific, and Deformable DETR used disabled custom kernels. FP32 parameter memory is calculated from parameter count, not serialized checkpoint size or peak GPU memory.

YOLOv8l was fastest under the measured setup, while Deformable DETR achieved the strongest overall AP.

## Qualitative predictions and demo

The same road image processed by the two available demo models:

| DETR-R50 | YOLOv8l |
|---|---|
| ![DETR prediction](assets/predictions/detr-r50.webp) | ![YOLO prediction](assets/predictions/yolov8l.webp) |

The Gradio interface accepts road images, lets users choose one or both models, adjusts confidence thresholds, and displays bounding boxes, counts and per-image prediction time. In this illustrative example, DETR displays more boxes than YOLO; without ground truth, the additional boxes cannot be definitively classified as false positives.

The notebook-based demo has been tested by the project author. The standalone entry point in this package is an adaptation for local reuse and requires the original modified DETR source and both trained checkpoints. It has been syntax-checked, not validated against those runtime files.

### Run the standalone demo

1. Add the exact modified DETR source used during training to `detr/` (including `models/`, `util/` and `datasets/`). Preserve the custom class-count change and any compatibility fixes.
2. Copy the trusted trained DETR and YOLOv8l checkpoints to the locations below.
3. Create a compatible Python environment. Use the package versions recorded in your working training/demo notebooks where possible; the provided requirements are an unpinned starting point.

```bash
python -m pip install -r requirements.txt
python app.py --device auto
```

The local Gradio address appears in the terminal. On a Mac without CUDA the demo uses CPU and will run more slowly. Use `--share` only if you want to expose a temporary public demo link; avoid uploading sensitive imagery. Model weights are not distributed in this starter package.

### Repository layout

```text
pothole-detection/
├── README.md
├── app.py
├── requirements.txt
├── .gitignore
├── assets/predictions/      # Actual demo prediction images
├── results/                 # Reported results CSV and six graphs (PNG/PDF)
├── notebooks/               # Add original training/evaluation notebooks
├── checkpoints/             # Add trusted local checkpoints; not committed
└── detr/                    # Add exact modified DETR source; not yet bundled
```

Expected checkpoint paths:

```text
checkpoints/detr_best.pth
checkpoints/yolov8l_best.pt
```

Other locations can be passed using `--detr-source`, `--detr-checkpoint`, and `--yolo-checkpoint`.

## Reproducibility and limitations

- The reported metrics and visual analysis are available in [the results CSV](results/final_model_comparison.csv). The evaluated validation split was also used for model selection.
- Original training/evaluation notebooks, specific dependency versions, the modified DETR source, exact dataset attribution, and available checkpoints must be added separately to reproduce the experiment.
- Deformable DETR completed 50 epochs and its best epoch-46 checkpoint was evaluated. The final checkpoint was subsequently unavailable; the surviving epoch-32 backup is **not** substituted for it. Thus the recorded three-model comparison is retained but the demo deploys only DETR-R50 and YOLOv8l.
- No independent test-set, confidence intervals, or repeated-run results are reported.
- No claim is made that this is a safety-certified road inspection system.

## References and acknowledgements

- [Facebook Research DETR](https://github.com/facebookresearch/detr)
- [DETR paper](https://arxiv.org/abs/2005.12872)
- [Deformable DETR paper](https://arxiv.org/abs/2010.04159)
- [Hugging Face SenseTime/deformable-detr](https://huggingface.co/SenseTime/deformable-detr)
- [Ultralytics](https://github.com/ultralytics/ultralytics)
- [COCO API](https://github.com/cocodataset/cocoapi)
- [Gradio](https://www.gradio.app/)

Upstream code, model weights and dataset material remain subject to their respective licenses. Include upstream notices and review redistribution terms before publishing third-party code or weights.
