"""Launch a two-model pothole detection demo with the author's trusted weights."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import time

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms as T
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detr-source", type=Path, default=ROOT / "detr")
    parser.add_argument("--detr-checkpoint", type=Path, default=ROOT / "checkpoints/detr_best.pth")
    parser.add_argument("--yolo-checkpoint", type=Path, default=ROOT / "checkpoints/yolov8l_best.pt")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    parser.add_argument("--share", action="store_true", help="Create a temporary public link")
    return parser.parse_args()


def load_predictors(args):
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    if not (args.detr_source / "models" / "__init__.py").is_file():
        raise FileNotFoundError("Add the exact modified DETR source used during training.")
    for path in (args.detr_checkpoint, args.yolo_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(f"Missing trusted checkpoint: {path}")

    sys.path.insert(0, str(args.detr_source.resolve()))
    models = importlib.import_module("models")
    if not Path(models.__file__).resolve().is_relative_to(args.detr_source.resolve()):
        raise ImportError("The imported models module is not your DETR source.")

    # Avoid downloading a pretrained backbone: the full checkpoint is loaded below.
    backbone = importlib.import_module("models.backbone")
    if hasattr(backbone, "is_main_process"):
        backbone.is_main_process = lambda: False

    # Only load the author's own trusted checkpoint; it includes an args Namespace.
    ckpt = torch.load(args.detr_checkpoint, map_location="cpu", weights_only=False)
    model_args = ckpt["args"]
    model_args.device = str(device)
    model_args.num_classes = 2
    detr, _, postprocessors = models.build_model(model_args)
    detr.load_state_dict(ckpt["model"], strict=True)
    detr.to(device).eval()
    del ckpt

    yolo = YOLO(str(args.yolo_checkpoint))
    yolo.to(device)

    transform = T.Compose([
        T.Resize(800, max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    @torch.inference_mode()
    def predict_detr(image):
        w, h = image.size
        out = detr(transform(image).unsqueeze(0).to(device))
        result = postprocessors["bbox"](
            out, torch.tensor([[h, w]], device=device)
        )[0]
        keep = result["labels"] == 1
        return result["boxes"][keep].cpu().numpy(), result["scores"][keep].cpu().numpy()

    @torch.inference_mode()
    def predict_yolo(image):
        result = yolo.predict(
            source=image, imgsz=640, conf=0.001, iou=0.7,
            max_det=100, device=str(device), verbose=False,
        )[0]
        keep = result.boxes.cls == 0
        return result.boxes.xyxy[keep].cpu().numpy(), result.boxes.conf[keep].cpu().numpy()

    return device, predict_detr, predict_yolo


def draw_predictions(image, boxes, scores, threshold, color):
    output = image.copy()
    draw = ImageDraw.Draw(output)
    w, h = image.size
    width = max(2, int(min(w, h) * 0.005))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(14, int(min(w, h) * 0.025)))
    except OSError:
        font = ImageFont.load_default()

    count = 0
    for box, score in zip(boxes, scores):
        if not np.isfinite(box).all() or not np.isfinite(score) or score < threshold:
            continue
        x1, y1, x2, y2 = map(float, box)
        x1, x2 = (np.clip(x, 0, w - 1) for x in (x1, x2))
        y1, y2 = (np.clip(y, 0, h - 1) for y in (y1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        txt = f"Pothole {score:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), txt, font=font)
        tw, th = right-left+8, bottom-top+8
        lx = max(0, min(x1, w-tw))
        ly = max(0, y1-th)
        draw.rectangle((lx, ly, lx+tw, ly+th), fill=color)
        draw.text((lx+4-left, ly+4-top), txt, fill="white", font=font)
        count += 1
    return output, count


def build_demo(device, predict_detr, predict_yolo):
    def detect(image, threshold, choice):
        if image is None:
            raise gr.Error("Please upload a road image.")
        image = image.convert("RGB")
        results = []
        outputs = [None, None]
        for index, (name, predictor, color) in enumerate([
            ("DETR-R50", predict_detr, "#2563eb"),
            ("YOLOv8l", predict_yolo, "#16a34a"),
        ]):
            if choice not in (name, "Compare both"):
                continue
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            boxes, scores = predictor(image)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = 1000 * (time.perf_counter() - start)
            outputs[index], count = draw_predictions(image, boxes, scores, threshold, color)
            results.append(f"| {name} | {count} | {elapsed:.2f} ms |")
        summary = "| Model | Detected potholes | Prediction time |\n|---|---:|---:|\n" + "\n".join(results)
        return outputs[0], outputs[1], summary

    with gr.Blocks() as demo:
        gr.Markdown("# Pothole detection\nCompare fine-tuned DETR-R50 and YOLOv8l.")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="pil", label="Road image")
                choice = gr.Radio(["DETR-R50", "YOLOv8l", "Compare both"], value="Compare both", label="Model")
                threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Confidence")
                submit = gr.Button("Detect potholes", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    detr_out = gr.Image(label="DETR-R50")
                    yolo_out = gr.Image(label="YOLOv8l")
                summary = gr.Markdown()
        submit.click(detect, [image, threshold, choice], [detr_out, yolo_out, summary])
    return demo


if __name__ == "__main__":
    args = cli()
    device, detr_predict, yolo_predict = load_predictors(args)
    build_demo(device, detr_predict, yolo_predict).launch(share=args.share)
