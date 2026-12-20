"""Демо: одна команда на новом фото.

python src/predict.py --run main_resnet18_s1 --image my_photo.jpg
Печатает топ-3 класса с калиброванными вероятностями и решение: ответ или «не уверен».
Температура T и порог t берутся из results/summary.json (подобраны на val).
"""
import argparse
import json
import os
import sys

import torch
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, load_config  # noqa: E402
from data import eval_tf  # noqa: E402
from models import build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--run", default=None, help="по умолчанию — основной прогон из summary.json")
    ap.add_argument("--threshold", type=float, default=None, help="переопределить порог отказа")
    ap.add_argument("--T", type=float, default=None, help="переопределить температуру")
    args = ap.parse_args()
    S = json.load(open(os.path.join(ROOT, "results", "summary.json")))
    run = args.run or S["main_run"]
    T = args.T or next(c["T"] for c in S["calibration"] if c["run"] == run)
    t = S["selective"]["threshold"] if args.threshold is None else args.threshold
    cfg = load_config()
    ck = torch.load(os.path.join(ROOT, "runs", run, "best.pt"), map_location="cpu")
    model = build(ck["model"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"]); model.eval()
    img = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    x = eval_tf(cfg["train"]["img_size"])(img).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(model(x)[0] / T, 0)
    top = torch.topk(p, 3)
    print(f"run={run}  T={T:.3f}  threshold={t:.3f}")
    for v, i in zip(top.values, top.indices):
        print(f"  {ck['classes'][i]:10s} {v:.3f}")
    print("Ответ:", ck["classes"][top.indices[0]] if top.values[0] >= t else "НЕ УВЕРЕН (abstain)")


if __name__ == "__main__":
    main()
