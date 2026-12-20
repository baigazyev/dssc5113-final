"""Сохраняет предсказания (логиты) обученной модели на val и test.

Запуск: python src/evaluate.py --run main_resnet18_s0
Выход: predictions/<run>_val.csv и predictions/<run>_test.csv
Все цифры отчёта потом считаются ТОЛЬКО из этих файлов (src/analysis.py),
поэтому любой номер можно воспроизвести без GPU.
Тест прогоняется один раз, после того как все решения приняты на val.
"""
import argparse
import csv
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, load_config, softmax  # noqa: E402
from data import ImageList, eval_tf, read_split  # noqa: E402
from models import build  # noqa: E402
from train import predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", default="val,test,ood")
    args = ap.parse_args()
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(ROOT, "runs", args.run, "best.pt"), map_location=device)
    classes = ck["classes"]
    model = build(ck["model"], len(classes), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    os.makedirs(os.path.join(ROOT, "predictions"), exist_ok=True)
    for split in args.splits.split(","):
        items = read_split(split, classes, ck.get("splits", "splits.csv"))
        if not items:
            print(f"{args.run} {split}: пусто, пропускаю")
            continue
        dl = DataLoader(ImageList(items, eval_tf(cfg["train"]["img_size"])), batch_size=64,
                        num_workers=cfg["train"]["num_workers"])
        logits, y, files = predict(model, dl, device)
        p = softmax(logits)
        path = os.path.join(ROOT, "predictions", f"{args.run}_{split}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "label", "pred", "conf"] + [f"logit_{c}" for c in classes])
            for i in range(len(y)):
                w.writerow([files[i], classes[y[i]] if y[i] >= 0 else "other", classes[p[i].argmax()], f"{p[i].max():.6f}"]
                           + [f"{v:.6f}" for v in logits[i]])
        acc = (p.argmax(1) == y).mean() if split != "ood" else float("nan")
        print(f"{args.run} {split}: n={len(y)} accuracy={acc:.4f} -> {path}")


if __name__ == "__main__":
    main()
