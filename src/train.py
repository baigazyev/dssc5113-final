"""Обучение одной модели с одним сидом.

Пример:  python src/train.py --model resnet18 --seed 0
Лучшая эпоха выбирается по macro-F1 на ВАЛИДАЦИИ (тест здесь не используется вообще).
Каждый запуск (и неудачный тоже) дописывается в experiments/log.csv.
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, load_config, macro_f1, set_seed  # noqa: E402
from data import ImageList, eval_tf, read_split, train_tf  # noqa: E402
from models import build, n_params  # noqa: E402


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "nogit"


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, ys, files = [], [], []
    for x, y, f in loader:
        logits.append(model(x.to(device)).float().cpu())
        ys.append(y)
        files += list(f)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy(), files


def log_run(row):
    """Дописывает запуск в experiments/log.csv. Если набор колонок изменился,
    файл переписывается с объединённым заголовком (старые строки не теряются)."""
    path = os.path.join(ROOT, "experiments", "log.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows, fields = [], []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rd = csv.DictReader(f)
            fields = list(rd.fieldnames or [])
            rows = list(rd)
    fields += [k for k in row if k not in fields]
    rows.append(row)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["scratch", "resnet18"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--aug", choices=["full", "none"], default="full")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--splits", default="splits.csv", help="файл сплита в data/ (splits_local.csv для эксперимента local)")
    ap.add_argument("--no-pretrained", action="store_true", help="только для быстрой проверки кода без интернета")
    ap.add_argument("--limit", type=int, default=0, help="взять N примеров (дымовой тест)")
    args = ap.parse_args()

    cfg = load_config()
    hp = dict(cfg["train"][args.model])
    if args.epochs: hp["epochs"] = args.epochs
    if args.lr: hp["lr"] = args.lr
    classes = cfg["classes"]
    k = len(classes)
    run_id = f"{args.tag}_{args.model}_s{args.seed}"
    out = os.path.join(ROOT, "runs", run_id)
    os.makedirs(out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)

    row = dict(run_id=run_id, tag=args.tag, splits=args.splits, model=args.model, seed=args.seed, aug=args.aug,
               epochs=hp["epochs"], lr=hp["lr"], weight_decay=hp["weight_decay"],
               batch_size=cfg["train"]["batch_size"], status="started", best_epoch="", val_macro_f1="",
               n_params="", train_minutes="", n_train="", n_val="", device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
               torch=torch.__version__, python=platform.python_version(), git=git_commit(),
               command="python " + " ".join(sys.argv))
    t0 = time.time()
    try:
        size = cfg["train"]["img_size"]
        tr, va = read_split("train", classes, args.splits), read_split("val", classes, args.splits)
        if args.limit:
            rng = np.random.default_rng(0)
            tr = [tr[i] for i in rng.permutation(len(tr))[:args.limit]]
            va = va[:args.limit]
        g = torch.Generator().manual_seed(args.seed)
        tl = DataLoader(ImageList(tr, train_tf(size) if args.aug == "full" else eval_tf(size)),
                        batch_size=cfg["train"]["batch_size"], shuffle=True, generator=g,
                        num_workers=cfg["train"]["num_workers"], drop_last=True)
        vl = DataLoader(ImageList(va, eval_tf(size)), batch_size=64, num_workers=cfg["train"]["num_workers"])

        model = build(args.model, k, pretrained=not args.no_pretrained).to(device)
        row.update(n_params=n_params(model), n_train=len(tr), n_val=len(va))
        # Функция потерь: кросс-энтропия = -log p(истинный класс), среднее по батчу.
        loss_fn = nn.CrossEntropyLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        steps = hp["epochs"] * len(tl)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=steps, pct_start=0.15)
        scaler = torch.amp.GradScaler(enabled=device == "cuda")

        best, hist = -1.0, []
        for ep in range(1, hp["epochs"] + 1):
            model.train()
            tot, n = 0.0, 0
            for x, y, _ in tl:
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                    loss = loss_fn(model(x), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()   # обратное распространение ошибки
                scaler.step(opt)                # шаг AdamW
                scaler.update()
                sched.step()
                tot += loss.item() * len(y); n += len(y)
            lv, yv, _ = predict(model, vl, device)
            f1 = macro_f1(yv, lv.argmax(1), k)
            hist.append(dict(epoch=ep, train_loss=tot / max(n, 1), val_macro_f1=f1))
            print(f"[{run_id}] epoch {ep:2d} loss {tot / max(n, 1):.4f} val macro-F1 {f1:.4f}")
            if f1 > best:
                best = f1
                row["best_epoch"] = ep
                torch.save({"model": args.model, "classes": classes, "splits": args.splits, "state_dict": model.state_dict(),
                            "epoch": ep, "val_macro_f1": f1}, os.path.join(out, "best.pt"))
        with open(os.path.join(out, "history.json"), "w") as f:
            json.dump(hist, f, indent=1)
        row.update(status="ok", val_macro_f1=round(best, 4))
    except Exception:
        traceback.print_exc()
        row["status"] = "failed: " + traceback.format_exc().strip().splitlines()[-1][:150]
    row["train_minutes"] = round((time.time() - t0) / 60, 2)
    log_run(row)
    print("LOG:", row["run_id"], row["status"], row["val_macro_f1"])


if __name__ == "__main__":
    main()
