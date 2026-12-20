"""Удаляет дубликаты, проверяет утечку и делит веб-данные на train/val.

1. pHash (перцептивный хэш, 64 бита) для каждой картинки.
2. Веб-картинка ближе hamming_vs_test к ЛЮБОМУ тест-фото -> выкидываем (утечка).
3. Внутри веба: картинки ближе hamming_within_train -> оставляем одну.
4. Сплит по ГРУППАМ: группа = класс + автор на Commons. Фото одного автора
   часто одной и той же машины, поэтому весь автор целиком уходит либо в train,
   либо в val (near-duplicates в одном сплите — требование задания).

Выход: data/splits.csv (train/val/test), data/removed.csv, results/leakage_check.txt,
       docs/web_check/<класс>.jpg — контактные листы для ручной чистки мусора.
Чтобы выкинуть мусор вручную: впиши имя файла в data/web_blacklist.txt и перезапусти.
"""
import argparse
import csv
import os
import sys

import imagehash
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, load_config  # noqa: E402
from prepare_test import contact_sheet  # noqa: E402

DATA = os.path.join(ROOT, "data")


def phash(path):
    with Image.open(path) as im:
        return imagehash.phash(im.convert("RGB"))


def to_bits(hs):
    return np.array([h.hash.flatten() for h in hs], dtype=bool)


def hamming_matrix(a, b):
    # (n,64) x (m,64) -> (n,m) число различающихся битов
    return (a[:, None, :] != b[None, :, :]).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--web-dirs", default="web,web_extra", help="папки в data/ с веб-картинками")
    ap.add_argument("--out", default="splits.csv", help="имя файла сплита в data/")
    args = ap.parse_args()
    web_dirs = args.web_dirs.split(",")
    tag = "" if args.out == "splits.csv" else "_" + args.out.replace("splits_", "").replace(".csv", "")
    cfg = load_config()
    classes = cfg["classes"]
    rng = np.random.default_rng(cfg["split"]["seed"])

    # --- тест
    with open(os.path.join(DATA, "test", "test_manifest.csv"), encoding="utf-8") as f:
        test = list(csv.DictReader(f))
    test_h = [phash(os.path.join(DATA, "test", r["file"])) for r in test]
    test_bits = to_bits(test_h)

    # --- источники веба
    src = {}
    for sf in [f"{d}/sources.csv" for d in web_dirs] + ["web_extra/sources_extra.csv"]:
        p = os.path.join(DATA, sf)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    src[os.path.join(os.path.dirname(sf), r["file"])] = r
    black = set()
    bl = os.path.join(DATA, "web_blacklist.txt")
    if os.path.exists(bl):
        black = {ln.strip() for ln in open(bl, encoding="utf-8") if ln.strip()}

    kept, removed = [], []
    for c in classes:
        items = []
        for base in web_dirs:
            d = os.path.join(DATA, base, c)
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                rel = f"{base}/{c}/{fn}"
                if fn in black:
                    removed.append((rel, "blacklist")); continue
                try:
                    h = phash(os.path.join(DATA, rel))
                except Exception:
                    removed.append((rel, "broken")); continue
                items.append((rel, h))
        if not items:
            print(f"[!] нет веб-данных для {c}"); continue
        bits = to_bits([h for _, h in items])
        # утечка: близко к тесту
        d_test = hamming_matrix(bits, test_bits).min(1)
        # дубликаты внутри
        d_self = hamming_matrix(bits, bits)
        alive = []
        for i, (rel, h) in enumerate(items):
            if d_test[i] <= cfg["dedup"]["hamming_vs_test"]:
                removed.append((rel, f"near_test(d={d_test[i]})")); continue
            if any(d_self[i, j] <= cfg["dedup"]["hamming_within_train"] for j in alive):
                removed.append((rel, "duplicate")); continue
            alive.append(i)
        # группы по автору
        groups = {}
        for i in alive:
            rel = items[i][0]
            author = src.get(rel, {}).get("author", "") or rel  # без автора -> своя группа
            groups.setdefault(f"{c}|{author}", []).append(rel)
        keys = list(groups)
        rng.shuffle(keys)
        n_total, n_val = len(alive), 0
        for k in keys:
            split = "val" if n_val < cfg["split"]["val_fraction"] * n_total else "train"
            if split == "val":
                n_val += len(groups[k])
            for rel in groups[k]:
                kept.append(dict(file=rel, label=c, split=split, group=k))
        print(f"{c:8s} веб: {len(items):4d}  оставлено: {n_total:4d}  val: {n_val}")
        sample = [os.path.join(DATA, r["file"]) for r in kept if r["label"] == c][:120]
        os.makedirs(os.path.join(ROOT, "docs", "web_check"), exist_ok=True)
        contact_sheet(sample, os.path.join(ROOT, "docs", "web_check", f"{c}{tag}.jpg"), cols=10, tile=160)

    for r in test:
        kept.append(dict(file=f"test/{r['file']}", label=r["label"],
                         split="ood" if r["label"] == "other" else "test", group=r["car_id"]))

    with open(os.path.join(DATA, args.out), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "split", "group"])
        w.writeheader(); w.writerows(kept)
    with open(os.path.join(DATA, f"removed{tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["file", "reason"]); w.writerows(removed)

    # итоговая проверка утечки: минимальные расстояния между сплитами
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    tr = [r for r in kept if r["split"] == "train"]
    va = [r for r in kept if r["split"] == "val"]
    tr_bits = to_bits([phash(os.path.join(DATA, r["file"])) for r in tr])
    va_bits = to_bits([phash(os.path.join(DATA, r["file"])) for r in va])
    gtr, gva = {r["group"] for r in tr}, {r["group"] for r in va}
    lines = [
        f"train={len(tr)} val={len(va)} test={sum(r['label'] != 'other' for r in test)} ood={sum(r['label'] == 'other' for r in test)}",
        f"min pHash distance train-test: {hamming_matrix(tr_bits, test_bits).min()}",
        f"min pHash distance val-test:   {hamming_matrix(va_bits, test_bits).min()}",
        f"min pHash distance train-val:  {hamming_matrix(tr_bits, va_bits).min()}",
        f"общих групп (автор) train/val: {len(gtr & gva)}",
        f"удалено: {len(removed)} (причины в data/removed.csv)",
    ]
    open(os.path.join(ROOT, "results", f"leakage_check{tag}.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
