"""Шаг 2 сортировки: переносит машины из raw_test/_sorting в папки марок.

python scripts/assign_brands.py car01=toyota car02=audi car03=other car04=unsure car05=skip
  toyota/hyundai/kia/chevrolet/audi -> raw_test/<марка>/carNN/
  other  -> raw_test/_other_brands/carNN/   (марки вне 5 классов)
  unsure -> raw_test/_unsure/carNN/         (логотип не виден)
  skip   -> не используется (не машина, люди в кадре и т.п.)
Разбить слипшуюся машину: car07=toyota:1-6,audi:7-12  (номера кадров по порядку, с 1)
Склеить разрезанную машину: car05=hyundai@elantraG:8-9 car06=hyundai@elantraG
  (@имя = общая папка-машина; так одна физическая машина остаётся одной группой)
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import ROOT, load_config  # noqa: E402

SPECIAL = {"other": "_other_brands", "unsure": "_unsure"}


def main():
    classes = load_config()["classes"]
    src = os.path.join(ROOT, "raw_test", "_sorting")
    for arg in sys.argv[1:]:
        car, spec = arg.split("=")
        files = sorted(os.listdir(os.path.join(src, car)))
        parts = []
        for piece in spec.split(","):
            rng = None
            if ":" in piece:
                piece, rng = piece.split(":")
            brand, _, name = piece.partition("@")
            if rng:
                a, b = map(int, rng.split("-"))
                fs = files[a - 1:b]
                name = name or f"{car}{chr(97 + len(parts))}"
            else:
                fs = files
                name = name or car
            parts.append((brand, fs, name))
        for brand, fs, name in parts:
            if brand == "skip":
                continue
            if brand not in classes and brand not in SPECIAL:
                sys.exit(f"неизвестная марка '{brand}' в {arg}; допустимо: {classes + list(SPECIAL) + ['skip']}")
            dst = os.path.join(ROOT, "raw_test", SPECIAL.get(brand, brand), name)
            os.makedirs(dst, exist_ok=True)
            for f in fs:
                if os.path.exists(os.path.join(src, car, f)):
                    shutil.move(os.path.join(src, car, f), os.path.join(dst, f))
            print(f"{name:8s} -> {SPECIAL.get(brand, brand):14s} {len(fs)} фото")
    for b in classes + list(SPECIAL.values()):
        d = os.path.join(ROOT, "raw_test", b)
        if os.path.isdir(d):
            print(f"  {b:14s} машин: {len(os.listdir(d))}")


if __name__ == "__main__":
    main()
