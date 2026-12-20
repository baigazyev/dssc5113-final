"""Рисует обзор ТЕКУЩИХ папок raw_test/_sorting (ничего не перемещает и не удаляет).

python scripts/overview.py            -> docs/sorted_overview_1.jpg, _2.jpg ...
python scripts/overview.py raw_test/toyota   -> обзор папки марки
Строка = одна папка-машина, до 12 кадров равномерно.
"""
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif")


def natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "raw_test", "_sorting")
    tag = os.path.basename(os.path.normpath(base)).lstrip("_")
    cars = sorted((d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))), key=natural)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    tile, cols, label_w, per_sheet = 140, 12, 120, 15
    for s in range(0, len(cars), per_sheet):
        chunk = cars[s:s + per_sheet]
        sheet = Image.new("RGB", (label_w + cols * tile, len(chunk) * tile), "white")
        dr = ImageDraw.Draw(sheet)
        for r, car in enumerate(chunk):
            d = os.path.join(base, car)
            files = sorted(f for f in os.listdir(d) if f.lower().endswith(EXTS))
            dr.text((6, r * tile + 10), car, fill="black", font=font)
            dr.text((6, r * tile + 40), f"{len(files)} photos", fill="gray", font=font)
            step = max(1, len(files) / cols)
            for c, f in enumerate([files[int(k * step)] for k in range(min(cols, len(files)))]):
                im = ImageOps.exif_transpose(Image.open(os.path.join(d, f))).convert("RGB")
                im.thumbnail((tile - 4, tile - 4))
                sheet.paste(im, (label_w + c * tile + 2, r * tile + 2))
            dr.line([(0, (r + 1) * tile - 1), (sheet.width, (r + 1) * tile - 1)], fill="red")
        out = os.path.join(ROOT, "docs", f"{tag}_overview_{s // per_sheet + 1}.jpg")
        sheet.save(out, quality=80)
        print(out)
    print(f"папок-машин: {len(cars)}")


if __name__ == "__main__":
    main()
