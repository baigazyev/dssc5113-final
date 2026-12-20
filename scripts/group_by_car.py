"""Шаг 1 сортировки: раскладывает фото по машинам по времени съёмки и рисует обзор.

python scripts/group_by_car.py --src ~/Desktop/cars
-> raw_test/_sorting/car01/, car02/, ...  (КОПИИ, оригиналы в --src не трогаются)
-> docs/cars_overview_1.jpg, _2.jpg ...   (одна строка = одна машина, подписаны carNN)

Новая машина начинается, если пауза между кадрами больше --gap секунд.
Потом: python scripts/assign_brands.py car01=toyota car02=audi ...
"""
import argparse
import os
import shutil
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont, ImageOps

try:  # если установлен pillow-heif, читаем и HEIC, замаскированные под .jpeg
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

# скрипт намеренно зависит только от Pillow (есть в Anaconda «из коробки»)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif")


def exif_info(img):
    ex = img.getexif()
    sub = ex.get_ifd(0x8769) if hasattr(ex, "get_ifd") else {}
    dt = sub.get(36867) or ex.get(306)
    try:
        return datetime.strptime(str(dt).strip("\x00"), "%Y:%m:%d %H:%M:%S"), ""
    except (ValueError, TypeError):
        return None, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, nargs="+", help="одна или несколько папок с фото")
    ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--rows-per-sheet", type=int, default=15)
    args = ap.parse_args()
    files = sorted(os.path.join(d, f) for d in args.src for f in os.listdir(d) if f.lower().endswith(EXTS))
    items, bad = [], []
    for p in files:
        try:
            dt, _ = exif_info(Image.open(p))
        except Exception:
            bad.append(os.path.basename(p))  # не картинка / HEIC без pillow-heif / битый файл
            continue
        items.append((dt or datetime.fromtimestamp(os.path.getmtime(p)), p))
    if bad:
        print(f"[!] Не удалось открыть {len(bad)} файлов (пропущены):")
        for b in bad:
            print("   ", b)
    items.sort()
    cars, prev = [], None
    for dt, p in items:
        if prev is None or (dt - prev).total_seconds() > args.gap:
            cars.append([])
        cars[-1].append((dt, p))
        prev = dt
    out = os.path.join(ROOT, "raw_test", "_sorting")
    if os.path.isdir(out):
        shutil.rmtree(out)  # пересобираем с нуля, чтобы не было дублей от прошлого запуска
    os.makedirs(out, exist_ok=True)
    for i, car in enumerate(cars, 1):
        d = os.path.join(out, f"car{i:02d}")
        os.makedirs(d, exist_ok=True)
        for _, p in car:
            shutil.copy2(p, d)  # copy2 сохраняет дату файла; EXIF внутри файла не меняется
    print(f"{len(items)} фото -> {len(cars)} машин (пауза > {args.gap} c = новая машина) в {out}")

    # обзорные листы: строка = машина, до 10 миниатюр
    tile, cols, label_w = 150, 10, 110
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    for s in range(0, len(cars), args.rows_per_sheet):
        chunk = cars[s:s + args.rows_per_sheet]
        sheet = Image.new("RGB", (label_w + cols * tile, len(chunk) * tile), "white")
        dr = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.load_default(size=22)
        except TypeError:  # старый Pillow
            font = ImageFont.load_default()
        for r, car in enumerate(chunk):
            n = s + r + 1
            dr.text((8, r * tile + 10), f"car{n:02d}", fill="black", font=font)
            dr.text((8, r * tile + 40), f"{len(car)} photos", fill="gray", font=font)
            dr.text((8, r * tile + 70), car[0][0].strftime("%H:%M"), fill="gray", font=font)
            step = max(1, len(car) / cols)
            picks = [car[int(k * step)] for k in range(min(cols, len(car)))]
            for c, (_, p) in enumerate(picks):
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                im.thumbnail((tile - 4, tile - 4))
                sheet.paste(im, (label_w + c * tile + 2, r * tile + 2))
            dr.line([(0, (r + 1) * tile - 1), (sheet.width, (r + 1) * tile - 1)], fill="red")
        path = os.path.join(ROOT, "docs", f"cars_overview_{s // args.rows_per_sheet + 1}.jpg")
        sheet.save(path, quality=80)
        print("обзор ->", path)
    big = [f"car{i:02d}({len(c)})" for i, c in enumerate(cars, 1) if len(c) > 15]
    if big:
        print("[!] Подозрительно много кадров (возможно, 2 машины слиплись):", ", ".join(big))


if __name__ == "__main__":
    main()
