"""Показывает ВСЕ кадры выбранных групп с номерами (для разрезания слипшихся машин).

python scripts/show_car.py car03 car05 car27
-> docs/detail_car03.jpg ...   номера кадров = те же, что понимает assign_brands.py
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:
        font = ImageFont.load_default()
    for car in sys.argv[1:]:
        d = os.path.join(ROOT, "raw_test", "_sorting", car)
        files = sorted(os.listdir(d))  # тот же порядок, что в assign_brands.py
        tile, cols = 220, 6
        rows = (len(files) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile, rows * tile + 40), "white")
        dr = ImageDraw.Draw(sheet)
        dr.text((8, 5), car, fill="black", font=font)
        for i, f in enumerate(files):
            im = ImageOps.exif_transpose(Image.open(os.path.join(d, f))).convert("RGB")
            im.thumbnail((tile - 6, tile - 6))
            x, y = (i % cols) * tile, 40 + (i // cols) * tile
            sheet.paste(im, (x + 3, y + 3))
            dr.rectangle([x + 3, y + 3, x + 50, y + 36], fill="yellow")
            dr.text((x + 8, y + 5), str(i + 1), fill="black", font=font)
        out = os.path.join(ROOT, "docs", f"detail_{car}.jpg")
        sheet.save(out, quality=80)
        print(out)


if __name__ == "__main__":
    main()
