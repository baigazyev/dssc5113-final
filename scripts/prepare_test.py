"""Готовит ТЕСТОВЫЙ набор из оригиналов с телефона.

Вход:  raw_test/<класс>/*.jpg|*.heic   (оригиналы, в репозиторий НЕ коммитим)
Выход: data/test/<класс>/<класс>_NNN.jpg  + data/test/test_manifest.csv
       docs/test_check/<класс>.jpg     — контактные листы для ручной проверки размытия

Что делает:
1. Поворачивает фото по EXIF и уменьшает до max_side.
2. Читает из EXIF дату съёмки и модель телефона, считает SHA-256 оригинала
   (на защите по хэшу видно, что файл в репозитории сделан из этого оригинала).
3. Ищет номера и лица каскадами Хаара и размывает их; плюс ручные рамки
   из data/manual_blur.csv для того, что детектор пропустил.
4. Сохраняет БЕЗ EXIF: GPS (адрес двора) в репозиторий не попадает.
5. Группирует фото в «машины» по времени съёмки (car_id) — нужно для
   анализа и для бутстрэпа по машинам.

Запуск:  python scripts/prepare_test.py --raw raw_test
"""
import argparse
import csv
import hashlib
import os
import sys
from datetime import datetime

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import ROOT, load_config  # noqa: E402

try:  # фото с iPhone бывают в HEIC
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif")
CASC = os.path.join(ROOT, "tools", "cascades")


def exif_info(img):
    ex = img.getexif()
    sub = ex.get_ifd(0x8769) if hasattr(ex, "get_ifd") else {}
    dt = sub.get(36867) or ex.get(306)  # DateTimeOriginal или DateTime
    device = f"{ex.get(271, '') or ''} {ex.get(272, '') or ''}".strip()
    try:
        dt = datetime.strptime(str(dt).strip("\x00"), "%Y:%m:%d %H:%M:%S")
    except (ValueError, TypeError):
        dt = None
    return dt, device


def detect_boxes(bgr):
    """Возвращает рамки (x, y, w, h) номеров и лиц. Каскады Хаара пропускают
    часть номеров, поэтому после запуска ОБЯЗАТЕЛЬНО смотрим контактные листы."""
    gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    boxes = []
    for name, kw in [("haarcascade_russian_plate_number.xml", dict(scaleFactor=1.05, minNeighbors=3, minSize=(30, 10))),
                     ("haarcascade_frontalface_default.xml", dict(scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)))]:
        det = cv2.CascadeClassifier(os.path.join(CASC, name))
        for (x, y, w, h) in det.detectMultiScale(gray, **kw):
            boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


ADDRESS_WORDS = ("КӨШЕ", "КОШЕ", "УЛИЦ", "УЛ.", "ПРОСПЕКТ", "ДАҢҒЫЛ", "ДАНГЫЛ", "МКР", "ШАҒЫН")

try:  # Apple Vision (только macOS): pip install pyobjc-framework-Vision
    import Vision
    from Foundation import NSURL
    HAVE_VISION = True
except ImportError:
    HAVE_VISION = False


def is_sensitive(text):
    """Размываем текст, если в нём >= 2 цифр (номер машины, телефон, номер дома)
    или слово-адрес. Надписи без цифр (CAMRY, GENTRA, вывески магазинов) не трогаем."""
    t = text.upper()
    return sum(ch.isdigit() for ch in t) >= 2 or any(w in t for w in ADDRESS_WORDS)


def _vision_pass(img, tmp_path):
    """Один проход Apple Vision по картинке img. Возвращает список (x, y, w, h)
    в долях img (начало координат сверху слева) для чувствительного текста."""
    img.save(tmp_path, quality=92)
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(tmp_path), None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(0)            # 0 = accurate
    req.setUsesLanguageCorrection_(False)
    req.setMinimumTextHeight_(0.0)         # по умолчанию 1/32 кадра -> мелкие номера на фоне пропускались
    try:
        req.setRecognitionLanguages_(["ru-RU", "en-US"])
    except Exception:
        pass
    handler.performRequests_error_([req], None)
    out = []
    for obs in (req.results() or []):
        cands = obs.topCandidates_(1)
        if not cands or not is_sensitive(str(cands[0].string())):
            continue
        bb = obs.boundingBox()             # начало координат СНИЗУ слева
        out.append((bb.origin.x, 1 - bb.origin.y - bb.size.height, bb.size.width, bb.size.height))
    return out


def ocr_boxes(full_rgb, out_w, out_h, tmp_path):
    """Ищет текст Apple Vision: 1) весь кадр, 2) 3x3 перекрывающихся увеличенных куска —
    так находятся маленькие номера машин на заднем плане и обрывки у края кадра.
    Возвращает рамки в координатах уменьшенного кадра out_w x out_h."""
    if not HAVE_VISION:
        return []
    W, H = full_rgb.size
    rects = [(0.0, 0.0, 1.0, 1.0)]
    n, ov = 3, 0.15
    step = 1.0 / n
    for i in range(n):
        for j in range(n):
            x0, y0 = max(0.0, i * step - ov / 2), max(0.0, j * step - ov / 2)
            x1, y1 = min(1.0, (i + 1) * step + ov / 2), min(1.0, (j + 1) * step + ov / 2)
            rects.append((x0, y0, x1, y1))
    boxes = []
    for (x0, y0, x1, y1) in rects:
        crop = full_rgb.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))
        for (fx, fy, fw, fh) in _vision_pass(crop, tmp_path):
            gx, gy = x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)
            gw, gh = fw * (x1 - x0), fh * (y1 - y0)
            boxes.append((int(gx * out_w), int(gy * out_h), int(gw * out_w) + 2, int(gh * out_h) + 2))
    return boxes


def blur(bgr, boxes, pad=0.35):
    H, W = bgr.shape[:2]
    for (x, y, w, h) in boxes:
        px, py = int(w * pad), int(h * pad)
        x0, y0 = max(x - px, 0), max(y - py, 0)
        x1, y1 = min(x + w + px, W), min(y + h + py, H)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = bgr[y0:y1, x0:x1]
        # пикселизация + размытие: восстановить символы невозможно
        small = cv2.resize(roi, (max(1, (x1 - x0) // 12), max(1, (y1 - y0) // 12)), interpolation=cv2.INTER_AREA)
        bgr[y0:y1, x0:x1] = cv2.GaussianBlur(cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST), (0, 0), 3)
    return bgr


def load_manual(path):
    """data/manual_blur.csv: file,x,y,w,h — доли от ширины/высоты (0..1)
    для уже обработанного фото; file = имя из data/test (например camry_007.jpg)."""
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out.setdefault(r["file"].strip(), []).append(tuple(float(r[k]) for k in "xywh"))
    return out


def contact_sheet(paths, out, cols=6, tile=300):
    """Сетка миниатюр с подписями и сеткой 10%, чтобы по ней задать ручные рамки."""
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 18)), "white")
    d = ImageDraw.Draw(sheet)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((tile, tile))
        g = ImageDraw.Draw(im)
        for k in range(1, 10):
            g.line([(im.width * k / 10, 0), (im.width * k / 10, im.height)], fill=(255, 255, 0), width=1)
            g.line([(0, im.height * k / 10), (im.width, im.height * k / 10)], fill=(255, 255, 0), width=1)
        x, y = (i % cols) * tile, (i // cols) * (tile + 18)
        sheet.paste(im, (x, y + 18))
        d.text((x + 3, y + 3), os.path.basename(p), fill="black")
    sheet.save(out, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "raw_test"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "test"))
    ap.add_argument("--max-per-car", type=int, default=8,
                    help="сколько разных кадров оставить с одной машины (остальное — почти дубли)")
    args = ap.parse_args()
    cfg = load_config()
    classes = cfg["classes"]
    manual = load_manual(os.path.join(ROOT, "data", "manual_blur.csv"))
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "docs", "test_check"), exist_ok=True)

    rows, excluded = [], []
    ood = cfg.get("ood_folder", "_other_brands")
    for c in classes + [ood]:
        # папка ood = марки, которых нет среди классов: метка "other", в macro-F1 не входят
        label, prefix = ("other", "other") if c == ood else (c, c)
        cdir = os.path.join(args.raw, c)
        if not os.path.isdir(cdir):
            if c != ood:
                print(f"[!] нет папки {cdir}")
            continue
        files = []
        for dp, _, fns in os.walk(cdir):
            files += [os.path.join(dp, f) for f in fns if f.lower().endswith(EXTS)]
        items = []
        for p in files:
            raw = open(p, "rb").read()
            img = Image.open(p)
            dt, device = exif_info(img)
            items.append((dt or datetime.fromtimestamp(os.path.getmtime(p)), p, img, device, dt is not None,
                          hashlib.sha256(raw).hexdigest()))
        items.sort(key=lambda t: t[0])

        os.makedirs(os.path.join(args.out, c), exist_ok=True)
        # 1) машина для каждого кадра: подпапка raw_test/<класс>/<машина>/
        #    ИЛИ новая машина после паузы > car_gap_seconds
        car, prev, by_car = 0, None, {}
        for it in items:
            dt, p = it[0], it[1]
            sub = os.path.relpath(os.path.dirname(p), os.path.join(args.raw, c))
            if sub == ".":
                if prev is None or (dt - prev).total_seconds() > cfg["test"]["car_gap_seconds"]:
                    car += 1
                car_id = f"{prefix}_car{car:02d}"
            else:
                car_id = f"{prefix}_{sub.replace(os.sep, '_')}"
            prev = dt
            by_car.setdefault(car_id, []).append(it)
        # 2) внутри машины убираем почти-дубли (pHash) и оставляем до max_per_car кадров,
        #    равномерно по времени съёмки (так сохраняются разные ракурсы)
        chosen = []
        for car_id, its in by_car.items():
            uniq, hashes = [], []
            for it in its:
                h = imagehash.phash(ImageOps.exif_transpose(it[2]).convert("RGB"))
                if all(h - h0 > cfg["dedup"]["hamming_within_train"] for h0 in hashes):
                    uniq.append(it); hashes.append(h)
                else:
                    excluded.append(dict(file=os.path.relpath(it[1], args.raw), car_id=car_id, reason="near_duplicate"))
            if len(uniq) > args.max_per_car:
                keep = set(np.linspace(0, len(uniq) - 1, args.max_per_car).round().astype(int).tolist())
                for j, it in enumerate(uniq):
                    if j not in keep:
                        excluded.append(dict(file=os.path.relpath(it[1], args.raw), car_id=car_id, reason="over_max_per_car"))
                uniq = [it for j, it in enumerate(uniq) if j in keep]
            chosen += [(car_id, it) for it in uniq]

        out_paths = []
        for i, (car_id, (dt, p, img, device, has_exif, sha)) in enumerate(chosen):

            full = ImageOps.exif_transpose(img).convert("RGB")
            im = full.copy()
            im.thumbnail((cfg["test"]["max_side"], cfg["test"]["max_side"]))
            bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
            name = f"{prefix}_{i + 1:03d}.jpg"
            H, W = bgr.shape[:2]
            boxes = detect_boxes(bgr)                                   # Хаар: лица и часть номеров
            boxes += ocr_boxes(full, W, H, os.path.join(args.out, "_ocr_tmp.jpg"))  # Vision: текст с цифрами
            boxes += [(int(x * W), int(y * H), int(w * W), int(h * H)) for (x, y, w, h) in manual.get(name, [])]
            bgr = blur(bgr, boxes)
            outp = os.path.join(args.out, c, name)
            Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(outp, quality=92)  # без exif=
            out_paths.append(outp)
            rows.append(dict(file=f"{c}/{name}", label=label, car_id=car_id, original_name=os.path.relpath(p, args.raw),
                             sha256_original=sha, datetime=dt.isoformat(), exif_found=has_exif,
                             device=device, n_blur_boxes=len(boxes)))
        if out_paths:
            contact_sheet(out_paths, os.path.join(ROOT, "docs", "test_check", f"{c}.jpg"))
        print(f"{c:14s} снято: {len(items):4d}  оставлено: {len(chosen):4d}  машин: {len(by_car)}")

    unsure = os.path.join(args.raw, "_unsure")
    if os.path.isdir(unsure):
        print(f"[i] в _unsure {len(os.listdir(unsure))} фото — в тест не вошли (см. правила разметки)")
    man = os.path.join(args.out, "test_manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "excluded.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "car_id", "reason"])
        w.writeheader(); w.writerows(excluded)
    print(f"Не вошли в тест (дубли / сверх лимита на машину): {len(excluded)} -> data/test/excluded.csv")
    n_main = sum(r["label"] != "other" for r in rows)
    print(f"Всего {n_main} фото {len(classes)} классов (+{len(rows) - n_main} чужих марок) -> {man}")
    if n_main < 200:
        print(f"[!] ВНИМАНИЕ: по заданию нужно минимум 200 фото в тесте, сейчас {n_main}")
    no_exif = sum(not r["exif_found"] for r in rows)
    if no_exif:
        print(f"[!] у {no_exif} фото нет EXIF-даты — скорее всего, прошли через мессенджер. Возьми оригиналы.")
    tmp = os.path.join(args.out, "_ocr_tmp.jpg")
    if os.path.exists(tmp):
        os.remove(tmp)
    print("Apple Vision OCR:", "включён" if HAVE_VISION else "НЕ найден (pip install pyobjc-framework-Vision)")
    print("Теперь открой docs/test_check/*.jpg и проверь, что ВСЕ номера и лица размыты.")


if __name__ == "__main__":
    main()
