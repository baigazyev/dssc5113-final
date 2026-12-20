"""Скачивает ОБУЧАЮЩИЕ картинки с Wikimedia Commons (только свободные лицензии).

Почему Commons: официальный API (не парсинг), у каждого файла есть автор
и лицензия — их пишем в data/web/sources.csv (требование «cite every source»).

Выход: data/web/<класс>/<id>.jpg и data/web/sources.csv
Запуск: python scripts/download_train.py
Если для какого-то класса скачалось мало (<80), см. README, раздел «Мало данных».
"""
import csv
import os
import random
import re
import sys
import time

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import ROOT, load_config  # noqa: E402

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "DSSC5113-student-project/1.0 (course project; contact via GitHub repo)"}
OK_LICENSES = ("cc0", "cc by", "cc-by", "public domain", "pd", "gfdl", "attribution")


def api(params):
    params = {**params, "format": "json", "formatversion": 2}
    for attempt in range(5):
        r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        if r.status_code == 200:
            return r.json()
        time.sleep(2 ** attempt)
    r.raise_for_status()


def subcats(cat):
    out, cont = [], {}
    while True:
        j = api({"action": "query", "list": "categorymembers", "cmtitle": f"Category:{cat}",
                 "cmtype": "subcat", "cmlimit": 500, **cont})
        out += [m["title"].split(":", 1)[1] for m in j.get("query", {}).get("categorymembers", [])]
        if "continue" not in j:
            return out
        cont = j["continue"]


def files_in(cat, width):
    cont = {}
    while True:
        j = api({"action": "query", "generator": "categorymembers", "gcmtitle": f"Category:{cat}",
                 "gcmtype": "file", "gcmlimit": 100, "prop": "imageinfo",
                 "iiprop": "url|extmetadata|mime|size", "iiurlwidth": width, **cont})
        for p in j.get("query", {}).get("pages", []):
            yield p
        if "continue" not in j:
            return
        cont = j["continue"]


def clean(html):
    return re.sub(r"<[^>]+>", "", html or "").strip()


def main():
    cfg = load_config()
    cc = cfg["commons"]
    skip = set(w.lower() for w in cc["skip_words"])
    out_dir = os.path.join(ROOT, "data", "web")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for c in cfg["classes"]:
        os.makedirs(os.path.join(out_dir, c), exist_ok=True)
        # обход категорий в ширину до глубины depth
        cats, frontier = [], list(cc["categories"][c])
        for _ in range(cc["depth"] + 1):
            cats += frontier
            nxt = []
            for k in frontier:
                if len(cats) + len(nxt) > cc.get("max_categories", 400):
                    break  # ограничиваем обход, чтобы скрипт не шёл полчаса
                nxt += [s for s in subcats(k) if s not in cats and s not in nxt]
            frontier = nxt
        # перемешиваем категории (фиксированный сид), чтобы не набрать 250 фото
        # одной-двух моделей, идущих первыми по алфавиту
        random.Random(0).shuffle(cats)
        seen, n = set(), 0
        for cat in cats:
            if n >= cc["max_per_class"]:
                break
            in_cat = 0
            for p in files_in(cat, cc["thumb_width"]):
                if n >= cc["max_per_class"] or in_cat >= cc["per_category_cap"]:
                    break
                title = p["title"]
                if title in seen or "imageinfo" not in p:
                    continue
                seen.add(title)
                tokens = set(re.split(r"[^a-zа-я0-9]+", title.lower()))
                if tokens & skip:
                    continue
                ii = p["imageinfo"][0]
                if ii.get("mime") not in ("image/jpeg", "image/png") or ii.get("width", 0) < 300:
                    continue
                meta = ii.get("extmetadata", {})
                lic = clean(meta.get("LicenseShortName", {}).get("value", ""))
                if not any(k in lic.lower() for k in OK_LICENSES):
                    continue
                url = ii.get("thumburl") or ii["url"]
                try:
                    r = requests.get(url, headers=HEADERS, timeout=30)
                    r.raise_for_status()
                except requests.RequestException as e:
                    print("  skip", title, e)
                    continue
                fn = f"{c}_{p['pageid']}.jpg"
                with open(os.path.join(out_dir, c, fn), "wb") as f:
                    f.write(r.content)
                n += 1
                in_cat += 1
                rows.append(dict(file=f"{c}/{fn}", label=c, source="Wikimedia Commons", title=title,
                                 page_url=ii.get("descriptionurl", ""), author=clean(meta.get("Artist", {}).get("value", ""))[:120],
                                 license=lic, category=cat, synthetic=False))
                time.sleep(0.1)  # вежливо к серверу
        print(f"{c:10s} скачано {n} (категорий просмотрено: {len(cats)})")
    with open(os.path.join(out_dir, "sources.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Источники ->", os.path.join(out_dir, "sources.csv"))
    print("ВАЖНО: открой docs/web_check/*.jpg после dedup_split.py и удали явный мусор (салон, игрушки).")


if __name__ == "__main__":
    main()
