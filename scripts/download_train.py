"""Скачивает ОБУЧАЮЩИЕ картинки с Wikimedia Commons (только свободные лицензии).

Почему Commons: официальный API (не парсинг), у каждого файла есть автор
и лицензия — их пишем в data/web/sources.csv (требование «cite every source»).

Вежливость к серверу (иначе 429 Too Many Requests):
  - User-Agent с контактом (правило Wikimedia),
  - пауза между запросами, повтор с ожиданием при 429/5xx (учитываем Retry-After),
  - ДОКАЧКА: уже скачанные файлы пропускаются, sources.csv дописывается по ходу,
    поэтому скрипт можно перезапускать после обрыва.

Выход: data/web/<класс>/<id>.jpg и data/web/sources.csv
Запуск: python scripts/download_train.py [--max-per-class 150]
"""
import argparse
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
HEADERS = {"User-Agent": "DSSC5113-student-project/1.1 (https://github.com/baigazyev/dssc5113-final; course project)"}
OK_LICENSES = ("cc0", "cc by", "cc-by", "public domain", "pd", "gfdl", "attribution")
FIELDS = ["file", "label", "source", "title", "page_url", "author", "license", "category", "synthetic"]
SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def get(url, params=None, tries=8):
    """GET с повтором: при 429/5xx ждём Retry-After или экспоненциально растущую паузу."""
    for attempt in range(tries):
        try:
            r = SESSION.get(url, params=params, timeout=30)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            wait = r.headers.get("Retry-After")
            wait = float(wait) if wait and wait.isdigit() else min(60, 3 * 2 ** attempt)
            print(f"  [{r.status_code}] жду {wait:.0f} c …", flush=True)
            time.sleep(wait)
            continue
        r.raise_for_status()
    raise RuntimeError(f"не удалось получить {url} после {tries} попыток")


def api(params):
    params = {**params, "format": "json", "formatversion": 2, "maxlag": 5}
    time.sleep(0.3)
    return get(API, params).json()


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
                 "gcmtype": "file", "gcmlimit": 50, "prop": "imageinfo",
                 "iiprop": "url|extmetadata|mime|size", "iiurlwidth": width, **cont})
        for p in j.get("query", {}).get("pages", []):
            yield p
        if "continue" not in j:
            return
        cont = j["continue"]


def clean(html):
    return re.sub(r"<[^>]+>", "", html or "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--only", default=None, help="скачать только эти классы, через запятую")
    ap.add_argument("--profile", default="commons", help="commons (основной) или commons_local (эксперимент local)")
    args = ap.parse_args()
    cfg = load_config()
    cc = {**cfg["commons"], **cfg[args.profile]}
    max_n = args.max_per_class or cc["max_per_class"]
    skip = set(w.lower() for w in cc["skip_words"])
    out_dir = os.path.join(ROOT, "data", cc.get("out_dir", "web"))
    os.makedirs(out_dir, exist_ok=True)
    src_path = os.path.join(out_dir, "sources.csv")

    # докачка: читаем то, что уже скачано
    done = {}
    if os.path.exists(src_path):
        with open(src_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if os.path.exists(os.path.join(out_dir, r["file"])):
                    done[r["file"]] = r
    new_file = not os.path.exists(src_path) or not done
    fsrc = open(src_path, "w" if new_file else "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fsrc, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    classes = args.only.split(",") if args.only else cfg["classes"]
    for c in classes:
        os.makedirs(os.path.join(out_dir, c), exist_ok=True)
        n = sum(1 for k in done if k.startswith(c + "/"))
        if n >= max_n:
            print(f"{c:10s} уже есть {n}, пропускаю")
            continue
        cats, frontier = [], list(cc["categories"][c])
        for _ in range(cc["depth"] + 1):
            cats += frontier
            nxt = []
            for k in frontier:
                if len(cats) + len(nxt) > cc.get("max_categories", 400):
                    break
                nxt += [s for s in subcats(k) if s not in cats and s not in nxt]
            frontier = nxt
        random.Random(0).shuffle(cats)
        print(f"{c:10s} категорий: {len(cats)}, начинаю с {n}", flush=True)
        seen = set()
        for cat in cats:
            if n >= max_n:
                break
            in_cat = 0
            for p in files_in(cat, cc["thumb_width"]):
                if n >= max_n or in_cat >= cc["per_category_cap"]:
                    break
                title = p["title"]
                if title in seen or "imageinfo" not in p:
                    continue
                seen.add(title)
                fn = f"{c}_{p['pageid']}.jpg"
                rel = f"{c}/{fn}"
                if rel in done:
                    continue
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
                try:
                    r = get(ii.get("thumburl") or ii["url"])
                except Exception as e:
                    print("  skip", title, e)
                    continue
                with open(os.path.join(out_dir, rel), "wb") as f:
                    f.write(r.content)
                row = dict(file=rel, label=c, source=f"Wikimedia Commons ({args.profile})", title=title,
                           page_url=ii.get("descriptionurl", ""),
                           author=clean(meta.get("Artist", {}).get("value", ""))[:120],
                           license=lic, category=cat, synthetic=False)
                writer.writerow(row); fsrc.flush()
                done[rel] = row
                n += 1
                in_cat += 1
                time.sleep(0.5)  # вежливо к серверу
                if n % 25 == 0:
                    print(f"  {c}: {n}", flush=True)
        print(f"{c:10s} скачано {n}", flush=True)
    fsrc.close()
    print("Источники ->", src_path)


if __name__ == "__main__":
    main()
