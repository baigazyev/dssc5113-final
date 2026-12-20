"""ВСЕ цифры и графики отчёта. Читает только predictions/*.csv (GPU не нужен).

Запуск:  python src/analysis.py               # таблицы, CI, калибровка, отказы, список ошибок
         python src/analysis.py --gallery     # галерея ошибок после того, как ты заполнил cause
Выход:   results/summary.md, results/summary.json, results/*.png, results/failures/
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, confusion, ece, fit_temperature, load_config, macro_f1, softmax  # noqa: E402

RES = os.path.join(ROOT, "results")
PRED = os.path.join(ROOT, "predictions")


def load_pred(run, split, classes):
    with open(os.path.join(PRED, f"{run}_{split}.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    idx = {c: i for i, c in enumerate(classes)}
    y = np.array([idx.get(r["label"], -1) for r in rows])  # -1 = чужая марка (ood)
    logits = np.array([[float(r[f"logit_{c}"]) for c in classes] for r in rows])
    return [r["file"] for r in rows], y, logits


def runs_of(tag, model):
    pat = os.path.join(PRED, f"{tag}_{model}_s*_test.csv")
    out = []
    for p in sorted(glob.glob(pat)):
        m = re.search(rf"{tag}_{model}_s(\d+)_test\.csv$", p)
        if m and os.path.exists(p.replace("_test.csv", "_val.csv")):
            out.append(f"{tag}_{model}_s{m.group(1)}")
    return out


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def mean_f1(preds, y, idx, k):
    """Среднее по сидам macro-F1 на подвыборке idx (одни и те же фото для всех сидов)."""
    return np.mean([macro_f1(y[idx], p[idx], k) for p in preds])


def paired_bootstrap(pa, pb, y, k, B, rng, groups=None):
    """Парный бутстрэп: в каждой итерации ОДНА И ТА ЖЕ выборка фото с возвращением
    для обеих моделей, считаем разницу средних macro-F1. Если groups задан —
    выбираем с возвращением целые машины (все их фото вместе)."""
    n = len(y)
    diffs = np.empty(B)
    if groups is not None:
        uniq = np.unique(groups)
        members = {g: np.where(groups == g)[0] for g in uniq}
    for b in range(B):
        if groups is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))])
        diffs[b] = mean_f1(pa, y, idx, k) - mean_f1(pb, y, idx, k)
    return diffs


def domain_drop(pv, yv, pt, yt, k, B, rng):
    """Падение = macro-F1(val) - macro-F1(phone). val и phone ресэмплируются НЕЗАВИСИМО."""
    d = np.empty(B)
    for b in range(B):
        iv = rng.integers(0, len(yv), len(yv))
        it = rng.integers(0, len(yt), len(yt))
        d[b] = mean_f1(pv, yv, iv, k) - mean_f1(pt, yt, it, k)
    return d


def reliability_plot(ax, probs, y, n_bins, title):
    e, bins = ece(probs, y, n_bins)
    centers = [(lo + hi) / 2 for lo, hi, *_ in bins]
    accs = [b[3] if b[2] else 0 for b in bins]
    ax.bar(centers, accs, width=1 / n_bins, edgecolor="#333", color="#4C78A8", alpha=0.85, label="точность в корзине")
    ax.plot([0, 1], [0, 1], "--", color="#E45756", label="идеальная калибровка")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("уверенность"); ax.set_ylabel("точность")
    ax.set_title(f"{title}\nECE = {e:.3f}", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")


def selective_curve(probs, y):
    """Сортируем по уверенности по убыванию; покрытие = доля принятых, точность среди принятых."""
    conf = probs.max(1)
    order = np.argsort(-conf)
    correct = (probs.argmax(1) == y)[order]
    cov = np.arange(1, len(y) + 1) / len(y)
    acc = np.cumsum(correct) / np.arange(1, len(y) + 1)
    return cov, acc, conf[order]


def pick_threshold(probs, y, target):
    """Порог на VAL: самый низкий порог уверенности (= макс. покрытие),
    при котором точность среди принятых >= target."""
    cov, acc, conf_sorted = selective_curve(probs, y)
    ok = np.where(acc >= target)[0]
    if len(ok) == 0:
        print(f"[!] на val точность {target} недостижима ни при каком пороге — снизь target_selective_acc в config.yaml")
        return 1.0
    i = ok.max()
    return float(conf_sorted[i])


def apply_threshold(probs, y, t):
    keep = probs.max(1) >= t
    cov = keep.mean()
    acc = (probs.argmax(1) == y)[keep].mean() if keep.any() else float("nan")
    return float(cov), float(acc)


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", action="store_true")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    cfg = load_config()
    classes = cfg["classes"]
    k = len(classes)
    A = cfg["analysis"]
    os.makedirs(RES, exist_ok=True)
    if args.gallery:
        return gallery()

    rng = np.random.default_rng(12345)
    R = {}
    md = ["# Результаты (сгенерировано src/analysis.py из predictions/)\n"]

    # ---------- 1. Таблица по сидам
    data = {}
    for model in ["scratch", "resnet18"]:
        runs = runs_of(args.tag, model)
        if not runs:
            sys.exit(f"нет предсказаний для {args.tag}_{model}_s*")
        d = dict(runs=runs, val=[], test=[])
        for r in runs:
            fv, yv, lv = load_pred(r, "val", classes)
            ft, yt, lt = load_pred(r, "test", classes)
            d["val"].append(lv); d["test"].append(lt)
        d.update(yv=yv, yt=yt, files_t=ft, files_v=fv)
        d["f1_val"] = [macro_f1(yv, l.argmax(1), k) for l in d["val"]]
        d["f1_test"] = [macro_f1(yt, l.argmax(1), k) for l in d["test"]]
        data[model] = d
    yv, yt = data["resnet18"]["yv"], data["resnet18"]["yt"]
    assert all((data[m]["yt"] == yt).all() for m in data), "тестовые фото у моделей разные!"

    md.append(f"Val (веб): {len(yv)} фото, Phone test: {len(yt)} фото, классов: {k}\n")
    md.append("## 1. Macro-F1 по сидам\n\n| Модель | Сиды | Val macro-F1 | Phone macro-F1 |\n|---|---|---|---|")
    for m, d in data.items():
        md.append(f"| {m} | {len(d['runs'])} | {fmt(np.mean(d['f1_val']), np.std(d['f1_val'], ddof=1) if len(d['runs']) > 1 else 0)} "
                  f"| {fmt(np.mean(d['f1_test']), np.std(d['f1_test'], ddof=1) if len(d['runs']) > 1 else 0)} |")
        R[m] = dict(runs=d["runs"], f1_val=d["f1_val"], f1_test=d["f1_test"])
    md.append("\n(± — стандартное отклонение по сидам, ddof=1)\n")

    # ---------- 2. Основное сравнение: парный бутстрэп
    B = A["bootstrap_iters"]
    pa = [l.argmax(1) for l in data["resnet18"]["test"]]
    pb = [l.argmax(1) for l in data["scratch"]["test"]]
    diff = mean_f1(pa, yt, np.arange(len(yt)), k) - mean_f1(pb, yt, np.arange(len(yt)), k)
    boots = paired_bootstrap(pa, pb, yt, k, B, rng)
    lo, hi = ci(boots)
    man = {}
    mp = os.path.join(ROOT, "data", "test", "test_manifest.csv")
    with open(mp, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            man["test/" + r["file"]] = r
    groups = np.array([man.get(f, {}).get("car_id", f) for f in data["resnet18"]["files_t"]])
    gboots = paired_bootstrap(pa, pb, yt, k, B, rng, groups=groups)
    glo, ghi = ci(gboots)
    R["main_comparison"] = dict(diff=diff, ci95=[lo, hi], ci95_by_car=[glo, ghi], p_le_0=float((boots <= 0).mean()), B=B)
    md.append("## 2. Основное сравнение: ResNet-18 (fine-tuned) − CNN с нуля, phone test\n")
    md.append(f"- Разница macro-F1 (среднее по сидам): **{diff:+.3f}**")
    md.append(f"- 95% CI, парный бутстрэп по фото (B={B}): **[{lo:+.3f}, {hi:+.3f}]**")
    md.append(f"- 95% CI, бутстрэп по машинам ({len(np.unique(groups))} машин): [{glo:+.3f}, {ghi:+.3f}] — проверка устойчивости, т.к. фото одной машины коррелированы")
    md.append(f"- Доля бутстрэп-итераций с разницей ≤ 0: {(boots <= 0).mean():.4f}\n")

    # ---------- 3. Доменное падение
    md.append("## 3. Доменное падение: macro-F1(val) − macro-F1(phone)\n\n| Модель | Падение | 95% CI |\n|---|---|---|")
    for m, d in data.items():
        pv = [l.argmax(1) for l in d["val"]]
        pt = [l.argmax(1) for l in d["test"]]
        point = mean_f1(pv, yv, np.arange(len(yv)), k) - mean_f1(pt, yt, np.arange(len(yt)), k)
        dd = domain_drop(pv, yv, pt, yt, k, B, rng)
        R[m]["domain_drop"] = dict(point=point, ci95=list(ci(dd)))
        md.append(f"| {m} | {point:+.3f} | [{ci(dd)[0]:+.3f}, {ci(dd)[1]:+.3f}] |")
    md.append("\nval и phone ресэмплируются независимо в каждой итерации, CI = перцентили 2.5/97.5.\n")

    # ---------- 4. Калибровка (ResNet-18, каждый сид)
    md.append("## 4. Калибровка ResNet-18 (T подобрана на val)\n\n| Сид | T | ECE val до | ECE val после | ECE phone до | ECE phone после |\n|---|---|---|---|---|---|")
    cal = []
    for r, lv, lt in zip(data["resnet18"]["runs"], data["resnet18"]["val"], data["resnet18"]["test"]):
        T = fit_temperature(lv, yv)
        row = dict(run=r, T=T,
                   ece_val_before=ece(softmax(lv), yv, A["ece_bins"])[0], ece_val_after=ece(softmax(lv, T), yv, A["ece_bins"])[0],
                   ece_test_before=ece(softmax(lt), yt, A["ece_bins"])[0], ece_test_after=ece(softmax(lt, T), yt, A["ece_bins"])[0])
        cal.append(row)
        md.append(f"| {r} | {T:.3f} | {row['ece_val_before']:.3f} | {row['ece_val_after']:.3f} | {row['ece_test_before']:.3f} | {row['ece_test_after']:.3f} |")
    R["calibration"] = cal
    md.append(f"\nECE: {A['ece_bins']} равных корзин по уверенности.\n")

    # основной прогон = сид с медианным val macro-F1 (не лучший — чтобы не выбирать удачный)
    f1v = data["resnet18"]["f1_val"]
    mi = int(np.argsort(f1v)[len(f1v) // 2])
    main_run = data["resnet18"]["runs"][mi]
    T = cal[mi]["T"]
    lv, lt = data["resnet18"]["val"][mi], data["resnet18"]["test"][mi]
    R["main_run"] = main_run
    md.append(f"Основной прогон для графиков и ошибок: **{main_run}** (медианный val macro-F1), T = {T:.3f}\n")

    fig, axs = plt.subplots(2, 2, figsize=(9, 8.5))
    reliability_plot(axs[0, 0], softmax(lv), yv, A["ece_bins"], "Val, до temperature scaling")
    reliability_plot(axs[0, 1], softmax(lv, T), yv, A["ece_bins"], f"Val, после (T={T:.2f})")
    reliability_plot(axs[1, 0], softmax(lt), yt, A["ece_bins"], "Phone test, до")
    reliability_plot(axs[1, 1], softmax(lt, T), yt, A["ece_bins"], f"Phone test, после (T={T:.2f})")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "reliability.png"), dpi=150); plt.close(fig)

    # ---------- 5. Selective prediction
    pv_cal, pt_cal = softmax(lv, T), softmax(lt, T)
    t = pick_threshold(pv_cal, yv, A["target_selective_acc"])
    cv_, av_ = apply_threshold(pv_cal, yv, t)
    ct_, at_ = apply_threshold(pt_cal, yt, t)
    R["selective"] = dict(threshold=t, target_val_acc=A["target_selective_acc"], val_coverage=cv_, val_acc=av_,
                          test_coverage=ct_, test_acc=at_, test_acc_full=float((pt_cal.argmax(1) == yt).mean()))
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for probs, yy, name, col in [(pv_cal, yv, "Val (веб)", "#4C78A8"), (pt_cal, yt, "Phone test", "#E45756")]:
        cov, acc, _ = selective_curve(probs, yy)
        ax.plot(cov, acc, color=col, label=name)
    ax.scatter([cv_, ct_], [av_, at_], color="black", zorder=5)
    ax.axhline(A["target_selective_acc"], ls=":", color="gray")
    ax.set_xlabel("покрытие (доля, на которую модель отвечает)"); ax.set_ylabel("точность среди отвеченных")
    ax.set_title(f"Selective prediction, порог уверенности t={t:.2f} (выбран на val)")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(RES, "coverage_accuracy.png"), dpi=150); plt.close(fig)
    md.append("## 5. Selective prediction (калиброванная уверенность)\n")
    md.append(f"- Правило: на val берём минимальный порог, при котором точность среди принятых ≥ {A['target_selective_acc']:.2f} → **t = {t:.3f}**")
    md.append(f"- Val: покрытие {cv_:.3f}, точность {av_:.3f}")
    md.append(f"- Phone: покрытие {ct_:.3f}, точность {at_:.3f} (без отказов: {R['selective']['test_acc_full']:.3f})\n")

    # ---------- 5b. Чужие марки (ood): отказывается ли модель?
    if os.path.exists(os.path.join(PRED, f"{main_run}_ood.csv")):
        from sklearn.metrics import roc_auc_score
        _, _, lo_ = load_pred(main_run, "ood", classes)
        po_cal = softmax(lo_, T)
        conf_in, conf_out = pt_cal.max(1), po_cal.max(1)
        rej = float((conf_out < t).mean())
        auroc = float(roc_auc_score(np.r_[np.ones(len(conf_in)), np.zeros(len(conf_out))], np.r_[conf_in, conf_out]))
        R["ood"] = dict(n=len(conf_out), rejected_at_t=rej, mean_conf_known=float(conf_in.mean()),
                        mean_conf_ood=float(conf_out.mean()), auroc_known_vs_ood=auroc,
                        predicted_as={classes[i]: int((po_cal.argmax(1) == i).sum()) for i in range(k)})
        fig, ax = plt.subplots(figsize=(6, 3.8))
        bins = np.linspace(0, 1, 21)
        ax.hist(conf_in, bins=bins, alpha=0.6, density=True, label=f"5 известных марок (n={len(conf_in)})", color="#4C78A8")
        ax.hist(conf_out, bins=bins, alpha=0.6, density=True, label=f"чужие марки (n={len(conf_out)})", color="#E45756")
        ax.axvline(t, color="black", ls="--", label=f"порог t={t:.2f}")
        ax.set_xlabel("калиброванная уверенность"); ax.set_ylabel("плотность"); ax.legend(fontsize=8)
        ax.set_title("Phone test: уверенность на известных и чужих марках")
        fig.tight_layout(); fig.savefig(os.path.join(RES, "ood_confidence.png"), dpi=150); plt.close(fig)
        md.append("### 5b. Чужие марки (BMW, Mazda, Daewoo… — модель их не видела)\n")
        md.append(f"- Фото: {len(conf_out)}; отклонено порогом t: **{rej:.3f}**")
        md.append(f"- Средняя уверенность: известные {conf_in.mean():.3f}, чужие {conf_out.mean():.3f}; AUROC разделения {auroc:.3f}")
        md.append(f"- Куда модель относит чужие марки: {R['ood']['predicted_as']}\n")

    # ---------- 6. По классам и по условиям
    yp = lt.argmax(1)
    cm = confusion(yt, yp, k)
    md.append("## 6. Phone test по классам (основной прогон)\n\n| Класс | n | Recall | Precision | F1 | Чаще всего путает с |\n|---|---|---|---|---|---|")
    for i, c in enumerate(classes):
        tp = cm[i, i]; rec = tp / max(cm[i].sum(), 1); pre = tp / max(cm[:, i].sum(), 1)
        f1 = 2 * pre * rec / max(pre + rec, 1e-9)
        off = cm[i].copy(); off[i] = 0
        conf_with = f"{classes[off.argmax()]} ({off.max()})" if off.max() else "—"
        md.append(f"| {c} | {cm[i].sum()} | {rec:.2f} | {pre:.2f} | {f1:.2f} | {conf_with} |")
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(k):
        for j in range(k):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(k), classes, rotation=45); ax.set_yticks(range(k), classes)
    ax.set_xlabel("предсказано"); ax.set_ylabel("истина"); ax.set_title(f"Phone test, {main_run}")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "confusion_test.png"), dpi=150); plt.close(fig)

    # день/ночь по времени съёмки из EXIF (день = 9:00–16:59 — грубое правило для декабря)
    cond = []
    for f in data["resnet18"]["files_t"]:
        dt = man.get(f, {}).get("datetime", "")
        try:
            h = datetime.fromisoformat(dt).hour
            cond.append("day" if 9 <= h < 17 else "night")
        except ValueError:
            cond.append("unknown")
    cond = np.array(cond)
    md.append("\n### По освещению (час съёмки из EXIF)\n\n| Условие | n | Accuracy | Macro-F1 |\n|---|---|---|---|")
    R["by_light"] = {}
    for c in ["day", "night", "unknown"]:
        m = cond == c
        if m.sum():
            a = float((yp[m] == yt[m]).mean()); f = macro_f1(yt[m], yp[m], k)
            R["by_light"][c] = dict(n=int(m.sum()), acc=a, macro_f1=f)
            md.append(f"| {c} | {m.sum()} | {a:.3f} | {f:.3f} |")

    # ---------- 7. Доп. эксперименты (другие теги, например noaug)
    others = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(PRED, "*_test.csv"))} - {args.tag})
    if others:
        md.append("\n## 7. Дополнительные эксперименты\n\n| Тег | Модель | Сиды | Val macro-F1 | Phone macro-F1 |\n|---|---|---|---|---|")
        for tg in others:
            for model in ["scratch", "resnet18"]:
                rs = runs_of(tg, model)
                if not rs:
                    continue
                fv = [macro_f1(*(lambda a: (a[1], a[2].argmax(1)))(load_pred(r, "val", classes)), k) for r in rs]
                ft = [macro_f1(*(lambda a: (a[1], a[2].argmax(1)))(load_pred(r, "test", classes)), k) for r in rs]
                md.append(f"| {tg} | {model} | {len(rs)} | {np.mean(fv):.3f} | {np.mean(ft):.3f} |")
                R.setdefault("extra", {})[f"{tg}_{model}"] = dict(f1_val=fv, f1_test=ft)

    # ---------- 8. Ошибки -> results/failures/
    fdir = os.path.join(RES, "failures")
    os.makedirs(os.path.join(fdir, "img"), exist_ok=True)
    fpath = os.path.join(fdir, "failures.csv")
    old = {}
    if os.path.exists(fpath):  # не затираем уже проставленные причины
        with open(fpath, encoding="utf-8") as f:
            old = {r["file"]: r.get("cause", "") for r in csv.DictReader(f)}
    errs = []
    for i, f in enumerate(data["resnet18"]["files_t"]):
        if yp[i] != yt[i]:
            errs.append(dict(file=f, true=classes[yt[i]], pred=classes[yp[i]], conf=round(float(pt_cal[i].max()), 3),
                             light=cond[i], car_id=man.get(f, {}).get("car_id", ""), cause=old.get(f, "")))
            shutil.copy(os.path.join(ROOT, "data", f), os.path.join(fdir, "img", os.path.basename(f)))
    with open(fpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "true", "pred", "conf", "light", "car_id", "cause"])
        w.writeheader(); w.writerows(errs)
    md.append(f"\n## 8. Ошибки\n\n{len(errs)} ошибок основного прогона на phone test → results/failures/failures.csv. "
              "Колонку cause заполняешь вручную: light / angle / background / lookalike / label_error / occlusion / other, "
              "затем `python src/analysis.py --gallery`.\n")

    open(os.path.join(RES, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    print("\n".join(md))


def gallery():
    rows = list(csv.DictReader(open(os.path.join(RES, "failures", "failures.csv"), encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["cause"].strip() or "unlabeled"].append(r)
    causes = sorted(by, key=lambda c: -len(by[c]))
    cols, tile = 6, 220
    total_rows = sum((len(by[c]) + cols - 1) // cols for c in causes)
    ratios = []
    for c in causes:
        ratios += [0.25] + [1] * ((len(by[c]) + cols - 1) // cols)
    fig = plt.figure(figsize=(cols * 2.2, total_rows * 2.0 + len(causes) * 0.5))
    gs = fig.add_gridspec(len(ratios), cols, height_ratios=ratios)
    r0 = 0
    for c in causes:
        ax = fig.add_subplot(gs[r0, :]); ax.axis("off")
        ax.text(0, 0.3, f"{c}  ({len(by[c])})", fontsize=13, weight="bold"); r0 += 1
        for i, r in enumerate(by[c]):
            ax = fig.add_subplot(gs[r0 + i // cols, i % cols])
            im = Image.open(os.path.join(ROOT, "data", r["file"])).convert("RGB"); im.thumbnail((tile, tile))
            ax.imshow(im); ax.axis("off")
            ax.set_title(f"{r['true']}→{r['pred']} ({float(r['conf']):.2f})", fontsize=8)
        r0 += (len(by[c]) + cols - 1) // cols
    fig.tight_layout(); fig.savefig(os.path.join(RES, "failure_gallery.jpg"), dpi=110); plt.close(fig)
    print("Галерея -> results/failure_gallery.jpg;", {c: len(by[c]) for c in causes})


if __name__ == "__main__":
    main()
