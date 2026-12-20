"""Общие функции: конфиг, сиды, метрики. Всё, что считает цифры отчёта, лежит здесь."""
import os
import random
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    with open(path or os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Фиксируем все генераторы случайности, чтобы запуск повторялся."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def confusion(y_true, y_pred, k):
    """Матрица ошибок k x k: строка = истинный класс, столбец = предсказанный."""
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def macro_f1(y_true, y_pred, k):
    """Macro-F1: считаем F1 для каждого класса отдельно и берём простое среднее.
    Класс, которого нет ни в разметке, ни в предсказаниях, пропускаем
    (так же делает sklearn с labels=присутствующие классы)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    present = denom > 0
    f1 = np.where(present, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1[present].mean())


def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(logits, y, T):
    p = softmax(logits, T)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def fit_temperature(logits, y):
    """Temperature scaling: один параметр T>0, минимизируем NLL на ВАЛИДАЦИИ.
    Перебор по сетке log T, затем уточнение золотым сечением."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    losses = [nll(logits, y, t) for t in grid]
    i = int(np.argmin(losses))
    lo, hi = np.log(grid[max(i - 1, 0)]), np.log(grid[min(i + 1, len(grid) - 1)])
    g = (np.sqrt(5) - 1) / 2
    for _ in range(60):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if nll(logits, y, np.exp(a)) < nll(logits, y, np.exp(b)):
            hi = b
        else:
            lo = a
    return float(np.exp((lo + hi) / 2))


def ece(probs, y, n_bins=15):
    """Expected Calibration Error: делим предсказания на корзины по уверенности,
    в каждой |точность - средняя уверенность|, взвешиваем долей примеров."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            bins.append((lo, hi, 0, np.nan, np.nan))
            continue
        acc, cf = correct[m].mean(), conf[m].mean()
        total += m.mean() * abs(acc - cf)
        bins.append((lo, hi, int(m.sum()), acc, cf))
    return float(total), bins
