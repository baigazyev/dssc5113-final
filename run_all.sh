#!/usr/bin/env bash
# Полное воспроизведение (после того как data/test уже в репозитории).
set -e
python scripts/download_train.py
python scripts/dedup_split.py
for m in scratch resnet18; do for s in 0 1 2; do python src/train.py --model $m --seed $s; done; done
for s in 0 1 2; do python src/train.py --model resnet18 --seed $s --aug none --tag noaug; done
for r in runs/*/; do python src/evaluate.py --run $(basename $r); done
python src/analysis.py
