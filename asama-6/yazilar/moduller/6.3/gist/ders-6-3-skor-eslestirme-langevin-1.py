"""Ders 0010 — Skor eşleme ve Langevin dinamiği.

Bölümler:
  1. Skor ve normalleştirme sabiti: ln p'nin gradyanı Z'den bağımsızdır.
  2. Langevin dinamiği: 1B Gauss'ta ayrık adımın durağan varyansı ve Monte Carlo.
  3. Hyvärinen skor eşlemesi: açık hedef = örtük hedef + sabit (1B ve 2B doğrusal skor).
  4. Dilimli skor eşlemesi: Hutchinson izi; Jacobian izinin maliyeti (d geri geçiş / 1 ileri geçiş).
  5. Gürültü giderici skor eşleme: DSM - ESM farkı sabit; en iyi s* = grad ln q.
  6. Tweedie formülü ve gürültü-skor eşitliği (Rademacher verisinde elle, karışımda kodla).
  7. 2B Gauss karışımı (1/5 ve 4/5): Langevin ve tavlanmış Langevin, analitik skorla.
  8. Çok gürültü düzeyli skor ağı (NCSN) DSM ile eğitimi; öğrenilen skor / analitik skor.
  9. Tavlanmış Langevin ile örnekleme (öğrenilen skorla) ve şekiller.
Yalnız CPU kullanır (GPU gerekmez); tohum sabittir. Çalıştırma:
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0010_skor_langevin.py > asama-6/kod/cikti/0010_cikti.txt
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, wasserstein_distance

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 0
rng = np.random.default_rng(TOHUM)
torch.manual_seed(TOHUM)
torch.set_num_threads(4)
np.set_printoptions(precision=6, suppress=True)


def baslik(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ====================================================================== 1. skor ve Z
baslik("1. Skor ve normalleştirme sabiti")
mu, s2 = 1.0, 4.0                      # p(x) ~ exp(-(x-1)^2 / 8)


def ln_p_normsuz(x, c=1.0):
    """c * exp(-(x-mu)^2/(2 s2)) : normalleştirilmemiş yoğunluğun logaritması."""
    return math.log(c) - (x - mu) ** 2 / (2 * s2)


x0, h = 3.0, 1e-5
for c in (1.0, 7.0, 1e-3):
    sayisal = (ln_p_normsuz(x0 + h, c) - ln_p_normsuz(x0 - h, c)) / (2 * h)
    print(f"c = {c:>6}: ln p~ = {ln_p_normsuz(x0, c): .6f}   skor (sayısal) = {sayisal: .6f}")
print(f"analitik skor -(x - mu)/s2 = {-(x0 - mu) / s2: .6f}")
