"""Ders 0012 — DDIM: deterministik ve hızlı örnekleme.

Ders 0009'un eğitilmiş DDPM U-Net'i (EMA 0,999) yeniden eğitilmeden kullanılır; yalnız örnekleyici değişir.

Bölümler:
  1. Elle örnek: tek bir DDIM adımı (eta = 0; 0,5; 1), DDPM sonsalıyla ve ODE biçimiyle karşılaştırma.
  2. Makale denetimleri (CPU, float64): Lemma 1 (marjinaller), eta = 1 -> DDPM sonsalı,
     Lemma 1 momentleri + Monte Carlo, Teorem 1 ağırlıkları, ODE/Euler denklikleri,
     tek nokta ve Gauss verisinde DDIM hatası (adım sayısına göre).
  3. Ders 0009 modeli: DDIM örnekleyicisi, DDPM ile tek adım cebiri (ağ çıktısında).
  4. FID: eta ve sigma-şapka, S = 10/20/50/100, 3 tohum; S = 1000 başvurular; gerçek veri tabanı.
  5. Aynı x_T'den belirlenimcilik, adım sayısından bağımsız yüksek düzey içerik, süre.
  6. Doğrusal ve kare adım alt dizisi.
  7. DDIM tersine çevirme (kodlama) ve geri kurma hatası.
  8. Gizil gürültüde ara değerleme (doğrusal ve küresel).
  9. Şekiller.

Çalıştırma (GPU kuralı, asama-6/kaynaklar/ortak.md):
  python araclar/gpu_calistir.py asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0012_ddim.py > asama-6/kod/cikti/0012_cikti.txt
"""
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
T0 = time.time()
np.set_printoptions(precision=6, suppress=True)

# Ders 0009: model, takvim, sınıflandırıcı ve FID (yeniden yazılmadı)
spec = importlib.util.spec_from_file_location("d9", KOK / "0009_ddpm_unet.py")
d9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d9)

T = 1000
_beta, _alfa, _abar = d9.takvim(T)            # float64; indis 0 <-> t = 1
AB = np.concatenate([[1.0], _abar.numpy()])   # AB[t], t = 0..T; AB[0] = 1 (makale: alpha_0 := 1)


def baslik(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)
