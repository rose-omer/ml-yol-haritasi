"""Ders 0004: çok başlı dikkat ve maskeleme.

MultiHeadAttention sınıfı (sıfırdan), nedensel, dolgu ve belge sınırı maskeleri,
sızıntı testi, NaN sorunu ve nn.MultiheadAttention ile sayısal karşılaştırma.
Yalnız CPU; float64; tohum sabit. Çalıştırma:
  asama-7/.venv-gpu/Scripts/python.exe asama-7/kod/0004_cok_basli_dikkat.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
EPS = 1e-12  # float64 karşılaştırma eşiği


def baslik(s):
    print(f"\n=== {s} ===")


def maxfark(a, b):
    return (a - b).abs().max().item()
