"""Ders 0033 — Mekanistik yorumlanabilirliğe giriş.

Çalıştırma (depo kökünden, GPU kilidi ve bellek kapısıyla):
    python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 asama-7/kod/0033_mekanistik_yorumlanabilirlik.py > asama-7/kod/cikti/0033_cikti.txt
Model 1: GPT-2 small (124 M), TransformerLens 4 (TransformerBridge + uyumluluk kipi). Bölüm 1-7.
Model 2: Ders 0008'in GPT'si (asama-7/kod/cikti/0008_gpt.pt, 11 M), artık akışında SAE. Bölüm 9.
Bölüm 8: Süperpozisyon oyuncağı. Tohum sabit (33). Tepe GPU belleği 6 GB altında.
"""
import platform
import sys
import time
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
VERI = KOD.parent / "veri" / "tinyshakespeare.txt"
sys.path.insert(0, str(KOD))
SEED = 33
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def kontrol(ad, kosul, ayrinti=""):
    """Doğrulama satırı yazar; koşul tutmazsa betiği durdurur."""
    print(f"  [{'TAMAM' if kosul else 'HATA'}] {ad}{(' — ' + ayrinti) if ayrinti else ''}")
    if not kosul:
        sys.exit(1)


def baslik(metin):
    print(f"\n=== {metin} ===")


def uretec(tohum):
    return torch.Generator().manual_seed(tohum)
