"""Aşama 3: doğrulama kümesinde kayıp ve doğruluk; metrics.json."""
import json
import numpy as np
from ortak import degerlendir

A = np.load("model/agirlik.npy")
W, b = A[:-1], A[-1]
kayip, dogruluk = degerlendir(W, b, np.load("data/hazir/dogrulama_X.npy"), np.load("data/hazir/dogrulama_y.npy"))
tkayip, tdog = degerlendir(W, b, np.load("data/hazir/egit_X.npy"), np.load("data/hazir/egit_y.npy"))
with open("metrics.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump({"dogrulama_dogruluk": round(dogruluk, 4), "dogrulama_kayip": round(kayip, 4),
               "egit_dogruluk": round(tdog, 4)}, f, indent=2)
print(f"degerlendir: dogrulama dogruluk {dogruluk:.4f}")
