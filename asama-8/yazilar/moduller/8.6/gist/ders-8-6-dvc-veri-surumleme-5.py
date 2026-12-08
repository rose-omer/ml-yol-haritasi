"""Aşama 2: softmax regresyonunu eğit; ağırlık ve kayıp eğrisini yaz."""
from pathlib import Path
import numpy as np
from ortak import param, egit_softmax

p = param("egit")
X = np.load("data/hazir/egit_X.npy")
y = np.load("data/hazir/egit_y.npy")
W, b, kayip = egit_softmax(X, y, 3, p["lr"], p["epoch"], p["l2"])
Path("model").mkdir(exist_ok=True)
Path("plots").mkdir(exist_ok=True)
np.save("model/agirlik.npy", np.vstack([W, b[None, :]]).astype(np.float32))
with open("plots/kayip.csv", "w", encoding="utf-8", newline="\n") as f:
    f.write("epoch,kayip\n")
    f.writelines(f"{i},{k:.6f}\n" for i, k in enumerate(kayip))
print(f"egit: lr={p['lr']} epoch={p['epoch']} son kayip {kayip[-1]:.4f}")
