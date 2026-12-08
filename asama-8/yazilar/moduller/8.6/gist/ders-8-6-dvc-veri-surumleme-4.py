"""Aşama 1: ham videolardan kare çıkar, videoya göre eğitim/doğrulama böl."""
import json
from pathlib import Path
import numpy as np
from ortak import param, doğrulamada_mi

p = param("hazirla")
cikti = Path("data/hazir")
cikti.mkdir(parents=True, exist_ok=True)
parcalar = {"egit": ([], []), "dogrulama": ([], [])}
videolar = {"egit": [], "dogrulama": []}
for yol in sorted(Path("data/ham").glob("video_*.npy")):
    kareler = np.load(yol)[:: p["kare_adim"]]            # her kare_adim karede bir kare
    sinif = int(yol.stem.split("_")[1]) % 3               # etiket: video numarası mod 3
    taraf = "dogrulama" if doğrulamada_mi(yol.stem, p["dogrulama_pay"]) else "egit"
    parcalar[taraf][0].append(kareler.reshape(len(kareler), -1))
    parcalar[taraf][1].append(np.full(len(kareler), sinif))
    videolar[taraf].append(yol.stem)
for taraf, (xs, ys) in parcalar.items():
    np.save(cikti / f"{taraf}_X.npy", np.concatenate(xs).astype(np.float32))
    np.save(cikti / f"{taraf}_y.npy", np.concatenate(ys).astype(np.int64))
(cikti / "bolme.json").write_text(json.dumps(videolar, indent=1, sort_keys=True), encoding="utf-8")
print(f"hazirla: egit {sum(map(len, parcalar['egit'][1]))} kare, dogrulama {sum(map(len, parcalar['dogrulama'][1]))} kare")
