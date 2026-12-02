# Ders 30: tohum sabitleme, çalışma klasörü, yapılandırma kaydı, çok tohumlu rapor
# PyTorch yüklü değilse ilgili satırlar atlanır; bu dosya yalnız NumPy ile de çalışır.
import argparse
import dataclasses
import importlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time

import numpy as np


def tohum_sabitle(tohum, deterministik=False):
    """Bütün rastgelelik kaynaklarını tek tohumdan kur. Torch varsa onu da kur."""
    os.environ["PYTHONHASHSEED"] = str(tohum)        # yalnız alt süreçlere etkir; bu süreç zaten başladı
    random.seed(tohum)                               # Python rastgele sayıları
    np.random.seed(tohum)                            # NumPy global üreteci
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                                  # torch yok: burada biter
    torch.manual_seed(tohum)                         # CPU ve CUDA üreteçleri
    torch.cuda.manual_seed_all(tohum)                # çok GPU için açık çağrı (zararsız)
    if deterministik:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")   # CUDA başlamadan önce kurulmalı
        torch.backends.cudnn.benchmark = False       # algoritma seçimi sabit
        torch.backends.cudnn.deterministic = True    # cuDNN evrişimleri deterministik
        torch.use_deterministic_algorithms(True, warn_only=True)   # deterministiği olmayan işlem uyarı verir
    return torch


def isci_tohumu(isci_no):
    """DataLoader worker_init_fn: her işçinin NumPy ve random tohumunu torch'un işçi tohumundan türet."""
    torch = importlib.import_module("torch")
    tohum = torch.initial_seed() % 2 ** 32           # NumPy tohumu 32 bite sığmalı
    np.random.seed(tohum)
    random.seed(tohum)


@dataclasses.dataclass
class Yapilandirma:
    ad: str = "deneme"
    tohum: int = 0
    lr: float = 1e-3
    batch: int = 64
    epoch: int = 10


def komut_satiri(argv=None):
    p = argparse.ArgumentParser()
    for alan in dataclasses.fields(Yapilandirma):
        p.add_argument("--" + alan.name, type=alan.type, default=alan.default)
    return Yapilandirma(**vars(p.parse_args(argv)))


def git_bilgisi():
    def calistir(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": calistir("rev-parse", "HEAD"), "kirli": bool(calistir("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "kirli": None}        # git yok ya da depo değil: yine de kaydet


def ortam_bilgisi():
    bilgi = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__}
    try:
        torch = importlib.import_module("torch")
        bilgi.update(torch=torch.__version__, cuda=torch.version.cuda,
                     cudnn=torch.backends.cudnn.version(),
                     gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        bilgi["torch"] = None
    return bilgi


def calisma_klasoru(kok, cfg):
    ad = time.strftime("%Y-%m-%d_%H-%M-%S") + f"_{cfg.ad}_s{cfg.tohum}"
    yol = os.path.join(kok, ad)
    os.makedirs(yol, exist_ok=False)                  # aynı ada ikinci kez yazma: üstüne yazmayı engelle
    with open(os.path.join(yol, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**dataclasses.asdict(cfg), "komut": sys.argv}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(yol, "ortam.json"), "w", encoding="utf-8") as f:
        json.dump({**ortam_bilgisi(), "git": git_bilgisi()}, f, indent=2, ensure_ascii=False)
    return yol


def metrik_yaz(yol, epoch, **degerler):
    with open(os.path.join(yol, "metrikler.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"epoch": epoch, **degerler}) + "\n")   # her satır bağımsız JSON


def deney(cfg):
    """Oyuncak deney: tohuma bağlı sahte doğruluk üretir (gerçek eğitimin yerine geçer)."""
    tohum_sabitle(cfg.tohum)
    return 91.2 + 0.4 * np.random.randn()


if __name__ == "__main__":
    # 1) Aynı tohum aynı sayıyı verir
    tohum_sabitle(0); a = (random.random(), float(np.random.rand()))
    tohum_sabitle(0); b = (random.random(), float(np.random.rand()))
    print("aynı tohum aynı sayı mı:", a == b)

    # 2) Kayan noktada toplama sırası sonucu değiştirir
    x = [np.float32(1e8), np.float32(1.0), np.float32(-1e8)]
    print("(1e8 + 1) + (-1e8) =", float((x[0] + x[1]) + x[2]), "| (1e8 + (-1e8)) + 1 =", float((x[0] + x[2]) + x[1]))

    # 2b) Aynı 1 milyon sayı, iki farklı sırayla ardışık toplanır (cumsum sırayla toplar)
    x = np.random.default_rng(0).normal(size=1_000_000).astype(np.float32)
    ileri = np.cumsum(x, dtype=np.float32)[-1]
    geri = np.cumsum(x[::-1], dtype=np.float32)[-1]
    print("ileri sıra:", float(ileri), "| geri sıra:", float(geri), "| float64 (referans):", float(x.astype(np.float64).sum()))

    # 3) Çalışma klasörü ve kayıt (geçici klasörde)
    with tempfile.TemporaryDirectory() as kok:
        cfg = komut_satiri([])                       # test için boş komut satırı
        yol = calisma_klasoru(kok, cfg)
        metrik_yaz(yol, 1, kayip=0.9, dogruluk=71.0)
        print("kaydedilen dosyalar:", sorted(os.listdir(yol)))

    # 4) Birden çok tohumla ortalama ve standart sapma
    sonuclar = np.array([deney(Yapilandirma(tohum=s)) for s in range(5)])
    ort, sd = sonuclar.mean(), sonuclar.std(ddof=1)  # ddof=1: örneklem standart sapması (n-1)
    print("tohum sonuçları:", np.round(sonuclar, 2))
    print(f"rapor: {ort:.2f} ± {sd:.2f} (n=5 tohum, ± standart sapma); standart hata = {sd / np.sqrt(5):.2f}")
