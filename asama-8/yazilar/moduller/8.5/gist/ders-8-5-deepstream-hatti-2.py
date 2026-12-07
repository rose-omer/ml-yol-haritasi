"""Ders 0025 (ek, yalnız CPU): nvinfer aralığı modelinin düzeltilmiş hâli.
0025_cikti.txt'teki Ölçüm E tablosunu okur; atlanan batch'te ön işlem de çalışmaz, bu yüzden
t_batch = (t_ön + t_TRT + t_çözüm)/(k+1) + t_ek. t_ek, k=0 satırından bulunur (ölçülen batch süresi - aşama toplamı).
Çalıştırma: python kod/0025_aralik_modeli.py >> kod/cikti/0025_cikti.txt
"""
import re
from pathlib import Path

metin = (Path(__file__).resolve().parent / "cikti" / "0025_cikti.txt").read_text(encoding="utf8")
satir = re.compile(r"^\s+(\d+)\s+(\d+)\s+([\d.]+)\s+.*?\s([\d.]+)\s+[\d.]+\s+([\d.]+)/\s*([\d.]+)/\s*([\d.]+)\s+\d+\s*$", re.M)
sat = {}
for m in satir.finditer(metin):
    b, k, fps, boy, on, trt, par = int(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5]), float(m[6]), float(m[7])
    sat[(b, k)] = (fps, boy, on, trt, par)
fps0, boy, on, trt, par = sat[(4, 0)]
t_olc = 1000 * boy / fps0
t_ek = t_olc - (on + trt + par)
print("=== H. Aralık modeli, düzeltilmiş (yalnız CPU; Ölçüm E tablosundan) ===")
print(f"k=0: ölçülen batch süresi {t_olc:.1f} ms; aşamalar {on:.1f} + {trt:.1f} + {par:.1f} = {on + trt + par:.1f} ms; t_ek = {t_ek:.1f} ms (kuyruk, yığınlama, meta)")
print("Model: t_batch = (t_ön + t_TRT + t_çözüm)/(k+1) + t_ek; tahmin FPS = ort.batch / t_batch")
for k in (0, 1, 3):
    tb = (on + trt + par) / (k + 1) + t_ek
    tah = 1000 * boy / tb
    o = sat[(4, k)][0]
    print(f"  k = {k}: t_batch {tb:5.1f} ms -> tahmin {tah:6.1f} kare/s; ölçülen {o:6.1f} kare/s; sapma %{100 * (tah - o) / o:+.0f}")
print("Aynı model, her satırın kendi aşama ölçümleriyle (GPU başka süreçlerle paylaşıldığı için aşama süreleri satırlar arasında değişir):")
for k in (0, 1, 3):
    fps, boy_k, on_k, trt_k, par_k = sat[(4, k)]
    tb = (on_k + trt_k + par_k) / (k + 1) + t_ek
    tah = 1000 * boy_k / tb
    print(f"  k = {k}: aşama toplamı {on_k + trt_k + par_k:5.1f} ms -> t_batch {tb:5.1f} ms -> tahmin {tah:6.1f} kare/s; ölçülen {fps:6.1f} kare/s; sapma %{100 * (tah - fps) / fps:+.0f}")
