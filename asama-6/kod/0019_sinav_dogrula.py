"""Ders 0019 - sınav ve alıştırma sayılarının doğrulaması (CPU, float64).
Çalıştırma: asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0019_sinav_dogrula.py > asama-6/kod/cikti/0019_sinav_cikti.txt
"""
import math
import numpy as np
import torch

print("S1: z = (2,-2,6,0,4)")
z = np.array([2, -2, 6, 0, 4.0])
sap = (z - z.mean()) ** 2
print(" ortalama", z.mean(), "sapma kareleri", sap.tolist(), "toplam", sap.sum(), "var", sap.mean(), "std", round(math.sqrt(sap.mean()), 4),
      "c", round(1 / math.sqrt(sap.mean()), 5), "1/var", 1 / sap.mean(), "E z2", (z ** 2).mean(), "1/sqrt(E z2)", round(1 / math.sqrt((z ** 2).mean()), 4))
print("S2: 256x256x3, f=4, c=4")
px, lat = 256 * 256 * 3, 64 * 64 * 4
print(" piksel", px, "gizil", lat, "oran", px / lat, "f^2", 16)
print("S3: CFG eu=-0.10 ec=0.30 w=5")
eu, ec, w = -0.10, 0.30, 5
print(" eps", round(eu + w * (ec - eu), 4), "w*ec", w * ec, "ec+w(ec-eu)", round(ec + w * (ec - eu), 4), "w(ec-eu)", round(w * (ec - eu), 4))
print("S4: N=32*32, M=77, d_i=320, d_tau=768")
print(" N*M", 32 * 32 * 77, "N^2", (32 * 32) ** 2, "M^2", 77 * 77, "N*M*8 kafa", 32 * 32 * 77 * 8, "to_k", 320 * 768)
print("S5: sigma=4")
print(" abar*", round(1 / 17, 5), "1/16", 1 / 16, "0.5")
print("A1: f=16, c=8, 512")
print(" gizil", 32 * 32 * 8, "oran", 786432 / (32 * 32 * 8))
print("A2: 25 adım, 46.2 ms")
print(" toplam", 25 * 46.2 / 1000, "sn; örnek-geçişi", 25 * 2)
print("A3: sigma=5.49, abar_T=0.00466")
a, s = 0.00466, 5.49
print(" ab*s2", round(a * s * s, 5), "var", round(a * s * s + 1 - a, 5), "pay", round(a * s * s / (a * s * s + 1 - a), 4), "snr", round(a * s * s / (1 - a), 4))
print("Elle: sıkıştırma ve DDIM")
print(" 4096 konum, 77 belirteç: N*M =", 4096 * 77, "; N^2 =", 4096 ** 2, "; oran", 4096 ** 2 / (4096 * 77))
