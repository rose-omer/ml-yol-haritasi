"""Ders 0018 — sınav ve alıştırma sayılarının doğrulaması (CPU, float64, GPU gerekmez).
Çalıştırma: asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-6/kod/0018_sinav_dogrula.py > asama-6/kod/cikti/0018_sinav_cikti.txt
"""
import math
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

# sınav 1: gizil ölçek çarpanı
z = np.array([2.0, -1.0, 0.0, 1.0, 3.0])
sd = z.std()
print(f"sınav 1: z = {z.tolist()}: ortalama {z.mean():.4f}, varyans {z.var():.4f}, std {sd:.4f}, c = 1/std = {1 / sd:.4f}; "
      f"yanlışlar: 1/varyans = {1 / z.var():.4f}, std = {sd:.4f}, ortalamayı çıkarmadan 1/sqrt(E z^2) = {1 / math.sqrt((z ** 2).mean()):.4f}; "
      f"c z std = {(z / sd).std():.4f}")

# sınav 2: CFM OT yolu, sigma_min = 0,1
sm, t, x0, x1 = 0.1, 0.5, 2.0, 1.0
xt = (1 - (1 - sm) * t) * x0 + t * x1
hedef = x1 - (1 - sm) * x0
print(f"sınav 2: sigma_min = {sm}, t = {t}, x0 = {x0}, x1 = {x1}: x_t = {xt:.4f}, hedef = {hedef:.4f}; "
      f"sigma_min = 0 olsaydı: x_t = {t * x1 + (1 - t) * x0:.4f}, hedef = {x1 - x0:.4f}")

# sınav 3: reflow maliyeti
P, K, A, B = 50000, 50, 10000, 512
print(f"sınav 3: çift {P} x adım {K} = {P * K:,} ağ çağrısı; eğitim {A} x {B} x 3 = {A * B * 3:,}; oran {P * K / (A * B * 3):.4f}; "
      f"yanlış: geri geçişle 3 katı {P * K * 3:,}; yalnız çift sayısı {P:,}")

# sınav 4: Gauss kayıp tabanı, d = 8
d = 8
xg, wg = np.polynomial.legendre.leggauss(200)
tg, wg = 0.5 * (xg + 1), 0.5 * wg
kosul = 2 - (2 * tg - 1) ** 2 / (tg ** 2 + (1 - tg) ** 2)
print(f"sınav 4: d = {d}: integral {float((wg * kosul).sum()):.6f} (pi/2 = {math.pi / 2:.6f}); taban d pi/2 = {d * math.pi / 2:.4f}; "
      f"yanlışlar: 2d = {2 * d}, d = {d}, 2 pi = {2 * math.pi:.4f}")

# sınav 5: özdeşlik
maliyet_x, maliyet_z, V_ust = 32.0126, 1.5239, 23.4869
dusus = maliyet_x - maliyet_z
print(f"sınav 5: düşüş = {maliyet_x} - {maliyet_z} = {dusus:.4f}; S = düşüş - V = {dusus:.4f} - {V_ust} = {dusus - V_ust:.4f}; "
      f"yanlışlar: {maliyet_x - V_ust:.4f} (maliyet_x - V), {V_ust}, {dusus:.4f}")

# alıştırma 1: t = 0,25'te Gauss tabanı
t1 = 0.25
kv = 2 - (2 * t1 - 1) ** 2 / (t1 ** 2 + (1 - t1) ** 2)
print(f"alıştırma 1: t = {t1}: Var(x_t) = {t1 ** 2 + (1 - t1) ** 2:.4f}, Cov = {2 * t1 - 1:.4f}, boyut başına {kv:.4f}, 16 boyut {16 * kv:.4f}; "
      f"t = 0,5: 16 x 2 = 32; ortalama (pi/2) x 16 = {16 * math.pi / 2:.4f}")

# alıştırma 2: iki adım Euler ve ölçek geri alma
c = 0.99200
x = np.array([1.0, -2.0])
v0 = np.array([-0.8, 1.2])
xm = x + 0.5 * v0
v1 = np.array([0.2, -0.6])
xs = xm + 0.5 * v1
print(f"alıştırma 2: x0 = {x.tolist()}; x(0,5) = {xm.tolist()}; x(1) = {xs.tolist()}; z = x(1)/c = {np.round(xs / c, 4).tolist()} (c = {c})")

# alıştırma 3: reflow maliyeti
P, K, A, B = 500000, 50, 30000, 512
print(f"alıştırma 3: üretim {P * K:,}; eğitim {A * B * 3:,}; oran {P * K / (A * B * 3):.4f}; "
      f"0,28 mikrosn/çağrı ile süre {P * K * 0.28e-6:.2f} sn; çift havuzunda her çift {A * B / P:.2f} kez")
