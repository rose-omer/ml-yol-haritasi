# ======================================================================
baslik("6. Ana deney: 2B Gauss karışımı, NFE'ye göre örnek hatası")
n_ana = 20000
r = np.random.default_rng(7)
z_ana = r.standard_normal((n_ana, 2))
y0_ana = veri_ornek(n_ana, np.random.default_rng(11))      # x_0 = sigma_max z + y0 ~ p(x; sigma_max) tam olarak
ref_N = 1500
x_ref = ornekle(("heun", "karras"), ref_N, z_ana, y0_ana)
x_ref2 = ornekle(("heun", "karras"), 2 * ref_N, z_ana, y0_ana)
print(f"başvuru çözüm: Heun, rho = 7, N = {ref_N} (NFE = {2 * ref_N - 1}); N = {2 * ref_N} ile RMS farkı {np.sqrt(((x_ref - x_ref2) ** 2).sum(1).mean()):.2e}")
x_dogru = veri_ornek(n_ana, np.random.default_rng(8))
x_dogru2 = veri_ornek(n_ana, np.random.default_rng(9))
yonler = np.random.default_rng(10).standard_normal((128, 2))
yonler /= np.linalg.norm(yonler, axis=1, keepdims=True)
taban = kesit_w1(x_dogru, x_dogru2, yonler)
print(f"kesilmiş W1 tabanı (iki bağımsız gerçek örnek, n = {n_ana}): {taban:.5f}; başvuru çözüm - gerçek örnek: {kesit_w1(x_ref, x_dogru, yonler):.5f}")
print(f"veri karışımı: ortalama {np.round(x_dogru.mean(0), 3)}, bileşen std'si {np.round(x_dogru.std(0), 3)}")
yontemler = {
    "Euler VP-ODE, t-düzgün": ("euler_vp", "t"),
    "DDIM=DPM-1, t-düzgün": ("euler", "t"),
    "DDIM=DPM-1, lambda-düzgün": ("euler", "lam"),
    "Euler (EDM), rho=7": ("euler", "karras"),
    "Heun, t-düzgün": ("heun", "t"),
    "Heun, lambda-düzgün": ("heun", "lam"),
    "Heun (EDM), rho=7": ("heun", "karras"),
    "DPM-Solver-2, lambda-düzgün": ("dpm2", "lam"),
    "DPM-Solver-2, rho=7": ("dpm2", "karras"),
    "DPM-Solver++(2S), lambda-düzgün": ("dpmpp2s", "lam"),
}
NFE_LISTE = [5, 9, 13, 21, 33, 51, 101]
sonuc = {"nfe": NFE_LISTE, "rms": {}, "w1": {}, "medyan": {}}
print(f"{'yöntem':<34}" + "".join(f"NFE={k:<9}" for k in NFE_LISTE))
print("-- RMS örnek hatası: sqrt(mean ||x - x_baş||^2), aynı x_T ile")
for ad, yg in yontemler.items():
    satir, w1s, meds = [], [], []
    for k in NFE_LISTE:
        N = N_den(yg[0], k)
        x = ornekle(yg, N, z_ana, y0_ana)
        satir.append(float(np.sqrt(((x - x_ref) ** 2).sum(1).mean())))
        meds.append(float(np.median(np.sqrt(((x - x_ref) ** 2).sum(1)))))
        w1s.append(kesit_w1(x, x_dogru, yonler))
    sonuc["rms"][ad] = satir
    sonuc["w1"][ad] = w1s
    sonuc["medyan"][ad] = meds
    print(f"{ad:<34}" + "".join(f"{v:<13.4g}" for v in satir))
print("-- Medyan örnek hatası: median ||x - x_baş||")
for ad in yontemler:
    print(f"{ad:<34}" + "".join(f"{v:<13.4g}" for v in sonuc['medyan'][ad]))
print(f"-- Kesilmiş W1 (gerçek veri örneğine; taban {taban:.4f})")
for ad in yontemler:
    print(f"{ad:<34}" + "".join(f"{v:<13.4f}" for v in sonuc['w1'][ad]))
