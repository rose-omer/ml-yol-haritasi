print("  Izgara noktası sayıları (yüksek, düşük):", [(g[2], g[3]) for g in GRID_SONUC])

# ====================================================================== 9. örnekleme (öğrenilen)
baslik("9. Tavlanmış Langevin (öğrenilen skor) ve tüm yöntemlerin karşılaştırması")


def skor_agi_np(x, sigma):
    with torch.no_grad():
        return ag(torch.tensor(x, dtype=torch.float32), torch.tensor(float(sigma))).numpy().astype(np.float64)


xN, araN = tavlanmis_np(skor_agi_np, bas.copy(), sigmalar, EPS, T, np.random.default_rng(15), ara=True)
SONUC["Tavlanmış (öğrenilen, 10x100)"] = (xN, olcut(xN, ref, np.random.default_rng(5)))
print("tavlanmış Langevin, öğrenilen skor: düzey başına mod payı:")
for i, xi in enumerate(araN):
    print(f"   i = {i + 1:>2}  sigma = {sigmalar[i]:7.4f}  pay = {np.mean(xi.sum(1) > 0):.4f}")
# tek düzeyli Langevin, öğrenilen skorla sigma_L = 0.1
xNK = langevin_np(lambda x: skor_agi_np(x, SL), bas.copy(), 0.1, 1000, np.random.default_rng(16))
SONUC["Langevin (öğrenilen, sigma=0.1, T=1000)"] = (xNK, olcut(xNK, ref, np.random.default_rng(5)))
print(f"\nN = {NS} zincir, düzgün başlangıç [-8,8]^2. Mod payı kuramı 0.8, standart hata ≈ {math.sqrt(0.16 / NS):.4f}")
print(f"{'yöntem':<44}{'mod payı':>9}{'mod içi std':>12}{'medyan dmin':>12}{'dilimli W1':>11}")
print(f"{'tam örnekleme (referans, 20000)':<44}{olcut(ref, ref, np.random.default_rng(5))[0]:9.4f}"
      f"{olcut(ref, ref, np.random.default_rng(5))[1]:12.4f}{olcut(ref, ref, np.random.default_rng(5))[2]:12.4f}{0.0:11.4f}")
for ad, (xx, (pay, std, dm, w1)) in SONUC.items():
