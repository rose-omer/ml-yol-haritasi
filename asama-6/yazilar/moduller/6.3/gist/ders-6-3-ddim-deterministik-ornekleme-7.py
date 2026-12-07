# ============================================================ 4. FID
baslik("4. FID: eta, sigma-şapka ve adım sayısı (1000 örnek, 3 tohum)")
N = 1000
taban = []
for tohum in range(5):
    sec = torch.randperm(len(Xtest), generator=torch.Generator().manual_seed(tohum))[:N]
    taban.append(d9.degerlendir(sinif, Xtest[sec.to(cihaz)], mu_ref, S_ref)[0])
print(f"taban: rastgele {N} gerçek test görüntüsü (5 alt küme) FID = {', '.join(f'{f:.2f}' for f in taban)}; "
      f"ortalama {np.mean(taban):.3f}, std {np.std(taban, ddof=1):.3f}")
print("(Ders 0009 FID'i; Inception FID'iyle karşılaştırılamaz. 1000 örnekte FID yukarı yanlıdır.)")


def xt_uret(tohum):
    g = torch.Generator(device=cihaz).manual_seed(100 + tohum)
    return torch.randn(N, 1, 28, 28, device=cihaz, generator=g)


def gurultu(tohum):
    return torch.Generator(device=cihaz).manual_seed(500 + tohum)


KIPLER = [(0.0, "eta=0 (DDIM)"), (0.5, "eta=0,5"), (1.0, "eta=1"), ("sapka", "sigma-şapka")]
SAYILAR = [10, 20, 50, 100]
TOHUMLAR = [0, 1, 2]
fid_t, sure_t, cikti0 = {}, {}, {}
for kip, ad in KIPLER:
    for S in SAYILAR:
        fl = []
        for k in TOHUMLAR:
            senk(); t1 = time.time()
            xs = ornekle(model, xt_uret(k), S, kip, gurultu(k))
            senk(); dt = time.time() - t1
            fl.append(d9.degerlendir(sinif, xs, mu_ref, S_ref)[0])
            if k == 0:
                sure_t[(kip, S)] = dt
                cikti0[(kip, S)] = xs
        fid_t[(kip, S)] = fl
    print(f"{ad:13s}: " + " | ".join(f"S={S}: {np.mean(fid_t[(kip, S)]):7.2f} ± {np.std(fid_t[(kip, S)], ddof=1):5.2f}" for S in SAYILAR))
print(f"zaman: tohum 0, {N} örnek; eta=0 S=10/20/50/100: "
      + ", ".join(f"{sure_t[(0.0, S)]:.2f} s" for S in SAYILAR))

# S = 1000 başvurular (tek tohum)
senk(); t1 = time.time()
x_ddim1000 = ornekle(model, xt_uret(0), 1000, 0.0)
senk(); sure_ddim1000 = time.time() - t1
fid_ddim1000 = d9.degerlendir(sinif, x_ddim1000, mu_ref, S_ref)[0]
senk(); t1 = time.time()
x_ddpm1000 = ornekle(model, xt_uret(0), 1000, "sapka", gurultu(0))
senk(); sure_ddpm1000 = time.time() - t1
fid_ddpm1000 = d9.degerlendir(sinif, x_ddpm1000, mu_ref, S_ref)[0]
print(f"S = 1000, tohum 0: DDIM (eta=0) FID {fid_ddim1000:.2f}, {sure_ddim1000:.1f} s ({1000 * sure_ddim1000 / N:.1f} ms/örnek); "
      f"DDPM (sigma-şapka, Ders 0009 örnekleyicisi) FID {fid_ddpm1000:.2f}, {sure_ddpm1000:.1f} s ({1000 * sure_ddpm1000 / N:.1f} ms/örnek)")
print("ms/örnek (tohum 0): " + ", ".join(f"S={S}: {1000 * sure_t[(0.0, S)] / N:.2f}" for S in SAYILAR)
      + f", S=1000: {1000 * sure_ddim1000 / N:.2f}")
print(f"hız: S = 1000 / S = 10 süre oranı {sure_ddim1000 / sure_t[(0.0, 10)]:.1f}; 1000 / 50: {sure_ddim1000 / sure_t[(0.0, 50)]:.1f}")
