# ============================================================ 5. belirlenimcilik ve içerik tutarlılığı
baslik("5. Belirlenimcilik ve x_T'nin taşıdığı içerik (tohum 0, 1000 örnek)")
xa = ornekle(model, xt_uret(0), 50, 0.0)
xb_ = ornekle(model, xt_uret(0), 50, 0.0)
print(f"eta = 0, S = 50, aynı x_T, iki çalıştırma: en büyük |fark| = {float((xa - xb_).abs().max()):.3e}, "
      f"bit düzeyinde eşit: {bool(torch.equal(xa, xb_))}")
xc = ornekle(model, xt_uret(0), 50, 1.0, gurultu(0))
xd = ornekle(model, xt_uret(0), 50, 1.0, torch.Generator(device=cihaz).manual_seed(900))
xe = ornekle(model, xt_uret(0), 50, 1.0, gurultu(0))
print(f"eta = 1, S = 50, aynı x_T, aynı gürültü tohumu: en büyük |fark| = {float((xc - xe).abs().max()):.3e}; "
      f"farklı gürültü tohumu: ortalama |fark| = {float((xc - xd).abs().mean()):.4f}")


@torch.no_grad()
def sinif_tahmin(x):
    return torch.cat([sinif(((x[i:i + 500].clamp(-1, 1) + 1) / 2)).argmax(1) for i in range(0, len(x), 500)])


def rmse01(a, b):
    return float((((a - b).clamp(-2, 2) / 2) ** 2).mean().sqrt())


ref_sinif = sinif_tahmin(x_ddim1000)
print("DDIM (eta=0) çıktısı ile S = 1000 DDIM çıktısı (aynı x_T): [0,1] ölçeğinde RMSE, sınıf uyumu")
uyum_s = {}
for S in SAYILAR:
    x = cikti0[(0.0, S)]
    uyum_s[S] = (rmse01(x, x_ddim1000), float((sinif_tahmin(x) == ref_sinif).float().mean()))
    print(f"  S = {S:4d}: RMSE {uyum_s[S][0]:.4f}, sınıf uyumu {uyum_s[S][1]:.3f}")
print(f"eta = 1, S = 50 iki farklı gürültü tohumu: RMSE {rmse01(xc, xd):.4f}, sınıf uyumu "
      f"{float((sinif_tahmin(xc) == sinif_tahmin(xd)).float().mean()):.3f}; eta = 1 ile S=1000 DDIM: "
      f"RMSE {rmse01(xc, x_ddim1000):.4f}, sınıf uyumu {float((sinif_tahmin(xc) == ref_sinif).float().mean()):.3f}")
print(f"sınıf uyumu rastgele eşleşme beklentisi ~ 0,10 (10 sınıf); farklı x_T ile S = 50 DDIM: "
      f"{float((sinif_tahmin(cikti0[(0.0, 50)]) == sinif_tahmin(ornekle(model, xt_uret(1), 50, 0.0))).float().mean()):.3f}")
