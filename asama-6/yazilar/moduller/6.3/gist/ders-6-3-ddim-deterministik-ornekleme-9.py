# ============================================================ 7. tersine çevirme
baslik("7. DDIM tersine çevirme (500 test görüntüsü)")
x_gercek = Xtest[:500]
rec = {}
for S in (10, 20, 50, 100, 200, 500):
    zz = kodla(model, x_gercek, S)
    yk = ornekle(model, zz, S, 0.0)
    rec[S] = float((((yk - x_gercek) / 2) ** 2).mean())
    print(f"S = {S:3d}: kodlama + çözme, piksel başına MSE ([0,1] ölçeği) = {rec[S]:.6f}, kodlanan x_T: ort {float(zz.mean()):+.4f}, std {float(zz.std()):.4f}, "
          f"|x_T|/28 = {float(zz.flatten(1).norm(dim=1).mean()) / 28:.4f}")
zz = kodla(model, x_gercek[:200], 1000)
yk = ornekle(model, zz, 1000, 0.0)
rec[1000] = float((((yk - x_gercek[:200]) / 2) ** 2).mean())
print(f"S = 1000 (yalnız ilk 200 görüntü): MSE = {rec[1000]:.6f}, kodlanan x_T: ort {float(zz.mean()):+.4f}, std {float(zz.std()):.4f}, "
      f"|x_T|/28 = {float(zz.flatten(1).norm(dim=1).mean()) / 28:.4f}")
z50 = kodla(model, x_gercek, 50)
yk_ddpm = ornekle(model, z50, 50, 1.0, gurultu(0))
print(f"S = 50: kodlama DDIM, çözme eta = 1: MSE = {float((((yk_ddpm - x_gercek) / 2) ** 2).mean()):.6f} (DDIM çözme: {rec[50]:.6f})")
print(f"yeniden kurulan görüntünün sınıfı gerçekle aynı: S = 50: {float((sinif_tahmin(ornekle(model, z50, 50, 0.0)) == sinif_tahmin(x_gercek)).float().mean()):.3f}")
print(f"karşılaştırma: makale Tablo 2 (CIFAR-10): S = 10 -> 0,014; 50 -> 0,0023; 1000 -> 0,0001 (farklı veri ve model)")
yk50 = ornekle(model, z50, 50, 0.0)
