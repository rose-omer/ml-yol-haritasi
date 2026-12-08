DMD = {}
for ad, kw in (("DMD (yalnız dağılım eşleme)", {}),
               ("DMD + regresyon (lambda 0,25)", dict(reg=0.25)),
               ("DMD2-tarzı: 5 sahte güncelleme", dict(fake_orani=5)),
               ("DMD2-tarzı: 5 + GAN kaybı", dict(fake_orani=5, gan=0.05))):
    t_bas = time.time()
    DMD[ad] = dmd_egit(ad, **kw)
    print(rapor(ad, DMD[ad]) + f"  ||x - x_64|| = {(DMD[ad] - X_REF).norm(dim=1).mean().item():.4f}  ({time.time() - t_bas:.0f} sn)")
