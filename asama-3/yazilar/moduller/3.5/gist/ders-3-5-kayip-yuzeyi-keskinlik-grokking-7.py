def main():
    np.set_printoptions(precision=4, suppress=True)
    print("== PARÇA 1 ==")
    sonuc, (X, y, Xt, yt) = deney_keskinlik()
    print("5 tohum ortalaması: eğitim kaybı | test kaybı | test doğruluğu | lambda_maks")
    for ad, r in sonuc.items():
        print(ad, r.mean(0))

    print("== PARÇA 2 ==")
    ozdeger, ozvektor = eyer_ornegi()
    print("x^2 + 3xy + y^2 Hessian özdeğerleri:", ozdeger, " -> eyer noktası")
    print("özvektörler (sütun):\n", ozvektor)
    print("yeniden ölçekleme: a | L(a,1/a) | lambda_maks (sayısal) | a^2 + 1/a^2")
    for a, L, lm, kuram in yeniden_olcekleme():
        print(f"  a={a:.0f}: L={L:.1f}  {lm:.4f}  {kuram:.4f}")
    print("SGD gürültü tabanı (lam=1, eta=0.1, sigma2/B=1):", [round(v, 4) for v in sgd_gurultu_tabani(1.0, 0.1, 1.0)], "(ölçülen, kuram)")
    print("SGD gürültü tabanı (lam=10, eta=0.1, sigma2/B=1):", [round(v, 4) for v in sgd_gurultu_tabani(10.0, 0.1, 1.0)], "(ölçülen, kuram)")
    g, eps, wk, g2, w_sgd, w_sam = sam_adimi_2b()
    print("SAM 2B: g =", g, " eps =", eps, " w+eps =", wk, " g' =", g2)
    print("        SGD yeni w =", w_sgd, "  SAM yeni w =", w_sam)
    wi = np.linspace(-2, 2.5, 4501)
    L, Ls = kuyular(wi), sam_kaybi_1b(0.3, wi)
    print(f"iki kuyu: L'nin en küçüğü w = {wi[L.argmin()]:.2f} (dar), L_SAM'in en küçüğü w = {wi[Ls.argmin()]:.2f} (geniş)")
    print(f"  L(-1) = {kuyular(-1.0):.4f}, L(1) = {kuyular(1.0):.4f}; L_SAM(-1) = {Ls[np.argmin(abs(wi + 1))]:.3f}, L_SAM(1) = {Ls[np.argmin(abs(wi - 1))]:.3f}")

    print("== PARÇA 3 ==")
    th_a = egit(ilklendir(np.random.default_rng(100)), X, y, 0.1, 200, 3000, np.random.default_rng(0))
    th_b = egit(ilklendir(np.random.default_rng(100)), X, y, 0.1, 8, 3000, np.random.default_rng(0), rho=0.1)
    alfalar = np.linspace(-1, 1, 9)
    print("alfa (20 rastgele yönün ortalaması):", alfalar)
    print("tam batch SGD    :", kesit_ortalama(th_a, X, y, alfalar))
    print("batch 8 + SAM    :", kesit_ortalama(th_b, X, y, alfalar))
    d = filtre_normlu_yon(th_a, np.random.default_rng(7))
    d2 = filtre_normlu_yon(th_a, np.random.default_rng(8))
    al2 = np.linspace(-1, 1, 15)
    Z = kesit_2b(th_a, X, y, d, d2, al2)
    print("2B kesit (tam batch SGD çözümü), koyu = yüksek kayıp:")
    print(ascii_harita(Z, np.array([0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.2, 2.0])))

    print("== PARÇA 4 ==")
    R = deney_bilet()
    sp = R["bilet"][0][:, 0]
    print("kalan ağırlık % | test doğruluğu: bilet (ilk ilklendirme) | rastgele yeniden ilklendirme")
    for i in [0, 3, 6, 9, 12, 15, 16, 17, 18]:
        print(f"  {sp[i]*100:6.2f}% | {R['bilet'][:, i, 1].mean():.4f} | {R['rastgele'][:, i, 1].mean():.4f}")


if __name__ == "__main__":
    main()
