def ham_video(rng, no, T=100, H=16):
    """Sentetik 'video': sınıfa (no mod 3) göre yatay konumu değişen Gauss lekesi,
    videoya özgü kayma ve arka plan eğimi, kare gürültüsü."""
    sinif = no % 3
    cy, cx = np.mgrid[0:H, 0:H]
    ofs = rng.normal(0, 1.2, 2)
    egim = rng.normal(0, 0.25)
    bias = rng.normal(0, 0.3)
    kareler = np.empty((T, H, H), dtype=np.float32)
    for t in range(T):
        x0 = [4, 8, 12][sinif] + ofs[0] + 1.5 * np.sin(2 * np.pi * t / 50)
        y0 = 8 + ofs[1] + np.cos(2 * np.pi * t / 50)
        leke = np.exp(-((cx - x0) ** 2 + (cy - y0) ** 2) / (2 * 1.5 ** 2))
        kareler[t] = leke + bias + egim * (cx / H) + rng.normal(0, 0.5, (H, H))
    return kareler
