# ------------------------------------------------------------------ 3
print("\n=== 3. Döngü ve im2col, F.conv2d ile 72 bileşimde (float64) ===")
N, C_in, C_out, H = 2, 3, 4, 9
x = rng.standard_normal((N, C_in, H, H))
en_buyuk_d, en_buyuk_c, sekil_hata, sayi = 0.0, 0.0, 0, 0
for k in (2, 3):
    w = rng.standard_normal((C_out, C_in, k, k))
    b = rng.standard_normal(C_out)
    for p in (0, 1, 2):
        for s in (1, 2, 3):
            for d in (1, 2, 3, 4):
                if d * (k - 1) + 1 > H + 2 * p:      # etkin çekirdek dolgulu girdiye sığmaz
                    continue
                yt = torch_conv(x, w, b, s, p, d)
                yd = conv2d_dongu(x, w, b, s, p, d)
                yc = conv2d_im2col(x, w, b, s, p, d)
                beklenen = (N, C_out, cikis_boyu(H, k, p, s, d), cikis_boyu(H, k, p, s, d))
                sekil_hata += (yt.shape != beklenen) + (yd.shape != beklenen) + (yc.shape != beklenen)
                en_buyuk_d = max(en_buyuk_d, np.abs(yd - yt).max())
                en_buyuk_c = max(en_buyuk_c, np.abs(yc - yt).max())
                sayi += 1
print(f"bileşim sayısı: {sayi}, şekil uyuşmazlığı: {sekil_hata}")
print(f"döngü  - F.conv2d en büyük mutlak fark: {en_buyuk_d:.2e}")
print(f"im2col - F.conv2d en büyük mutlak fark: {en_buyuk_c:.2e}")
print("eşik 1e-10 ->", "GEÇTİ" if max(en_buyuk_d, en_buyuk_c) < 1e-10 and sekil_hata == 0 else "KALDI")
# adım = seyreltme: s adımlı çıktı, s=1 çıktısının her s'inci satır ve sütunudur
w = rng.standard_normal((C_out, C_in, 3, 3))
y1 = torch_conv(x, w, np.zeros(C_out), 1, 1, 1)
for s in (2, 3):
    ys = torch_conv(x, w, np.zeros(C_out), s, 1, 1)
    print(f"s={s}: şekil {tuple(ys.shape[2:])}, |y_s - y_1[::s, ::s]| en büyük {np.abs(ys - y1[:, :, ::s, ::s]).max():.1e}")
print("örnek şekiller (H=9):")
for (k, p, s, d) in [(3, 0, 1, 1), (3, 1, 1, 1), (3, 1, 2, 1), (3, 2, 1, 2), (3, 0, 2, 2), (2, 0, 2, 1), (3, 1, 3, 4)]:
    yt = torch_conv(x, rng.standard_normal((C_out, C_in, k, k)), np.zeros(C_out), s, p, d)
    print(f"  k={k} p={p} s={s} d={d}: etkin çekirdek {d*(k-1)+1}, formül {cikis_boyu(H, k, p, s, d)}, F.conv2d {tuple(yt.shape[2:])}")
