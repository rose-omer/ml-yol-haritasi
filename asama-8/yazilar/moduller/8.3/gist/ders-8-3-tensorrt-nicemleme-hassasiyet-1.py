def elle():
    d9 = importlib.import_module("0009_fp8_int8_dogruluk")        # Ders 0009: fp_yuvarla, E4M3 ...

    baslik(1, "Q/DQ ve tamsayı hattı: tek çıktılı 1x1 evrişim (elle örnek)")
    x = np.array([0.62, -1.30, 2.06])
    w = np.array([0.50, -0.26, 0.10])
    amax_x, amax_w, amax_y = 2.54, 0.508, 1.27
    sx, sw, sy = amax_x / 127, amax_w / 127, amax_y / 127
    qx = np.clip(np.round(x / sx), -127, 127).astype(np.int32)
    qw = np.clip(np.round(w / sw), -127, 127).astype(np.int32)
    y32 = float(w @ x)
    xh, wh = qx * sx, qw * sw                                     # DQ
    y_dq = float(wh @ xh)                                         # DQ -> kayan nokta evrişim
    qy_dq = int(np.clip(np.round(y_dq / sy), -127, 127))          # Q
    acc = int(qx @ qw)                                            # int32 birikim
    M = sx * sw / sy
    qy_int = int(np.clip(np.round(acc * M), -127, 127))           # yeniden ölçekleme
    print(f"s_x={sx:.6f} s_w={sw:.6f} s_y={sy:.6f}   x={x.tolist()} w={w.tolist()}")
    print(f"q_x={qx.tolist()} q_w={qw.tolist()}   x^={xh.round(5).tolist()} w^={wh.round(5).tolist()}")
    print(f"FP32 y = {y32:.5f}   DQ-evrişim y = {y_dq:.5f}   Q(y) = {qy_dq}   Q(y)*s_y = {qy_dq * sy:.5f}")
    print(f"int32 birikim = {acc}   M = s_x s_w / s_y = {M:.6f}   acc*M = {acc * M:.4f}   q_y = {qy_int}")
    print(f"iki yol aynı tamsayıyı verir: {qy_dq == qy_int}   nicemleme hatası |y - s_y q_y| = {abs(y32 - qy_int * sy):.5f}")

    baslik(2, "Ölçek kuralı: INT8 amax/127, FP8 E4M3 amax/448 (aynı vektör)")
    v = np.array([0.03, -0.11, 0.27, 0.64, -1.05, 1.90])
    amax = float(np.abs(v).max())
    int8 = d9.int_nicemle(v, 8, amax)
    fp8 = d9.fp8_olcekli(v, d9.E4M3, amax)
    print(f"amax = {amax}   s_int8 = {amax / 127:.6f}   s_fp8 = {amax / 448:.6f}")
    print(f"INT8 x^ = {np.round(int8, 5).tolist()}   |hata| = {np.round(np.abs(v - int8), 5).tolist()}")
    print(f"FP8  x^ = {np.round(fp8, 5).tolist()}   |hata| = {np.round(np.abs(v - fp8), 5).tolist()}")
    print(f"SQNR: INT8 {sqnr_db(v, int8):.2f} dB   FP8 E4M3 {sqnr_db(v, fp8):.2f} dB")

    baslik(3, "Artık toplama: iki girdinin ölçeği farklıysa ham tamsayılar toplanamaz")
    s1, s2 = 0.02, 0.05
    a, b = 1.0, 1.0
    q1, q2 = round(a / s1), round(b / s2)
    print(f"a = b = 1.0   s1 = {s1}  q1 = {q1}   s2 = {s2}  q2 = {q2}")
    print(f"ham toplam q1+q2 = {q1 + q2}  -> s1*(q1+q2) = {s1 * (q1 + q2):.2f}  (doğru toplam 2.00)")
    print(f"DQ sonra topla: s1*q1 + s2*q2 = {s1 * q1 + s2 * q2:.2f}")

    baslik(4, "Kalibrasyon eşiği: max, entropi (KL), MSE (sentetik log-normal aktivasyon, 1 milyon örnek)")
    rng = np.random.default_rng(0)
    t = rng.lognormal(0.0, 0.8, 1_000_000)                        # pozitif, ağır kuyruklu (ReLU çıktısı gibi)
    amax = float(t.max())

    def nic(T):
        s = T / 127
        return np.clip(np.round(t / s), 0, 127) * s
    T_mse = min(np.linspace(1, amax, 400), key=lambda T: float(np.mean((t - nic(T)) ** 2)))
    nb = 2048
    hist, kenar = np.histogram(t, bins=nb, range=(0, amax))

    def kl(i, nq=128):
        P = hist[:i].astype(float).copy()
        P[i - 1] += hist[i:].sum()
        nz = P > 0
        parca = np.minimum(np.arange(i) * nq // i, nq - 1)
        top = np.bincount(parca, weights=hist[:i], minlength=nq)
        say = np.bincount(parca, weights=hist[:i] > 0, minlength=nq)
        Q = np.where(hist[:i] > 0, top[parca] / np.maximum(say[parca], 1), 0.0)
        p, q = P / P.sum(), Q / max(Q.sum(), 1e-12)
        ok = nz & (q > 0)
        return float(np.sum(p[ok] * np.log(p[ok] / q[ok])))
    i_ent = min(range(128, nb + 1, 8), key=kl)
    T_ent = float(kenar[i_ent])
    for ad, T in (("max", amax), ("entropi", T_ent), ("MSE", float(T_mse))):
        print(f"{ad:8s} eşik T = {T:7.3f}  ölçek s = {T / 127:.5f}  SQNR = {sqnr_db(t, nic(T)):6.2f} dB  "
              f"kırpılan oran = {np.mean(t > T) * 100:.4f} %")
