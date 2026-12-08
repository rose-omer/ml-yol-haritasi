def kf1_tahmin(x, P):
    return F1 @ x, F1 @ P @ F1.T + Q1

def kf1_guncelle(x, P, z):
    S = H1 @ P @ H1.T + R1
    K = (P @ H1.T) / S
    return x + (K * (z - H1 @ x)).ravel(), (np.eye(2) - K @ H1) @ P

def mc_oru(oru, sigma=1.5, n=10, T=5, tekrar=3000, tohum_=1):
    rr = np.random.default_rng(tohum_)
    hata_ = []
    for _ in range(tekrar):
        v1, v2 = 4.0, rr.uniform(-3, 3)
        pos = [v1 * i for i in range(5)]
        x = np.array([pos[0] + rr.normal(0, sigma), 0.0]); P = np.diag([1.0, 100.0])
        for i in range(1, 5):
            x, P = kf1_tahmin(x, P); x, P = kf1_guncelle(x, P, pos[i] + rr.normal(0, sigma))
        p2 = pos[4] + v2 * n
        zz1, zz2 = pos[4] + rr.normal(0, sigma), p2 + rr.normal(0, sigma)
        xs, Ps = x.copy(), P.copy()
        if oru:
            for k in range(1, n):
                xs, Ps = kf1_tahmin(xs, Ps); xs, Ps = kf1_guncelle(xs, Ps, zz1 + (zz2 - zz1) * k / n)
            xs, Ps = kf1_tahmin(xs, Ps)
        else:
            for k in range(n):
                xs, Ps = kf1_tahmin(xs, Ps)
        xs, Ps = kf1_guncelle(xs, Ps, zz2)
        e = []
        for j in range(1, T + 1):
            xs, Ps = kf1_tahmin(xs, Ps)
            gercek_ = p2 + v2 * j
            e.append(xs[0] - gercek_)
            xs, Ps = kf1_guncelle(xs, Ps, gercek_ + rr.normal(0, sigma))
        hata_.append(e)
    return np.sqrt((np.array(hata_) ** 2).mean(0))
