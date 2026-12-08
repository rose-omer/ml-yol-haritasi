# ====================================================================== 7. ara marjinaller
baslik("7. Ara zamanlarda marjinaller: SDE ve ODE aynı q_t'yi verir (birinci koordinat histogramı)")
kutu = np.linspace(-4.5, 4.5, 37)
orta = 0.5 * (kutu[1:] + kutu[:-1])
gen = kutu[1] - kutu[0]


def tv_hist(a, t):
    """Histogram ile q_t marjinali arasında toplam değişinti uzaklığı (kutu başına olasılık)."""
    h, _ = np.histogram(a, bins=kutu)
    p_emp = h / len(a)
    mt = m_(t)
    sd = math.sqrt(mt ** 2 * S0 ** 2 + v_(t))
    p_kur = sum(W[k] * np.diff(norm.cdf(kutu, mt * MU[k, 0], sd)) for k in range(2))
    return 0.5 * np.abs(p_emp - p_kur).sum()


print(f"{'t_dur':>7}{'yöntem':>16}{'ort x1':>9}{'kuram':>8}{'std x1':>9}{'kuram':>8}{'W1':>9}{'TV(x1)':>9}")
for t_dur in (0.8, 0.5, 0.2, 0.05, EPS):
    ref_t = q_ornek(NS, t_dur, np.random.default_rng(200))
    tk = m_(t_dur) * (W @ MU[:, 0])
    vk = (m_(t_dur) ** 2) * (S0 ** 2 + (W * MU[:, 0] ** 2).sum() - (W @ MU[:, 0]) ** 2) + v_(t_dur)
    # SDE: N = 1000 adım, ızgara 1 -> t_dur
    ts_ = np.linspace(1.0, t_dur, 1001)
    x = XT.copy()
    r = np.random.default_rng(31)
    for k in range(1000):
        t, dt = ts_[k], ts_[k] - ts_[k + 1]
        b = beta(t)
        x = x + (0.5 * b * x + b * skor(x, t)) * dt + math.sqrt(b * dt) * r.standard_normal(x.shape)
    xo, _ = pf_rk45(XT.copy(), 1.0, t_dur)
    for ad, xx in (("ters SDE (EM)", x), ("ODE RK45", xo)):
        _, _, w1 = olcut(xx, ref_t, np.random.default_rng(1))
        print(f"{t_dur:7.3f}{ad:>16}{xx[:, 0].mean():9.4f}{tk:8.4f}{xx[:, 0].std():9.4f}{math.sqrt(vk):8.4f}"
              f"{w1:9.4f}{tv_hist(xx[:, 0], t_dur):9.4f}")
    print(f"{t_dur:7.3f}{'tam q_t örneği':>16}{ref_t[:, 0].mean():9.4f}{tk:8.4f}{ref_t[:, 0].std():9.4f}{math.sqrt(vk):8.4f}"
          f"{'-':>9}{tv_hist(ref_t[:, 0], t_dur):9.4f}")
