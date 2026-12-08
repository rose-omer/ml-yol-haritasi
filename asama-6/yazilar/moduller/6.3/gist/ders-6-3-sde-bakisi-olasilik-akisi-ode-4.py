# ====================================================================== 3. Fokker-Planck
baslik("3. Fokker-Planck, ters-zaman SDE'si ve olasılık akışı ODE'si (2B karışımda sayısal denetim)")


def turev_alani(fn, x, h):
    """Merkezî farklarla grad ve Laplace; fn: (n,2) -> (n,). x: (n,2)."""
    g = np.zeros_like(x)
    lap = np.zeros(len(x))
    f0 = fn(x)
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        fp, fm = fn(x + e), fn(x - e)
        g[:, j] = (fp - fm) / (2 * h)
        lap += (fp - 2 * f0 + fm) / h ** 2
    return f0, g, lap


for (nokta, t) in (([0.5, -0.3], 0.4), ([2.0, 1.5], 0.1), ([-1.5, -2.5], 0.7)):
    x = np.array([nokta])
    h = 1e-3
    dtq = 1e-6
    sol = (q_pdf(x, t + dtq)[0] - q_pdf(x, t - dtq)[0]) / (2 * dtq)             # d q / d t
    q0, gq, lapq = turev_alani(lambda y: q_pdf(y, t), x, h)
    q0, gq, lapq = q0[0], gq[0], lapq[0]
    b = beta(t)
    # Fokker-Planck (makale (35)): -div(f q) + 0,5 g^2 Laplace q ; f = -0,5 b x, g^2 = b, d = 2
    div_fq = -0.5 * b * (2 * q0 + x[0] @ gq)
    fp_sag = -div_fq + 0.5 * b * lapq
    # Olasılık akışı: -div(f~ q), f~ = f - 0,5 g^2 skor  (makale (13), (37))
    def ft_q(y):
        return (-0.5 * b * y - 0.5 * b * skor(y, t)) * q_pdf(y, t)[:, None]
    div = 0.0
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        div += (ft_q(x + e)[0, j] - ft_q(x - e)[0, j]) / (2 * h)
    pf_sag = -div
    # Ters SDE'nin ileri-s yönlü FP'si (s = T - t): div((f - g^2 skor) q) + 0,5 g^2 Laplace q = - d q / d t
    def ft_rev(y):
        return (-0.5 * b * y - b * skor(y, t)) * q_pdf(y, t)[:, None]
    div_r = 0.0
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        div_r += (ft_rev(x + e)[0, j] - ft_rev(x - e)[0, j]) / (2 * h)
    ters_sag = div_r + 0.5 * b * lapq
    print(f"x = {nokta}, t = {t}: q = {q0:.6f}")
    print(f"  d q/dt (sonlu fark)                    = {sol:.6f}")
    print(f"  Fokker-Planck sağ taraf                = {fp_sag:.6f}")
    print(f"  olasılık akışı  -div(f~ q)             = {pf_sag:.6f}")
    print(f"  ters SDE: div((f - g^2 s) q) + g^2/2 Lap q = {ters_sag:.6f}   (= - d q/dt = {-sol:.6f})")
