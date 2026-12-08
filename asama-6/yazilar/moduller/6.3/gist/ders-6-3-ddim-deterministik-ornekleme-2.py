# ---------------------------------------------------------------- takvim ve katsayılar
def zaman_dizisi(S, tur="dogrusal"):
    """tau_0 = 0 < tau_1 < ... < tau_S = T. Doğrusal: ceil(T i / S); kare: ceil(T i^2 / S^2) (Ek D.2)."""
    i = np.arange(1, S + 1)
    tau = np.ceil(T * i / S) if tur == "dogrusal" else np.ceil(T * i ** 2 / S ** 2)
    tau = tau.astype(int)
    assert tau[-1] == T and np.all(np.diff(tau) > 0)
    return np.concatenate([[0], tau])


def sigma_eta(ab, ap, eta):
    """Makale (16): sigma = eta sqrt((1 - ap)/(1 - ab)) sqrt(1 - ab/ap)."""
    return eta * math.sqrt((1 - ap) / (1 - ab)) * math.sqrt(1 - ab / ap)


def adim_katsayilari(t, tp, kip):
    """x_tp = a0 x0_hat + ce eps_hat + sg z. kip: sayı (eta) ya da 'sapka' (DDPM ortalaması, sigma-şapka gürültüsü)."""
    ab, ap = AB[t], AB[tp]
    if kip == "sapka":
        s1 = sigma_eta(ab, ap, 1.0)                    # ortalama eta = 1'deki gibi
        sg = math.sqrt(1 - ab / ap) if tp > 0 else 0.0    # Ders 0009: t = 1'de gürültü yok
    else:
        s1 = sg = sigma_eta(ab, ap, kip)
    ce = math.sqrt(max(1 - ap - s1 ** 2, 0.0))
    return math.sqrt(ap), ce, sg
