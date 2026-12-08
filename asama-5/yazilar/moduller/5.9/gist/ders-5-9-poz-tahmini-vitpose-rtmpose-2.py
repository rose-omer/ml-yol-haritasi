def simcc_etiket(mu_px, n_bin, k, sigma, tau=0.1, yumusat=True):
    """mu_px: giriş pikseli; kutu = mu_px * k. Gauss phi (en çok 1), sonra sıcaklıklı softmax (RTMPose denk. 3-5)."""
    r = np.arange(n_bin)
    phi = np.exp(-((mu_px * k) - r) ** 2 / (2 * sigma ** 2))
    if not yumusat:
        return phi
    e = np.exp(phi / tau - (phi / tau).max())
    return e / e.sum()

def oks(gt, dt, alan, sg):
    """gt, dt: (17, 3) (x, y, v); alan: s^2; sg: COCO sigma dizisi (k_i = 2 sigma_i)."""
    k = 2 * sg
    vis = gt[:, 2] > 0
    if vis.sum() == 0:
        return 0.0
    d2 = ((gt[:, :2] - dt[:, :2]) ** 2).sum(1)
    e = d2 / (2 * (alan + np.spacing(1)) * k ** 2)
    return float(np.exp(-e[vis]).mean())
