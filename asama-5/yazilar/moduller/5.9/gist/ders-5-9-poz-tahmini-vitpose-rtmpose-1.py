def gauss_hedef(mu, h, w, sigma, yuvarla=False):
    """mu=(x, y) ısı haritası koordinatında (ondalık olabilir); (h, w) Gauss hedef."""
    mu = np.round(mu) if yuvarla else np.asarray(mu, dtype=np.float64)
    ys, xs = np.mgrid[0:h, 0:w]
    return np.exp(-((xs - mu[0]) ** 2 + (ys - mu[1]) ** 2) / (2 * sigma ** 2))

def ceyrek_coz(hm):
    """Argmax + komşu farkının işaretine doğru çeyrek piksel (klasik sezgisel düzeltme)."""
    x, y = argmax_coz(hm)
    xi, yi = int(x), int(y)
    h, w = hm.shape
    if 0 < xi < w - 1:
        x += 0.25 * np.sign(hm[yi, xi + 1] - hm[yi, xi - 1])
    if 0 < yi < h - 1:
        y += 0.25 * np.sign(hm[yi + 1, xi] - hm[yi - 1, xi])
    return x, y

def log_parabol_1d(a, b, c):
    """Tepe b, komşular a (sol) ve c (sağ); ln h parabolünün tepe kayması (Gauss için tam)."""
    la, lb, lc = np.log(max(a, 1e-3)), np.log(max(b, 1e-3)), np.log(max(c, 1e-3))
    pay = la - lc
    payda = 2 * (la - 2 * lb + lc)
    return pay / payda if payda != 0 else 0.0

def dark_coz(hm, bulaniklastir=False, sigma_b=0.8, yaricap=5, zirve=None):
    """ln h için 2B Taylor açılımı: d = -H^-1 g. HF ViTPose son işlemiyle aynı adımlar (bulanıklaştırma isteğe bağlı)."""
    if zirve is None:
        zirve = argmax_coz(hm)
    h = gaussian_filter(hm, sigma=sigma_b, radius=(yaricap, yaricap), axes=(0, 1)) if bulaniklastir else hm
    lg = np.log(np.clip(h, 0.001, 50))
    lg = np.pad(lg, 1, mode="edge")
    x, y = int(zirve[0]), int(zirve[1])
    xp, yp = x + 1, y + 1
    ix1, ix_ = lg[yp, xp + 1], lg[yp, xp - 1]
    iy1, iy_ = lg[yp + 1, xp], lg[yp - 1, xp]
    i0 = lg[yp, xp]
    g = np.array([0.5 * (ix1 - ix_), 0.5 * (iy1 - iy_)])
    dxx = ix1 - 2 * i0 + ix_
    dyy = iy1 - 2 * i0 + iy_
    dxy = 0.5 * (lg[yp + 1, xp + 1] - ix1 - iy1 + 2 * i0 - ix_ - iy_ + lg[yp - 1, xp - 1])
    H = np.array([[dxx, dxy], [dxy, dyy]]) + np.finfo(np.float32).eps * np.eye(2)
    d = -np.linalg.inv(H) @ g
    return float(zirve[0] + d[0]), float(zirve[1] + d[1])
