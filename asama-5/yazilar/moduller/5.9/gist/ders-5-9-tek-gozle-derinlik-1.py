def hizala(dh, d, w=None):
    """min_{s,t} sum_i w_i (s dh_i + t - d_i)^2 kapalı çözümü (normal denklemler).

    s = kov(dh, d) / var(dh),  t = ort(d) - s ort(dh). w: geçerlilik maskesi ya da ağırlık."""
    dh = np.asarray(dh, float).ravel()
    d = np.asarray(d, float).ravel()
    w = np.ones_like(dh) if w is None else np.asarray(w, float).ravel()
    sw = w.sum()
    mx, my = (w * dh).sum() / sw, (w * d).sum() / sw
    vxx = (w * (dh - mx) ** 2).sum()
    vxy = (w * (dh - mx) * (d - my)).sum()
    s = vxy / vxx if vxx > 0 else np.nan
    return s, my - s * mx

def hizala_det(dh, d):
    """Aynı çözüm, normal denklemlerin determinantlı biçimi (elle örnek için)."""
    n = len(dh)
    sx, sy, sxx, sxy = dh.sum(), d.sum(), (dh * dh).sum(), (dh * d).sum()
    det = n * sxx - sx ** 2
    return (n * sxy - sx * sy) / det, (sxx * sy - sx * sxy) / det, (n, sx, sy, sxx, sxy, det)

def ssi_kayip(dh, d, w=None):
    """Ölçek ve kaymaya değişmez kayıp: hizalamadan sonra 1/(2M) sum r^2."""
    s, t = hizala(dh, d, w)
    r = s * np.ravel(dh) + t - np.ravel(d)
    w = np.ones_like(r) if w is None else np.ravel(w)
    return (w * r * r).sum() / (2 * w.sum())

def hizala_medmad(dh, d):
    """Dayanıklı hizalama: ortanca ve ortalama mutlak sapma ile normalleştir (MiDaS tarzı)."""
    dh, d = np.ravel(dh), np.ravel(d)
    md, mh = np.median(d), np.median(dh)
    s = np.abs(d - md).mean() / np.abs(dh - mh).mean()
    return s, md - s * mh

def ssi_kayip_torch(dh, d, kapali_grad=True):
    """torch sürümü: (s, t) hesabı grafın içinde (kapali_grad=True) ya da kopuk (False)."""
    mx, my = dh.mean(), d.mean()
    s = ((dh - mx) * (d - my)).sum() / ((dh - mx) ** 2).sum()
    t = my - s * mx
    if not kapali_grad:
        s, t = s.detach(), t.detach()
    return ((s * dh + t - d) ** 2).mean() / 2
