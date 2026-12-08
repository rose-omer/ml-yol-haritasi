def yapistir(p, kutu, H, W):
    """p (m,m) olasılık maskesi, kutu (x0,y0,x1,y1) sürekli. (H,W) olasılık haritası.
    Çıkış piksel merkezi (x+0.5) kutuya oranlanır: u = (x+0.5-x0)/(x1-x0)*m - 0.5; çift doğrusal; kutu dışı 0.
    Maske 1 piksel sıfır dolguyla genişletilir (torchvision ile aynı fikir)."""
    m = p.shape[0]
    x0, y0, x1, y1 = [float(v) for v in kutu]
    pp = np.zeros((m + 2, m + 2), np.float64)
    pp[1:-1, 1:-1] = p
    cik = np.zeros((H, W), np.float64)
    xa, xb = max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), W)
    ya, yb = max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), H)
    if xb <= xa or yb <= ya:
        return cik
    xs = np.arange(xa, xb) + 0.5
    ys = np.arange(ya, yb) + 0.5
    ux = (xs - x0) / (x1 - x0) * m - 0.5 + 1       # dolgulu dizide konum
    uy = (ys - y0) / (y1 - y0) * m - 0.5 + 1
    icx = (xs >= x0) & (xs <= x1)
    icy = (ys >= y0) & (ys <= y1)
    ix0 = np.clip(np.floor(ux).astype(int), 0, m)
    iy0 = np.clip(np.floor(uy).astype(int), 0, m)
    fx = np.clip(ux - ix0, 0, 1)
    fy = np.clip(uy - iy0, 0, 1)
    v = (pp[np.ix_(iy0, ix0)] * np.outer(1 - fy, 1 - fx) + pp[np.ix_(iy0, ix0 + 1)] * np.outer(1 - fy, fx)
         + pp[np.ix_(iy0 + 1, ix0)] * np.outer(fy, 1 - fx) + pp[np.ix_(iy0 + 1, ix0 + 1)] * np.outer(fy, fx))
    v = v * np.outer(icy, icx)
    cik[ya:yb, xa:xb] = v
    return cik
