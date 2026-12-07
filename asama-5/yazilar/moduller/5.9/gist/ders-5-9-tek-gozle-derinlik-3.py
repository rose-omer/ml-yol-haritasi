def tahta_gt(gri):
    """Satranç tahtası düzleminden her piksel için GT derinlik (Z) ve mesafe; bölge dışı NaN."""
    ok, c = cv2.findChessboardCorners(gri, (9, 6))
    c = cv2.cornerSubPix(gri, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4))
    obj = np.array([[i, j, 0] for j in range(6) for i in range(9)], np.float64) * KARE
    _, rv, tv = cv2.solvePnP(obj, c, K_SA, DIST_SA)
    R, _ = cv2.Rodrigues(rv)
    t = tv.ravel()
    yeni, _ = cv2.projectPoints(obj, rv, tv, K_SA, DIST_SA)
    rms = float(np.sqrt(((yeni.reshape(-1, 2) - c.reshape(-1, 2)) ** 2).sum(1).mean()))
    kose = np.array([[-1, -1], [9, -1], [9, 6], [-1, 6]], float)    # 10x7 karelik desenin dış köşeleri
    kenar = []
    for a, b in zip(kose, np.roll(kose, -1, 0)):
        for u in np.linspace(0, 1, 40, endpoint=False):
            p = a + u * (b - a)
            kenar.append([p[0] * KARE, p[1] * KARE, 0.0])
    poly, _ = cv2.projectPoints(np.array(kenar), rv, tv, K_SA, DIST_SA)
    mask = np.zeros(gri.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(poly.reshape(-1, 2)).astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8)).astype(bool)
    vu = np.argwhere(mask)
    xn = cv2.undistortPoints(vu[:, ::-1].reshape(-1, 1, 2).astype(np.float64), K_SA, DIST_SA).reshape(-1, 2)
    ray = np.c_[xn, np.ones(len(xn))]
    n = R[:, 2]
    Z = (n @ t) / (ray @ n)
    Zh = np.full(gri.shape, np.nan)
    Mh = np.full(gri.shape, np.nan)
    Zh[mask] = Z
    Mh[mask] = Z * np.linalg.norm(ray, axis=1)
    return Zh, Mh, rms, t

def uc_hizalama(p, Z):
    """DA V2 çıktısı p (ters derinlik, ölçeksiz) ile GT Z: üç hizalama, AbsRel ve delta1."""
    d = 1.0 / Z
    s, t = hizala(p, d)
    Zs = np.minimum(1.0 / np.maximum(s * p + t, 1e-6), ZTAVAN)
    sz, tz = hizala(p, Z)
    Zz = np.clip(sz * p + tz, 1e-3, ZTAVAN)
    so = (p * d).sum() / (p * p).sum()
    Zo = np.minimum(1.0 / np.maximum(so * p, 1e-6), ZTAVAN)
    return (s, t), [(abs_rel(Zs, Z), delta1(Zs, Z)), (abs_rel(Zz, Z), delta1(Zz, Z)), (abs_rel(Zo, Z), delta1(Zo, Z))], Zs
