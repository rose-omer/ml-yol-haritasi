def gri_kucuk(im, olcek):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if olcek > 1:
        g = cv2.resize(g, (g.shape[1] // olcek, g.shape[0] // olcek), interpolation=cv2.INTER_AREA)
    return g

def kamera_seyrek(g0, g1, kutu0, olcek):
    """Seyrek optik akış + RANSAC benzerlik dönüşümü. g0, g1: küçültülmüş gri kareler; kutu0: önceki karedeki
    tespit kutuları (tam çözünürlük, arka plan dışı sayılıp maskelenir). Dönüş: 2x3, tam çözünürlük pikseli."""
    maske = np.full(g0.shape, 255, np.uint8)
    for x1, y1, x2, y2 in np.asarray(kutu0).reshape(-1, 4) / olcek:
        maske[max(int(y1), 0):int(y2) + 1, max(int(x1), 0):int(x2) + 1] = 0
    kenar = max(2, int(0.02 * min(g0.shape)))
    maske[:kenar] = 0; maske[-kenar:] = 0; maske[:, :kenar] = 0; maske[:, -kenar:] = 0
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=1000, qualityLevel=0.01, minDistance=1, blockSize=3, mask=maske)
    if p0 is None or len(p0) < 10:
        return I23.copy()
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None)
    ok = st.ravel() == 1
    if ok.sum() < 10:
        return I23.copy()
    A, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if A is None:
        return I23.copy()
    A = A.astype(float); A[:, 2] *= olcek
    return A

def kamera_ecc(g0, g1, olcek):
    """ECC (enhanced correlation coefficient) ile Öklid (dönme + öteleme) dönüşümü; g0 şablon, g1 girdi:
    W, g0 koordinatını g1 koordinatına götürür (k-1 -> k)."""
    W = np.eye(2, 3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(g0, g1, W, cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), None, 5)
    except cv2.error:
        return I23.copy()
    W = W.astype(float); W[:, 2] *= olcek
    return W

def en_kucuk_kareler_benzerlik(P0, P1):
    """x' = a x - b y + tx ; y' = b x + a y + ty : (a, b, tx, ty) dogrusal en küçük kareler. Dönüş 2x3."""
    n = len(P0)
    M = np.zeros((2 * n, 4)); r = np.zeros(2 * n)
    M[0::2] = np.c_[P0[:, 0], -P0[:, 1], np.ones(n), np.zeros(n)]
    M[1::2] = np.c_[P0[:, 1], P0[:, 0], np.zeros(n), np.ones(n)]
    r[0::2], r[1::2] = P1[:, 0], P1[:, 1]
    a, b, tx, ty = np.linalg.lstsq(M, r, rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])
