def isin_haritasi(K, R_cw, h, w):
    """d = R K^-1 p (normalleştirilmemiş): (h, w, 3). R_cw: kameradan dünyaya dönme."""
    v, u = np.mgrid[0:h, 0:w]
    p = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], -1).astype(np.float64)
    return p @ (R_cw @ np.linalg.inv(K)).T

def dlt_homografi(p, d):
    """d_i ~ H p_i (paralel): her çift için d x (H p) = 0'ın iki bağımsız satırı; SVD ile H.
    Piksel koordinatları önce ortalaması 0, ölçeği 1 olacak biçimde normalleştirilir (Hartley)."""
    mu = p[:, :2].mean(0)
    sc = np.sqrt(((p[:, :2] - mu) ** 2).sum(1).mean() / 2)
    T = np.array([[1 / sc, 0, -mu[0] / sc], [0, 1 / sc, -mu[1] / sc], [0, 0, 1.0]])
    pn = p @ T.T
    A = []
    for (x, y, _), (a, b, c) in zip(pn, d):
        A.append([0, 0, 0, -c * x, -c * y, -c, b * x, b * y, b])
        A.append([c * x, c * y, c, 0, 0, 0, -a * x, -a * y, -a])
    _, _, vt = np.linalg.svd(np.array(A))
    return vt[-1].reshape(3, 3) @ T

def rq(M):
    """M = K R (K üst üçgen, köşegeni pozitif, K[2,2] = 1; R dönme). OpenCV RQDecomp3x3 (Ders 0014 gibi)."""
    K, R = cv2.RQDecomp3x3(M)[1:3]
    S = np.diag(np.sign(np.diag(K)))
    K, R = K @ S, S @ R
    if np.linalg.det(R) < 0:
        K, R = -K, -R
    return K / K[2, 2], R
