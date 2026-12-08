def tahmin(x, P, F, Q):
    """x- = F x ; P- = F P F^T + Q."""
    return F @ x, F @ P @ F.T + Q


def guncelle(x, P, z, H, R, joseph=True, K=None):
    """Yenilik y = z - H x; S = H P H^T + R; K = P H^T S^-1; x+ = x + K y.
    joseph=True: P+ = (I-KH) P (I-KH)^T + K R K^T; False: P+ = (I-KH) P.
    K verilirse (en iyi olmayan kazanç) o kullanılır."""
    y = z - H @ x
    S = H @ P @ H.T + R
    if K is None:
        K = P @ H.T @ np.linalg.inv(S)
    I = np.eye(len(x), dtype=P.dtype)
    xn = x + K @ y
    if joseph:
        A = I - K @ H
        Pn = A @ P @ A.T + K @ R @ K.T
    else:
        Pn = (I - K @ H) @ P
    return xn, Pn, y, S, K
