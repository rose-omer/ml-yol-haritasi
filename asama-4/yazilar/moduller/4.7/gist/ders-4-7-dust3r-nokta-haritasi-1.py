def procrustes(A, B, w=None, olcek=True):
    """min_{s,R,t} sum_i w_i ||s R a_i + t - b_i||^2 (kapalı biçim, SVD).

    A, B: (n, 3) karşılıklı noktalar. w: (n,) negatif olmayan ağırlık.
    Döner: s (ölçek), R (3x3, det = +1), t (3,).
    """
    w = np.ones(len(A)) if w is None else np.asarray(w, float)
    mu_a = w @ A / w.sum()                          # ağırlıklı ağırlık merkezleri
    mu_b = w @ B / w.sum()
    Ac, Bc = A - mu_a, B - mu_b
    H = (Bc * w[:, None]).T @ Ac                    # sum_i w_i b~_i a~_i^T
    U, S, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(U @ Vt) > 0 else -1.0  # yansıma düzeltmesi
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (w @ (Ac ** 2).sum(1))) if olcek else 1.0
    t = mu_b - s * R @ mu_a
    return s, R, t
