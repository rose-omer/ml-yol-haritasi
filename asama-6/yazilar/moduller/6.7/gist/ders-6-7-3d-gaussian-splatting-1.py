def kovaryans(q, s):
    """Σ = R S S^T R^T (makale (6))."""
    R = kuat_R(q)
    M = R * np.asarray(s)[None, :]          # M = R S
    return M @ M.T


def jacobian(mu_k, fx, fy):
    """Kamera koordinatındaki ortalamada perspektif izdüşümün Jacobian'ı (2x3)."""
    x, y, z = mu_k
    return np.array([[fx / z, 0.0, -fx * x / z ** 2],
                     [0.0, fy / z, -fy * y / z ** 2]])


def izdusum_cov(Sigma, W, mu_k, fx, fy):
    """Σ' = J W Σ W^T J^T (makale (5)), 2x2."""
    J = jacobian(mu_k, fx, fy)
    U = J @ W
    return U @ Sigma @ U.T


def konik(S2):
    """2x2 kovaryansın tersi: (a, b, c) = (Σ'^-1)_11, _12, _22."""
    det = S2[0, 0] * S2[1, 1] - S2[0, 1] ** 2
    return S2[1, 1] / det, -S2[0, 1] / det, S2[0, 0] / det, det
