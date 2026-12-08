def ns_dikgen(G, adim=5, eps=1e-7):
    """Newton-Schulz beşinci derece yineleme (Muon katsayıları), float32."""
    X = G / (G.norm() + eps)
    tr = G.shape[0] > G.shape[1]
    if tr:
        X = X.T
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(adim):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X
