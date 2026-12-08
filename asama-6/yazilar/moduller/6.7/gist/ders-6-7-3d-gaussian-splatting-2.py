def piksel(Xk):
    return np.stack([FX * Xk[..., 0] / Xk[..., 2], FY * Xk[..., 1] / Xk[..., 2]], -1)


def mc_cov(Sigma, N, tohum):
    r = np.random.default_rng(tohum)
    L = np.linalg.cholesky(Sigma)
    Xw = mu_w + r.standard_normal((N, 3)) @ L.T       # N(μ, Σ) örnekleri (dünya)
    uv = piksel(Xw @ W2.T + t2)
    return np.cov(uv.T), uv.mean(0)
