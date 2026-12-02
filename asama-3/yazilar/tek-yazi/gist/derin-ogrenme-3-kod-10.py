def egit(theta, X, y, lr, batch, adim, rng, rho=0.0):
    """rho = 0: sıradan SGD. rho > 0: SAM (iki ileri-geri geçiş)."""
    theta = theta.copy(); n = len(y)
    for _ in range(adim):
        idx = np.arange(n) if batch >= n else rng.choice(n, batch, replace=False)
        _, g = kayip_gradyan(theta, X[idx], y[idx])           # 1. geçiş: w noktasında gradyan
        if rho > 0:
            eps = rho * g / (np.linalg.norm(g) + 1e-12)       # en kötü yön: rho * g / ||g||
            _, g = kayip_gradyan(theta + eps, X[idx], y[idx]) # 2. geçiş: w + eps noktasında gradyan
        theta -= lr * g                                       # güncelleme, 2. geçişin gradyanı ile
    return theta
