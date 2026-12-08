def lgm(R, K=4):
    """Çok ölçekli gradyan eşleme: sum_k mean(|dx R^k| + |dy R^k|); R hizalanmış artık, 2x2 ortalamayla küçülür."""
    top = 0.0
    for _ in range(K):
        top += np.abs(np.diff(R, axis=1)).mean() + np.abs(np.diff(R, axis=0)).mean()
        h, w = (R.shape[0] // 2) * 2, (R.shape[1] // 2) * 2
        R = R[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    return top

def artik(dh, d):
    s, t = hizala(dh, d)
    return s * dh + t - d
