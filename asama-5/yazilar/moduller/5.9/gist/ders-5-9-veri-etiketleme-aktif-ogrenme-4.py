def softmax_np(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def en_dusuk_guven(p):
    return 1 - p.max(-1)


def marj(p):
    q = np.sort(p, -1)
    return q[..., -1] - q[..., -2]          # küçük = belirsiz


def entropi(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)
