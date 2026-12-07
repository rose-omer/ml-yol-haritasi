def sinus_konum(H, W, nf, temperature=10000.0, scale=2 * math.pi, eps=1e-6):
    """Çıktı (2*nf, H, W): önce y kanalları, sonra x kanalları (DETR §A.4, normalize=True)."""
    y = np.arange(1, H + 1, dtype=np.float64)[:, None] * np.ones((1, W))
    x = np.ones((H, 1)) * np.arange(1, W + 1, dtype=np.float64)[None, :]
    y = y / (H + eps) * scale
    x = x / (W + eps) * scale
    i = np.arange(nf)
    dim_t = temperature ** (2 * (i // 2) / nf)

    def kodla(e):
        a = e[:, :, None] / dim_t
        out = np.empty_like(a)
        out[:, :, 0::2] = np.sin(a[:, :, 0::2])
        out[:, :, 1::2] = np.cos(a[:, :, 1::2])
        return out

    pos = np.concatenate([kodla(y), kodla(x)], axis=2)
    return pos.transpose(2, 0, 1)
