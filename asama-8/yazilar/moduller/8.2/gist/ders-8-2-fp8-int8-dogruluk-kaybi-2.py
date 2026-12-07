def mxfp4(x, blok=32):
    """OCP MX: ortak ölçek X = 2^(floor(log2 amax) - emax_eleman), emax(E2M1) = 2; eleman E2M1."""
    x = x.reshape(-1, blok)
    amax = np.abs(x).max(1, keepdims=True)
    us = np.floor(np.log2(np.where(amax > 0, amax, 1.0))) - 2
    X = np.exp2(us)
    return (fp_yuvarla(x / X, E2M1) * X).ravel(), X.ravel()


def nvfp4(x, blok=16):
    """NVFP4: blok ölçeği E4M3 = FP8(amax_blok / 6 / s_t), tensör ölçeği s_t = amax / (6 * 448)."""
    s_t = np.abs(x).max() / (6.0 * 448.0)
    x = x.reshape(-1, blok)
    amax = np.abs(x).max(1, keepdims=True)
    s_b = fp_yuvarla(amax / 6.0 / s_t, E4M3) * s_t
    s_b = np.where(s_b > 0, s_b, 1.0)
    return (fp_yuvarla(x / s_b, E2M1) * s_b).ravel(), s_b.ravel()
