def ham_dikkat(x, maske=None):
    """Q = K = V = x, tek kafa, öğrenilmiş izdüşüm yok: (..., n, d) -> (..., n, d). Maske: True = izin var."""
    s = x @ x.transpose(-1, -2) / math.sqrt(x.shape[-1])
    if maske is not None:
        s = s.masked_fill(~maske, float("-inf"))
    return torch.softmax(s, dim=-1) @ x


def mac_tam(f, s, d):
    n = f * s
    return 4 * n * d * d + 2 * n * n * d


def mac_ayrik(f, s, d):
    n = f * s
    return 8 * n * d * d + 2 * f * s * s * d + 2 * s * f * f * d
