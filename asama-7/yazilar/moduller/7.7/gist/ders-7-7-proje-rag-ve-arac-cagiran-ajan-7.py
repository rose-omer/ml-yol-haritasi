def se_clt(s):
    """Ders 0023, Denklem (1): SE = sqrt(Var(s) / n), Var 1/(n-1) ile."""
    s = np.asarray(s, float)
    return float(math.sqrt(s.var(ddof=1) / len(s)))


def se_kume(s, kume):
    """Denklem (4): SE_küme^2 = SE_CLT^2 + (1/n^2) sum_c sum_i sum_{j != i} (s_ic - sbar)(s_jc - sbar)."""
    s, kume = np.asarray(s, float), np.asarray(kume)
    d, n = s - s.mean(), len(s)
    caprazlar = sum(d[kume == c].sum() ** 2 - (d[kume == c] ** 2).sum() for c in np.unique(kume))
    return float(math.sqrt(se_clt(s) ** 2 + caprazlar / n ** 2))


def se_esli(a, b):
    """Denklem (7): fark üzerinde SE."""
    return se_clt(np.asarray(a, float) - np.asarray(b, float))


def se_esli_kume(a, b, kume):
    """Denklem (8): SE = (1/n) sqrt(sum_c (sum_i (d_ic - dbar))^2)."""
    d, kume = np.asarray(a, float) - np.asarray(b, float), np.asarray(kume)
    d = d - d.mean()
    return float(math.sqrt(sum(d[kume == c].sum() ** 2 for c in np.unique(kume))) / len(d))


def wilson(k, n, z=1.96):
    p = k / n
    mer = (p + z * z / (2 * n)) / (1 + z * z / n)
    yari = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return mer - yari, mer + yari


def mcnemar(a, b):
    """Tam iki yönlü McNemar: uyuşmayan çiftlerde binom(0,5) ile."""
    x = int(sum(bool(p) and not q for p, q in zip(a, b)))
    y = int(sum(bool(q) and not p for p, q in zip(a, b)))
    n = x + y
    if n == 0:
        return x, y, 1.0
    return x, y, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)
