def cohen_kappa(a, b, C=None):
    """a, b: tamsayı etiket dizileri. kappa = (po - pe) / (1 - pe)."""
    a = np.asarray(a); b = np.asarray(b)
    C = C or int(max(a.max(), b.max())) + 1
    M = np.zeros((C, C))
    np.add.at(M, (a, b), 1)
    n = M.sum()
    po = np.trace(M) / n
    pe = (M.sum(1) * M.sum(0)).sum() / n ** 2
    return (po - pe) / (1 - pe), po, pe, M
