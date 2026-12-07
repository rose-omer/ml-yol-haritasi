def pts_bosluk(pts_idx, adim=1):
    """Kare indeks dizisinden (PTS / kare süresi) kayıp kare sayısı ve boşluk yerleri."""
    kayip, yerler = 0, []
    for a, b in zip(pts_idx[:-1], pts_idx[1:]):
        k = int(round((b - a) / adim)) - 1
        if k > 0:
            kayip += k
            yerler.append((a, k))
    return kayip, yerler
