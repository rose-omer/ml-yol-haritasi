def kisitla(P):
    """Ham parametreler -> geçerli nicelikler. s = exp, o = sigmoid, renk = sigmoid, Σ = R S S^T R^T (2x2)."""
    s2 = torch.exp(2 * P["log_s"])                       # (N,2)  s^2
    c, sn = torch.cos(P["theta"]), torch.sin(P["theta"])
    a = c * c * s2[:, 0] + sn * sn * s2[:, 1] + EPS_GENISLET    # Σ11
    b = c * sn * (s2[:, 0] - s2[:, 1])                          # Σ12
    d = sn * sn * s2[:, 0] + c * c * s2[:, 1] + EPS_GENISLET    # Σ22
    det = a * d - b * b
    return dict(mu=P["mu"], S11=a, S12=b, S22=d, det=det,
                A=d / det, B=-b / det, C=a / det,                 # Σ^-1 = [[A,B],[B,C]]
                opak=torch.sigmoid(P["opak"]), renk=torch.sigmoid(P["renk"]))


def alfa_hesapla(K, px):
    """K: (N) Gauss, px: (P,2) piksel merkezleri -> α (N,P) = o exp(-q/2), q = d^T Σ^-1 d."""
    dx = px[None, :, 0] - K["mu"][:, 0:1]
    dy = px[None, :, 1] - K["mu"][:, 1:2]
    q = K["A"][:, None] * dx * dx + 2 * K["B"][:, None] * dx * dy + K["C"][:, None] * dy * dy
    return K["opak"][:, None] * torch.exp(-0.5 * q)
