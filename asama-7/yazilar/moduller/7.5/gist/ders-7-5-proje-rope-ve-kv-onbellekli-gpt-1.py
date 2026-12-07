def rope_tablosu(T, dh, b=10000.0, yontem="temel", s=1.0):
    """cos ve sin tablosu (T, dh), yarı bölünmüş düzen. theta_i = b^(-2i/dh) (RoFormer (15)).
    PI (2306.15595 (4)): konum m -> m/s. NTK-aware (2309.00071 (19)): b' = b s^(dh/(dh-2))."""
    i2 = torch.arange(0, dh, 2, dtype=torch.float64)
    if yontem == "NTK":
        b = b * s ** (dh / (dh - 2))
    theta = b ** (-i2 / dh)
    m = torch.arange(T, dtype=torch.float64)
    if yontem == "PI":
        m = m / s
    aci = m[:, None] * theta[None, :]
    aci = torch.cat([aci, aci], dim=-1)
    return aci.cos().float(), aci.sin().float()
