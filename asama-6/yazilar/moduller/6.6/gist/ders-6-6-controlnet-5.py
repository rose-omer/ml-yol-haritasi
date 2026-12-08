def uret(taban, dn, xT, y, kosullar, S=20):
    """DDIM (eta = 0, Ders 0012, makale (12)), S adım. x_T: (n,1,28,28); y: etiketler (NULL = boş)."""
    x = xT.clone()
    n = len(x)
    ts = list(range(1000, 0, -1000 // S))
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0
        at, ap = ABAR_L[t - 1], (ABAR_L[tp - 1] if tp > 0 else 1.0)
        tt = torch.full((n,), t, device=x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
            e = eps_denetimli(taban, dn, x, tt, y, kosullar).float()
        x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
        x = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e
    return x
