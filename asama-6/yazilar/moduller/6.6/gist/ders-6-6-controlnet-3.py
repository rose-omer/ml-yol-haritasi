def kodlayici(m, h, e):
    """UNet'in kodlayıcısı ve orta bloğu: (orta çıktı, atlama listesi). Ders 0009 forward'unun aynısı."""
    atl = []
    for blok in m.asagi:
        if isinstance(blok, nn.ModuleList):
            h = blok[1](blok[0](h, e))
            atl.append(h)
        else:
            h = blok(h)
    h = m.orta[2](m.orta[1](m.orta[0](h, e)), e)
    return h, atl


def cozucu(m, h, atl, e):
    atl = list(atl)
    for blok in m.yukari:
        if isinstance(blok, nn.ModuleList):
            h = blok[1](blok[0](torch.cat([h, atl.pop()], dim=1), e))
        else:
            h = blok(h)
    return m.cikis(h)


def ileri_taban(m, x, t, y, ek_atl=None, ek_orta=None):
    """Taban ağın ileri geçişi; ControlNet çıktıları atlama bağlantılarına ve orta bloğa EKLENİR (makale §3.2)."""
    e = gom(m, t, y)
    with torch.no_grad():
        h, atl = kodlayici(m, m.giris(x), e)
    if ek_atl is not None:
        atl = [a + r for a, r in zip(atl, ek_atl)]
        h = h + ek_orta
    return cozucu(m, h, atl, e)
