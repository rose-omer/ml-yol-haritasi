def kuresel_maske(model, s):
    """Küresel büyüklük budaması: bütün budanabilir ağırlıkların en küçük s kesrini sil."""
    ps = budanabilir(model)
    tum = torch.cat([p.detach().abs().flatten() for _, p in ps])
    k = int(round(s * tum.numel()))
    if k == 0:
        return {ad: torch.ones_like(p) for ad, p in ps}
    esik = tum.kthvalue(k).values
    return {ad: (p.detach().abs() > esik).to(p.dtype) for ad, p in ps}
