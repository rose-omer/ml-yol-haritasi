def kestirici_varyans(model, x, R=4000, parca=500):
    """Yeniden kurma terimi f(z) = ln p(x|z)'nin (mu, s = ln sigma^2)'ye göre gradyanı.
    Her görüntü ve her boyut için R bağımsız tek örnekli kestirim.
    Döndürür: sözlük, her biri R x B x J tensör."""
    with torch.no_grad():
        mu, ln_var = model.kodla(x)
    sigma = torch.exp(0.5 * ln_var)
    B, J = mu.shape
    xr = x.unsqueeze(0)

    def f_ve_grad(eps):
        z = (mu + sigma * eps).detach().requires_grad_(True)          # Rp x B x J
        logit = model.coz(z.reshape(-1, J)).reshape(eps.shape[0], B, 1, 28, 28)
        f = -F.binary_cross_entropy_with_logits(logit, xr.expand_as(logit),
                                                reduction="none").sum((2, 3, 4))   # Rp x B
        gz, = torch.autograd.grad(f.sum(), z)       # her z bağımsız: toplamın gradyanı = örnek başına gradyan
        return f.detach(), gz

    # taban çizgisi b(x) = E_q[f]: ayrı ve bağımsız 1000 örnekten
    with torch.no_grad():
        eps0 = torch.randn(1000, B, J, device=x.device)
        z0 = mu + sigma * eps0
        logit0 = model.coz(z0.reshape(-1, J)).reshape(1000, B, 1, 28, 28)
        taban = -F.binary_cross_entropy_with_logits(
            logit0, xr.expand_as(logit0), reduction="none").sum((2, 3, 4)).mean(0)   # B

    sonuc = {k: [] for k in ("rep_mu", "rep_s", "rf_mu", "rf_s", "rfb_mu", "rfb_s")}
    for _ in range(R // parca):
        eps = torch.randn(parca, B, J, device=x.device)
        f, gz = f_ve_grad(eps)
        fe = f.unsqueeze(-1)
        sonuc["rep_mu"].append(gz)                                  # dz/dmu = 1
        sonuc["rep_s"].append(gz * eps * 0.5 * sigma)               # dz/ds = sigma*eps/2
        sonuc["rf_mu"].append(fe * eps / sigma)                     # d ln q / dmu = eps/sigma
        sonuc["rf_s"].append(fe * (eps ** 2 - 1) / 2)               # d ln q / ds = (eps^2-1)/2
        fb = fe - taban.view(1, B, 1)
        sonuc["rfb_mu"].append(fb * eps / sigma)
        sonuc["rfb_s"].append(fb * (eps ** 2 - 1) / 2)
    return {k: torch.cat(v) for k, v in sonuc.items()}
