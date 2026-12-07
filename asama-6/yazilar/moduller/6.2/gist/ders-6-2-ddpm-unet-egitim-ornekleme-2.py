@torch.no_grad()
def ddpm_ornekle(model, n, beta, alfa, abar, uretec, cihaz, B=1000, izle=None):
    """DDPM Algoritma 2, sigma_t^2 = beta_t. izle: {t: liste} verilirse ilk örneğin x_t'si ve
    x0 kestirimi o t'lerde kaydedilir. Döndürür: n x 1 x 28 x 28, [-1, 1]'e kırpılmamış."""
    model.eval()
    T = len(beta)
    k1 = (beta / (1 - abar).sqrt()).tolist()               # beta_t / sqrt(1 - abar_t)
    k2 = (1 / alfa.sqrt()).tolist()                        # 1 / sqrt(alfa_t)
    sig = beta.sqrt().tolist()                             # sigma_t
    parcalar = []
    for i in range(0, n, B):
        m = min(B, n - i)
        x = torch.randn(m, 1, 28, 28, device=cihaz, generator=uretec)       # satır 1
        for t in range(T, 0, -1):                                           # satır 2
            z = torch.randn(x.shape, device=cihaz, generator=uretec) if t > 1 else None  # satır 3
            tt = torch.full((m,), t, device=cihaz)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(cihaz == "cuda")):
                eps = model(x, tt).float()
            if izle is not None and i == 0 and t in izle:
                x0_hat = (x[:1] - (1 - abar[t - 1]).sqrt().item() * eps[:1]) / abar[t - 1].sqrt().item()
                izle[t] = (x[:1].cpu(), x0_hat.cpu())
            x = k2[t - 1] * (x - k1[t - 1] * eps)                           # satır 4, ortalama
            if z is not None:
                x = x + sig[t - 1] * z                                      # satır 4, gürültü
        parcalar.append(x)
    return torch.cat(parcalar)


def ddpm_yukle(cihaz="cpu"):
    """0009_ddpm.pt'deki EMA ağırlıklarıyla UNet'i ve kayıt sözlüğünü döndürür."""
    kayit = torch.load(AGIRLIK, map_location=cihaz, weights_only=False)
    model = UNet(**kayit["ayar"]).to(cihaz)
    model.load_state_dict(kayit["durum"])
    model.eval()
    return model, kayit
