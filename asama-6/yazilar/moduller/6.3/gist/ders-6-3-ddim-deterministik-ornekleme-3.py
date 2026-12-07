# ---------------------------------------------------------------- örnekleyici ve kodlayıcı
@torch.no_grad()
def eps_tahmin(model, x, t):
    tt = torch.full((len(x),), int(t), device=x.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(x.device.type == "cuda")):
        return model(x, tt).float()


@torch.no_grad()
def ornekle(model, xT, S, kip, gen=None, tur="dogrusal"):
    """DDIM güncellemesi (makale (12)) ve alt dizi (Ek C.1). Son adımda tp = 0: çıktı x0_hat."""
    tau = zaman_dizisi(S, tur)
    x = xT.clone()
    for i in range(S, 0, -1):
        t, tp = int(tau[i]), int(tau[i - 1])
        a0, ce, sg = adim_katsayilari(t, tp, kip)
        eps = eps_tahmin(model, x, t)
        x0h = (x - math.sqrt(1 - AB[t]) * eps) / math.sqrt(AB[t])            # (9)
        x = a0 * x0h + ce * eps
        if sg > 0:
            x = x + sg * torch.randn(x.shape, device=x.device, generator=gen)
    return x


@torch.no_grad()
def kodla(model, x0, S, tur="dogrusal"):
    """DDIM tersine çevirme: (13)'ün zamanda ileri Euler adımı; eps, adımın BAŞLANGIÇ noktasında (t_prev; t_prev = 0 ise t = 1)."""
    tau = zaman_dizisi(S, tur)
    x = x0.clone()
    for i in range(1, S + 1):
        tp, t = int(tau[i - 1]), int(tau[i])
        eps = eps_tahmin(model, x, max(tp, 1))
        x0h = (x - math.sqrt(1 - AB[tp]) * eps) / math.sqrt(AB[tp])
        x = math.sqrt(AB[t]) * x0h + math.sqrt(1 - AB[t]) * eps
    return x


def senk():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
