@torch.no_grad()
def dongu(tok, te, unet, vae, sch, lat0, adim=25, w=7.5, kanca=None):
    """pipeline çağırmadan: metin -> CFG'li U-Net -> DDIM (eta=0) -> /0,18215 -> kod çözücü."""
    cond, ids = metin_gom(tok, te, ISTEM)
    unc, _ = metin_gom(tok, te, "")
    gom = torch.cat([unc, cond])
    sch.set_timesteps(adim)
    abar = sch.alphas_cumprod
    z = lat0.clone()                                           # fp16, N(0, I) (DDIM'de init_noise_sigma = 1)
    adim_t = sch.config.num_train_timesteps // adim
    fark = []
    for t in sch.timesteps.tolist():
        e = unet(torch.cat([z, z]), torch.tensor([t, t], device=CIHAZ), encoder_hidden_states=gom).sample
        eu, ec = e.chunk(2)
        e = eu + w * (ec - eu)                                 # Ders 0014: CFG birleşimi
        a = float(abar[t])
        ap = float(abar[t - adim_t]) if t - adim_t >= 0 else float(abar[0])   # set_alpha_to_one = False
        x0 = (z - math.sqrt(1 - a) * e) / math.sqrt(a)         # Ders 0012 (9)
        z_yeni = math.sqrt(ap) * x0 + math.sqrt(1 - ap) * e    # Ders 0012 (12), eta = 0
        if kanca is not None:
            z_ref = sch.step(e, t, z).prev_sample
            fark.append((z_yeni - z_ref).abs().max().item())
        z = z_yeni
    img = vae.decode(z / OLCEK).sample
    return z, img, fark, ids
