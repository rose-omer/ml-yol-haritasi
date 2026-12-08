@torch.no_grad()
def kodla_coz(vae, u8, gen):
    """u8 (H, W, 3) -> (z_ort, z_ornek, geri_kurulan u8, kl_eleman_ort)."""
    x = torch.from_numpy(u8).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(CIHAZ)
    d = vae.encode(x).latent_dist
    z = d.sample(generator=gen)
    y = vae.decode(z).sample.clamp(-1, 1)
    r = ((y[0].permute(1, 2, 0).cpu().float() + 1) * 127.5).round().clamp(0, 255).byte().numpy()
    kl = (0.5 * (d.mean ** 2 + d.var - 1 - d.logvar)).mean().item()
    return d.mean.cpu(), z.cpu(), r, kl
