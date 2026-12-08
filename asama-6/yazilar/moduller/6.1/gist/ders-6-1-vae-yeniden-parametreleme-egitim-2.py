# ---------------------------------------------------------------- yardımcılar
def mnist(cihaz):
    import torchvision
    x = {}
    for ad, egitim in (("egitim", True), ("test", False)):
        d = torchvision.datasets.MNIST(root=str(VERI), train=egitim, download=True)
        x[ad] = (d.data.float() / 255.0).unsqueeze(1).to(cihaz)    # N x 1 x 28 x 28, [0, 1]
        x[ad + "_y"] = d.targets.to(cihaz)
    return x


def egit(x_egitim, gizil, cihaz, epoch=10, beta=1.0, isinma_epoch=0, tohum=0, B=128, lr=1e-3):
    torch.backends.cudnn.deterministic = True     # aynı tohum -> aynı sayılar (GPU'da da)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(tohum)
    model = VAE(gizil).to(cihaz)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = x_egitim.shape[0]
    adim_epoch = N // B
    adim = 0
    for ep in range(epoch):
        sira = torch.randperm(N, device=cihaz)
        for i in range(adim_epoch):
            xb = x_egitim[sira[i * B:(i + 1) * B]]
            b = beta if isinma_epoch == 0 else beta * min(1.0, adim / (isinma_epoch * adim_epoch))
            L, _, _ = kayip(model, xb, b)
            opt.zero_grad(set_to_none=True)
            L.backward()
            opt.step()
            adim += 1
    return model.eval()


@torch.no_grad()
def degerlendir(model, x_test):
    """Test kümesinde görüntü başına: yeniden kurma (nat), KL (nat), -ELBO, etkin boyut sayısı."""
    torch.manual_seed(123)
    yk, kl, mus = 0.0, 0.0, []
    kl_boyut = torch.zeros(model.gizil, device=x_test.device)
    for i in range(0, x_test.shape[0], 1000):
        xb = x_test[i:i + 1000]
        logit, mu, ln_var = model(xb)
        yk += F.binary_cross_entropy_with_logits(logit, xb, reduction="sum").item()
        k = kl_kosegen(mu, ln_var)
        kl += k.sum().item()
        kl_boyut += k.sum(0)
        mus.append(mu)
    N = x_test.shape[0]
    mu = torch.cat(mus)
    etkin = int((mu.var(0) > 0.01).sum())          # Var_x(E_q[z_j]) > 0,01 olan boyut
    return yk / N, kl / N, (yk + kl) / N, etkin, (kl_boyut / N).cpu().numpy()
