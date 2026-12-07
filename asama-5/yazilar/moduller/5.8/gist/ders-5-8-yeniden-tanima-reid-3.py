class ReIDAg(nn.Module):
    """ResNet-50 (ImageNet) + GAP. stride1: layer4'ün adımı 1 (öznitelik haritası 8x4 -> 16x8). bnneck: ft -> BN -> fi -> FC (sapmasız)."""

    def __init__(self, n_sinif, stride1, bnneck):
        super().__init__()
        r = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        if stride1:
            r.layer4[0].conv2.stride = (1, 1)
            r.layer4[0].downsample[0].stride = (1, 1)
        self.govde = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.bnneck = bnneck
        self.bn = nn.BatchNorm1d(2048) if bnneck else None
        self.fc = nn.Linear(2048, n_sinif, bias=not bnneck) if n_sinif else None
        if self.fc is not None:
            nn.init.kaiming_normal_(self.fc.weight)
            if self.fc.bias is not None:
                nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        h = self.govde(x)
        ft = h.mean(dim=(2, 3)).float()
        fi = self.bn(ft) if self.bnneck else ft
        return ft, fi, (self.fc(fi) if self.fc is not None else None)


def egit(ad, T, guclu, stride1, bnneck, isinma, ls_eps, P=16, K=4, marj=0.3, lr0=3.5e-4, seed=0):
    """Kimlik kaybı (CE, isteğe bağlı yumuşatma) + üçlü kayıp (Ders 0030 batch_hard, Öklid, marj 0,3).
    bnneck=False: iki kayıp da aynı f üzerinde; bnneck=True: üçlü kayıp ft'de, kimlik kaybı fi'de."""
    tohum(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = ReIDAg(len(sozluk), stride1, bnneck).to(cihaz).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=lr0)
    kim_idx = [np.where(ye == c)[0] for c in range(len(sozluk))]
    uygun = [c for c in range(len(sozluk)) if len(kim_idx[c]) >= K]
    Xe_t = torch.from_numpy(Xe)
    gecmis = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train()
    for t in range(T):
        lr = lr_cizelge(t, T, lr0, isinma)
        for g in opt.param_groups:
            g["lr"] = lr
        kimlikler = rng.choice(uygun, P, replace=False)
        idx = np.concatenate([rng.choice(kim_idx[c], K, replace=False) for c in kimlikler])
        y = torch.from_numpy(np.repeat(np.arange(P), K)).to(cihaz)          # batch içi etiket (üçlü kayıp için yeter)
        yc = torch.from_numpy(ye[idx]).to(cihaz)                           # gerçek sınıf (kimlik kaybı için)
        x = artir(Xe_t[idx], gen, guclu)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ft, fi, logit = model(x)
        L_id = ce_yumusak(logit.float(), yc, ls_eps) if ls_eps > 0 else F.cross_entropy(logit.float(), yc)
        L_uc, aktif = batch_hard(F.normalize(ft, dim=1), y, marj, kok=True)
        L = L_id + L_uc
        opt.zero_grad(set_to_none=True)
        L.backward()
        opt.step()
        if t % 20 == 0 or t == T - 1:
            gecmis.append((t, lr, float(L_id), float(L_uc), float(aktif)))
    sn = time.time() - t0
    print(f"[{ad}] {T} adım, {sn:.0f} sn ({T * P * K / sn:.0f} görüntü/sn), tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
          f"son kayıp: kimlik {gecmis[-1][2]:.3f}, üçlü {gecmis[-1][3]:.3f}")
    return model, np.array(gecmis)
