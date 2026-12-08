# ---------------------------------------------------------------------------
# Bölüm 8: Süperpozisyon oyuncağı
# ---------------------------------------------------------------------------
def oyuncak(S, n=5, m=2, adim=3000, tohum=0):
    """x ∈ [0,1]^n; her öznitelik 1-S olasılıkla etkin. x̂ = ReLU(W^T W x + b); önem 0,7^i."""
    g = uretec(tohum)
    W = nn.Parameter((torch.randn(m, n, generator=g) * 0.5).to(DEV))
    b = nn.Parameter(torch.zeros(n, device=DEV))
    imp = 0.7 ** torch.arange(n, device=DEV).float()
    opt = torch.optim.AdamW([W, b], lr=5e-3, weight_decay=0.0)
    gen = torch.Generator(device=DEV).manual_seed(tohum + 1)
    for a in range(adim):
        x = torch.rand(2048, n, device=DEV, generator=gen) * (torch.rand(2048, n, device=DEV, generator=gen) > S)
        xh = F.relu((x @ W.T) @ W + b)
        kayip = (imp * (x - xh).pow(2)).sum(-1).mean()
        opt.zero_grad()
        kayip.backward()
        opt.step()
    return W.detach(), b.detach(), kayip.item()


def elle_ornekler():
    """Süperpozisyon (3 öznitelik, 2 boyut) ve SAE (3 sözlük öğesi, 2 boyut) için elle hesaplanan örneklerin kodla doğrulaması."""
    a = torch.tensor([0.0, 2.0, 4.0]) * np.pi / 3                 # 0, 120, 240 derece
    W = torch.stack([a.cos(), a.sin()])                           # (2, 3): sütunlar birim vektör
    G = W.T @ W
    print("W^T W (3 öznitelik, 120 derece aralıklı):")
    print(np.array2string(G.numpy(), precision=3, suppress_small=True))
    for ad, x in [("x = (1, 0, 0)", [1.0, 0, 0]), ("x = (1, 1, 0)", [1.0, 1.0, 0])]:
        x = torch.tensor(x)
        h = W @ x
        xh = F.relu(W.T @ h)
        print(f"{ad}: h = Wx = {np.round(h.double().numpy(), 3).tolist()}; x̂ = ReLU(W^T h) = {np.round(xh.double().numpy(), 3).tolist()}; "
              f"hata² = {((x - xh) ** 2).sum().item():.4f}")
    M = torch.stack([a.cos(), a.sin()], 1)                        # (3, 2): satırlar birim vektör
    for ad, x in [("x = (0,6; 0)", [0.6, 0.0]), ("x = (0,1; 0,9)", [0.1, 0.9])]:
        x = torch.tensor(x)
        c = F.relu(M @ x)
        xh = c @ M
        rec = ((x - xh) ** 2).sum().item()
        l1 = c.abs().sum().item()
        print(f"SAE {ad}: c = {np.round(c.double().numpy(), 4).tolist()}; x̂ = {np.round(xh.double().numpy(), 4).tolist()}; "
              f"yeniden kurma = {rec:.4f}; ||c||_1 = {l1:.4f}; α = 0,1 ile kayıp = {rec + 0.1 * l1:.4f}")


def bolum_superpozisyon():
    baslik("8. Süperpozisyon oyuncağı: 5 öznitelik, 2 boyut")
    elle_ornekler()
    print()
    sonuc = []
    print(f"{'seyreklik S':>12}{'kayıp':>9}{'temsil edilen':>15}{'norm ||W_i||':>40}")
    for S in [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]:
        en_iyi = min((oyuncak(S, tohum=s) for s in range(6)), key=lambda r: r[2])
        W, b, kayip = en_iyi
        norm = W.norm(dim=0).cpu().numpy()
        say = int((norm > 0.5).sum())
        sonuc.append((S, say, norm))
        print(f"{S:>12.2f}{kayip:>9.4f}{say:>15d}   " + "  ".join(f"{x:.2f}" for x in norm))
    W, _, _ = min((oyuncak(0.95, tohum=s) for s in range(6)), key=lambda r: r[2])
    var = (W.norm(dim=0) > 0.5).nonzero()[:, 0]
    Wn = W[:, var] / W[:, var].norm(dim=0, keepdim=True)
    ac = np.degrees(np.arctan2(Wn[1].cpu().numpy(), Wn[0].cpu().numpy())) % 360
    print(f"S = 0,95: temsil edilen {len(var)} özniteliğin yön açıları (derece): {np.sort(np.round(ac, 1)).tolist()}")
    return sonuc
