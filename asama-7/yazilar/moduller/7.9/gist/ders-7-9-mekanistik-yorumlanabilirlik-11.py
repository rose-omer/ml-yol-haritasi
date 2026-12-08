# ---------------------------------------------------------------------------
# Bölüm 9: Seyrek otokodlayıcı (SAE) — Ders 0008'in GPT'si
# ---------------------------------------------------------------------------
class SAE(nn.Module):
    """2309.08600 (1)-(4): c = ReLU(M x + b), x̂ = M^T c; M satırları birim norm; bağlı ağırlık."""

    def __init__(self, d, n, tohum=SEED):
        super().__init__()
        g = uretec(tohum)
        self.W = nn.Parameter(torch.randn(n, d, generator=g))
        self.b = nn.Parameter(torch.zeros(n))

    def M(self):
        return self.W / self.W.norm(dim=1, keepdim=True)

    def kodla(self, x):
        return F.relu(x @ self.M().T + self.b)

    def coz(self, c):
        return c @ self.M()


def sae_egit(x, d_hid, alfa, adim=6000, B=4096, lr=1e-3, tohum=SEED):
    sae = SAE(x.shape[1], d_hid, tohum).to(DEV)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    g = torch.Generator(device=DEV).manual_seed(tohum)
    kayit = []
    for a in range(adim):
        i = torch.randint(0, x.shape[0], (B,), device=DEV, generator=g)
        xb = x[i]
        c = sae.kodla(xb)
        xh = sae.coz(c)
        rec = (xb - xh).pow(2).sum(-1).mean()
        sp = c.abs().sum(-1).mean()
        kayip = rec + alfa * sp
        opt.zero_grad()
        kayip.backward()
        opt.step()
        if a % 500 == 0 or a == adim - 1:
            kayit.append((a, rec.item(), sp.item(), (c > 0).float().sum(-1).mean().item()))
    return sae, kayit


def bolum_sae():
    baslik("9. Seyrek otokodlayıcı (SAE): Ders 0008'in GPT'sinin artık akışında")
    g8 = import_module("0008_gpt")
    gpt = g8.yukle(aygit=DEV)
    gpt.eval()
    tok = g8.tokenizer_yukle()
    egit = np.fromfile(CIKTI / "0008_egitim.bin", dtype=np.uint16).astype(np.int64)
    dogr = np.fromfile(CIKTI / "0008_dogrulama.bin", dtype=np.uint16).astype(np.int64)
    T = 256
    KAT = 3                                                       # kayit[3] = 3. bloktan sonraki artık akış (6 bloktan ortası)
    d = gpt.cfg["d"]

    def pencere(ids):
        n = len(ids) // T
        return torch.from_numpy(ids[:n * T]).view(n, T)

    pe, pd = pencere(egit), pencere(dogr)

    @torch.no_grad()
    def akis(pen):
        cikti = []
        for i in range(0, len(pen), 64):
            kayit = []
            gpt(pen[i:i + 64].to(DEV), akis_kaydi=kayit)
            cikti.append(kayit[KAT].reshape(-1, d))
        return torch.cat(cikti)

    xe, xd = akis(pe), akis(pd)
    ort = xe.mean(0, keepdim=True)
    olcek = (xe - ort).pow(2).sum(-1).mean().sqrt()
    xe_n, xd_n = (xe - ort) / olcek, (xd - ort) / olcek
    print(f"GPT: {gpt.cfg}; artık akış kayit[{KAT}] (blok {KAT} çıkışı), d = {d}")
    print(f"eğitim vektörü {tuple(xe.shape)}, doğrulama {tuple(xd.shape)}; ortalama çıkarıldı, E||x||² = 1 olacak biçimde ölçeklendi (ölçek {olcek.item():.3f})")

    pd_dev = pd.to(DEV)

    @torch.no_grad()
    def ce(kanca=None):
        h = gpt.bloklar[KAT - 1].register_forward_hook(kanca) if kanca else None
        top, say = 0.0, 0
        for i in range(0, len(pd_dev), 64):
            x = pd_dev[i:i + 64]
            lg = gpt(x)
            top += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]).float(), x[:, 1:].reshape(-1), reduction="sum").item()
            say += x[:, 1:].numel()
        if h:
            h.remove()
        return top / say

    ce_temiz = ce()
    ce_ort = ce(lambda m, gi, ci: ort.view(1, 1, -1).expand_as(ci))
    print(f"doğrulama CE: temiz {ce_temiz:.4f} nat; artık akış ortalama vektörle değişince {ce_ort:.4f}")

    def degerlendir(sae, ad):
        with torch.no_grad():
            c = torch.cat([sae.kodla(xd_n[i:i + 8192]) for i in range(0, len(xd_n), 8192)])
            xh = sae.coz(c)
            mse = (xd_n - xh).pow(2).sum(-1).mean().item()
            l0 = (c > 0).float().sum(-1).mean().item()
            canli = torch.zeros(sae.W.shape[0], dtype=torch.bool, device=DEV)
            for i in range(0, len(xe_n), 16384):
                canli |= (sae.kodla(xe_n[i:i + 16384]) > 0).any(0)
        kanca = lambda m, gi, ci: (sae.coz(sae.kodla(((ci - ort) / olcek))) * olcek + ort)   # noqa: E731
        ce_s = ce(kanca)
        kurtarilan = (ce_ort - ce_s) / (ce_ort - ce_temiz)
        return dict(mse=mse, l0=l0, canli=int(canli.sum()), ce=ce_s, kurt=kurtarilan, c=c)

    n_hid = 4 * d
    print(f"SAE: d_hid = {n_hid} (R = 4), bağlı ağırlık, ReLU, satırları birim norm; 6000 adım, B = 4096, Adam 1e-3")
    print(f"{'α':>8}{'MSE':>9}{'L0':>8}{'canlı':>8}{'CE (SAE)':>10}{'kurtarılan':>12}{'süre':>8}")
    sweep = []
    for alfa in [3e-3, 1e-2, 3e-2, 1e-1]:
        t = time.time()
        sae, kayit = sae_egit(xe_n, n_hid, alfa)
        r = degerlendir(sae, alfa)
        sweep.append((alfa, sae, r, kayit))
        print(f"{alfa:>8.0e}{r['mse']:>9.4f}{r['l0']:>8.1f}{r['canli']:>8d}{r['ce']:>10.4f}{r['kurt']:>12.3f}{time.time() - t:>7.1f}s")
    # seçim kuralı: L0 <= 40 olan, kurtarılan en yüksek
    aday = [s for s in sweep if s[2]["l0"] <= 40] or sweep
    alfa, sae, r, kayit = max(aday, key=lambda s: s[2]["kurt"])
    print(f"seçilen α = {alfa:g} (kural: L0 ≤ 40 olanlar arasında en çok kayıp kurtaran)")
    kontrol("seçilen SAE: kurtarılan CE oranı > 0,5", r["kurt"] > 0.5, f"{r['kurt']:.3f}")
    print("seçilen SAE eğitim izi (adım, MSE, ||c||_1, L0):")
    for a, m, s_, l0 in kayit[::3] + [kayit[-1]]:
        print(f"  {a:>5d}  {m:.4f}  {s_:.3f}  {l0:.1f}")
    kontrol("satır normları 1", abs(sae.M().norm(dim=1) - 1).max().item() < 1e-5)

    # öznitelik yorumu
    c = r["c"]                                                    # (N, n_hid)
    ids = dogr[:len(c)]
    sikl = (c > 0).float().mean(0)
    maks = c.max(0).values
    canli = (sikl * len(c) >= 20).nonzero()[:, 0]
    print(f"doğrulamada ≥ 20 kez etkin öznitelik sayısı: {len(canli)} / {n_hid}")

    def saflik(a, k=20):
        """En büyük k etkinliğin en sık token'ının payı (token saflığı)."""
        v, i = a.topk(k, dim=0)
        out = []
        for j in range(a.shape[1]):
            t = np.bincount(ids[i[:, j].cpu().numpy()])
            out.append(t.max() / k)
        return np.array(out)

    sf = saflik(c[:, canli])
    nor = xd_n                                                    # standart taban: 384 nöron (pozitif uç)
    sn = saflik(nor)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=uretec(SEED)).to(DEV))
    sr = saflik(nor @ Q)
    print(f"token saflığı (en büyük 20 etkinlikte en sık token payı), ortalama: SAE öznitelikleri {sf.mean():.3f}; "
          f"standart taban (nöron) {sn.mean():.3f}; rastgele dönmüş taban {sr.mean():.3f}")
    print(f"saflığı ≥ 0,5 olan birim payı: SAE {np.mean(sf >= 0.5):.3f}; nöron {np.mean(sn >= 0.5):.3f}; rastgele {np.mean(sr >= 0.5):.3f}")

    # en güçlü öznitelikler: etkin sayısı ≥ 20 olanlar arasında en büyük maksimum etkinlik
    sira = canli[torch.argsort(-maks[canli])][:8]
    print("\nen güçlü 8 öznitelik (doğrulamadaki en büyük etkinliğe göre; ≥ 20 kez etkin):")
    for j in sira.tolist():
        v, i = c[:, j].topk(5)
        sayac = np.bincount(ids[c[:, j].topk(20).indices.cpu().numpy()])
        en = int(sayac.argmax())
        print(f"öznitelik {j}: maks {maks[j].item():.3f}, etkin payı {sikl[j].item():.4f}, "
              f"top-20'de en sık token {tok.decode([en])!r} ({sayac.max()}/20)")
        for val, p in zip(v.tolist(), i.tolist()):
            on = tok.decode(ids[max(0, p - 5):p].tolist())
            tk = tok.decode([int(ids[p])])
            son = tok.decode(ids[p + 1:p + 3].tolist())
            print(f"    {val:.3f}  {on!r} [{tk!r}] {son!r}")
    # bağlama duyarlı öznitelikler: token saflığı düşük, ama güçlü
    sfull = np.zeros(n_hid)
    sfull[canli.cpu().numpy()] = sf
    dusuk = [j for j in torch.argsort(-maks).tolist() if sfull[j] > 0 and sfull[j] <= 0.35 and sikl[j] * len(c) >= 20][:4]
    print(f"\ntoken saflığı ≤ 0,35 olan öznitelikler: {int(((sf <= 0.35)).sum())} / {len(sf)}; en güçlü 4'ü:")
    for j in dusuk:
        v, i = c[:, j].topk(5)
        print(f"öznitelik {j}: maks {maks[j].item():.3f}, etkin payı {sikl[j].item():.4f}, token saflığı {sfull[j]:.2f}")
        for val, p in zip(v.tolist(), i.tolist()):
            on = tok.decode(ids[max(0, p - 5):p].tolist())
            tk = tok.decode([int(ids[p])])
            son = tok.decode(ids[p + 1:p + 3].tolist())
            print(f"    {val:.3f}  {on!r} [{tk!r}] {son!r}")
    return sweep, (alfa, sae, r), (sf, sn, sr)
