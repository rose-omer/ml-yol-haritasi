SONUC["Langevin, sigma=0.1 skoru"] = (xK, olcut(xK, ref, np.random.default_rng(5)))

# ====================================================================== 8. NCSN eğitimi
baslik("8. Skor ağı: gürültü giderici skor eşleme ile eğitim")


class SkorAgi(nn.Module):
    """s_theta(x, sigma) = f([x/5, ln sigma]) / sigma  (NCSN: çıktı sigma'ya bölünür)."""
    def __init__(self, gizli=256, derinlik=4):
        super().__init__()
        kat, g = [], 3
        for _ in range(derinlik):
            kat += [nn.Linear(g, gizli), nn.SiLU()]
            g = gizli
        kat.append(nn.Linear(g, 2))
        self.net = nn.Sequential(*kat)

    def forward(self, x, sigma):
        """x: (B,2), sigma: (B,) ya da skaler."""
        sigma = sigma.expand(x.shape[0]) if sigma.ndim == 0 else sigma
        girdi = torch.cat([x / 5.0, torch.log(sigma)[:, None]], dim=1)
        return self.net(girdi) / sigma[:, None]


SIG_T = torch.tensor(sigmalar, dtype=torch.float32)
ag = SkorAgi()
print(f"parametre sayısı: {sum(p.numel() for p in ag.parameters())}")
ADIM, B = 20000, 1024
opt = torch.optim.Adam(ag.parameters(), lr=1e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADIM)
gt = torch.Generator().manual_seed(7)
kayip_dizi = np.zeros(ADIM)
t0 = time.perf_counter()
for it in range(ADIM):
    # karışım ağırlığı: P(k=1) = 0.8
    k = (torch.rand(B, generator=gt) < 0.8).long()
    x0 = torch.tensor(MERKEZ, dtype=torch.float32)[k] + torch.randn(B, 2, generator=gt)
    i = torch.randint(0, L, (B,), generator=gt)
    sg_b = SIG_T[i]
    z = torch.randn(B, 2, generator=gt)
    xt = x0 + sg_b[:, None] * z
    s = ag(xt, sg_b)
    # lambda(sigma) = sigma^2:  0.5 || sigma s + z ||^2   (NCSN (5)-(6))
    kayip = 0.5 * ((sg_b[:, None] * s + z) ** 2).sum(1).mean()
    opt.zero_grad(set_to_none=True)
    kayip.backward()
    opt.step()
    sch.step()
    kayip_dizi[it] = kayip.item()
    if (it + 1) % 4000 == 0:
        print(f"  adım {it + 1:>5}  son 500 adımın ortalama kaybı = {kayip_dizi[it - 499:it + 1].mean():.4f}")
sure = time.perf_counter() - t0
print(f"eğitim süresi: {sure:.1f} sn ({sure / ADIM * 1000:.2f} ms/adım)")
ag.eval()

# --- değerlendirme: öğrenilen skor / analitik skor
print("\nÖğrenilen skor ve analitik skor (sigma_i başına, taze örneklerle):")
print("  i   sigma   DSM(theta)  ESM(theta)  DSM-ESM  sabit    ESM(rastgele)  DSM-ESM(rastgele)  NMSE yüksek  NMSE düşük")
ag0 = SkorAgi()      # eğitilmemiş, rastgele ağ
tr = np.random.default_rng(99)
grid = tr.uniform(-8, 8, (20000, 2))
GRID_SONUC = []
for i, sg_ in enumerate(sigmalar):
    n = 200000
    x0 = karisim_ornek(n, tr)
    z = tr.standard_normal((n, 2))
    xt = x0 + sg_ * z
    xt_t = torch.tensor(xt, dtype=torch.float32)
    with torch.no_grad():
        s_th = ag(xt_t, torch.tensor(float(sg_))).numpy().astype(np.float64)
        s_0 = ag0(xt_t, torch.tensor(float(sg_))).numpy().astype(np.float64)
    s_dog = analitik_skor(xt, sg_)
    dsm = 0.5 * np.mean(np.sum((s_th + z / sg_) ** 2, axis=1))
    esm = 0.5 * np.mean(np.sum((s_th - s_dog) ** 2, axis=1))
    dsm0 = 0.5 * np.mean(np.sum((s_0 + z / sg_) ** 2, axis=1))
    esm0 = 0.5 * np.mean(np.sum((s_0 - s_dog) ** 2, axis=1))
    sabit_ = 0.5 * 2 / sg_ ** 2 - 0.5 * np.mean(np.sum(s_dog ** 2, axis=1))
    # yüksek / düşük yoğunluk bölgesi: uniform ızgara noktalarında normalleştirilmiş MSE
    lq = ln_q_2b(grid, sg_)
    dusuk = lq < np.log(1e-4 * np.exp(ln_q_2b(MERKEZ[1:2], sg_)[0]))
    yuksek = lq > np.log(0.1 * np.exp(ln_q_2b(MERKEZ[1:2], sg_)[0]))
    with torch.no_grad():
        s_gr = ag(torch.tensor(grid, dtype=torch.float32), torch.tensor(float(sg_))).numpy().astype(np.float64)
    sg_gr = analitik_skor(grid, sg_)

    def nmse(m):
        return float(np.sum((s_gr[m] - sg_gr[m]) ** 2) / np.sum(sg_gr[m] ** 2)) if m.sum() > 20 else float("nan")
    GRID_SONUC.append((nmse(yuksek), nmse(dusuk), int(yuksek.sum()), int(dusuk.sum())))
    print(f"  {i + 1:>2} {sg_:7.4f} {dsm:10.4f} {esm:10.5f} {dsm - esm:8.4f} {sabit_:8.4f} "
          f"{esm0:12.4f} {dsm0 - esm0:12.4f}   {GRID_SONUC[-1][0]:9.4f} {GRID_SONUC[-1][1]:10.4f}")
print("  (DSM - ESM sütunu sabit sütununa eşittir: ağdan bağımsız; rastgele ağda da aynı sabit.)")
print("  NMSE = sum||s_theta - s||^2 / sum||s||^2 ızgara [-8,8]^2; yüksek: q >= 0.1 tepe, düşük: q < 1e-4 tepe.")
