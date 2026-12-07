# ====================================================================== 4. dilimli
baslik("4. Dilimli skor eşlemesi: Hutchinson izi")
print("v = (1,-1): v^T A v =", float(np.array([1, -1]) @ A @ np.array([1, -1])),
      "; v = (1,1):", float(np.array([1, 1]) @ A @ np.array([1, 1])))
tum = [np.array(v, dtype=float) for v in [(1, 1), (-1, -1), (1, -1), (-1, 1)]]
print("Rademacher v'nin dört işaretinde v^T A v:", [float(v @ A @ v) for v in tum],
      " ortalama =", float(np.mean([v @ A @ v for v in tum])), " tr A =", float(np.trace(A)))


class MLP(nn.Module):
    def __init__(self, d, gizli=256, derinlik=3):
        super().__init__()
        kat, g = [], d
        for _ in range(derinlik):
            kat += [nn.Linear(g, gizli), nn.SiLU()]
            g = gizli
        kat.append(nn.Linear(g, d))
        self.net = nn.Sequential(*kat)

    def forward(self, x):
        return self.net(x)


def tam_iz(f, x):
    """tr(grad s) tam: d geri geçiş. x: (B, d)."""
    x = x.clone().requires_grad_(True)
    y = f(x)
    iz = torch.zeros(x.shape[0])
    for i in range(x.shape[1]):
        g, = torch.autograd.grad(y[:, i].sum(), x, retain_graph=True)
        iz = iz + g[:, i]
    return iz


def dilimli_iz(f, x, v):
    """v^T (grad s) v: tek ileri kip geçişi (JVP). Rademacher v."""
    _, jv = torch.func.jvp(f, (x,), (v,))
    return (v * jv).sum(dim=1)


print("Jacobian izi: tam (d geri geçiş) ve dilimli (1 JVP); B = 64, 3 gizli katman (256)")
for d in (2, 16, 64, 256, 784):
    torch.manual_seed(1)
    f = MLP(d)
    xb = torch.randn(64, d)
    t0 = time.perf_counter()
    iz_tam = tam_iz(f, xb)
    t_tam = (time.perf_counter() - t0) * 1000
    K = 200 if d <= 64 else 50
    t0 = time.perf_counter()
    topl = torch.zeros(64)
    for _ in range(K):
        v = torch.randint(0, 2, (64, d)).float() * 2 - 1
        topl += dilimli_iz(f, xb, v)
    t_dil = (time.perf_counter() - t0) * 1000 / K
    ort_iz = topl / K
    hata = (ort_iz - iz_tam).abs().mean().item()
    print(f"  d = {d:>3}: geri geçiş sayısı {d:>3} / 1;  tam {t_tam:8.1f} ms, dilimli (tek v) {t_dil:7.2f} ms;"
          f"  |K={K} ortalama - tam| = {hata:.4f}  (|iz| ort. {iz_tam.abs().mean().item():.3f})")

# ====================================================================== 5. DSM
baslik("5. Gürültü giderici skor eşleme (DSM) ve açık skor eşleme farkı")
sg = 0.5
xt_ = 1.0
post_m = xt_ / (1 + sg ** 2)
post_v = sg ** 2 / (1 + sg ** 2)
print(f"x~ = {xt_}, sigma = {sg}: x|x~ ~ N({post_m:.4f}, {post_v:.4f});  "
      f"E[-(x~-x)/sigma^2 | x~] = {-(xt_ - post_m) / sg ** 2:.4f};  grad ln q = {-xt_ / (1 + sg ** 2):.4f}")
x = rng.standard_normal(3_000_000)
z = rng.standard_normal(3_000_000)
xt = x + sg * z
# koşullu ortalamayı x~ aralığında bin içi ortalamayla doğrula
dar = np.abs(xt - xt_) < 0.01
print(f"  Monte Carlo: x~ ≈ 1 (|x~-1|<0.01) bin içi E[-(x~-x)/sigma^2] = {np.mean(-(xt[dar] - x[dar]) / sg ** 2):.4f}  (n = {dar.sum()})")
const = 0.5 / sg ** 2 - 0.5 / (1 + sg ** 2)
print(f"sabit C = 1/(2 sigma^2) - 1/(2(1+sigma^2)) = {const:.4f}")
print("  a      DSM        ESM(q)     DSM - ESM   (s = -a x~)")
for a_ in (0.0, 0.4, 0.8, 1.2):
    s = -a_ * xt
    dsm = 0.5 * np.mean((s + (xt - x) / sg ** 2) ** 2)
    esm = 0.5 * np.mean((s + xt / (1 + sg ** 2)) ** 2)
    print(f"  {a_:<4} {dsm:10.4f} {esm:10.4f} {dsm - esm:10.4f}")
print("  kuram: DSM(a) = (a^2 + (1/sigma - a sigma)^2)/2; ESM(a) = (a - 0.8)^2 * 1.25/2")
