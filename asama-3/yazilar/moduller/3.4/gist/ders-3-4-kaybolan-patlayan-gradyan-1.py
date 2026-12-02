import numpy as np

# ---------- etkinleştirme fonksiyonları: (ileri, türev) ; türev h = phi(z) üzerinden hesaplanır ----------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

ETKIN = {
    "sigmoid": (sigmoid, lambda z, h: h * (1 - h)),                    # sigma' = sigma (1 - sigma)
    "tanh":    (np.tanh, lambda z, h: 1 - h * h),                      # tanh' = 1 - tanh^2
    "relu":    (lambda z: np.maximum(z, 0.0), lambda z, h: (z > 0).astype(float)),
}


def derin_mlp(etkin, std_carpani, katman=50, n=100, batch=256, sinif=10, seed=0):
    """katman gizli katmanlı (genişlik n) MLP kurar; W ~ N(0, (std_carpani^2) / n).
    Döndürür: aktivasyon std'leri, gradyan normları (her katman), son kayıp."""
    rng = np.random.default_rng(seed)
    f, df = ETKIN[etkin]
    X = rng.normal(size=(batch, n))                                    # girdi: N(0, 1)
    y = rng.integers(0, sinif, batch)                                  # rastgele etiketler
    W = [rng.normal(size=(n, n)) * std_carpani / np.sqrt(n) for _ in range(katman)]
    Wc = rng.normal(size=(n, sinif)) * std_carpani / np.sqrt(n)        # çıkış katmanı

    # --- ileri geçiş: her katmanın girdisini ve çıktısını sakla ---
    H = [X]; Z = []
    for Wl in W:
        z = H[-1] @ Wl                                                 # (batch, n)
        Z.append(z); H.append(f(z))
    logit = H[-1] @ Wc
    logit = logit - logit.max(1, keepdims=True)                        # kararlı softmax
    p = np.exp(logit); p /= p.sum(1, keepdims=True)
    kayip = -np.log(p[np.arange(batch), y] + 1e-300).mean()

    # --- geri geçiş: dL/dz = (p - y) / batch  (Ders 7) ---
    dz = p.copy(); dz[np.arange(batch), y] -= 1; dz /= batch
    g = dz @ Wc.T                                                      # dL/dh_katman
    gW = [None] * katman; gH = [None] * katman
    for l in range(katman - 1, -1, -1):
        gH[l] = g                                                      # dL/dh_(l+1)
        dzl = g * df(Z[l], H[l + 1])                                   # dL/dz = dL/dh * phi'(z)
        gW[l] = H[l].T @ dzl                                           # dL/dW_l
        g = dzl @ W[l].T                                               # bir alt katmana
    akt_std = np.array([H[l + 1].std() for l in range(katman)])
    grad_rms = np.array([np.sqrt((gH[l] ** 2).mean()) for l in range(katman)])
    gradW_norm = np.array([np.linalg.norm(gW[l]) for l in range(katman)])
    doygun = np.array([np.mean(np.abs(H[l + 1]) > 0.97) for l in range(katman)])   # tanh için
    return dict(akt_std=akt_std, grad_rms=grad_rms, gradW=gradW_norm, doygun=doygun, kayip=kayip, H=H)


KONFIG = [
    ("sigmoid, std 1/sqrt(n)", "sigmoid", 1.0),
    ("tanh,    std 1/sqrt(n)", "tanh", 1.0),
    ("tanh,    std 0.5/sqrt(n)", "tanh", 0.5),
    ("tanh,    std 3/sqrt(n)", "tanh", 3.0),
    ("relu,    std 1/sqrt(n)", "relu", 1.0),
    ("relu,    std sqrt(2)/sqrt(n) (He)", "relu", np.sqrt(2.0)),
    ("relu,    std 2/sqrt(n)", "relu", 2.0),
]


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)

    print("=== 1. Elle örnek: 3 katmanlı skaler sigmoid zinciri (w = 2, h0 = 0.5, L = h3) ===")
    w, h0 = 2.0, 0.5
    h = [h0]; z = []
    for _ in range(3):
        z.append(w * h[-1]); h.append(sigmoid(z[-1]))
    d = [hh * (1 - hh) for hh in h[1:]]                                # sigma'(z_l)
    gh = [0.0, 0.0, 0.0, 1.0]                                          # dL/dh3 = 1
    gz = [0.0, 0.0, 0.0]
    for l in (3, 2, 1):
        gz[l - 1] = gh[l] * d[l - 1]                                   # dL/dz_l
        gh[l - 1] = w * gz[l - 1]                                      # dL/dh_(l-1)
    for l in (1, 2, 3):
        print(f"l={l}: z={z[l-1]:.6f}  h={h[l]:.6f}  sigma'={d[l-1]:.6f}  dL/dz={gz[l-1]:.6f}  dL/dh_(l-1)={gh[l-1]:.6f}")
    print(f"dL/dw_1 (w1 tek başına) = dL/dz1 * h0 = {gz[0] * h0:.6f}")
    print(f"dL/dh3 = 1 iken dL/dh0 = {gh[0]:.6f};  üst sınır (0.25*|w|)^3 = {(0.25 * abs(w)) ** 3:.6f}")

    print("\n=== 2. Sigmoid türevinin en büyük değeri ===")
    zz = np.linspace(-10, 10, 200001)
    print("max sigma'(z) =", (sigmoid(zz) * (1 - sigmoid(zz))).max(), " (z = 0'da)")

    print("\n=== 3. 50 katmanlı MLP (n = 100, batch = 256): katman başına ölçümler ===")
    sonuc = {}
    for ad, e, c in KONFIG:
        s = derin_mlp(e, c)
        sonuc[ad] = s
    secim = [0, 4, 9, 19, 29, 39, 49]                                   # katman 1, 5, 10, 20, 30, 40, 50
    print("\nAktivasyon standart sapması (katman 1, 5, 10, 20, 30, 40, 50):")
    for ad, _, _ in KONFIG:
        print(f"{ad:32s}", " ".join(f"{v:9.2e}" for v in sonuc[ad]["akt_std"][secim]))
    print("\nGeri akan gradyan RMS(dL/dh_l) (aynı katmanlar; katman 50 çıkışa en yakın):")
    for ad, _, _ in KONFIG:
        print(f"{ad:32s}", " ".join(f"{v:9.2e}" for v in sonuc[ad]["grad_rms"][secim]))
    print("\nOran RMS(dL/dh_1) / RMS(dL/dh_50) ve katman başına geometrik oran (49 adım):")
    for ad, _, _ in KONFIG:
        g = sonuc[ad]["grad_rms"]
        print(f"{ad:32s}  oran = {g[0] / g[-1]:9.2e}   katman başına = {(g[0] / g[-1]) ** (1 / 49):.4f}")
    print("\nW gradyanının normu ||dL/dW_l|| = ||h_(l-1)|| * ||delta_l|| (aktivasyon ölçeğini de taşır):")
    for ad, _, _ in KONFIG:
        print(f"{ad:32s}", " ".join(f"{v:9.2e}" for v in sonuc[ad]["gradW"][secim]))
    print("\nSon kayıp (log 10 =", round(np.log(10), 4), "):")
    for ad, _, _ in KONFIG:
        print(f"{ad:32s}", f"{sonuc[ad]['kayip']:.4g}")

    print("\n=== 4. Doygunluk (tanh): |h| > 0.97 olan birimlerin oranı ===")
    for ad in ["tanh,    std 1/sqrt(n)", "tanh,    std 0.5/sqrt(n)", "tanh,    std 3/sqrt(n)"]:
        o = sonuc[ad]["doygun"]
        print(f"{ad:32s} katman 1: {o[0]:.3f}   katman 10: {o[9]:.3f}   katman 50: {o[49]:.3f}")

    print("\n=== 5. ReLU: ölü birim oranı (h = 0) ve kuram ===")
    for ad in ["relu,    std 1/sqrt(n)", "relu,    std sqrt(2)/sqrt(n) (He)"]:
        H = sonuc[ad]["H"]
        print(f"{ad:32s} katman 10'da h=0 oranı = {np.mean(H[10] == 0):.3f}")
    print("kuram: ReLU, std 1/sqrt(n) -> varyans her katmanda 1/2; 49 katman sonra std oranı =", 2 ** -24.5)
