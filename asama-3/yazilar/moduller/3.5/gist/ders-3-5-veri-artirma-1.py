import math
import numpy as np


# ====================== 1. mixup ======================
def mixup(x, y, alpha, rng, lam=None):
    """x: (N, ...) görüntüler, y: (N, C) tek-sıcak etiketler.
    Her batch için tek bir lambda ~ Beta(alpha, alpha); eşi batch'in karıştırılmış kopyası."""
    if lam is None:
        lam = rng.beta(alpha, alpha) if alpha > 0 else 1.0   # alpha = 0: mixup kapalı
    perm = rng.permutation(len(x))                            # her örneğe bir eş seç
    x_k = lam * x + (1.0 - lam) * x[perm]                     # piksel piksel doğrusal karışım
    y_k = lam * y + (1.0 - lam) * y[perm]                     # etiketler de aynı oranda
    return x_k, y_k, lam, perm


# ====================== 2. CutMix ======================
def kutu_ornekle(H, W, lam, rng, cx=None, cy=None):
    """Alanı yaklaşık (1 - lam) olan, en-boy oranı görüntüyle aynı kutuyu seç."""
    kesme_orani = math.sqrt(1.0 - lam)                        # r_w / W = r_h / H = sqrt(1 - lam)
    kw, kh = int(W * kesme_orani), int(H * kesme_orani)       # kutunun genişliği ve yüksekliği
    if cx is None:
        cx, cy = rng.integers(0, W), rng.integers(0, H)       # merkez görüntü içinde her yerde olabilir
    x1, x2 = np.clip([cx - kw // 2, cx + kw // 2], 0, W)      # kenara taşan kısmı kes
    y1, y2 = np.clip([cy - kh // 2, cy + kh // 2], 0, H)
    return int(x1), int(y1), int(x2), int(y2)


def cutmix(x, y, alpha, rng, lam=None, cx=None, cy=None):
    """x: (N, H, W) ya da (N, H, W, kanal); y: (N, C) tek-sıcak."""
    N, H, W = x.shape[:3]
    if lam is None:
        lam = rng.beta(alpha, alpha)
    perm = rng.permutation(N)
    x1, y1, x2, y2 = kutu_ornekle(H, W, lam, rng, cx, cy)
    x_k = x.copy()
    x_k[:, y1:y2, x1:x2] = x[perm][:, y1:y2, x1:x2]           # kutunun içini eşin pikselleriyle değiştir
    lam_gercek = 1.0 - (x2 - x1) * (y2 - y1) / (H * W)        # kırpılmış kutunun GERÇEK alanından lambda
    y_k = lam_gercek * y + (1.0 - lam_gercek) * y[perm]
    return x_k, y_k, lam_gercek, (x1, y1, x2, y2), perm


# ====================== 3. Cutout ve Random Erasing ======================
def cutout(img, boyut, rng):
    """Boyutu sabit kare; merkezi rastgele; etiket değişmez."""
    H, W = img.shape[:2]
    cy, cx = rng.integers(0, H), rng.integers(0, W)
    y1, y2 = max(cy - boyut // 2, 0), min(cy + boyut // 2, H)
    x1, x2 = max(cx - boyut // 2, 0), min(cx + boyut // 2, W)
    cikti = img.copy()
    cikti[y1:y2, x1:x2] = 0.0
    return cikti


def random_erasing(img, rng, p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3)):
    """Rastgele alan ve en-boy oranlı dikdörtgen sil (torchvision RandomErasing varsayılanlarına benzer)."""
    if rng.random() >= p:                                      # olasılık 1-p ile hiçbir şey yapma
        return img
    H, W = img.shape[:2]
    for _ in range(10):                                        # uygun kutu bulana kadar en çok 10 deneme
        alan = H * W * rng.uniform(*scale)                     # silinecek alan
        oran = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))   # log-düzgün en-boy oranı
        h, w = int(round(math.sqrt(alan * oran))), int(round(math.sqrt(alan / oran)))
        if 0 < h < H and 0 < w < W:
            y1, x1 = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
            cikti = img.copy()
            cikti[y1:y1 + h, x1:x1 + w] = 0.0
            return cikti
    return img


# ====================== 4. Kutu (bounding box) dönüşümleri ======================
def kutu_cevir(kutu, W):
    x1, y1, x2, y2 = kutu
    return (W - x2, y1, W - x1, y2)                            # yatay çevirme: x -> W - x, uçlar yer değiştirir

def kutu_dondur(kutu, aci_derece, merkez):
    """Dört köşeyi döndür, yeni eksene hizalı en küçük kutuyu döndür."""
    x1, y1, x2, y2 = kutu
    a = math.radians(aci_derece)
    c, s = math.cos(a), math.sin(a)
    kose = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float) - merkez
    R = np.array([[c, -s], [s, c]])
    yeni = kose @ R.T + merkez                                 # (x', y') = R (x - c) + c
    return (*yeni.min(0), *yeni.max(0))


# ====================== 5. Ölçümler ======================
def beta_istatistik(alpha, n=400_000, seed=0):
    rng = np.random.default_rng(seed)
    l = rng.beta(alpha, alpha, n)
    return l.mean(), l.var(), 1.0 / (4 * (2 * alpha + 1))     # ölçülen ort., ölçülen var., kuramsal var.

def cutmix_lambda_kaymasi(alpha=1.0, H=32, W=32, n=20000, seed=0):
    """Kutu kırpılınca gerçek lambda, örneklenen lambda'dan ne kadar büyük?"""
    rng = np.random.default_rng(seed)
    fark = []
    for _ in range(n):
        lam = rng.beta(alpha, alpha)
        x1, y1, x2, y2 = kutu_ornekle(H, W, lam, rng)
        fark.append((1 - (x2 - x1) * (y2 - y1) / (H * W)) - lam)
    return float(np.mean(fark))

def gurultu_ve_l2(seed=0):
    """Girdiye N(0, s^2) gürültü eklemek = (y - w.x)^2 + s^2 ||w||^2 beklenen kaybı = ridge."""
    rng = np.random.default_rng(seed)
    N, d, s = 30, 5, 0.3
    X = rng.normal(size=(N, d))
    y = X @ rng.normal(size=d) + rng.normal(0, 0.2, N)
    w_ridge = np.linalg.solve(X.T @ X + N * s**2 * np.eye(d), X.T @ y)   # kapalı çözüm
    kopya = 4000                                              # her örnek için bu kadar gürültülü kopya
    Xa = np.repeat(X, kopya, axis=0) + rng.normal(0, s, (N * kopya, d))
    ya = np.repeat(y, kopya)
    w_aug, *_ = np.linalg.lstsq(Xa, ya, rcond=None)            # artırılmış veride sıradan en küçük kareler
    return w_ridge, w_aug

def tta_varyansi(rho, T, n=200_000, seed=0):
    """Hata ilişkisi rho olan T tahminin ortalamasının varyansı: sigma^2 (rho + (1-rho)/T), sigma = 1."""
    rng = np.random.default_rng(seed)
    ortak = rng.normal(size=n)
    e = np.sqrt(rho) * ortak[:, None] + np.sqrt(1 - rho) * rng.normal(size=(n, T))
    return e.mean(1).var(), rho + (1 - rho) / T


def main():
    np.set_printoptions(precision=4, suppress=True)
    rng = np.random.default_rng(0)

    print("== mixup: elle örnek (2x2 görüntü, lambda = 0.7) ==")
    A = np.array([[0.2, 0.8], [0.5, 0.1]]); B = np.array([[1.0, 0.0], [0.4, 0.6]])
    x = np.stack([A, B]); y = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    xk = 0.7 * A + 0.3 * B
    print(xk)
    yk = 0.7 * y[0] + 0.3 * y[1]
    print("karışık etiket:", yk)
    p = np.array([0.5, 0.2, 0.3])
    print("CE =", round(float(-(yk * np.log(p)).sum()), 4), " gradyan p - y:", p - yk)

    print("== mixup: toplu çağrı, lambda = 1 ise girdi değişmez ==")
    xb = rng.random((4, 8, 8)); yb = np.eye(4)
    xk, yk, lam, perm = mixup(xb, yb, 1.0, np.random.default_rng(1), lam=1.0)
    print("fark:", float(np.abs(xk - xb).max()), "etiket toplamı:", yk.sum(1))

    print("== Beta(alpha, alpha): ortalama, varyans (ölçülen / kuram) ==")
    for a in [0.2, 1.0, 4.0]:
        m, v, kv = beta_istatistik(a)
        print(f"alpha={a}: ort={m:.4f}  var={v:.4f}  kuram var={kv:.4f}")

    print("== CutMix: elle örnek (4x4, A hep 1, B hep 0) ==")
    xa = np.stack([np.ones((4, 4)), np.zeros((4, 4))]); ya = np.eye(2)
    # lambda = 0.5625 -> kesme oranı 0.6614 -> int(4*0.6614) = 2; merkez (cx=2, cy=2): kutu x 1..3, y 1..3
    xk, yk, lg, kutu, perm = cutmix(xa, ya, 1.0, rng, lam=0.5625, cx=2, cy=2)
    print("kutu (x1,y1,x2,y2):", kutu, " gerçek lambda:", lg)
    print(xk[0])
    print("etiket (A için):", yk[0])
    # lambda = 0.5, merkez köşede: kutu kırpılır
    xk, yk, lg, kutu, perm = cutmix(xa, ya, 1.0, rng, lam=0.5, cx=3, cy=0)
    print("kırpılan kutu:", kutu, " örneklenen lambda 0.5, gerçek lambda:", lg)

    print("== CutMix: gerçek lambda ortalama olarak örneklenenden büyük (32x32, alpha = 1) ==")
    print("E[lam_gercek - lam] =", round(cutmix_lambda_kaymasi(), 4))

    print("== Cutout ve Random Erasing ==")
    img = np.ones((32, 32))
    r1 = cutout(img, 16, np.random.default_rng(3))
    print("Cutout silinen piksel:", int((r1 == 0).sum()))
    sil = [int((random_erasing(img, np.random.default_rng(s)) == 0).sum()) for s in range(2000)]
    sil = np.array(sil)
    print("Random Erasing: silinmeyen oran:", round(float((sil == 0).mean()), 3),
          " silineni ortalama alan oranı:", round(float(sil[sil > 0].mean() / 1024), 3))

    print("== Kutu dönüşümleri (görüntü 200x150, kutu (30,40,110,100)) ==")
    k = (30, 40, 110, 100)
    print("yatay çevirme:", kutu_cevir(k, 200))
    d = kutu_dondur(k, 30, np.array([100.0, 75.0]))
    print("30 derece döndürme:", tuple(round(float(v), 2) for v in d))
    print("alan: önce", 80 * 60, " sonra", round(float((d[2] - d[0]) * (d[3] - d[1])), 1))

    print("== Girdi gürültüsü = L2 (ridge) ==")
    wr, wa = gurultu_ve_l2()
    print("ridge      :", wr)
    print("gürültülü  :", wa)
    print("en büyük fark:", round(float(np.abs(wr - wa).max()), 4))

    print("== TTA varyansı: ölçülen / kuram ==")
    for rho in [0.0, 0.5]:
        for T in [1, 4, 16]:
            o, ku = tta_varyansi(rho, T)
            print(f"rho={rho} T={T:2d}: ölçülen {o:.4f}  kuram {ku:.4f}")


if __name__ == "__main__":
    main()
