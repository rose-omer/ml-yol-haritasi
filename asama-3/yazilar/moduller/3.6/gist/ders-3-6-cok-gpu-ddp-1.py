# Ders 29: veri paralelliği benzetimi: gradyan ortalaması, halka all-reduce, örnekleyici bölüşümü, ölçüm toplama (yalnız NumPy)
import math
import numpy as np

# --- 1) Parçaların gradyan ortalaması = tüm batch gradyanı (doğrusal regresyon, kayıp = ortalama kare hata) ---
rng = np.random.default_rng(0)
N, D, K = 8, 3, 4                                  # toplam örnek, öznitelik, GPU (süreç) sayısı
X, y, w = rng.normal(size=(N, D)), rng.normal(size=N), rng.normal(size=D)

def gradyan(Xp, yp, w):
    r = Xp @ w - yp                                # kalıntı
    return 2.0 * Xp.T @ r / len(yp)                # d/dw ortalama (r^2)

g_tam = gradyan(X, y, w)                           # tek GPU, 8 örnek
parcalar = np.array_split(np.arange(N), K)         # her "GPU"ya 2 örnek
g_rank = [gradyan(X[i], y[i], w) for i in parcalar]
g_ort = np.mean(g_rank, axis=0)                    # all-reduce sonrası: ortalama
print("tam batch gradyanı     :", np.round(g_tam, 6))
print("rank gradyanları ortalaması:", np.round(g_ort, 6))
print("en büyük fark          :", float(np.abs(g_tam - g_ort).max()))

# parçalar eşit değilse (6+2 gibi) düz ortalama tam batch gradyanını vermez
p2 = [np.arange(0, 6), np.arange(6, 8)]            # 6 + 2 örnek
g_esitsiz = np.mean([gradyan(X[i], y[i], w) for i in p2], axis=0)
print("eşitsiz parça, düz ortalama farkı:", float(np.abs(g_tam - g_esitsiz).max()))

# --- 2) Gradyan biriktirme: 2 mikro-batch, her kayıp 1/2 ile bölünür ---
mb = np.array_split(np.arange(N), 2)
g_bir = sum(gradyan(X[i], y[i], w) / 2 for i in mb)
print("biriktirme farkı        :", float(np.abs(g_tam - g_bir).max()))

# --- 3) Halka (ring) all-reduce benzetimi: K süreç, her süreçte K parçalı vektör ---
def halka_all_reduce(vektorler):
    K = len(vektorler)
    parca = [np.array_split(v.copy(), K) for v in vektorler]       # parca[r][c]: süreç r'nin c. parçası
    # Aşama 1: reduce-scatter, K-1 adım. Adım s'de süreç r, (r - s) mod K. parçasını sağ komşuya gönderir
    for s in range(K - 1):
        gonder = [(r, (r - s) % K, parca[r][(r - s) % K].copy()) for r in range(K)]
        for r, c, veri in gonder:
            parca[(r + 1) % K][c] += veri                          # alıcı toplar
    # şimdi süreç r, (r + 1) mod K. parçanın tam toplamına sahip
    # Aşama 2: all-gather, K-1 adım: tam toplanmış parçalar halkada dolaşır
    for s in range(K - 1):
        gonder = [(r, (r + 1 - s) % K, parca[r][(r + 1 - s) % K].copy()) for r in range(K)]
        for r, c, veri in gonder:
            parca[(r + 1) % K][c] = veri                           # alıcı üzerine yazar
    return [np.concatenate(p) for p in parca]

v = [rng.normal(size=8) for _ in range(K)]                          # her süreçte 8 sayılık gradyan
sonuc = halka_all_reduce(v)
beklenen = np.sum(v, axis=0)
print("\nhalka all-reduce doğru mu? :", all(np.allclose(s, beklenen) for s in sonuc))
S_boy = 8
print("süreç başına gönderilen eleman: ", 2 * (K - 1) * (S_boy // K), "= 2(K-1)/K * S =", 2 * (K - 1) / K * S_boy)

# --- 4) DistributedSampler bölüşümü (mantığın benzetimi, karıştırma yok) ---
def bolustur(n, K, drop_last):
    if drop_last and n % K != 0:
        num_samples = math.ceil((n - K) / K)
    else:
        num_samples = math.ceil(n / K)
    toplam = num_samples * K
    idx = list(range(n))
    if not drop_last:
        idx += (idx * math.ceil((toplam - n) / n))[: toplam - n] if toplam > n else []   # eksik kadar başa dön
    else:
        idx = idx[:toplam]
    return [idx[r:toplam:K] for r in range(K)]

print("\n10 örnek, 4 süreç, drop_last=False:", bolustur(10, 4, False))
print("10 örnek, 4 süreç, drop_last=True :", bolustur(10, 4, True))

# --- 5) Ölçüm toplama: ortalamaların ortalaması yanlış ---
kayip_rank = [0.50, 0.70]; n_rank = [32, 16]
yanlis = float(np.mean(kayip_rank))
dogru = sum(l * n for l, n in zip(kayip_rank, n_rank)) / sum(n_rank)
print("\nortalamaların ortalaması:", round(yanlis, 4), "| ağırlıklı doğru ortalama:", round(dogru, 4))

# --- 6) Etkin batch ve öğrenme oranı ölçekleme ---
b, k, a = 32, 4, 2
etkin = b * k * a
print("etkin batch =", b, "*", k, "*", a, "=", etkin, "| doğrusal ölçekleme: lr = 0.1 * etkin/64 =", 0.1 * etkin / 64)
