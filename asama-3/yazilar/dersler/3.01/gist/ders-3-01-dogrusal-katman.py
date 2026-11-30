import itertools
import numpy as np

# ---------- 1. Tensör türleri: eksen sayısı, şekil, eleman sayısı ----------
skaler = np.array(3.0)                        # 0 eksen: tek sayı
vektor = np.array([1.0, 2.0, 3.0])            # 1 eksen: (3,)
matris = np.array([[1.0, 2.0, 3.0],
                   [4.0, 5.0, 6.0]])          # 2 eksen: (2, 3)
tensor3 = np.zeros((2, 3, 4))                 # 3 eksen: (2, 3, 4)
goruntu_batch = np.zeros((8, 3, 32, 32))      # 4 eksen: (N, C, H, W)
for ad, t in [("skaler", skaler), ("vektör", vektor), ("matris", matris),
              ("3 eksenli", tensor3), ("görüntü batch", goruntu_batch)]:
    print(f"{ad:14s} ndim={t.ndim} shape={str(t.shape):15s} size={t.size}")

# ---------- 2. Tek nöron: y = w^T x + b ----------
w = np.array([1.0, 0.0, -1.0])    # ağırlık vektörü, şekil (3,)
b = 0.5                           # sapma, skaler
x = np.array([1.0, 2.0, 3.0])     # tek örnek, şekil (3,)
y = w @ x + b                     # iç çarpım: 1*1 + 0*2 + (-1)*3 + 0,5
print("\ntek nöron y =", y)

# ---------- 3. Doğrusal katman: Y = X W^T + b ----------
class Dogrusal:
    def __init__(self, d_giris, d_cikis, rng):
        self.W = rng.standard_normal((d_cikis, d_giris)) * 0.1  # (D_out, D_in)
        self.b = np.zeros(d_cikis)                              # (D_out,)

    def __call__(self, X):
        # Şekil denetimi: X iki eksenli olmalı ve son ekseni D_in olmalı
        assert X.ndim == 2, f"X 2 eksenli olmalı, gelen shape={X.shape}"
        assert X.shape[1] == self.W.shape[1], (
            f"D_in uyuşmuyor: X {X.shape}, W {self.W.shape}")
        Y = X @ self.W.T + self.b          # (N,D_in)@(D_in,D_out) + (D_out,)
        assert Y.shape == (X.shape[0], self.W.shape[0])
        return Y

    def parametre_sayisi(self):
        return self.W.size + self.b.size   # D_out*D_in + D_out

rng = np.random.default_rng(0)
katman = Dogrusal(3, 2, rng)
# Elle örnekteki sayıları yerleştir
katman.W = np.array([[1.0, 0.0, -1.0],
                     [2.0, 1.0, 0.0]])
katman.b = np.array([0.5, -1.0])
X = np.array([[1.0, 2.0, 3.0],
              [0.0, -1.0, 1.0]])
Y = katman(X)
print("\nX", X.shape, "W", katman.W.shape, "b", katman.b.shape, "-> Y", Y.shape)
print(Y)

# Her satır, tek nöron formülünün bir kez uygulanması olmalı
for n in range(X.shape[0]):
    for j in range(katman.W.shape[0]):
        assert np.isclose(Y[n, j], katman.W[j] @ X[n] + katman.b[j])
print("Y[n,j] = w_j . x_n + b_j  denetimi geçti")

# ---------- 4. Parametre sayısı ----------
def mlp_parametre(boyutlar):
    return sum(a * c + c for a, c in zip(boyutlar[:-1], boyutlar[1:]))
print("\n784->128->10 parametre:", mlp_parametre([784, 128, 10]))
print("150528->1000 parametre:", mlp_parametre([150528, 1000]))

# ---------- 5. Broadcast ----------
A = np.zeros((4, 3))
print("\n(4,3)+(3,)  ->", (A + np.zeros(3)).shape)
print("(4,1)+(1,3) ->", (np.zeros((4, 1)) + np.zeros((1, 3))).shape)
try:
    A + np.zeros(4)                 # son eksenler 3 ve 4: uyuşmaz
except ValueError as e:
    print("(4,3)+(4,)  -> ValueError:", e)
kare = np.zeros((3, 3)) + np.arange(3)   # (3,3)+(3,): hata vermez ama satır/sütun karışabilir
print("(3,3)+(3,)  ->", kare.shape, "(sessiz hata riski)")
tahmin = np.zeros((5, 1))                # model çıkışı (N,1)
hedef = np.zeros(5)                      # etiketler (N,)
print("(5,1)-(5,)  ->", (tahmin - hedef).shape, " beklenen (5,) ya da (5,1) idi!")

# ---------- 6. Üst üste doğrusal katman = tek doğrusal katman ----------
rng = np.random.default_rng(1)
K1, K2 = Dogrusal(5, 4, rng), Dogrusal(4, 3, rng)
K1.b = rng.standard_normal(4)
K2.b = rng.standard_normal(3)
Xr = rng.standard_normal((6, 5))
iki_katman = K2(K1(Xr))
W_tek = K2.W @ K1.W                  # (3,4)@(4,5) = (3,5)
b_tek = K2.W @ K1.b + K2.b           # (3,4)@(4,) + (3,) = (3,)
tek_katman = Xr @ W_tek.T + b_tek
print("\niki katman = tek katman mı?", np.allclose(iki_katman, tek_katman))
print("iki katman parametresi:", K1.parametre_sayisi() + K2.parametre_sayisi(),
      " tek katman:", W_tek.size + b_tek.size)

# ---------- 7. XOR: doğrusal model 4/4 yapamaz ----------
XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_y = np.array([0, 1, 1, 0])
izgara = np.arange(-2.0, 2.01, 0.25)      # w1, w2, b için aday değerler
en_iyi, deneme = 0, 0
for w1, w2, bb in itertools.product(izgara, izgara, izgara):
    tahmin = (XOR_X @ np.array([w1, w2]) + bb > 0).astype(int)   # z>0 ise sınıf 1
    en_iyi = max(en_iyi, int((tahmin == XOR_y).sum()))
    deneme += 1
print(f"\n{deneme} doğrusal aday denendi, en iyi doğru sayısı: {en_iyi}/4")

# Elle kurulmuş iki katmanlı ağ (ReLU ile): h1=relu(x1+x2), h2=relu(x1+x2-1), y=h1-2*h2
relu = lambda z: np.maximum(z, 0.0)
W1 = np.array([[1.0, 1.0], [1.0, 1.0]])
b1 = np.array([0.0, -1.0])
W2 = np.array([[1.0, -2.0]])
H = relu(XOR_X @ W1.T + b1)
cikis = (H @ W2.T).ravel()
print("gizli katman H:\n", H)
print("ağ çıkışı:", cikis, " hedef:", XOR_y)
