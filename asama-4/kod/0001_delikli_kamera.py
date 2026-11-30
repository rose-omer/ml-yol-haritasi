"""Ders 0001 — Delikli kamera, iç ve dış parametreler.

Bölümler:
  1. Homojen koordinat: ölçek belirsizliği ve sonsuzdaki nokta (kaybolma noktası)
  2. İç parametre K ve görüş alanı (FOV); left_intrinsics.yml ile gerçek kamera
  3. SO(3) ve Rodrigues: kendi formülümüz ile cv2.Rodrigues
  4. Tavan kamerası: yükseklik ve eğimden R, t; kamera merkezi C = -R^T t
  5. Elle örnek: dünya noktasından piksele, P = K[R|t], ölçek ve sıfır uzayı
  6. Geri izdüşüm: pikselden ışına, zemin kesişimi, derinlik kaybı
  7. cv2.projectPoints ile sayısal karşılaştırma (ve çarpıklık denemesi)
  8. Şekil: tavan kamerasının sentetik görüntüsü ve yandan görünüş
Bu derste kamera karesi yerine sentetik sahne ve OpenCV örnek dosyası kullanılır.
Yalnız CPU, birkaç saniye. Tohum sabit.
"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import rq

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
rng = np.random.default_rng(0)             # tohum sabit
np.set_printoptions(precision=6, suppress=True)
ESIK = 1e-9                                # float64 karşılaştırma eşiği (piksel)


# ---------------------------------------------------------------- temel işlevler
def homojen(x):
    """(N, d) diziye 1 sütunu ekler: x -> (x, 1)."""
    return np.hstack([x, np.ones((len(x), 1))])


def K_kur(fx, fy, cx, cy, s=0.0):
    """İç parametre matrisi (SZ 2.57)."""
    return np.array([[fx, s, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def izdusum(K, R, t, Xw):
    """Dünya noktaları (N,3) -> pikseller (N,2) ve derinlik Z_c (N,).
    Adımlar: X_c = R X_w + t ; x~ = K X_c ; (u, v) = (x~_1 / x~_3, x~_2 / x~_3)."""
    Xc = Xw @ R.T + t                      # her satır R X + t
    x = Xc @ K.T                           # her satır K X_c
    return x[:, :2] / x[:, 2:3], Xc[:, 2]


def geri_izdusum(K, R, t, uv):
    """Pikseller (N,2) -> ışın: başlangıç C (3,) ve birim yönler (N,3), dünya koordinatında.
    X(lam) = C + lam * R^T K^{-1} (u, v, 1)."""
    C = -R.T @ t
    d_kam = homojen(uv) @ np.linalg.inv(K).T   # K^{-1} x~ : kamera koordinatında yön
    d = d_kam @ R                              # her satır R^T d_kam
    return C, d / np.linalg.norm(d, axis=1, keepdims=True)


def capraz(k):
    """[k]_x : k x v = [k]_x v (SZ 2.32)."""
    return np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])


def rodrigues(w):
    """Eksen-açı vektörü w = theta * k -> R (SZ 2.34)."""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    Kx = capraz(k)
    return np.eye(3) + np.sin(theta) * Kx + (1 - np.cos(theta)) * Kx @ Kx


def rodrigues_ters(R):
    """R -> w (0 < theta < pi için). theta = arccos((iz R - 1)/2), k = vee(R - R^T) / (2 sin theta)."""
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return theta * v / np.sin(theta)


def tavan_kamerasi(h, egim_der):
    """Dünya: X sağ, Y ileri (zeminde), Z yukarı; orijin kameranın altında zeminde.
    Kamera: x sağ, y aşağı, z optik eksen. Kamera C = (0, 0, h); optik eksen yataydan egim kadar aşağı."""
    p = np.deg2rad(egim_der)
    s, c = np.sin(p), np.cos(p)
    R = np.array([[1.0, 0.0, 0.0],         # satırlar: kamera eksenlerinin dünyadaki yönleri
                  [0.0, -s, -c],           # y_k: aşağı (ve biraz geri)
                  [0.0, c, -s]])           # z_k: ileri ve aşağı
    C = np.array([0.0, 0.0, h])
    t = -R @ C                             # R C + t = 0
    return R, t


# ---------------------------------------------------------------- 1. homojen
print("=== 1. Homojen koordinat ===")
x_h = np.array([3.0, 6.0, 1.5])
print("x~ =", x_h, "-> (x, y) =", x_h[:2] / x_h[2])
print("2 x~ =", 2 * x_h, "-> (x, y) =", (2 * x_h)[:2] / (2 * x_h)[2], "(aynı nokta)")
K = K_kur(1000.0, 1000.0, 640.0, 360.0)
R, t = tavan_kamerasi(3.0, 30.0)
X0 = np.array([1.0, 6.0, 0.0])
d_Y = np.array([0.0, 1.0, 0.0])            # zemindeki ileri yön
for lam in [0, 10, 100, 1e4, 1e6]:
    uv, _ = izdusum(K, R, t, (X0 + lam * d_Y)[None])
    print(f"lam={lam:>9.0f}: (u, v) = ({uv[0, 0]:.4f}, {uv[0, 1]:.4f})")
kp = K @ R @ d_Y                           # P (d, 0) = K R d
print("kaybolma noktası K R d =", kp, "-> (u, v) =", kp[:2] / kp[2])
print("beklenen v = cy - f tan(30) =", 360 - 1000 * np.tan(np.deg2rad(30)))

# ---------------------------------------------------------------- 2. K ve FOV
print("\n=== 2. İç parametre ve görüş alanı ===")
W, H = 1280, 720


def fov(f, n):
    """Ana nokta ortadaysa tam görüş açısı (derece): 2 arctan(n / (2 f))."""
    return np.rad2deg(2 * np.arctan(n / (2 * f)))


print(f"1280x720, f=1000: yatay={fov(1000, W):.2f}  dikey={fov(1000, H):.2f}  "
      f"köşegen={fov(1000, np.hypot(W, H)):.2f} derece")
for hfov in [60, 90, 110]:
    print(f"yatay FOV {hfov} derece için f = (W/2)/tan(FOV/2) = {W / 2 / np.tan(np.deg2rad(hfov / 2)):.2f} piksel")
yml = VERI / "left_intrinsics.yml"
if yml.exists():
    fs = cv2.FileStorage(str(yml), cv2.FILE_STORAGE_READ)
    Kg = fs.getNode("camera_matrix").mat()
    wg, hg = int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real())
    fs.release()
    print("left_intrinsics.yml K =\n", Kg)
    fx, cx = Kg[0, 0], Kg[0, 2]
    tam = np.rad2deg(np.arctan(cx / fx) + np.arctan((wg - cx) / fx))
    print(f"{wg}x{hg}: yatay FOV ortalı formül={fov(fx, wg):.2f}  cx ile tam={tam:.2f} derece")
else:
    print("dosya yok; indir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/left_intrinsics.yml")

# ---------------------------------------------------------------- 3. SO(3), Rodrigues
print("\n=== 3. SO(3) ve Rodrigues ===")
Rx30 = rodrigues(np.deg2rad(30) * np.array([1.0, 0, 0]))
print("x ekseni etrafında 30 derece:\n", Rx30)
hata_R, hata_w, hata_orto, hata_det = 0.0, 0.0, 0.0, 0.0
for _ in range(1000):
    k = rng.normal(size=3)
    k /= np.linalg.norm(k)
    w = rng.uniform(0.01, np.pi - 0.01) * k
    Rm = rodrigues(w)
    Rc, _ = cv2.Rodrigues(w)
    wc, _ = cv2.Rodrigues(Rm)
    hata_R = max(hata_R, np.abs(Rm - Rc).max())
    hata_w = max(hata_w, np.abs(rodrigues_ters(Rm) - wc.ravel()).max())
    hata_orto = max(hata_orto, np.abs(Rm.T @ Rm - np.eye(3)).max())
    hata_det = max(hata_det, abs(np.linalg.det(Rm) - 1))
print(f"1000 rastgele dönme: max|R - cv2| = {hata_R:.2e}  max|w - cv2| = {hata_w:.2e}  (eşik {ESIK:.0e})")
print(f"max|R^T R - I| = {hata_orto:.2e}  max|det R - 1| = {hata_det:.2e}")
Rt = rodrigues(np.array([0.3, -0.2, 0.5]))
lam_, V = np.linalg.eig(Rt)
print("özdeğerler:", np.round(lam_, 6), " |özdeğer| =", np.round(np.abs(lam_), 6))
print("iz R = 1 + 2 cos(theta):", np.trace(Rt), 1 + 2 * np.cos(np.linalg.norm([0.3, -0.2, 0.5])))

# ---------------------------------------------------------------- 4. tavan kamerası
print("\n=== 4. Tavan kamerası (h = 3 m, eğim 30 derece) ===")
print("R =\n", R)
print("t =", t)
print("R^T R = I ?", np.allclose(R.T @ R, np.eye(3)), " det R =", np.linalg.det(R))
print("C = -R^T t =", np.round(-R.T @ t, 6) + 0.0)
print("optik eksen (R'nin 3. satırı) =", R[2])
wR, _ = cv2.Rodrigues(R)
print("cv2.Rodrigues(R) =", wR.ravel(), " açı (derece) =", np.rad2deg(np.linalg.norm(wR)))
print("optik eksenin zemini kestiği yer Y = h / tan(egim) =", 3 / np.tan(np.deg2rad(30)))

# ---------------------------------------------------------------- 5. elle örnek
print("\n=== 5. Elle örnek: X_w = (1, 6, 0) ===")
Xc = R @ X0 + t
print("R X_w =", R @ X0)
print("X_c = R X_w + t =", Xc)
xn = Xc / Xc[2]
print("normalleştirilmiş (x, y, 1) =", xn)
xt = K @ Xc
print("K X_c =", xt, "-> (u, v) =", xt[:2] / xt[2])
P = K @ np.hstack([R, t[:, None]])
print("P = K[R|t] =\n", P)
uvP = P @ np.append(X0, 1)
print("P X~ =", uvP, "-> (u, v) =", uvP[:2] / uvP[2])
uv2 = (2 * P) @ np.append(X0, 1)
print("2P ile (u, v) =", uv2[:2] / uv2[2], "(ölçek önemsiz)")
_, _, Vt = np.linalg.svd(P)
n = Vt[-1]
print("P'nin sıfır uzayı (SVD son satır) / son eleman =", np.round(n / n[3], 6) + 0.0, "(= C, 1)")
Kr, Rr = rq(P[:, :3])                      # P[:, :3] = K R ; RQ: üst üçgen x dik
D = np.diag(np.sign(np.diag(Kr)))          # K'nin köşegenini pozitif yap
Kr, Rr = Kr @ D, D @ Rr
print("RQ ile K (K[2,2]=1 ölçeğiyle) =\n", Kr / Kr[2, 2])
print("RQ ile R - R gerçek, max =", np.abs(Rr - R).max())

# ---------------------------------------------------------------- 6. geri izdüşüm
print("\n=== 6. Geri izdüşüm ===")
uv0, _ = izdusum(K, R, t, X0[None])
C, d = geri_izdusum(K, R, t, uv0)
d_ham = np.linalg.inv(K) @ np.append(uv0[0], 1)
print("K^{-1} (u, v, 1) =", d_ham)
print("R^T K^{-1} (u, v, 1) =", R.T @ d_ham)
dd = R.T @ d_ham
lam = -C[2] / dd[2]
print("zemin Z=0 için lam = -C_z / d_z =", lam, " X =", C + lam * dd)
print("geri dönüş hatası |X - X_w| =", np.linalg.norm(C + lam * dd - X0))
for kat in [0.5, 2.0]:
    Xk = C + kat * lam * dd
    uvk, zk = izdusum(K, R, t, Xk[None])
    print(f"ışın üstünde lam x {kat}: X = {Xk}, piksel = {uvk[0]}, Z_c = {zk[0]:.4f}")
# Rastgele 10 000 piksel: geri izdüşüm + zemin kesişimi + yeniden izdüşüm
uvr = rng.uniform([0, 400], [W, H], size=(10000, 2))   # alt bölge: ışınlar zemini keser
Cr, dr = geri_izdusum(K, R, t, uvr)
lr = -Cr[2] / dr[:, 2]
Xz = Cr + lr[:, None] * dr
uv_geri, _ = izdusum(K, R, t, Xz)
print(f"10000 piksel: piksel -> zemin -> piksel max hata = {np.abs(uv_geri - uvr).max():.2e} piksel (eşik {ESIK:.0e})")

# ---------------------------------------------------------------- 7. cv2.projectPoints
print("\n=== 7. cv2.projectPoints karşılaştırması ===")
Xw = np.column_stack([rng.uniform(-4, 4, 1000), rng.uniform(3, 15, 1000), rng.uniform(0, 2.5, 1000)])
uv_np, z = izdusum(K, R, t, Xw)
rvec, _ = cv2.Rodrigues(R)
uv_cv, _ = cv2.projectPoints(Xw, rvec, t, K, None)
print("tüm noktalar kameranın önünde mi (Z_c > 0):", bool((z > 0).all()))
fark = np.abs(uv_np - uv_cv.reshape(-1, 2)).max()
print(f"1000 nokta, max|NumPy - cv2| = {fark:.2e} piksel  eşik {ESIK:.0e}  -> {'GEÇTİ' if fark < ESIK else 'KALDI'}")
Ks = K_kur(1000.0, 1000.0, 640.0, 360.0, s=50.0)
uv_np_s, _ = izdusum(Ks, R, t, Xw)
uv_cv_s, _ = cv2.projectPoints(Xw, rvec, t, Ks, None)
print(f"çarpıklık s=50: max|NumPy - cv2| = {np.abs(uv_np_s - uv_cv_s.reshape(-1, 2)).max():.2f} piksel")
print(f"çarpıklık s=50: max|NumPy(s=0) - cv2(s=50)| = {np.abs(uv_np - uv_cv_s.reshape(-1, 2)).max():.2e} piksel")

# ---------------------------------------------------------------- 8. şekil
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
for xg in np.arange(-4, 4.01, 1.0):                    # zemin ızgarası: Y yönündeki çizgiler
    pts = np.column_stack([np.full(200, xg), np.linspace(1.8, 40, 200), np.zeros(200)])
    uv, _ = izdusum(K, R, t, pts)
    a1.plot(uv[:, 0], uv[:, 1], color="0.6", lw=0.8)
for yg in np.arange(2, 21, 1.0):                       # X yönündeki çizgiler
    pts = np.column_stack([np.linspace(-4, 4, 50), np.full(50, yg), np.zeros(50)])
    uv, _ = izdusum(K, R, t, pts)
    a1.plot(uv[:, 0], uv[:, 1], color="0.6", lw=0.8)
kisi = np.array([[1.0, 6.0, 0.0], [1.0, 6.0, 1.7]])     # 1,7 m boyunda kişi
uvk, _ = izdusum(K, R, t, kisi)
a1.plot(uvk[:, 0], uvk[:, 1], color="C1", lw=3, label="kişi (1,7 m), ayak X_w=(1, 6, 0)")
a1.plot(*uvk[0], "o", color="C0", ms=7, label=f"ayak pikseli ({uvk[0, 0]:.1f}, {uvk[0, 1]:.1f})")
a1.plot(640, 360, "+", color="C3", ms=12, mew=2, label="ana nokta (640, 360)")
a1.set_xlim(0, W); a1.set_ylim(H, 0); a1.set_aspect("equal")
a1.set_title("Tavan kamerası görüntüsü (h = 3 m, eğim 30°, f = 1000 px)")
a1.set_xlabel("u (piksel)"); a1.set_ylabel("v (piksel)")
a1.legend(loc="lower left", fontsize=8)
a2.axhline(0, color="0.3", lw=1)
a2.plot([0], [3], "ks")
for v_ in [0, H]:                                      # üst ve alt görüş sınırı ışınları (u = 640)
    C_, dv = geri_izdusum(K, R, t, np.array([[640.0, v_]]))
    lam_s = -C_[2] / dv[0, 2] if dv[0, 2] < 0 else 25
    q = C_ + min(lam_s, 25) * dv[0]
    a2.plot([0, q[1]], [3, q[2]], "--", color="C2", lw=1, label="v = 0 ve v = 720 ışınları" if v_ == 0 else None)
C_, dv = geri_izdusum(K, R, t, np.array([[640.0, 360.0]]))
q = C_ + (-C_[2] / dv[0, 2]) * dv[0]
a2.plot([0, q[1]], [3, q[2]], color="C3", lw=1.5, label="optik eksen")
a2.plot([0, 6], [3, 0], color="C0", lw=1.5, label="ayağın ışını")
a2.plot([6, 6], [0, 1.7], color="C1", lw=3)
a2.set_xlim(-0.5, 20); a2.set_ylim(-0.3, 4); a2.set_aspect("equal")
a2.set_xlabel("Y (m, ileri)"); a2.set_ylabel("Z (m, yukarı)")
a2.set_title("Yandan görünüş (YZ düzlemine izdüşüm)")
a2.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0001_tavan_kamerasi.png", dpi=110)
print("\nyazıldı:", (CIKTI / "0001_tavan_kamerasi.png").name)
