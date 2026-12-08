# ------------------------------------------------------------------ 1
print("=== 1. Elle örnek: 5x5 girdi, 3x3 çekirdek, p=1, s=2, d=1 ===")
X = np.array([[1, 2, 0, 1, 3],
              [0, 1, 2, 3, 1],
              [2, 1, 0, 1, 2],
              [1, 3, 1, 0, 1],
              [0, 2, 1, 2, 1]], dtype=np.float64)
K = np.array([[1, 0, -1],
              [1, 2, 0],
              [0, 1, 1]], dtype=np.float64)
p, s, d, k = 1, 2, 1, 3
Xp = np.pad(X, p)
print("dolgulu girdi (7x7):")
print(Xp.astype(int))
H_out = cikis_boyu(5, k, p, s, d)
print(f"H_out = floor((5 + 2*1 - 1*(3-1) - 1)/2) + 1 = floor(4/2) + 1 = {H_out}")
Y = np.zeros((H_out, H_out))
for i in range(H_out):
    for j in range(H_out):
        P = Xp[i * s: i * s + k, j * s: j * s + k]
        terimler = [f"{int(K[u, v])}*{int(P[u, v])}" for u in range(k) for v in range(k) if K[u, v] != 0]
        Y[i, j] = np.sum(P * K)
        print(f"Y[{i},{j}]: pencere satır {i*s}-{i*s+2}, sütun {j*s}-{j*s+2} -> "
              + " + ".join(terimler) + f" = {int(Y[i, j])}")
print("Y =")
print(Y.astype(int))
Yt = torch_conv(X[None, None], K[None, None], np.zeros(1), s, p, d)[0, 0]
print("F.conv2d ile en büyük fark:", np.abs(Yt - Y).max())
Yd = conv2d_dongu(X[None, None], K[None, None], np.zeros(1), s, p, d)[0, 0]
Yc = conv2d_im2col(X[None, None], K[None, None], np.zeros(1), s, p, d)[0, 0]
print("döngü ve im2col ile en büyük fark:", np.abs(Yd - Y).max(), np.abs(Yc - Y).max())
cols, _, _ = im2col(X[None, None], k, s, p, d)
print("im2col sütun matrisi şekli:", cols.shape[1:], " (C*k*k = 9 satır, H_out*W_out = 9 sütun)")
print("ilk sütun (Y[0,0] penceresi, satır satır):", cols[0, :, 0].astype(int))
print("sapma b=1 eklenirse Y[0,0] =", int(Y[0, 0] + 1))
