# ------------------------------------------------------------------ 4
print("\n=== 4. Dolgu kipleri ve 'same' / 'valid' ===")
x4 = rng.standard_normal((1, 2, 6, 7))
w4 = rng.standard_normal((3, 2, 3, 3))
b4 = rng.standard_normal(3)
for kip in ("zeros", "reflect", "replicate", "circular"):
    katman = nn.Conv2d(2, 3, 3, padding=1, padding_mode=kip, dtype=torch.float64)
    with torch.no_grad():
        katman.weight.copy_(torch.from_numpy(w4))
        katman.bias.copy_(torch.from_numpy(b4))
        yt = katman(torch.from_numpy(x4)).numpy()
    yc = conv2d_im2col(x4, w4, b4, 1, 1, 1, kip)
    print(f"padding_mode={kip:9s} şekil {yt.shape}  im2col farkı {np.abs(yc - yt).max():.2e}")
bir = np.ones((1, 1, 5, 5))
print("sabit 1 görüntü, 3x3 birler çekirdeği, zeros dolgu:\n",
      conv2d_im2col(bir, np.ones((1, 1, 3, 3)), np.zeros(1), 1, 1, 1, "zeros")[0, 0].astype(int))
print("aynısı replicate dolgu:\n",
      conv2d_im2col(bir, np.ones((1, 1, 3, 3)), np.zeros(1), 1, 1, 1, "replicate")[0, 0].astype(int))
xt = torch.from_numpy(rng.standard_normal((1, 2, 8, 9)))
for k in (3, 4):
    for d in (1, 2):
        wt = torch.from_numpy(rng.standard_normal((3, 2, k, k)))
        ys = F.conv2d(xt, wt, padding="same", dilation=d)
        yv = F.conv2d(xt, wt, padding="valid", dilation=d)
        # 'same' toplam dolgu d(k-1); sol/üst = toplam//2, sağ/alt = kalan
        top = d * (k - 1)
        sol, sag = top // 2, top - top // 2
        yelle = F.conv2d(F.pad(xt, (sol, sag, sol, sag)), wt, dilation=d)
        print(f"k={k} d={d}: same {tuple(ys.shape[2:])}, valid {tuple(yv.shape[2:])}, "
              f"same dolgusu sol/üst={sol} sağ/alt={sag}, elle dolguyla fark {(ys - yelle).abs().max().item():.1e}")
try:
    F.conv2d(xt, wt, padding="same", stride=2)
except Exception as hata:
    print("padding='same', stride=2 ->", type(hata).__name__ + ":", str(hata).splitlines()[0])
