# ------------------------------------------------------------------ 8
print("\n=== 8. im2col bellek maliyeti ve süre ===")
N, C, H = 8, 64, 56
x8 = rng.standard_normal((N, C, H, H)).astype(np.float32)
for (k, s, p) in [(1, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 2), (7, 1, 3), (7, 2, 3)]:
    cols, Ho, Wo = im2col(x8, k, s, p, 1)
    oran = cols.nbytes / x8.nbytes
    print(f"k={k} s={s} p={p}: girdi {x8.nbytes/2**20:6.1f} MiB, sütun matrisi {cols.nbytes/2**20:7.1f} MiB, "
          f"oran {oran:5.2f}  (k^2*H_out*W_out/(H*W) = {k*k*Ho*Wo/(H*H):5.2f})")
x9 = rng.standard_normal((2, 16, 32, 32))
w9 = rng.standard_normal((32, 16, 3, 3))
b9 = np.zeros(32)
def sure(f, tekrar):
    f()                                       # ısınma
    t0 = time.perf_counter()
    for _ in range(tekrar):
        f()
    return (time.perf_counter() - t0) / tekrar * 1e3
t_d = sure(lambda: conv2d_dongu(x9, w9, b9, 1, 1, 1), 1)
t_c = sure(lambda: conv2d_im2col(x9, w9, b9, 1, 1, 1), 20)
t_t = sure(lambda: torch_conv(x9, w9, b9, 1, 1, 1), 20)
print(f"2x16x32x32, 32 çekirdek 3x3, float64, CPU: döngü {t_d:8.1f} ms, im2col {t_c:6.2f} ms, F.conv2d {t_t:6.2f} ms")
