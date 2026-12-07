ogr = OGRT
PD_X, PD_SW = {}, {}
for N in (32, 16, 8, 4, 2, 1):
    t_bas = time.time()
    ogr, son_kayip = pd_tur(ogr, N, 100 + N)
    xf = (lambda m: (lambda z, t: xhat(m, z, t)))(ogr)
    PD_X[N] = ornekle(xf, Z_EV, N)
    PD_SW[N] = sw1(PD_X[N], X_EV)
    print(rapor(f"PD öğrenci, {N} adım", PD_X[N]) + f"  ||x_N - x_64|| = {(PD_X[N] - X_REF).norm(dim=1).mean().item():.4f}  son kayıp {son_kayip:.2e}  ({time.time() - t_bas:.0f} sn)")
PD_1 = ogr
