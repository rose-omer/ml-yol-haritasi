def elle():
    baslik("1. Elle örnek (CPU, float64): y_c = F(x) + Z2(F_c(x + Z1(c))), skaler blok")
    f64 = torch.float64
    w, wc = 2.0, 2.0                          # kilitli blok F(x) = w x; kopya F_c(x) = wc x (kopya, aynı ağırlık)
    x, c, hedef, lr = 1.5, 0.8, 4.0, 0.1
    P = {k: torch.tensor(v, dtype=f64, requires_grad=True) for k, v in dict(a=0.0, b1=0.0, b=0.0, b2=0.0, wc=wc).items()}

    def ileri(P):
        z1 = P["a"] * c + P["b1"]                          # Z1(c): ağırlık a, sapma b1
        fc = P["wc"] * (x + z1)                            # F_c(x + Z1(c))
        return w * x + P["b"] * fc + P["b2"]               # F(x) + Z2(fc): ağırlık b, sapma b2

    for adim in range(3):
        y = ileri(P)
        L = (y - hedef) ** 2
        g = torch.autograd.grad(L, list(P.values()))
        print(f"adım {adim}: y_c = {y.item():.4f}  L = {L.item():.4f}  dL/dy = {2 * (y.item() - hedef):.4f}")
        print("  " + "  ".join(f"dL/d{k} = {gi.item():.4f}" for k, gi in zip(P, g)))
        with torch.no_grad():
            for (k, p), gi in zip(P.items(), g):
                p -= lr * gi
        print("  güncelleme sonrası: " + "  ".join(f"{k} = {p.item():.4f}" for k, p in P.items()))
    print("(y = F(x) = w x = %.4f: adım 0'da y_c = y; kopya ağırlığı wc ve girdi sıfır evrişimi a, b1 ilk adımda gradyan almaz)" % (w * x))

    print("\n1x1 sıfır evrişim: y = W x + b, W = 0 (C_çıkış x C_giriş), x (C_giriş,), g = dL/dy")
    torch.manual_seed(0)
    Cg, Cc = 3, 2
    W = torch.zeros(Cc, Cg, dtype=f64, requires_grad=True)
    b = torch.zeros(Cc, dtype=f64, requires_grad=True)
    xg = torch.randn(Cg, dtype=f64, requires_grad=True)
    gy = torch.randn(Cc, dtype=f64)
    y = W @ xg + b
    (gy @ y).backward()
    print(f"x = {np.round(xg.detach().numpy(), 4)}   g = {np.round(gy.numpy(), 4)}")
    print(f"dL/dW = g x^T  (autograd - elle) en büyük fark: {(W.grad - torch.outer(gy, xg.detach())).abs().max().item():.2e}")
    print(f"dL/db = g      (autograd - elle) en büyük fark: {(b.grad - gy).abs().max().item():.2e}")
    print(f"dL/dx = W^T g = 0: |dL/dx| en büyük = {xg.grad.abs().max().item():.2e}")
    with torch.no_grad():
        W -= 0.1 * W.grad
    xg.grad = None
    (gy @ (W @ xg + b)).backward()
    print(f"bir SGD adımından sonra (lr 0.1): W = -0.1 g x^T, dL/dx = W^T g = {np.round(xg.grad.numpy(), 4)}  (sıfır değil)")
    print(f"  elle: -0.1 (g.g) x = {np.round(-0.1 * float(gy @ gy) * xg.detach().numpy(), 4)}")
