def elle():
    baslik("1. Elle örnek (CPU, float64)")
    f64 = torch.float64
    W0 = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]], dtype=f64)
    x = torch.tensor([1.0, 0.5, 2.0], dtype=f64)
    ys = torch.tensor([3.0, 0.0], dtype=f64)
    A = torch.tensor([[0.5, -1.0, 0.25]], dtype=f64)
    B = torch.zeros(2, 1, dtype=f64)
    r, alpha, eta = 1, 2.0, 0.1
    s = alpha / r
    print("(a) W0 = [[1, 2, 0], [0, 1, -1]], x = [1, 0.5, 2], hedef y* = [3, 0]; r = 1, alpha = 2, s = alpha/r = 2")
    print("    A = [[0.5, -1, 0.25]] (verilen ilk değer), B = 0; L = 1/2 ||h - y*||^2; SGD eta = 0.1")
    print(f"    W0 x = {(W0 @ x).tolist()};  u = A x = {(A @ x).tolist()[0]:.4f}")
    for adim in range(3):
        A.requires_grad_(True)
        B.requires_grad_(True)
        h = W0 @ x + s * (B @ (A @ x))
        L = 0.5 * ((h - ys) ** 2).sum()
        L.backward()
        g = (h - ys).detach()
        u = (A @ x).detach()
        dB_el = s * g[:, None] * u[None, :]
        dA_el = s * (B.detach().T @ g)[:, None] * x[None, :]
        print(f"  adım {adim}: B = {[round(v, 4) for v in B.detach().flatten().tolist()]}  A = {[round(v, 4) for v in A.detach().flatten().tolist()]}")
        print(f"    h = {[round(v, 4) for v in h.detach().tolist()]}  g = h - y* = {[round(v, 4) for v in g.tolist()]}  L = {L.item():.4f}")
        print(f"    dL/dB = s g u^T = {[round(v, 4) for v in B.grad.flatten().tolist()]}  (elle: {[round(v, 4) for v in dB_el.flatten().tolist()]})")
        print(f"    dL/dA = s B^T g x^T = {[round(v, 4) for v in A.grad.flatten().tolist()]}  (elle: {[round(v, 4) for v in dA_el.flatten().tolist()]})")
        print(f"    otograd - elle en büyük fark: {max((B.grad - dB_el).abs().max().item(), (A.grad - dA_el).abs().max().item()):.2e}")
        with torch.no_grad():
            A_yeni, B_yeni = A - eta * A.grad, B - eta * B.grad
        A, B = A_yeni.detach(), B_yeni.detach()
        if adim == 0:
            G0 = g[:, None] * x[None, :]                       # tam ince ayarın gradyanı dL/dW = g x^T
            dW1 = s * (B @ A)
            dW1_f = -eta * s ** 2 * (G0 @ A.T @ A)
            print(f"    adım 0 sonrası Delta W = s B A = {[[round(v, 4) for v in sat] for sat in dW1.tolist()]}; "
                  f"-eta s^2 G A^T A = {[[round(v, 4) for v in sat] for sat in dW1_f.tolist()]}; fark {(dW1 - dW1_f).abs().max().item():.1e}")
    Wb = W0 + s * (B @ A)
    h_birlesik = Wb @ x
    h_ayri = W0 @ x + s * (B @ (A @ x))
    print(f"(b) 3 adım sonra birleştirme: W = W0 + s B A = {[[round(v, 4) for v in sat] for sat in Wb.tolist()]}")
    print(f"    W x = {[round(v, 6) for v in h_birlesik.tolist()]}; ayrı yol W0 x + s B (A x) = {[round(v, 6) for v in h_ayri.tolist()]}; fark {(h_birlesik - h_ayri).abs().max().item():.2e}")
    print(f"    Delta W = s B A, rank = {torch.linalg.matrix_rank(Wb - W0).item()} (r = 1)")

    print("(c) İkisi de sıfır olursa: A = 0, B = 0 -> dL/dA = 0 ve dL/dB = 0 (eğitim hiç başlamaz)")
    A0 = torch.zeros(1, 3, dtype=f64, requires_grad=True)
    B0 = torch.zeros(2, 1, dtype=f64, requires_grad=True)
    h = W0 @ x + s * (B0 @ (A0 @ x))
    (0.5 * ((h - ys) ** 2).sum()).backward()
    print(f"    |dL/dA| = {A0.grad.abs().max().item():.1f}, |dL/dB| = {B0.grad.abs().max().item():.1f}")

    Ao = torch.empty(8, 64, dtype=f64)
    toplam = torch.zeros(64, 64, dtype=f64)
    tohum_sabitle(0)
    for _ in range(4000):
        nn.init.kaiming_uniform_(Ao, a=math.sqrt(5))
        toplam += Ao.T @ Ao
    toplam /= 4000
    kose = toplam - torch.diag(torch.diag(toplam))
    print(f"(c2) SGD ilk adım: E[A^T A] = (r / (3k)) I: r = 8, k = 64: r/(3k) = {8 / (3 * 64):.5f}; 4000 örnekte köşegen ortalaması {torch.diag(toplam).mean().item():.5f}, köşegen dışı |ortalama| {kose.abs().mean().item():.5f}")
    print("(d) alpha ve öğrenme oranı: Adam'ın ilk adımı. Adam'da ilk adım güncellemesi = -lr g/(|g| + eps) ~ -lr işaret(g):")
    print("    g, s ile ölçeklendiği halde güncelleme s'ten bağımsız; Delta W = s Delta B A ~ (alpha/r) lr")
    d_in, d_out, r8 = 64, 96, 8
    tohum_sabitle(0)
    taban = nn.Linear(d_in, d_out).double()
    xb, yb = torch.randn(32, d_in, dtype=f64), torch.randn(32, d_out, dtype=f64)

    def ilk_adim(r, alpha, lr):
        tohum_sabitle(1)
        m = LoRALinear(copy.deepcopy(taban), r, alpha)
        opt = torch.optim.Adam([m.A, m.B], lr=lr)
        kayip = ((m(xb) - yb) ** 2).mean()
        kayip.backward()
        opt.step()
        return m.delta().detach()

    d1 = ilk_adim(r8, 8.0, 1e-3)
    for alpha, lr in ((4.0, 2e-3), (16.0, 5e-4), (8.0, 2e-3)):
        d2 = ilk_adim(r8, alpha, lr)
        print(f"    r = 8: (alpha = 8, lr = 1e-3) ile (alpha = {alpha:g}, lr = {lr:g}) Delta W farkı / ||Delta W|| = {((d1 - d2).norm() / d1.norm()).item():.2e}"
              f"  (alpha*lr {'eşit' if abs(alpha * lr - 8e-3) < 1e-12 else 'farklı'})")
    print("    ilk Adam adımından sonra ||Delta W||_F (alpha = r, yani s = 1; ve alpha = 16 sabit):")
    for r in (1, 2, 4, 8, 16, 32):
        n1 = ilk_adim(r, float(r), 1e-3).norm().item()
        n2 = ilk_adim(r, 16.0, 1e-3).norm().item()
        print(f"      r = {r:2d}: alpha = r: {n1:.5f}   alpha = 16: {n2:.5f}")
