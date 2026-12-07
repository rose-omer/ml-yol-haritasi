class SigmoidParcali(torch.autograd.Function):
    """Parçalı sigmoid kaybı. Girdiler zaten normalize. Bellekte bir anda yalnız (p x p) blok durur.
    Geri geçiş, ileri geçişte saklanmayan blokları yeniden hesaplar (Bölüm 10'daki gradyan)."""

    @staticmethod
    def forward(ctx, xn, yn, t_us, b, p):
        B = xn.shape[0]
        D = B // p                                     # "cihaz" sayısı; her cihazda p çift
        t = t_us.exp()
        toplam = xn.new_zeros(())
        for k in range(D):                             # A: her cihaz k (yerel görüntüler)
            xk = xn[k * p:(k + 1) * p]
            for adim in range(D):                      # B: metinler halka boyunca kayar
                j = (k + adim) % D
                logit = t * (xk @ yn[j * p:(j + 1) * p].T) + b
                if adim == 0:                          # yerel blok: köşegen pozitif
                    z = 2 * torch.eye(p, device=xn.device, dtype=xn.dtype) - 1
                else:                                  # komşu blok: hepsi negatif
                    z = -torch.ones_like(logit)
                toplam = toplam - F.logsigmoid(z * logit).sum()   # C: blok kaybı
        ctx.save_for_backward(xn, yn, t_us, b)
        ctx.p = p
        return toplam / B

    @staticmethod
    def backward(ctx, g):
        xn, yn, t_us, b = ctx.saved_tensors
        p = ctx.p
        B = xn.shape[0]
        D = B // p
        t = t_us.exp()
        dx = torch.zeros_like(xn)
        dy = torch.zeros_like(yn)
        dt_us = xn.new_zeros(())
        db = xn.new_zeros(())
        for k in range(D):
            xk = xn[k * p:(k + 1) * p]
            for adim in range(D):
                j = (k + adim) % D
                yj = yn[j * p:(j + 1) * p]
                s = xk @ yj.T
                hedef = torch.eye(p, device=xn.device, dtype=xn.dtype) if adim == 0 \
                    else torch.zeros(p, p, device=xn.device, dtype=xn.dtype)
                G = (torch.sigmoid(t * s + b) - hedef) / B     # dL/dlogit = (sigma - y01)/B
                dx[k * p:(k + 1) * p] += t * (G @ yj)          # dL/dx_i = t sum_j G_ij y_j
                dy[j * p:(j + 1) * p] += t * (G.T @ xk)        # dL/dy_j = t sum_i G_ij x_i
                dt_us += t * (G * s).sum()                      # dL/dt' = t sum G_ij s_ij
                db += G.sum()                                   # dL/db = sum G_ij
        return g * dx, g * dy, g * dt_us, g * db, None
