def egit_bas(Fx, y, lam=LAM, C=10):
    """L2'li softmax regresyonu, LBFGS. Kayıp = ort. CE + lam/2 * ||W||^2 (sapma düzenlileşmez)."""
    W = torch.zeros(Fx.shape[1], C, device=cihaz, requires_grad=True)
    b = torch.zeros(C, device=cihaz, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=100, history_size=20, line_search_fn="strong_wolfe")

    def kap():
        opt.zero_grad()
        l = F.cross_entropy(Fx @ W + b, y) + lam / 2 * (W ** 2).sum()
        l.backward()
        return l
    opt.step(kap)
    return W.detach(), b.detach()


def olasilik(Fx, Wb):
    return torch.softmax(Fx @ Wb[0] + Wb[1], -1)


def dogruluk(Wb):
    return (olasilik(Fte, Wb).argmax(1) == Yte_t).float().mean().item()
tam = egit_bas(Fhav, Yhav_t)
