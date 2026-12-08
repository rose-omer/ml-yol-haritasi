def agirlikli_kayip(onek, baglam, devam, tau=5):
    """L_i(z) = -sum_t w_t log p(x_{i+t} | z, x_{1:i-1}, x_{i:i+t-1}); w_t ~ max(0, 1 - 0.2 t), toplamı 1."""
    a = tok(onek, add_special_tokens=False).input_ids if onek else []
    b = tok(baglam, add_special_tokens=False).input_ids
    c = tok(devam, add_special_tokens=False).input_ids[:tau]
    ids = torch.tensor([a + b + c], device=CIHAZ)
    lp = torch.log_softmax(model(ids).logits[0].float(), -1)
    bas = len(a) + len(b)
    nll = torch.stack([-lp[bas + t - 1, c[t]] for t in range(len(c))]).cpu().numpy()
    ww = np.maximum(0, 1 - 0.2 * np.arange(len(c)))
    return float((ww / ww.sum() * nll).sum()), nll
