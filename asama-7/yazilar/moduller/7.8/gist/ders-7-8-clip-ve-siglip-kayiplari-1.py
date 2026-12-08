def clip_kaybi(x, y, t_us):
    """Simetrik kontrastif kayıp (CLIP Şekil 3; SigLIP §3.1).
    x, y: (B, d) ham gömmeler; t_us = t' (t = e^{t'}, logit ölçeği)."""
    x = F.normalize(x, dim=-1)                         # L2 normalizasyon: ||x_i|| = 1
    y = F.normalize(y, dim=-1)
    logit = t_us.exp() * (x @ y.T)                     # (B, B): logit_ij = t x_i^T y_j
    etiket = torch.arange(x.shape[0], device=x.device)  # doğru eş köşegende
    L_I = F.cross_entropy(logit, etiket)               # satır softmax'ı: görüntü -> metin
    L_T = F.cross_entropy(logit.T, etiket)             # sütun softmax'ı: metin -> görüntü
    return (L_I + L_T) / 2


def siglip_kaybi(x, y, t_us, b):
    """Sigmoid kaybı (SigLIP Algoritma 1): -(1/B) sum_ij ln sigma(z_ij (t x_i^T y_j + b))."""
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    B = x.shape[0]
    logit = t_us.exp() * (x @ y.T) + b
    z = 2 * torch.eye(B, device=x.device, dtype=x.dtype) - 1   # köşegen +1, geri kalan -1
    return -F.logsigmoid(z * logit).sum() / B
