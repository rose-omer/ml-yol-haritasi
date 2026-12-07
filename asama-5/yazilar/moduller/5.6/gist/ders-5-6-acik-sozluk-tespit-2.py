def owl_sinif_basligi(m, ozn, q):
    """Sıfırdan: logit = (cos(Wx, q) + kayma(x)) * (elu(ölçek(x)) + 1)."""
    h = m.class_head
    c = h.dense0(ozn)
    c = c / (torch.linalg.norm(c, dim=-1, keepdim=True) + 1e-6)
    q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-6)
    cos = c @ q.T
    kayma = h.logit_shift(ozn)
    olcek = F.elu(h.logit_scale(ozn)) + 1
    return (cos + kayma) * olcek, kayma, olcek

def owl_kutu_basligi(m, ozn, ng=60):
    """Sıfırdan: kutu = sigmoid(MLP(x) + b), b: ızgara koordinatının ve yama boyutunun ters sigmoidi.
    HF kodunda koordinat (j + 1) / ng: yamanın sağ-alt köşesi (özgün OWL-ViT uygulamasından devralınmış)."""
    d = m.box_head(ozn)
    eps = 1e-4
    ax = (torch.arange(ng, device=ozn.device) + 1.0) / ng
    cy, cx = torch.meshgrid(ax, ax, indexing="ij")
    merkez = torch.stack([cx, cy], -1).reshape(-1, 2).clamp(0, 1)
    boyut = torch.full_like(merkez, 1.0 / ng)
    inv = lambda x: torch.log(x + eps) - torch.log1p(-x + eps)
    bias = torch.cat([inv(merkez), inv(boyut)], -1)
    return torch.sigmoid(d + bias)
