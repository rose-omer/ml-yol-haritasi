def taban_capalar(boyutlar, oranlar, dtype=torch.float32):
    """Bir konumdaki çapalar, merkez (0, 0). oran r = h / w (torchvision kuralı).
    h = s*sqrt(r), w = s/sqrt(r): alan s^2 korunur. Köşeler tam sayıya yuvarlanır."""
    s = torch.as_tensor(boyutlar, dtype=dtype)
    r = torch.as_tensor(oranlar, dtype=dtype)
    h_or = torch.sqrt(r)
    w_or = 1 / h_or
    ws = (w_or[:, None] * s[None, :]).reshape(-1)          # sıra: önce oran, sonra boyut
    hs = (h_or[:, None] * s[None, :]).reshape(-1)
    return (torch.stack([-ws, -hs, ws, hs], dim=1) / 2).round()

def capa_uret(boyutlar, oranlar, izgaralar, adimlar, dtype=torch.float32):
    """Her seviye için (H*W*A, 4) çapa; sıra (y, x, çapa). Kaydırma = indis * adım."""
    hepsi = []
    for boy, (H, W), (sh, sw) in zip(boyutlar, izgaralar, adimlar):
        taban = taban_capalar(boy, oranlar, dtype)
        xs = torch.arange(W, dtype=torch.int32) * sw
        ys = torch.arange(H, dtype=torch.int32) * sh
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        kay = torch.stack([xx.reshape(-1), yy.reshape(-1), xx.reshape(-1), yy.reshape(-1)], 1)
        hepsi.append((kay.view(-1, 1, 4) + taban.view(1, -1, 4)).reshape(-1, 4))
    return hepsi
