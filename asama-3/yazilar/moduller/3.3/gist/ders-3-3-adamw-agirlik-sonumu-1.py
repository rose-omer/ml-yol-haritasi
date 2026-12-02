# boyut sayısı (ndim) 2'den küçük tensörler (sapma, LayerNorm ağırlığı) sönümsüz gruba girer
decay, no_decay = [], []
for ad, p in model.named_parameters():
    if not p.requires_grad:
        continue
    (decay if p.ndim >= 2 else no_decay).append(p)

opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.05},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
