def fpn_sifirdan(govde_cik, fpn):
    """Yukarıdan aşağı yol + yanal 1x1 + 3x3 düzeltme + P6 (adım 2 alt örnekleme)."""
    C = list(govde_cik.values())                             # C2..C5
    son = fpn.inner_blocks[-1](C[-1])                        # yanal 1x1 (C5)
    P = [fpn.layer_blocks[-1](son)]
    for i in range(len(C) - 2, -1, -1):
        yanal = fpn.inner_blocks[i](C[i])
        yukaridan = F.interpolate(son, size=yanal.shape[-2:], mode="nearest")
        son = yanal + yukaridan
        P.insert(0, fpn.layer_blocks[i](son))
    P.append(F.max_pool2d(P[-1], kernel_size=1, stride=2))  # P6
    return P

def rpn_sifirdan(model, il, P, on_n, son_n, nms_esik=0.7):
    """Çapa -> nesnelik ve t -> kod çözme -> seviye başına en iyi on_n -> kırp, küçükleri at,
    seviye içinde NMS -> en iyi son_n. Ara sayıları da döndürür."""
    nes, t_liste = model.rpn.head(P)
    A = 3
    nes_d, t_d, seviye = [], [], []
    for l, (o, t) in enumerate(zip(nes, t_liste)):
        N, _, H, W = o.shape
        nes_d.append(o.view(N, A, 1, H, W).permute(0, 3, 4, 1, 2).reshape(-1))   # sıra (y, x, a)
        t_d.append(t.view(N, A, 4, H, W).permute(0, 3, 4, 1, 2).reshape(-1, 4))
        seviye.append(torch.full((H * W * A,), l, device=o.device))
    izg = [p.shape[-2:] for p in P]
    adim = [(il.tensors.shape[-2] // h, il.tensors.shape[-1] // w) for h, w in izg]
    cap = [c.to(P[0].device) for c in capa_uret(((32,), (64,), (128,), (256,), (512,)), (0.5, 1., 2.),
                                                 [tuple(s) for s in izg], adim)]
    sayi = [len(c) for c in cap]
    cap = torch.cat(cap); nes_t = torch.cat(nes_d); t_t = torch.cat(t_d); sev = torch.cat(seviye)
    kutu = coz(t_t.detach(), cap)                           # RPN ağırlıkları (1, 1, 1, 1)
    sec = []
    bas = 0
    for n in sayi:                                          # seviye başına en iyi on_n logit
        k = min(on_n, n)
        sec.append(nes_t[bas:bas + n].topk(k).indices + bas)
        bas += n
    sec = torch.cat(sec)
    n_topk = len(sec)
    k_kutu, k_skor, k_sev = kutu[sec], torch.sigmoid(nes_t[sec]), sev[sec]
    h, w = il.image_sizes[0]
    k_kutu = torch.stack([k_kutu[:, 0].clamp(0, w), k_kutu[:, 1].clamp(0, h),
                          k_kutu[:, 2].clamp(0, w), k_kutu[:, 3].clamp(0, h)], 1)
    kalsin = torch.where(((k_kutu[:, 2] - k_kutu[:, 0]) >= 1e-3) & ((k_kutu[:, 3] - k_kutu[:, 1]) >= 1e-3))[0]
    k_kutu, k_skor, k_sev, sec = k_kutu[kalsin], k_skor[kalsin], k_sev[kalsin], sec[kalsin]
    n_kucuk = len(kalsin)
    kalsin = box_ops.batched_nms(k_kutu, k_skor, k_sev, nms_esik)[:son_n]
    ara = {"capa_seviye": sayi, "topk": n_topk,
           "kucuk_sonrasi": n_kucuk, "son": len(kalsin), "nes_logit": nes_t, "t": t_t, "capa": cap}
    return k_kutu[kalsin], k_skor[kalsin], cap[sec[kalsin]], ara

def akis_sifirdan(model, x_img, on_n=1000, son_n=1000):
    il, _ = model.transform([x_img])
    govde = model.backbone.body(il.tensors)
    P = fpn_sifirdan(govde, model.backbone.fpn)
    oneri, oneri_skor, oneri_capa, ara = rpn_sifirdan(model, il, P, on_n, son_n)
    oz_kutu, sev = coklu_roi_align(P[:4], oneri, il.image_sizes[0])
    kutu, skor, etiket, ara2, _, _ = kafa_son_isle(model, oz_kutu, oneri, il.image_sizes[0])
    kutu = boyut_geri(kutu, il.image_sizes[0], tuple(x_img.shape[-2:]))
    return kutu, skor, etiket, oneri, oneri_capa, il, P, ara, ara2, sev
