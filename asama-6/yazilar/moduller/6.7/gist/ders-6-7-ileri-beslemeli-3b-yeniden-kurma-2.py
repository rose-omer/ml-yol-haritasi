def yama_ozellik(img):
    """YAMA x YAMA x 3 boyutlu yama; her piksel için ortalaması çıkarılmış, birim sapmalı (kaba ZNCC özniteliği)."""
    x = img.permute(2, 0, 1)[None].float()
    k = YAMA // 2
    p = F.unfold(F.pad(x, (k, k, k, k), mode="replicate"), YAMA)    # (1, 3 YAMA^2, H*W)
    p = p - p.mean(1, keepdim=True)
    p = p / (p.std(1, keepdim=True, unbiased=False) + 1e-3)
    return p.reshape(1, 3 * YAMA * YAMA, H, W)


F0, F1 = yama_ozellik(img0).to(DEV), yama_ozellik(img1).to(DEV)
Cc = F0.shape[1]
cost = torch.zeros(D, H, W, device=DEV)
for m in range(D):
    Xm = geri_izdusur(torch.full((H, W), G[m].item(), dtype=D64), K, R0, t0, H, W)
    uvm, _ = izdusur(Xm, K, R1, t1)
    grid = torch.stack([uvm[..., 0] / W * 2 - 1, uvm[..., 1] / H * 2 - 1], -1)[None].float().to(DEV)
    Fw = F.grid_sample(F1, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    cost[m] = (F0 * Fw).sum(1)[0] / math.sqrt(Cc)             # (3): F^i . F^{j->i}_{d_m} / sqrt(C)
