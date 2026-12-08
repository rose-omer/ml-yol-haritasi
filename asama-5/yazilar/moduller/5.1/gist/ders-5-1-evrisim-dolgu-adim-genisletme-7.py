# ------------------------------------------------------------------ 6
print("\n=== 6. Parametre ve MAC sayısı ===")
ornekler = [(3, 64, 7, 2, 3, 1, 224), (64, 64, 3, 1, 1, 1, 56), (256, 256, 3, 1, 1, 1, 14),
            (64, 128, 3, 2, 1, 1, 56), (256, 64, 1, 1, 0, 1, 56), (64, 64, 3, 1, 2, 2, 56)]
print(" C_in C_out k s p d   H -> H_out |  param(formül) param(nn) |   MAC(formül)  FLOP(sayaç)/2")
for (ci, co, k, s, p, d, H) in ornekler:
    katman = nn.Conv2d(ci, co, k, stride=s, padding=p, dilation=d)
    Ho = cikis_boyu(H, k, p, s, d)
    param_f = co * ci * k * k + co
    param_n = sum(q.numel() for q in katman.parameters())
    mac_f = Ho * Ho * co * ci * k * k
    with FlopCounterMode(display=False) as sayac:
        with torch.no_grad():
            katman(torch.zeros(1, ci, H, H))
    flop = sayac.get_total_flops()
    print(f" {ci:4d} {co:4d} {k} {s} {p} {d} {H:3d} -> {Ho:3d}  | {param_f:10,d} {param_n:10,d} | "
          f"{mac_f:13,d} {flop // 2:13,d}")
ci, co, H = 3, 64, 32
conv_p = co * ci * 3 * 3 + co
fc_p = (ci * H * H) * (co * H * H) + co * H * H
print(f"3x32x32 -> 64x32x32: evrişim {conv_p:,d} parametre; aynı girdi/çıktı boyunda tam bağlı katman "
      f"{fc_p:,d} parametre; oran {fc_p / conv_p:,.0f}")
