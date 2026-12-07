def deney_olcek(o, taban, taban_z):
    baslik("9. E5 çıkarımda ölçekle karıştırma: W = W0 + s (alpha/r) B A (LoRA r=4 dikkat + gömme; n = 32; tohum 0)")
    lm, _ = ince_ayar(o, taban, "lora", YENI, 0)
    print(f"{'s':>5s} {'FID(9)':>9s} {'tutarlılık(9)':>14s} {'tutarlılık(0-7)':>16s} {'sapma(0-7)':>11s}  merge farkı (|çıktı(LoRA, s) - çıktı(merge, s)|)")
    sat = []
    tohum_sabitle(5)
    z = torch.randn(256, 1, 4, 4, device=CIHAZ)
    t = torch.rand(256, device=CIHAZ)
    y = torch.randint(0, 8, (256,), device=CIHAZ)
    for s in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        for _, mm in lora_modulleri(lm):
            mm.s = s
        fid, cons, _ = olc_yeni(o, lm)
        ck, sp = olc_koruma(o, lm, taban_z)
        with torch.no_grad():
            fark = (lm(z, t, y) - birlestir(lm, s)(z, t, y)).abs().max().item()
        sat.append((s, fid, cons, ck, sp))
        print(f"{s:5.2f} {fid:9.2f} {cons:14.4f} {ck:16.4f} {sp:11.4f}  {fark:.1e}", flush=True)
    for _, mm in lora_modulleri(lm):
        mm.s = 1.0
    return sat
