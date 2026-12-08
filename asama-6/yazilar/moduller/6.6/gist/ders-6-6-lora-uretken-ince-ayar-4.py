def testler(o, taban):
    baslik("4. Testler: başlangıç eşitliği, merge eşitliği, PEFT")
    # (a) float64 tek katman
    tohum_sabitle(0)
    lin = nn.Linear(128, 384).double().to(CIHAZ)
    L = LoRALinear(copy.deepcopy(lin), 4, 4.0)
    x = torch.randn(64, 128, dtype=torch.float64, device=CIHAZ)
    print(f"(a) tek katman, float64 (128 -> 384, r = 4): B = 0 iken |LoRA(x) - W0 x| en büyük = {(L(x) - lin(x)).abs().max().item():.1e}")
    with torch.no_grad():
        L.B.normal_(0, 0.1)
    m_ = birlestir(nn.ModuleDict({"bloklar": nn.ModuleDict({"0": nn.ModuleDict({"dikkat": nn.ModuleDict({"qkv": L})})})}))
    birl = m_["bloklar"]["0"]["dikkat"]["qkv"]
    print(f"    B != 0: |merge(x) - LoRA(x)| en büyük = {(birl(x) - L(x)).abs().max().item():.1e} (float64); |LoRA(x) - W0 x| = {(L(x) - lin(x)).abs().max().item():.2e}")
    print(f"    rank(Delta W) = {torch.linalg.matrix_rank(L.delta()).item()} (r = 4); ||Delta W||_F = {L.delta().norm().item():.4f}")
    # (b) model düzeyi: başlangıç eşitliği (DiT, eğitilmiş taban)
    tohum_sabitle(5)
    z = torch.randn(256, 1, 4, 4, device=CIHAZ)
    t = torch.rand(256, device=CIHAZ)
    y = torch.randint(0, 8, (256,), device=CIHAZ)
    taban.eval()
    with torch.no_grad():
        y0 = taban(z, t, y)
        k = lora_ekle(copy.deepcopy(taban), TUM, 4)
        y1 = k(z, t, y)
    print(f"(b) DiT (eğitilmiş, float32), LoRA tüm doğrusal katmanlara r = 4, B = 0: |çıktı - taban çıktısı| en büyük = {(y1 - y0).abs().max().item():.1e}; LoRA parametresi {lora_sayisi(k)}")
    # (c) B != 0: merge eşitliği (model düzeyi, float32)
    with torch.no_grad():
        for _, mm in lora_modulleri(k):
            mm.B.normal_(0, 0.05)
        ya = k(z, t, y)
        km = birlestir(k)
        yb = km(z, t, y)
    print(f"(c) B ~ N(0, 0.05^2): LoRA'lı çıktı ile taban farkı {(ya - y0).abs().max().item():.3f}; merge sonrası düz DiT çıktısı - LoRA'lı çıktı en büyük fark {(ya - yb).abs().max().item():.1e}"
          f" (göreli {((ya - yb).norm() / ya.norm()).item():.1e}); merge modelinde LoRALinear sayısı {len(lora_modulleri(km))}")
    # (d) PEFT çapraz denetimi
    try:
        from peft import LoraConfig, inject_adapter_in_model
        pm = copy.deepcopy(taban)
        pm = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=4, target_modules=["qkv", "cik"], init_lora_weights=True), pm)
        with torch.no_grad():
            yp0 = pm(z, t, y)
        print(f"(d) PEFT (inject_adapter_in_model, r = 4, alpha = 4, qkv ve cik): B = 0 iken |PEFT - taban| en büyük = {(yp0 - y0).abs().max().item():.1e}")
        ben = lora_ekle(copy.deepcopy(taban), DIKKAT, 4)
        sd = dict(pm.named_modules())
        with torch.no_grad():
            for ad, mm in lora_modulleri(ben):
                mm.A.normal_(0, 0.1)
                mm.B.normal_(0, 0.05)
                pl = sd[ad]
                pl.lora_A["default"].weight.copy_(mm.A)
                pl.lora_B["default"].weight.copy_(mm.B)
            yb_ = ben(z, t, y)
            yp = pm(z, t, y)
        print(f"    aynı A, B ile: |benim LoRALinear - PEFT| en büyük = {(yb_ - yp).abs().max().item():.1e}; PEFT katman sınıfı: {type(sd['bloklar.0.dikkat.qkv']).__name__}")
        for _, mm in sd.items():
            if hasattr(mm, "merge") and hasattr(mm, "lora_A"):
                mm.merge()
        with torch.no_grad():
            ypm = pm(z, t, y)
        km2 = birlestir(ben)
        with torch.no_grad():
            ykm = km2(z, t, y)
        print(f"    PEFT merge() sonrası - benim birlestir() sonrası en büyük fark {(ypm - ykm).abs().max().item():.1e}")
    except Exception as e:
        print(f"(d) PEFT denetimi atlandı: {type(e).__name__}: {str(e)[:100]}")
