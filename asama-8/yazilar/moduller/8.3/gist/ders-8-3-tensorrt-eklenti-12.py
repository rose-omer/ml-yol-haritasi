def yukle():
    tab = torch.tensor(cipa_tablosu()).cuda()
    baslik("Y1", "yeni süreç: V3 planı, creator kayıtsız")
    plan_v3 = (GECICI / "0016_v3.plan").read_bytes()
    L = Gunluk()
    eng = trt.Runtime(L).deserialize_cuda_engine(plan_v3)
    hata = [m for s, m in L.kayit if s <= 1]
    print(f"deserialize_cuda_engine -> {'None' if eng is None else 'motor'};  ilk hata iletisi: {hata[0][:170] if hata else '-'}")
    if eng is not None:
        L.kayit.clear()
        ctx = eng.create_execution_context()
        hata = [m for s, m in L.kayit if s <= 1]
        print(f"create_execution_context -> {'None' if ctx is None else 'bağlam'};  ilk hata iletisi: {hata[0][:200] if hata else '-'}")
    baslik("Y2", "creator kaydı sonrası")
    v3_kaydet()
    for ad in ("v3", "qdp"):
        plan = (GECICI / f"0016_{ad}.plan").read_bytes()
        mt = Motor(plan, ad)
        for bt in (1, 8):
            dd, cc = girdiler(bt)
            e1, e2, e3 = karsilastir(mt, dd, cc, tab)
            print(f"{ad}: yüklenen plan, batch {bt}: max|kutu-ref|={e1:.3e} max|skor-ref|={e2:.3e} kimlik farklı={e3}")
    print(f"süreç kimliği: {os.getpid()} (derleyen süreçten farklı); eklenti çağrıları V3={V3_IZ['cagri']} QDP={QDP_IZ['cagri']}")
