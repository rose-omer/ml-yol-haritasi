def asama_ppp():
    import openvino as ov
    from openvino import Layout, Type
    from openvino.preprocess import ColorFormat, PrePostProcessor
    core = ov.Core()
    m = core.read_model(str(IR32))
    ppp = PrePostProcessor(core.read_model(str(IR32)))        # build() modeli yerinde değiştirir: ayrı kopya
    ppp.input().tensor().set_element_type(Type.u8).set_layout(Layout("NHWC")).set_color_format(ColorFormat.BGR)
    ppp.input().model().set_layout(Layout("NCHW"))
    ppp.input().preprocess().convert_element_type(Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
    mp = ppp.build()
    print(f"P1 PrePostProcessor sonrası girdi: {mp.inputs[0].partial_shape} {mp.inputs[0].element_type}; ilk girdi adı {mp.inputs[0].get_any_name()}")
    ov.save_model(mp, str(TMP / "ir_fp32_ppp" / "yolo11n.xml"), compress_to_fp16=False)
    gor = goruntu_yukle(VAL, val_listesi(30))
    cm_a = core.compile_model(m, "CPU", {**F32, "PERFORMANCE_HINT": "LATENCY"})
    cm_b = core.compile_model(mp, "CPU", {**F32, "PERFORMANCE_HINT": "LATENCY"})
    ra, rb = cm_a.create_infer_request(), cm_b.create_infer_request()
    mx = 0.0
    for v in gor[:10]:
        ya = ra.infer({0: onisle(v["lb"])})[0]
        yb = rb.infer({0: v["lb"][None]})[0]
        mx = max(mx, float(np.abs(ya - yb).max()))
    print(f"P2 elle ön işleme ile gömülü ön işleme: 10 görüntüde maks |çıktı farkı| = {mx:.2e}")
    # süre: ön işleme + çıkarım
    ta, tb, pa = [], [], []
    lb = gor[0]["lb"]
    for tur in range(3):
        for _ in range(100):
            t0 = time.perf_counter(); x = onisle(lb); t1 = time.perf_counter(); ra.infer({0: x}); t2 = time.perf_counter()
            pa.append((t1 - t0) * 1e3); ta.append((t2 - t0) * 1e3)
            t0 = time.perf_counter(); rb.infer({0: lb[None]}); t1 = time.perf_counter()
            tb.append((t1 - t0) * 1e3)
    a50, a95 = p50_p95(ta); b50, b95 = p50_p95(tb)
    print(f"P3 numpy ön işleme (RGB, NCHW, f32, /255) tek başına: p50 {p50_p95(pa)[0]:.2f} ms")
    print(f"P3 uçtan uca (ön işleme + çıkarım), elle: p50 {a50:.2f} ms, p95 {a95:.2f} ms")
    print(f"P3 uçtan uca, PrePostProcessor gömülü: p50 {b50:.2f} ms, p95 {b95:.2f} ms")
    print(f"P3 girdi baytı: elle f32 NCHW {1 * 3 * S * S * 4 / 2 ** 20:.2f} MiB; gömülü u8 NHWC {1 * 3 * S * S / 2 ** 20:.2f} MiB")
    sonuc_yaz(ppp=dict(elle_p50=a50, gomulu_p50=b50, onisle_p50=p50_p95(pa)[0]))
