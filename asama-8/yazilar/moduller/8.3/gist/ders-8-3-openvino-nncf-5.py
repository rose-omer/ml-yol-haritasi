def asama_denetim():
    import nncf
    import openvino as ov
    core = ov.Core()
    m = core.read_model(str(IR32))
    cal = nncf.Dataset(kalibrasyon_dizisi())
    gor_v = goruntu_yukle(VAL, val_listesi(500))
    dogr = gor_v[:100]
    sec = list(range(0, 100, 2))                       # denetim görüntüleri: 50 adet
    cm32 = core.compile_model(m, "CPU", F32)
    tp, fp, fn = f1_say(ov_tahminci(cm32), [dogr[i] for i in sec])
    f1_fp32 = f1(tp, fp, fn)
    print(f"D1 FP32 F1 (skor>=0,25, IoU>=0,5; denetim kümesi {len(sec)} görüntü): tp={tp}, fp={fp}, fn={fn}, F1={f1_fp32:.4f}")

    def dogrulama(model, ogeler):
        tah = ov_tahminci(model)
        tp = fp = fn = 0
        for i in ogeler:
            a, b, c = f1_say(tah, [dogr[i]])
            tp += a; fp += b; fn += c
        return f1(tp, fp, fn), None

    val = nncf.Dataset(sec)
    t = time.perf_counter()
    ad = nncf.AdvancedAccuracyRestorerParameters(max_num_iterations=8, ranking_subset_size=10)
    qa = sessiz(nncf.quantize_with_accuracy_control, m, cal, val, dogrulama, max_drop=0.01, drop_type=nncf.DropType.ABSOLUTE,
                preset=nncf.QuantizationPreset.PERFORMANCE, subset_size=128, advanced_accuracy_restorer_parameters=ad)
    sn = time.perf_counter() - t
    from collections import Counter
    sayac = Counter(op.get_type_name() for op in qa.get_ops())
    d = TMP / "ir_int8_denetim"
    ov.save_model(qa, str(d / "yolo11n.xml"), compress_to_fp16=False)
    cmq = core.compile_model(qa, "CPU", F32)
    tp, fp, fn = f1_say(ov_tahminci(cmq), [dogr[i] for i in sec])
    fq_d = f1(tp, fp, fn)
    # düz PTQ (aynı preset) ile karşılaştır
    qd = sessiz(nncf.quantize, m, cal, preset=nncf.QuantizationPreset.PERFORMANCE, subset_size=128)
    sayac_d = Counter(op.get_type_name() for op in qd.get_ops())
    cmd = core.compile_model(qd, "CPU", F32)
    tp, fp, fn = f1_say(ov_tahminci(cmd), [dogr[i] for i in sec])
    f1_duz = f1(tp, fp, fn)
    print(f"D2 düz PTQ (PERFORMANCE): FakeQuantize {sayac_d.get('FakeQuantize', 0)}, F1 {f1_duz:.4f}, düşüş {f1_fp32 - f1_duz:+.4f}")
    print(f"D2 doğruluk denetimli (max_drop=0,01, mutlak): {sn:.1f} sn; FakeQuantize {sayac.get('FakeQuantize', 0)}, F1 {fq_d:.4f}, düşüş {f1_fp32 - fq_d:+.4f}")
    gv = gor_v[100:]
    mp_d = coco_map(ov_tahminci(cmd), gv, None)
    mp_a = coco_map(ov_tahminci(cmq), gv, None)
    print(f"D3 nihai mAP@0,5:0,95 (görüntü 100-499): düz PTQ {mp_d[0]:.4f}; denetimli {mp_a[0]:.4f}")
    print(f"D3 bin boyutu: düz {mb(TMP / 'ir_int8_A' / 'yolo11n.bin') if (TMP / 'ir_int8_A').exists() else float('nan'):.2f} MiB; denetimli {mb(d / 'yolo11n.bin'):.2f} MiB")
    sonuc_yaz(denetim=dict(f1_fp32=f1_fp32, f1_duz=f1_duz, f1_den=fq_d, fq_duz=sayac_d.get("FakeQuantize", 0),
                           fq_den=sayac.get("FakeQuantize", 0), sn=sn, map_duz=mp_d[0], map_den=mp_a[0]))
    print(f"D4 kaldırılan API: hasattr(nncf, 'create_compressed_model') = {hasattr(nncf, 'create_compressed_model')}; "
          f"hasattr(nncf.torch, 'create_compressed_model') = {hasattr(__import__('nncf.torch', fromlist=['x']), 'create_compressed_model')}; "
          f"hasattr(nncf.torch, 'wrap_model') = {hasattr(__import__('nncf.torch', fromlist=['x']), 'wrap_model')}")
