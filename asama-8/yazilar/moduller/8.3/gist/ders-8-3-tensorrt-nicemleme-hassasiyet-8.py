    baslik(6, "Kalibrasyon ölçekleri: max = ölçülen tepe; entropi eşiği tepeden ne kadar küçük")
    tens = {}
    for ad in ("int8_max", "int8_ent", "int8_ent_n16", "fp8_max"):
        tens[ad] = etkinlestirme_olcekleri(g(ad + ".onnx"))
    adlar = [a for a in tens["int8_max"] if a != "girdi_cast_to_fp16"]
    m32 = onnx.load(y32)
    var = {o for n in m32.graph.node for o in n.output}
    adlar = [a for a in adlar if a in var]
    mm = onnx.load(y32)
    for a in adlar:
        mm.graph.output.append(onnx.helper.make_tensor_value_info(a, onnx.TensorProto.FLOAT, None))
    oturum = ort.InferenceSession(mm.SerializeToString(), providers=["CPUExecutionProvider"])
    amax = {a: 0.0 for a in adlar}
    cal = normla(cx)
    for i in range(0, 256, 32):
        for a, r in zip(["logit"] + adlar, oturum.run(None, {GIRDI: cal[i:i + 32]})):
            if a != "logit":
                amax[a] = max(amax[a], float(np.abs(r).max()))
    kaydet("amax", amax)
    print(f"karşılaştırılan etkinleştirme tensörü sayısı: {len(adlar)}  (ölçülen tepe: 256 kalibrasyon görüntüsü, FP32, CPU)")
    for ad, kat in (("int8_max", 127), ("int8_ent", 127), ("int8_ent_n16", 127), ("fp8_max", 448)):
        ortak = [a for a in adlar if a in tens[ad]]                 # FP8'de stem evrişimi nicemlenmez
        r = np.array([kat * tens[ad][a] / amax[a] for a in ortak])
        print(f"{ad:13s} T/tepe = kat*ölçek/amax:  medyan {np.median(r):.4f}  en küçük {r.min():.4f}  "
              f"en büyük {r.max():.4f}  T<0.9*tepe olan tensör: {int((r < 0.9).sum())}/{len(r)}")
    r = np.array([127 * tens["int8_ent"][a] / amax[a] for a in adlar])
    sira = np.argsort(r)[:3]
    print("entropi: en çok kırpılan 3 tensör: " + "; ".join(f"{adlar[i]} T/tepe={r[i]:.3f} (tepe {amax[adlar[i]]:.2f})" for i in sira))
    a16 = etkinlestirme_olcekleri(g("int8_ent_n16.onnx"))
    ae = tens["int8_ent"]
    print(f"entropi: 256 ve 16 görüntüyle ölçeği farklı çıkan tensör: {sum(ae[k] != a16[k] for k in ae)}/{len(ae)}")
    kaydet("oran_ent", r.tolist())
    kaydet("oran_max", [127 * tens["int8_max"][a] / amax[a] for a in adlar])
    print(f"\nGPU belleği kullanılmadı: {not torch.cuda.is_initialized()}")


# ================================================================ TensorRT ortak
