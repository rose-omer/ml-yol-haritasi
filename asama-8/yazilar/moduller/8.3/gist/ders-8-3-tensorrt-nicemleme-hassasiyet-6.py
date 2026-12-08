    baslik(4, "ModelOpt ile açık nicemleme (kalibrasyon CPU'da)")
    bd = blok_dugumleri(y32)
    print(f"blok -> evrişim sayısı: {len(bd)} anahtar; stem {bd['stem']}, fc {bd['fc']}")
    surel = {}
    for ad, mod, yon, n in (("int8_ent", "int8", "entropy", 256), ("int8_max", "int8", "max", 256),
                            ("fp8_max", "fp8", "max", 256), ("int8_ent_n16", "int8", "entropy", 16),
                            ("int8_koru", "int8", "entropy", 256)):
        haric = [f"^{n}$" for n in bd["stem"] + bd["fc"]] if ad == "int8_koru" else None
        yol, sn = nicemle(ad, mod, yon, n, haric)
        sn = sn or oku().get("nicemle_sure", {}).get(ad, 0.0)          # önbellekteki modelin ilk süresi
        c = qdq_say(yol)
        m = onnx.load(yol)
        ops = collections.Counter(x.op_type for x in m.graph.node)
        print(f"{ad:13s} mod={mod} yöntem={yon:7s} görüntü={n:3d}  nicemleme {sn:5.1f} sn  Q/DQ {dict(c)}  "
              f"Conv {ops['Conv']} Gemm {ops['Gemm']}  dosya {Path(yol).stat().st_size / 2 ** 20:.1f} MiB")
        surel[ad] = sn
    kaydet("nicemle_sure", surel)
    y448 = fp8_448()
    print(f"fp8_448       fp8_max ölçekleri x (127/448)^2 ile çarpıldı (ONNX yeniden yazıldı, kalibrasyon yok)  "
          f"dosya {Path(y448).stat().st_size / 2 ** 20:.1f} MiB")
