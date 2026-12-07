def teshis():
    """Plan içindeki katmanlar: derlemeden sonra kalan katman sayısı ve Reformat/Cast/nicemleme katmanı sayısı."""
    trt_yukle()
    baslik("S1", "Plan içi katman dağılımı (IEngineInspector, batch 8 planı)")
    for ad in ["fp32", "fp16", "int8_karma", "int8_genis"]:
        rt = trt.Runtime(gunluk())
        eng = rt.deserialize_cuda_engine(Path(plan_yolu(ad, 8)).read_bytes())
        bilgi = json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
        ad_l = [(l["Name"] if isinstance(l, dict) else str(l)) for l in bilgi["Layers"]]
        kok = collections.Counter()
        for n in ad_l:
            kok["Reformat" if "eformat" in n else "Cast" if "Cast" in n else "Q/DQ" if ("Quantize" in n or "Dequantize" in n) else "diğer"] += 1
        print(f"{ad:11s} motor katmanı {len(ad_l):4d}  {dict(kok)}")
        del eng
