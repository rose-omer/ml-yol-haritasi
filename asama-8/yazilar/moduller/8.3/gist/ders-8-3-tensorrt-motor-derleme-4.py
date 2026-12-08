def katman_ozeti(eng):
    """Motor katman bilgisi (JSON): katman listesi ve füzyon sayımı."""
    ins = eng.create_engine_inspector()
    bilgi = json.loads(ins.get_engine_information(trt.LayerInformationFormat.JSON))
    katman = bilgi["Layers"]
    adlar = [k["Name"] if isinstance(k, dict) else k for k in katman]
    tip = collections.Counter((k.get("LayerType") or k.get("ParameterType") or "?") if isinstance(k, dict) else "?"
                              for k in katman)
    yeniden = [a for a in adlar if a.startswith("Reformatting")]
    asil = [a for a in adlar if not a.startswith("Reformatting")]
    desen = collections.Counter(tuple(ad_op(s) for s in a.split(" + ")) for a in asil)
    return adlar, asil, yeniden, tip, desen, katman
