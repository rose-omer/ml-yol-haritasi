def gpu1():
    tab = torch.tensor(cipa_tablosu()).cuda()
    cekirdekleri_calistir_isinma()

    baslik("G1", "özel düğüm: creator kayıtsızken ONNX ayrıştırma, sonra kayıt")
    onnx_ozel(GECICI / "0016_v3.onnx", OP_AD)
    m = onnx.load(str(GECICI / "0016_v3.onnx"))
    d = m.graph.node[0]
    print(f"düğüm: op_type={d.op_type} domain={d.domain!r}  öznitelikler="
          f"{[(a.name, helper.get_attribute_value(a) if a.type != 7 else list(a.ints)) for a in d.attribute]}")
    print(f"opset: {[(o.domain, o.version) for o in m.opset_import]}")
    L = Gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    ok = pr.parse_from_file(str(GECICI / "0016_v3.onnx"))
    print(f"creator KAYITSIZ: ayrıştırma ok={ok}  hata={[pr.get_error(i).desc()[:140] for i in range(pr.num_errors)][:1]}")
    v3_kaydet()
    creator = trt.get_plugin_registry().get_creator(OP_AD, "1", NS)
    print(f"kayıttan sonra: get_creator('{OP_AD}', '1', '{NS}') -> {type(creator).__name__}  "
          f"alanlar={[(f.name, f.type.name) for f in creator.field_names]}")
    L = Gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    ok = pr.parse_from_file(str(GECICI / "0016_v3.onnx"))
    ly = net.get_layer(0)
    print(f"creator KAYITLI: ayrıştırma ok={ok}  ağ katman sayısı={net.num_layers}  katman türü={ly.type.name}  "
          f"çıktı sayısı={ly.num_outputs}  çıktı şekilleri={[tuple(ly.get_output(i).shape) for i in range(ly.num_outputs)]}")
