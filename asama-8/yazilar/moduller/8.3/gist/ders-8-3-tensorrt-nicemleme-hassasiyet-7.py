    baslik(5, "Q/DQ yerleşimi: INT8 modelde ilk bottleneck bloğu (ağırlık Q/DQ hariç)")
    m = onnx.load(g("int8_ent.onnx"))
    init = {i.name for i in m.graph.initializer}
    ns = [n for n in m.graph.node if "weight_" not in n.name]
    for n in ns[:24]:
        print(f"{n.op_type:16s} {n.name:28s} girdi={n.input[0]:30s} -> {n.output[0]}")
    uretici = {o: n.op_type for n in m.graph.node for o in n.output}
    tuket = collections.Counter()
    for n in m.graph.node:
        for i in n.input:
            if uretici.get(i) == "DequantizeLinear":
                tuket[n.op_type] += 1
    print(f"DQ çıktısını tüketen işlemler (ağırlık DQ dahil): {dict(tuket)}")
    ek = collections.Counter(tuple(uretici.get(i, "?") for i in n.input) for n in m.graph.node if n.op_type == "Add")
    print(f"Add girdilerinin üreticileri: {dict(ek)}")
    gemm = [n for n in m.graph.node if n.op_type == "Gemm"][0]
    print(f"Gemm (fc) girdi üreticileri: {[uretici.get(i, 'ağırlık') for i in gemm.input]}")
