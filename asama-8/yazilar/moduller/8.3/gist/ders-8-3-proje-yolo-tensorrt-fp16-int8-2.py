def gruplar(onnx_yolu):
    import onnx
    m = onnx.load(onnx_yolu)
    d = collections.defaultdict(list)
    for n in m.graph.node:
        if n.op_type == "Conv":
            d[grup_adi(n, n.input[1])].append("^" + re.escape(n.name) + "$")     # ModelOpt adı düzenli ifade sayar: tam eşleşme
        elif n.op_type == "MatMul":
            d["matmul"].append("^" + re.escape(n.name) + "$")
    return dict(sorted(d.items()))
