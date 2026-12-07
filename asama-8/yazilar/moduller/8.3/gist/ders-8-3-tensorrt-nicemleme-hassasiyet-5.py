def blok_dugumleri(yol):
    """{'stem': [conv adı], 'layer1.0': [...], ..., 'fc': [gemm adı]} — ağırlık adından."""
    import onnx
    m = onnx.load(yol)
    d = collections.defaultdict(list)
    for n in m.graph.node:
        if n.op_type == "Conv":
            w = n.input[1]
            b = re.match(r"(layer\d\.\d+)\.", w)
            d[b.group(1) if b else "stem"].append(n.name)
        elif n.op_type == "Gemm":
            d["fc"].append(n.name)
    return dict(d)


def nicemle(ad, mod, yontem, n_cal, haric=None):
    """ModelOpt ile Q/DQ ekler (açık nicemleme). Kalibrasyon CPU'da koşar."""
    yol = g(ad + ".onnx")
    if Path(yol).exists():
        return yol, 0.0
    import modelopt.onnx.quantization as q
    _, _, cal = veri_yukle()
    t = time.perf_counter()
    sessiz(q.quantize, onnx_fp32(), quantize_mode=mod, calibration_data={GIRDI: normla(cal[:n_cal])},
           calibration_method=yontem, calibration_eps=["cpu"], output_path=yol,
           nodes_to_exclude=haric, log_level="ERROR")
    return yol, time.perf_counter() - t


def fp8_448(kaynak="fp8_max"):
    """ModelOpt'un FP8 ölçeği amax/36'dır (INT8 ölçeği x 448/127). Ölçeği amax/448'e çeker: x 127^2/448^2."""
    yol = g("fp8_448.onnx")
    if not Path(yol).exists():
        import onnx
        from onnx import numpy_helper
        m = onnx.load(g(kaynak + ".onnx"))
        adlar = {n.input[1] for n in m.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")}
        for i, ini in enumerate(m.graph.initializer):
            if ini.name in adlar:
                a = numpy_helper.to_array(ini)
                m.graph.initializer[i].CopyFrom(numpy_helper.from_array(np.maximum(a * (127 ** 2 / 448 ** 2), 6e-8).astype(a.dtype), ini.name))
        onnx.save(m, yol)
    return yol
