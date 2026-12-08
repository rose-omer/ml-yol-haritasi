for fmt, akt in ((QuantFormat.QDQ, QuantType.QInt8), (QuantFormat.QDQ, QuantType.QUInt8),
                 (QuantFormat.QOperator, QuantType.QUInt8)):
    for yad, y in YONTEM:
        if (fmt == QuantFormat.QOperator or akt == QuantType.QUInt8) and yad != "MinMax":
            continue
        yol = g(f"r18_{fmt.name}_{akt.name}_{yad}.onnx")
        b0 = time.perf_counter()
        sessiz(quantize_static, g("r18_on.onnx"), yol, CifarOkuyucu(), quant_format=fmt, per_channel=True,
               activation_type=akt, weight_type=QuantType.QInt8, calibrate_method=y)
