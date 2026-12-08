for ad, dugumler in G.items():
    yol = g(f"sens_{ad}.onnx")
    if not Path(yol).exists():
        sessiz(mq.quantize, g("f32.onnx"), quantize_mode="int8", calibration_data={GIRDI: xk}, calibration_method="max",
               calibration_eps=["cpu"], nodes_to_quantize=dugumler, output_path=yol, log_level="ERROR", high_precision_dtype="fp32")
    s = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
    y = np.concatenate([s.run(None, {GIRDI: xt[i:i + 1]})[0] for i in range(len(xt))])
    sens[ad] = dict(n=len(dugumler), kutu=float(sqnr_db(ref[:, :4], y[:, :4])), sinif=float(sqnr_db(ref[:, 4:], y[:, 4:])))
    Path(yol).unlink()
