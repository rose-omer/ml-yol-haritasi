def onnx_fp32():
    yol = g("r50_f32.onnx")
    if not Path(yol).exists():
        import torch
        b = torch.export.Dim("batch", min=1, max=64)
        p = sessiz(torch.onnx.export, resnet50(), (torch.randn(1, 3, 224, 224),), dynamo=True,
                   input_names=[GIRDI], output_names=[CIKTI_AD], dynamic_shapes={"x": {0: b}})
        p.save(yol, external_data=False)
    return yol


def onnx_fp16():
    yol = g("fp16.onnx")
    if not Path(yol).exists():
        import onnx
        from modelopt.onnx.autocast import convert_to_mixed_precision
        m = sessiz(convert_to_mixed_precision, onnx_fp32(), low_precision_type="fp16", keep_io_types=True)
        onnx.save(m, yol)
    return yol
