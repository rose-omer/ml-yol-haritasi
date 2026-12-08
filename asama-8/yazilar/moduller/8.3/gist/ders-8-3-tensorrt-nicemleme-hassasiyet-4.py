def uret():
    import onnx
    import onnxruntime as ort
    import tensorrt as trt
    import torch
    import logging
    import modelopt
    import polygraphy
    logging.disable(logging.WARNING)                                # ModelOpt günlüğü stdout'a yazar

    baslik(1, "Ortam ve TensorRT 11 API denetimi")
    print(f"TensorRT {trt.__version__}  ModelOpt {modelopt.__version__}  Polygraphy {polygraphy.__version__}  "
          f"onnx {onnx.__version__}  onnxruntime {ort.__version__}  torch {torch.__version__}")
    bf = {k: hasattr(trt.BuilderFlag, k) for k in ("FP16", "INT8", "FP8", "OBEY_PRECISION_CONSTRAINTS", "TF32")}
    print(f"BuilderFlag içinde var mı: {bf}")
    print(f"trt.IInt8Calibrator var mı: {hasattr(trt, 'IInt8Calibrator')}   "
          f"IInt8EntropyCalibrator2: {hasattr(trt, 'IInt8EntropyCalibrator2')}   "
          f"IBuilderConfig.int8_calibrator: {hasattr(trt.IBuilderConfig, 'int8_calibrator')}   "
          f"ILayer.precision: {hasattr(trt.ILayer, 'precision')}")
    print(f"NetworkDefinitionCreationFlag: {[k for k in dir(trt.NetworkDefinitionCreationFlag) if k.isupper()]}")

    baslik(2, "Veri: Imagenette val ve kalibrasyon kümesi")
    vx, vy, cx = veri_yukle()
    print(f"val {vx.shape} uint8 ({vx.nbytes / 2 ** 20:.0f} MiB)  sınıf başına {np.bincount(np.searchsorted(IMAGENET_IDX, vy)).tolist()}")
    print(f"kalibrasyon (train, tohum 0) {cx.shape}; ImageNet indeksleri {IMAGENET_IDX}")

    baslik(3, "ONNX üretimi: FP32 (dynamo) ve FP16 (ModelOpt AutoCast, FP32 girdi/çıktı)")
    y32, y16 = onnx_fp32(), onnx_fp16()
    for ad, yol in (("fp32", y32), ("fp16", y16)):
        m = onnx.load(yol)
        ops = collections.Counter(n.op_type for n in m.graph.node)
        print(f"{ad}: {len(m.graph.node)} düğüm {dict(ops)}  dosya {Path(yol).stat().st_size / 2 ** 20:.1f} MiB  "
              f"opset {m.opset_import[0].version}")
