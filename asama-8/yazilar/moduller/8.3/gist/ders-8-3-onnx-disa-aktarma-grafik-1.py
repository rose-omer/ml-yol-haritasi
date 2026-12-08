girdi = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 2])
cikis = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 1])
dugumler = [
    helper.make_node("MatMul", ["x", "W1"], ["m1"], name="matmul1"),
    helper.make_node("Add", ["m1", "b1"], ["h_on"], name="add1"),
    helper.make_node("Relu", ["h_on"], ["h"], name="relu1"),
    helper.make_node("MatMul", ["h", "W2"], ["m2"], name="matmul2"),
    helper.make_node("Add", ["m2", "b2"], ["y"], name="add2"),
]
graf = helper.make_graph(
    dugumler, "kucuk_ag", [girdi], [cikis],
    initializer=[numpy_helper.from_array(W1, "W1"), numpy_helper.from_array(b1, "b1"),
                 numpy_helper.from_array(W2, "W2"), numpy_helper.from_array(b2, "b2")])
elle = helper.make_model(graf, opset_imports=[helper.make_opsetid("", 17)], producer_name="ders0012")
elle.ir_version = 9
checker.check_model(elle)
print("checker: tamam")
print(f"ModelProto: ir_version={elle.ir_version}, opset={[(o.domain or 'ai.onnx', o.version) for o in elle.opset_import]}, "
      f"üretici={elle.producer_name!r}")
print(f"GraphProto: düğüm={len(elle.graph.node)}, initializer={len(elle.graph.initializer)}, "
      f"girdi={[i.name for i in elle.graph.input]}, çıktı={[o.name for o in elle.graph.output]}, "
      f"value_info(önce)={len(elle.graph.value_info)}")
cikarim = shape_inference.infer_shapes(elle, strict_mode=True)
print("value_info(şekil çıkarımı sonrası):")
for vi in cikarim.graph.value_info:
    d = [(x.dim_param or x.dim_value) for x in vi.type.tensor_type.shape.dim]
    print(f"  {vi.name}: {TensorProto.DataType.Name(vi.type.tensor_type.elem_type)} {d}")
elle_yol = g("kucuk_elle.onnx")
onnx.save(elle, elle_yol)
