sonuc = {}
for v in (11, 13):
    m = helper.make_model(helper.make_graph(
        [helper.make_node("Softmax", ["a"], ["b"])], "sm",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 2, 3])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 2, 3])]),
        opset_imports=[helper.make_opsetid("", v)])
    m.ir_version = 9
    yol = g(f"softmax{v}.onnx")
    onnx.save(m, yol)
    sonuc[v] = oturum(yol).run(None, {"a": xs})[0]
