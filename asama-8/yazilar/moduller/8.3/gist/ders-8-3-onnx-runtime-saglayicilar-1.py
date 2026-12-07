dug = [
    helper.make_node("Identity", ["x"], ["xi"], name="kimlik"),
    helper.make_node("MatMul", ["xi", "W"], ["m"], name="matmul"),
    helper.make_node("Add", ["m", "b"], ["a"], name="ekle"),
    helper.make_node("Relu", ["a"], ["r"], name="relu"),
    helper.make_node("Mul", ["c1", "c2"], ["c"], name="sabit_carp"),
    helper.make_node("Mul", ["r", "c"], ["y"], name="olcekle"),
]
gr = helper.make_graph(dug, "kucuk", [helper.make_tensor_value_info("x", F32, ["N", 4])],
                       [helper.make_tensor_value_info("y", F32, ["N", 3])],
                       initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b"),
                                    numpy_helper.from_array(np.array(c1), "c1"),
                                    numpy_helper.from_array(np.array(c2), "c2")])
kucuk = helper.make_model(gr, opset_imports=[helper.make_opsetid("", 17)])
kucuk.ir_version = 9
checker.check_model(kucuk)
onnx.save(kucuk, g("kucuk.onnx"))
