n1 = helper.make_node("Relu", ["x"], ["xr"], name="relu_once")
n2 = helper.make_node(d.op_type, ["xr"], ["u"], name="cpu_dugumu")
n3 = helper.make_node("Cast", ["u"], ["uf"], to=F32, name="cast") if ad == "NonZero" else None
sonra = helper.make_node("Relu", ["uf" if n3 else "u"], ["y"], name="relu_sonra")
dugumler = [n1, n2] + ([n3] if n3 else []) + [sonra]
zm = helper.make_model(helper.make_graph(dugumler, "zincir", [vi("x", F32, [8])], [vi("y", F32, [None])]),
                       opset_imports=[helper.make_opsetid("", 17)])
zm.ir_version = 9
onnx.save(zm, g("zincir.onnx"))
fe = {"x": np.array([3, -1, 3, 2, 0, 2, 5, -4], dtype=np.float32)}
s, sag, opsag = profilden_atama(g("zincir.onnx"), CUDA, fe)
