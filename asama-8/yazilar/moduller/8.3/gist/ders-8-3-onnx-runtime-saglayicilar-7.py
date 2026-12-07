x = np.array([[1.0, 2.0]], dtype=np.float32)
w = np.array([[0.5], [0.25]], dtype=np.float32)
b_ = 0.1
s_x, s_w, s_y = 0.02, 0.005, 0.01
qx = np.round(x / s_x).astype(np.int8)
qw = np.round(w / s_w).astype(np.int8)
acc = int((qx.astype(np.int32) @ qw.astype(np.int32))[0, 0])
M = s_x * s_w / s_y
print(f"gerçek: y = x@w = {float((x @ w)[0, 0]):.4f}, bias ile {float((x @ w)[0, 0]) + b_:.4f}")
print(f"q_x={qx.ravel().tolist()} (s_x={s_x}), q_w={qw.ravel().tolist()} (s_w={s_w}), int32 birikim = {acc}")
print(f"M = s_x*s_w/s_y = {M:.6f}  ->  q_y = round(M*birikim) = {int(round(M * acc))}  ->  y^ = {int(round(M * acc)) * s_y:.4f}")
qb = int(round(b_ / (s_x * s_w)))
acc_b = acc + qb
print(f"bias int32: q_b = round(b/(s_x*s_w)) = {qb}; birikim+bias = {acc_b}  ->  q_y = {int(round(M * acc_b))}  ->  y^ = {int(round(M * acc_b)) * s_y:.4f}")
n = 0
M0 = M
while M0 < 0.5:
    M0 *= 2
    n += 1
M0i = int(round(M0 * 2**31))
y1 = (acc_b * M0i + 2**30) >> 31
y2 = (y1 + (1 << (n - 1))) >> n
print(f"M = 2^-n * M0: n={n}, M0={M0:.4f}, M0 int32 = {M0i} (>= 2^30: {M0i >= 2**30}); "
      f"sabit nokta: (birikim*M0i + 2^30)>>31 = {y1}, sonra {n} bit kaydırma (yuvarlamalı) = {y2}")
qm = helper.make_model(helper.make_graph(
    [helper.make_node("QLinearMatMul", ["a", "sa", "za", "b", "sb", "zb", "sy", "zy"], ["y"])], "qmm",
    [helper.make_tensor_value_info("a", TensorProto.INT8, [1, 2])], [helper.make_tensor_value_info("y", TensorProto.INT8, [1, 1])],
    initializer=[numpy_helper.from_array(np.float32(s_x), "sa"), numpy_helper.from_array(np.int8(0), "za"),
                 numpy_helper.from_array(qw, "b"), numpy_helper.from_array(np.float32(s_w), "sb"),
                 numpy_helper.from_array(np.int8(0), "zb"), numpy_helper.from_array(np.float32(s_y), "sy"),
                 numpy_helper.from_array(np.int8(0), "zy")]), opset_imports=[helper.make_opsetid("", 17)])
qm.ir_version = 9
checker.check_model(qm)
onnx.save(qm, g("qlinearmatmul.onnx"))
qy = oturum_ac(g("qlinearmatmul.onnx")).run(None, {"a": qx})[0]
print(f"ORT QLinearMatMul (bias'sız): q_y = {int(qy[0, 0])}  (elle: {int(round(M * acc))})")
