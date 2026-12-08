lo, hi = -1.0, 3.0
s_u8 = (hi - lo) / 255
z_u8 = int(round(0 - lo / s_u8))
s_s8 = max(abs(lo), abs(hi)) / 127
print(f"aralık [{lo}, {hi}]: uint8 asimetrik s=(hi-lo)/255={s_u8:.6f} z=round(-lo/s)={z_u8}")
print(f"                    int8 simetrik  s=max|x|/127={s_s8:.6f} z=0")
xs = np.array([-1.0, 0.0, 0.5, 2.9, 3.0], dtype=np.float32)
q_u8 = np.clip(np.round(xs / s_u8) + z_u8, 0, 255)
xh_u8 = s_u8 * (q_u8 - z_u8)
y4 = lambda v: [float(f"{u:.4f}") for u in v]
print("x      =", y4(xs))
print("q(u8)  =", q_u8.astype(int).tolist(), " x^ =", y4(xh_u8),
      " max|x-x^| =", f"{np.abs(xs - xh_u8).max():.6f}", f"(s/2={s_u8 / 2:.6f})")
q_s8 = np.clip(np.round(xs / s_s8), -128, 127)
xh_s8 = s_s8 * q_s8
print("q(s8)  =", q_s8.astype(int).tolist(), " x^ =", y4(xh_s8),
      " max|x-x^| =", f"{np.abs(xs - xh_s8).max():.6f}", f"(s/2={s_s8 / 2:.6f})")
# ONNX Runtime'ın QuantizeLinear/DequantizeLinear'ı ile doğrula
ql = helper.make_graph(
    [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]), helper.make_node("DequantizeLinear", ["q", "s", "z"], ["xh"])],
    "qdq", [helper.make_tensor_value_info("x", F32, [5])],
    [helper.make_tensor_value_info("q", TensorProto.UINT8, [5]), helper.make_tensor_value_info("xh", F32, [5])],
    initializer=[numpy_helper.from_array(np.float32(s_u8), "s"), numpy_helper.from_array(np.uint8(z_u8), "z")])
qm = helper.make_model(ql, opset_imports=[helper.make_opsetid("", 19)])
qm.ir_version = 9
checker.check_model(qm)
onnx.save(qm, g("ql.onnx"))
qo, xo = oturum_ac(g("ql.onnx")).run(None, {"x": xs})
print("ORT q(u8) =", qo.astype(int).tolist(), " x^ =", y4(xo),
      " elle ile eşit:", bool(np.array_equal(qo, q_u8.astype(np.uint8)) and np.allclose(xo, xh_u8, atol=1e-6)))
