def girdi_cikti_bilgisi():
    gi = [helper.make_tensor_value_info("dist", TensorProto.FLOAT, ["B", N, 4]),
          helper.make_tensor_value_info("cls", TensorProto.FLOAT, ["B", N, NC])]
    co = [helper.make_tensor_value_info("kutu", TensorProto.FLOAT, ["B", N, 4]),
          helper.make_tensor_value_info("skor", TensorProto.FLOAT, ["B", N]),
          helper.make_tensor_value_info("kimlik", TensorProto.INT32, ["B", N])]
    return gi, co


def onnx_ozel(yol, op_ad):
    """Tek düğümlü graf: op_type=op_ad, domain=trt.plugins; alan adı ve sürüm düğüm özniteliğidir."""
    gi, co = girdi_cikti_bilgisi()
    dugum = helper.make_node(op_ad, ["dist", "cls"], ["kutu", "skor", "kimlik"], name=op_ad.lower(),
                             domain="trt.plugins", plugin_namespace=NS, plugin_version="1",
                             img_size=IMG, strides=STRIDES)
    g = helper.make_graph([dugum], "ozel_dugum", gi, co)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("trt.plugins", 1)])
    m.ir_version = 9
    onnx.save(m, str(yol))
    return m


def onnx_standart(yol):
    """Aynı çözümün standart ONNX operatörleriyle yazılışı (eklentisiz taban çizgisi)."""
    tab = cipa_tablosu()
    gi, co = girdi_cikti_bilgisi()
    init = [helper.make_tensor("anc", TensorProto.FLOAT, [N, 2], tab[:, :2].ravel().tolist()),
            helper.make_tensor("adim", TensorProto.FLOAT, [N, 1], tab[:, 2].tolist())]
    D = helper.make_node
    dugumler = [
        D("Split", ["dist"], ["lt", "rb"], axis=-1, split=[2, 2], name="bol"),
        D("Sub", ["anc", "lt"], ["a1"], name="cikar"),
        D("Mul", ["a1", "adim"], ["xy1"], name="carp1"),
        D("Add", ["anc", "rb"], ["a2"], name="topla"),
        D("Mul", ["a2", "adim"], ["xy2"], name="carp2"),
        D("Concat", ["xy1", "xy2"], ["kutu"], axis=-1, name="birlestir"),
        D("ReduceMax", ["cls"], ["mx"], axes=[-1], keepdims=0, name="en_buyuk"),
        D("Sigmoid", ["mx"], ["skor"], name="sigmoid"),
        D("ArgMax", ["cls"], ["am"], axis=-1, keepdims=0, name="argmax"),
        D("Cast", ["am"], ["kimlik"], to=TensorProto.INT32, name="tur"),
    ]
    g = helper.make_graph(dugumler, "standart", gi, co, initializer=init)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, str(yol))
    return m
