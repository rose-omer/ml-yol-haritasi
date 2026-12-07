QDP_AD = OP_AD + "Q"
QDP_IZ = {"cagri": 0, "meta": None, "tab": {}}


@trtp.register(f"{NS}::{QDP_AD}")
def qdp_tanim(dist: trtp.TensorDesc, cls: trtp.TensorDesc, img_size: int,
              strides: npt.NDArray[np.int32]) -> Tuple[trtp.TensorDesc, trtp.TensorDesc, trtp.TensorDesc]:
    kutu = trtp.from_shape_expr((dist.shape_expr[0], dist.shape_expr[1], 4), dtype=trt.float32)
    skor = trtp.from_shape_expr((dist.shape_expr[0], dist.shape_expr[1]), dtype=trt.float32)
    kimlik = trtp.from_shape_expr((dist.shape_expr[0], dist.shape_expr[1]), dtype=trt.int32)
    return kutu, skor, kimlik


@trtp.impl(f"{NS}::{QDP_AD}")
def qdp_calistir(dist: trtp.Tensor, cls: trtp.Tensor, img_size: int, strides: npt.NDArray[np.int32],
                 outputs: Tuple[trtp.Tensor], stream: int) -> None:
    b, n, nc = int(dist.shape[0]), int(dist.shape[1]), int(cls.shape[2])
    QDP_IZ["cagri"] += 1
    if QDP_IZ["meta"] is None:
        QDP_IZ["meta"] = meta_dizisi(int(img_size), [int(s) for s in strides])
    if n not in QDP_IZ["tab"]:
        QDP_IZ["tab"][n] = cp.empty(n * 3, dtype=cp.float32)      # QDP'de çalışma alanı isteği yok: tabloyu kendimiz tutarız
    tab = QDP_IZ["tab"][n]
    with cp.cuda.ExternalStream(stream):
        cekirdekleri_calistir(dist.data_ptr, cls.data_ptr, outputs[0].data_ptr, outputs[1].data_ptr,
                              outputs[2].data_ptr, tab.data.ptr, b, n, nc, QDP_IZ["meta"], len(strides))
