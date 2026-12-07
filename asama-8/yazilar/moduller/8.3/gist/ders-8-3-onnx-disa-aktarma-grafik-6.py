kes = lambda ad, bas, son: gs.Node(op="Slice", name=ad, inputs=[cik,
        gs.Constant(ad + "_bas", np.array([bas], dtype=np.int64)), gs.Constant(ad + "_son", np.array([son], dtype=np.int64)),
        gs.Constant(ad + "_eks", np.array([1], dtype=np.int64))], outputs=[gs.Variable(ad + "_cikti", dtype=np.float32)])
n_kutu, n_skor = kes("kutu_kes", 0, 4), kes("skor_kes", 4, 84)
n_tr = gs.Node(op="Transpose", name="kutu_devrik", attrs={"perm": [0, 2, 1]}, inputs=[n_kutu.outputs[0]],
               outputs=[gs.Variable("kutular", dtype=np.float32)])
secilen = gs.Variable("secilen", dtype=np.int64, shape=["secilen_sayi", 3])
n_nms = gs.Node(op="NonMaxSuppression", name="nms", attrs={"center_point_box": 1},
                inputs=[n_tr.outputs[0], n_skor.outputs[0],
                        gs.Constant("kps", np.array([KPS], dtype=np.int64)),
                        gs.Constant("iou", np.array([IOU], dtype=np.float32)),
                        gs.Constant("esik", np.array([ESIK], dtype=np.float32))],
                outputs=[secilen])
gy_graf.nodes += [n_kutu, n_skor, n_tr, n_nms]
gy_graf.outputs = [cik, secilen]
gy_graf.cleanup().toposort()
