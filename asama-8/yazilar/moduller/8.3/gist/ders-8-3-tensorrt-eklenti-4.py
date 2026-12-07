V3_IZ = {"cagri": 0}


class KutuCoz(trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime):
    def __init__(self, img=IMG, strides=None):
        for sinif in (trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime):
            sinif.__init__(self)
        self.plugin_namespace, self.plugin_name, self.plugin_version = NS, OP_AD, "1"
        self.num_outputs = 3
        self.img, self.strides = int(img), [int(s) for s in (strides or STRIDES)]
        self.meta = None

    # --- CORE
    def get_capability_interface(self, tur):
        return self                                      # üç yetenek tek nesnede

    def clone(self):
        yeni = KutuCoz(self.img, self.strides)
        return yeni

    # --- BUILD
    def get_output_data_types(self, input_types):
        return [trt.float32, trt.float32, trt.int32]

    def get_output_shapes(self, inputs, shape_inputs, eb):
        d = inputs[0]                                    # DimsExprs (B, N, 4): simgesel, B dinamik olabilir
        kutu, skor, kimlik = trt.DimsExprs(3), trt.DimsExprs(2), trt.DimsExprs(2)
        kutu[0], kutu[1], kutu[2] = d[0], d[1], eb.constant(4)
        skor[0], skor[1] = d[0], d[1]
        kimlik[0], kimlik[1] = d[0], d[1]
        return [kutu, skor, kimlik]

    def supports_format_combination(self, pos, in_out, num_inputs):
        desc = in_out[pos].desc
        if desc.format != trt.TensorFormat.LINEAR:
            return False
        beklenen = [trt.float32, trt.float32, trt.float32, trt.float32, trt.int32]
        return desc.type == beklenen[pos]

    def configure_plugin(self, inp, out):
        n = inp[0].desc.dims[1]
        toplam = sum(g * g for g in (self.img // s for s in self.strides))
        assert n == toplam, f"girdi N={n}, eklentinin alanlarından N={toplam}"

    def get_workspace_size(self, inp, out):
        return int(inp[0].desc.dims[1]) * 3 * 4          # çıpa tablosu: N * 3 * float32

    def get_valid_tactics(self):
        return []                                        # tek taktik (varsayılan)

    def get_fields_to_serialize(self):
        return trt.PluginFieldCollection([
            trt.PluginField("img_size", np.array([self.img], dtype=np.int32), trt.PluginFieldType.INT32),
            trt.PluginField("strides", np.array(self.strides, dtype=np.int32), trt.PluginFieldType.INT32)])

    # --- RUNTIME
    def attach_to_context(self, ctx):
        return self.clone()                              # her yürütme bağlamına ayrı nesne

    def on_shape_change(self, inp, out):
        pass

    def set_tactic(self, taktik):
        pass

    def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
        b, n = int(input_desc[0].dims[0]), int(input_desc[0].dims[1])
        nc = int(input_desc[1].dims[2])
        if self.meta is None:
            self.meta = meta_dizisi(self.img, self.strides)
        V3_IZ["cagri"] += 1
        with cp.cuda.ExternalStream(stream):
            cekirdekleri_calistir(inputs[0], inputs[1], outputs[0], outputs[1], outputs[2], workspace,
                                  b, n, nc, self.meta, len(self.strides))
