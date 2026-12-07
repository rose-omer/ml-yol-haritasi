class KutuCozCreator(trt.IPluginCreatorV3One):
    def __init__(self):
        trt.IPluginCreatorV3One.__init__(self)
        self.name, self.plugin_namespace, self.plugin_version = OP_AD, NS, "1"
        self.field_names = trt.PluginFieldCollection([
            trt.PluginField("img_size", np.array([], dtype=np.int32), trt.PluginFieldType.INT32),
            trt.PluginField("strides", np.array([], dtype=np.int32), trt.PluginFieldType.INT32)])

    def create_plugin(self, name, field_collection, phase):
        a = {f.name: f.data for f in field_collection}
        return KutuCoz(int(a["img_size"][0]), a["strides"].tolist())


CREATOR = KutuCozCreator()                                # Python nesnesi canlı kalmalı (yoksa kayıt boşa düşer)


def v3_kaydet():
    trt.get_plugin_registry().register_creator(CREATOR, NS)
