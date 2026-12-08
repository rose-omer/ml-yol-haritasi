import litserve as ls
import numpy as np
import onnxruntime as ort

class YoloAPI(ls.LitAPI):
    def setup(self, device):
        self.sess = ort.InferenceSession("yolo11n.onnx", providers=["CUDAExecutionProvider"])

    def decode_request(self, request):
        return np.asarray(request["goruntu"], np.float32)               # (3, 640, 640)

    def batch(self, inputs):
        return np.stack(inputs)

    def predict(self, x):
        return self.sess.run(None, {"goruntu": x})[0]

    def unbatch(self, output):
        return list(output)

    def encode_response(self, output):
        return {"cikti_sekil": list(output.shape)}

sunucu = ls.LitServer(YoloAPI(max_batch_size=16, batch_timeout=0.002), accelerator="cuda", workers_per_device=2)
sunucu.run(port=8103)
