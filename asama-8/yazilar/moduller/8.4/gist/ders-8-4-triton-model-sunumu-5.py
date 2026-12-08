import json
import cv2
import numpy as np
import triton_python_backend_utils as pb_utils

def letterbox(img, boy=640):
    """BGR görüntü -> (1x3xboy x boy FP32 RGB 0-1, [oran, pad_x, pad_y, 0]); kenar rengi 114."""
    h, w = img.shape[:2]
    oran = boy / max(h, w)
    nh, nw = round(h * oran), round(w * oran)
    kucuk = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    tuval = np.full((boy, boy, 3), 114, np.uint8)
    py, px = (boy - nh) // 2, (boy - nw) // 2
    tuval[py:py + nh, px:px + nw] = kucuk
    x = tuval[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(x), np.array([oran, px, py, 0], np.float32)


class TritonPythonModel:
    def initialize(self, args):
        self.cfg = json.loads(args["model_config"])

    def execute(self, requests):
        yanitlar = []
        for istek in requests:
            jpeg = pb_utils.get_input_tensor_by_name(istek, "HAM_JPEG").as_numpy()   # (n, bayt)
            xs, ops = zip(*[letterbox(cv2.imdecode(j.astype(np.uint8), cv2.IMREAD_COLOR)) for j in jpeg])
            yanitlar.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor("GORUNTU_ON", np.stack(xs)),
                pb_utils.Tensor("OLCEK_PAD", np.stack(ops))]))
        return yanitlar

    def finalize(self):
        pass
