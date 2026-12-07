import numpy as np
import tritonclient.grpc as grpcclient

istemci = grpcclient.InferenceServerClient(url="localhost:8101")           # sunucu --grpc-port 8101 ile açılmış olmalı
x = np.zeros((1, 3, 640, 640), np.float32)
girdi = grpcclient.InferInput("goruntu", list(x.shape), "FP32")
girdi.set_data_from_numpy(x)
sonuc = istemci.infer("yolo11n", [girdi], outputs=[grpcclient.InferRequestedOutput("cikti")])
print(sonuc.as_numpy("cikti").shape)
