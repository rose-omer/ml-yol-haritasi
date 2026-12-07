import numpy as np
import triton_python_backend_utils as pb_utils

class TritonPythonModel:
    def execute(self, requests):
        yanitlar = []
        for istek in requests:
            x = pb_utils.get_input_tensor_by_name(istek, "GORUNTU_ON")
            alt = pb_utils.InferenceRequest(model_name="yolo11n", requested_output_names=["cikti"], inputs=[
                pb_utils.Tensor("goruntu", x.as_numpy())])
            yanit = alt.exec()                                   # iş mantığı betiği: koşula göre başka model çağrılabilir
            if yanit.has_error():
                raise pb_utils.TritonModelException(yanit.error().message())
            cikti = pb_utils.get_output_tensor_by_name(yanit, "cikti")
            yanitlar.append(pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("cikti", cikti.as_numpy())]))
        return yanitlar
