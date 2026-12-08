so = ort.SessionOptions()
so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
try:
    ort.InferenceSession(zincir, so, providers=["CUDAExecutionProvider"])
    print("  + session.disable_cpu_ep_fallback=1: oturum açıldı")
except Exception as e:
    print("  + session.disable_cpu_ep_fallback=1 ->", type(e).__name__, ":", str(e).replace("\n", " ")[:300])
so = ort.SessionOptions()

s_trt, hata = stderr_yakala(lambda: ort.InferenceSession(
    yol50, providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]))
print("TensorRT sağlayıcısı istendi; oturumun gerçek sağlayıcıları:", s_trt.get_providers())
hata = hata.replace(chr(0), "")        # ORT stderr'e UTF-16 yazar
