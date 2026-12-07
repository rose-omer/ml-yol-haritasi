def verim(cm, x, is_sayisi, kare):
    import openvino as ov
    q = ov.AsyncInferQueue(cm, is_sayisi)
    lat = []

    def cb(req, t0):
        lat.append((time.perf_counter() - t0) * 1e3)
    q.set_callback(cb)
    for _ in range(is_sayisi * 2):
        q.start_async({0: x}, time.perf_counter())
    q.wait_all()
    lat.clear()
    t = time.perf_counter()
    for _ in range(kare):
        q.start_async({0: x}, time.perf_counter())
    q.wait_all()
    sn = time.perf_counter() - t
    return kare / sn, statistics.mean(lat)
