def gpu_suresi(motor, tekrar=100, isinma=20):
    """GPU hesap süresi (ms): yalnız çekirdekler, CUDA olayları arasında; medyan."""
    sure = []
    for i in range(isinma + tekrar):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(motor.akis)
        motor.kos()
        e1.record(motor.akis)
        motor.akis.synchronize()
        if i >= isinma:
            sure.append(e0.elapsed_time(e1))
    return statistics.median(sure)
