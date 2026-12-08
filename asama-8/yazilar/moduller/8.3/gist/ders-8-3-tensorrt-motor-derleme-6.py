def uctan_uca(motor, x_ana, tekrar=100, isinma=20):
    """Gecikme (ms): ana bellekten girdi kopyası + kuyruğa atma + çıktı kopyası + eşzamanlama; medyan."""
    sure = []
    x_pin = x_ana.to(motor.tip).pin_memory()
    y_pin = torch.empty(motor.y.shape, dtype=motor.tip).pin_memory()
    for i in range(isinma + tekrar):
        t = time.perf_counter()
        with torch.cuda.stream(motor.akis):
            motor.x.copy_(x_pin, non_blocking=True)
            motor.kos()
            y_pin.copy_(motor.y, non_blocking=True)
        motor.akis.synchronize()
        if i >= isinma:
            sure.append((time.perf_counter() - t) * 1e3)
    return statistics.median(sure)
