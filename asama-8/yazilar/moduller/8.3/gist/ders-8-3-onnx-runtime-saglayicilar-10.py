xg = ort.OrtValue.ortvalue_from_numpy(X, "cuda", 0)
io_ = s.io_binding()
io_.bind_ortvalue_input("girdi", xg)
io_.bind_output("logit", "cuda", 0)

def kos():
    s.run_with_iobinding(io_)
    io_.synchronize_outputs()
t_io = medyan_ms(kos, tekrar=30)
esit = bool(np.array_equal(io_.copy_outputs_to_cpu()[0], yaz))
