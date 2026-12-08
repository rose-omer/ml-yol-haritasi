for intra in (1, 2, 4, 8):
    s = oturum_ac(yol50, intra_op_num_threads=intra, inter_op_num_threads=1,
                  execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL)
    t = medyan_ms(lambda: s.run(None, {"girdi": rn_x4}), tekrar=7, isinma=2)
    tablo4[f"intra{intra}"] = t
    print(f"intra_op={intra} inter_op=1 SEQUENTIAL: medyan {t:7.1f} ms  (örnek başına {t / 4:6.1f} ms)")
for inter in (2, 4):
    s = oturum_ac(yol50, intra_op_num_threads=4, inter_op_num_threads=inter,
                  execution_mode=ort.ExecutionMode.ORT_PARALLEL)
    t = medyan_ms(lambda: s.run(None, {"girdi": rn_x4}), tekrar=7, isinma=2)
    tablo4[f"par{inter}"] = t
    print(f"intra_op=4 inter_op={inter} PARALLEL  : medyan {t:7.1f} ms  (örnek başına {t / 4:6.1f} ms)")
