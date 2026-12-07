yol = g(f"resnet50_{ad}.onnx")
olus = []
for _ in range(3):
    b0 = time.perf_counter()
    s = oturum_ac(yol50, d, intra_op_num_threads=4, optimized_model_filepath=yol)
    olus.append(time.perf_counter() - b0)
m = onnx.load(yol)
ops = op_say(m)
s = oturum_ac(yol50, d, intra_op_num_threads=4)
gec = medyan_ms(lambda: s.run(None, {"girdi": rn_x1}), tekrar=15)
fark = float(np.abs(s.run(None, {"girdi": rn_x1})[0] - ref).max())
tablo3[ad] = {"dugum": len(m.graph.node), "gecikme": gec, "olusturma": statistics.median(olus)}
ilk = ", ".join(f"{k}={v}" for k, v in ops.most_common(5))
print(f"{ad:20s}: düğüm={len(m.graph.node):3d}  oturum kurma={statistics.median(olus):.2f} sn  "
      f"batch=1 medyan={gec:6.1f} ms  max|fark|={fark:.1e}  dosya={os.path.getsize(yol) / 2**20:.1f} MiB  [{ilk}]")
