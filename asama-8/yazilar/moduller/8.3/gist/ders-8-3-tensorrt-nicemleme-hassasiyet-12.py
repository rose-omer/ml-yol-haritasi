def pg_calistir(model, cikislar, kayit, trt_mi):
    """polygraphy run: trt_mi ise TensorRT, değilse ONNX Runtime (CPU). Çıktılar JSON'a yazılır."""
    sh = f"{GIRDI}:[8,3,224,224]"
    kom = [sys.executable, "-X", "utf8", "-c", "import sys; from polygraphy.tools import main; main()", "run", str(model),
           "--data-loader-script", str(PG_VERI), "--save-outputs", str(kayit)]
    if trt_mi:
        kom += ["--trt", "--trt-outputs", *cikislar, "--trt-min-shapes", f"{GIRDI}:[1,3,224,224]",
                "--trt-opt-shapes", sh, "--trt-max-shapes", f"{GIRDI}:[32,3,224,224]",
                "--save-timing-cache", str(GECICI / "0015_pg.cache")]
        if (GECICI / "0015_pg.cache").exists():
            kom += ["--load-timing-cache", str(GECICI / "0015_pg.cache")]
    else:
        kom += ["--onnxrt", "--onnx-outputs", *cikislar]
    t = time.perf_counter()
    env = dict(os.environ, PYTHONPATH=str(GECICI / "0015_paketler"))
    r = subprocess.run(kom, capture_output=True, text=True, encoding="utf-8", env=env)
    return r.returncode, time.perf_counter() - t, (r.stdout + r.stderr)
