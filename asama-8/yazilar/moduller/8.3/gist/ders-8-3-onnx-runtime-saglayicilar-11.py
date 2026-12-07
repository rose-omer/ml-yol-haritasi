gunluk = trt.Logger(trt.Logger.ERROR)
plan_yol = GECICI / "0013_resnet50.plan"
b0 = time.perf_counter()
yapici = trt.Builder(gunluk)
ag = yapici.create_network()
ayr = trt.OnnxParser(ag, gunluk)
if not ayr.parse_from_file(str(yol50)):
    raise SystemExit("; ".join(str(ayr.get_error(i)) for i in range(ayr.num_errors)))
cfg = yapici.create_builder_config()
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
prof = yapici.create_optimization_profile()
prof.set_shape("girdi", (1, 3, 224, 224), (8, 3, 224, 224), (32, 3, 224, 224))
cfg.add_optimization_profile(prof)
plan = yapici.build_serialized_network(ag, cfg)
