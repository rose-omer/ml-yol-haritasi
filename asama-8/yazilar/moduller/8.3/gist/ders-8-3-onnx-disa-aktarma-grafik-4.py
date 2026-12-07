batch = torch.export.Dim("batch", min=1, max=64)
t0 = time.perf_counter()
p_rn = sessiz(torch.onnx.export, rn, (gir,), dynamo=True, input_names=["girdi"], output_names=["logit"],
              dynamic_shapes={"x": {0: batch}})
t_dyn = time.perf_counter() - t0
p_rn.save(g("resnet50_dynamo.onnx"), external_data=False)
t0 = time.perf_counter()
sessiz(torch.onnx.export, rn, (gir,), g("resnet50_eski.onnx"), dynamo=False, input_names=["girdi"], output_names=["logit"],
       dynamic_axes={"girdi": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17)
