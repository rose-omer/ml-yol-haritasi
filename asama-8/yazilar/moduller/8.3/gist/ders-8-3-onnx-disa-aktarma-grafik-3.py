xp = torch.tensor([[1.0, 2.0]])
xn = torch.tensor([[-1.0, -2.0]])
try:
    sessiz(torch.onnx.export, DalModul().eval(), (xp,), dynamo=True)
    print("(a) if x.sum() > 0, dynamo: dışa aktarıldı")
except Exception as e:
    print("(a) if x.sum() > 0, dynamo ->", ilk_satir(e))
sessiz(torch.onnx.export, DalModul().eval(), (xp,), g("dal_eski.onnx"), dynamo=False, input_names=["x"], output_names=["y"])
se = oturum(g("dal_eski.onnx"))
