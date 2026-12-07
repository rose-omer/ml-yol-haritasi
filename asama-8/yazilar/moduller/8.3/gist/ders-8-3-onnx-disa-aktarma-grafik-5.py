with torch.no_grad():
    for ad in ("dynamo", "eski"):
        s = oturum(g(f"resnet50_{ad}.onnx"))
        for B in (1, 3, 8):
            xb = torch.randn(B, 3, 224, 224)
            yt = rn(xb).numpy()
            yo = s.run(None, {"girdi": xb.numpy()})[0]
            mutlak = float(np.abs(yt - yo).max())
            goreli = float((np.abs(yt - yo) / (np.abs(yt) + 1e-6)).max())
            maxl = float(np.abs(yt).max())
            print(f"[{ad}] batch={B}: çıktı {yo.shape} | max|fark|={mutlak:.2e} | max göreli={goreli:.2e} | max|logit|={maxl:.2f} | "
                  f"allclose(rtol=1e-3, atol=1e-4)={bool(np.allclose(yt, yo, rtol=1e-3, atol=1e-4))} | argmax eşit={bool((yt.argmax(1) == yo.argmax(1)).all())}")
# dinamik batch dışındaki boyutu değiştirince
