    def bir(model, dt, a):
        sync(); t0 = time.perf_counter()
        x = torch.from_numpy(a).to(cihaz).permute(2, 0, 1)[None].to(dt) / 255
        sync(); t1 = time.perf_counter()
        o = model.ileri(x)
        sync(); t2 = time.perf_counter()
        r = model.sonisle(o)
        _ = [t.cpu() for t in r[0]]
        sync(); t3 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3
