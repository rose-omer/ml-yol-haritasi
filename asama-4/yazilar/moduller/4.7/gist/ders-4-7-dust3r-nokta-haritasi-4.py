        pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cikti = inference(pairs, model, CIHAZ, batch_size=1, verbose=False)
        torch.cuda.synchronize()
        t_inf = time.perf_counter() - t0
        torch.manual_seed(0)
        t0 = time.perf_counter()
        mod = GlobalAlignerMode.PairViewer if N == 2 else GlobalAlignerMode.PointCloudOptimizer
        sahne = global_aligner(cikti, device=CIHAZ, mode=mod, verbose=False)
        kayip = float("nan")
        if N > 2:
            kayip = float(sahne.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01))
