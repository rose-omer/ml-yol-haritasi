def nv12_rgb_gpu(t, h, w):
    """t: (h*3/2, w) uint8 NV12, cuda. BT.601 sınırlı aralık, kroma en yakın komşu. Döner: (3,h,w) float 0..255."""
    y = t[:h].float()
    uv = t[h:].reshape(h // 2, w // 2, 2).float()
    u = uv[..., 0].repeat_interleave(2, 0).repeat_interleave(2, 1) - 128.0
    v = uv[..., 1].repeat_interleave(2, 0).repeat_interleave(2, 1) - 128.0
    yy = (y - 16.0) * 1.164384
    r = yy + 1.596027 * v
    g = yy - 0.391762 * u - 0.812968 * v
    b = yy + 2.017232 * u
    return torch.stack((r, g, b)).clamp_(0, 255)


def cuda_sure(fn, n=100, isin=10):
    for _ in range(isin):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def bolum7():
    print("=== 7. NV12 -> RGB: CPU swscale ile GPU, aktarım maliyeti ===")
    yol = TMP / "h264_b0_g30.mp4"
    c = av.open(str(yol))
    kareler = []
    for fr in c.decode(video=0):
        kareler.append(fr)
        if len(kareler) == 8:
            break
    fr = kareler[-1]
    nv = fr.to_ndarray(format="nv12")
    rgb_cpu = fr.to_ndarray(format="rgb24")
    print(f"NV12 dizisi {nv.shape} {nv.nbytes / 1e6:.2f} MB; RGB24 {rgb_cpu.nbytes / 1e6:.2f} MB; "
          f"float32 RGB {H * W * 12 / 1e6:.2f} MB")
    tn = torch.from_numpy(nv).cuda()
    rgb_gpu = nv12_rgb_gpu(tn, H, W).permute(1, 2, 0).round().byte().cpu().numpy()
    fark = np.abs(rgb_gpu.astype(np.int16) - rgb_cpu.astype(np.int16))
    print(f"GPU dönüşümü ile swscale farkı: ortalama {fark.mean():.3f}, en büyük {fark.max()}, "
          f"farkı >2 olan piksel oranı {100 * (fark > 2).mean():.2f} %")
    # süreler
    t0 = time.perf_counter()
    for k in range(64):
        kareler[k % len(kareler)].to_ndarray(format="rgb24")
    cpu_ms = (time.perf_counter() - t0) / 64 * 1000
    bellek = torch.empty(nv.shape, dtype=torch.uint8).pin_memory()
    bellek.copy_(torch.from_numpy(nv))
    sayfa = torch.from_numpy(nv)
    rgbp = torch.empty((H, W, 3), dtype=torch.uint8).pin_memory()
    h2d_pinned = cuda_sure(lambda: tn.copy_(bellek, non_blocking=True))
    h2d_page = cuda_sure(lambda: tn.copy_(sayfa))
    gpu_donusum = cuda_sure(lambda: nv12_rgb_gpu(tn, H, W))
    rgb_t = nv12_rgb_gpu(tn, H, W).permute(1, 2, 0).contiguous().byte()
    d2h_rgb = cuda_sure(lambda: rgbp.copy_(rgb_t, non_blocking=True))
    d2h_nv12 = cuda_sure(lambda: bellek.copy_(tn, non_blocking=True))
    print(f"CPU swscale NV12->RGB24 (PyAV to_ndarray, 8 kare döngüsü): {cpu_ms:.2f} ms")
    print(f"NV12 CPU->GPU, sabitlenmemiş bellek:  {h2d_page:.3f} ms ({nv.nbytes / h2d_page / 1e6:.1f} GB/s)")
    print(f"NV12 CPU->GPU, sabitlenmiş bellek:    {h2d_pinned:.3f} ms ({nv.nbytes / h2d_pinned / 1e6:.1f} GB/s)")
    print(f"NV12 GPU->CPU, sabitlenmiş bellek:    {d2h_nv12:.3f} ms")
    print(f"RGB24 GPU->CPU, sabitlenmiş bellek:   {d2h_rgb:.3f} ms ({rgb_cpu.nbytes / d2h_rgb / 1e6:.1f} GB/s)")
    print(f"GPU'da NV12->RGB (torch, float32):    {gpu_donusum:.3f} ms")
    bayt = H * W * 1.5
    print(f"Bant genişliği gereksinimi, 1080p NV12 x 30 FPS x 16 akış: {bayt * 30 * 16 / 1e9:.2f} GB/s")
    return None
