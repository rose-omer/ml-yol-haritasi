def tampon_benzetimi(uretici_fps=30, tuketici_ms=50, sure=6.0, mod="fifo"):
    """Üretici 30 FPS kare basar; tüketici her kareye tuketici_ms harcar. Tüketimdeki kare yaşı (ms) döner."""
    q = queue.Queue() if mod == "fifo" else queue.Queue(maxsize=1)
    dur = threading.Event()

    def uret():
        t0 = time.perf_counter()
        i = 0
        while not dur.is_set():
            hedef = t0 + i / uretici_fps
            time.sleep(max(0.0, hedef - time.perf_counter()))
            kare = (i, time.perf_counter())
            if mod == "fifo":
                q.put(kare)
            else:
                try:
                    q.put_nowait(kare)
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                    q.put_nowait(kare)
            i += 1

    th = threading.Thread(target=uret, daemon=True)
    th.start()
    t0 = time.perf_counter()
    yas, atlanan_son, islenen = [], 0, 0
    while time.perf_counter() - t0 < sure:
        try:
            i, t = q.get(timeout=1)
        except queue.Empty:
            continue
        yas.append((time.perf_counter() - t0, (time.perf_counter() - t) * 1000, i))
        time.sleep(tuketici_ms / 1000)
        islenen += 1
    dur.set()
    th.join()
    return yas


def bolum8():
    print("=== 8. Tampon birikmesi: üretici 30 FPS, tüketici 50 ms/kare (20 FPS) ===")
    sonuc = {}
    for mod in ("fifo", "son"):
        yas = tampon_benzetimi(mod=mod)
        sonuc[mod] = yas
        a = np.array([y[1] for y in yas])
        t = np.array([y[0] for y in yas])
        satir = " ".join(f"{t_:.1f}s:{a[np.argmin(np.abs(t - t_))]:.0f}" for t_ in (0.5, 2, 4, 5.5))
        atlanan = yas[-1][2] + 1 - len(yas)
        print(f"{'FIFO (sınırsız kuyruk)' if mod == 'fifo' else 'yalnız en yeni kare':24s} kare yaşı ms [{satir}] "
              f"işlenen {len(yas)}, ilk-son kare no farkı {yas[-1][2] - yas[0][2] + 1}")
    return sonuc
