def port_bos(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def rtsp_dene(video, aktarim, port, saniye=5):
    """ffmpeg iticisi (-re) -> loopback RTSP -> PyAV dinleyicisi. Paket ve kare varış zamanlarını döndürür."""
    assert port >= 8100 and port_bos(port), f"port {port} uygun değil"
    url = f"rtsp://127.0.0.1:{port}/canli"
    it = {}

    def iti():
        time.sleep(1.0)
        it["p"] = subprocess.Popen(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-re", "-t", str(saniye), "-i", str(TMP / f"{video}.mp4"),
             "-c", "copy", "-f", "rtsp", "-rtsp_transport", aktarim, url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    th = threading.Thread(target=iti, daemon=True)
    th.start()
    c = av.open(url, options={"rtsp_flags": "listen", "rtsp_transport": aktarim, "listen_timeout": "15"}, timeout=20)
    s = c.streams.video[0]
    s.codec_context.thread_count = 1
    kay = []
    try:
        for pk in c.demux(s):
            t = time.perf_counter()
            if pk.size == 0:
                continue
            for fr in pk.decode():
                kay.append((time.perf_counter(), fr.pts))
            _ = t
    except Exception as e:  # akış kapanırken bağlantı kesilir
        kay.append(("son", type(e).__name__))
    info = (s.codec_context.name, float(s.average_rate), s.time_base)
    try:
        c.close()
    except Exception:
        pass
    th.join()
    if "p" in it:
        try:
            it["p"].wait(timeout=10)
        except Exception:
            it["p"].kill()
    return kay, info
