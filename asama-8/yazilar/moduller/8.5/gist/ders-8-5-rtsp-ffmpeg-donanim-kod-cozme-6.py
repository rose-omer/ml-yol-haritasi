def ffmpeg_olc(girdi, onceki, tekrar):
    """ffmpeg -benchmark: (kare, rtime, utime+stime)."""
    kom = [FFMPEG, "-hide_banner", "-benchmark", "-stats", *onceki, "-stream_loop", str(tekrar - 1), "-i", str(girdi),
           "-f", "null", "-"]
    p = subprocess.run(kom, capture_output=True, text=True, encoding="utf-8", errors="replace")
    t = p.stderr
    import re
    kare = [int(m) for m in re.findall(r"frame=\s*(\d+)", t)]
    m = re.search(r"bench: utime=([\d.]+)s stime=([\d.]+)s rtime=([\d.]+)s", t)
    if not kare or not m:
        return None
    return kare[-1], float(m.group(3)), float(m.group(1)) + float(m.group(2))


def bolum6():
    print("=== 6. Kod çözme hızı ve CPU (ffmpeg -benchmark, 1080p, -f null) ===")
    print("Hız: 1 ve 8 tur kod çözmenin farkından (başlatma maliyeti elenir). CPU% = (utime+stime)/rtime, tek çekirdek = %100.")
    print(f"{'yöntem':44s} {'FPS':>7s} {'CPU%':>6s}")
    yollar = {"h264": TMP / "h264_b2_g30.mp4", "hevc": TMP / "hevc_b2_g30.mp4"}
    yontem = [
        ("h264 yazılım, 1 iş parçacığı", "h264", ["-threads", "1"]),
        ("h264 yazılım, otomatik iş parçacığı", "h264", []),
        ("h264 -hwaccel cuda (CPU'ya iner)", "h264", ["-hwaccel", "cuda"]),
        ("h264 -hwaccel cuda + çıktı cuda (sıfır kopya)", "h264", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]),
        ("h264 -c:v h264_cuvid", "h264", ["-c:v", "h264_cuvid"]),
        ("hevc yazılım, otomatik iş parçacığı", "hevc", []),
        ("hevc -hwaccel cuda + çıktı cuda (sıfır kopya)", "hevc", ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]),
    ]
    sonuc = {}
    for ad, kodek, opt in yontem:
        a = ffmpeg_olc(yollar[kodek], opt, 1)
        b = ffmpeg_olc(yollar[kodek], opt, 8)
        if not a or not b:
            print(f"{ad:44s} çalışmadı")
            continue
        fps = (b[0] - a[0]) / (b[1] - a[1])
        cpu = 100 * (b[2] - a[2]) / (b[1] - a[1])
        sonuc[ad] = (fps, cpu)
        print(f"{ad:44s} {fps:7.0f} {cpu:6.0f}")
    print(f"Mantıksal çekirdek: {psutil.cpu_count()}; ffmpeg {Path(FFMPEG).name}")
    return sonuc
