class SonKareOkuyucu:
    """Arka planda sürekli okur, yalnız en yeni kareyi tutar; kopunca üstel bekleyişle yeniden bağlanır.

    RTSP için yol örneği: rtsp://kamera/akis; seçenekler OPENCV_FFMPEG_CAPTURE_OPTIONS ortam değişkeniyle
    açılıştan önce verilir (örn. "rtsp_transport;tcp|timeout;5000000", zaman aşımı mikrosaniye).
    """

    def __init__(self, yol, secenek="rtsp_transport;tcp|timeout;5000000"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = secenek
        self.yol, self.son, self.dur = str(yol), None, threading.Event()
        self.baglanti, self.kopma, self.okunan = 0, 0, 0
        self.th = threading.Thread(target=self._calis, daemon=True)
        self.th.start()

    def _calis(self):
        bekle = 0.25
        while not self.dur.is_set():
            cap = cv2.VideoCapture(self.yol, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                time.sleep(bekle)
                bekle = min(bekle * 2, 5.0)
                continue
            self.baglanti += 1
            bekle = 0.25
            while not self.dur.is_set():
                ok, kare = cap.read()
                if not ok:
                    self.kopma += 1
                    break
                self.okunan += 1
                self.son = (self.okunan, time.perf_counter(), kare)
            cap.release()

    def kapat(self):
        self.dur.set()
        self.th.join(timeout=10)


def bolum10():
    print("=== 10. OpenCV VideoCapture ile en yeni kare okuyucusu ve yeniden bağlanma (yerel dosya) ===")
    print("Not: döngü içi RTSP ile OpenCV bağlantısı bu makinede kurulamadı (dinleyici kipi yanıt vermedi); "
          "OpenCV'nin RTSP tampon davranışı ölçülmedi. Aşağıdaki sınama dosya kaynağıyla yapılır.")
    yol = TMP / "h264_b0_g30.mp4"
    ok_ = SonKareOkuyucu(yol, "threads;1")
    t0, gor, yas = time.perf_counter(), [], []
    while time.perf_counter() - t0 < 4.0:
        time.sleep(0.05)
        if ok_.son is not None:
            no, t, _ = ok_.son
            gor.append(no)
            yas.append((time.perf_counter() - t) * 1000)
    ok_.kapat()
    gor = np.array(gor)
    print(f"4 s'de okuyucu {ok_.okunan} kare çözdü ({ok_.okunan / 4:.0f} kare/s), dosya sonunda {ok_.kopma} kopma, "
          f"{ok_.baglanti} bağlantı; tüketici 20 Hz yoklayınca {len(set(gor.tolist()))} ayrı kare gördü; "
          f"görülen karenin yaşı ortalama {np.mean(yas):.0f} ms, en büyük {np.max(yas):.0f} ms")
