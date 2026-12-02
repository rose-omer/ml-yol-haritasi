import threading, time, cv2
class Okuyucu(threading.Thread):
    def __init__(self, yol, T):
        super().__init__(daemon=True)
        self.cap, self.T = cv2.VideoCapture(yol), T
        self.kilit, self.kare, self.an, self.sayac = threading.Lock(), None, 0.0, 0
    def run(self):
        while True:
            ok, k = self.cap.read()       # OpenCV çağrısı GIL'i bırakır
            if not ok:
                break
            with self.kilit:
                self.kare, self.an = k, time.perf_counter()
                self.sayac += 1
            time.sleep(self.T)            # canlı kamerayı taklit et
    def al(self):
        with self.kilit:
            return self.kare, self.an, self.sayac
