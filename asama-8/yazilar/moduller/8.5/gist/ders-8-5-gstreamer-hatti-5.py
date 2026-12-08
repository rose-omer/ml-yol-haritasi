class AppSinkCek:
    """appsink, pull-sample biçimi: uygulama iş parçacığı kareyi çeker. max-buffers=0: sınırsız."""

    def __init__(self, dur, tuketici_s, yas, max_buffers=0, drop=False):
        self.sink, self.dur, self.s, self.yas = Ped("sink", self), dur, tuketici_s, yas
        self.mb, self.drop = max_buffers, drop
        self.dq, self.cv, self.atilan, self.islenen = collections.deque(), threading.Condition(), 0, 0
        self.th = threading.Thread(target=self.calis, daemon=True)

    def chain(self, buf):
        with self.cv:
            while self.mb > 0 and len(self.dq) >= self.mb:
                if self.drop:
                    self.dq.popleft()
                    self.atilan += 1
                    break
                if self.dur.ev.is_set():
                    self.dur.terket()
                    return
                self.cv.wait(0.05)
            self.dq.append(buf)
            self.cv.notify()

    def calis(self):
        while True:
            with self.cv:
                while not self.dq:
                    if self.dur.ev.is_set():
                        return
                    self.cv.wait(0.05)
                if self.dur.ev.is_set():
                    return
                b = self.dq.popleft()
                self.cv.notify_all()
            self.s(b)
            self.yas.append((b.cap, time.perf_counter() - b.cap, b.idx))
            self.islenen += 1

    def seviye(self):
        return len(self.dq)
