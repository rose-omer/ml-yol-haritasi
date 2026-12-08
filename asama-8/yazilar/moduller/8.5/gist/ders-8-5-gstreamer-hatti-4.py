class Ped:
    def __init__(self, ad, sahip):
        self.ad, self.sahip, self.es, self.problar = ad, sahip, None, []

    def add_probe(self, fn):
        self.problar.append(fn)

    def push(self, buf):
        return self.es.alin(buf)

    def alin(self, buf):
        for p in self.problar:
            p(buf)
        return self.sahip.chain(buf)

class Queue:
    """queue öğesi: iş parçacığı sınırı. leaky: 0 yok, 1 upstream (yeni kare atılır), 2 downstream (en eski atılır)."""

    def __init__(self, dur, buffers=200, bayt=10485760, sure_ns=NS, leaky=0):
        self.sink, self.src = Ped("sink", self), Ped("src", self)
        self.dur, self.mb, self.mbyte, self.msure, self.leaky = dur, buffers, bayt, sure_ns, leaky
        self.dq, self.cv, self.bayt, self.atilan, self.en_cok = collections.deque(), threading.Condition(), 0, 0, 0
        self.th = threading.Thread(target=self.calis, daemon=True)

    def dolu(self):
        sure = len(self.dq) * NS // FPS
        return ((self.mb > 0 and len(self.dq) >= self.mb) or (self.mbyte > 0 and self.bayt >= self.mbyte)
                or (self.msure > 0 and sure >= self.msure))

    def chain(self, buf):
        with self.cv:
            while self.dolu():
                if self.leaky == 1:
                    self.atilan += 1
                    return
                if self.leaky == 2:
                    eski = self.dq.popleft()
                    self.bayt -= eski.nbayt
                    self.atilan += 1
                    continue
                if self.dur.ev.is_set():
                    self.dur.terket()
                    return
                self.cv.wait(0.05)
            self.dq.append(buf)
            self.bayt += buf.nbayt
            self.en_cok = max(self.en_cok, len(self.dq))
            self.cv.notify()

    def calis(self):
        while True:
            with self.cv:
                while not self.dq:
                    if self.dur.ev.is_set():
                        return
                    self.cv.wait(0.05)
                b = self.dq.popleft()
                self.bayt -= b.nbayt
                self.cv.notify_all()
            if self.dur.ev.is_set():
                self.dur.terket()
                continue
            self.src.push(b)

    def seviye(self):
        return len(self.dq)
