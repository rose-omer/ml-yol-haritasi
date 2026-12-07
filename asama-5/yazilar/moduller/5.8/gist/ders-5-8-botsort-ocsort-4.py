def xyxy_xywh(k):
    w, h = k[2] - k[0], k[3] - k[1]
    return np.array([k[0] + w / 2, k[1] + h / 2, w, h])

def xywh_xyxy(x):
    return np.array([x[0] - x[2] / 2, x[1] - x[3] / 2, x[0] + x[2] / 2, x[1] + x[3] / 2])

def Q_bot(w, h):
    return np.diag(np.array([SP * w, SP * h, SP * w, SP * h, SV * w, SV * h, SV * w, SV * h]) ** 2)

def R_bot(w, h):
    return np.diag(np.array([SM * w, SM * h, SM * w, SM * h]) ** 2)

def P0_bot(w, h):
    return np.diag(np.array([2 * SP * w, 2 * SP * h, 2 * SP * w, 2 * SP * h,
                             10 * SV * w, 10 * SV * h, 10 * SV * w, 10 * SV * h]) ** 2)

def kamera_uygula(x, P, A):
    """Denklem (6)-(8): x' = M~ x + T~ ; P' = M~ P M~^T ; M~ = blokköşegen(M, M, M, M), T~ = (a13, a23, 0, ..., 0)."""
    M = A[:, :2]
    Mt = np.kron(np.eye(4), M)
    Tt = np.r_[A[:, 2], np.zeros(6)]
    return Mt @ x + Tt, Mt @ P @ Mt.T

class IzBot:
    def __init__(self, kutu, kimlik):
        z = xyxy_xywh(kutu)
        self.x = np.r_[z, np.zeros(4)]
        self.P = P0_bot(z[2], z[3])
        self.id = kimlik
        self.a = 0                       # son güncellemeden beri kare
        self.hits = 1
        self.onayli = False

    def tahmin_et(self):
        if self.a > 0:                   # kayıpta şekil bozulmasın: genişlik ve yükseklik hızı sıfırlanır
            self.x[6:] = 0
        self.x, self.P = tahmin(self.x, self.P, F8W, Q_bot(self.x[2], self.x[3]))
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.a += 1

    def kamera(self, A):
        self.x, self.P = kamera_uygula(self.x, self.P, A)

    def guncelle(self, kutu):
        self.x, self.P = guncelle(self.x, self.P, xyxy_xywh(kutu), H8W, R_bot(self.x[2], self.x[3]))[:2]
        self.a = 0
        self.hits += 1

    def kutu(self):
        return xywh_xyxy(self.x)
