class BirEuro:
    """One Euro süzgeci (Casiez ve ark. 2012): hıza göre değişen kesim frekansı. Te örnekleme aralığı (sn)."""

    def __init__(self, fc_min=1.0, beta=0.01, fc_d=1.0, Te=0.1):
        self.fc_min, self.beta, self.fc_d, self.Te = fc_min, beta, fc_d, Te
        self.x = None
        self.dx = 0.0

    @staticmethod
    def alfa(fc, Te):
        tau = 1 / (2 * math.pi * fc)
        return 1 / (1 + tau / Te)

    def __call__(self, v):
        if self.x is None:
            self.x = np.array(v, np.float64)
            self.dx = np.zeros_like(self.x)
            return self.x.copy()
        d = (np.array(v) - self.x) / self.Te
        a_d = self.alfa(self.fc_d, self.Te)
        self.dx = a_d * d + (1 - a_d) * self.dx
        fc = self.fc_min + self.beta * np.abs(self.dx)
        a = 1 / (1 + (1 / (2 * math.pi * fc)) / self.Te)
        self.x = a * np.array(v) + (1 - a) * self.x
        return self.x.copy()

def titresim(seri):
    """ikinci fark büyüklüğü ortalaması (px): ||x_{t+1} - 2 x_t + x_{t-1}||."""
    return float(np.linalg.norm(seri[2:] - 2 * seri[1:-1] + seri[:-2], axis=-1).mean())

def govde_acisi(kp):
    """gövde (omuz ortası - kalça ortası) ile dikey arasındaki açı, derece."""
    om = 0.5 * (kp[5] + kp[6])
    ka = 0.5 * (kp[11] + kp[12])
    v = om - ka
    return math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-9))
