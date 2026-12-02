        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g         # g'nin üstel ortalaması
        self.v = self.b2 * self.v + (1 - self.b2) * g * g     # g^2'nin üstel ortalaması
        m_hat = self.m / (1 - self.b1 ** self.t)              # bias düzeltmesi (birinci moment)
        v_hat = self.v / (1 - self.b2 ** self.t)              # bias düzeltmesi (ikinci moment)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
