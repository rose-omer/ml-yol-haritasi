    def geri(self, g):
        """Kısa formül: dx = s*(gh - ort(gh) - xh*ort(gh*xh)), gh = gamma*g."""
        xh, s = self.onbellek
        ek, sk = self._eksen(g)
        self.dbeta = g.sum(axis=ek)                      # dL/dbeta  = toplam g
        self.dgamma = (g * xh).sum(axis=ek)              # dL/dgamma = toplam g*xh
        gh = g * self.gamma.reshape(sk)                  # dL/dxh
        return s * (gh - gh.mean(axis=ek, keepdims=True)
                    - xh * (gh * xh).mean(axis=ek, keepdims=True))
