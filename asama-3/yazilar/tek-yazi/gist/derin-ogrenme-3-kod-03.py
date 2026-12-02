    def __mul__(self, diger):
        diger = diger if isinstance(diger, Value) else Value(diger)
        cikis = Value(self.data * diger.data, (self, diger), "*")
        def _backward():
            self.grad += diger.data * cikis.grad
            diger.grad += self.data * cikis.grad
        cikis._backward = _backward
        return cikis

    def backward(self):
        sira = self._topo()
        self.grad = 1.0               # dL/dL = 1
        for v in reversed(sira):      # çıktıdan girdiye
            v._backward()
