def __call__(self, input_ids, scores):
    if input_ids.shape[1] > self.bas:
        for r in range(len(self.durum)):
            t = int(input_ids[r, -1])
            d = self.durum[r]
            if d is not None and d != ("bitti",):
                s = self.dz[t] if t < len(self.dz) else None
                for c in (s or "\0"):
                    d = otomat(d, c) if d is not None else None
                self.durum[r] = d
    out = scores.clone()
    for r in range(len(self.durum)):
        d = self.durum[r]
        m = self.maske(d if d is not None else ("bitti",))
        out[r] = out[r].masked_fill(~m[:out.shape[1]], float("-inf"))
    return out
