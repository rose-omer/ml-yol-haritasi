class Caps:
    """Yetenek: ortam türü + alan -> değer kümesi. Boş alan = o alanda kısıt yok."""

    def __init__(self, tur, **alanlar):
        self.media = tur
        self.alan = {k: frozenset(v if isinstance(v, (set, frozenset, list, tuple)) else [v])
                     for k, v in alanlar.items()}

    def kesisim(self, o):
        if "ANY" in (self.media, o.media):
            return o if self.media == "ANY" else self
        if self.media != o.media:
            return None
        alan = {}
        for k in set(self.alan) | set(o.alan):
            if k in self.alan and k in o.alan:
                ortak = self.alan[k] & o.alan[k]
                if not ortak:
                    return None
                alan[k] = ortak
            else:
                alan[k] = self.alan.get(k) or o.alan[k]
        return Caps(self.media, **alan)

    def __str__(self):
        if self.media == "ANY":
            return "ANY"
        a = ",".join(f"{k}={'{' + ','.join(sorted(v)) + '}' if len(v) > 1 else next(iter(v))}"
                     for k, v in sorted(self.alan.items()))
        return self.media + ("," + a if a else "")
