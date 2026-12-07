# ================================================================ 3
baslik("3. Parametre sayısı: 4d^2, h'den bağımsız")
d = 64
for h in (1, 2, 4, 8, 16):
    n0 = sum(p.numel() for p in MultiHeadAttention(d, h).parameters())
    n1 = sum(p.numel() for p in MultiHeadAttention(d, h, bias=True).parameters())
    print(f"d={d} h={h:2d} d_k={d // h:2d}: sapmasız {n0} (4d^2={4 * d * d}), "
          f"sapmalı {n1} (4d^2+4d={4 * d * d + 4 * d})")
