"""Ders 0010 yardımcı: Şekil 2 (IsoFLOP eğrileri) için SVG noktaları. Chinchilla denk. (10) sabitleriyle."""
import math
E, A, B, al, be = 1.69, 406.4, 410.7, 0.34, 0.28
X0, X1, Y0, Y1 = 70, 690, 250, 20          # piksel: x 70..690, y 250 (alt) .. 20 (üst)
lx0, lx1 = 7.5, 12.0                        # log10 N
ly0, ly1 = 1.9, 3.1                         # L
px = lambda v: X0 + (v - lx0) / (lx1 - lx0) * (X1 - X0)
py = lambda v: Y0 - (v - ly0) / (ly1 - ly0) * (Y0 - Y1)
out = []
for g in (8, 9, 10, 11, 12):
    out.append(f'<path class="ince" d="M{px(g):.1f},{Y0} L{px(g):.1f},{Y1}"/><text class="kucuk soluk" x="{px(g):.1f}" y="266" text-anchor="middle">10^{g}</text>')
for v in (2.0, 2.2, 2.4, 2.6, 2.8, 3.0):
    out.append(f'<path class="ince" d="M{X0},{py(v):.1f} L{X1},{py(v):.1f}"/><text class="kucuk soluk" x="62" y="{py(v)+4:.1f}" text-anchor="end">{str(v).replace(".", ",")}</text>')
out.append(f'<path class="eksen" d="M{X0},{Y0} L{X1},{Y0} M{X0},{Y0} L{X0},{Y1}"/>')
mins = []
for C, cl, lab in ((1e20, "s1", "C = 10^20"), (1e21, "s2", "C = 10^21"), (1e22, "s3", "C = 10^22")):
    pts = []
    k = 0.0
    best = None
    for i in range(0, 451):
        lgN = lx0 + (lx1 - lx0) * i / 450
        N = 10 ** lgN
        D = C / (6 * N)
        L = E + A * N ** -al + B * D ** -be
        if L > ly1 or L < ly0:
            continue
        pts.append(f"{px(lgN):.1f},{py(L):.1f}")
        if best is None or L < best[0]:
            best = (L, N, D)
    out.append(f'<polyline class="{cl}" points="{" ".join(pts)}"/>')
    G = (al * A / (be * B)) ** (1 / (al + be))
    Ns = G * (C / 6) ** (be / (al + be)); Ds = C / (6 * Ns)
    Ls = E + A * Ns ** -al + B * Ds ** -be
    mins.append((C, Ns, Ds, Ls, cl))
    print(f"C={C:.0e}: N*={Ns:.4e} D*={Ds:.4e} L*={Ls:.4f} D/N={Ds/Ns:.1f}; ızgara en iyisi N={best[1]:.4e} L={best[0]:.4f}")
# en iyi noktalar ve N*(C) çizgisi
lg = [(math.log10(m[1]), m[3]) for m in mins]
out.append('<polyline class="cizgi" stroke-dasharray="5 4" points="' + " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in lg) + '"/>')
for (a, b), m in zip(lg, mins):
    d = {"s1": "d1", "s2": "d2", "s3": "d3"}[m[4]]
    out.append(f'<circle class="{d}" cx="{px(a):.1f}" cy="{py(b):.1f}" r="5"/>')
print("\n".join(out))
