def db_ikili(P, T, k=50.0):
    """Denklem (2): yaklaşık ikili harita 1 / (1 + exp(-k (P - T)))."""
    return 1.0 / (1.0 + np.exp(-k * (P - T)))

def db_turev(x, k=50.0):
    """Denklem (4): dl+/dx = -k f(x) exp(-kx) ve dl-/dx = k f(x); f(x) = sigmoid(kx)."""
    f = 1.0 / (1.0 + np.exp(-k * x))
    return -k * f * np.exp(-k * x), k * f

def poligon_ofset(pts, d, olcek=1000):
    """Vatti kırpma (pyclipper) ile çokgeni d kadar kaydır (d < 0: küçült)."""
    import pyclipper
    po = pyclipper.PyclipperOffset()
    po.AddPath([(int(round(x * olcek)), int(round(y * olcek))) for x, y in pts],
               pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    out = po.Execute(d * olcek)
    return [[(x / olcek, y / olcek) for x, y in p] for p in out]

def alan_cevre(pts):
    from shapely.geometry import Polygon
    p = Polygon(pts)
    return p.area, p.length
