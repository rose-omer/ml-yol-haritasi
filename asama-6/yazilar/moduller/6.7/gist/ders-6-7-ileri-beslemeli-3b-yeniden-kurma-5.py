def bilineer(Pl, a, b):
    """Pl (C,R,R); (a,b) in [-1,1]; align_corners=False: piksel merkezi (i+1/2)/R * 2 - 1 -> koordinat q = (a+1)/2 R - 1/2."""
    qx, qy = (a + 1) / 2 * Rt - 0.5, (b + 1) / 2 * Rt - 0.5
    x0, y0 = math.floor(qx), math.floor(qy)
    fx_, fy_ = qx - x0, qy - y0
    v = 0
    for dx, dy, w in ((0, 0, (1 - fx_) * (1 - fy_)), (1, 0, fx_ * (1 - fy_)), (0, 1, (1 - fx_) * fy_), (1, 1, fx_ * fy_)):
        xi, yi = x0 + dx, y0 + dy
        if 0 <= xi < Rt and 0 <= yi < Rt:
            v = v + w * Pl[:, yi, xi]
    return v
