def kutu_cs(kutu_xywh, w=192, h=256, dolgu=1.25):
    """COCO biçimli kutu -> merkez, ölçek (piksel; en-boy oranı w/h'ye sabitlenir, dolgu çarpılır)."""
    x, y, bw, bh = kutu_xywh[:4]
    c = np.array([x + bw / 2, y + bh / 2], np.float64)
    oran = w / h
    if bw > oran * bh:
        bh = bw / oran
    else:
        bw = bh * oran
    return c, np.array([bw, bh]) * dolgu

def udp_kirp(img, c, s, w=192, h=256, donme=0.0):
    """UDP kırpma: kutunun iki ucu çıktı piksellerinin (0 ve w-1) ve (0 ve h-1) uçlarına gider."""
    sx, sy = (w - 1) / s[0], (h - 1) / s[1]
    t = math.radians(donme)
    M = np.array([[math.cos(t) * sx, -math.sin(t) * sx, sx * (-c[0] * math.cos(t) + c[1] * math.sin(t) + 0.5 * s[0])],
                  [math.sin(t) * sy, math.cos(t) * sy, sy * (-c[0] * math.sin(t) - c[1] * math.cos(t) + 0.5 * s[1])]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)

def isi_to_resim(p, c, s, hm_w, hm_h):
    """ısı haritası koordinatı -> özgün resim koordinatı (UDP: ölçek s/(Wm-1))."""
    q = np.array(p, np.float64).copy()
    q[..., 0] = q[..., 0] * s[0] / (hm_w - 1) + c[0] - s[0] / 2
    q[..., 1] = q[..., 1] * s[1] / (hm_h - 1) + c[1] - s[1] / 2
    return q

def kod_coz(self, cikti, c, s, k=2.0):
    sx, sy = cikti
    x = sx[0].argmax(-1) / k
    y = sy[0].argmax(-1) / k
    skor = 0.5 * (sx[0].max(-1) + sy[0].max(-1))
    kp = np.stack([x, y], -1) / np.array([192, 256]) * s + c - s / 2
    return kp, skor
