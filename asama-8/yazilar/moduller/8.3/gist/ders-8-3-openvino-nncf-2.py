def letterbox(bgr):
    """BGR görüntüyü 640x640'a yerleştirir (oran korunur, gri 114 dolgu). Döner: (görüntü, r, sol, üst)."""
    import cv2
    h, w = bgr.shape[:2]
    r = min(S / h, S / w)
    nw, nh = round(w * r), round(h * r)
    im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    dw, dh = (S - nw) / 2, (S - nh) / 2
    ust, alt = round(dh - 0.1), round(dh + 0.1)
    sol, sag = round(dw - 0.1), round(dw + 0.1)
    im = cv2.copyMakeBorder(im, ust, alt, sol, sag, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im, r, sol, ust

def onisle(lb):
    """letterbox'lı BGR uint8 (640,640,3) -> RGB float32 NCHW [0,1]."""
    return np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1)[None]).astype(np.float32) / 255.0

def coz(cikti, v, esik=0.001, en_cok=300):
    """YOLO ham çıktısı (1,84,8400) -> kutu (xyxy, özgün piksel), skor, sınıf. Çoklu etiket + NMS(0,7)."""
    import torch
    import torchvision
    p = cikti[0].T
    sk = p[:, 4:]
    i, c = np.nonzero(sk > esik)
    s = sk[i, c]
    if len(s) > 3000:
        k = np.argpartition(-s, 3000)[:3000]
        i, c, s = i[k], c[k], s[k]
    b = p[i, :4]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    if len(s) == 0:
        return xyxy, s, c
    keep = torchvision.ops.batched_nms(torch.from_numpy(xyxy), torch.from_numpy(s), torch.from_numpy(c), 0.7)[:en_cok].numpy()
    xyxy, s, c = xyxy[keep], s[keep], c[keep]
    xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - v["sol"]) / v["r"]).clip(0, v["w"])
    xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - v["ust"]) / v["r"]).clip(0, v["h"])
    return xyxy, s, c
