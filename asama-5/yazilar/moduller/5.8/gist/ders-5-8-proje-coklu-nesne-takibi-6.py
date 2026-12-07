def hsv_hist(im, k):
    x1, y1, x2, y2 = [int(round(v)) for v in k]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, im.shape[1]), min(y2, im.shape[0])
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    hsv = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    return (h / h.sum()).astype(np.float32)
