import numpy as np
b0 = np.array([100, 50, 200, 150.]); b1 = np.array([160, 70, 280, 190.])
b = 0.6 * b0 + 0.4 * b1; print(b)   # [124.  58. 232. 166.]
def iou(a, c):
    x1, y1 = max(a[0], c[0]), max(a[1], c[1]); x2, y2 = min(a[2], c[2]), min(a[3], c[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (c[2]-c[0])*(c[3]-c[1]) - i)
print(round(iou(b, np.array([130, 58, 235, 168.])), 4), 11, round(1 - 11 / 101, 4))   # 0.9031 11 0.8911
