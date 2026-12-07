import numpy as np
H = np.array([[4., 2], [2, 4]]); Hi = np.linalg.inv(H)
w = np.array([0.7, 0.2]); q = lambda x: 0.5 * np.round(2 * x)
e = (w[0] - q(w[0])) / Hi[0, 0]
w2 = w[1] - e * Hi[0, 1]
g = np.array([q(w[0]), q(w2)]); r = q(w)
f = lambda d: 0.5 * d @ H @ d
print(f(g - w), f(r - w))   # 0.14 0.24
