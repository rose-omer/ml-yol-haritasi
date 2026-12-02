rng = np.random.default_rng(5)
Rg = rodrigues([0.02, 0.1, -0.01])
X = sahne(rng, 200)
a1 = izdus(K, X) + rng.normal(0, 0.5, (200, 2))
a2 = izdus(K, X @ Rg.T) + rng.normal(0, 0.5, (200, 2))   # t = 0
cv2.setRNGSeed(0)
R, t, mk, n = goreli_poz(a1, a2, K, uzak=1e4)
H, mh = cv2.findHomography(a1, a2, cv2.RANSAC, 2.0)
M = np.linalg.inv(K) @ H @ K
print(aci_R(R, Rg), t, mh.sum() / mk.sum(),
      np.linalg.svd(M / np.cbrt(np.linalg.det(M)), compute_uv=False))
