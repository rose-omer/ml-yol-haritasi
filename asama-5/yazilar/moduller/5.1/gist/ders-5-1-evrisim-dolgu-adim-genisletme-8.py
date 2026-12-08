# ------------------------------------------------------------------ 7
print("\n=== 7. Evrişim = paylaşımlı ağırlıklı seyrek tam bağlı katman ===")
# elle örneğin katmanını (5x5 -> 3x3, p=1, s=2) 9x25 matris olarak kur
k, p, s, d = 3, 1, 2, 1
A = np.zeros((9, 25))
for i in range(3):
    for j in range(3):
        for u in range(k):
            for v in range(k):
                r, q = i * s + u * d - p, j * s + v * d - p     # dolgusuz koordinat
                if 0 <= r < 5 and 0 <= q < 5:                    # dolgu bölgesi sıfır katkı verir
                    A[i * 3 + j, r * 5 + q] = K[u, v]
print("A şekli:", A.shape, " sıfırdan farklı:", np.count_nonzero(A), "/", A.size,
      " farklı değer sayısı (0 hariç):", len(np.unique(A[A != 0])))
print("A @ vec(X) ile elle örnek Y farkı:", np.abs(A @ X.ravel() - Y.ravel()).max())
print("A'nın ilk satırı 5x5 olarak (Y[0,0] hangi piksellere bakar):")
print(A[0].reshape(5, 5).astype(int))
