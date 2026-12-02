    G3 = np.exp(log_softmax(logit))     # p
    G3[np.arange(N), y] -= 1.0          # p - y (one-hot çıkarma)
    G3 /= N                             # 1/N: ortalama kayıp (Ders 7)             (N,2)
    g = {}
    g["W3"] = G3.T @ A2                 # (2,N) @ (N,16)  -> (2,16)
    g["b3"] = G3.sum(axis=0)            #                    (2,)
    dA2 = G3 @ P["W3"]                  # (N,2) @ (2,16)  -> (N,16)
    dZ2 = dA2 * (Z2 > 0)                # ReLU geri geçişi: maske                  (N,16)
