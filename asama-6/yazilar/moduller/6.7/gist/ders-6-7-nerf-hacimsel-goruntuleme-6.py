def bolum2():
    print("\n=== 2. Elle örnek: üç örnek, δ_i = 0,5 ===")
    sig = np.array([0.5, 3.0, 1.0])
    dl = np.array([0.5, 0.5, 0.5])
    ts = np.array([2.0, 2.5, 3.0])
    c = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    x = sig * dl
    al = 1.0 - np.exp(-x)
    S = np.concatenate([[0.0], np.cumsum(x)])
    T = np.exp(-S[:-1])
    w = T * al
    print(f"σ δ = {x}")
    print(f"α = 1 - exp(-σ δ) = {al}")
    print(f"Σ_(j<i) σ_j δ_j = {S[:-1]}")
    print(f"T = exp(-Σ) = {T}")
    print(f"T (çarpım ∏(1-α)) = {np.concatenate([[1.0], np.cumprod(1 - al)[:-1]])}")
    print(f"w = T α = {w}")
    print(f"Σ w = {w.sum():.6f}; 1 - T_4 = {1 - np.exp(-S[-1]):.6f}; T_4 = {np.exp(-S[-1]):.6f}")
    C = (w[:, None] * c).sum(0)
    print(f"Ĉ = Σ w c = {C}")
    print(f"derinlik D = Σ w t = {(w * ts).sum():.6f}; opaklık A = Σ w = {w.sum():.6f}")
    beyaz = C + (1 - w.sum()) * np.ones(3)
    print(f"beyaz arka plan: Ĉ + (1 - A) 1 = {beyaz}")
    # ön-arka
    Cc, Tc = np.zeros(3), 1.0
    for i in range(3):
        Cc += Tc * al[i] * c[i]
        Tc *= 1 - al[i]
    print(f"ön-arka birleştirme: Ĉ = {Cc}, T = {Tc:.6f}")
    # arka-ön 'over': C_i = α_i c_i + (1-α_i) C_(i+1)
    Cb = np.zeros(3)
    for i in (2, 1, 0):
        Cb = al[i] * c[i] + (1 - al[i]) * Cb
    print(f"arka-ön 'over': Ĉ = {Cb}")
    print(f"en büyük fark = {max(np.abs(Cc - C).max(), np.abs(Cb - C).max()):.2e}")
    # δ'yı yarıya böl: 6 örnek, aynı σ tekrarlı → aynı sonuç (parçalı sabit)
    sig2 = np.repeat(sig, 2)
    dl2 = np.repeat(dl / 2, 2)
    c2 = np.repeat(c, 2, 0)
    al2 = 1 - np.exp(-sig2 * dl2)
    T2 = np.exp(-np.concatenate([[0.0], np.cumsum(sig2 * dl2)[:-1]]))
    print(f"kutuyu ikiye bölme (aynı σ, c): Ĉ = {((T2 * al2)[:, None] * c2).sum(0)} (parçalı sabit ⇒ değişmez)")
    # opak yüzey: σ -> ∞
    for s in (1.0, 10.0, 100.0):
        a = 1 - math.exp(-s * 0.5)
        print(f"σ = {s:5.1f}: α = {a:.6f}")
    return dict(al=al, T=T, w=w, C=C)
