D = (dO * O).sum(axis=1)                                           # D_i = dO_i . O_i  (denklem (4))
for j in range(math.ceil(T / Bc)):
    cj = slice(j * Bc, min((j + 1) * Bc, T))
    for i in range(math.ceil(T / Br)):
        ri = slice(i * Br, min((i + 1) * Br, T))
        if nedensel and cj.start > ri.stop - 1:
            continue
        S = tau * Q[ri] @ K[cj].T
        if nedensel:
            S = np.where(np.arange(cj.start, cj.stop)[None, :] <= np.arange(ri.start, ri.stop)[:, None], S, -np.inf)
        P = np.exp(S - lse[ri, None])                              # yeniden hesap
        dV[cj] += P.T @ dO[ri]                                     # (3)
        dP = dO[ri] @ V[cj].T
        dS = P * (dP - D[ri, None])                                # dS_ij = P_ij (dP_ij - D_i)
        dQ[ri] += tau * dS @ K[cj]                                 # (5)
        dK[cj] += tau * dS.T @ Q[ri]                               # (6)
return dQ, dK, dV
