mp, mq = C.mean(0), G.mean(0)
U, D, Vt = np.linalg.svd((G - mq).T @ (C - mp))
W = np.eye(3); W[2, 2] = np.sign(np.linalg.det(U @ Vt))
R1 = U @ W @ Vt                                    # s = 1
e1 = np.linalg.norm(G - ((R1 @ C.T).T + mq - R1 @ mp), axis=1)
print(np.sqrt((e1 ** 2).mean()))                   # 3.930
s2, R2, t2 = umeyama(C[:20], G[:20])
e2 = np.linalg.norm(G - (s2 * (R2 @ C.T).T + t2), axis=1)
print(np.sqrt((e2 ** 2).mean()))                   # 0.0167
