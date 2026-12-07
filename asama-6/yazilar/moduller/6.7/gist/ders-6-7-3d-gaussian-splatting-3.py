Ut = torch.tensor(U, dtype=torch.float64)
Sg_t = torch.tensor(Sig1, dtype=torch.float64, requires_grad=True)
f_S2 = lambda S: (Ut @ S @ Ut.T)
Jac = torch.autograd.functional.jacobian(f_S2, Sg_t)                # (2,2,3,3): dΣ'_ab / dΣ_ij
formul = np.zeros((2, 2, 3, 3))
for aa in range(2):
    for bb in range(2):
        for i in range(3):
            for j in range(3):
                formul[aa, bb, i, j] = U[aa, i] * U[bb, j]           # Ek A: U_ai U_bj
print(f"dΣ'/dΣ: Ek A formülü ile otomatik türev arasındaki en büyük fark = {np.abs(Jac.numpy() - formul).max():.2e}")

R1t = torch.tensor(R1, dtype=torch.float64)
st = torch.tensor(s1, dtype=torch.float64, requires_grad=True)
f_Ss = lambda s: (R1t * s[None, :]) @ (R1t * s[None, :]).T
Js = torch.autograd.functional.jacobian(f_Ss, st)                   # (3,3,3): dΣ_ij / ds_k
formul_s = np.zeros((3, 3, 3))
for k in range(3):
    formul_s[:, :, k] = 2 * s1[k] * np.outer(R1[:, k], R1[:, k])    # Σ = Σ_k s_k^2 r_k r_k^T
print(f"dΣ/ds_k = 2 s_k r_k r_k^T: otomatik türevle en büyük fark = {np.abs(Js.numpy() - formul_s).max():.2e}")
