def mlp_basla(tohum, h=16):
    g = torch.Generator().manual_seed(tohum)
    return [(torch.randn(h, 2, generator=g, dtype=D) * 0.7).requires_grad_(),
            (torch.randn(h, generator=g, dtype=D) * 0.3).requires_grad_(),
            (torch.randn(h, generator=g, dtype=D) * 0.5).requires_grad_(),
            torch.zeros((), dtype=D).requires_grad_()]


def v_kucuk(p, x, t):
    z = torch.stack([x, t], -1) @ p[0].T + p[1]
    return torch.tanh(z) @ p[2] + p[3]


def kayiplar(p):
    v = v_kucuk(p, XX, TT)
    l_cfm = (WW * (v - (AA - EE)) ** 2).sum()                 # hedef u(x|a) = a - eps
    l_fm = (WW * (v - u_marj(TT, XX)) ** 2).sum()             # hedef marjinal hız
    return l_cfm, l_fm


for tohum in (0, 1):
    p = mlp_basla(tohum)
    l_cfm, l_fm = kayiplar(p)
    g_cfm = torch.autograd.grad(l_cfm, p, retain_graph=True)
    g_fm = torch.autograd.grad(l_fm, p)
    gerek = max(float((a - b).norm() / b.norm()) for a, b in zip(g_cfm, g_fm))
    gn = torch.cat([g.reshape(-1) for g in g_fm]).norm()
    print(f"tohum {tohum}: L_CFM = {l_cfm:.10f}  L_FM = {l_fm:.10f}  L_CFM - L_FM = {l_cfm - l_fm:.10f}")
    print(f"         ||grad L_FM|| = {gn:.6f}   en büyük göreli gradyan farkı = {gerek:.2e}")
