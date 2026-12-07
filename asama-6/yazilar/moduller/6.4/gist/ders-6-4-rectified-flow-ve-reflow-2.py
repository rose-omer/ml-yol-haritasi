def u_marj(t, x):
    """1B, X0 ~ N(0,1), X1 in {+1,-1}: v(x,t) = E[X1 - X0 | X_t = x] = (tanh(x t/(1-t)^2) - x)/(1-t)."""
    return (torch.tanh(x * t / (1 - t) ** 2) - x) / (1 - t)


def v_iki(t, x):
    """Bir düzeltmeden sonraki alan (Z1 = işaret(Z0)): v(x,t) = (işaret(x) - x)/(1-t)."""
    return (torch.sign(x) - x) / (1 - t)


def npdf(x):
    return math.exp(-0.5 * x * x) / SQ2PI
