def odak_kaybi(x, y, alpha=0.25, gamma=2.0):
    """Lin ve ark. denklem (5): FL(p_t) = -alpha_t (1 - p_t)^gamma ln p_t. x: logit, y: 0/1."""
    xt = torch.where(y > 0, x, -x)              # (6): x_t = y' x, y' = +1 / -1
    ln_pt = -F.softplus(-xt)                    # ln sigma(x_t), taşmasız
    pt = ln_pt.exp()                            # (2): p_t
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return -alpha_t * (1 - pt) ** gamma * ln_pt


def odak_turevi(x, y, alpha=0.25, gamma=2.0):
    """Denklem (10), alpha_t ile: dFL/dx = alpha_t y' (1-p_t)^gamma (gamma p_t ln p_t + p_t - 1)."""
    yi = 2 * y - 1
    pt = torch.sigmoid(yi * x)
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return alpha_t * yi * (1 - pt) ** gamma * (gamma * pt * torch.log(pt) + pt - 1)
