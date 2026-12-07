def dfl_kayip(logit, y):
    """GFL'deki DFL: y_i <= y < y_{i+1} için -( (y_{i+1}-y) ln S_i + (y-y_i) ln S_{i+1} )."""
    R = logit.shape[-1]
    y = y.clamp(0, R - 1 - 0.01)
    i = y.floor().long()
    wl = (i + 1) - y
    wr = y - i
    logp = F.log_softmax(logit, -1)
    return -(wl * logp.gather(-1, i[..., None])[..., 0] + wr * logp.gather(-1, (i + 1)[..., None])[..., 0])
