def logsumexp(z, eksen=-1):
    m = np.max(z, axis=eksen, keepdims=True)          # en büyük logit
    return (m + np.log(np.sum(np.exp(z - m), axis=eksen, keepdims=True))).squeeze(eksen)

def log_softmax(z):
    # log p_i = z_i - LSE(z); softmax'ı ayrıca hesaplamadan
    return z - logsumexp(z)[..., None]
