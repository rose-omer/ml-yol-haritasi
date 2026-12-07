def kosullama(x_on, P_on, z, H, R):
    """Ortak Gauss (x, z): mu = (x-, H x-), Sigma = [[P, P H^T],[H P, S]].
    Ders 0008: mu_1|2 = mu_1 + S12 S22^-1 (z - mu_2); S_1|2 = S11 - S12 S22^-1 S21."""
    mu2 = H @ x_on
    S11, S12 = P_on, P_on @ H.T
    S22 = H @ P_on @ H.T + R
    mu = x_on + S12 @ np.linalg.solve(S22, z - mu2)
    Sg = S11 - S12 @ np.linalg.solve(S22, S12.T)
    return mu, Sg
