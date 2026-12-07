# ======================================================================
baslik("5. Hata mertebesi (kapalı çözümlü Gauss ODE'si, sigma_data = 0,5)")
yontem1 = {
    "Euler(=DDIM)": lambda x, s, t: x + (t - s) * (x - D1(x, s)) / s,
    "Heun": lambda x, s, t: x + (t - s) * 0.5 * ((x - D1(x, s)) / s + ((x + (t - s) * (x - D1(x, s)) / s) - D1(x + (t - s) * (x - D1(x, s)) / s, t)) / t),
}


def dpm2_1b(x, s, t):
    m = math.sqrt(s * t)
    u = x + (m - s) * (x - D1(x, s)) / s
    return x + (t - s) * (u - D1(u, m)) / m


def dpmpp_1b(x, s, t):
    m = math.sqrt(s * t)
    u = (m / s) * x + (1 - m / s) * D1(x, s)
    return (t / s) * x + (1 - t / s) * D1(u, m)


yontem1["DPM-Solver-2"] = dpm2_1b
yontem1["DPM-Solver++(2S)"] = dpmpp_1b
print("Yerel hata: sigma_a = 1, x_a = 1 (kapalı çözümde), adım h = sigma_a - sigma_b; h yarılanınca oran 2^p")
yerel = {}
for ad, f in yontem1.items():
    hs = [0.4, 0.2, 0.1, 0.05]
    er = [abs(f(1.0, 1.0, 1.0 - h) - x_tam(1.0, 1.0, 1.0 - h)) for h in hs]
    oran = [er[i] / er[i + 1] for i in range(len(er) - 1)]
    yerel[ad] = (hs, er)
    print(f"  {ad:<17} hatalar {', '.join(f'{e:.3e}' for e in er)}; oranlar {', '.join(f'{o:.3f}' for o in oran)}; p = {np.log2(oran[-1]):.3f}")
print("Genel hata: sigma_a = 4 -> 0,5 (düzgün sigma), N adım; hata tam çözüme göre")
genel = {}
Ns = [4, 8, 16, 32, 64, 128]
for ad, f in yontem1.items():
    er = []
    for N in Ns:
        sgn = np.linspace(4.0, 0.5, N + 1)
        x = 1.0
        for i in range(N):
            x = f(x, sgn[i], sgn[i + 1])
        er.append(abs(x - x_tam(1.0, 4.0, 0.5)))
    egim = np.polyfit(np.log(Ns[2:]), np.log(er[2:]), 1)[0]
    genel[ad] = er
    print(f"  {ad:<17} hatalar {', '.join(f'{e:.2e}' for e in er)}; log-log eğim {egim:.3f}")
