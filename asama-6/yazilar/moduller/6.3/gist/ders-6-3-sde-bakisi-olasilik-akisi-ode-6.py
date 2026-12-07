# ====================================================================== 5. elle örnek (1B)
baslik("5. Elle örnek sayıları: 1B Gauss verisi N(1; 0,5^2), VP-SDE")
mu0, sd0 = 1.0, 0.5
t = 0.5
print(f"beta(0,5) = {beta(t):.4f};  B(0,5) = {Bint(t):.6f}")
print(f"m(0,5) = exp(-B/2) = {m_(t):.6f};  exp(-B) = {np.exp(-Bint(t)):.6f};  v(0,5) = {v_(t):.6f}")
print(f"q_t: ortalama = m mu0 = {m_(t) * mu0:.6f}; varyans = m^2 sd0^2 + v = "
      f"{m_(t) ** 2 * sd0 ** 2:.6f} + {v_(t):.6f} = {m_(t) ** 2 * sd0 ** 2 + v_(t):.6f}")
# ileri EM adımı
x, dt, z = 1.0, 0.1, 0.5
b = beta(0.5)
print(f"ileri EM adımı (t = 0,5, dt = 0,1, x = 1, z = 0,5): sürükleme = -b x/2 dt = {-0.5 * b * x * dt:.6f}; "
      f"gürültü = sqrt(b dt) z = {math.sqrt(b * dt):.6f} * 0,5 = {math.sqrt(b * dt) * z:.6f}; "
      f"x yeni = {x - 0.5 * b * x * dt + math.sqrt(b * dt) * z:.6f}")
# ters adımlar
x = 0.8
s2 = m_(t) ** 2 * sd0 ** 2 + v_(t)
sk = -(x - m_(t) * mu0) / s2
print(f"ters adım (t = 0,5, x = 0,8): q_t varyansı = {s2:.6f}; skor = -(x - m mu0)/s2 = "
      f"-({x} - {m_(t) * mu0:.6f})/{s2:.6f} = {sk:.6f}")
dt, z = 0.1, -0.4
dr = 0.5 * b * x + b * sk
print(f"  ters SDE: sürükleme = (b x/2 + b skor) dt = ({0.5 * b * x:.6f} + {b * sk:.6f}) * 0,1 = {dr * dt:.6f}; "
      f"gürültü = {math.sqrt(b * dt):.6f} * (-0,4) = {math.sqrt(b * dt) * z:.6f}; x yeni = {x + dr * dt + math.sqrt(b * dt) * z:.6f}")
drp = 0.5 * b * (x + sk)
print(f"  ODE (Euler): hız = b (x + skor)/2 = {drp:.6f}; x yeni = {x + drp * dt:.6f}")
print(f"  ODE ile SDE sürüklemesi farkı: b skor / 2 = {0.5 * b * sk:.6f} (SDE sürüklemesinin yarısı kadar fazladan skor)")
