# Ders 27: float16 sınırları, bit düzeni ve kayıp ölçekleme (yalnız NumPy)
import warnings
import numpy as np

warnings.filterwarnings("ignore")   # float16 taşma uyarılarını sustur; sonucu kendimiz gösteriyoruz

# --- 1) Bit düzenini ayrıştır: işaret | üs | mantis ---
def bit_ayir(x, tur):
    if tur == "float16":
        b = int(np.float16(x).view(np.uint16)); toplam, us_bit, man_bit = 16, 5, 10
    elif tur == "float32":
        b = int(np.float32(x).view(np.uint32)); toplam, us_bit, man_bit = 32, 8, 23
    else:  # bfloat16: float32'nin üst 16 biti (yuvarlamalı kesme aşağıda)
        b = bf16_bit(x); toplam, us_bit, man_bit = 16, 8, 7
    s = format(b, "0{}b".format(toplam))
    return s[0], s[1:1 + us_bit], s[1 + us_bit:], hex(b)

def bf16_bit(x):
    # float32 bitlerini al; alt 16 biti en yakına (eşitlikte çifte) yuvarlayarak at
    b = int(np.float32(x).view(np.uint32))
    yuvarla = 0x7FFF + ((b >> 16) & 1)       # eşitlikte çift sayıya yuvarlama
    return ((b + yuvarla) >> 16) & 0xFFFF

def bf16_deger(x):
    # bfloat16'ya yuvarla, geri float32 olarak döndür
    b = np.uint32(bf16_bit(x)) << np.uint32(16)
    return np.array(b, dtype=np.uint32).view(np.float32)

for tur in ("float32", "float16", "bfloat16"):
    s, u, m, h = bit_ayir(0.1, tur)
    print(f"0.1 {tur:9s} işaret={s} üs={u} mantis={m} ({h})")

# --- 2) Aralık ve duyarlık tablosu ---
f16, f32 = np.finfo(np.float16), np.finfo(np.float32)
print("\nfloat16 : en büyük", float(f16.max), "| en küçük normal", float(f16.tiny),
      "| en küçük altnormal", 2.0 ** -24, "| eps", float(f16.eps))
print("float32 : en büyük", float(f32.max), "| en küçük normal", float(f32.tiny), "| eps", float(f32.eps))
print("bfloat16: en büyük", float(bf16_deger(3.3895e38)), "| en küçük normal", 2.0 ** -126, "| eps", 2.0 ** -7)

# --- 3) Taşma ---
print("\n-- Taşma (overflow) --")
print("float16(70000) =", np.float16(70000))
print("float16(256)*float16(256) =", np.float16(256) * np.float16(256))
print("exp(12) float32 =", np.exp(np.float32(12)), "| float16 =", np.exp(np.float16(12)))

# --- 4) Alt taşma ---
print("\n-- Alt taşma (underflow) --")
for v in (1e-4, 6.0e-5, 1e-6, 3e-8, 1e-8):
    print(f"float16({v:g}) = {float(np.float16(v)):.4g}")

# --- 5) Duyarlık kaybı: büyük sayıya küçük sayı eklemek ---
print("\n-- Duyarlık --")
print("float16: 1 + 0.0001 =", float(np.float16(1) + np.float16(0.0001)))
print("float16: 2048 + 1   =", float(np.float16(2048) + np.float16(1)))
print("float32: 1 + 0.0001 =", np.float32(1) + np.float32(0.0001))

# --- 6) Kayıp ölçekleme: küçük gradyanlar float16'da kaybolur ---
print("\n-- Kayıp ölçekleme --")
rng = np.random.default_rng(0)
grad = (10.0 ** rng.uniform(-9, -4, size=1000)).astype(np.float32)   # küçük gradyanlar
olcek = np.float32(2 ** 16)
dogrudan = grad.astype(np.float16)                                    # ölçeksiz dönüşüm
olcekli = (grad * olcek).astype(np.float16)                           # önce ölçekle
geri = olcekli.astype(np.float32) / olcek                             # float32'de ölçeği geri al
print("sıfıra düşen gradyan oranı, ölçeksiz :", float(np.mean(dogrudan == 0)))
print("sıfıra düşen gradyan oranı, ölçekli  :", float(np.mean(olcekli == 0)))
print("ölçekli yolda en büyük göreli hata    :", float(np.max(np.abs(geri - grad) / grad)))

# --- 7) Ölçek dinamiği (GradScaler mantığının sade benzetimi) ---
print("\n-- Ölçek güncelleme benzetimi (growth_interval=3, yalnız öğretici) --")
olcek, iyi_adim, buyume, kucul, aralik = 65536.0, 0, 2.0, 0.5, 3
gradyan_tepe = [1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0]   # her adımın en büyük gerçek gradyanı
for adim, g in enumerate(gradyan_tepe, 1):
    olcekli_g = g * olcek
    if olcekli_g > 65504.0:                      # float16'da inf olur
        durum = "inf: adım atlandı"
        olcek *= kucul
        iyi_adim = 0
    else:
        durum = "adım atıldı"
        iyi_adim += 1
        if iyi_adim == aralik:
            olcek *= buyume
            iyi_adim = 0
    print(f"adım {adim}: tepe gradyan*ölçek = {olcekli_g:9.1f} -> {durum}; yeni ölçek = {olcek:.0f}")
