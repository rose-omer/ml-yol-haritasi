"""Ders 0014: Manim ile algoritma animasyonu.

İki kullanım:
  python 0014_manim_animasyon.py
      -> sayısal doğrulama, matplotlib kareleri, manim çizimi ve medya denetimi
  python -m manim render -ql 0014_manim_animasyon.py GradyanInisiSahnesi
      -> yalnız bir sahnenin çizimi (elle önizleme için)
"""
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

KOD = Path(__file__).resolve().parent
CIKTI = KOD / "cikti"
MEDYA = KOD.parent / ".denetim" / "0014_medya"
LATEX_VAR = shutil.which("latex") is not None

# ---------------------------------------------------------------- 1. kayıp ve GD
A_KAT, B_KAT = 1.0, 4.0                 # L(x, y) = 1/2 (a x^2 + b y^2)
BASLANGIC = np.array([2.0, 1.0])
ETALAR = [0.10, 0.40, 0.48, 0.52]
ADIM = 11


def kayip(p):
    return 0.5 * (A_KAT * p[..., 0] ** 2 + B_KAT * p[..., 1] ** 2)


def gradyan(p):
    return np.array([A_KAT * p[0], B_KAT * p[1]])


def gd_yorunge(eta, adim=ADIM, baslangic=BASLANGIC):
    noktalar = [baslangic.copy()]
    for _ in range(adim):
        noktalar.append(noktalar[-1] - eta * gradyan(noktalar[-1]))
    return np.array(noktalar)


def kapali_bicim(eta, adim=ADIM, baslangic=BASLANGIC):
    t = np.arange(adim + 1)[:, None]
    carpan = np.array([1 - eta * A_KAT, 1 - eta * B_KAT])
    return baslangic * carpan ** t


def oran(eta):
    return max(abs(1 - eta * A_KAT), abs(1 - eta * B_KAT))


# ------------------------------------------------------- 2. nicemleme ızgarası
def olcek_sifir(r_min, r_max, bit):
    q_min, q_max = 0, 2 ** bit - 1
    s = (r_max - r_min) / (q_max - q_min)
    z = int(np.round(q_min - r_min / s))
    return s, z, q_min, q_max


def nicemle(r, s, z, q_min, q_max):
    return np.clip(np.round(r / s) + z, q_min, q_max).astype(int)


def geri_nicemle(q, s, z):
    return s * (q - z)


R_MIN, R_MAX, BIT = -1.0, 2.5, 3
VERI = np.array([-0.8, 0.0, 0.3, 1.1, 2.4])

# -------------------------------------------------------------- 3. senaryo
SENARYO = [  # (sahne, tek fikir, ayrılan saniye, anlatım)
    ("S1", "Soru: neden bazı öğrenme oranları ıraksar?", 15,
     "Aynı kayıp, aynı başlangıç. Tek fark öğrenme oranı."),
    ("S2", "Kayıp yüzeyi: eş yükselti elipsleri", 25,
     "Elipsler eşit kayıp çizgileridir. Dar eksen dik yöndür."),
    ("S3", "Tek adım: eksi gradyan yönünde eta kadar", 25,
     "Her adım gradyanın tersine gider. Adım boyu eta çarpı gradyandır."),
    ("S4", "Öğrenme oranını artır: yavaş, hızlı, zikzak", 35,
     "Eta büyüdükçe yol kısalır. Bir eşikten sonra dik yönde zikzak başlar."),
    ("S5", "Eşik: eta, iki bölü b'yi geçince ıraksama", 30,
     "Dik eksende çarpan eksi birin altına iner. Yol dışarı kaçar."),
    ("S6", "Yakınlaştır: en iyi eta'da iki eksen eşit hızda", 30,
     "En iyi eta iki çarpanın mutlak değerini eşitler."),
    ("S7", "Özet ve kural", 20,
     "Kural: eta, iki bölü en büyük eğrilikten küçük olmalı."),
]
ANLATIM_HIZI = 2.0  # kelime/saniye: varsayım; kendi okuma hızını ölç


# ------------------------------------------------------------ 4. Manim sahneleri
try:
    from manim import (BLUE, GREY_B, LEFT, ORANGE, RED, RIGHT, UP, DOWN,
                       WHITE, YELLOW, Axes, Create, Dot, Ellipse,
                       FadeIn, FadeOut, Line, LaggedStart, MathTex,
                       MovingCameraScene, NumberLine, ReplacementTransform,
                       Restore, Scene, Text, Transform, ValueTracker, VGroup,
                       VMobject, Write, always_redraw)
    MANIM_VAR = True
except ImportError:
    MANIM_VAR = False

if MANIM_VAR:

    def formul(latex, duz, boyut=32):
        """LaTeX varsa MathTex, yoksa düz Text."""
        if LATEX_VAR:
            return MathTex(latex, font_size=boyut)
        return Text(duz, font_size=boyut * 0.7)

    class GradyanInisiSahnesi(MovingCameraScene):
        def construct(self):
            baslik = Text("Gradyan inişi: öğrenme oranının etkisi", font_size=36)
            self.play(Write(baslik))
            self.play(baslik.animate.scale(0.6).to_edge(UP))

            eksen = Axes(x_range=[-3, 3, 1], y_range=[-2.5, 2.5, 1],
                         x_length=6, y_length=5, tips=False).to_edge(LEFT)
            birim_x = eksen.x_length / 6
            birim_y = eksen.y_length / 5
            elipsler = VGroup(*[
                Ellipse(width=2 * np.sqrt(2 * c / A_KAT) * birim_x,
                        height=2 * np.sqrt(2 * c / B_KAT) * birim_y,
                        color=GREY_B, stroke_width=2).move_to(eksen.c2p(0, 0))
                for c in (0.25, 1.0, 2.25, 4.0)])
            self.play(Create(eksen))
            self.play(LaggedStart(*[Create(e) for e in elipsler], lag_ratio=0.3))

            kural = formul(r"\theta_t = \theta_{t-1} - \eta\, g_t",
                           "θ_t = θ_(t-1) − η · g_t")
            kural.move_to(RIGHT * 3.6 + UP * 2)
            self.play(FadeIn(kural))

            eta = ValueTracker(0.10)

            def yol_ciz():
                p = gd_yorunge(eta.get_value())
                p = p[np.all(np.abs(p) <= [3, 2.5], axis=1)]
                kose = [eksen.c2p(x, y) for x, y in p]
                cizgi = VMobject(color=YELLOW, stroke_width=3)
                cizgi.set_points_as_corners(kose)
                noktalar = VGroup(*[Dot(k, radius=0.05, color=YELLOW)
                                    for k in kose])
                return VGroup(cizgi, noktalar)

            yol = always_redraw(yol_ciz)
            eta_yazi = always_redraw(lambda: Text(
                f"η = {eta.get_value():.2f}   ρ = {oran(eta.get_value()):.2f}",
                font_size=28).next_to(kural, DOWN, buff=0.6))
            self.play(FadeIn(yol), FadeIn(eta_yazi))

            mini = Axes(x_range=[0, 0.6, 0.1], y_range=[0, 1.5, 0.5],
                        x_length=4, y_length=2, tips=False)
            mini.move_to(RIGHT * 3.6 + DOWN * 2)
            egri = mini.plot(oran, x_range=[0, 0.6, 0.005],
                             use_smoothing=False, color=BLUE)
            sinir = mini.plot(lambda e: 1.0, x_range=[0, 0.6], color=RED)
            imlec = always_redraw(lambda: Dot(
                mini.c2p(eta.get_value(), oran(eta.get_value())), color=YELLOW))
            self.play(Create(mini), Create(egri), Create(sinir), FadeIn(imlec))
            self.wait(1)
            for hedef, sure in ((0.40, 4), (0.48, 3), (0.52, 3)):
                self.play(eta.animate.set_value(hedef), run_time=sure)
                self.wait(1)

            esik = Text("kararlılık: η < 2/b = 0.50", font_size=24, color=RED)
            esik.next_to(eta_yazi, DOWN, buff=0.5)
            self.play(FadeIn(esik))
            en_iyi = Text("en iyi: η* = 2/(a+b) = 0.40", font_size=24,
                          color=BLUE).move_to(esik)
            self.play(ReplacementTransform(esik, en_iyi))
            self.play(eta.animate.set_value(0.40), run_time=2)

            self.camera.frame.save_state()
            self.play(self.camera.frame.animate.scale(0.45)
                      .move_to(eksen.c2p(0.4, 0)), run_time=2)
            self.wait(2)
            self.play(Restore(self.camera.frame), run_time=2)
            self.wait(1)

    class NicemlemeIzgarasiSahnesi(Scene):
        def construct(self):
            baslik = Text("Nicemleme ızgarası: ölçek s ve sıfır noktası z",
                          font_size=34).to_edge(UP)
            self.play(Write(baslik))

            dogru = NumberLine(x_range=[-1.5, 3.0, 0.5], length=12,
                               include_tip=False, color=WHITE)
            sayilar = VGroup(*[Text(str(k), font_size=18, color=GREY_B)
                               .move_to(dogru.n2p(k) + DOWN * 0.45)
                               for k in (-1, 0, 1, 2, 3)])
            self.play(Create(dogru), FadeIn(sayilar))
            r_max = ValueTracker(R_MAX)

            def izgara_ciz():
                s, z, q_min, q_max = olcek_sifir(R_MIN, r_max.get_value(), BIT)
                grup = VGroup()
                for q in range(q_min, q_max + 1):
                    x = dogru.n2p(geri_nicemle(q, s, z))
                    renk = YELLOW if q == z else BLUE
                    grup.add(Line(x + DOWN * 0.25, x + UP * 0.25,
                                  color=renk, stroke_width=4))
                    grup.add(Text(str(q), font_size=20, color=renk)
                             .next_to(x + UP * 0.25, UP, buff=0.1))
                return grup

            def ozet_ciz():
                s, z, _, _ = olcek_sifir(R_MIN, r_max.get_value(), BIT)
                return Text(f"r_max = {r_max.get_value():.2f}   s = {s:.3f}"
                            f"   z = {z}", font_size=26).to_edge(DOWN)

            izgara = always_redraw(izgara_ciz)
            ozet = always_redraw(ozet_ciz)
            self.play(FadeIn(izgara), FadeIn(ozet))

            veri = VGroup(*[Dot(dogru.n2p(r) + DOWN * 0.8, color=ORANGE)
                            for r in VERI])
            self.play(LaggedStart(*[FadeIn(d) for d in veri], lag_ratio=0.2))

            def hedefler():
                s, z, q_min, q_max = olcek_sifir(R_MIN, r_max.get_value(), BIT)
                r_sapka = geri_nicemle(nicemle(VERI, s, z, q_min, q_max), s, z)
                return VGroup(*[Dot(dogru.n2p(r), color=ORANGE)
                                for r in r_sapka])

            kopya = veri.copy()
            ses = MEDYA / "0014_tik.wav"
            if ses.exists():
                self.add_sound(str(ses))
            self.play(Transform(kopya, hedefler()), run_time=1.5)
            self.wait(1)
            self.play(FadeOut(kopya))

            for hedef in (1.5, R_MAX):
                self.play(r_max.animate.set_value(hedef), run_time=3)
                kopya = veri.copy()
                self.play(Transform(kopya, hedefler()), run_time=1.5)
                self.wait(1)
                self.play(FadeOut(kopya))
            self.wait(1)


# -------------------------------------------------------------- 5. yardımcılar
def tik_sesi(yol, sure=0.15, frekans=880, ornek=44100):
    t = np.arange(int(sure * ornek)) / ornek
    dalga = 0.4 * np.sin(2 * np.pi * frekans * t) * np.exp(-t * 25)
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(ornek)
        w.writeframes((dalga * 32767).astype(np.int16).tobytes())


def manim_ciz(sahne, *bayraklar):
    komut = [sys.executable, "-m", "manim", "render", *bayraklar,
             "--media_dir", str(MEDYA), "--progress_bar", "none",
             "-v", "WARNING", str(Path(__file__).resolve()), sahne]
    t0 = time.perf_counter()
    sonuc = subprocess.run(komut, capture_output=True, text=True)
    return sonuc.returncode, time.perf_counter() - t0


def video_bilgi(yol):
    import av
    with av.open(str(yol)) as kap:
        v = kap.streams.video[0]
        sesli = len(kap.streams.audio) > 0
        kare = sum(1 for _ in kap.decode(video=0))
        return v.width, v.height, float(v.average_rate), kare, sesli


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(exist_ok=True)
    MEDYA.mkdir(parents=True, exist_ok=True)

    print("=== 1. GD: kapalı biçim ve kararlılık ===")
    for eta in ETALAR:
        fark = np.max(np.abs(gd_yorunge(eta) - kapali_bicim(eta)))
        yol = gd_yorunge(eta, adim=200)
        L = kayip(yol)
        esik = np.argmax(L < 1e-3) if np.any(L < 1e-3) else None
        print(f"eta={eta:.2f}  carpanlar=({1 - eta * A_KAT:+.2f}, "
              f"{1 - eta * B_KAT:+.2f})  rho={oran(eta):.2f}  "
              f"max|yineleme-kapali|={fark:.1e}  "
              f"L<1e-3 adimi={esik}  L_200={L[-1]:.3e}")
    eta_izgara = np.linspace(0.01, 0.6, 5901)
    rho = np.array([oran(e) for e in eta_izgara])
    print(f"sayisal en iyi eta={eta_izgara[np.argmin(rho)]:.4f} "
          f"(kuram 2/(a+b)={2 / (A_KAT + B_KAT):.4f}), "
          f"rho*={rho.min():.4f} (kuram (k-1)/(k+1)={(4 - 1) / (4 + 1):.4f})")
    print(f"rho<1 olan en buyuk eta={eta_izgara[rho < 1].max():.4f} "
          f"(kuram 2/b={2 / B_KAT:.4f})")
    y = gd_yorunge(0.4, adim=2)
    print("elle ornek eta=0.40:", np.round(y, 4).tolist(),
          "L:", np.round(kayip(y), 4).tolist())

    print("\n=== 2. Nicemleme: olcek ve sifir noktasi ===")
    s, z, q_min, q_max = olcek_sifir(R_MIN, R_MAX, BIT)
    q = nicemle(VERI, s, z, q_min, q_max)
    r_sapka = geri_nicemle(q, s, z)
    print(f"bit={BIT}  s={s:.4f}  z={z}  ızgara="
          f"{np.round(geri_nicemle(np.arange(q_min, q_max + 1), s, z), 4).tolist()}")
    print("r     :", VERI.tolist())
    print("r/s   :", np.round(VERI / s, 4).tolist())
    print("q     :", q.tolist())
    print("r_sapka:", np.round(r_sapka, 4).tolist())
    print(f"max|hata|={np.max(np.abs(r_sapka - VERI)):.4f}  s/2={s / 2:.4f}  "
          f"gercel sifir -> {geri_nicemle(nicemle(np.array([0.0]), s, z, q_min, q_max), s, z)[0]:.4f}")
    s2, z2, _, _ = olcek_sifir(R_MIN, 1.5, BIT)
    q2 = nicemle(VERI, s2, z2, q_min, q_max)
    print(f"r_max=1.5 icin: s={s2:.4f}  z={z2}  ızgara uclari="
          f"[{geri_nicemle(q_min, s2, z2):.4f}, {geri_nicemle(q_max, s2, z2):.4f}]")
    print("q     :", q2.tolist())
    print("r_sapka:", np.round(geri_nicemle(q2, s2, z2), 4).tolist(),
          " hata:", np.round(geri_nicemle(q2, s2, z2) - VERI, 4).tolist())
    rng = np.random.default_rng(14)
    u = rng.uniform(-1.0, 2.5, 200_000)
    s8, z8, a8, b8 = olcek_sifir(-1.0, 2.5, 8)
    mse = np.mean((geri_nicemle(nicemle(u, s8, z8, a8, b8), s8, z8) - u) ** 2)
    print(f"INT8 (0..255): s={s8:.6f} z={z8}  MSE/(s^2/12)={mse / (s8 ** 2 / 12):.4f}")

    print("\n=== 3. Senaryo: 3 dakikalık anlatım ===")
    toplam = 0
    for ad, fikir, sure, metin in SENARYO:
        gerek = len(metin.split()) / ANLATIM_HIZI
        toplam += sure
        print(f"{ad} {sure:3d} sn  anlatim {gerek:4.1f} sn  "
              f"{'sigar' if gerek <= sure else 'SIGMAZ'}  | {fikir}")
    print(f"toplam={toplam} sn (hedef 180) -> {'tamam' if toplam == 180 else 'HATA'}")

    print("\n=== 4. Matplotlib kareleri ===")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs, ys = np.meshgrid(np.linspace(-3, 3, 301), np.linspace(-2.5, 2.5, 251))
    Z = kayip(np.stack([xs, ys], axis=-1))
    fig, eksenler = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, eta in zip(eksenler, ETALAR):
        ax.contour(xs, ys, Z, levels=[0.25, 1, 2.25, 4], colors="0.6")
        p = gd_yorunge(eta)
        ax.plot(p[:, 0], p[:, 1], "o-", color="#d55e00", ms=3, lw=1.5)
        ax.set_title(f"η = {eta:.2f}, ρ = {oran(eta):.2f}")
        ax.set_xlim(-3, 3), ax.set_ylim(-2.5, 2.5), ax.set_aspect("equal")
        ax.set_xlabel("x")
    eksenler[0].set_ylabel("y")
    fig.tight_layout()
    fig.savefig(CIKTI / "0014_gd_yorunge.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for satir, rmax in enumerate((2.5, 1.5)):
        s_, z_, a_, b_ = olcek_sifir(R_MIN, rmax, BIT)
        izg = geri_nicemle(np.arange(a_, b_ + 1), s_, z_)
        yv = 1 - satir
        ax.plot(izg, [yv] * len(izg), "|", ms=18, color="#0072b2", mew=2)
        ax.plot([0], [yv], "|", ms=22, color="#e69f00", mew=3)
        ax.plot(VERI, [yv - 0.25] * len(VERI), "o", color="#d55e00", ms=5)
        ax.text(-1.55, yv + 0.12, f"r_max={rmax}: s={s_:.3f}, z={z_}", fontsize=9)
    ax.set_yticks([]), ax.set_xlim(-1.6, 3.0), ax.set_ylim(-0.5, 1.4)
    ax.set_xlabel("gerçel değer r (mavi: ızgara, turuncu çizgi: sıfır, nokta: veri)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0014_nicemleme_izgara.png", dpi=110)
    plt.close(fig)
    print("kaydedildi: 0014_gd_yorunge.png, 0014_nicemleme_izgara.png")

    print("\n=== 5. Manim cizimi ===")
    print(f"manim kurulu: {MANIM_VAR}  latex: {LATEX_VAR}")
    if not MANIM_VAR:
        return
    tik_sesi(MEDYA / "0014_tik.wav")
    isler = [("GradyanInisiSahnesi", ("-ql",)),
             ("GradyanInisiSahnesi", ("-ql", "-s")),
             ("NicemlemeIzgarasiSahnesi", ("-ql",)),
             ("NicemlemeIzgarasiSahnesi", ("-ql", "--format", "gif")),
             ("NicemlemeIzgarasiSahnesi", ("-ql", "-s"))]
    for sahne, bayrak in isler:
        kod, sure = manim_ciz(sahne, *bayrak)
        print(f"{sahne:26s} {' '.join(bayrak):16s} donus={kod}  sure={sure:5.1f} sn")
    for mp4 in sorted(MEDYA.rglob("*.mp4")):
        if "partial" in str(mp4):
            continue
        g, y_, fps, kare, sesli = video_bilgi(mp4)
        print(f"{mp4.name}: {g}x{y_} {fps:.0f} fps  {kare} kare = "
              f"{kare / fps:.1f} sn  ses={sesli}  {mp4.stat().st_size / 1e6:.2f} MB")
    from PIL import Image
    for gif in sorted(MEDYA.rglob("*.gif")):
        with Image.open(gif) as im:
            print(f"{gif.name}: {im.size[0]}x{im.size[1]}  {im.n_frames} kare  "
                  f"{gif.stat().st_size / 1e6:.2f} MB")
    for png in sorted(MEDYA.rglob("*.png")):
        hedef = {"GradyanInisiSahnesi": "0014_gd_sahne_son_kare.png",
                 "NicemlemeIzgarasiSahnesi": "0014_nicemleme_sahne_son_kare.png"}
        for ad, dosya in hedef.items():
            if png.name.startswith(ad):
                shutil.copy(png, CIKTI / dosya)
                print(f"son kare -> {dosya}")


if __name__ == "__main__":
    main()
