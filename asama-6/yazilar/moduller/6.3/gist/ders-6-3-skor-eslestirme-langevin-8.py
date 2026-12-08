    print(f"{ad:<44}{pay:9.4f}{std:12.4f}{dm:12.4f}{w1:11.4f}")

# ====================================================================== şekiller
# Şekil 1: skor alanı, analitik ve öğrenilen
fig, eks = plt.subplots(1, 3, figsize=(15, 4.8))
gx = np.linspace(-9, 9, 19)
GX, GY = np.meshgrid(gx, gx)
P = np.stack([GX.ravel(), GY.ravel()], 1)
for ax, idx in zip(eks, (3, 6, 9)):
    sg_ = sigmalar[idx]
    dog = analitik_skor(P, sg_)
    og = skor_agi_np(P, sg_)
    lim = 12
    xx, yy = np.meshgrid(np.linspace(-lim, lim, 120), np.linspace(-lim, lim, 120))
    q = np.exp(ln_q_2b(np.stack([xx.ravel(), yy.ravel()], 1), sg_)).reshape(xx.shape)
    ax.contourf(xx, yy, q, levels=12, cmap="Oranges", alpha=0.6)
    # okları normalleştir (yön), uzunluk log ölçekli
    for v, ren, ad in ((dog, "tab:blue", "analitik"), (og, "tab:red", "öğrenilen")):
        n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
        L_ = np.log1p(n * max(sg_, 0.3))
        ax.quiver(P[:, 0], P[:, 1], (v / n * L_)[:, 0], (v / n * L_)[:, 1], color=ren, angles="xy",
                  scale_units="xy", scale=1.6, width=0.003, alpha=0.8, label=ad)
    ax.set_title(f"sigma_{idx + 1} = {sg_:.3f}")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
eks[0].legend(loc="upper left")
fig.suptitle("Skor alanı: analitik (mavi) ve öğrenilen (kırmızı); turuncu = q_sigma yoğunluğu; ok yönü gerçek, uzunluk log ölçekli")
fig.tight_layout()
fig.savefig(CIKTI / "0010_skor_alani.png", dpi=110)
plt.close(fig)

# Şekil 2: örnekler
fig, eks = plt.subplots(1, 4, figsize=(17, 4.4))
paneller = [("Tam örnekleme", ref[:NS]),
            ("Langevin (analitik skor, T=1000)", SONUC["Langevin (analitik, T=1000)"][0]),
            ("Tavlanmış Langevin (analitik skor)", SONUC["Tavlanmış (analitik, 10x100)"][0]),
            ("Tavlanmış Langevin (öğrenilen skor)", SONUC["Tavlanmış (öğrenilen, 10x100)"][0])]
for ax, (ad, xx) in zip(eks, paneller):
    ax.scatter(xx[:, 0], xx[:, 1], s=3, alpha=0.5)
    ax.set_xlim(-10, 10); ax.set_ylim(-10, 10); ax.set_aspect("equal")
    ax.set_title(f"{ad}\nmod payı = {np.mean(xx.sum(1) > 0):.3f} (kuram 0.8)", fontsize=9)
fig.tight_layout()
fig.savefig(CIKTI / "0010_ornekler.png", dpi=110)
plt.close(fig)

# Şekil 3: eğitim kaybı ve hata
fig, eks = plt.subplots(1, 2, figsize=(11, 4.2))
yum = np.convolve(kayip_dizi, np.ones(200) / 200, mode="valid")
eks[0].plot(yum)
eks[0].set_xlabel("adım"); eks[0].set_ylabel("DSM kaybı (lambda = sigma^2), 200 adım ortalaması")
eks[0].set_title("Eğitim kaybı: yatay taban sıfır değildir")
sy = [g[0] for g in GRID_SONUC]; sd = [g[1] for g in GRID_SONUC]
eks[1].semilogy(sigmalar, sy, "o-", label="yüksek yoğunluk")
eks[1].semilogy(sigmalar, sd, "s-", label="düşük yoğunluk")
eks[1].set_xscale("log"); eks[1].set_xlabel("sigma"); eks[1].set_ylabel("NMSE (skor hatası)")
eks[1].legend(); eks[1].set_title("Skor hatası: düşük yoğunlukta büyük")
fig.tight_layout()
fig.savefig(CIKTI / "0010_hata_sigma.png", dpi=110)
plt.close(fig)
print("\nşekiller: 0010_skor_alani.png, 0010_ornekler.png, 0010_hata_sigma.png")
