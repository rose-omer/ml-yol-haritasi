# ======================================================================
baslik("9. Şekiller ve sonuç dosyası")
renk = {"Euler VP-ODE, t-düzgün": "#999999", "DDIM=DPM-1, t-düzgün": "#d95f02", "DDIM=DPM-1, lambda-düzgün": "#e6ab02",
        "Euler (EDM), rho=7": "#7570b3", "Heun, t-düzgün": "#66a61e", "Heun, lambda-düzgün": "#1b9e77",
        "Heun (EDM), rho=7": "#0b6e4f", "DPM-Solver-2, lambda-düzgün": "#1f78b4", "DPM-Solver-2, rho=7": "#a6cee3",
        "DPM-Solver++(2S), lambda-düzgün": "#e7298a"}
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for ad in yontemler:
    ax[0].loglog(NFE_LISTE, sonuc["rms"][ad], "o-", color=renk[ad], label=ad, ms=4)
    ax[1].loglog(NFE_LISTE, sonuc["w1"][ad], "o-", color=renk[ad], ms=4)
ax[0].set_xlabel("NFE")
ax[0].set_ylabel("RMS örnek hatası (başvuru çözüme göre)")
ax[0].set_title("Aynı x_T, yörünge hatası")
ax[1].axhline(taban, color="k", lw=0.8, ls="--")
ax[1].set_xlabel("NFE")
ax[1].set_ylabel("kesilmiş W1 (kesikli çizgi: örnekleme tabanı)")
ax[1].set_title("Gerçek veriye dağılım uzaklığı")
ax[0].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(CIKTI / "0013_nfe_hata.png", dpi=130)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for ad, (hs, er) in yerel.items():
    ax[0].loglog(hs, er, "o-", label=ad)
ax[0].set_xlabel("adım h")
ax[0].set_ylabel("yerel hata")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3, which="both")
for ad, er in genel.items():
    ax[1].loglog(Ns, er, "o-", label=ad)
ax[1].set_xlabel("adım sayısı N")
ax[1].set_ylabel("genel hata")
ax[1].grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(CIKTI / "0013_mertebe.png", dpi=130)
plt.close()

fig, ax = plt.subplots(1, 5, figsize=(17, 3.6))
secim = [("Gerçek veri", None), ("Euler VP-ODE, t-düzgün", 9), ("DDIM=DPM-1, lambda-düzgün", 9), ("Heun (EDM), rho=7", 9), ("DPM-Solver-2, lambda-düzgün", 9)]
for a, (ad, k) in zip(ax, secim):
    if k is None:
        x = x_dogru[:3000]
    else:
        x = ornekle(yontemler[ad], N_den(yontemler[ad][0], k), z_ana[:3000], y0_ana[:3000])
    a.scatter(x[:, 0], x[:, 1], s=2, alpha=0.5)
    a.set_title(ad if k is None else f"{ad}\nNFE = {k}", fontsize=8)
    a.set_xlim(-5, 5)
    a.set_ylim(-5, 5)
    a.set_aspect("equal")
plt.tight_layout()
plt.savefig(CIKTI / "0013_ornekler.png", dpi=130)
plt.close()

sg_cizim = np.logspace(-3, 2, 300)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogx(sg_cizim, SIGMA_VERI ** 2 / (sg_cizim ** 2 + SIGMA_VERI ** 2), label="c_skip")
ax[0].semilogx(sg_cizim, sg_cizim * SIGMA_VERI / np.sqrt(sg_cizim ** 2 + SIGMA_VERI ** 2), label="c_out")
ax[0].semilogx(sg_cizim, 1 / np.sqrt(sg_cizim ** 2 + SIGMA_VERI ** 2), label="c_in")
ax[0].set_ylim(0, 2.2)
ax[0].legend()
ax[0].set_xlabel("sigma")
ax[0].grid(alpha=0.3)
ln = np.log(sg_cizim)
ax[1].semilogx(sg_cizim, np.exp(-0.5 * ((ln + 1.2) / 1.2) ** 2) / (sg_cizim * 1.2 * math.sqrt(2 * math.pi)), label="p_train (log-normal)")
ax[1].set_xlabel("sigma")
ax[1].legend()
ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(CIKTI / "0013_onkosul.png", dpi=130)
plt.close()

sonuc["taban"] = taban
sonuc["yerel"] = {k: v for k, v in yerel.items()}
sonuc["genel"] = {"N": Ns, **genel}
sonuc["rho"] = {"liste": rho_liste, **{str(k): v for k, v in rho_sonuc.items()}}
sonuc["churn"] = {str(k): v for k, v in churn_sonuc.items()}
sonuc["karras6"] = [float(v) for v in karras(6)]
sonuc["kayip_ideal"] = kayip_ideal
sonuc["sigma_veri"] = SIGMA_VERI
(CIKTI / "0013_sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False), encoding="utf-8")
print("yazıldı: 0013_nfe_hata.png, 0013_mertebe.png, 0013_ornekler.png, 0013_onkosul.png, 0013_sonuc.json")
print(f"toplam süre: {time.time() - T0:.1f} sn")
