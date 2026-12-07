# ============================================================ 9. şekiller
baslik("9. Şekiller")
# ornekler: satırlar (S, eta) ; sütun: aynı 10 x_T
satirlar, etiket = [], []
for S in (10, 20, 50):
    for kip, ad in KIPLER[:3]:
        satirlar.append(d9.izgara(cikti0[(kip, S)][:10], 1)); etiket.append(f"S={S}, {ad}")
satirlar.append(d9.izgara(x_ddim1000[:10], 1)); etiket.append("S=1000, eta=0")
big = np.concatenate(satirlar, axis=0)
fig, ax = plt.subplots(figsize=(6.2, 7.2))
ax.imshow(big, cmap="gray", vmin=0, vmax=1)
ax.set_yticks([14 + 28 * i for i in range(len(etiket))]); ax.set_yticklabels(etiket, fontsize=8)
ax.set_xticks([]); ax.set_title("Aynı 10 başlangıç gürültüsü x_T, farklı (S, eta)", fontsize=10)
fig.tight_layout(); fig.savefig(CIKTI / "0012_ornekler.png", dpi=130); plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4))
for (kip, ad), r in zip(KIPLER, ("C0", "C2", "C3", "C1")):
    mu = [np.mean(fid_t[(kip, S)]) for S in SAYILAR]; sd = [np.std(fid_t[(kip, S)], ddof=1) for S in SAYILAR]
    a1.errorbar(SAYILAR, mu, yerr=sd, marker="o", color=r, label=ad, capsize=3)
a1.axhline(fid_ddpm1000, color="k", ls="--", lw=1, label=f"DDPM S=1000 ({fid_ddpm1000:.1f})")
a1.axhline(float(np.mean(taban)), color="gray", ls=":", lw=1, label=f"gerçek veri tabanı ({np.mean(taban):.1f})")
a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlabel("örnekleme adımı S (ağ çağrısı)"); a1.set_ylabel("FID (1000 örnek)")
a1.set_title("FID ve adım sayısı (3 tohum, ±1 std)"); a1.legend(fontsize=8)
Sk = sorted(rec)  # S = 1000: 200 görüntü
a2.plot(Sk, [rec[S] for S in Sk], "o-", color="C0")
a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlabel("S (kodlama ve çözme adımı)"); a2.set_ylabel("piksel başına MSE ([0,1] ölçeği)")
a2.set_title("DDIM tersine çevirme: geri kurma hatası")
fig.tight_layout(); fig.savefig(CIKTI / "0012_fid_geri_kurma.png", dpi=130); plt.close(fig)

satirlar = []
for j in (0, 1):
    satirlar.append(d9.izgara(ara[j][0], 1)); satirlar.append(d9.izgara(ara[j][1], 1))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.imshow(np.concatenate(satirlar, axis=0), cmap="gray", vmin=0, vmax=1)
ax.set_yticks([14 + 28 * i for i in range(4)]); ax.set_yticklabels(["doğrusal 1", "küresel 1", "doğrusal 2", "küresel 2"], fontsize=8)
ax.set_xticks([14 + 28 * i for i in range(9)]); ax.set_xticklabels([f"{l:.3g}".replace(".", ",") for l in lams], fontsize=8)
ax.set_xlabel("λ"); ax.set_title("x_T ara değerlemesi, DDIM S=50", fontsize=10)
fig.tight_layout(); fig.savefig(CIKTI / "0012_interpolasyon.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(10, 2.6))
ax[0].imshow(d9.izgara(x_gercek[:8], 1), cmap="gray", vmin=0, vmax=1); ax[0].set_title("gerçek", fontsize=9)
ax[1].imshow(d9.izgara(z50[:8], 1), cmap="gray"); ax[1].set_title("kodlanan x_T (S=50)", fontsize=9)
ax[2].imshow(d9.izgara(yk50[:8], 1), cmap="gray", vmin=0, vmax=1); ax[2].set_title("yeniden kurulan", fontsize=9)
for a in ax:
    a.axis("off")
fig.tight_layout(); fig.savefig(CIKTI / "0012_kodlama.png", dpi=130); plt.close(fig)
print("şekiller: 0012_ornekler.png, 0012_fid_geri_kurma.png, 0012_interpolasyon.png, 0012_kodlama.png")
print(f"tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**30:.2f} GB" if cihaz == "cuda" else "")
print(f"toplam süre: {time.time() - T0:.1f} sn")
