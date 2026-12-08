# ================================================================ şekiller
fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
paneller = [
    (nedensel_maske(8), "Nedensel (T=8)"),
    (Mbir[1, 0], "Nedensel + sağ dolgu (uzunluk 5)"),
    (Msol[1, 0], "Nedensel + sol dolgu (uzunluk 5)"),
    (Mb[0, 0], "Belge sınırı (3 + 2 + 3)"),
]
for a, (m, t) in zip(ax, paneller):
    a.imshow(m.int().numpy(), cmap="Blues", vmin=-0.3, vmax=1.2)
    a.set_title(t, fontsize=10)
    a.set_xlabel("anahtar j")
    a.set_ylabel("sorgu i")
    a.set_xticks(range(8))
    a.set_yticks(range(8))
bos = (~Msol[1, 0].any(-1)).nonzero().flatten()
for i in bos:
    ax[2].text(7.6, int(i), "NaN", color="crimson", fontsize=8, va="center")
fig.suptitle("Maske türleri (koyu = bakabilir, açık = -inf)", fontsize=11)
fig.tight_layout()
fig.savefig(CIKTI / "0004_maskeler.png", dpi=110)

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, (D, t) in zip(ax, [(D_n, "Nedensel maske"), (D_c, "Maskesiz (çift yönlü)")]):
    im = a.imshow(D.numpy(), cmap="viridis")
    a.set_title(t + r": $\|\partial y_t/\partial x_s\|_F$", fontsize=10)
    a.set_xlabel("girdi konumu s")
    a.set_ylabel("çıktı konumu t")
    fig.colorbar(im, ax=a, fraction=0.046)
fig.tight_layout()
fig.savefig(CIKTI / "0004_sizinti.png", dpi=110)
print("\nşekiller:", "cikti/0004_maskeler.png", "cikti/0004_sizinti.png")
print("sürümler: torch", torch.__version__)
