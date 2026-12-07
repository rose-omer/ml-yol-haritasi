# --------------------------------------------------- şekil 1: im2col bellek oranı
ks = np.arange(1, 10)
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=130)
for s_, renk in ((1, "tab:blue"), (2, "tab:orange")):
    olc = []
    for kk in ks:
        pp = kk // 2
        cols, Ho, Wo = im2col(x8[:1, :4], kk, s_, pp, 1)
        olc.append(cols.nbytes / x8[:1, :4].nbytes)
    ax.plot(ks, olc, "o", color=renk, label=f"ölçülen, s={s_}")
    ax.plot(ks, ks ** 2 / s_ ** 2, "--", color=renk, lw=1, label=f"$k^2/s^2$, s={s_}")
ax.set_xlabel("çekirdek boyu k (dolgu p = k//2, H = 56)")
ax.set_ylabel("sütun matrisi / girdi (bayt oranı)")
ax.set_title("im2col bellek maliyeti")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0001_im2col_bellek.png")
plt.close(fig)

# --------------------------------------------------- şekil 2: dolgu kiplerinin kenar etkisi
yy, xx = np.mgrid[0:32, 0:32]
goruntu = (0.5 + 0.5 * np.sin(xx / 5.0) * np.cos(yy / 7.0) + 0.3)[None, None]   # pürüzsüz, kenarda sıfır olmayan
kutu = np.ones((1, 1, 7, 7)) / 49.0                                             # 7x7 ortalama süzgeci
fig, eksen = plt.subplots(1, 5, figsize=(10, 2.4), dpi=130)
eksen[0].imshow(goruntu[0, 0], cmap="gray", vmin=0, vmax=1.3)
eksen[0].set_title("girdi 32x32", fontsize=9)
for a, kip in zip(eksen[1:], ("zeros", "reflect", "replicate", "circular")):
    yk = conv2d_im2col(goruntu, kutu, np.zeros(1), 1, 3, 1, kip)[0, 0]
    a.imshow(yk, cmap="gray", vmin=0, vmax=1.3)
    a.set_title(f"{kip}", fontsize=9)
for a in eksen:
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("7x7 ortalama süzgeci, p=3: dolgu kipine göre kenar", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0001_dolgu_kipleri.png")
plt.close(fig)
print("\nPNG yazıldı: cikti/0001_im2col_bellek.png, cikti/0001_dolgu_kipleri.png")
