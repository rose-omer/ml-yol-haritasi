NLER = [10, 25, 50, 100, 200]
SONUC = {}
sure_n = {}
for n in NLER:
    for s in range(3):
        idx = PERM[s][:n]
        M, ts_, ntam = banka_al(idx, 0.1, tohum_=s)
        sg, H, s_y, ms = skorla(M)
        r = olc(sg, H)
        r.update(banka=len(M), mib=len(M) * D * 4 / 2**20, secim=ts_, ms=ms)
        SONUC[(n, s)] = r
        if s == 0:
            SONUC[(n, "sg")] = sg.cpu().numpy(); SONUC[(n, "H")] = H.cpu()
        del M, H
    rr = [SONUC[(n, s)] for s in range(3)]
    ort = lambda k: float(np.mean([a[k] for a in rr]))
    print(f"n={n:3d} banka {rr[0]['banka']:6d} ({rr[0]['mib']:6.1f} MiB), seçim {ort('secim'):5.1f} s, skorlama {ort('ms'):5.2f} ms/görüntü | görüntü AUROC {ort('auc_i'):.4f} F1 {ort('f1_i'):.4f} (YA {ort('ya'):.1f}/14, KA {ort('ka'):.1f}/44) | piksel AUROC {ort('auc_p'):.4f} F1 {ort('f1_p'):.4f} (test-en-iyi {ort('f1_p_orak'):.4f})", flush=True)
