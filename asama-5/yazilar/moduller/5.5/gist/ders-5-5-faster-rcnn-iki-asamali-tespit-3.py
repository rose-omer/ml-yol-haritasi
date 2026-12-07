def esle(iou, yuksek, dusuk, dusuk_kalite):
    """iou: (G, A). Çıkış (A,): eşleşen gerçek kutu indisi; -1 negatif, -2 yok sayılan.
    dusuk_kalite: her gerçek kutunun en yüksek IoU'lu çapa(lar)ı eşiğe bakmadan pozitif."""
    en_iyi, idx = iou.max(dim=0)
    sonuc = idx.clone()
    sonuc[en_iyi < dusuk] = -1
    sonuc[(en_iyi >= dusuk) & (en_iyi < yuksek)] = -2
    if dusuk_kalite:
        gt_en_iyi = iou.max(dim=1).values                   # her gerçek kutunun en iyi IoU'su
        _, capa_idx = torch.where(iou == gt_en_iyi[:, None])  # eşitlikleri de al
        sonuc[capa_idx] = idx[capa_idx]
    return sonuc

def ornekle(etiket, toplam, poz_oran):
    """etiket: >=1 pozitif, 0 negatif, <0 yok. torchvision ile aynı rastgele çağrı sırası."""
    poz = torch.where(etiket >= 1)[0]
    neg = torch.where(etiket == 0)[0]
    n_poz = min(poz.numel(), int(toplam * poz_oran))
    n_neg = min(neg.numel(), toplam - n_poz)
    p = poz[torch.randperm(poz.numel(), device=poz.device)[:n_poz]]
    n = neg[torch.randperm(neg.numel(), device=neg.device)[:n_neg]]
    return p, n
