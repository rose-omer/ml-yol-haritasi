def etiket_logp(lp, s):
    """log p(s | y) = -CTC kayıp (torch)."""
    hedef = torch.tensor([[A2I[c] for c in s]])
    return -F.ctc_loss(torch.tensor(lp).unsqueeze(1), hedef, torch.tensor([lp.shape[0]]),
                       torch.tensor([len(s)]), blank=0, reduction="sum", zero_infinity=False).item()

def oy_olasilik(lp, kareler):
    """Aday dizgiler: karelerin açgözlü okumaları; skor: sum_f log p(aday | kare f) (CTC ileri)."""
    oku = ["".join(ALFABE[i] for i in acgozlu(lp[f])) for f in kareler]
    aday = list(dict.fromkeys(oku))
    skor = [sum(etiket_logp(lp[f], a) if a else -1e9 for f in kareler) for a in aday]
    return aday[int(np.argmax(skor))]

def oy_cogunluk(lp, kareler):
    oku = ["".join(ALFABE[i] for i in acgozlu(lp[f])) for f in kareler]
    sayac = {}
    for o in oku:
        sayac[o] = sayac.get(o, 0) + 1
    return max(sayac.items(), key=lambda kv: (kv[1], -oku.index(kv[0])))[0]
