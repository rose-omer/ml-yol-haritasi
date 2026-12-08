def degerlendir(e, y, K=(1, 2, 4, 8)):
    """Sorgu = galeri = test kümesi; sorgunun kendisi galeriden çıkarılır.
    Recall@K: ilk K komşuda en az bir aynı sınıf. mAP@R: R = sorgunun galerideki aynı sınıf sayısı,
    AP = (1/R) sum_{i<=R} P(i) rel(i). Doğrulama: bütün i<j çiftlerinin kosinüsü; AUC ve TAR@FAR."""
    n = len(y)
    S = e @ e.T
    Sk = S.clone(); Sk.fill_diagonal_(float("-inf"))
    R = int((y == y[0]).sum()) - 1
    idx = Sk.topk(max(max(K), R), dim=1).indices
    rel = (y[idx] == y[:, None])
    sonuc = {f"R@{k}": rel[:, :k].any(1).float().mean().item() * 100 for k in K}
    P = rel[:, :R].float().cumsum(1) / torch.arange(1, R + 1, device=e.device)
    sonuc["mAP@R"] = ((P * rel[:, :R].float()).sum(1) / R).mean().item() * 100
    ust = torch.triu(torch.ones(n, n, dtype=torch.bool, device=e.device), 1)
    sim, ayni = S[ust], (y[:, None] == y[None, :])[ust]
    sira = torch.empty(len(sim), dtype=torch.long, device=e.device)
    sira[sim.argsort()] = torch.arange(1, len(sim) + 1, device=e.device)
    npoz = int(ayni.sum()); nneg = len(sim) - npoz
    sonuc["AUC"] = ((sira[ayni].sum().item() - npoz * (npoz + 1) / 2) / (npoz * nneg)) * 100
    negs = sim[~ayni]
    esik = negs.kthvalue(int(len(negs) * (1 - 1e-3))).values
    sonuc["TAR@FAR=0.1%"] = (sim[ayni] > esik).float().mean().item() * 100
    sonuc["poz_cos"] = sim[ayni].mean().item()
    sonuc["neg_cos"] = negs.mean().item()
    sonuc["tum_cos"] = sim.mean().item()
    return sonuc
