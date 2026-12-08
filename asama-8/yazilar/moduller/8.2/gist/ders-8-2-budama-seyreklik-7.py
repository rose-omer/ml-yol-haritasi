def grup_maskele(grup, tut, beta_da=True):
    """Fiziksel silme yerine sıfırlama: filtre (ve istenirse BN gamma, beta) sıfır."""
    C = grup["uretici"][0][0].out_channels
    sil = torch.ones(C, dtype=torch.bool, device=CIHAZ)
    sil[tut] = False
    with torch.no_grad():
        for conv, bn in grup["uretici"]:
            conv.weight[sil] = 0
            if beta_da:
                bn.weight[sil] = 0
                bn.bias[sil] = 0
