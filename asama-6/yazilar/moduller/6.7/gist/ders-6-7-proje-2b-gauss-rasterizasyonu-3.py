def kayip_parca_geri(P, z, px, hedef, parca):
    """Bütün görüntünün L1 kaybı; her piksel parçası için ayrı ileri+geri (bellek = parça boyutu). Gradyanlar P'de birikir."""
    K = sirala(kisitla(P), z)
    n = px.shape[0] * 3
    toplam = 0.0
    parcalar = list(range(0, px.shape[0], parca))
    for j, i in enumerate(parcalar):
        C, _, _, _ = birlestir(alfa_hesapla(K, px[i:i + parca]), K["renk"])
        l = (C - hedef[i:i + parca]).abs().sum() / n
        l.backward(retain_graph=(j < len(parcalar) - 1))
        toplam += l.item()
        del l, C                                              # parça grafiği bir sonraki parçadan önce serbest kalsın
    return toplam
