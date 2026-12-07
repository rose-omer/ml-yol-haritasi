def gruplar(m):
    """ResNet-18 (BasicBlock) bağımlılık grupları.
    Her grup: uretici = [(conv, bn)] (çıkış kanalı silinir), tuketici = [conv | linear] (giriş kanalı silinir)."""
    G = []
    asamalar = [m.layer1, m.layer2, m.layer3, m.layer4]
    for si, asama in enumerate(asamalar):
        for bi, blok in enumerate(asama):
            G.append(dict(ad=f"layer{si + 1}.{bi}.ic", tur="ic",
                          uretici=[(blok.conv1, blok.bn1)], tuketici=[blok.conv2]))
    for si, asama in enumerate(asamalar):
        if si == 0:
            uretici = [(m.conv1, m.bn1)]                     # gövde akışı = layer1 akışı (kısayol özdeş)
            tuketici = [asama[0].conv1]
        else:
            uretici = [(asama[0].downsample[0], asama[0].downsample[1])]
            tuketici = []
        uretici += [(b.conv2, b.bn2) for b in asama]
        tuketici += [asama[1].conv1]
        if si < 3:
            tuketici += [asamalar[si + 1][0].conv1, asamalar[si + 1][0].downsample[0]]
        else:
            tuketici += [m.fc]
        G.append(dict(ad=f"layer{si + 1}.akis", tur="akis", uretici=uretici, tuketici=tuketici))
    return G
