def sayisal_gradyan(f, girdiler, h=1e-6):
    """Merkezi sonlu fark: (f(θ+h) - f(θ-h)) / 2h, her eleman için."""
    sonuc = []
    for g in girdiler:
        gr = torch.zeros_like(g)
        duz = g.data.view(-1)
        for i in range(duz.numel()):
            eski = duz[i].item()
            duz[i] = eski + h
            fa = f().item()
            duz[i] = eski - h
            fe = f().item()
            duz[i] = eski
            gr.view(-1)[i] = (fa - fe) / (2 * h)
        sonuc.append(gr)
    return sonuc
