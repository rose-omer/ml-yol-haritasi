def kos(poz, tohum, tok, egitim, dogr, sessiz=True):
    """Bir eğitim koşusu: aynı ayar, aynı token bütçesi. Döndürür: en iyi kontrol noktası yüklü model ve kayıtlar."""
    torch.manual_seed(tohum)
    model = GPT17(**CFG, poz=poz, dropout=DROPOUT).to(AYGIT)
    gen = torch.Generator().manual_seed(tohum)
    kayit, en_iyi, durum, gecen, jeton = g.egit(model, tok, egitim, dogr, AYAR, gen, sessiz)
    model.load_state_dict(durum)
    model.eval()
    with open(CIKTI / "0017_kayit.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(poz=poz, tohum=tohum, en_iyi=en_iyi, gecen=round(gecen, 1), egri=kayit)) + "\n")
    return model, kayit, en_iyi, durum, gecen, jeton
