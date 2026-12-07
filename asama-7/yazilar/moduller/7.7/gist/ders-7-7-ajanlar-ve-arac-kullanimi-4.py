def ayristir(metin):
    """Model çıktısından ilk (düşünce, araç, girdi) üçlüsünü alır; biçim bozuksa araç None."""
    metin = metin.split("Gözlem:")[0]
    i = metin.find("Eylem:")
    if i < 0:
        return metin.strip(), None, None
    dus = metin[:i].replace("Düşünce:", "").strip().split("\n")[0]
    satir = metin[i:].split("\n")[0]
    m = EYLEM.match(satir)
    if not m:
        m2 = re.match(r"Eylem:\s*([A-Za-zçğıöşüÇĞİÖŞÜ_]+)\s*\[(.*)", satir)       # kapanış ] unutulmuş
        return (dus, m2.group(1), m2.group(2).strip()) if m2 else (dus, None, satir)
    return dus, m.group(1), m.group(2).strip()
