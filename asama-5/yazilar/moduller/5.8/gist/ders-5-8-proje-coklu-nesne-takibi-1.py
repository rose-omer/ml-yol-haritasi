def cvat_xml_to_mot(xml_metin, etiket="person"):
    """CVAT 'video 1.1' XML'i (iz kipi: <track><box frame outside occluded keyframe xtl ytl xbr ybr>) ->
    MOT satırları (kare, id, x, y, w, h, conf, sınıf, görünürlük); kare 1 tabanlı.
    Anahtar kareler arası doğrusal ara değerleme; outside=1 kutusundan itibaren nesne yok sayılır."""
    kok = ET.fromstring(xml_metin)
    satir = []
    for tr in kok.iter("track"):
        if etiket and tr.get("label") != etiket:
            continue
        kimlik = int(tr.get("id")) + 1                                   # CVAT 0'dan, MOT 1'den başlar
        kutular = sorted(((int(b.get("frame")), int(b.get("outside")), int(b.get("occluded", "0")),
                           np.array([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])) for b in tr.iter("box")),
                         key=lambda b: b[0])
        for i, (f0, o0, oc0, b0) in enumerate(kutular):
            if o0:
                continue
            satir.append((f0 + 1, kimlik, *b0, oc0))
            if i + 1 < len(kutular):
                f1, _, _, b1 = kutular[i + 1]
                for f in range(f0 + 1, f1):
                    b = b0 + (b1 - b0) * (f - f0) / (f1 - f0)
                    satir.append((f + 1, kimlik, *b, oc0))
    a = np.array(sorted(satir, key=lambda r: (r[0], r[1])), float).reshape(-1, 7)
    return np.c_[a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4] - a[:, 2], a[:, 5] - a[:, 3], np.ones(len(a)), np.ones(len(a)),
                 1.0 - a[:, 6]]
