def gguf_yaz(yol, ust_veri, tensorlar, hiza=32):
    """GGUF v3: magic 'GGUF', surum u32, tensor sayisi u64, ust veri sayisi u64; ust veri; tensor bilgileri; hizalı veri.
    ust_veri: [(anahtar, tur_kodu, deger)]; tur 4 = UINT32, 6 = FLOAT32, 8 = STRING.
    tensorlar: [(ad, boyutlar (içten dışa: ne[0] en hızlı), tür_adı, bayt)]."""
    def dize(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    f = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensorlar)) + struct.pack("<Q", len(ust_veri) + 1))
    f += dize("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", hiza)
    for ad, tur, deger in ust_veri:
        f += dize(ad) + struct.pack("<I", tur)
        f += struct.pack("<I", deger) if tur == 4 else struct.pack("<f", deger) if tur == 6 else dize(deger)
    ofset, bilgi = 0, bytearray()
    for ad, boy, tur, bayt in tensorlar:
        bilgi += dize(ad) + struct.pack("<I", len(boy)) + b"".join(struct.pack("<Q", x) for x in boy)
        bilgi += struct.pack("<I", GGML_TUR[tur]) + struct.pack("<Q", ofset)
        ofset += (len(bayt) + hiza - 1) // hiza * hiza
    f += bilgi
    f += b"\0" * ((-len(f)) % hiza)
    for ad, boy, tur, bayt in tensorlar:
        f += bytes(bayt) + b"\0" * ((-len(bayt)) % hiza)
    Path(yol).write_bytes(bytes(f))
    return len(f)
