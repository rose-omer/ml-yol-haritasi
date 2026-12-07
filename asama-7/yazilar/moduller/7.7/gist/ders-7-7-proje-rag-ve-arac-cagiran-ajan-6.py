def ajan_kur(dz, yerel):
    """Ders 0026'nın MCP sunucusu ve ReAct döngüsü; 'ara' aracı karma aramadır (BM25 kök + e5, RRF, ilk 3)."""
    gozlem_id = {}

    def ara(girdi, k=3):
        ids = dz.karma(girdi, dz.sorgu_vektorleri([girdi])[0], 100)[:k]
        metin = "\n".join(f"[{n}] ({dz.parcalar[i]['ders']} — {dz.parcalar[i]['bolum']}): {dz.parcalar[i]['metin']}"
                          for n, i in enumerate(ids, 1)) if ids else "Sonuç yok."
        gozlem_id[metin] = ids
        return metin

    def hesapla(girdi):
        return r26.sayi_yaz(r26.guvenli_hesapla(girdi))

    sema = {"type": "object", "properties": {"girdi": {"type": "string"}}, "required": ["girdi"]}
    araclar = {"ara": {"aciklama": "Ders notlarında karma arama yapar; en ilgili 3 parçayı döndürür.", "sema": sema,
                       "islev": ara, "ek": {"readOnlyHint": True}},
               "hesapla": {"aciklama": "Aritmetik ifadeyi hesaplar.", "sema": sema, "islev": hesapla,
                           "ek": {"readOnlyHint": True}}}
    ist = r26.MCPIstemci(r26.MCPSunucu(araclar, {"ders://0027/ozet": "RAG ve ajan projesi"},
                                       {"soru_sor": "Ders notlarına göre cevapla: {soru}"}))
    ist.baslat()
    return r26.Ajan(yerel.tok, yerel.model, r26.IstemciAraclari(ist)), ist, gozlem_id
