    @torch.no_grad()
    def evet_puani(self, ciftler, batch=16):
        """Sıfır atışlı yeniden sıralayıcı: logit(Evet) - logit(Hayır) (Ders 0025, Bölüm 6)."""
        puan = []
        for i in range(0, len(ciftler), batch):
            mesajlar = [[{"role": "system", "content": "Belgenin soruyu cevaplayıp cevaplamadığına karar ver. "
                                                       "Yalnız Evet ya da Hayır yaz."},
                         {"role": "user", "content": f"Soru: {s}\n\nBelge: {d}\n\n"
                                                     "Bu belge sorunun cevabını içeriyor mu?"}]
                        for s, d in ciftler[i:i + batch]]
            girdi = self.tok(self.sablon(mesajlar), return_tensors="pt", padding=True).to(CIHAZ)
            logit = self.model(**girdi, logits_to_keep=1).logits[:, -1].float()
            puan += (logit[:, self.evet] - logit[:, self.hayir]).tolist()
        return puan


def yeniden_sirala(dz, yerel, soru, sira, m=M_ADAY):
    p = yerel.evet_puani([(soru, dz.metinler[i]) for i in sira[:m]])
    return [i for _, i in sorted(zip(p, sira[:m]), key=lambda x: -x[0])] + sira[m:]

def rag_mesaji(dz, soru, idler):
    return [{"role": "system", "content": SISTEM_RAG},
            {"role": "user", "content": f"Belgeler:\n{dz.baglam(idler)}\n\nSoru: {soru}"}]


def kaynak_kontrol(idler, cevap, kume):
    """Cevaptaki [n] göstergeleri ilgili bir parçayı işaret ediyor mu? (ilk 5 parça içinde)"""
    atif = [int(x) for x in re.findall(r"\[(\d+)\]", cevap) if 1 <= int(x) <= len(idler)]
    return bool(atif) and any(idler[x - 1] in kume for x in atif)
