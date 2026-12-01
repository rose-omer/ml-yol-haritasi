"""Ders 0002 — BPE tokenizasyonu sıfırdan.

Saf Python bayt düzeyi BPE: eğitim, encode, decode, özel token.
İçe aktarılabilir (Ders 0008 bu dosyayı kullanır):
    from importlib import import_module
    bpe = import_module("0002_bpe")          # kod/ klasörü sys.path'te olmalı
    tok = bpe.BaytBPE(); tok.egit(metin, 1024); ids = tok.encode(metin)
Doğrudan çalıştırınca dersin bütün doğrulamalarını yapar.
"""
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import regex as re  # \p{L} gibi Unicode sınıfları için 'regex' paketi gerekir

# GPT-2'nin ön bölme deseni (GPT-2 encoder.py; tiktoken 'gpt2' ile aynı bölmeyi verir).
GPT2_DESENI = (r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
SONSUZ = float("inf")


def ikili_say(ids, sayac, agirlik=1):
    """Ardışık her (ids[i], ids[i+1]) ikilisinin sayısına 'agirlik' ekler."""
    for cift in zip(ids, ids[1:]):
        sayac[cift] = sayac.get(cift, 0) + agirlik
    return sayac


def birlestir(ids, cift, yeni):
    """ids içinde 'cift' ikilisini soldan sağa, çakışmadan 'yeni' ile değiştirir."""
    cikti, i, n = [], 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == cift[0] and ids[i + 1] == cift[1]:
            cikti.append(yeni)
            i += 2
        else:
            cikti.append(ids[i])
            i += 1
    return cikti


class BaytBPE:
    """Bayt düzeyi BPE tokenizer'ı.

    sozluk:      id -> bayt dizisi
    birlesmeler: (sol_id, sag_id) -> yeni_id ; yeni_id aynı zamanda rütbedir
                 (küçük id = eğitimde önce öğrenilmiş birleşme)
    bayt_id:     ham bayt (0..255) -> temel token id'si (kendi eğitimimizde birim)
    ozel:        özel token metni -> id
    """

    def __init__(self, desen=GPT2_DESENI):
        self.desen = desen
        self.derli = re.compile(desen) if desen else None
        self.bayt_id = list(range(256))
        self.sozluk = {i: bytes([i]) for i in range(256)}
        self.birlesmeler = {}
        self.ozel = {}
        self._onbellek = {}

    # ---------- ön bölme ----------
    def on_bol(self, metin):
        """Metni parçalara böler; desen yoksa bütün metin tek parçadır."""
        return self.derli.findall(metin) if self.derli else [metin]

    # ---------- eğitim ----------
    def egit(self, metin, sozluk_boyutu, kayit=None):
        """sozluk_boyutu - 256 birleşme öğrenir. kayit verilirse (ikili, sayı) ekler."""
        parca_sayisi = Counter(self.on_bol(metin))            # aynı parça bir kez tutulur
        kelimeler = [list(p.encode("utf-8")) for p in parca_sayisi]
        frekans = list(parca_sayisi.values())
        for k in range(sozluk_boyutu - 256):
            sayac = {}
            for ids, f in zip(kelimeler, frekans):
                ikili_say(ids, sayac, f)                       # her parça frekansıyla sayılır
            if not sayac:
                break                                           # birleştirilecek ikili kalmadı
            # en sık ikili; eşitlikte küçük (sol, sağ) id çifti seçilir (belirlenimci)
            cift = min(sayac, key=lambda c: (-sayac[c], c))
            yeni = 256 + k
            kelimeler = [birlestir(ids, cift, yeni) if len(ids) > 1 else ids
                         for ids in kelimeler]
            self.birlesmeler[cift] = yeni
            self.sozluk[yeni] = self.sozluk[cift[0]] + self.sozluk[cift[1]]
            if kayit is not None:
                kayit.append((cift, sayac[cift]))
        self._onbellek = {}
        return self

    # ---------- özel token ----------
    def ozel_ekle(self, ad, id_=None):
        """Özel token'ı sözlüğün sonuna (ya da verilen id'ye) ekler."""
        if id_ is None:
            id_ = max(list(self.sozluk) + list(self.ozel.values())) + 1
        self.ozel[ad] = id_
        return id_

    # ---------- encode ----------
    def _parca_kodla(self, parca):
        if parca in self._onbellek:
            return self._onbellek[parca]
        ids = [self.bayt_id[b] for b in parca.encode("utf-8")]
        while len(ids) >= 2:
            # parçada bulunan ikililer arasında rütbesi en küçük olanı seç
            cift = min(set(zip(ids, ids[1:])),
                       key=lambda c: self.birlesmeler.get(c, SONSUZ))
            if cift not in self.birlesmeler:
                break                                           # uygulanacak kural kalmadı
            ids = birlestir(ids, cift, self.birlesmeler[cift])
        self._onbellek[parca] = ids
        return ids

    def sirali_kodla(self, metin):
        """Sennrich'in test anı tarifi: her kuralı öğrenme sırasıyla bütün diziye uygula."""
        cikti = []
        for parca in self.on_bol(metin):
            ids = [self.bayt_id[b] for b in parca.encode("utf-8")]
            for cift, yeni in sorted(self.birlesmeler.items(), key=lambda x: x[1]):
                ids = birlestir(ids, cift, yeni)
            cikti.extend(ids)
        return cikti

    def encode(self, metin, izinli_ozel="hepsi"):
        """Metni id listesine çevirir. izinli_ozel: 'hepsi' ya da 'hicbiri'."""
        if izinli_ozel == "hepsi" and self.ozel:
            bolucu = "(" + "|".join(re.escape(o) for o in self.ozel) + ")"
            bolumler = re.split(bolucu, metin)                  # özel token'lar ayrı öğe olur
        else:
            bolumler = [metin]
        cikti = []
        for bolum in bolumler:
            if bolum in self.ozel and izinli_ozel == "hepsi":
                cikti.append(self.ozel[bolum])
                continue
            for parca in self.on_bol(bolum):
                cikti.extend(self._parca_kodla(parca))
        return cikti

    # ---------- decode ----------
    def decode_bayt(self, ids):
        ters_ozel = {v: k.encode("utf-8") for k, v in self.ozel.items()}
        return b"".join(ters_ozel[i] if i in ters_ozel else self.sozluk[i] for i in ids)

    def decode(self, ids, hatalar="replace"):
        """Bayt dizisini UTF-8 olarak çözer; geçersiz dizide U+FFFD koyar."""
        return self.decode_bayt(ids).decode("utf-8", errors=hatalar)

    # ---------- yardımcılar ----------
    def kesik(self, k):
        """Yalnız ilk k birleşmeyi tutan kopya (sözlük boyutu 256 + k)."""
        yeni = BaytBPE(self.desen)
        yeni.bayt_id = list(self.bayt_id)
        sirali = sorted(self.birlesmeler.items(), key=lambda x: x[1])[:k]
        yeni.birlesmeler = dict(sirali)
        yeni.sozluk = {i: self.sozluk[i] for i in self.bayt_id}
        for (a, b), y in sirali:
            yeni.sozluk[y] = self.sozluk[y]
        return yeni

    def boyut(self):
        return len(self.sozluk) + len(self.ozel)

    def kaydet(self, yol):
        veri = {"desen": self.desen, "bayt_id": self.bayt_id, "ozel": self.ozel,
                "birlesmeler": [[a, b, y] for (a, b), y in
                                sorted(self.birlesmeler.items(), key=lambda x: x[1])]}
        Path(yol).write_text(json.dumps(veri), encoding="utf-8")

    @classmethod
    def yukle(cls, yol):
        veri = json.loads(Path(yol).read_text(encoding="utf-8"))
        tok = cls(veri["desen"])
        tok.bayt_id = veri["bayt_id"]
        tok.sozluk = {tok.bayt_id[b]: bytes([b]) for b in range(256)}
        for a, b, y in veri["birlesmeler"]:
            tok.birlesmeler[(a, b)] = y
            tok.sozluk[y] = tok.sozluk[a] + tok.sozluk[b]
        tok.ozel = veri["ozel"]
        return tok

    @classmethod
    def tiktokenden(cls, enc, desen=GPT2_DESENI):
        """tiktoken kodlayıcısının rütbe tablosundan birleşme kurallarını geri kurar."""
        rutbe = enc._mergeable_ranks                            # bayt dizisi -> rütbe (= id)
        tok = cls(desen)
        tok.bayt_id = [rutbe[bytes([b])] for b in range(256)]  # GPT-2'de temel id'ler karışık
        tok.sozluk = {r: t for t, r in rutbe.items()}
        for t, r in sorted(rutbe.items(), key=lambda x: x[1]):
            if len(t) == 1:
                continue
            sol, sag = _iki_parcaya_ayir(rutbe, t, r)
            tok.birlesmeler[(rutbe[sol], rutbe[sag])] = r
        tok.ozel = dict(enc._special_tokens)
        return tok


def _iki_parcaya_ayir(rutbe, token, r):
    """token'ı yalnız rütbesi r'den küçük birleşmelerle kur; son adımda iki parça kalır."""
    parcalar = [bytes([b]) for b in token]
    while True:
        en_iyi, yer = None, None
        for i in range(len(parcalar) - 1):
            k = rutbe.get(parcalar[i] + parcalar[i + 1])
            if k is not None and k < r and (en_iyi is None or k < en_iyi):
                en_iyi, yer = k, i
        if en_iyi is None:
            break
        parcalar[yer:yer + 2] = [parcalar[yer] + parcalar[yer + 1]]
    assert len(parcalar) == 2, (token, parcalar)
    return parcalar


# ======================================================================
# Ders betiği
# ======================================================================
KOK = Path(__file__).resolve().parent.parent           # asama-7/
CIKTI = KOK / "kod" / "cikti"
VERI = KOK / "veri" / "tinyshakespeare.txt"

TR_METIN = (
    "Sabah erkenden kalktık ve köyün yukarısındaki tepeye doğru yürümeye başladık. "
    "Yol boyunca çocuklar bize el salladı, köpekler havladı. "
    "Öğretmenimiz, bilgisayarların metni sayılara çevirmeden anlayamadığını anlattı. "
    "Her kelime önce küçük parçalara bölünüyor, sonra her parçaya bir numara veriliyor. "
    "Türkçede ekler kelimenin sonuna art arda eklenir; bu yüzden tek bir kelime uzun bir "
    "cümlenin anlamını taşıyabilir. "
    "Örneğin tek bir kelime, İngilizcede dört beş kelimelik bir ifadeye karşılık gelebilir. "
    "İngilizce için eğitilmiş bir sözlük böyle kelimeleri çok sayıda küçük parçaya ayırır. "
    "Parça sayısı arttıkça modelin işlemesi gereken dizi uzar ve hesap maliyeti büyür. "
    "Akşamüstü tepeden indiğimizde gökyüzü turuncuya dönmüştü. "
    "Annem sıcak çorbayı masaya koydu ve hepimiz sessizce yemeğimizi yedik."
)
EN_METIN = (
    "We got up early in the morning and started walking toward the hill above the village. "
    "Along the way, children waved at us and dogs barked. "
    "Our teacher explained that computers cannot understand text without turning it into numbers. "
    "Each word is first split into small pieces, and then every piece is given a number. "
    "In Turkish, suffixes are added one after another to the end of a word; so a single word "
    "can carry the meaning of a long sentence. "
    "For example, one word can match a phrase of four or five words in English. "
    "A vocabulary trained for English splits such words into many small pieces. "
    "As the number of pieces grows, the sequence the model must process gets longer and the "
    "cost of computation increases. "
    "When we came down from the hill in the late afternoon, the sky had turned orange. "
    "My mother put the hot soup on the table and we all ate our meal in silence."
)


def utf8_elle(kod):
    """Bir kod noktasını UTF-8 tablosuyla (SLP3 Şekil 2.5) baytlara çevirir."""
    if kod < 0x80:
        return bytes([kod])
    if kod < 0x800:
        return bytes([0xC0 | (kod >> 6), 0x80 | (kod & 0x3F)])
    if kod < 0x10000:
        return bytes([0xE0 | (kod >> 12), 0x80 | ((kod >> 6) & 0x3F), 0x80 | (kod & 0x3F)])
    return bytes([0xF0 | (kod >> 18), 0x80 | ((kod >> 12) & 0x3F),
                  0x80 | ((kod >> 6) & 0x3F), 0x80 | (kod & 0x3F)])


def goster(tok, ids):
    """Token'ları okunur biçimde yazar: her token'ın baytları, UTF-8 çözülebiliyorsa metin."""
    parcalar = []
    for i in ids:
        b = tok.sozluk[i] if i in tok.sozluk else [k for k, v in tok.ozel.items() if v == i][0].encode()
        try:
            parcalar.append(repr(b.decode("utf-8")))
        except UnicodeDecodeError:
            parcalar.append(str(b))
    return "[" + ", ".join(parcalar) + "]"


def bolum1_elle_ornek():
    print("=== 1. Elle örnek ===")
    metin = "alan alan kalan kale"
    tok = BaytBPE()
    print("ön bölme:", tok.on_bol(metin))
    print("baytlar :", [list(p.encode()) for p in tok.on_bol(metin)])
    kayit = []
    tok.egit(metin, 256 + 4, kayit)
    for k, ((a, b), sayi) in enumerate(kayit):
        y = 256 + k
        print(f"birleşme {k + 1}: ({a},{b}) = {tok.sozluk[a]!r}+{tok.sozluk[b]!r} "
              f"-> {y} = {tok.sozluk[y]!r}, sayı {sayi}")
    for kelime in ["alan", "kalan", " kalan", " kale", " alanlar"]:
        ids = tok.encode(kelime)
        print(f"encode({kelime!r}) = {ids} {goster(tok, ids)}")
    # birleşme sırasının önemi: aynı kuralları ters sırayla uygula
    sirali = sorted(tok.birlesmeler.items(), key=lambda x: x[1])
    s = " kalan"
    ids = list(s.encode())
    for c, y in reversed(sirali):
        ids = birlestir(ids, c, y)
    print(f"doğru sıra {s!r}: {tok.encode(s)} {goster(tok, tok.encode(s))}")
    print(f"ters sıra  {s!r}: {ids} {goster(tok, ids)}")
    print("ikisi de aynı metne çözülür:", tok.decode(ids) == tok.decode(tok.encode(s)) == s)
    print("rütbe yolu = sıralı kural yolu:", tok.encode(metin) == tok.sirali_kodla(metin))
    print(f"eğitim metni: {len(metin.encode())} bayt -> {len(tok.encode(metin))} token")
    # WordPiece puanı c(xy) / (c(x) c(y)) ilk adımda (aynı bayt sembolleriyle)
    parcalar = [list(p.encode()) for p in tok.on_bol(metin)]
    tekil = Counter(b for p in parcalar for b in p)
    ikili = {}
    for p in parcalar:
        ikili_say(p, ikili)
    puan = {c: n / (tekil[c[0]] * tekil[c[1]]) for c, n in ikili.items()}
    for c in sorted(puan, key=lambda c: -puan[c]):
        print(f"  WordPiece {bytes(c)!r}: c(xy)={ikili[c]}, c(x)={tekil[c[0]]}, "
              f"c(y)={tekil[c[1]]}, puan={puan[c]:.4f}")
    # Unigram: Viterbi ile en olası bölümleme ve kaba kuvvet denetimi
    p_uni = {"a": 0.25, "l": 0.10, "n": 0.10, "al": 0.15, "an": 0.20, "la": 0.15, "alan": 0.05}
    en_iyi, yol = unigram_viterbi("alan", p_uni)
    print("Unigram Viterbi V[j]:", [round(v, 5) for v in en_iyi], "bölümleme:", yol)
    hepsi = sorted(((olas, b) for b, olas in tum_bolumlemeler("alan", p_uni)), reverse=True)
    for olas, b in hepsi:
        print(f"  {b}: {olas:.6f}")
    return tok


def unigram_viterbi(s, p):
    """V[j] = max_i V[i] * p(s[i:j]); en olası bölümlemeyi geri izleyerek verir."""
    V = [1.0] + [0.0] * len(s)
    geri = [0] * (len(s) + 1)
    for j in range(1, len(s) + 1):
        for i in range(j):
            t = s[i:j]
            if t in p and V[i] * p[t] > V[j]:
                V[j], geri[j] = V[i] * p[t], i
    yol, j = [], len(s)
    while j > 0:
        yol.append(s[geri[j]:j])
        j = geri[j]
    return V, yol[::-1]


def tum_bolumlemeler(s, p):
    """s'nin sözlükteki parçalarla bütün bölümlemeleri ve olasılıkları (kaba kuvvet)."""
    if not s:
        yield [], 1.0
        return
    for j in range(1, len(s) + 1):
        if s[:j] in p:
            for geri, olas in tum_bolumlemeler(s[j:], p):
                yield [s[:j]] + geri, p[s[:j]] * olas


def bolum2_utf8():
    print("\n=== 2. Unicode ve UTF-8 ===")
    for ch in ["a", "ş", "ğ", "€", "語", "🙂"]:
        kod = ord(ch)
        b = ch.encode("utf-8")
        print(f"{ch!r}: U+{kod:04X} = {kod:>6d} -> {len(b)} bayt {b.hex(' ').upper()}"
              f"  ikili {' '.join(f'{x:08b}' for x in b)}")
    # bütün skaler değerlerde tabloyu Python'un kodlayıcısıyla karşılaştır
    sayac, hata = Counter(), 0
    for kod in range(0x110000):
        if 0xD800 <= kod <= 0xDFFF:
            continue                                    # vekil (surrogate) aralığı kodlanmaz
        b = utf8_elle(kod)
        if b != chr(kod).encode("utf-8"):
            hata += 1
        sayac[len(b)] += 1
    print("bayt sayısına göre kod noktası:", dict(sorted(sayac.items())),
          "toplam", sum(sayac.values()))
    print("elle tablo ile str.encode farkı:", hata, "(eşik: 0)")
    tr = TR_METIN
    print(f"TR metin: {len(tr)} karakter, {len(tr.encode())} bayt; "
          f"EN metin: {len(EN_METIN)} karakter, {len(EN_METIN.encode())} bayt")


def bolum4_duzeyler(egitim, dogrulama, tok):
    print("\n=== 4. Karakter, kelime, alt kelime ===")
    kelime_deseni = re.compile(r"\w+|[^\w\s]")
    k_egit = set(egitim)
    k_oov = sum(1 for c in dogrulama if c not in k_egit)
    w_egit = kelime_deseni.findall(egitim)
    w_dog = kelime_deseni.findall(dogrulama)
    w_sozluk = Counter(w_egit)
    w_oov = sum(1 for w in w_dog if w not in w_sozluk)
    tek_sayili = sum(1 for w, c in w_sozluk.items() if c == 1)
    bpe_ids = tok.encode(dogrulama)
    # BPE'de bilinmeyen: çözüm metni geri vermiyorsa kayıp var demektir
    bpe_oov = 0 if tok.decode(bpe_ids) == dogrulama else float("nan")
    nb = len(dogrulama.encode())
    print(f"doğrulama: {len(dogrulama)} karakter, {nb} bayt")
    print(f"{'düzey':<12}{'sözlük':>8}{'dizi uz.':>10}{'bayt/birim':>12}{'bilinmeyen':>12}")
    print(f"{'karakter':<12}{len(k_egit):>8}{len(dogrulama):>10}{nb / len(dogrulama):>12.3f}"
          f"{k_oov:>12}")
    print(f"{'kelime':<12}{len(w_sozluk):>8}{len(w_dog):>10}{nb / len(w_dog):>12.3f}"
          f"{w_oov:>12}")
    print(f"{'BPE-1024':<12}{tok.boyut():>8}{len(bpe_ids):>10}{nb / len(bpe_ids):>12.3f}"
          f"{bpe_oov:>12}")
    print(f"kelime düzeyi: bilinmeyen oranı {w_oov / len(w_dog):.4f}; "
          f"eğitimde bir kez geçen kelime {tek_sayili} / {len(w_sozluk)}")
    bilinmeyen = [w for w in w_dog if w not in w_sozluk][:8]
    print("bilinmeyen kelime örnekleri:", bilinmeyen)
    for w in bilinmeyen[:3]:
        print(f"  BPE: {w!r} -> {goster(tok, tok.encode(' ' + w))}")


def bolum3_egitim(egitim):
    print("\n=== 3. Shakespeare üzerinde BPE eğitimi ===")
    t0 = time.perf_counter()
    kayit = []
    tok = BaytBPE().egit(egitim, 1024, kayit)
    print(f"1024 token'lık sözlük ({len(kayit)} birleşme): {time.perf_counter() - t0:.1f} s")
    for k in range(10):
        (a, b), sayi = kayit[k]
        print(f"  {k + 1:>2}. {tok.sozluk[a]!r} + {tok.sozluk[b]!r} -> {tok.sozluk[256 + k]!r}"
              f"  ({sayi})")
    son = [tok.sozluk[i] for i in range(1014, 1024)]
    print("son 10 token:", son)
    uzun = sorted(tok.sozluk.values(), key=len, reverse=True)[:6]
    print("en uzun token'lar:", uzun)
    return tok, kayit


def bolum5_gidis_donus(tok, dogrulama):
    print("\n=== 5. decode(encode(s)) == s ve geçersiz UTF-8 ===")
    rng = random.Random(0)
    ornekler = {"Shakespeare doğrulama": dogrulama, "TR metin": TR_METIN, "EN metin": EN_METIN,
                "karışık": "Çekoslovakyalılaştıramadıklarımızdanmışsınız 🙂 語 € 3.14\n\t  son"}
    for ad, s in ornekler.items():
        print(f"{ad:<24} {len(tok.encode(s)):>7} token, eşit: {tok.decode(tok.encode(s)) == s}")
    # rastgele Unicode dizgeleri: 1-4 baytlık bütün aralıklardan
    araliklar = [(0x20, 0x7E), (0x80, 0x7FF), (0x800, 0xD7FF), (0xE000, 0xFFFF),
                 (0x10000, 0x10FFFF)]
    dogru = 0
    for _ in range(2000):
        s = "".join(chr(rng.randint(*rng.choice(araliklar))) for _ in range(rng.randint(1, 30)))
        dogru += tok.decode(tok.encode(s)) == s
    print(f"rastgele 2000 dizge: {dogru}/2000 eşit (eşik: 2000)")
    s = "ş"
    ids = tok.encode(s)
    print(f"'ş' -> {ids} baytlar {tok.decode_bayt(ids).hex(' ').upper()}")
    yarim = [tok.bayt_id[0xC5]]
    print("yalnız ilk bayt [0xC5] çözülürse:", repr(tok.decode(yarim)))
    try:
        tok.decode(yarim, hatalar="strict")
    except UnicodeDecodeError as e:
        print("strict:", type(e).__name__, "-", e.reason)
    # geçersiz bayt içeren token'lar: tek başına UTF-8 olmayan sözlük girdileri
    gecersiz = tek_bayt = 0
    for i, b in tok.sozluk.items():
        try:
            b.decode("utf-8")
        except UnicodeDecodeError:
            gecersiz += 1
            tek_bayt += len(b) == 1
    print(f"tek başına geçerli UTF-8 olmayan token: {gecersiz} / {len(tok.sozluk)}"
          f" ({tek_bayt} tek bayt, {gecersiz - tek_bayt} çok baytlı)")


def bolum6_on_bolme(egitim):
    print("\n=== 6. Ön bölmenin etkisi (ilk 100 000 karakter, 300 birleşme) ===")
    alt = egitim[:100_000]
    sonuc = {}
    for ad, desen in [("ön bölmesiz", None), ("GPT-2 deseni", GPT2_DESENI)]:
        t0 = time.perf_counter()
        tok = BaytBPE(desen).egit(alt, 256 + 300)
        sure = time.perf_counter() - t0
        yeni = [tok.sozluk[i].decode("utf-8", "replace") for i in range(256, 556)]
        harf = re.compile(r"\p{L}")
        nokta = re.compile(r"[^\s\p{L}\p{N}]")
        karisik = [t for t in yeni if harf.search(t) and nokta.search(t)]
        ic_bosluk = [t for t in yeni if re.search(r"\S\s+\S", t)]
        sonuc[ad] = (karisik, ic_bosluk)
        print(f"{ad:<14} süre {sure:5.1f} s | harf+noktalama karışık token: {len(karisik):>3}"
              f" | kelime sınırını aşan token: {len(ic_bosluk):>3}")
        print("   örnek:", (karisik + ic_bosluk)[:8])
    return sonuc


def bolum9_ozel(tok):
    print("\n=== 9. Özel token ===")
    eot = tok.ozel_ekle("<|endoftext|>")
    s = "son.<|endoftext|>Yeni"
    print("eklenen id:", eot, "sözlük boyutu:", tok.boyut())
    a = tok.encode(s)
    b = tok.encode(s, izinli_ozel="hicbiri")
    print("özel izinli :", a, goster(tok, a))
    print("özel izinsiz:", len(b), "token", goster(tok, b))
    print("ikisi de geri döner:", tok.decode(a) == s, tok.decode(b) == s)


def bolum7_gpt2(enc, dogrulama_tam):
    print("\n=== 7. GPT-2 birleşme tablosu kendi kodlayıcımızda ===")
    t0 = time.perf_counter()
    g = BaytBPE.tiktokenden(enc)
    print(f"yüklendi: {len(g.birlesmeler)} birleşme + 256 bayt + {len(g.ozel)} özel = "
          f"{g.boyut()} ({time.perf_counter() - t0:.1f} s)")
    print("ilk 5 birleşme:", [g.sozluk[i] for i in range(256, 261)])
    print("temel id'ler birim değil: bayt 0x21 '!' ->", g.bayt_id[0x21], "; bayt 0x20 ' ' ->",
          g.bayt_id[0x20])
    # ön bölme: kendi desenimiz ile tiktoken deseni aynı parçaları vermeli
    tdesen = re.compile(enc._pat_str)
    metinler = {"Shakespeare (tamamı)": dogrulama_tam, "TR": TR_METIN, "EN": EN_METIN,
                "zor": "  çift  boşluk\n\n\nsatır\t\tsekme  \n son   ",
                "kısaltma": "I'm can't they're we'll it's DON'T 1,234,567.89 $5 #tag @ad"}
    for ad, s in metinler.items():
        esit_bolme = tdesen.findall(s) == g.on_bol(s)
        biz = g.encode(s)
        tik = enc.encode(s, allowed_special=set())
        print(f"{ad:<22} ön bölme eşit: {esit_bolme} | token {len(biz):>7} vs {len(tik):>7}"
              f" | id dizisi eşit: {biz == tik} | decode eşit: {g.decode(biz) == s}")
    rng = random.Random(1)
    sozcuk = ["the", " cat", "ş", "ğı", "🙂", "語", " ", "\n", "123", "'s", "!!", "Ş", "é"]
    esit = sum(g.encode(s) == enc.encode(s, allowed_special=set())
               for s in ("".join(rng.choice(sozcuk) for _ in range(rng.randint(1, 40)))
                         for _ in range(3000)))
    print(f"rastgele 3000 dizge: {esit}/3000 id dizisi eşit (eşik: 3000)")
    s = "a<|endoftext|>b"
    print("özel token:", g.encode(s), enc.encode(s, allowed_special={"<|endoftext|>"}))
    return g


def bolum8_sikistirma(egitim, dogrulama, kayit_tok, g, enc):
    print("\n=== 8. Sıkıştırma oranı (bayt/token) ===")
    noktalar = [0, 44, 128, 256, 512, 768]
    nb_e = len(egitim[:200_000].encode())
    nb_d = len(dogrulama.encode())
    egri = []
    for k in noktalar:
        t = kayit_tok.kesik(k)
        oe = nb_e / len(t.encode(egitim[:200_000]))
        od = nb_d / len(t.encode(dogrulama))
        egri.append((256 + k, oe, od))
        print(f"sözlük {256 + k:>5}: eğitim {oe:.3f}  doğrulama {od:.3f} bayt/token")
    print(f"GPT-2 (50257) Shakespeare doğrulama: {nb_d / len(enc.encode(dogrulama)):.3f} bayt/token")
    tablo = []
    print(f"{'metin':<4}{'tokenizer':<14}{'kelime':>7}{'bayt':>6}{'token':>7}"
          f"{'bayt/tok':>9}{'tok/kel':>8}")
    for ad, s in [("TR", TR_METIN), ("EN", EN_METIN)]:
        kel = len(s.split())
        for tad, f in [("GPT-2", lambda x: enc.encode(x)), ("BPE-1024 (Sh)", kayit_tok.encode)]:
            n = len(f(s))
            nb = len(s.encode())
            tablo.append((ad, tad, nb / n, n / kel))
            print(f"{ad:<4}{tad:<14}{kel:>7}{nb:>6}{n:>7}{nb / n:>9.3f}{n / kel:>8.3f}")
    L = 2.0
    print(f"bayt başına bit örneği: L = {L} nat/token, oran {nb_d / len(kayit_tok.encode(dogrulama)):.3f}"
          f" -> {L / (nb_d / len(kayit_tok.encode(dogrulama)) * math.log(2)):.4f} bit/bayt")
    print(f"GPT-2: TR token sayısı / EN token sayısı = "
          f"{len(enc.encode(TR_METIN)) / len(enc.encode(EN_METIN)):.3f}")
    print("Türkçe uzun kelime:", goster(g, g.encode(" Çekoslovakyalılaştıramadıklarımızdan")))
    print("İngilizce kelime:  ", goster(g, g.encode(" understanding")))
    # gömme tablosu
    for ad, v, d in [("BPE-1024, d=384", 1024, 384), ("GPT-2 küçük, d=768", 50257, 768),
                     ("GPT-2 en büyük, d=1600", 50257, 1600)]:
        print(f"gömme tablosu {ad}: {v} x {d} = {v * d:,} parametre "
              f"({v * d * 4 / 2**20:.1f} MiB float32)")
    return egri, tablo


def bolum10_hatalar(g):
    print("\n=== 10. Tokenizasyon kaynaklı hatalar (GPT-2 tablosu) ===")
    for s in ["2024", " 2024", "12345", "1234567", " 3.14159", "127+677=804"]:
        ids = g.encode(s)
        print(f"{s!r:<16} -> {len(ids)} token {goster(g, ids)}")
    for s in ["hello", " hello", "Hello", " Hello", " HELLO"]:
        print(f"{s!r:<10} -> {g.encode(s)} {goster(g, g.encode(s))}")
    for s, harf in [(" strawberry", "r"), (" Mississippi", "s"), (" kitaplarımızdan", "a")]:
        ids = g.encode(s)
        print(f"{s!r}: {goster(g, ids)}; metinde {harf!r} sayısı {s.count(harf)}; "
              f"model {len(ids)} token görür")
    print("sondaki boşluk:", goster(g, g.encode("Once upon a")),
          "vs", goster(g, g.encode("Once upon a ")))


def ciz(egri, tablo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=120)
    v = [e[0] for e in egri]
    ax.plot(v, [e[1] for e in egri], "o-", color="#2a6fdb", label="eğitim (ilk 200 000 karakter)")
    ax.plot(v, [e[2] for e in egri], "s--", color="#e07b00", label="doğrulama (son %10)")
    ax.set_xlabel("sözlük boyutu |V|")
    ax.set_ylabel("bayt / token")
    ax.set_title("Shakespeare üzerinde BPE: sözlük büyüdükçe sıkıştırma")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0002_sikistirma.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=120)
    etiket = ["GPT-2", "BPE-1024 (Sh)"]
    for j, (olcu, baslik) in enumerate([(2, "bayt / token (büyük iyi)"),
                                        (3, "token / kelime (küçük iyi)")]):
        x = range(len(etiket))
        tr = [r[olcu] for r in tablo if r[0] == "TR"]
        en = [r[olcu] for r in tablo if r[0] == "EN"]
        axs[j].bar([i - 0.2 for i in x], en, 0.4, color="#2a6fdb", label="İngilizce")
        axs[j].bar([i + 0.2 for i in x], tr, 0.4, color="#e07b00", label="Türkçe")
        for i in x:
            axs[j].text(i - 0.2, en[i], f"{en[i]:.2f}", ha="center", va="bottom", fontsize=8)
            axs[j].text(i + 0.2, tr[i], f"{tr[i]:.2f}", ha="center", va="bottom", fontsize=8)
        axs[j].set_xticks(list(x))
        axs[j].set_xticklabels(etiket)
        axs[j].set_title(baslik, fontsize=10)
        axs[j].grid(axis="y", alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle("Aynı içerik, iki dil: token verimi", fontsize=11)
    fig.tight_layout()
    fig.savefig(CIKTI / "0002_tr_en.png")
    plt.close(fig)
    print("\nPNG: 0002_sikistirma.png 0002_tr_en.png")


def main():
    import sys
    import tiktoken
    sys.stdout.reconfigure(encoding="utf-8")           # Windows konsolunda emoji ve CJK için
    t0 = time.perf_counter()
    CIKTI.mkdir(parents=True, exist_ok=True)
    print(f"tiktoken {tiktoken.__version__}, regex {re.__version__}")
    metin = VERI.read_text(encoding="utf-8")
    n = int(0.9 * len(metin))
    egitim, dogrulama = metin[:n], metin[n:]
    print(f"TinyShakespeare: {len(metin)} karakter; eğitim {len(egitim)}, doğrulama {len(dogrulama)}")
    bolum1_elle_ornek()
    bolum2_utf8()
    tok, _ = bolum3_egitim(egitim)
    bolum4_duzeyler(egitim, dogrulama, tok)
    bolum5_gidis_donus(tok, dogrulama)
    bolum6_on_bolme(egitim)
    enc = tiktoken.get_encoding("gpt2")
    g = bolum7_gpt2(enc, metin)
    egri, tablo = bolum8_sikistirma(egitim, dogrulama, tok, g, enc)
    bolum9_ozel(tok)
    bolum10_hatalar(g)
    ciz(egri, tablo)
    tok.kaydet(CIKTI / "0002_bpe_1024.json")
    print(f"kaydedildi: 0002_bpe_1024.json; yeniden yüklenen aynı id'leri verir: "
          f"{BaytBPE.yukle(CIKTI / '0002_bpe_1024.json').encode(dogrulama) == tok.encode(dogrulama)}")
    print(f"toplam süre: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
