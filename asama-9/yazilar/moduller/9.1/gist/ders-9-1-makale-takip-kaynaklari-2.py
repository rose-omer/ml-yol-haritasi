"""Ders 0002: arXiv API ile makale takibi.

Ne yapar:
  1. Elle örnek: uydurma 5 kayıtlık bir Atom metnini ayrıştırır, anahtar kelime puanını,
     kesinliği ve duyarlılığı hesaplar (ağ yok).
  2. arXiv kimliğinden bağlantı üretir: özet, PDF, kaynak, belirli sürüm, HF, alphaXiv.
  3. Gerçek istek: cs.CV ya da cs.LG kategorisindeki en yeni 200 başvuruyu TEK istekle çeker
     (sonuç önbelleğe yazılır; --yenile verilmezse önbellek kullanılır).
  4. Çekilen kayıtları denetler, anahtar kelimeyle süzer, zaman bütçesini hesaplar.
  5. Süzülen kayıtları Markdown okuma listesine yazar; iki PNG çizer.

Çalıştırma (depo kökünden):
  asama-2/.venv/Scripts/python.exe asama-9/kod/0002_arxiv_takip.py            # önbellek varsa onu kullanır
  asama-2/.venv/Scripts/python.exe asama-9/kod/0002_arxiv_takip.py --yenile   # yeni istek atar
"""
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

CIKTI = Path(__file__).resolve().parent / "cikti"
API = "http://export.arxiv.org/api/query"          # kılavuzdaki temel adres
NS = {"a": "http://www.w3.org/2005/Atom",           # Atom ad alanları
      "arxiv": "http://arxiv.org/schemas/atom",
      "os": "http://a9.com/-/spec/opensearch/1.1/"}
BEKLEME_SN = 3.0                                    # kılavuz: istekler arasında 3 saniye
_son_istek = [-1e9]                                 # son isteğin zamanı (monotonic saniye)


# ---------------------------------------------------------------- ağ ve ayrıştırma
def api_cek(params):
    """arXiv API'ye tek GET isteği atar. Önceki istekten 3 saniye geçmeden göndermez."""
    gecen = time.monotonic() - _son_istek[0]
    if gecen < BEKLEME_SN:
        time.sleep(BEKLEME_SN - gecen)
    url = API + "?" + urllib.parse.urlencode(params)
    istek = urllib.request.Request(url, headers={"User-Agent": "ders-0002-arxiv-takip/1.0"})
    with urllib.request.urlopen(istek, timeout=60) as yanit:
        veri = yanit.read()
    _son_istek[0] = time.monotonic()
    return url, veri


def kimlik_ayir(abs_url):
    """'http://arxiv.org/abs/2201.03545v2' -> ('2201.03545', 2)."""
    m = re.search(r"abs/(.+?)(?:v(\d+))?$", abs_url)
    return m.group(1), int(m.group(2) or 1)


def atom_ayristir(veri):
    """Atom metnini (bytes ya da str) kayıt listesine çevirir."""
    kok = ET.fromstring(veri)
    toplam = int(kok.findtext("os:totalResults", namespaces=NS))
    sayfa = int(kok.findtext("os:itemsPerPage", namespaces=NS))
    kayitlar = []
    for e in kok.findall("a:entry", NS):
        abs_url = e.findtext("a:id", namespaces=NS).strip()
        if "api/errors" in abs_url:                         # API hatası da bir entry olarak döner
            raise RuntimeError("arXiv API hatası: " + e.findtext("a:summary", namespaces=NS))
        kimlik, surum = kimlik_ayir(abs_url)
        pdf = next((l.get("href") for l in e.findall("a:link", NS) if l.get("title") == "pdf"), None)
        kayitlar.append({
            "kimlik": kimlik,
            "surum": surum,
            "baslik": " ".join(e.findtext("a:title", namespaces=NS).split()),
            "ozet": " ".join(e.findtext("a:summary", namespaces=NS).split()),
            "yayin": e.findtext("a:published", namespaces=NS),     # v1'in gönderim zamanı
            "guncel": e.findtext("a:updated", namespaces=NS),      # bu sürümün gönderim zamanı
            "ana_kat": e.find("arxiv:primary_category", NS).get("term"),
            "katlar": [c.get("term") for c in e.findall("a:category", NS)],
            "yorum": " ".join((e.findtext("arxiv:comment", default="", namespaces=NS)).split()),
            "pdf": pdf,
            "yazar_sayisi": len(e.findall("a:author", NS)),
        })
    return toplam, sayfa, kayitlar


# ---------------------------------------------------------------- süzme ölçütleri
def belirtecler(metin):
    """Küçük harfe çevir, harf-rakam dizilerine böl: 'Multi-Object' -> ['multi', 'object']."""
    return re.findall(r"[a-z0-9]+", metin.lower())


def eslesen(metin, anahtarlar):
    """Metinde geçen anahtar kelimelerin kümesi. Çok kelimeli anahtar ardışık belirteç olarak aranır."""
    b = belirtecler(metin)
    bulunan = set()
    for k in anahtarlar:
        kb = belirtecler(k)
        n = len(kb)
        if any(b[i:i + n] == kb for i in range(len(b) - n + 1)):
            bulunan.add(k)
    return bulunan


def puan(kayit, anahtarlar, w_baslik=2, w_ozet=1):
    """s = w_baslik * |başlıkta eşleşen| + w_ozet * |özette eşleşen| (tür sayılır, tekrar sayılmaz)."""
    return (w_baslik * len(eslesen(kayit["baslik"], anahtarlar))
            + w_ozet * len(eslesen(kayit["ozet"], anahtarlar)))


def kod_var_mi(kayit):
    """Yorum ya da özette kod deposu bağlantısı var mı? (yalnız ilk süzgeç; kesin değil)"""
    return bool(re.search(r"github\.com|gitlab\.com", kayit["yorum"] + " " + kayit["ozet"], re.I))


def kesinlik_duyarlilik(secilen, ilgili):
    dp = len(secilen & ilgili)
    return dp / len(secilen), dp / len(ilgili), dp


def baglantilar(kimlik, surum=None):
    """arXiv kimliğinden okumada gereken bütün adresler."""
    s = f"v{surum}" if surum else ""
    return {
        "özet sayfası": f"https://arxiv.org/abs/{kimlik}{s}",
        "PDF": f"https://arxiv.org/pdf/{kimlik}{s}",
        "kaynak (TeX)": f"https://arxiv.org/src/{kimlik}{s}",
        "HF makale sayfası": f"https://huggingface.co/papers/{kimlik}",
        "alphaXiv": f"https://www.alphaxiv.org/abs/{kimlik}",
    }


# ---------------------------------------------------------------- 1. elle örnek
ORNEK_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
 <opensearch:totalResults>5</opensearch:totalResults>
 <opensearch:startIndex>0</opensearch:startIndex>
 <opensearch:itemsPerPage>5</opensearch:itemsPerPage>
 <entry><id>http://arxiv.org/abs/9901.00001v1</id>
  <published>2099-01-05T10:00:00Z</published><updated>2099-01-05T10:00:00Z</updated>
  <title>Real-Time Multi-Object Tracking with Motion Cues</title>
  <summary>We build a tracker for video streams that links detection boxes over time.</summary>
  <author><name>A</name></author><arxiv:comment>Code: https://github.com/ornek/a</arxiv:comment>
  <link title="pdf" href="http://arxiv.org/pdf/9901.00001v1" rel="related"/>
  <arxiv:primary_category term="cs.CV"/><category term="cs.CV"/></entry>
 <entry><id>http://arxiv.org/abs/9901.00002v2</id>
  <published>2099-01-04T10:00:00Z</published><updated>2099-01-09T10:00:00Z</updated>
  <title>Efficient Object Detection for Edge Devices</title>
  <summary>Detection accuracy stays high while latency drops on small boards.</summary>
  <author><name>B</name></author>
  <link title="pdf" href="http://arxiv.org/pdf/9901.00002v2" rel="related"/>
  <arxiv:primary_category term="cs.CV"/><category term="cs.CV"/><category term="cs.LG"/></entry>
 <entry><id>http://arxiv.org/abs/9901.00003v1</id>
  <published>2099-01-04T09:00:00Z</published><updated>2099-01-04T09:00:00Z</updated>
  <title>Scaling Laws for Language Model Pretraining</title>
  <summary>We fit power laws to loss as a function of compute and data.</summary>
  <author><name>C</name></author>
  <link title="pdf" href="http://arxiv.org/pdf/9901.00003v1" rel="related"/>
  <arxiv:primary_category term="cs.CL"/><category term="cs.CL"/><category term="cs.LG"/></entry>
 <entry><id>http://arxiv.org/abs/9901.00004v1</id>
  <published>2099-01-03T10:00:00Z</published><updated>2099-01-03T10:00:00Z</updated>
  <title>Video Diffusion Models for Long Clips</title>
  <summary>We generate video with a diffusion model that keeps scenes consistent.</summary>
  <author><name>D</name></author>
  <link title="pdf" href="http://arxiv.org/pdf/9901.00004v1" rel="related"/>
  <arxiv:primary_category term="cs.CV"/><category term="cs.CV"/></entry>
 <entry><id>http://arxiv.org/abs/9901.00005v1</id>
  <published>2099-01-02T10:00:00Z</published><updated>2099-01-02T10:00:00Z</updated>
  <title>A Tracker That Learns From Unlabeled Clips</title>
  <summary>We train a tracker on clips without boxes by learning association.</summary>
  <author><name>E</name></author><arxiv:comment>Code: https://github.com/ornek/e</arxiv:comment>
  <link title="pdf" href="http://arxiv.org/pdf/9901.00005v1" rel="related"/>
  <arxiv:primary_category term="cs.CV"/><category term="cs.CV"/></entry>
</feed>"""

K1 = ["tracking", "detection", "video"]
K2 = K1 + ["tracker"]
ESIK = 2
ILGILI = {"9901.00001", "9901.00002", "9901.00005"}     # okurun elle verdiği etiket: A, B, E

print("=== 1. Elle örnek: uydurma 5 kayıt, anahtar kelime puanı ===")
_, _, ornek = atom_ayristir(ORNEK_ATOM)
harf = dict(zip([k["kimlik"] for k in ornek], "ABCDE"))
beklenen = {"K1": [4, 3, 0, 3, 0], "K2": [5, 3, 0, 3, 3]}
for ad, K in [("K1", K1), ("K2", K2)]:
    puanlar = [puan(k, K) for k in ornek]
    secilen = {k["kimlik"] for k, p in zip(ornek, puanlar) if p >= ESIK}
    P, R, dp = kesinlik_duyarlilik(secilen, ILGILI)
    print(f"{ad} = {K}")
    for k, p in zip(ornek, puanlar):
        b = sorted(eslesen(k["baslik"], K)); o = sorted(eslesen(k["ozet"], K))
        print(f"  {harf[k['kimlik']]} v{k['surum']} kod={'var' if kod_var_mi(k) else 'yok'}  "
              f"başlık={b}  özet={o}  puan={p}  {'SEÇİLDİ' if p >= ESIK else '-'}")
    print(f"  seçilen={sorted(harf[i] for i in secilen)}  doğru pozitif={dp}  "
          f"kesinlik={P:.3f}  duyarlılık={R:.3f}")
    assert puanlar == beklenen[ad], (ad, puanlar)
print("elle örnek puanları beklenenle aynı: TAMAM")

# Haftalık seçim: üç ölçüt, her biri 0/1/2 (okurun elle verdiği değer). F >= 4 ve ilgi >= 1 ise kuyruğa.
OLCUT = {"A": (2, 1, 2), "B": (0, 2, 2), "D": (0, 1, 0), "E": (2, 1, 2)}   # (kod, adil ölçüm, ilgi)
print("haftalık seçim F = kod + adil + ilgi:")
for h, (kd, ad, ilg) in OLCUT.items():
    F = kd + ad + ilg
    print(f"  {h}: kod={kd} adil={ad} ilgi={ilg}  F={F}  {'KUYRUĞA' if F >= 4 and ilg >= 1 else 'geç'}")

# OpenReview örneği: dört hakem puanı (uydurma, ölçek 1-10 varsayımı)
hp = np.array([8, 6, 5, 3])
print(f"hakem puanları {hp.tolist()}: ortalama={hp.mean():.2f}  "
      f"std(ddof=0)={hp.std():.3f}  std(ddof=1)={hp.std(ddof=1):.3f}  aralık={hp.max() - hp.min()}")

print("\n=== 2. arXiv kimliğinden bağlantılar (ağ yok) ===")
for ad, adres in baglantilar("2201.03545").items():
    print(f"  {ad:18s} {adres}")
print(f"  {'v1 PDF':18s} {baglantilar('2201.03545', 1)['PDF']}")
print("  kimlik ayrıştırma:", kimlik_ayir("http://arxiv.org/abs/2201.03545v2"),
      kimlik_ayir("http://arxiv.org/abs/cs/0112017v1"))

# ---------------------------------------------------------------- 3. gerçek istek (tek)
print("\n=== 3. Gerçek istek: cs.CV ya da cs.LG, en yeni 200 başvuru ===")
CIKTI.mkdir(exist_ok=True)
onbellek = CIKTI / "0002_arxiv_ham.xml"
PARAMS = {"search_query": "cat:cs.CV OR cat:cs.LG", "sortBy": "submittedDate",
          "sortOrder": "descending", "start": 0, "max_results": 200}
if "--yenile" in sys.argv or not onbellek.exists():
    t0 = time.monotonic()
    url, veri = api_cek(PARAMS)
    onbellek.write_bytes(veri)
    print("istek URL:", url)
    print(f"yanıt: {len(veri)} bayt, {time.monotonic() - t0:.1f} s; önbelleğe yazıldı")
else:
    veri = onbellek.read_bytes()
    print("istek URL:", API + "?" + urllib.parse.urlencode(PARAMS))
    print(f"önbellekten okundu: {len(veri)} bayt (yeni istek için --yenile)")
toplam, sayfa, kayitlar = atom_ayristir(veri)
print(f"totalResults={toplam}  itemsPerPage={sayfa}  alınan kayıt={len(kayitlar)}")

# ---------------------------------------------------------------- 4. denetimler
print("\n=== 4. Denetimler ===")
d1 = len(kayitlar) == sayfa == PARAMS["max_results"]
d2 = all(re.fullmatch(r"\d{4}\.\d{5}", k["kimlik"]) for k in kayitlar)
d3 = all(k["pdf"] for k in kayitlar)
yayinlar = [k["yayin"] for k in kayitlar]
d4 = all(a >= b for a, b in zip(yayinlar, yayinlar[1:]))
d5 = all({"cs.CV", "cs.LG"} & set(k["katlar"]) for k in kayitlar)
print(f"kayıt sayısı = itemsPerPage = max_results (200): {d1}")
print(f"her kimlik YYMM.NNNNN biçiminde: {d2}")
print(f"her kayıtta PDF bağlantısı var: {d3}")
print(f"published azalan sırada (sortBy=submittedDate): {d4}")
print(f"her kayıtta cs.CV ya da cs.LG etiketi var (ana ya da çapraz): {d5}")
assert d1 and d2 and d3 and d4 and d5
ana = {}
for k in kayitlar:
    ana[k["ana_kat"]] = ana.get(k["ana_kat"], 0) + 1
capraz = sum(1 for k in kayitlar if k["ana_kat"] not in ("cs.CV", "cs.LG"))
cok_surum = sum(1 for k in kayitlar if k["surum"] > 1)
print("ana kategori (ilk 6):", sorted(ana.items(), key=lambda x: -x[1])[:6])
print(f"ana kategorisi cs.CV/cs.LG dışında olan (çapraz listelenmiş): {capraz}")
print(f"sürümü v2 ya da sonrası olan: {cok_surum}")
print(f"en yeni published: {yayinlar[0]}   en eski published: {yayinlar[-1]}")
print("bütün denetimler: TAMAM")

# ---------------------------------------------------------------- 5. süzme ve zaman bütçesi
print("\n=== 5. Süzme (K2, eşik 2) ve günlük zaman bütçesi ===")
puanlar = np.array([puan(k, K2) for k in kayitlar])
secilen = [k for k, p in zip(kayitlar, puanlar) if p >= ESIK]
kodlu = sum(kod_var_mi(k) for k in secilen)
t_baslik, t_ozet = 3, 20                       # saniye; varsayım (dersteki hesap)
print(f"puan dağılımı: " + "  ".join(f"{s}:{int((puanlar == s).sum())}" for s in range(int(puanlar.max()) + 1)))
print(f"eşiği geçen: {len(secilen)} / {len(kayitlar)}  (oran {len(secilen) / len(kayitlar):.3f}); "
      f"kod bağlantılı: {kodlu}")
T_hepsi = len(kayitlar) * t_baslik + len(kayitlar) * t_ozet
T_suzgec = len(kayitlar) * t_baslik + len(secilen) * t_ozet
print(f"hepsinin başlık+özeti: {T_hepsi} s = {T_hepsi / 60:.1f} dk")
print(f"bütün başlıklar + yalnız süzülenlerin özeti: {T_suzgec} s = {T_suzgec / 60:.1f} dk")
print(f"yalnız süzülenlerin başlık+özeti: {len(secilen) * (t_baslik + t_ozet)} s = "
      f"{len(secilen) * (t_baslik + t_ozet) / 60:.1f} dk  (eşik 10 dk: "
      f"{'İÇİNDE' if len(secilen) * (t_baslik + t_ozet) <= 600 else 'AŞIYOR'})")
for esik in (2, 3, 4):
    n = int((puanlar >= esik).sum())
    T = n * (t_baslik + t_ozet)
    print(f"  eşik {esik}: {n:3d} makale, {T:4d} s = {T / 60:4.1f} dk  "
          f"{'İÇİNDE' if T <= 600 else 'AŞIYOR'} (bütçe 600 s)")

# ---------------------------------------------------------------- 6. Markdown listesi
md = CIKTI / "0002_arxiv_liste.md"
bugun = datetime.now(timezone.utc).strftime("%Y-%m-%d")
satirlar = [f"# arXiv takip listesi — {bugun}", "",
            f"Sorgu: `{PARAMS['search_query']}`, en yeni {PARAMS['max_results']} başvuru. "
            f"Anahtar kelimeler: {', '.join(K2)}. Eşik: puan >= {ESIK}.", ""]
sirali = sorted(sorted(secilen, key=lambda k: k["yayin"], reverse=True), key=lambda k: -puan(k, K2))
for k in sirali:
    b = baglantilar(k["kimlik"])
    satirlar.append(
        f"- [ ] **{k['baslik']}** — arXiv:{k['kimlik']}v{k['surum']} ({k['ana_kat']}), "
        f"puan {puan(k, K2)}, kod: {'var' if kod_var_mi(k) else 'yok'} — "
        f"[özet]({b['özet sayfası']}) · [PDF]({b['PDF']}) · [HF]({b['HF makale sayfası']}) · "
        f"[alphaXiv]({b['alphaXiv']})")
md.write_text("\n".join(satirlar) + "\n", encoding="utf-8")
print(f"\n=== 6. Markdown listesi: {md.name}, {len(secilen)} madde ===")
print("ilk satırların biçimi (başlıklar kısaltıldı):")
for s in satirlar[:3]:
    print("  " + s)
for k in sirali[:2]:
    print(f"  - [ ] **{k['baslik'][:40]}…** — arXiv:{k['kimlik']}v{k['surum']} ({k['ana_kat']}), "
          f"puan {puan(k, K2)}, kod: {'var' if kod_var_mi(k) else 'yok'} — [özet](…) · [PDF](…) · …")

# ---------------------------------------------------------------- 7. şekiller
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
deg = np.arange(int(puanlar.max()) + 1)
say = [(puanlar == s).sum() for s in deg]
ax.bar(deg, say, color=["#9aa4af" if s < ESIK else "#1f5fbf" for s in deg])
ax.axvline(ESIK - 0.5, color="#c2571a", ls="--", lw=1.5, label=f"eşik: puan ≥ {ESIK}")
ax.set_xlabel("puan s = 2·|başlık eşleşmesi| + |özet eşleşmesi|")
ax.set_ylabel("makale sayısı")
ax.set_title(f"cs.CV/cs.LG en yeni {len(kayitlar)} başvuru: {len(secilen)} tanesi eşiği geçti")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(CIKTI / "0002_puan_dagilimi.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=150)
deger = []
for K in (K1, K2):
    sec = {k["kimlik"] for k in ornek if puan(k, K) >= ESIK}
    deger.append(kesinlik_duyarlilik(sec, ILGILI)[:2])
x = np.arange(2)
ax.bar(x - 0.18, [d[0] for d in deger], 0.36, label="kesinlik", color="#1f5fbf")
ax.bar(x + 0.18, [d[1] for d in deger], 0.36, label="duyarlılık", color="#c2571a")
ax.set_xticks(x, ["K1: tracking, detection, video", "K2: K1 + tracker"])
ax.set_ylim(0, 1.3)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))   # ondalık virgül
ax.set_ylabel("oran")
ax.set_title("Elle örnek: 'tracker' eklenince duyarlılık 0,67 → 1,00")
ax.legend(frameon=False, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(CIKTI / "0002_kesinlik_duyarlilik.png")
plt.close(fig)
print("\nşekiller: 0002_puan_dagilimi.png, 0002_kesinlik_duyarlilik.png")
