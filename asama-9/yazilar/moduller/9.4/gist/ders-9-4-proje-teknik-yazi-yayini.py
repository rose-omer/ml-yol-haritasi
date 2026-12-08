"""Ders 0016: üretim projesinden teknik yazı yayımlamak (kaynak: Aşama 2, Ders 0014).

Bölümler:
1. Kaynak projenin raporunu okumak; yazının ölçüm tablosu (donanım ve sürüm satırıyla)
2. Özgün şekil 1 (matplotlib): ECE ve %95 bootstrap aralığı, 1400 piksel genişlik
3. Özgün şekil 2 (excalidraw): veri akışı sahnesi (.excalidraw JSON), bağ ve sığma denetimi
4. Gözden geçirme listesi: ilk taslak ve düzeltilmiş taslak (başlık, arama terimi,
   etiket, belirsiz kelime, kanıtsız sayı)
5. Elle örnek: geometrik seri, oranların oranı, standart hata, iki oran farkı
6. Örnek Medium istatistikleri (ÖRNEK VERİ, gerçek değil): 4 yazı x 30 gün, CSV;
   Ders 0015 betiğinin giriş denetimi (giris_hatalari)
7. 1., 7. ve 30. gün özeti; haftalık okunma oranı ve Ders 0015'in oran_ve_aralik'i ile
   %95 aralık; beklenen toplam ile benzetim
8. 30 günlük izleme grafiği (Medium için 1400 piksel)
9. Sonuçlara göre iki değişiklik kararı; İngilizce sürüm için yazı seçimi
Yalnız CPU; tohum sabit; birkaç saniyede biter.
"""
import ast
import json
import math
import platform
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

KOK = Path(__file__).resolve().parents[2]                     # ml-yol-haritasi
RAPOR = KOK / "asama-2" / "kod" / "cikti" / "0014_rapor.md"   # kaynak projenin çıktısı
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
TOHUM = 16
virgul = lambda v, _: f"{v:g}".replace(".", ",")              # eksende ondalık virgül
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]  # renk körlüğüne uygun


def denetle(ad, kosul):
    print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")
    return kosul


def ders15_tanimlari(adlar):
    """Ders 0015 betiğinden yalnız adı verilen fonksiyon ve sabitleri yükler.

    0015 betiği modül düzeyinde çalışır (CSV ve PNG yazar); import onu baştan koşar.
    Bu yüzden dosya ast ile ayrıştırılır ve yalnız seçilen tanımlar çalıştırılır.
    """
    yol = Path(__file__).resolve().parent / "0015_medium_istatistik.py"
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    secilen = [d for d in agac.body
               if (isinstance(d, ast.FunctionDef) and d.name in adlar)
               or (isinstance(d, ast.Assign) and any(getattr(h, "id", None) in adlar for h in d.targets))]
    ad_alani = {"math": math, "np": np, "pd": pd}
    exec(compile(ast.Module(body=secilen, type_ignores=[]), str(yol), "exec"), ad_alani)
    return [ad_alani[a] for a in adlar]


# Ders 0015'in istatistik tanımları: Z = 1,96; SAYI sütunları; oran, SE ve Wald aralığı; giriş denetimi
Z, SAYI, oran_ve_aralik, giris_hatalari = ders15_tanimlari(["Z", "SAYI", "oran_ve_aralik", "giris_hatalari"])


# ================================================================ 1. kaynak rapor
def tablo_oku(metin, baslik):
    """Rapordaki '## <baslik>' bölümünün ilk Markdown tablosunu satır listesi olarak döndürür."""
    bolum = metin.split("## " + baslik, 1)[1].split("\n## ", 1)[0]
    satirlar = []
    for s in bolum.splitlines():                             # yalnız ilk bitişik tablo bloğu
        if s.startswith("|"):
            satirlar.append(s)
        elif satirlar:
            break
    hucre = lambda s: [h.strip() for h in s.strip("|").split("|")]
    return hucre(satirlar[0]), [hucre(s) for s in satirlar[2:]]   # [1] ayırıcı satır


print("=== 1. Kaynak proje: Aşama 2, Ders 0014 raporu ===")
rapor = RAPOR.read_text(encoding="utf-8")
bas1, olcum = tablo_oku(rapor, "Çıktı 1")
bas5, bootstrap = tablo_oku(rapor, "Çıktı 5")
print(f"  Çıktı 1: {len(olcum)} satır, sütunlar: {bas1}")
print(f"  Çıktı 5: {len(bootstrap)} satır")
o = pd.DataFrame(olcum, columns=bas1)
b = pd.DataFrame(bootstrap, columns=bas5).iloc[:, :5]
b.columns = ["model", "yöntem", "ECE", "alt", "üst"]
for t in (o, b):
    for s in t.columns[2:]:
        t[s] = t[s].astype(float)
denetle("12 model-yöntem satırı iki tabloda da var", len(o) == 12 and len(b) == 12)
denetle("iki tablodaki ECE değerleri aynı (eşit genişlik)",
        np.allclose(o["ECE (eşit genişlik)"].values, b["ECE"].values))
auc = o.pivot(index="model", columns="yöntem", values="AUC")
denetle("sıcaklık AUC'yi değiştirmez (|fark| = 0)", (auc["sıcaklık"] - auc["önce"]).abs().max() == 0)

ece = o.pivot(index="model", columns="yöntem", values="ECE (eşit genişlik)").loc[["LR", "RF", "GB"]]
sira = ["önce", "sıcaklık", "isotonic"]
satirlar = ["| model | ECE önce | ECE sıcaklık | ECE isotonic | AUC önce | AUC isotonic |",
            "|---|---|---|---|---|---|"]
for m in ece.index:
    a = b[(b.model == m)].set_index("yöntem")
    hucreler = [f"{ece.loc[m, y]:.4f} [{a.loc[y, 'alt']:.4f}; {a.loc[y, 'üst']:.4f}]" for y in sira]
    satirlar.append(f"| {m} | " + " | ".join(hucreler)
                    + f" | {auc.loc[m, 'önce']:.4f} | {auc.loc[m, 'isotonic']:.4f} |")
donanim = (f"Donanım: {platform.processor() or platform.machine()}, yalnız CPU. "
           f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, "
           f"Matplotlib {matplotlib.__version__}. Kaynak ölçüm: Aşama 2, Ders 0014 "
           f"(scikit-learn 1.9.1), test 10000 örnek, %95 yüzdelik bootstrap, B = 1000.")
tablo_md = "\n".join(satirlar) + "\n\n" + donanim + "\n"
(CIKTI / "0016_olcum_tablosu.md").write_text(tablo_md, encoding="utf-8")
print(tablo_md)
denetle("tabloda donanım ve sürüm satırı var", "Python" in tablo_md and "NumPy" in tablo_md)

# ================================================================ 2. matplotlib şekli
print("=== 2. Özgün şekil 1: matplotlib ===")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=200)      # 7 inç x 200 DPI = 1400 piksel
gen = 0.25
for j, y in enumerate(sira):
    for i, m in enumerate(ece.index):
        a = b[(b.model == m) & (b["yöntem"] == y)].iloc[0]
        x = i + (j - 1) * gen
        ax.errorbar(x, a.ECE, yerr=[[a.ECE - a.alt], [a["üst"] - a.ECE]], fmt="o",
                    color=OKABE[j], capsize=3, label=y if i == 0 else None)
ax.set_xticks(range(3), ["LR", "RF", "GB"])
ax.set_ylabel("Test ECE (eşit genişlik, M = 15)")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
ax.set_ylim(0, 0.072)
ax.legend(frameon=False, loc="upper right")
ax.set_title("Kalibrasyon RF'de ECE'yi en çok düşürür; LR zaten kalibre", fontsize=11)
fig.tight_layout()
yol1 = CIKTI / "0016_sekil_ece.png"
fig.savefig(yol1, facecolor="white")
plt.close(fig)
gor = mpimg.imread(yol1)
print(f"  {yol1.name}: {gor.shape[1]} x {gor.shape[0]} piksel")
denetle("PNG genişliği 1400 piksel (Medium için 1400 px kuralı)", gor.shape[1] == 1400)

# ================================================================ 3. excalidraw sahnesi
print("=== 3. Özgün şekil 2: excalidraw sahnesi ===")
ORTAK = dict(angle=0, strokeColor="#1e1e1e", backgroundColor="transparent", fillStyle="solid",
             strokeWidth=2, strokeStyle="solid", roughness=1, opacity=100, groupIds=[],
             frameId=None, isDeleted=False, link=None, locked=False, version=1,
             versionNonce=1, updated=1, roundness=None)
ogeler, sayac = [], [0]


def yeni_id(on):
    sayac[0] += 1
    return f"{on}{sayac[0]}"


def kutu(x, y, w, h, yazi, vurgu=False, boyut=20):
    kid, tid = yeni_id("k"), yeni_id("t")
    satir = yazi.split("\n")
    ogeler.append(dict(ORTAK, id=kid, type="rectangle", x=x, y=y, width=w, height=h,
                       seed=sayac[0], roundness={"type": 3},
                       backgroundColor="#a5d8ff" if vurgu else "transparent",
                       boundElements=[{"type": "text", "id": tid}]))
    tw, th = max(len(s) for s in satir) * 0.6 * boyut, len(satir) * 1.25 * boyut
    ogeler.append(dict(ORTAK, id=tid, type="text", x=x + (w - tw) / 2, y=y + (h - th) / 2,
                       width=tw, height=th, seed=sayac[0], text=yazi, originalText=yazi,
                       fontSize=boyut, fontFamily=1, textAlign="center", verticalAlign="middle",
                       containerId=kid, lineHeight=1.25, autoResize=True, boundElements=None))
    return kid


def ok(k1, k2):
    a = next(e for e in ogeler if e["id"] == k1)
    z = next(e for e in ogeler if e["id"] == k2)
    x1, y1 = a["x"] + a["width"] / 2, a["y"] + a["height"]          # kaynak alt orta
    x2, y2 = z["x"] + z["width"] / 2, z["y"]                         # hedef üst orta
    if abs(y2 - y1) < 5:                                             # yan yana: sağ kenardan sola
        x1, y1 = a["x"] + a["width"], a["y"] + a["height"] / 2
        x2, y2 = z["x"], z["y"] + z["height"] / 2
    oid = yeni_id("o")
    ogeler.append(dict(ORTAK, id=oid, type="arrow", x=x1, y=y1, width=abs(x2 - x1),
                       height=abs(y2 - y1), seed=sayac[0], points=[[0, 0], [x2 - x1, y2 - y1]],
                       startBinding={"elementId": k1, "focus": 0, "gap": 4},
                       endBinding={"elementId": k2, "focus": 0, "gap": 4},
                       startArrowhead=None, endArrowhead="arrow", lastCommittedPoint=None,
                       roundness={"type": 2}, boundElements=None))
    for e in (a, z):
        e["boundElements"].append({"type": "arrow", "id": oid})


veri = kutu(330, 0, 260, 60, "Veri: 30000 örnek")
egt = kutu(20, 130, 260, 70, "Eğitim\n10000")
kal = kutu(330, 130, 260, 70, "Kalibrasyon\n10000")
tst = kutu(640, 130, 260, 70, "Test\n10000")
mdl = kutu(20, 270, 260, 70, "Model\nLR, RF, GB")
esl = kutu(330, 270, 260, 70, "Eşleme\nT, Platt, isotonic", vurgu=True)
olc = kutu(640, 270, 260, 70, "Ölçüm\nECE, Brier, AUC")
for k in (egt, kal, tst):
    ok(veri, k)
ok(egt, mdl)
ok(kal, esl)
ok(tst, olc)
ok(mdl, esl)
ok(esl, olc)
sahne = {"type": "excalidraw", "version": 2, "source": "asama-9/kod/0016_yazi_izleme.py",
         "elements": ogeler, "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None},
         "files": {}}
yol2 = CIKTI / "0016_veri_akisi.excalidraw"
yol2.write_text(json.dumps(sahne, ensure_ascii=False, indent=1), encoding="utf-8")
geri = json.loads(yol2.read_text(encoding="utf-8"))
kimlik = {e["id"]: e for e in geri["elements"]}
oklar = [e for e in geri["elements"] if e["type"] == "arrow"]
yazilar = [e for e in geri["elements"] if e["type"] == "text"]
bag_ok = all(e["startBinding"]["elementId"] in kimlik and e["endBinding"]["elementId"] in kimlik
             for e in oklar)
geri_bag = all(any(g["id"] == e["id"] for g in kimlik[e["startBinding"]["elementId"]]["boundElements"])
               for e in oklar)
sigma = [(e["text"].split("\n")[0], e["width"], kimlik[e["containerId"]]["width"]) for e in yazilar]
print(f"  {yol2.name}: {len(geri['elements'])} öğe ({len(sigma)} kutu, {len(oklar)} ok)")
print(f"  en geniş yazı / kutu genişliği oranı: {max(w / k for _, w, k in sigma):.3f}")
denetle("her okun iki ucu var olan bir kutuya bağlı", bag_ok)
denetle("kutular da oku boundElements içinde tanıyor", geri_bag)
denetle("her yazı kutusuna sığar (tahmini genişlik <= 0,9 x kutu)", all(w <= 0.9 * k for _, w, k in sigma))

# ================================================================ 4. gözden geçirme listesi
print("=== 4. Gözden geçirme listesi: ilk taslak ve düzeltilmiş taslak ===")
ARAMA = "model kalibrasyonu"
BELIRSIZ = ["çok", "oldukça", "ciddi", "büyük ölçüde", "her zaman", "asla", "kesinlikle", "neredeyse"]
rapor_sayilari = set(re.findall(r"\d+\.\d+", rapor))           # rapordaki bütün ondalık sayılar

ilk = {
    "baslik": "Sınıflandırıcıların Olasılıkları Neden Yanlış Çıkar ve Sıcaklık, Platt, Isotonic "
              "ile Bunu Nasıl Düzeltiriz: Kapsamlı Bir Rehber",
    "etiketler": ["Makine Öğrenmesi", "Yapay Zeka", "Türkçe", "Kalibrasyon", "Python", "Scikit-learn"],
    "giris": "Sınıflandırıcıların olasılıkları çoğu zaman yanlıştır. Bu yazıda bunu düzeltiyoruz.",
    "iddialar": ["Rastgele ormanın ECE'si 0,06'dan 0,01'e ciddi biçimde düştü.",
                 "Isotonic her zaman en iyi yöntemdir.",
                 "AUC hiç değişmedi."],
}
duzeltilmis = {
    "baslik": "Model Kalibrasyonu: Rastgele Ormanın ECE'sini 0,0616'dan 0,0103'e İndirmek",
    "etiketler": ["Makine Öğrenmesi", "Yapay Zeka", "Türkçe", "Kalibrasyon", "Python"],
    "giris": "Model kalibrasyonu, modelin %80 dediği örneklerin gerçekten yaklaşık %80'inin "
             "pozitif çıkmasıdır. Üç sınıflandırıcıda bunu ölçtüm ve düzelttim.",
    "iddialar": ["Rastgele ormanın test ECE'si isotonic ile 0,0616'dan 0,0103'e indi "
                 "(%95 aralık [0,0092; 0,0184]).",
                 "200 ve daha az kalibrasyon örneğinde isotonic her modelde sıcaklıktan kötüdür.",
                 "Sıcaklık ve Platt AUC'yi değiştirmez; isotonic RF'de 0,9222'den 0,9217'ye indirir."],
}


def gozden_gecir(t):
    metin = " ".join([t["giris"]] + t["iddialar"]).lower()
    belirsiz = [k for k in BELIRSIZ if re.search(rf"(?<!\w){k}(?!\w)", metin)]
    sayilar = [s.replace(",", ".") for d in t["iddialar"] for s in re.findall(r"\d+,\d+", d)]
    kanitsiz = [s for s in sayilar if s not in rapor_sayilari]
    return {
        "başlık <= 100 karakter": len(t["baslik"]) <= 100,
        "arama terimi başlıkta": ARAMA in t["baslik"].lower(),
        "arama terimi ilk paragrafta": ARAMA in t["giris"].lower(),
        "etiket sayısı <= 5": len(t["etiketler"]) <= 5,
        "belirsiz kelime yok": not belirsiz,
        "her ondalık sayı raporda var": not kanitsiz,
    }, len(t["baslik"]), belirsiz, sayilar, kanitsiz


for ad, t in (("ilk taslak", ilk), ("düzeltilmiş taslak", duzeltilmis)):
    sonuc, n, belirsiz, sayilar, kanitsiz = gozden_gecir(t)
    print(f"  -- {ad}: başlık {n} karakter, {len(t['etiketler'])} etiket, "
          f"belirsiz kelime {belirsiz}, sayı {len(sayilar)} (raporda olmayan: {kanitsiz})")
    for k, v in sonuc.items():
        print(f"     {k:30s} {'evet' if v else 'HAYIR'}")
    print(f"     geçen madde: {sum(sonuc.values())}/{len(sonuc)}")
denetle("düzeltilmiş taslak 6/6 maddeyi geçer", all(gozden_gecir(duzeltilmis)[0].values()))

# ================================================================ 5. elle örnek
print("=== 5. Elle örnek ===")
A_, r_, b_, T_ = 100, 0.5, 2, 7
seri = sum(A_ * r_ ** (t - 1) + b_ for t in range(1, T_ + 1))
formul = A_ * (1 - r_ ** T_) / (1 - r_) + b_ * T_
print(f"  beklenen 7 günlük görüntülenme: toplam {seri:.4f}, formül {formul:.4f}")
gor_h, oku_h = np.array([50, 30]), np.array([20, 6])
p_top = oku_h.sum() / gor_h.sum()
p_ort = (oku_h / gor_h).mean()
print(f"  oranların oranı {p_top:.4f}, oranların ortalaması {p_ort:.4f}")
se1 = np.sqrt(p_top * (1 - p_top) / gor_h.sum())
p2, n2 = 0.40, 200
se2 = np.sqrt(p2 * (1 - p2) / n2)
fark, se_f = p_top - p2, np.sqrt(se1 ** 2 + se2 ** 2)
print(f"  SE1 = {se1:.6f}, %95 aralık [{p_top - 1.96 * se1:.4f}; {p_top + 1.96 * se1:.4f}]")
print(f"  SE2 = {se2:.6f}, fark = {fark:.4f}, SE(fark) = {se_f:.6f}, z = {fark / se_f:.4f}")
denetle("seri toplamı ile kapalı formül aynı (|fark| < 1e-9)", abs(seri - formul) < 1e-9)
denetle("|z| < 1,96: fark gürültüden ayrılmaz", abs(fark / se_f) < 1.96)

# ================================================================ 6. örnek CSV
print("=== 6. Örnek Medium istatistikleri (ÖRNEK VERİ, gerçek değil) ===")
# yazı: (1. gün beklenen görüntülenme A, günlük sönüm r, arama tabanı b, okunma p, kaydetme s, yorum c)
YAZILAR = {
    "onceki-1": (180, 0.55, 6, 0.38, 0.08, 0.015),
    "onceki-2": (260, 0.60, 10, 0.45, 0.10, 0.020),
    "onceki-3": (150, 0.50, 4, 0.40, 0.07, 0.012),
    "kalibrasyon": (220, 0.58, 5, 0.33, 0.12, 0.010),
}
YAYIN = {"onceki-1": "2026-01-05", "onceki-2": "2026-02-02",   # örnek yayın tarihleri (Pazartesi)
         "onceki-3": "2026-03-02", "kalibrasyon": "2026-03-30"}
GUN = 30
rng = np.random.default_rng(TOHUM)
kayit = []
for yazi, (A, r, bb, p, s, c) in YAZILAR.items():
    lam = A * r ** np.arange(GUN) + bb                  # gün t = 1..30 için beklenen görüntülenme
    gorunt = rng.poisson(lam)
    okun = rng.binomial(gorunt, p)
    kayd = rng.binomial(okun, s)
    yorum = rng.binomial(okun, c)
    for t in range(GUN):
        tarih = (pd.Timestamp(YAYIN[yazi]) + pd.Timedelta(days=t)).date().isoformat()
        kayit.append((tarih, yazi, t + 1, gorunt[t], okun[t], kayd[t], yorum[t]))
df = pd.DataFrame(kayit, columns=["tarih", "yazi", "gun", "goruntulenme", "okunma", "kaydetme", "yorum"])
csv = CIKTI / "0016_medium_ornek.csv"
df.to_csv(csv, index=False)
df = pd.read_csv(csv)                                    # betiğin geri kalanı CSV'den okur
print(f"  {csv.name}: {len(df)} satır, {df.yazi.nunique()} yazı, sütunlar {list(df.columns)}")
hata = giris_hatalari(df)                                # Ders 0015'in giriş denetimi
print(f"  Ders 0015 giris_hatalari: {hata}")
denetle("Ders 0015 giriş denetiminde hata 0", sum(hata.values()) == 0)
denetle("yorum <= okunma (her satır)", (df.yorum <= df.okunma).all())
denetle("her yazıda 1..30 günün hepsi var", df.groupby("yazi").gun.apply(lambda g: sorted(g) == list(range(1, 31))).all())

# ================================================================ 7. 1/7/30. gün ve haftalık oran
print("=== 7. 1., 7. ve 30. gün özeti ===")


def gun_ozeti(d, gunler=(1, 7, 30)):
    """Bir yazının günlük satırlarından birikimli değerleri ve okunma oranını çıkarır."""
    d = d.sort_values("gun")
    bir = d[["goruntulenme", "okunma", "kaydetme", "yorum"]].cumsum()
    bir["gun"] = d["gun"].values
    sec = bir[bir.gun.isin(gunler)].set_index("gun")
    sec["okunma_orani"] = sec.okunma / sec.goruntulenme
    sec["kaydetme_okunma"] = sec.kaydetme / sec.okunma
    return sec


def haftalik(d):
    """Hafta = 7 günlük blok; oran = Σokunma / Σgörüntülenme (oranların ortalaması değil)."""
    h = d.assign(hafta=(d.gun - 1) // 7 + 1).groupby("hafta")
    t = h[["goruntulenme", "okunma", "kaydetme"]].sum()
    t["oran_toplam"] = t.okunma / t.goruntulenme
    t["oran_ortalama"] = h.apply(lambda g: (g.okunma / g.goruntulenme).mean())
    aralik = [oran_ve_aralik(o_, g_) for o_, g_ in zip(t.okunma, t.goruntulenme)]  # Ders 0015
    t["alt"], t["ust"] = [a[2] for a in aralik], [a[3] for a in aralik]
    return t


yeni = df[df.yazi == "kalibrasyon"]
oz = gun_ozeti(yeni)
pd.set_option("display.width", 120)
print(oz.round(4).to_string())
# iki yoldan birikimli toplam: pandas cumsum ve düz döngü
dongu = {g: int(sum(yeni.goruntulenme[yeni.gun <= g])) for g in (1, 7, 30)}
denetle("cumsum ile döngü aynı birikimli görüntülenmeyi verir",
        all(int(oz.loc[g, "goruntulenme"]) == dongu[g] for g in dongu))
hf = haftalik(yeni)
print("  haftalık (5. hafta = 29-30. gün):")
print(hf.round(4).to_string())
denetle("oran_ve_aralik'in oranı = oran_toplam (her hafta)",
        all(abs(oran_ve_aralik(o_, g_)[0] - v) < 1e-12
            for o_, g_, v in zip(hf.okunma, hf.goruntulenme, hf.oran_toplam)))
fark_max = (hf.oran_toplam - hf.oran_ortalama).abs().max()
print(f"  oranların oranı ile oranların ortalaması arasındaki en büyük fark: {fark_max:.4f}")

A, r, bb = YAZILAR["kalibrasyon"][:3]
E30 = A * (1 - r ** 30) / (1 - r) + bb * 30
E7 = A * (1 - r ** 7) / (1 - r) + bb * 7
benz = np.array([rng.poisson(A * r ** np.arange(GUN) + bb).sum() for _ in range(4000)])
print(f"  beklenen 30 günlük görüntülenme (formül) {E30:.2f}; 4000 benzetimin ortalaması {benz.mean():.2f}")
print(f"  beklenen ilk 7 gün payı E7/E30 = {E7 / E30:.4f}; bu örnekte gözlenen "
      f"{oz.loc[7, 'goruntulenme'] / oz.loc[30, 'goruntulenme']:.4f}")
denetle("benzetim ortalaması formülün %1'i içinde", abs(benz.mean() / E30 - 1) < 0.01)

# ================================================================ 8. 30 günlük izleme grafiği
print("=== 8. 30 günlük izleme grafiği ===")
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(10.5, 3.4), dpi=200)
d = yeni.sort_values("gun")
a1.plot(d.gun, d.goruntulenme.cumsum(), color=OKABE[0], label="görüntülenme")
a1.plot(d.gun, d.okunma.cumsum(), color=OKABE[1], label="okunma")
for g in (1, 7, 30):
    a1.axvline(g, color="0.7", lw=0.8, ls=":")
a1.set_xlabel("gün")
a1.set_ylabel("birikimli sayı")
a1.legend(frameon=False)
a1.set_title("Birikimli görüntülenme ve okunma", fontsize=10)
a2.plot(d.gun, d.okunma / d.goruntulenme, ".", color="0.6", label="günlük oran")
for h, v in hf.oran_toplam.items():                    # her hafta kendi gün aralığında yatay çizgi
    a2.hlines(v, (h - 1) * 7 + 1, min(h * 7, GUN), color=OKABE[2], lw=2,
              label="haftalık Σokunma/Σgör." if h == 1 else None)
onceki = df[df.yazi != "kalibrasyon"]
p_once = onceki.okunma.sum() / onceki.goruntulenme.sum()
a2.axhline(p_once, color=OKABE[3], ls="--", label="önceki 3 yazı")
a2.set_xlabel("gün")
a2.set_ylabel("okunma oranı")
a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(virgul))
a2.legend(frameon=False, fontsize=8)
a2.set_title("Okunma oranı", fontsize=10)
a3.plot(d.gun, d.kaydetme.cumsum(), color=OKABE[4], label="kaydetme")
a3.plot(d.gun, d.yorum.cumsum(), color=OKABE[0], ls="--", label="yorum")
a3.set_xlabel("gün")
a3.set_ylabel("birikimli sayı")
a3.legend(frameon=False)
a3.set_title("Kaydetme ve yorum", fontsize=10)
fig.suptitle("ÖRNEK VERİ: 'kalibrasyon' yazısının ilk 30 günü", fontsize=10)
fig.tight_layout()
yol3 = CIKTI / "0016_izleme_30gun.png"
fig.savefig(yol3, facecolor="white", dpi=1400 / 10.5)   # 10,5 inç x 133,3 DPI = 1400 piksel
plt.close(fig)
gen3 = mpimg.imread(yol3).shape[1]
print(f"  {yol3.name}: {gen3} piksel genişlik")
denetle("PNG genişliği 1400 piksel (Medium için 1400 px kuralı)", gen3 == 1400)

# ================================================================ 9. karar ve İngilizce sürüm
print("=== 9. İki değişiklik kararı (yeni yazı - önceki 3 yazının birleşimi, 30. gün) ===")
son = df.groupby("yazi")[["goruntulenme", "okunma", "kaydetme", "yorum"]].sum()
y, on = son.loc["kalibrasyon"], son.drop("kalibrasyon").sum()
uzun_y = df[(df.yazi == "kalibrasyon") & (df.gun > 7)].goruntulenme.sum()
uzun_o = df[(df.yazi != "kalibrasyon") & (df.gun > 7)].goruntulenme.sum()


def oran_karsilastir(ad, py_, ny, po, no, eylem):
    """İki bağımsız oranın farkı, standart hatası ve z değeri (normal yaklaşım)."""
    p1, se1, _, _ = oran_ve_aralik(py_, ny)               # Ders 0015: oran ve SE
    p2, se2, _, _ = oran_ve_aralik(po, no)
    se = math.hypot(se1, se2)                             # bağımsız iki oran: SE kareleri toplanır
    return dict(olcu=ad, yeni=p1, onceki=p2, fark=p1 - p2, se=se, z=(p1 - p2) / se, eylem=eylem)


K = pd.DataFrame([
    oran_karsilastir("okunma/görüntülenme", y.okunma, y.goruntulenme, on.okunma, on.goruntulenme,
                     "giriş paragrafını kısalt, sonucu ilk 3 cümleye al"),
    oran_karsilastir("kaydetme/okunma", y.kaydetme, y.okunma, on.kaydetme, on.okunma,
                     "ölçüm tablosu + kod biçimini koru"),
    oran_karsilastir("yorum/okunma", y.yorum, y.okunma, on.yorum, on.okunma,
                     "sona okura tek soru ekle"),
    oran_karsilastir("8-30. gün payı", uzun_y, y.goruntulenme, uzun_o, on.goruntulenme,
                     "arama terimini alt başlıkta ve ara başlıklarda tekrarla"),
])
K["p"] = 2 * stats.norm.sf(K.z.abs())                    # iki yönlü p değeri
sira_p = K.p.sort_values().index                          # Holm: küçükten büyüğe
holm = (K.p[sira_p] * (len(K) - np.arange(len(K)))).cummax().clip(upper=1)
K["p_holm"] = holm.reindex(K.index)
print(K.drop(columns="eylem").round(4).to_string(index=False))
anlamli = K[(K.z.abs() >= Z) & (K.p_holm < 0.05)].reindex(K.z.abs().sort_values(ascending=False).index).dropna()
karar = anlamli.head(2)
print("  eşik: |z| >= 1,96 ve Holm p < 0,05; en büyük |z| değerli iki ölçü karar olur:")
for _, k in karar.iterrows():
    yon = "düşük" if k.z < 0 else "yüksek"
    print(f"   - {k.olcu}: {yon} (z = {k.z:.2f}) -> {k.eylem}")
print(f"  eşiği geçen ölçü sayısı: {len(anlamli)} / {len(K)}")
denetle("iki karar seçildi ve ikisi de iki eşiği geçti",
        len(karar) == 2 and (karar.z.abs() >= Z).all() and (karar.p_holm < 0.05).all())

print("=== İngilizce sürüm: 30 günde en çok okunan yazı ===")
print(son.sort_values("okunma", ascending=False).to_string())
en = son.okunma.idxmax()
print(f"  seçilen: {en} ({int(son.loc[en, 'okunma'])} okunma)")
