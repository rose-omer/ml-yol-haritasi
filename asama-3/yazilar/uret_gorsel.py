# Yazı görsellerini üretir: dersin SVG'si ya da MathJax formülü -> HTML -> Edge headless -> PNG.
# Kullanım: .venv\Scripts\python.exe yazilar\uret_gorsel.py [yazı-klasörü-öneki]
import glob, html, os, re, subprocess, sys, tempfile

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # asama-3
YAZI = os.path.join(KOK, "yazilar")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
MJ = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js"

css = open(os.path.join(KOK, "assets", "ders.css"), encoding="utf-8").read()
css = re.sub(r"@media \(prefers-color-scheme:dark\)\{:root\{.*?\}\}", "", css, flags=re.S)  # yalnız açık tema

SAYFA_CSS = """
html{font-size:17px}
body{background:#fff;margin:0;width:1400px}
.sayfa{padding:44px 40px 40px}
.baslik{font-family:system-ui,"Segoe UI",sans-serif;font-size:34px;font-weight:700;margin:0 0 26px;line-height:1.25}
.alt{font-family:system-ui,"Segoe UI",sans-serif;font-size:24px;color:#5c6570;margin:22px 0 0}
.sayfa>svg{width:100%;height:auto;display:block}
.adim{display:flex;gap:22px;align-items:flex-start;padding:20px 0;border-top:1px solid #dcd8cf}
.adim:first-of-type{border-top:0}
.no{flex:none;width:46px;height:46px;border-radius:50%;background:#eaf1fb;border:2px solid #1f5fbf;color:#1f5fbf;
  font:700 24px system-ui,"Segoe UI",sans-serif;display:flex;align-items:center;justify-content:center;margin-top:4px}
.ne{font:600 25px system-ui,"Segoe UI",sans-serif;color:#1f2328;margin:0 0 6px}
.yaz{font:22px system-ui,"Segoe UI",sans-serif;color:#5c6570;margin:2px 0}
.m{font-size:34px}
.sonuc{background:#e6f4ea;border:2px solid #1a7f37;border-radius:10px;padding:14px 24px;margin-top:18px}
.sonuc .etiket{font-size:19px}
table.t{display:table;font:25px system-ui,"Segoe UI",sans-serif;width:100%;margin:8px 0 26px}
table.t th,table.t td{padding:12px 18px;border-bottom:1px solid #dcd8cf}
table.t th{color:#5c6570;font-size:22px;white-space:nowrap}
table.t td.s{font-family:Consolas,"Cascadia Mono",monospace;font-size:24px}
mjx-container{max-width:100%}
"""

def lesson_svg(num, idx):
    f = glob.glob(os.path.join(KOK, "lessons", f"{num}-*.html"))[0]
    s = open(f, encoding="utf-8").read()
    return re.findall(r"<svg.*?</svg>", s, flags=re.S)[idx]

def sayfa_html(govde, math):
    cfg = ("<script>window.MathJax={startup:{pageReady(){return MathJax.startup.defaultPageReady().then(function(){"
           "document.body.dataset.h=Math.ceil(document.querySelector('.sayfa').getBoundingClientRect().height);});}}};</script>"
           f'<script defer src="{MJ}"></script>') if math else \
          ("<script>window.addEventListener('load',function(){document.body.dataset.h="
           "Math.ceil(document.querySelector('.sayfa').getBoundingClientRect().height);});</script>")
    return (f'<!doctype html>\n<html lang="tr" style="color-scheme: light"><head><meta charset="utf-8">'
            f"<title>gorsel</title><style>{css}\n{SAYFA_CSS}</style>{cfg}</head>"
            f'<body><div class="sayfa">{govde}</div></body></html>')

def edge(*args, timeout=90):
    prof = tempfile.mkdtemp(prefix="edge_")
    cmd = [EDGE, "--headless", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={prof}",
           "--no-first-run", "--virtual-time-budget=10000", *args]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=timeout)

def png_boyut(yol):
    with open(yol, "rb") as f:
        b = f.read(24)
    return int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")

def render(klasor, ad, govde, math=False):
    kaynak = os.path.join(YAZI, klasor, "gorsel", "kaynak"); os.makedirs(kaynak, exist_ok=True)
    yol_html = os.path.join(kaynak, ad + ".html")
    open(yol_html, "w", encoding="utf-8").write(sayfa_html(govde, math))
    url = "file:///" + yol_html.replace("\\", "/")
    r = edge("--window-size=1400,3000", "--dump-dom", url)
    m = re.search(r'data-h="(\d+)"', r.stdout)
    if not m:
        raise SystemExit(f"{ad}: yükseklik ölçülemedi (MathJax yüklenmedi mi?)")
    h = int(m.group(1))
    out = os.path.join(YAZI, klasor, "gorsel", ad + ".png")
    edge("--force-device-scale-factor=2", f"--window-size=1400,{h}", f"--screenshot={out}", url)
    print(ad, klasor, "yükseklik", h, "PNG", png_boyut(out))

def figur(num, idx, baslik, alt=""):
    return (f'<div class="baslik">{baslik}</div>' + lesson_svg(num, idx) + (f'<div class="alt">{alt}</div>' if alt else ""))

def adim(no, ne, yaz, formul):
    return (f'<div class="adim"><div class="no">{no}</div><div><div class="ne">{ne}</div>'
            + (f'<div class="yaz">{yaz}</div>' if yaz else "") + f'<div class="m">{formul}</div></div></div>')

def sonuc(etiket, formul):
    return f'<div class="sonuc"><span class="etiket">{etiket}</span><div class="m">{formul}</div></div>'

# ---------------------------------------------------------------- YAZI 1
K1 = "01-geri-yayilim-sifirdan"
def yazi1():
    render(K1, "1-kapak", figur("0005", 1, "Bir düğüm iki yerde kullanılırsa gradyanlar toplanır"))
    render(K1, "2-sezgi", figur("0005", 2, "Geri geçiş sırası: bir düğüm, onu kullanan bütün düğümlerden sonra işlenir"))
    g = '<div class="baslik">Geri geçiş kuralı ve ikinci backward() çağrısı: L = (ab + a)², a = 2, b = −3</div>'
    g += adim(1, "Geri geçiş kuralı", "a düğümünü c₁ … cᵣ düğümleri kullanıyorsa katkılar toplanır (kodda +=).",
              r"\[\frac{\partial L}{\partial a}=\sum_{j=1}^{r}\frac{\partial L}{\partial c_j}\,\frac{\partial c_j}{\partial a}\]")
    g += adim(2, "Tek backward(): a iki yoldan etkiler (d = c + a ve c = a·b)", "c = ab = −6,  d = c + a = −4,  L = d² = 16",
              r"\[\bar d=2d=-8,\quad \bar c=\bar d=-8,\quad \bar a=\underbrace{1\cdot\bar d}_{d=c+a}+\underbrace{b\cdot\bar c}_{c=ab}=-8+(-3)(-8)=16\]")
    g += adim(3, "İkinci backward(), sıfırlamadan: ara düğümler de birikir",
              "Başlangıç: d̄ = −8,  c̄ = −8,  ā = 16,  b̄ = −16",
              r"\[\begin{aligned}\bar d&=-8+(-8)=-16,\qquad \bar c=-8+(-16)=-24\\ \bar a&=16+(-16)+(-3)(-24)=72\end{aligned}\]")
    g += sonuc("Sonuç", r"\(\bar a=72\): doğrusu 16. Sayı 32 değil, çünkü \(\bar d\) ve \(\bar c\) de eski değerin üstüne eklendi.")
    render(K1, "3-turetme", g, math=True)
    render(K1, "4-olcum", figur("0005", 3, "Tek tanh nöronu, 12 örnek, öğrenme oranı 0,5: kayıp 0,7520 → 0,0110"))


# ---------------------------------------------------------------- YAZI 2
K2 = "02-dogrusal-katman-gradyani"
def yazi2():
    render(K2, "1-kapak", figur("0006", 2, "Şekil eşleme: iç boyutlar eşleşir, dış boyutlar hedef gradyanın şeklini verir"))
    render(K2, "2-sezgi", figur("0006", 0, "Doğrusal katmanın Jacobian'ı: köşegen bloklar W, gerisi sıfır"))
    g = '<div class="baslik">Doğrusal katmanın geri geçişi: Y = XWᵀ + b, G = ∂L/∂Y</div>'
    g += adim(1, "İleri geçiş, indislerle", "n: örnek, k: girdi özelliği, j: çıktı birimi. G şekli (N, D_out).",
              r"\[Y_{nj}=\sum_{k}X_{nk}W_{jk}+b_j\]")
    g += adim(2, "Ağırlık gradyanı: zincir kuralı toplamı", r"Yerel türev: \(\partial Y/\partial W=\delta\cdot X\); δ (Kronecker) toplamları çökertir.",
              r"\[\frac{\partial L}{\partial W_{jk}}=\sum_{n',j'}G_{n'j'}\,\underbrace{\frac{\partial Y_{n'j'}}{\partial W_{jk}}}_{\delta_{j'j}\,X_{n'k}}=\sum_{n}G_{nj}X_{nk}=(G^{\top}X)_{jk}\]")
    g += adim(3, "Sapma gradyanı", r"\(\partial Y_{n'j'}/\partial b_j=\delta_{j'j}\): sapma N çıktıyı etkiler, gradyanlar toplanır.",
              r"\[\frac{\partial L}{\partial b_j}=\sum_{n}G_{nj}\]")
    g += adim(4, "Girdi gradyanı", r"\(\partial Y_{n'j'}/\partial X_{nk}=\delta_{n'n}W_{j'k}\).",
              r"\[\frac{\partial L}{\partial X_{nk}}=\sum_{j'}G_{nj'}W_{j'k}=(GW)_{nk}\]")
    g += sonuc("Sonuç", r"\[\frac{\partial L}{\partial W}=G^{\top}X,\qquad \frac{\partial L}{\partial b}=\sum_{n}G_{n,:},\qquad \frac{\partial L}{\partial X}=G\,W\]")
    render(K2, "3-turetme", g, math=True)
    t = '<div class="baslik">Ölçüm: sayısal gradyan denetimi ve tam Jacobian belleği</div>'
    t += '<div class="yaz">Linear → ReLU → Linear, N = 5, 4 → 6 → 3; float64, merkezi fark, h = 10⁻⁶. CPU, NumPy 2.5.5.</div>'
    t += '<table class="t"><tr><th>Parametre</th><th>Şekil</th><th>Göreli hata</th></tr>'
    for a_, b_, c_ in [("l1.W","(6, 4)","1,75e-10"),("l1.b","(6,)","6,99e-11"),("l2.W","(3, 6)","1,43e-10"),("l2.b","(3,)","1,23e-10")]:
        t += f'<tr><td class="s">{a_}</td><td class="s">{b_}</td><td class="s">{c_}</td></tr>'
    t += '</table><div class="yaz">Tam Jacobian ile W karşılaştırması (float32)</div>'
    t += '<table class="t"><tr><th>N</th><th>D_in = D_out</th><th>Jacobian elemanı</th><th>Jacobian</th><th>W</th></tr>'
    for r_ in [("64","1024","4.294.967.296","16,0 GiB","4,0 MiB"),("256","4096","1.099.511.627.776","4096,0 GiB","64,0 MiB")]:
        t += "<tr>" + "".join(f'<td class="s">{x}</td>' for x in r_) + "</tr>"
    t += "</table>"
    render(K2, "4-olcum", t)

# ---------------------------------------------------------------- YAZI 3
K3 = "03-softmax-capraz-entropi"
def yazi3():
    render(K3, "1-kapak", figur("0007", 1, "Gradyan tahmin eksi hedeftir: z = (2; 1; 0,1), doğru sınıf 1"))
    render(K3, "2-sezgi", figur("0007", 0, "Softmax'ın Jacobian'ı: köşegen pozitif, köşegen dışı negatif, satır toplamı 0"))
    g = '<div class="baslik">Softmax ve çapraz entropi birleşince: ∂L/∂z = p − y</div>'
    g += adim(1, r"Softmax Jacobian'ı (\(S=\sum_k e^{z_k}\), \(p_i=e^{z_i}/S\))", "Bölüm türevi kuralı; i = j ve i ≠ j ayrı alınır.",
              r"\[\frac{\partial p_i}{\partial z_i}=\frac{e^{z_i}S-e^{z_i}e^{z_i}}{S^2}=p_i(1-p_i),\qquad \frac{\partial p_i}{\partial z_j}=\frac{-e^{z_i}e^{z_j}}{S^2}=-p_ip_j\ (i\neq j)\]")
    g += adim(2, "Kaybın p'ye türevi", r"\(L=-\sum_i y_i\ln p_i\)",
              r"\[\frac{\partial L}{\partial p_i}=-\frac{y_i}{p_i}\]")
    g += adim(3, "Zincir kuralı: toplamı i = j ve i ≠ j diye böl", r"\(\sum_i y_i=1\) olduğundan \(\sum_{i\neq j}y_i=1-y_j\).",
              r"\[\frac{\partial L}{\partial z_j}=\underbrace{\Bigl(-\frac{y_j}{p_j}\Bigr)p_j(1-p_j)}_{-y_j+y_jp_j}+\underbrace{\sum_{i\neq j}\Bigl(-\frac{y_i}{p_i}\Bigr)(-p_ip_j)}_{p_j(1-y_j)}\]")
    g += adim(4, r"Topla: \(y_jp_j\) terimleri birbirini götürür", r"\(1/p_i\) bölmeleri \(p_i\) çarpanıyla sadeleşti.",
              r"\[\frac{\partial L}{\partial z_j}=-y_j+y_jp_j+p_j-p_jy_j=p_j-y_j\]")
    g += sonuc("Sonuç", r"\[\frac{\partial L}{\partial z}=p-y\]")
    render(K3, "3-turetme", g, math=True)
    render(K3, "4-olcum", figur("0007", 2, "Doğru etiket y = 1: çapraz entropi ve sigmoid + MSE gradyanı, logit z'ye göre"))

if __name__ == "__main__":
    hedef = sys.argv[1] if len(sys.argv) > 1 else ""
    for ad, f in (("01", yazi1), ("02", yazi2), ("03", yazi3)):
        if hedef in ("", ad):
            f()
