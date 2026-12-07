# Dersi Medium yazısına dönüştürür (kural: YAZI-PLANI.md). Varsayılan: ders başına tek yazı (parca-1.*);
#   --bol ile eski düzen (2-4 parça; 3.01-3.03 bu düzende yayımlandı).
# Kullanım (asama-3 klasöründen):
#   .venv\Scripts\python.exe yazilar\donustur.py lessons\0001-noron-ve-dogrusal-katman.html
#   ... --denetle      ders ile üretilen parçaları karşılaştırır (başlık, şekil, kod, soru, sayı)
#   ... --onizleme     parçaları 700 px Medium sütununda PNG'ye çevirir
#   ... --gorselsiz    PNG üretmeden yalnız metin dosyalarını yazar
#   ... --cikti KLASOR çıktıyı yazilar\dersler\<ders> yerine KLASOR'e yazar (elle.json oradan okunur)
#   .venv\Scripts\python.exe yazilar\donustur.py --modul 3.1 [--denetle] [--gorselsiz]
#                      modül kipi: modülün bütün konuları tek yazı -> yazilar\moduller\3.1\yazi.{html,md}
# Çıktı: yazilar\dersler\<aşama.ders>\{parca-N.html, parca-N.md, gorsel\*.png, gist\*, donusum-raporu.txt}
# Elle yazılan metinler: yazilar\dersler\<aşama.ders>\elle.json (betik bu dosyaya yazmaz).
# Gist: dersteki her <pre> (8 satır ve üstü) gist\ altına dosya olur; parçada yalnız Gist adresi (ya da GIST:<dosya>
#   yer tutucusu) durur. Adresleri gist\gistler.json içine elle yaz; betik yeniden çalışınca yerine koyar.
# Yayın haritası: yazilar\yayin.json  {"3.01": {"1": "<Medium adresi>", "2": "..."}}  (gezinme bağlantıları)
import argparse, hashlib, html, json, math, os, re, shutil, struct, subprocess, sys, tempfile
from collections import Counter
from html.parser import HTMLParser

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # asama-3
# --modul N.M verilince kök asama-N olur (dersler, MUFREDAT.md, yazilar/ oradan); ortak CSS asama-3/assets'te kalır
CSS_KOK = KOK
_mm = re.search(r"--modul[= ]+(\d+)\.", " ".join(sys.argv[1:]))
if _mm: KOK = os.path.join(os.path.dirname(KOK), f"asama-{_mm.group(1)}")
ASAMA_NO = int(re.search(r"asama-(\d+)$", KOK.replace("\\", "/")).group(1))


def asama_adi():
    """MUFREDAT.md başlığındaki aşama adı (3: "Derin öğrenme çekirdeği")."""
    ilk = open(os.path.join(KOK, "MUFREDAT.md"), encoding="utf-8").readline()
    return re.sub(r"^#\s*Aşama\s+\d+\s*(?:müfredatı)?\s*[—-]\s*", "", ilk).strip()
YAZI = os.path.join(KOK, "yazilar")
_CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
# Edge 158 başsız kipte boş çıktı veriyor (2026-12-07); Chrome varsa o kullanılır
EDGE = _CHROME if os.path.exists(_CHROME) else r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
MJ = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js"
DEPO = "https://github.com/rose-omer/ml-yol-haritasi"
SERI = "Derin Öğrenme"
HEDEF_DK = 15          # parça üst sınırı (dakika; yalnız --bol ile)
BOL = [False]          # False: ders tek yazı (2026-11-30 kararı, 3.04 ve sonrası); True: --bol ile eski parça düzeni
DK_KELIME = 200        # dakikada kelime
GORSEL_SN = 12         # görsel başına saniye
INLINE_KOD = True      # satır içi kod <code> olarak yazılır (planda yok; AKTARMA.md'ye bak)
NBSP = "\u00a0"
DIZIN_URL = f"https://rose-omer.github.io/ml-yol-haritasi/asama-{ASAMA_NO}/index.html"
BASLIK_MAX = 100       # Medium \u00f6nizleme ba\u015fl\u0131\u011f\u0131 \u00fcst s\u0131n\u0131r\u0131
KISA_KOD = 8           # bundan az sat\u0131rl\u0131 <pre> Gist olmaz; sat\u0131r i\u00e7i <code> sat\u0131rlar\u0131 olur
CIKTI_UST = [None]     # --cikti ile verilen klas\u00f6r
GISTURL = {}           # gist dosya ad\u0131 -> adres (gistler.json)
YAYIN = {}             # yayin.json
KAPANIS = "Tak\u0131ld\u0131\u011f\u0131n ad\u0131m\u0131 yorumlara yaz; ders numaras\u0131n\u0131 ve ad\u0131m\u0131 belirt."
ON_ISLE = [None]       # mod\u00fcl kipi: ders kayna\u011f\u0131na uygulanan d\u00f6n\u00fc\u015f\u00fcm (konu g\u00f6ndermeleri)
DOSYA_ONEK = [""]      # mod\u00fcl kipi: g\u00f6rsel ad\u0131 \u00f6neki ("k1-")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# =========================================================== DOM
class Node:
    def __init__(self, tag, attrs):
        self.tag, self.a, self.kids = tag, dict(attrs), []

    def cls(self):
        return (self.a.get("class") or "").split()


VOID = {"br", "hr", "img", "meta", "link", "input"}


class _P(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root", []); self.st = [self.root]

    def handle_starttag(self, tag, attrs):
        n = Node(tag, attrs); self.st[-1].kids.append(n)
        if tag not in VOID:
            self.st.append(n)

    def handle_startendtag(self, tag, attrs):
        self.st[-1].kids.append(Node(tag, attrs))

    def handle_endtag(self, tag):
        for i in range(len(self.st) - 1, 0, -1):
            if self.st[i].tag == tag:
                del self.st[i:]; break

    def handle_data(self, d):
        self.st[-1].kids.append(d)


def parse_html(s):
    p = _P(); p.feed(s); p.close(); return p.root


def text_of(n):
    if isinstance(n, str):
        return n
    return "".join(text_of(k) for k in n.kids)


def find_all(n, tag=None, cls=None):
    out = []
    for k in n.kids:
        if isinstance(k, Node):
            if (tag is None or k.tag == tag) and (cls is None or cls in k.cls()):
                out.append(k)
            out += find_all(k, tag, cls)
    return out


def blok_ayrinti(n):
    """Düğüm <details>/<li> ise ya da <details> içeriyorsa ve içinde <pre>/<table> varsa doğru (alıştırma "Cevap"ı; satır içi düzleşmez)."""
    if n.tag == "li" and (find_all(n, "pre") or find_all(n, "table")): return True      # madde içindeki pre/tablo da düzleşmez
    return any(find_all(d, "pre") or find_all(d, "table") for d in ([n] if n.tag == "details" else []) + find_all(n, "details"))


def hatirla_say(dom):
    """"Önce hatırla" bölümündeki <details> sayısı (alıştırma içindeki "Cevap" ayrıntıları sayılmaz)."""
    return sum(len(find_all(x, "details")) for x in find_all(dom, "section") if x.a.get("id") == "hatirla")


def ser(kids):
    """Düğümleri MathJax sayfasına koymak için HTML'e çevirir (TeX olduğu gibi kalır)."""
    out = ""
    for k in kids:
        if isinstance(k, str):
            out += html.escape(k, quote=False)
        elif k.tag == "br":
            out += "<br>"
        else:
            at = "".join(f' {a}="{html.escape(v)}"' for a, v in k.a.items() if a in ("href",))
            out += f"<{k.tag}{at}>{ser(k.kids)}</{k.tag}>"
    return out


# =========================================================== TeX -> Unicode
class Unconv(Exception):
    pass


GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ",
         "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
         "xi": "ξ", "pi": "π", "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "varsigma": "ς", "tau": "τ", "upsilon": "υ",
         "phi": "ϕ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω"}
GREEK_BUYUK = {"Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ",
               "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω"}
# ad -> (metin, tür)   tür: ord bin tight rel op open close punct
SYM = {"cdot": ("·", "tight"), "times": ("×", "tight"), "circ": ("∘", "tight"), "ast": ("∗", "tight"),
       "odot": ("⊙", "tight"), "otimes": ("⊗", "tight"), "oplus": ("⊕", "bin"),
       "pm": ("±", "bin"), "mp": ("∓", "bin"), "div": ("÷", "bin"), "setminus": ("∖", "bin"),
       "cap": ("∩", "bin"), "cup": ("∪", "bin"), "land": ("∧", "bin"), "lor": ("∨", "bin"),
       "le": ("≤", "rel"), "leq": ("≤", "rel"), "ge": ("≥", "rel"), "geq": ("≥", "rel"),
       "ne": ("≠", "rel"), "neq": ("≠", "rel"), "approx": ("≈", "rel"), "sim": ("∼", "rel"),
       "simeq": ("≃", "rel"), "equiv": ("≡", "rel"), "in": ("∈", "rel"), "notin": ("∉", "rel"),
       "subset": ("⊂", "rel"), "subseteq": ("⊆", "rel"), "supset": ("⊃", "rel"),
       "to": ("→", "rel"), "rightarrow": ("→", "rel"), "leftarrow": ("←", "rel"), "gets": ("←", "rel"),
       "Rightarrow": ("⇒", "rel"), "Leftarrow": ("⇐", "rel"), "Longrightarrow": ("⇒", "rel"),
       "Longleftrightarrow": ("⇔", "rel"), "Leftrightarrow": ("⇔", "rel"), "iff": ("⇔", "rel"),
       "leftrightarrow": ("↔", "rel"), "mapsto": ("↦", "rel"), "propto": ("∝", "rel"), "ll": ("≪", "rel"),
       "gg": ("≫", "rel"), "mid": ("|", "rel"), "perp": ("⊥", "rel"),
       "partial": ("∂", "ord"), "nabla": ("∇", "ord"), "infty": ("∞", "ord"), "ell": ("ℓ", "ord"),
       "dots": ("…", "ord"), "ldots": ("…", "ord"), "cdots": ("⋯", "tight"), "vdots": ("⋮", "ord"),
       "forall": ("∀", "ord"), "exists": ("∃", "ord"), "emptyset": ("∅", "ord"), "neg": ("¬", "ord"),
       "prime": ("′", "ord"), "top": ("⊤", "ord"), "angle": ("∠", "ord"), "degree": ("°", "ord"),
       "sum": ("Σ", "op"), "prod": ("∏", "op"), "int": ("∫", "op"),
       "lVert": ("‖", "ord"), "rVert": ("‖", "ord"), "lvert": ("|", "ord"), "rvert": ("|", "ord"),
       "vert": ("|", "ord"), "Vert": ("‖", "ord"), "|": ("‖", "ord"), "{": ("{", "open"), "}": ("}", "close"),
       "langle": ("⟨", "open"), "rangle": ("⟩", "close"), "lfloor": ("⌊", "open"), "rfloor": ("⌋", "close"),
       "lceil": ("⌈", "open"), "rceil": ("⌉", "close"), "%": ("%", "ord"), "&": ("&", "ord"), "_": ("_", "ord"),
       "#": ("#", "ord"), "$": ("$", "ord")}
FUNC = {"ln", "log", "exp", "max", "min", "sin", "cos", "tan", "tanh", "sinh", "cosh", "sign", "arg", "argmax",
        "argmin", "lim", "sup", "inf", "det", "dim", "ker", "softmax", "relu", "arctan", "arcsin", "arccos"}
BB = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ", "E": "𝔼", "P": "ℙ", "1": "𝟙"}
CAL = {"L": "ℒ", "N": "𝒩", "D": "𝒟", "O": "𝒪", "H": "ℋ", "F": "ℱ", "X": "𝒳", "Y": "𝒴"}
ACCENT = {"hat": "\u0302", "widehat": "\u0302", "bar": "\u0304", "overline": "\u0304", "tilde": "\u0303",
          "widetilde": "\u0303", "vec": "\u20d7", "dot": "\u0307", "ddot": "\u0308"}
SUP = dict(zip("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾"))
SUP.update(zip("abcdefghijklmnoprstuvwxyz", "ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ"))
SUP.update({"∘": "°"})      # ^\circ -> °
SUP.update({"A": "ᴬ", "B": "ᴮ", "D": "ᴰ", "E": "ᴱ", "G": "ᴳ", "H": "ᴴ", "I": "ᴵ", "J": "ᴶ", "K": "ᴷ", "L": "ᴸ",
            "M": "ᴹ", "N": "ᴺ", "O": "ᴼ", "P": "ᴾ", "R": "ᴿ", "T": "ᵀ", "U": "ᵁ", "V": "ⱽ", "W": "ᵂ",
            "−": "⁻", "⊤": "ᵀ", "∗": "*", "*": "*", "×": "ˣ"})
SUB = dict(zip("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎"))
SUB.update({"−": "₋", "a": "ₐ", "e": "ₑ", "h": "ₕ", "i": "ᵢ", "j": "ⱼ", "k": "ₖ", "l": "ₗ", "m": "ₘ", "n": "ₙ",
            "o": "ₒ", "p": "ₚ", "r": "ᵣ", "s": "ₛ", "t": "ₜ", "u": "ᵤ", "v": "ᵥ", "x": "ₓ",
            "β": "ᵦ", "γ": "ᵧ", "ρ": "ᵨ", "φ": "ᵩ", "χ": "ᵪ"})
SCRIPT_REV = {v: k for k, v in list(SUP.items()) + list(SUB.items()) if k.isdigit()}

YEDEK = [0]    # son çeviride Unicode karşılığı olmayan alt/üst simge çıktı mı
KOD = [False]  # True: simgeler düz ASCII (x_D, R^(D_in)); satır içi <code> için

_TOK = re.compile(r"\\[A-Za-z]+|\\[^A-Za-z]|\s+|[^\s\\]", re.S)


def _map(s, tab):
    out = []
    for ch in s:
        if ch not in tab:
            return None
        out.append(tab[ch])
    return "".join(out)


class _TP:
    def __init__(self, tex):
        self.t = _TOK.findall(tex); self.i = 0; self.son = None   # son: aynı gruptaki önceki öğenin türü

    _CARPAN = set(GREEK) | set(GREEK_BUYUK) | FUNC | {
        "frac", "dfrac", "tfrac", "sqrt", "mathbf", "boldsymbol", "bm", "mathrm", "text", "mathbb", "mathcal",
        "operatorname", "left", "bigl", "Bigl", "big", "Big", "sum", "prod", "int", "partial", "nabla", "ell",
        "hat", "bar", "tilde", "vec", "dot", "widehat", "overline", "lVert", "lvert", "langle"}

    def _yan_carpan(self):
        """Sonraki öğe yan yana çarpan mı (harf, sayı, '(' , üs, \\sum, \\frac ...)? İnce boşluklar atlanır."""
        j = self.i
        while j < len(self.t) and (self.t[j].isspace() or self.t[j] in ("\\,", "\\;", "\\:", "\\!", "\\ ")): j += 1
        if j >= len(self.t): return False
        x = self.t[j]
        if x in ("(", "[", "^", "{") or x.isalnum(): return True
        return x.startswith("\\") and x[1:] in self._CARPAN

    def peek(self):
        while self.i < len(self.t) and self.t[self.i].isspace():
            self.i += 1
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        p = self.peek()
        if p is None:
            raise Unconv("beklenmedik son")
        self.i += 1
        return p

    def raw_group(self):
        if self.next() != "{":
            raise Unconv("{ bekleniyordu")
        d, out = 1, ""
        while True:
            if self.i >= len(self.t):
                raise Unconv("kapanmayan {")
            x = self.t[self.i]; self.i += 1
            if x == "{": d += 1
            elif x == "}":
                d -= 1
                if d == 0: return out
            out += " " if x.isspace() else x

    def seq(self, end=None):
        ps = []; dis = self.son; self.son = None
        while True:
            p = self.peek()
            if p is None:
                if end: raise Unconv("kapanmayan grup")
                self.son = dis; return ps
            if p == end:
                self.next(); self.son = dis; return ps
            ps += self.item()
            self.son = next((k for t, k, s in reversed(ps) if k not in ("thin", "sp")), None)

    def arg(self):
        if self.peek() == "{":
            self.next(); return self.seq("}")
        return self.atom()

    def item(self):
        ps = self.atom(); sub = sup = None
        while self.peek() in ("^", "_"):
            op = self.next(); a = self.arg()
            if op == "^": sup = a
            else: sub = a
        sc = []
        if sub is not None: sc += self.script(sub, "sub")
        if sup is not None: sc += self.script(sup, "sup")
        if sc and len(ps) == 1 and ps[0][1] in ("op", "fn") and all(len(x[0]) and x[0][0] not in "^_(" for x in sc):
            return [(ps[0][0] + "".join(x[0] for x in sc), ps[0][1], ps[0][2])]
        return ps + sc

    def script(self, arg, kind):
        plain = "".join(p[0] for p in arg if p[1] not in ("sp", "thin"))
        if KOD[0]:
            plain = plain.replace("⊤", "T").replace("∗", "*")
            if plain in ("*", "∘"): return [("*" if plain == "*" else "°", "ord", None)]
            if len(plain) > 12: raise Unconv(f"simge uzun: {plain}")
            op = "_" if kind == "sub" else "^"
            if plain.isalnum() and len(plain) <= 3: return [(op + plain, "ord", None), ("", "thin", None)]
            return [(op + "(" + plain + ")", "ord", None), ("", "thin", None)]
        if kind == "sub":
            m = _map(plain, SUB)
            if m is not None: return [(m, "ord", None)]
            if len(plain) > 12: raise Unconv(f"alt simge uzun: {plain}")
            YEDEK[0] += 1
            if len(arg) == 1 and plain.isalnum(): return [("_", "ord", None)] + arg + [("", "thin", None)]
            return [("_(", "ord", None)] + arg + [(")", "close", None)]
        m = _map(plain, SUP)
        if m is not None: return [(m, "ord", None)]
        if len(plain) > 12: raise Unconv(f"üst simge uzun: {plain}")
        YEDEK[0] += 1
        return [("^(", "ord", None)] + arg + [(")", "close", None)]

    def atom(self):
        x = self.next()
        if x == "{":
            j = self.i
            while j < len(self.t) and self.t[j].isspace(): j += 1
            if j + 1 < len(self.t) and self.t[j] == "," and self.t[j + 1] == "}":
                self.i = j + 2; return [(",", "ord", None)]
            return self.seq("}")
        if x == "}": raise Unconv("fazladan }")
        if x == "'": return [("′", "ord", None)]
        if x.startswith("\\"): return self.cmd(x[1:])
        if x.isalpha(): return [(x, "ord", "em")]
        if x.isdigit() or x == ".": return [(x, "ord", None)]
        if x in ",;:": return [(x, "punct", None)]
        if x in "([": return [(x, "open", None)]
        if x in ")]": return [(x, "close", None)]
        if x in "=<>": return [(x, "rel", None)]
        if x == "+": return [("+", "bin", None)]
        if x == "-": return [("−", "bin", None)]
        if x == "~": return [(NBSP, "sp", None)]
        if x == "&": raise Unconv("tablo hizası")
        return [(x, "ord", None)]

    def cmd(self, c):
        if c in GREEK: return [(GREEK[c], "ord", "em")]
        if c in GREEK_BUYUK: return [(GREEK_BUYUK[c], "ord", None)]
        if c in SYM:
            t, k = SYM[c]; return [(t, k, None)]
        if c in FUNC: return [(c, "fn", None)]
        if c in ("left", "right", "bigl", "bigr", "Bigl", "Bigr", "big", "Big"):
            if self.peek() == ".": self.next()
            return []
        if c == " ": return [(" ", "sp", None)]
        if c in (",", ";", ":", "!"): return [("", "thin", None)]
        if c in ("quad", "qquad"): return [("\u2003", "sp", None)]
        if c in ("text", "mathrm", "textrm", "mbox"):
            r = self.raw_group()
            return [(r, "ord", None)]
        if c == "operatorname":
            if self.peek() == "*": self.next()
            return [(self.raw_group().strip(), "fn", None)]
        if c in ("mathbf", "boldsymbol", "bm", "textbf"):
            return [(t, k, "b" if s in ("em", "b") or t.isdigit() else s) for t, k, s in self.arg()]
        if c == "mathbb":
            r = self.raw_group().strip()
            if r not in BB: raise Unconv(f"\\mathbb{{{r}}}")
            return [(BB[r], "ord", None)]
        if c == "mathcal":
            r = self.raw_group().strip()
            if r not in CAL: raise Unconv(f"\\mathcal{{{r}}}")
            return [(CAL[r], "ord", None)]
        if c in ACCENT:
            a = self.arg()
            if len(a) == 1 and len(a[0][0]) == 1:
                return [(a[0][0] + ACCENT[c], "ord", a[0][2])]
            raise Unconv(f"\\{c} çok harfli")
        if c == "sqrt":
            if self.peek() == "[": raise Unconv("\\sqrt[n]")
            a = self.arg()
            if len(a) == 1 and len(a[0][0]) == 1: return [("√", "ord", None)] + a
            return [("√(", "ord", None)] + a + [(")", "close", None)]
        if c in ("frac", "dfrac", "tfrac"):
            once = self.son
            n, d = self.arg(), self.arg()
            # pay ya da payda çok terimliyse ya da "/" içeriyorsa paranteze girer: (a + b)/c, a/(b/c)
            def basit(p): return not any(k in ("bin", "rel", "sp") or " " in t or "/" in t for t, k, s in p)
            def sar(p): return p if basit(p) else [("(", "open", None)] + p + [(")", "close", None)]
            kes = sar(n) + [("/", "ord", None)] + sar(d)
            # kesrin tamamı: fonksiyondan sonra (ln(a/b)) ya da yanına çarpan/üs geliyorsa ((1/N)(P − Y), (1/N) Σ) parantez
            if once == "fn" or self._yan_carpan():
                kes = [("(", "open", None)] + kes + [(")", "close", None)]
            return kes
        raise Unconv(f"komut \\{c}")


def _birlestir(ps):
    out = []; n = len(ps)
    def sp(): out.append((" ", None))
    for i, (t, k, s) in enumerate(ps):
        prev = ps[i - 1][1] if i else None
        nxt = ps[i + 1][1] if i + 1 < n else None
        if k == "rel":
            sp(); out.append((t, s)); sp()
        elif k == "bin":
            if prev in ("ord", "close", "thin") and nxt is not None:
                sp(); out.append((t, s)); sp()
            else:
                out.append((t, s))
        elif k == "punct":
            out.append((t, s))
            if nxt not in (None, "close"): sp()
        elif k in ("fn", "op"):
            # önceki öğe bir sözcük/sayı ise ayır ("1/N Σ_n"); sonraki simge (_n, ^2) ise bitişik bırak
            if prev in ("ord", "close") and i and (ps[i - 1][0][-1:].isalnum() or ps[i - 1][0][-1:] == ")"): sp()
            out.append((t, s))
            if nxt in ("ord", "fn", "op") and not ps[i + 1][0].startswith(("_", "^")): sp()
        elif k == "thin":
            a = ps[i - 1][0][-1:] if i else ""; b = ps[i + 1][0][:1] if i + 1 < n else ""
            if a.isdigit() and b.isdigit(): out.append((NBSP, None))
            elif i and i + 1 < n and prev in ("ord", "close") and nxt in ("ord", "open", "fn", "op"):
                if b.isalnum() or b in "(√Σ∏∫": sp()
        elif k == "sp":
            out.append((t, None))
        else:
            out.append((t, s))
    res = []
    for t, s in out:
        if res and res[-1][1] == s: res[-1] = (res[-1][0] + t, s)
        else: res.append((t, s))
    # boşluk temizliği
    res = [(re.sub(r" {2,}", " ", t), s) for t, s in res]
    j = []
    for t, s in res:
        if j and j[-1][1] is None and s is None: j[-1] = (re.sub(r" {2,}", " ", j[-1][0] + t), None)
        else: j.append((t, s))
    if j and j[0][1] is None: j[0] = (j[0][0].lstrip(" "), None)
    if j and j[-1][1] is None: j[-1] = (j[-1][0].rstrip(" "), None)
    return [x for x in j if x[0]]


def tex2tok(tex):
    ps = _TP(tex).seq()
    out = []
    for t, s in _birlestir(ps):
        out.append(("em", [("t", t)]) if s == "em" else ("b", [("t", t)]) if s == "b" else ("t", t))
    return out


# =========================================================== satır içi belirteçler
# belirteç: ("t",s) ("em",[..]) ("b",[..]) ("code",s) ("a",href,[..]) ("mark",tex)
ELLE = {"parcalar": {}, "satir_ici": {}, "baglantilar": {}}
ST = {"toplam": 0, "oto": 0, "elle": 0}


class _Mini(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = []; self.st = [self.root]; self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs))); self.st.append([])

    def handle_endtag(self, tag):
        if not self.tags: return
        t, at = self.tags.pop(); kids = self.st.pop()
        tok = ({"em": ("em", kids), "i": ("em", kids), "strong": ("b", kids), "b": ("b", kids),
                "a": ("a", at.get("href", ""), kids)}.get(t))
        if t == "code": tok = ("code", "".join(x[1] for x in kids if x[0] == "t"))
        self.st[-1].extend([tok] if tok else kids)

    def handle_data(self, d):
        self.st[-1].append(("t", d))


def mini(s):
    p = _Mini(); p.feed(s); p.close(); return p.root


def math_tokens(tex):
    ST["toplam"] += 1
    t = re.sub(r"\s+", " ", tex.strip())
    if t in ELLE["satir_ici"]:
        ST["elle"] += 1; return mini(ELLE["satir_ici"][t])
    try:
        YEDEK[0] = 0; KOD[0] = False
        r = tex2tok(t); ST["oto"] += 1
        if YEDEK[0]:
            # tek kural: Unicode alt/üst simge yoksa formül <code> içinde düz ASCII simgeyle yazılır
            KOD[0] = True
            try: r = [("code", t_plain(tex2tok(t)))]
            finally: KOD[0] = False
            ST["yedek"] = ST.get("yedek", 0) + 1; ST.setdefault("yedek_liste", {})[t] = r[0][1]
        return r
    except Unconv:
        return [("mark", t)]


MATH_RE = re.compile(r"\\\((.+?)\\\)", re.S)


def inl(kids):
    out = []
    for k in kids:
        if isinstance(k, str):
            pos = 0
            for m in MATH_RE.finditer(k):
                if m.start() > pos: out.append(("t", re.sub(r"\s+", " ", k[pos:m.start()])))
                out += math_tokens(m.group(1)); pos = m.end()
            if pos < len(k): out.append(("t", re.sub(r"\s+", " ", k[pos:])))
        elif k.tag in ("strong", "b"): out.append(("b", inl(k.kids)))
        elif k.tag in ("em", "i"): out.append(("em", inl(k.kids)))
        elif k.tag == "code": out.append(("code", text_of(k)))
        elif k.tag == "a": out.append(("a", k.a.get("href", ""), inl(k.kids)))
        elif k.tag == "br": out.append(("t", " "))
        elif k.tag == "span" and "etiket" in k.cls(): continue
        elif k.tag == "details":      # alıştırma maddesindeki "Cevap" ayrıntısı: kalın başlık + metin
            sm = [x for x in k.kids if isinstance(x, Node) and x.tag == "summary"]
            if sm: out += [("b", strip_ends(inl(sm[0].kids)) + [("t", ":")]), ("t", " ")]
            out += inl([x for x in k.kids if not (sm and x is sm[0])])
        else: out += inl(k.kids)
    return norm(out)


def norm(toks):
    """Bitişik metinleri birleştirir, uç boşlukları ayıklamaz (üst katman ayıklar)."""
    out = []
    for t in toks:
        if t[0] == "t":
            if not t[1]: continue
            if out and out[-1][0] == "t": out[-1] = ("t", out[-1][1] + t[1]); continue
        out.append(t)
    return out


def strip_ends(toks):
    toks = list(toks)
    if toks and toks[0][0] == "t": toks[0] = ("t", toks[0][1].lstrip())
    if toks and toks[-1][0] == "t": toks[-1] = ("t", toks[-1][1].rstrip())
    return [t for t in toks if not (t[0] == "t" and not t[1])]


def esc(s): return html.escape(s, quote=False)
def esca(s): return html.escape(re.sub(r"\s+", " ", s), quote=True)


def t_html(toks):
    o = []
    for t in toks:
        k = t[0]
        if k == "t": o.append(esc(t[1]))
        elif k == "em": o.append("<em>" + t_html(t[1]) + "</em>")
        elif k == "b": o.append("<strong>" + t_html(t[1]) + "</strong>")
        elif k == "code": o.append(("<code>" + esc(t[1]) + "</code>") if INLINE_KOD else esc(t[1]))
        elif k == "a": o.append(f'<a href="{esca(t[1])}">' + t_html(t[2]) + "</a>")
        elif k == "mark": o.append(f'<mark data-tex="{esca(t[1])}">{esc(t[1])}</mark>')
    return "".join(o)


def _mdesc(s): return re.sub(r"([*_`])", r"\\\1", s)


def t_md(toks):
    o = []
    for t in toks:
        k = t[0]
        if k == "t": o.append(_mdesc(t[1]))
        elif k == "em":
            x = t_md(t[1]); o.append(f"*{x}*" if x.strip() else x)
        elif k == "b": o.append("**" + t_md(t[1]) + "**")
        elif k == "code": o.append("`" + t[1] + "`")
        elif k == "a": o.append(f"[{t_md(t[2])}]({t[1]})")
        elif k == "mark": o.append(f"‹TeX: {t[1]}›")
    return "".join(o)


def t_plain(toks):
    o = []
    for t in toks:
        k = t[0]
        if k == "t": o.append(t[1])
        elif k in ("em", "b"): o.append(t_plain(t[1]))
        elif k == "code": o.append(t[1])
        elif k == "a": o.append(t_plain(t[2]))
        elif k == "mark": o.append(t[1])
    return "".join(o)


def marks_of(toks):
    o = []
    for t in toks:
        if t[0] == "mark": o.append(t[1])
        elif t[0] in ("em", "b"): o += marks_of(t[1])
        elif t[0] == "a": o += marks_of(t[2])
    return o


# =========================================================== ders ayrıştırma
def formul_lt(s):
    """<pre>/<code>/<script>/<style> dışındaki \\( \\) ve \\[ \\] içinde, etiket başlatmayan "<" işaretini \\lt yapar."""
    parca = re.split(r"(<(?:pre|script|style|code)\b.*?</(?:pre|script|style|code)>)", s, flags=re.S)
    lt = lambda m: re.sub(r"<(?![a-zA-Z/!])", lambda _: "\\lt ", m.group(0))
    return "".join(p if i % 2 else re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)", lt, p, flags=re.S) for i, p in enumerate(parca))


def img_svg(s, kl):
    """Dersteki <img src="x.png" alt=...> öğesini, PNG'yi gömen bir <svg>'ye çevirir; sonrası SVG şekliyle aynı yoldan gider."""
    import base64
    s = re.sub(r"</?picture\b[^>]*>|<source\b[^>]*>", "", s)   # <picture>: yalnız açık tema <img> kalır
    # <figure> dışındaki çıplak <img> da şekil olur (Aşama 5 ve 7'nin bazı dersleri)
    s = "".join(p if p.startswith("<figure") else re.sub(r"<img\s[^>]*>", r"<figure>\g<0></figure>", p)
                for p in re.split(r"(<figure\b.*?</figure>)", s, flags=re.S))
    def cevir(m):
        src = re.search(r'src="([^"]+)"', m.group(0)); al = re.search(r'alt="([^"]*)"', m.group(0))
        yol = os.path.normpath(os.path.join(kl, src.group(1))) if src else ""
        if not os.path.isfile(yol): return m.group(0)
        veri = open(yol, "rb").read(); w, h = struct.unpack(">II", veri[16:24])
        tur = "image/png" if veri[1:4] == b"PNG" else "image/jpeg"
        return (f'<svg viewBox="0 0 {w} {h}" aria-label="{al.group(1) if al else ""}"><image width="{w}" height="{h}" '
                f'href="data:{tur};base64,{base64.b64encode(veri).decode()}"/></svg>')
    return re.sub(r"<img\s[^>]*>", cevir, s)


def svg_onar(svg):
    """Dersin SVG'sindeki bozuk nokta çiftlerini onarır (örnek: '55.6,24356.5,243' = '55.6,243 56.5,243').
    Dersin kendisi değişmez; yalnız PNG'ye giden kopya düzelir. Dönüş: (svg, onarılan nokta sayısı)."""
    n = [0]
    def fix(m):
        out = []
        for t in m.group(2).split():
            if t.count(",") == 2:
                a, mid, d = t.split(",")
                py = float(out[-1].split(",")[1]) if out else None
                en = None
                for i in range(1, len(mid)):
                    try: y1, x2 = float(mid[:i]), float(mid[i:])
                    except ValueError: continue
                    if not (0 < x2 - float(a) < 10): continue
                    sc = abs(y1 - py) if py is not None else 0
                    if en is None or sc < en[0]: en = (sc, mid[:i], mid[i:])
                if en:
                    out += [f"{a},{en[1]}", f"{en[2]},{d}"]; n[0] += 1; continue
            out.append(t)
        return m.group(1) + " ".join(out) + '"'
    return re.sub(r'(points=")([^"]*)"', fix, svg), n[0]


def kisa_pre(t):
    """8 satırdan kısa <pre> Gist olmaz."""
    return len([x for x in t.split("\n") if x.strip()]) < KISA_KOD


def link_ile_basliyor(toks):
    return bool(toks) and toks[0][0] == "a"


class Ders:
    def __init__(self, yol):
        self.yol = yol
        s = open(yol, encoding="utf-8").read()
        if ON_ISLE[0]: s = ON_ISLE[0](s)      # modül kipi: "Ders 4'te" -> "Konu 4'te" / "Ders 3.2'de"
        s = img_svg(s, os.path.dirname(os.path.abspath(yol)))     # <figure><img PNG> -> svg içinde <image> (Aşama 4+)
        s = formul_lt(s)                                           # formüldeki ham "<" ayrıştırıcıyı bozar
        # "Önce hatırla" cevabında <p> dışındaki ayrı satır formül (yalnız <p> okunur): satır içi formüllü <p> olur
        s = re.sub(r"(<details>.*?</details>)", lambda m: re.sub(r"(</p>|</summary>)(\s*)\\\[(.*?)\\\](\s*)(?=<p>|</details>)",
                   lambda f: f"{f.group(1)}{f.group(2)}<p>\\({f.group(3).strip()}\\)</p>{f.group(4)}", m.group(1), flags=re.S),
                   s, flags=re.S)
        self.svgs = []; self.svg_onarim = []
        for i, sv in enumerate(re.findall(r"<svg.*?</svg>", s, flags=re.S)):
            sv, n_on = svg_onar(sv)
            self.svgs.append(sv)
            if n_on: self.svg_onarim.append((i + 1, n_on))
        n = [0]
        def yer(m):
            n[0] += 1; return f'<svgref n="{n[0] - 1}"></svgref>'
        s2 = re.sub(r"<svg.*?</svg>", yer, s, flags=re.S)
        self.kaynak = s
        self.dom = parse_html(s2)
        self.no = int(re.match(r"(\d+)", os.path.basename(yol)).group(1))
        m = re.search(r"asama-(\d+)", KOK.replace("\\", "/"))
        self.asama = int(m.group(1)) if m else 3
        self.kod = f"{self.asama}.{self.no:02d}"
        h1 = find_all(self.dom, "h1")[0]
        self.baslik = text_of(h1).strip()
        kz = find_all(self.dom, "p", "kazanim")
        self.kazanim = strip_ends(inl(kz[0].kids)) if kz else []     # "Bu dersin sonunda: …" (parça 1'e girer)
        navs = find_all(self.dom, "nav")
        self.onceki = self.sonraki = None
        for nv in navs[:1]:
            for a in find_all(nv, "a"):
                tx = text_of(a).strip()
                if tx.startswith("←"): self.onceki = tx.lstrip("← ").strip()
                elif tx.endswith("→"): self.sonraki = tx.rstrip(" →").strip()
        self.cnt = Counter()
        self.bolumler = []          # (id, h2_tokens, bloklar)
        main = find_all(self.dom, "main")[0]
        # bölüm dışındaki kutular (ör. başlıktan sonraki "Not" kutusu) ilk gövde bölümünün başına girer
        ust = [k for k in main.kids if isinstance(k, Node) and k.tag == "div" and "kutu" in k.cls()]
        for sec in [k for k in main.kids if isinstance(k, Node) and k.tag == "section"]:
            sid = sec.a.get("id", "")
            h2 = [k for k in sec.kids if isinstance(k, Node) and k.tag == "h2"][0]
            rest = [k for k in sec.kids if k is not h2]
            bl = self.bolum_bloklari(sid, rest)
            if ust and sid not in ("hatirla", "sinav", "kaynak"): bl = self.bloklar(ust) + bl; ust = []
            self.bolumler.append((sid, strip_ends(inl(h2.kids)), bl))
        self._kodlar = []
        for sid, h2, bl in self.bolumler: self.adlandir(bl, h2)
        self.gist_adlandir()

    def gist_adlandir(self):
        """Her <pre> (>= KISA_KOD satır) için Gist dosya adı ve açıklaması verir (belge sırasıyla)."""
        ad = ELLE.get("gist_kisa_ad") or re.sub(r"^\d+-", "", os.path.splitext(os.path.basename(self.yol))[0])
        onek = f"ders-{self.asama}-{self.no:02d}-{ad}"
        eh = [(b, h) for b, h in self._kodlar if not kisa_pre(b["t"])]
        nk = sum(1 for b, h in eh if not b["cikti"]); nc = sum(1 for b, h in eh if b["cikti"])
        self.gistler = []; ik = ic = 0
        for b, h in self._kodlar: b["gist"] = None
        for b, h in eh:
            hm = t_plain(h or [])
            ht = re.sub(r"^Kod:\s*", "", hm).strip()
            ac = (ht + " kod" if ht else "kod") if hm.startswith("Kod") else ((hm + " kodu") if hm else "kod")
            if b["cikti"]:
                ic += 1; sfx = f"-{ic}" if nc > 1 else ""
                b["gist"] = f"{onek}{sfx}-cikti.txt"; ac += " çıktısı" + (f" ({ic})" if nc > 1 else "")
            else:
                ik += 1; sfx = f"-{ik}" if nk > 1 else ""
                b["gist"] = f"{onek}{sfx}.py"; ac += (f" ({ik})" if nk > 1 else "")
            self.gistler.append({"dosya": b["gist"], "aciklama": f"{SERI} {self.kod} — {self.baslik}: {ac}", "icerik": b["t"]})

    def adlandir(self, bl, h2=None):
        """Görsel dosya adları belge sırasıyla verilir (parça sınırından bağımsız, kararlı)."""
        for b in bl:
            k = b["k"]
            if k == "formul": b["dosya"] = self.dosya("form")
            elif k == "sekil": b["dosya"] = self.dosya("sek")
            elif k == "turetme": b["dosya"] = self.dosya("tur")
            elif k == "tablo" and b["resim"]: b["dosya"] = self.dosya("tab")
            elif k == "kod": self._kodlar.append((b, h2))
            elif k == "kutu": self.adlandir(b["bloklar"], h2)

    def dosya(self, onek):
        self.cnt[onek] += 1
        return f"{DOSYA_ONEK[0]}{onek}-{self.cnt[onek]:02d}"

    # ---- bölüm içeriği
    def bolum_bloklari(self, sid, kids):
        if sid == "hatirla": return self.hatirla(kids)
        if sid == "sinav": return self.sinav(kids)
        return self.bloklar(kids)

    def hatirla(self, kids):
        out = []
        for k in kids:
            if not isinstance(k, Node): continue
            if k.tag == "p":
                out.append({"k": "p", "t": strip_ends(inl(k.kids))})
            elif k.tag == "details":
                sm = [x for x in k.kids if isinstance(x, Node) and x.tag == "summary"][0]
                q = strip_ends(inl(sm.kids)); ref = ""
                if q and q[0][0] == "t":
                    # "Soru 1:" ya da "Soru 1 (Ders 3):" öneki atılır; ders göndermesi numaranın yanında kalır
                    m = re.match(r"Soru \d+\s*(\((?:Ders|Konu) [^)]*\))?\s*:\s*", q[0][1])
                    if m: ref = m.group(1) or ""; q[0] = ("t", q[0][1][m.end():])
                a = [strip_ends(inl(x.kids)) for x in k.kids if isinstance(x, Node) and x.tag == "p"]
                out.append({"k": "hatirla", "q": q, "a": a, "ref": ref})
        return out

    def sinav(self, kids):
        out = []; no = 0
        for k in kids:
            if not isinstance(k, Node): continue
            if k.tag == "p":
                t = strip_ends(inl(k.kids))
                out.append({"k": "p", "t": t, "sinav_giris": True})
            elif k.tag == "div" and "quiz" in k.cls():
                no += 1
                q = [x for x in k.kids if isinstance(x, Node) and "soru" in x.cls()][0]
                qt = strip_ends(inl(q.kids))
                if qt and qt[0][0] == "t": qt[0] = ("t", re.sub(r"^\d+\.\s*", "", qt[0][1]))
                opts = [strip_ends(inl(x.kids)) for x in k.kids if isinstance(x, Node) and x.tag == "button"]
                ac = [x for x in k.kids if isinstance(x, Node) and "aciklama" in x.cls()][0]
                out.append({"k": "soru", "no": no, "q": qt, "opts": opts, "dogru": int(k.a.get("data-dogru", 0)),
                            "acik": strip_ends(inl(ac.kids))})
        return out

    def bloklar(self, kids):
        out = []; buf = []; h3raw = [None]

        def flush():
            nonlocal buf
            if any((isinstance(x, Node) or x.strip()) for x in buf):
                t = strip_ends(inl(buf))
                if t: out.append({"k": "p", "t": t, "raw": ser(buf).strip()})
            buf = []

        for k in kids:
            if isinstance(k, str):
                pos = 0
                for m in re.finditer(r"\\\[(.+?)\\\]", k, re.S):
                    buf.append(k[pos:m.start()]); flush()
                    out.append({"k": "formul", "tex": re.sub(r"\s+", " ", m.group(1).strip())})
                    pos = m.end()
                buf.append(k[pos:]); continue
            tg = k.tag
            if tg in ("strong", "em", "code", "a", "br", "span"):
                if tg == "span" and "etiket" in k.cls(): continue
                buf.append(k); continue
            flush()
            if tg == "h3":
                out.append({"k": "h3", "t": strip_ends(inl(k.kids)), "raw": ser(k.kids)})
            elif tg == "details" and blok_ayrinti(k):
                # "Cevap" ayrıntısında pre/tablo var: kalın başlık, sonra içerik ayrı bloklar (dışarıdakilerle aynı yol)
                sm = [x for x in k.kids if isinstance(x, Node) and x.tag == "summary"]
                if sm:
                    bs = strip_ends(inl(sm[0].kids)) + [("t", ":")]
                    out.append({"k": "p", "t": [("b", bs)], "raw": "<strong>" + ser(sm[0].kids).strip() + ":</strong>"})
                out += self.bloklar([x for x in k.kids if not (sm and x is sm[0])])
            elif tg == "p":
                if re.match(r"\s*Takıldığın yeri Claude", text_of(k)):
                    out.append({"k": "p", "t": [("t", KAPANIS)], "raw": KAPANIS})   # Medium'da "Claude" yok
                else:
                    out += self.bloklar(k.kids)
            elif tg in ("ul", "ol"):
                items = [x for x in k.kids if isinstance(x, Node) and x.tag == "li"]
                if "adim" in k.cls() and not any(blok_ayrinti(x) for x in items):
                    steps = [{"t": strip_ends(inl(x.kids)), "raw": ser(x.kids)} for x in items]
                    out.append({"k": "adim", "steps": steps, "mat": any("\\(" in s["raw"] or "\\[" in s["raw"] for s in steps)})
                else:
                    grup = []
                    for x in items:
                        if "\\[" not in ser(x.kids) and not blok_ayrinti(x):
                            grup.append(strip_ends(inl(x.kids))); continue
                        # maddenin içindeki ayrı satır formül: madde metni, formül görseli, devam paragrafı
                        bl = self.bloklar(x.kids)
                        if bl and bl[0]["k"] == "p": grup.append(bl.pop(0)["t"])
                        if grup: out.append({"k": "list", "ord": tg == "ol", "items": grup}); grup = []
                        out += bl
                    if grup: out.append({"k": "list", "ord": tg == "ol", "items": grup})
            elif tg == "table":
                out.append(self.tablo(k))
            elif tg == "figure":
                ref = [x for x in k.kids if isinstance(x, Node) and x.tag == "svgref"][0]
                cap = [x for x in k.kids if isinstance(x, Node) and x.tag == "figcaption"]
                svg = self.svgs[int(ref.a["n"])]
                al = re.search(r'aria-label="([^"]*)"', svg)
                out.append({"k": "sekil", "svg": svg, "aria": html.unescape(al.group(1)) if al else "",
                            "cap": strip_ends(inl(cap[0].kids)) if cap else []})
            elif tg == "pre":
                out.append({"k": "kod", "t": text_of(k).rstrip("\n"), "cikti": "cikti" in k.cls()})
            elif tg == "div" and "kutu" in k.cls():
                et = [x for x in k.kids if isinstance(x, Node) and x.tag == "span" and "etiket" in x.cls()]
                tur = "ozet" if "ozet" in k.cls() else "uyari" if "uyari" in k.cls() else "duz"
                out.append({"k": "kutu", "tur": tur, "etiket": t_plain(strip_ends(inl(et[0].kids))) if et else "",
                            "bloklar": self.bloklar([x for x in k.kids if x not in et])})
            elif tg == "svgref":
                continue
            else:
                out += self.bloklar(k.kids)
        flush()
        # türetme kartı: sayı içeren adım listesi (+ hemen ardındaki özet kutusu)
        son = out
        out2 = []; i = 0; h3 = None
        while i < len(son):
            b = son[i]
            if b["k"] == "h3": h3 = b
            if b["k"] == "adim" and b["mat"]:
                sonuc = None
                if i + 1 < len(son) and son[i + 1]["k"] == "kutu" and son[i + 1]["tur"] == "ozet":
                    sonuc = son[i + 1]; i += 1
                out2.append({"k": "turetme", "steps": b["steps"], "sonuc": sonuc,
                             "baslik": re.sub(r"^\d+\.\s*", "", h3["raw"]) if h3 else "Türetme",
                             "baslik_t": h3["t"] if h3 else []})
            elif b["k"] == "adim":
                out2.append({"k": "list", "ord": True, "items": [s["t"] for s in b["steps"]]})
            else:
                out2.append(b)
            i += 1
        return out2

    def tablo(self, tb):
        rows = []
        for tr in find_all(tb, "tr"):
            rows.append([(c.tag, c) for c in tr.kids if isinstance(c, Node) and c.tag in ("th", "td")])
        head = [c for t, c in rows[0]] if rows and all(t == "th" for t, _ in rows[0]) else None
        body = rows[1:] if head else rows
        b = {"k": "tablo", "head": [(strip_ends(inl(c.kids)), ser(c.kids)) for c in head] if head else None,
             "rows": [[(strip_ends(inl(c.kids)), ser(c.kids), "code" in [x.tag for x in c.kids if isinstance(x, Node)])
                       for t, c in r] for r in body]}
        b["resim"] = True      # her tablo PNG görsel olur
        b["dosya"] = None
        return b


# =========================================================== blok -> öğe
# öğe: ("h",düzey,t) ("p",t) ("list",ordered,[t]) ("img",src,alt,altyazı|None) ("pre",s) ("bq",[öğe]) ("c",yorum)
def s_img(d): return f"gorsel/{d}.png"


def kelime(b):
    return len(re.findall(r"\w+", blok_metni(b)))


def blok_metni(b):
    k = b["k"]
    if k in ("h2", "h3", "p"): return t_plain(b["t"])
    if k == "list": return " ".join(t_plain(x) for x in b["items"])
    if k == "kod": return b["t"]
    if k == "sekil": return t_plain(b["cap"])
    if k == "hatirla": return t_plain(b["q"]) + " " + " ".join(t_plain(a) for a in b["a"])
    if k == "soru": return t_plain(b["q"]) + " " + " ".join(t_plain(o) for o in b["opts"]) + " " + t_plain(b["acik"])
    if k == "kutu": return b["etiket"] + " " + " ".join(blok_metni(x) for x in b["bloklar"])
    if k == "turetme": return t_plain(kart_altyazi(b))
    return ""


def resim_say(b):
    k = b["k"]
    if k in ("formul", "sekil", "turetme"): return 1
    if k == "tablo": return 1 if b["resim"] else 0
    if k == "kutu": return sum(resim_say(x) for x in b["bloklar"])
    return 0


def sure_dk(bl):
    return sum(kelime(b) for b in bl) / DK_KELIME + sum(resim_say(b) for b in bl) * GORSEL_SN / 60


def kart_altyazi(b):
    """Kartın altındaki tek cümlelik alt yazı (adımlar yazıya tekrarlanmaz)."""
    bs = re.sub(r"^\d+\.\s*", "", t_plain(b["baslik_t"]))
    return [("t", f"Türetme kartı: {bs} (adımlar numaralı" + (", sonuç kutusu en altta)." if b["sonuc"] else ")."))]


def formul_alt(tex):
    return "Formül: " + re.sub(r"\s+", " ", tex)


def ogeler(b):
    k = b["k"]
    if k == "h2": return [("h", 2, b["t"])]
    if k == "h3": return [("h", 3, b["t"])]
    if k == "p": return [("p", b["t"])]
    if k == "list": return liste_ogeleri(b["ord"], b["items"])
    if k == "formul": return [("img", s_img(b["dosya"]), formul_alt(b["tex"]), None)]
    if k == "kod": return [("kod", b["t"], b["gist"])]
    if k == "sekil":
        return [("img", s_img(b["dosya"]), b["aria"], [("em", b["cap"])] if b["cap"] else None)]
    if k == "tablo": return [("img", s_img(b["dosya"]), "Tablo", None)]
    if k == "turetme":
        return [("img", s_img(b["dosya"]), "Türetme kartı: " + t_plain(b["baslik_t"]), [("em", kart_altyazi(b))])]
    if k == "kutu": return kutu_ogeleri(b)
    if k == "hatirla":
        ref = f" {b['ref']}" if b.get("ref") else ""
        return [("p", [("b", [("t", f"Soru {b['no']}{ref}.")]), ("t", " ")] + b["q"])]
    if k == "soru":
        o = [("p", [("b", [("t", f"Soru {b['no']}.")]), ("t", " ")] + b["q"])]
        for i, op in enumerate(b["opts"]):
            o.append(("p", [("t", "abcd"[i] + ") ")] + op))
        return o
    raise ValueError(k)


def liste_ogeleri(ordered, items, onek=None):
    """Medium'da öğesi bağlantıyla başlayan liste düşer: böyle liste paragraflara çevrilir."""
    if any(link_ile_basliyor(strip_ends(x)) for x in items):
        o = []
        for i, x in enumerate(items, 1):
            on = onek(i) if onek else (f"{i}. " if ordered else "• ")
            o.append(("p", [("t", on)] + strip_ends(x)))
        return o
    return [("list", ordered, items)]


def kutu_ogeleri(b, kart=False):
    et = b["etiket"]
    ic = []
    for x in b["bloklar"]:
        if x["k"] == "formul":
            if kart:
                try: ic.append(("p", tex2tok(x["tex"])))
                except Unconv: ic.append(("c", "formül kartta"))
            else: ic += ogeler(x)
        else: ic += ogeler(x)
    lab = [("b", [("t", et + ".")]), ("t", " ")] if et else []
    if lab and ic and ic[0][0] == "p": ic[0] = ("p", lab + ic[0][1])
    elif lab: ic.insert(0, ("p", lab[:1]))
    ic = [x for x in ic if x[0] != "c"]
    if b["tur"] == "ozet" and not kart: return [("bq", ic)]
    return ic


# =========================================================== serileştirme
def ser_html(og, ind=""):
    o = []
    for e in og:
        k = e[0]
        if k == "h": o.append(f"<h{e[1]}>{t_html(strip_ends(e[2]))}</h{e[1]}>")
        elif k == "p": o.append(f"<p>{t_html(strip_ends(e[1]))}</p>")
        elif k == "list":
            tg = "ol" if e[1] else "ul"
            o.append(f"<{tg}>" + "".join(f"<li>{t_html(strip_ends(x))}</li>" for x in e[2]) + f"</{tg}>")
        elif k == "img":
            # Medium'un içe aktarıcısı <figcaption> içeren <figure>'ı atıyor (2026-11-30'da denendi):
            # alt yazı görselin ardından ayrı paragraf olarak yazılır.
            o.append(f'<figure><img src="{e[1]}" alt="{esca(e[2])}"></figure>')
            if e[3]:
                o.append(f"<p>{t_html(e[3])}</p>")
        elif k == "kod":
            # Medium <pre> içe aktarmaz (uzun olan her şeyi bozar, kısa olan satır sonlarını kaybeder):
            # 8 satır ve üstü blok Gist olur, parçada yalnız adresi durur; kısa blok satır satır <code>.
            if e[2]:
                o.append(f"<p>{esc(GISTURL.get(e[2]) or 'GIST:' + e[2])}</p>")
            else:
                o += [f"<p><code>{esc(ln.rstrip())}</code></p>" for ln in e[1].split("\n") if ln.strip()]
        elif k == "bq": o.append("<blockquote>" + ser_html(e[1]).replace("\n", "") + "</blockquote>")
        elif k == "c": o.append(f"<!-- {e[1]} -->")
    return "\n".join(o)


def ser_md(og, pre=""):
    o = []
    for e in og:
        k = e[0]
        if k == "h": o.append("#" * e[1] + " " + t_md(strip_ends(e[2])))
        elif k == "p": o.append(t_md(strip_ends(e[1])))
        elif k == "list":
            o.append("\n".join((f"{i + 1}. " if e[1] else "- ") + t_md(strip_ends(x)) for i, x in enumerate(e[2])))
        elif k == "img":
            o.append(f"![{e[2]}]({e[1]})" + (f"\n\n{t_md(e[3])}" if e[3] else ""))
        elif k == "kod": o.append("```\n" + e[1] + "\n```")   # okuma kopyasında kod tam metin kalır
        elif k == "bq": o.append("\n".join("> " + ln if ln else ">" for ln in ser_md(e[1]).split("\n")))
        elif k == "c": o.append(f"<!-- {e[1]} -->")
    return "\n\n".join(o)


# =========================================================== parçalara bölme
FIKIR = ("neden", "sezgi")
MAT = ("matematik",)
UYG = ("ornek", "kod", "hatalar", "sinav", "alistirma")


def bolum_atomlari(d, ids):
    """Bölümlerin bloklarını sırayla düz listeye çevirir; h2 başlığı eklenir."""
    out = []
    for sid, h2, bl in d.bolumler:
        if sid in ids:
            out.append({"k": "h2", "t": h2, "sec": sid})
            out += [dict(b, sec=sid) for b in bl]
    return out


def sinir_bol(atoms, hedef=HEDEF_DK):
    t = sure_dk(atoms)
    if t <= hedef or len(atoms) < 3: return [atoms]
    cum = [0.0]
    for a in atoms: cum.append(cum[-1] + sure_dk([a]))
    adaylar = [i for i, a in enumerate(atoms) if i > 0 and a["k"] in ("h2", "h3")]
    for k in range(math.ceil(t / hedef), len(adaylar) + 2):
        kes = []; son = 0
        for j in range(1, k):
            hd = j * t / k
            ok = [i for i in adaylar if i > son]
            if not ok: break
            c = min(ok, key=lambda i: abs(cum[i] - hd)); kes.append(c); son = c
        parts = [atoms[a:b] for a, b in zip([0] + kes, kes + [len(atoms)])]
        if len(parts) == k and max(sure_dk(p) for p in parts) <= hedef: return parts
    return [atoms]


def parcala(d):
    fikir, mat, uyg = (bolum_atomlari(d, x) for x in (FIKIR, MAT, UYG))
    if not BOL[0]: return [fikir + mat + uyg]      # ders başına tek yazı
    gruplar = [g for g in (fikir, mat, uyg) if g]
    if len(gruplar) == 3 and sure_dk(fikir) + sure_dk(mat) <= HEDEF_DK:
        gruplar = [fikir + mat, uyg]
    parts = []
    for g in gruplar: parts += sinir_bol(g)
    return parts


# =========================================================== parça gövdesi
def baslik_ad(d): return d.baslik


def parca_basligi(d, n, N, alt):
    no = "" if N == 1 else f" · {n}/{N}"
    return f"{SERI} {d.kod}{no} — {d.baslik}" + (f": {alt}" if alt else "")


def parca_sayisi(kod):
    """Komşu dersin parça sayısı: onun elle.json dosyasındaki parça sayısı (yoksa 1)."""
    yol = os.path.join(YAZI, "dersler", kod, "elle.json")
    try: return max(1, len(json.load(open(yol, encoding="utf-8")).get("parcalar", {})))
    except (OSError, ValueError): return 1


def onizleme_basligi(tam, e):
    """Medium önizleme başlığı (<= 100 karakter): elle.json'daki değer; yoksa tam başlık 100'ü geçmiyorsa tam başlık."""
    ob = e.get("onizleme_baslik")
    if ob: return ob
    return tam if len(tam) <= BASLIK_MAX else None


def sonraki_onceki(d, parca_no, N, elle):
    def bag(url, metin):
        # yayımlanmışsa ad bağlantı olur; yayımlanmamışsa bağlantısız ad ve "(yakında)"
        return [("a", url, [("t", metin)])] if url else [("t", metin + " (yakında)")]
    def pb(n): return parca_basligi(d, n, N, elle.get(str(n), {}).get("baslik_alt", ""))
    def yurl(kod, n): return YAYIN.get(kod, {}).get(str(n))
    def ders_kod(no): return f"{d.asama}.{no:02d}"
    o = []
    if parca_no > 1:
        o.append([("t", "Önceki parça: ")] + bag(yurl(d.kod, parca_no - 1), pb(parca_no - 1)))
    elif d.onceki:
        pk = ders_kod(d.no - 1)
        o.append([("t", "Önceki ders: ")] + bag(yurl(pk, parca_sayisi(pk)), f"{SERI} {pk} — {d.onceki}"))
    else:
        o.append([("t", "Önceki parça: yok (dizinin ilk yazısı)")])
    if parca_no < N:
        o.append([("t", "Sonraki parça: ")] + bag(yurl(d.kod, parca_no + 1), pb(parca_no + 1)))
    elif d.sonraki:
        sk = ders_kod(d.no + 1)
        o.append([("t", "Sonraki ders: ")] + bag(yurl(sk, 1), f"{SERI} {sk} — {d.sonraki}"))
    o.append([("t", "Aşama dizini: ")] + bag(DIZIN_URL, f"{SERI} {d.asama} — {asama_adi()}: dizin"))
    o.append([("t", "Kod (depo): "), ("a", DEPO, [("t", DEPO)])])
    return o


def sekil_haritasi(parts):
    """Şekil numarası -> içinde bulunduğu parça (alt yazının "Şekil N." önekinden)."""
    har = {}
    def gez(bl, n):
        for b in bl:
            if b["k"] == "sekil":
                m = re.match(r"\s*Şekil (\d+)", t_plain(b["cap"]))
                if m: har[m.group(1)] = n
            elif b["k"] == "kutu": gez(b["bloklar"], n)
    for n, p in enumerate(parts, 1): gez(p, n)
    return har


def sekil_gonderme(og, har, n):
    """Başka parçadaki şekle "Şekil N" göndermesine " (parça k)" ekler: "Şekil 1'den (parça 1)"."""
    def t_cevir(s):
        def f(m):
            if re.search(r"Ders \d+\S*\s*(,\s*)?$", s[max(0, m.start() - 20):m.start()]): return m.group(0)   # başka dersin şekli
            return m.group(0) + (f" (parça {har[m.group(1)]})" if har.get(m.group(1), n) != n else "")
        return re.sub(r"Şekil (\d+)('[^\W\d_]+)?", f, s)
    def tok(ts):
        out = []
        for t in ts:
            if t[0] == "t": out.append(("t", t_cevir(t[1])))
            elif t[0] in ("em", "b"): out.append((t[0], tok(t[1])))
            elif t[0] == "a": out.append(("a", t[1], tok(t[2])))
            else: out.append(t)
        return out
    res = []
    for e in og:
        k = e[0]
        if k == "h": res.append(("h", e[1], tok(e[2])))
        elif k == "p": res.append(("p", tok(e[1])))
        elif k == "list": res.append(("list", e[1], [tok(x) for x in e[2]]))
        elif k == "img": res.append(("img", e[1], e[2], tok(e[3]) if e[3] else e[3]))
        elif k == "bq": res.append(("bq", sekil_gonderme(e[1], har, n)))
        else: res.append(e)
    return res


def parca_yap(d, parts, i, elle_p):
    n, N = i + 1, len(parts)
    atoms = parts[i]; e = elle_p.get(str(n), {})
    ilk, son = n == 1, n == N
    ek = []     # süre hesabı için ek bloklar
    hat = [b for sid, _, bl in d.bolumler if sid == "hatirla" for b in bl] if ilk else []
    kaynak = [(sid, h2, bl) for sid, h2, bl in d.bolumler if sid == "kaynak"] if son else []
    govde = list(atoms)
    kaynak_atom = []
    for sid, h2, bl in kaynak: kaynak_atom += [{"k": "h2", "t": h2}] + bl
    sorular = [b for b in govde if b["k"] == "soru"]
    sure = sure_dk(govde + [dict(b) for b in hat] + kaynak_atom)
    dk = max(1, round(sure))
    ob = onizleme_basligi(parca_basligi(d, n, N, e.get("baslik_alt", "")), e)
    o = []
    # 1 künye
    o.append(("p", [("t", f"Derin Öğrenme Türkçe · Aşama {d.asama} · Ders {d.no:02d}{"" if N == 1 else f" · Parça {n}/{N}"} · Okuma süresi: yaklaşık {dk} dk")]))
    if e.get("on_kosul"): o.append(("p", [("b", [("t", "Ön koşul: ")])] + mini(e["on_kosul"])))
    else: o.append(("c", "YAZ: on_kosul (elle.json: parcalar.%d.on_kosul)" % n))
    # 2 bu parçada (parça 1'de dersin kazanım cümlesi bölümün üstünde)
    if ilk and d.kazanim: o.append(("p", d.kazanim))
    o.append(("h", 2, [("t", "Bu derste" if N == 1 else "Bu parçada")]))
    if e.get("bu_parcada"): o.append(("list", False, [mini(x) for x in e["bu_parcada"]]))
    else: o.append(("c", "YAZ: bu_parcada, 3 madde (elle.json: parcalar.%d.bu_parcada)" % n))
    # 3 önce hatırla (yalnız parça 1)
    if ilk and hat:
        o.append(("h", 2, [t for sid, h2, bl in d.bolumler if sid == "hatirla" for t in h2]))
        no = 0
        for b in hat:
            if b["k"] == "hatirla":
                no += 1; o += ogeler(dict(b, no=no))
            else: o += ogeler(b)
    # 4 gövde
    for b in govde:
        if b["k"] == "p" and b.get("sinav_giris"):
            t = strip_ends(b["t"]) + [("t", " Cevap anahtarı ve açıklamalar " + ("yazının" if N == 1 else "bu parçanın") + " sonundaki Cevaplar bölümünde.")]
            o.append(("p", t)); continue
        o += ogeler(b)
    # 5 parça özeti
    o.append(("h", 2, [("t", "Ders özeti" if N == 1 else "Parça özeti")]))
    if e.get("ozet"): o.append(("list", False, [mini(x) for x in e["ozet"]]))
    else: o.append(("c", "YAZ: ozet, 3 madde (elle.json: parcalar.%d.ozet)" % n))
    # 6 cevaplar
    if (ilk and hat) or sorular:
        o.append(("h", 2, [("t", "Cevaplar")]))
        if ilk and hat:
            o.append(("h", 3, [("t", "Önce hatırla")]))
            for j, b in enumerate([x for x in hat if x["k"] == "hatirla"], 1):
                for a in b["a"]:
                    o.append(("p", [("b", [("t", f"Soru {j}.")]), ("t", " ")] + a))
        if sorular:
            o.append(("h", 3, [("t", "Kendini sına")]))
            for b in sorular:
                o.append(("p", [("b", [("t", f"Soru {b['no']}: {'abcd'[b['dogru']]})")]), ("t", " ")] + b["acik"]))
    # 7 gezinme
    o.append(("h", 2, [("t", "Gezinme")]))
    if e.get("gezinme"): o.append(("list", False, [mini(x) for x in e["gezinme"]]))
    else: o.append(("list", False, sonraki_onceki(d, n, N, elle_p)))
    # 8 kaynaklar (yalnız son parça)
    for sid, h2, bl in kaynak:
        o.append(("h", 2, h2))
        for b in bl:
            if b["k"] == "list":    # kaynak listesi: "Kaynak N: <bağlantı> — ..." paragrafları
                o += liste_ogeleri(b["ord"], b["items"], onek=lambda i: f"Kaynak {i}: ")
            else: o += ogeler(b)
    o = sekil_gonderme(o, sekil_haritasi(parts), n)
    return {"n": n, "N": N, "dk": dk, "kelime": sum(kelime(b) for b in govde + hat + kaynak_atom),
            "resim": sum(resim_say(b) for b in govde + kaynak_atom),
            "baslik": parca_basligi(d, n, N, e.get("baslik_alt", "")), "baslik_eksik": not e.get("baslik_alt"),
            "onizleme": ob, "onizleme_eksik": ob is None or len(ob) > BASLIK_MAX,
            "ogeler": o, "atoms": govde, "tum": govde + hat + [x for sid, h2, bl in kaynak for x in bl], "yer_tutucu": sum(1 for x in o if x[0] == "c" and x[1].startswith("YAZ")) +
                                                      (0 if e.get("baslik_alt") else 1) + (1 if ob is None or len(ob) > BASLIK_MAX else 0)}


def tum_bloklar(parca):
    """Parçadaki bütün blokları (iç içe dahil) gezer."""
    for b in parca["tum"]:
        yield b
        if b["k"] == "kutu":
            yield from b["bloklar"]


def parca_html(p):
    govde = ser_html(p["ogeler"])
    baslik = t_html([("t", p["baslik"])])
    ph = "<!-- YAZ: baslik_alt (elle.json: parcalar.%d.baslik_alt) -->" % p["n"] if p["baslik_eksik"] else ""
    return (f'<!doctype html>\n<html lang="tr">\n<head>\n<meta charset="utf-8">\n<title>{esc(p["baslik"])}</title>\n</head>\n'
            f"<body>\n<h1>{baslik}{ph}</h1>\n{govde}\n</body>\n</html>\n")


def parca_md(p):
    return f"# {p['baslik']}\n\n" + ser_md(p["ogeler"]) + "\n"


# =========================================================== PNG üretimi (Edge headless)
css = open(os.path.join(CSS_KOK, "assets", "ders.css"), encoding="utf-8").read()
css = re.sub(r"@media \(prefers-color-scheme:dark\)\{:root\{.*?\}\}", "", css, flags=re.S)
# dersin "svg text{font-size:13px}" kuralı MathJax'ın \text çizimine (mtextInheritFont: SVG <text>) dokunmasın
css = css.replace("svg text{", ":where(.sayfa>svg) text{")   # MathJax metni ölçerken de geçici bir <svg> kullanır

SAYFA_CSS = """
html{font-size:17px}
body{background:#fff;margin:0;width:1400px}
.sayfa{padding:20px 32px 20px}
.baslik{font-family:system-ui,"Segoe UI",sans-serif;font-size:38px;font-weight:700;margin:0 0 18px;line-height:1.25}
.sayfa>svg{width:100%;height:auto;display:block}
.m{font-size:42px;text-align:center}
mjx-container[display="true"]{margin:6px 0 !important}
.adim{display:flex;gap:22px;align-items:flex-start;padding:16px 0;border-top:1px solid #dcd8cf}
.adim:first-of-type{border-top:0}
.no{flex:none;width:46px;height:46px;border-radius:50%;background:#eaf1fb;border:2px solid #1f5fbf;color:#1f5fbf;
  font:700 24px system-ui,"Segoe UI",sans-serif;display:flex;align-items:center;justify-content:center;margin-top:4px}
.ne{font:34px/1.5 system-ui,"Segoe UI",sans-serif;color:#1f2328;flex:1;min-width:0}
.ne code,.sonuc code{font-size:30px;background:#f3f1ec;padding:0 6px;border-radius:4px}
.sonuc{background:#e6f4ea;border:2px solid #1a7f37;border-radius:10px;padding:14px 24px;margin-top:16px;
  font:34px/1.5 system-ui,"Segoe UI",sans-serif}
.sonuc .etiket{font-size:21px}
.sonuc .m{margin:4px 0}
.sonuc p{margin:6px 0}
table.t{display:table;font:28px system-ui,"Segoe UI",sans-serif;width:100%;margin:6px 0}
table.t th,table.t td{padding:10px 16px;border-bottom:1px solid #dcd8cf;text-align:left}
table.t th{color:#5c6570;font-size:24px}
table.t code{font-size:25px}
mjx-container{max-width:100%}
.nw{white-space:nowrap}
"""
MIN_FS = 32   # ayrı satır formülün en küçük yazı boyutu (px; PNG 700 px sütunda yarı boyda görünür: 16 px)
# sığmayan formül MIN_FS'e kadar küçülür; yine sığmıyorsa body'ye data-tasma yazılır (betik formülü satırlara böler)
SHRINK = ("var m=document.querySelectorAll('.m');m.forEach(function(e){var fs=parseFloat(getComputedStyle(e).fontSize);"
          "var c=e.querySelector('mjx-container');while(c&&c.scrollWidth>c.clientWidth+1&&fs>" + str(MIN_FS) + "){fs-=2;e.style.fontSize=fs+'px';}"
          "if(c&&c.scrollWidth>c.clientWidth+1)document.body.dataset.tasma='1';});")
# türetme kartı: satır içi formül adım genişliğini aşarsa kendi satırına (blok, ortalı) alınır, gerekirse küçülür.
# Formülün ardındaki noktalama ve ek .nw kabında formülle aynı satırda kalır (kart_govde).
KART_KIR = ("document.querySelectorAll('.ne,.sonuc p').forEach(function(ne){var W=ne.clientWidth;"
            "ne.querySelectorAll('mjx-container:not([display=\"true\"])').forEach(function(c){var s=c.querySelector('svg');"
            "function g(){return s?s.getBoundingClientRect().width:c.scrollWidth;}if(g()<=W-2)return;"
            "var w=(c.parentNode.classList&&c.parentNode.classList.contains('nw'))?c.parentNode:c;"
            "w.style.display='block';w.style.textAlign='center';w.style.margin='8px 0';"
            "var fs=parseFloat(getComputedStyle(w).fontSize);while(g()>W-2&&fs>24){fs-=2;w.style.fontSize=fs+'px';}"
            "if(g()>W-2)document.body.dataset.tasma='1';});});")


def mj_tex(s):
    """MathJax'ın SVG fontunda olmayan simgeler: \\mathbb{1} (gösterge fonksiyonu) çizilmez; 𝟙 harfiyle yazılır."""
    return re.sub(r"\\mathbb\s*\{\s*1\s*\}|\\mathbb\s*1(?!\d)", r"\\text{𝟙}", s)


def _ust_duzey(tex):
    """TeX'i en üst düzeydeki ayırıcılarda böler: (tür, konum, uzunluk). tür 'quad' ya da 'rel'."""
    out = []; d = 0; i = 0; n = len(tex)
    while i < n:
        c = tex[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", tex[i:]); w = m.group(1)
            if w in ("left", "begin", "bigl", "Bigl"): d += 1
            elif w in ("right", "end", "bigr", "Bigr"): d -= 1
            elif w in ("quad", "qquad") and d == 0: out.append(("quad", i, len(m.group(0))))
            elif w in ("approx",) and d == 0: out.append(("rel", i, len(m.group(0))))
            i += len(m.group(0)); continue
        if c in "{([": d += 1
        elif c in "})]": d -= 1
        elif c == "=" and d == 0: out.append(("rel", i, 1))
        i += 1
    return out


def _grupla(parca, k):
    """Ardışık parçaları uzunluğu dengeli k gruba ayırır."""
    if len(parca) < k: return None
    top = sum(len(p) for p in parca); hedef = top / k; gr = [[]]; bir = 0
    for i, p in enumerate(parca):
        kalan_p = len(parca) - i; kalan_g = k - len(gr)
        if gr[-1] and (bir + len(p) / 2 > hedef * len(gr) or kalan_p <= kalan_g) and kalan_g > 0:
            gr.append([])
        gr[-1].append(p); bir += len(p)
    return gr if len(gr) == k else None


def tex_bol(tex, k):
    """Uzun ayrı satır formülü k satıra böler: \\quad ayırıcılarında 'gathered', yoksa '=' işaretlerinde 'aligned'."""
    ay = _ust_duzey(tex)
    q = [x for x in ay if x[0] == "quad"]
    if q:
        parca = []; bas = 0
        for _, i, L in q: parca.append(tex[bas:i].strip()); bas = i + L
        parca.append(tex[bas:].strip())
        gr = _grupla([p for p in parca if p], k)
        if gr: return r"\begin{gathered}" + r" \\ ".join(r" \quad ".join(g) for g in gr) + r"\end{gathered}"
    r = [x for x in ay if x[0] == "rel"]
    if r:
        sol = tex[:r[0][1]].strip(); sag = []
        for j, (_, i, L) in enumerate(r):
            son = r[j + 1][1] if j + 1 < len(r) else len(tex)
            sag.append(tex[i:son].strip())          # her parça kendi '=' işaretiyle başlar
        gr = _grupla(sag, k)
        if gr: return r"\begin{aligned}" + sol + " &" + r" \\ &".join(" ".join(g) for g in gr) + r"\end{aligned}"
    return None


def sayfa_html(govde, math):
    # getBBox kırpılmış (clip-path) öğeleri de sayar; kırpma dersin kendi viewBox'ı ile sınırlanır
    kirp = ("var sv=document.querySelector('.sayfa>svg');if(sv){var bb=sv.getBBox();var vb=sv.viewBox.baseVal;"
            "var x0=bb.x-10,y0=bb.y-10,x1=bb.x+bb.width+10,y1=bb.y+bb.height+10;"
            "if(vb&&vb.width){x0=Math.max(x0,vb.x);y0=Math.max(y0,vb.y);x1=Math.min(x1,vb.x+vb.width);y1=Math.min(y1,vb.y+vb.height);}"
            "sv.setAttribute('viewBox',[x0,y0,x1-x0,y1-y0].join(' '));"
            "sv.style.width=Math.min(1336,(x1-x0)*2.4)+'px';sv.style.margin='0 auto';}")
    olc = kirp + "document.body.dataset.h=Math.ceil(document.querySelector('.sayfa').getBoundingClientRect().height);"
    if math:
        govde = mj_tex(govde)
        # mtextInheritFont: \text{…} sayfanın yazı tipiyle çizilir (MathJax fontunda ö, ğ, ş, ı yok)
        cfg = ("<script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']]},"
               "svg:{mtextInheritFont:true},"
               "startup:{pageReady(){return MathJax.startup.defaultPageReady().then(function(){" + SHRINK + KART_KIR + olc + "});}}};</script>"
               f'<script defer src="{MJ}"></script>')
    else:
        cfg = "<script>window.addEventListener('load',function(){" + olc + "});</script>"
    return (f'<!doctype html>\n<html lang="tr" style="color-scheme: light"><head><meta charset="utf-8">'
            f"<title>gorsel</title><style>{css}\n{SAYFA_CSS}</style>{cfg}</head>"
            f'<body><div class="sayfa">{govde}</div></body></html>')


def edge(*args, timeout=120):
    prof = tempfile.mkdtemp(prefix="edge_")
    cmd = [EDGE, "--headless", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={prof}",
           "--no-first-run", "--virtual-time-budget=10000", *args]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    finally:
        shutil.rmtree(prof, ignore_errors=True)


def png_boyut(yol):
    with open(yol, "rb") as f: b = f.read(24)
    return int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")


class Uretici:
    def __init__(self, cikti):
        self.gorsel = os.path.join(cikti, "gorsel"); self.kaynak = os.path.join(self.gorsel, "kaynak")
        os.makedirs(self.kaynak, exist_ok=True); self.sayac = Counter(); self.tasan = []; self.bolunen = []
        self.yeni = []      # bu çalışmada yeniden çizilen görseller (gözle denetlenecek)

    def render(self, ad, govde, math=False):
        """govde bir liste olabilir: sırayla denenir; sayfaya sığan (data-tasma yok) ilk aday ya da sonuncusu çizilir."""
        adaylar = govde if isinstance(govde, list) else [govde]
        yol = os.path.join(self.kaynak, ad + ".html"); out = os.path.join(self.gorsel, ad + ".png")
        sayfalar = [sayfa_html(g, math) for g in adaylar]
        if os.path.exists(out) and os.path.exists(yol) and open(yol, encoding="utf-8").read() in sayfalar:
            self.sayac["önbellek"] += 1; return png_boyut(out)
        if getattr(self, "yedek", None):       # modül kipi: dersin kendi klasöründe aynı sayfa çizildiyse kopyala
            kl, onek = self.yedek; eski = ad[len(onek):]
            yk, yp = os.path.join(kl, "kaynak", eski + ".html"), os.path.join(kl, eski + ".png")
            if os.path.exists(yk) and os.path.exists(yp):
                s = open(yk, encoding="utf-8").read()
                if s in sayfalar:
                    shutil.copyfile(yp, out); open(yol, "w", encoding="utf-8").write(s)
                    self.sayac["önbellek"] += 1; self.sayac["ders önbelleği"] += 1; return png_boyut(out)
        url = "file:///" + yol.replace("\\", "/")
        for j, s in enumerate(sayfalar):
            open(yol, "w", encoding="utf-8").write(s)
            r = edge("--window-size=1400,3000", "--dump-dom", url)
            m = re.search(r'data-h="(\d+)"', r.stdout)
            if not m: raise SystemExit(f"{ad}: yükseklik ölçülemedi (MathJax yüklenmedi mi?)")
            tasma = 'data-tasma="1"' in r.stdout
            if not tasma: break
            if j == len(sayfalar) - 1: self.tasan.append(ad)
        if j: self.bolunen.append(f"{ad} ({j + 1} satır)")
        edge("--force-device-scale-factor=2", f"--window-size=1400,{int(m.group(1))}", f"--screenshot={out}", url)
        self.sayac["üretildi"] += 1; self.yeni.append(ad)
        return png_boyut(out)


def svg_virgul(svg):
    """Şekil içindeki ondalık nokta virgül olur (planın görsel kuralı)."""
    return re.sub(r"(<text[^>]*>)(.*?)(</text>)",
                  lambda m: m.group(1) + re.sub(r"(?<=\d)\.(?=\d)", ",", m.group(2)) + m.group(3), svg, flags=re.S)


TABLO_STIL = ("<style>table.t{display:table;width:auto;min-width:72%;margin:8px auto;border-collapse:collapse;"
              "font:34px/1.4 system-ui,'Segoe UI',sans-serif;color:#1f2328;background:#fff;border:2px solid #9aa4b2}"
              "table.t th,table.t td{padding:14px 22px;border:1px solid #c4cad3;text-align:left;vertical-align:middle}"
              "table.t th{background:#dce8f8;color:#14325e;font-size:32px;font-weight:700;border-bottom:4px solid #1f5fbf}"
              "table.t td code{font-size:30px;background:#f3f1ec;padding:0 6px;border-radius:4px}"
              "table.t tr:nth-child(even) td{background:#f7f9fc}</style>")


def tablo_virgul(raw):
    """Matematik dışı metindeki ondalık nokta virgül olur."""
    parcalar = re.split(r"(\\\(.*?\\\))", raw, flags=re.S)
    return "".join(x if i % 2 else re.sub(r"(?<=\d)\.(?=\d)", ",", x) for i, x in enumerate(parcalar))


def tablo_govde(b):
    t = TABLO_STIL + '<table class="t">'
    if b["head"]: t += "<tr>" + "".join(f"<th>{tablo_virgul(h[1])}</th>" for h in b["head"]) + "</tr>"
    for r in b["rows"]: t += "<tr>" + "".join(f"<td>{tablo_virgul(c[1])}</td>" for c in r) + "</tr>"
    return t + "</table>"


def nw(raw):
    """Satır içi formül ile ardındaki ek ve noktalama (…\\)'dir. / …\\).) bölünmez bir kaba girer."""
    return re.sub(r"(\\\(.+?\\\))((?:'[^\s<.,;:!?()]+)?[.,;:!?)]*)",
                  lambda m: f'<span class="nw">{m.group(1)}{m.group(2)}</span>' if m.group(2) else m.group(1), raw, flags=re.S)


def kart_govde(b):
    g = f'<div class="baslik">Türetme: {b["baslik"]}</div>'
    for i, s in enumerate(b["steps"], 1):
        g += f'<div class="adim"><div class="no">{i}</div><div class="ne">{nw(s["raw"])}</div></div>'
    if b["sonuc"]:
        g += '<div class="sonuc"><span class="etiket">' + (b["sonuc"]["etiket"] or "Sonuç") + "</span>"
        for x in b["sonuc"]["bloklar"]:
            if x["k"] == "formul": g += f'<div class="m">\\[{html.escape(x["tex"], quote=False)}\\]</div>'
            elif x["k"] == "p": g += "<p>" + nw(ser_toks_raw(x)) + "</p>"
        g += "</div>"
    return g


def ser_toks_raw(p): return p["raw"]


def gorselleri_uret(d, cikti, man=None, yedek=None):
    """man: verilirse görseller bu sözlüğe eklenir ve manifest.json'a bütün sözlük yazılır (modül kipi).
    yedek: (ders görsel klasörü, ad öneki); önbellekte yoksa dersin kendi önbelleğinden kopyalanır."""
    u = Uretici(cikti); man = {} if man is None else man; u.yedek = yedek
    def kayit(ad, tur, **kw):
        man[ad] = dict(tur=tur, **kw)
    def gez(bl):
        for b in bl:
            k = b["k"]
            if k == "formul":
                txs = [b["tex"]] + [t for t in (tex_bol(b["tex"], k) for k in (2, 3)) if t]
                w, h = u.render(b["dosya"], [f'<div class="m">\\[{html.escape(t, quote=False)}\\]</div>' for t in txs], math=True)
                kayit(b["dosya"], "formul", tex=[b["tex"]], boyut=[w, h])
            elif k == "sekil":
                w, h = u.render(b["dosya"], svg_virgul(b["svg"]))
                kayit(b["dosya"], "sekil", boyut=[w, h], aria=b["aria"])
            elif k == "tablo" and b["resim"]:
                w, h = u.render(b["dosya"], tablo_govde(b), math=True)
                kayit(b["dosya"], "tablo", tex=[h[1] for h in (b["head"] or [])] + [c[1] for r in b["rows"] for c in r], boyut=[w, h])
            elif k == "turetme":
                w, h = u.render(b["dosya"], kart_govde(b), math=True)
                tex = [s["raw"] for s in b["steps"]]; disp = sum(len(re.findall(r"(?<!\\)\\\[", s["raw"])) for s in b["steps"])
                if b["sonuc"]:
                    for x in b["sonuc"]["bloklar"]:
                        tex.append(x["tex"] if x["k"] == "formul" else x.get("raw", "")); disp += x["k"] == "formul"
                kayit(b["dosya"], "turetme", tex=tex, disp=disp, boyut=[w, h])
            elif k == "kutu": gez(b["bloklar"])
    for sid, h2, bl in d.bolumler: gez(bl)
    json.dump(man, open(os.path.join(u.gorsel, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    u.sayac["tasan"] = u.tasan; u.sayac["bolunen"] = u.bolunen; u.sayac["yeni"] = list(u.yeni)
    return man, u.sayac


# =========================================================== ana akış
def cikti_klasoru(d): return CIKTI_UST[0] or os.path.join(YAZI, "dersler", d.kod)


def yayin_yukle():
    """yayin.json: {"3.01": {"1": url, ...}}; yoksa pilot haritasıyla oluşturulur."""
    global YAYIN
    yol = os.path.join(YAZI, "yayin.json")
    if not os.path.exists(yol) and ASAMA_NO != 3:
        YAYIN = {}; return YAYIN
    if not os.path.exists(yol):
        json.dump({"3.01": {"1": "https://medium.com/p/bdb21e304474", "2": "https://medium.com/p/94fd13cf9217"}},
                  open(yol, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    YAYIN = json.load(open(yol, encoding="utf-8"))
    return YAYIN


def gist_yukle(d, cikti):
    """gist\\gistler.json'daki dolu adresleri okur; GISTURL'i doldurur."""
    GISTURL.clear()
    yol = os.path.join(cikti, "gist", "gistler.json")
    if os.path.exists(yol):
        for g in json.load(open(yol, encoding="utf-8")):
            if g.get("url"): GISTURL[g["dosya"]] = g["url"]


def gist_yaz(d, cikti):
    """Her Gist bloğunu gist\\ altına dosya olarak yazar; gistler.json'u günceller (dolu adresler korunur)."""
    kl = os.path.join(cikti, "gist"); os.makedirs(kl, exist_ok=True)
    for g in d.gistler:
        with open(os.path.join(kl, g["dosya"]), "w", encoding="utf-8", newline="\n") as f: f.write(g["icerik"] + "\n")
    liste = [{"dosya": g["dosya"], "aciklama": g["aciklama"], "url": GISTURL.get(g["dosya"])} for g in d.gistler]
    with open(os.path.join(kl, "gistler.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(liste, f, ensure_ascii=False, indent=2); f.write("\n")
    return liste


def elle_yukle(cikti):
    global ELLE
    yol = os.path.join(cikti, "elle.json")
    ELLE = {"parcalar": {}, "satir_ici": {}, "baglantilar": {}}
    if os.path.exists(yol):
        ELLE.update(json.load(open(yol, encoding="utf-8")))
    return ELLE


def yukle_ders(yol):
    ST.update(toplam=0, oto=0, elle=0, yedek=0, yedek_liste={})
    # elle.json çıktı klasöründe; klasör adı dosya adından bilinir
    no = int(re.match(r"(\d+)", os.path.basename(yol)).group(1))
    m = re.search(r"asama-(\d+)", KOK.replace("\\", "/")); asama = int(m.group(1)) if m else 3
    kl = CIKTI_UST[0] or os.path.join(YAZI, "dersler", f"{asama}.{no:02d}")
    elle_yukle(kl); yayin_yukle(); gist_yukle(None, kl)
    return Ders(yol)


def uret(yol, gorselsiz=False):
    d = yukle_ders(yol); cikti = cikti_klasoru(d); os.makedirs(cikti, exist_ok=True)
    parts = parcala(d); N = len(parts)
    parca_elle = ELLE.get("parcalar", {})
    uyar = []
    if parca_elle and len(parca_elle) != N:
        uyar.append(f"elle.json {len(parca_elle)} parça için yazılmış, ders şimdi {N} parça: elle metinleri gözden geçir")
    sonuc = [parca_yap(d, parts, i, parca_elle) for i in range(N)]
    gliste = gist_yaz(d, cikti)
    for p in sonuc:
        open(os.path.join(cikti, f"parca-{p['n']}.html"), "w", encoding="utf-8").write(parca_html(p))
        open(os.path.join(cikti, f"parca-{p['n']}.md"), "w", encoding="utf-8").write(parca_md(p))
    man = {}; sayac = Counter()
    if not gorselsiz:
        man, sayac = gorselleri_uret(d, cikti)
    # rapor
    L = [f"Dönüşüm raporu: {os.path.basename(yol)} -> yazilar/dersler/{d.kod}", "",
         f"Parça sayısı: {N}  (hedef üst sınır {HEDEF_DK} dk; okuma = kelime/{DK_KELIME} + görsel×{GORSEL_SN} sn)"]
    for p in sonuc:
        L.append(f"  parça {p['n']}/{N}: ~{p['dk']} dk, {p['kelime']} kelime, {p['resim']} görsel, "
                 f"{p['yer_tutucu']} elle yazılacak yer")
    L += ["", "Başlıklar (tam başlık <h1> ve <title> olur; Medium önizleme başlığı <= %d karakter olmalı, elle.json: onizleme_baslik):" % BASLIK_MAX]
    for p in sonuc:
        ob = p["onizleme"]
        L.append(f"  parça {p['n']}/{N} tam ({len(p['baslik'])} karakter): {p['baslik']}")
        L.append(f"    önizleme ({len(ob) if ob else 0} karakter): " + (ob if ob else "YAZ: onizleme_baslik (elle.json: parcalar.%d.onizleme_baslik)" % p["n"])
                 + (f"   <- {BASLIK_MAX} karakteri geçiyor" if ob and len(ob) > BASLIK_MAX else ""))
    L += ["", f"Gist dosyaları: {len(gliste)} (gist\\gistler.json; adresi yazılan {sum(1 for g in gliste if g['url'])})"]
    L += [f"  {g['dosya']}  |  {g['aciklama']}  |  {g['url'] or 'adres yok'}" for g in gliste]
    kisa = [b for b in d._kodlar if kisa_pre(b[0]["t"])]
    if kisa: L.append(f"  Gist olmayan kısa blok: {len(kisa)} (satır içi <code> satırları)")
    toplam, oto, elle = ST["toplam"], ST["oto"], ST["elle"]
    isaretli = []
    for p in sonuc:
        gor = set()
        for b in tum_bloklar(p):
            for tk in blok_tokenleri(b):
                for t in marks_of(tk):
                    if t not in gor: gor.add(t); isaretli.append((p["n"], t))
    L += ["", f"Satır içi formül: {toplam} (otomatik {oto}, elle.json ile {elle}, işaretli {toplam - oto - elle})",
          f"  otomatik olanların {ST['yedek']} tanesinde Unicode alt/üst simge yok; kural: <code> içinde düz ASCII simge (x_D, W_M, 1_N, R^(D_in)); ℝᵐˣⁿ gibi Unicode yazılabilenler düz kalır:"]
    L += [f"    {t}   ->   <code>{c}</code>" for t, c in sorted(ST["yedek_liste"].items())]
    L += [f"Görsel: {len(man)} dosya ({sayac['üretildi']} üretildi, {sayac['önbellek']} önbellekten)"]
    if sayac.get("bolunen"): L.append("  satırlara bölünen formül: " + ", ".join(sayac["bolunen"]))
    if sayac.get("tasan"): L.append("  UYARI: en küçük boyutta da sığmayan görsel (gözle bak): " + ", ".join(sayac["tasan"]))
    for i, k in d.svg_onarim:
        L.append(f"  DERS HATASI: şekil {i} SVG'sinde {k} bozuk nokta çifti (aralarında boşluk eksik) PNG'de onarıldı; dersin kaynağı düzeltilmeli")
    if isaretli:
        L += ["", "İŞARETLİ satır içi formüller (parca-N.html içinde <mark data-tex=...>):"]
        L += [f"  parça {n}: {t}" for n, t in isaretli]
    if uyar: L += ["", "UYARI:"] + ["  " + x for x in uyar]
    open(os.path.join(cikti, "donusum-raporu.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return d, sonuc


def blok_tokenleri(b):
    k = b["k"]
    if k in ("h3", "p"): yield b["t"]
    elif k == "list":
        yield from b["items"]
    elif k == "adim":
        for s in b["steps"]: yield s["t"]
    elif k == "turetme":
        for s in b["steps"]: yield s["t"]
        if b["sonuc"]:
            for x in b["sonuc"]["bloklar"]:
                if x["k"] == "p": yield x["t"]
    elif k == "hatirla":
        yield b["q"]; yield from b["a"]
    elif k == "soru":
        yield b["q"]; yield from b["opts"]; yield b["acik"]
    elif k == "sekil": yield b["cap"]


# =========================================================== denetim
SAYI = re.compile(r"\d+")


def sayilar(s):
    s = s.replace("{,}", ",")
    s = re.sub(r"\\[dt]?frac(\d)(\d)", r"\1 \2", s)       # TeX: \tfrac12 = 1/2 (iki ayrı sayı)
    # alt ve üst simge dizileri ayrı sayıdır (x₀²x₁ -> 0, 2, 1); aynı türden ardışık simge tek sayıdır (10⁻¹¹)
    s = re.sub(r"[₀-₉]+|[⁰¹²³⁴-⁹]+", lambda m: " " + "".join(SCRIPT_REV.get(c, c) for c in m.group()) + " ", s)
    return Counter(SAYI.findall(s))


def gorsel_tex_sayilari(kayit, tx):
    """Görsel kaydındaki metnin sayıları: formülde düz TeX (\"<\" işareti etiket sayılmaz); kart ve tabloda HTML (önce etiketler atılır, sonra &lt; çözülür)."""
    if kayit.get("tur") == "formul": return sayilar(html.unescape(tx))
    return sayilar(html.unescape(re.sub(r"<[^>]+>", " ", tx)))


def denetle(yol):
    d = yukle_ders(yol); cikti = cikti_klasoru(d)
    dosyalar = sorted([f for f in os.listdir(cikti) if re.fullmatch(r"parca-\d+\.html", f)], key=lambda x: int(re.findall(r"\d+", x)[0]))
    if not dosyalar: raise SystemExit("parça yok: önce dönüştür")
    man = json.load(open(os.path.join(cikti, "gorsel", "manifest.json"), encoding="utf-8")) if os.path.exists(os.path.join(cikti, "gorsel", "manifest.json")) else {}
    eksik = []; bilgi = []
    # ders tarafı
    ders_h2 = [t_plain(h2) for sid, h2, bl in d.bolumler]
    ders_h3 = [t_plain(b["t"]) for sid, h2, bl in d.bolumler for b in bl if b["k"] == "h3"]
    ders_pre = [x.strip("\n") for x in (text_of(n) for n in find_all(d.dom, "pre"))]
    # 8 satırdan kısa bloklar parçada satır satır <code> olur (boş satırlar atılır); uzunlar Gist dosyasından okunur
    ders_pre_k = ["\n".join(l.rstrip() for l in x.split("\n") if l.strip()) if kisa_pre(x) else x for x in ders_pre]
    yol_gl = os.path.join(cikti, "gist", "gistler.json")
    gliste = json.load(open(yol_gl, encoding="utf-8")) if os.path.exists(yol_gl) else []
    g_dosya = {g["dosya"] for g in gliste}; g_url = {g["url"]: g["dosya"] for g in gliste if g.get("url")}
    g_gecti = set()
    ders_svg = len(d.svgs)
    ders_quiz = len(find_all(d.dom, "div", "quiz"))
    ders_hatirla = len(hatirla_say(d.dom))
    ders_ali = len(find_all([s for s in find_all(d.dom, "section") if s.a.get("id") == "alistirma"][0], "li"))
    ders_kaynak = len(find_all([s for s in find_all(d.dom, "section") if s.a.get("id") == "kaynak"][0], "a"))
    ders_display = len(re.findall(r"(?<!\\)\\\[", re.sub(r"<svg.*?</svg>", "", d.kaynak, flags=re.S)))
    # sayılar: üst bilgi/gezinti hariç, svg ve pre ayrı
    ham = re.sub(r"<svg.*?</svg>", "", d.kaynak, flags=re.S)
    ham = re.sub(r"<pre.*?</pre>", "", ham, flags=re.S)
    govde = re.search(r"</header>(.*)<nav class=\"alt\">", ham, re.S).group(1)
    govde = re.sub(r'<p class="kutu">Takıldığın yeri Claude.*?</p>', "", govde, flags=re.S)   # parçada başka cümle olur
    ders_say = sayilar(html.unescape(re.sub(r"<[^>]+>", " ", govde)))
    # parça tarafı
    p_h2, p_h3, p_pre, p_say = [], [], [], Counter()
    p_img = Counter(); p_soru = p_secenek = p_hat = p_ali = 0; p_kaynak = 0
    kalan_isaret = kalan_yaz = 0; p_cevap = 0
    bulunan_img = set()
    for ad, v in man.items():
        if v["boyut"][1] > 6000 or v["boyut"][0] != 2800 and v["tur"] != "formul": eksik.append(f"görsel boyutu şüpheli: {ad} {v['boyut']}")
    for i, k in d.svg_onarim: bilgi.append(f"BİLGİ  şekil {i}: dersin SVG'sinde {k} bozuk nokta çifti PNG'de onarıldı (dersin kaynağını düzelt)")
    for f in dosyalar:
        s = open(os.path.join(cikti, f), encoding="utf-8").read()
        kalan_isaret += s.count("<mark"); kalan_yaz += s.count("YAZ:")
        yorumsuz = re.sub(r"<!--.*?-->", "", s, flags=re.S)
        # Medium içe aktarma kuralları (YAZI-PLANI.md "Medium'a aktarma")
        if "<pre" in s: eksik.append(f"{f}: <pre> var (kod Gist olmalı)")
        if "<figcaption" in s: eksik.append(f"{f}: <figcaption> var (alt yazı ayrı <p><em> olmalı)")
        if "Claude" in yorumsuz: eksik.append(f"{f}: 'Claude' geçiyor")
        if re.search(r"<li>\s*<a[\s>]", yorumsuz): eksik.append(f"{f}: bağlantıyla başlayan <li> var (paragraf olmalı)")
        if re.search(r"<p>\s*</p>", yorumsuz): eksik.append(f"{f}: boş <p> var")
        gv = re.search(r"<body>\n(.*)\n</body>", s, re.S)
        if gv and any(not ln.strip() for ln in gv.group(1).split("\n")): eksik.append(f"{f}: boş satır var")
        for dsy in re.findall(r"<p>GIST:([^<]+)</p>", s):
            g_gecti.add(dsy)
            if dsy not in g_dosya: eksik.append(f"{f}: GIST:{dsy} gistler.json'da yok")
            elif any(g["dosya"] == dsy and g.get("url") for g in gliste):
                eksik.append(f"{f}: GIST:{dsy} yer tutucusu duruyor ama url dolu: betiği yeniden çalıştır")
        for u in re.findall(r"<p>(https://gist\.github\.com/[^<\s]+)</p>", s):
            if u not in g_url: eksik.append(f"{f}: {u} gistler.json'da yok")
            else: g_gecti.add(g_url[u])
        tm = re.search(r"<title>(.*?)</title>", s, re.S)
        if tm:
            n_i = int(re.findall(r"\d+", f)[0])
            ob = onizleme_basligi(html.unescape(tm.group(1)), ELLE.get("parcalar", {}).get(str(n_i), {}))
            if ob is None: eksik.append(f"{f}: tam başlık {BASLIK_MAX} karakteri geçiyor ve elle.json'da onizleme_baslik yok")
            elif len(ob) > BASLIK_MAX: eksik.append(f"{f}: onizleme_baslik {len(ob)} karakter (en çok {BASLIK_MAX})")
        b = parse_html(re.sub(r"<!--.*?-->", "", s, flags=re.S))
        body = find_all(b, "body")[0]
        gen = False; bolum = ""; baslangic = True; tampon = []
        for k in body.kids:
            if not isinstance(k, Node): continue
            ks = (k.tag == "p" and len(k.kids) == 1 and isinstance(k.kids[0], Node) and k.kids[0].tag == "code")
            if not ks and tampon: p_pre.append("\n".join(tampon)); tampon = []
            if k.tag == "h1": continue
            if k.tag == "h2":
                bolum = text_of(k).strip(); baslangic = False
                gen = bolum in ("Bu parçada", "Bu derste", "Parça özeti", "Ders özeti", "Gezinme")
                if not gen and bolum != "Cevaplar": p_h2.append(bolum)
                continue
            if baslangic or gen: continue
            if ks: tampon.append(text_of(k).rstrip()); continue      # kısa blok: satır satır <code>
            if k.tag == "p":
                tt = text_of(k).strip(); dsy = None
                if tt.startswith("GIST:"): dsy = tt[5:]
                elif tt in g_url: dsy = g_url[tt]
                if dsy is not None:                                  # Gist bloğu: dosyanın içeriği karşılaştırılır
                    yol_g = os.path.join(cikti, "gist", dsy)
                    if os.path.exists(yol_g): p_pre.append(open(yol_g, encoding="utf-8").read().strip("\n"))
                    else: p_pre.append(""); eksik.append(f"Gist dosyası yok: {dsy}")
                    continue
            def tara(n):
                nonlocal p_say, p_soru, p_secenek, p_hat, p_ali, p_kaynak, p_cevap
                for x in ([n] if isinstance(n, Node) else []):
                    if x.tag == "h3":
                        if bolum != "Cevaplar": p_h3.append(text_of(x).strip())
                    elif x.tag == "pre": p_pre.append(text_of(x))
                    elif x.tag == "img":
                        src = x.a.get("src", ""); bulunan_img.add(src)
                        nm = os.path.basename(src)[:-4]
                        p_img[nm.split("-")[0]] += 1
                        if not os.path.exists(os.path.join(cikti, src.replace("/", os.sep))): eksik.append(f"PNG yok: {src}")
                        for tx in man.get(nm, {}).get("tex", []): p_say.update(gorsel_tex_sayilari(man.get(nm, {}), tx))
                    elif x.tag == "p":
                        t = text_of(x)
                        if bolum == "Önce hatırla" and re.match(r"Soru \d+( \(Ders [^)]*\))?\.", t): p_hat += 1
                        elif bolum == "Cevaplar": p_cevap += 1
                        elif re.match(r"Soru \d+\.", t): p_soru += 1
                        elif re.match(r"[abcd]\) ", t): p_secenek += 1
                    elif x.tag == "li" and bolum == "Kendin yap": p_ali += 1
                    elif x.tag == "a" and bolum == "Birincil kaynak": p_kaynak += 1
                    for y in x.kids: tara(y)
            tara(k)
            p_say.update(sayilar(text_of(k) if k.tag != "pre" else ""))
        if tampon: p_pre.append("\n".join(tampon))
    # karşılaştırmalar
    def kars(ad, a, b):
        ok = a == b
        if isinstance(a, list):
            if ok: bilgi.append(f"TAMAM  {ad}: {len(a)} öğe, hepsi aynı"); return
            fark = [x for x in a if x not in b] + [x for x in b if x not in a]
            a, b = f"{len(a)} öğe", f"{len(b)} öğe; farklı: {[x[:60] for x in fark][:5]}"
        bilgi.append(f"{'TAMAM ' if ok else 'EKSİK '} {ad}: ders {a}, parçalar {b}")
        if not ok: eksik.append(f"{ad}: ders {a}, parçalar {b}")
    kars("h2 başlıkları", sorted(ders_h2), sorted(p_h2))
    kars("h3 alt başlıkları", sorted(ders_h3), sorted(p_h3))
    kars("şekil (SVG -> PNG)", ders_svg, p_img["sek"])
    kars("tablo (table -> PNG)", len(find_all(d.dom, "table")), p_img["tab"])
    kars("kod ve çıktı blokları (sayı)", len(ders_pre), len(p_pre))
    kars("kod ve çıktı blokları (birebir metin; Gist dosyaları ve satır içi kod)", ders_pre_k, p_pre)
    kars("Gist dosyası (8+ satırlı blok)", sum(1 for x in ders_pre if not kisa_pre(x)), len(gliste))
    yok = sorted(g_dosya - g_gecti)
    if yok: eksik.append("gistler.json'da olup parçalarda geçmeyen: " + ", ".join(yok))
    kars("sınav sorusu", ders_quiz, p_soru)
    kars("sınav şıkkı", ders_quiz * 4, p_secenek)
    kars("hatırla sorusu", ders_hatirla, p_hat)
    kars("alıştırma", ders_ali, p_ali)
    kars("kaynak bağlantısı", ders_kaynak, p_kaynak)
    kars("cevap paragrafı (hatırla+sınav)", ders_hatirla + ders_quiz, p_cevap)
    kart_disp = sum(v.get("disp", 0) for v in man.values())
    kars("ayrı satır formül (formül PNG + kart içi)", ders_display, p_img["form"] + kart_disp)
    bilgi.append(f"BİLGİ  türetme kartı {p_img['tur']} (adımlar kaynak HTML'den sayılır, yazıya tekrarlanmaz)")
    # sayı denetimi
    noksan = ders_say - p_say
    yeni = [k for k in p_say if k not in ders_say]
    bilgi.append(f"{'TAMAM ' if not noksan else 'EKSİK '} sayılar: dersteki {sum(ders_say.values())} sayı belirteci, eksik {sum(noksan.values())}")
    if noksan: eksik.append("parçalarda eksik sayılar: " + ", ".join(f"{k}×{v}" for k, v in sorted(noksan.items())))
    if yeni: bilgi.append("BİLGİ  dersteki olmayan sayılar (kontrol et): " + ", ".join(sorted(yeni)))
    bilgi.append(f"BİLGİ  kalan işaretli formül: {kalan_isaret}; kalan YAZ yer tutucusu: {kalan_yaz}")
    if kalan_isaret: eksik.append(f"{kalan_isaret} işaretli (<mark>) satır içi formül çevrilmedi")
    print("\n".join(bilgi))
    print("\nSONUÇ: " + ("hiç eksik yok" if not eksik else f"{len(eksik)} eksik:"))
    for e in eksik: print("  - " + e)
    return not eksik


# =========================================================== önizleme (700 px Medium sütunu)
ONIZ_CSS = """
body{margin:0;width:700px;background:#fff;color:#242424;font-family:charter,Georgia,Cambria,"Times New Roman",serif;
  font-size:21px;line-height:1.58;letter-spacing:-.003em}
.sut{padding:24px 10px 40px;box-sizing:border-box;width:700px}
h1{font:700 40px/1.15 "Segoe UI",system-ui,sans-serif;letter-spacing:-.016em;margin:0 0 20px}
h2{font:700 30px/1.25 "Segoe UI",system-ui,sans-serif;margin:46px 0 -14px}
h3{font:700 22px/1.3 "Segoe UI",system-ui,sans-serif;margin:34px 0 -10px}
p{margin:29px 0 0}ul,ol{margin:29px 0 0;padding-left:30px}li{margin:0 0 14px}
figure{margin:44px 0 0;text-align:center}figure img{max-width:100%;height:auto}
figcaption{font:14px/1.4 "Segoe UI",sans-serif;color:#6b6b6b;margin-top:12px}
pre{background:#f2f2f2;padding:20px;margin:32px 0 0;font:15px/1.5 Consolas,monospace;overflow-x:auto;white-space:pre;tab-size:4}
code{background:#f2f2f2;font:.85em Consolas,monospace;padding:2px 4px}
blockquote{margin:32px 0 0;padding-left:23px;border-left:3px solid #242424;font-style:italic}
blockquote p{margin:0}a{color:inherit;text-decoration:underline}
"""


def onizleme(yol):
    d = yukle_ders(yol); cikti = cikti_klasoru(d)
    os.makedirs(os.path.join(cikti, "gorsel", "kaynak"), exist_ok=True)
    for f in sorted(os.listdir(cikti)):
        m = re.fullmatch(r"parca-(\d+)\.html", f)
        if not m: continue
        s = open(os.path.join(cikti, f), encoding="utf-8").read()
        body = re.search(r"<body>(.*)</body>", s, re.S).group(1).replace('src="gorsel/', 'src="../')
        pg = (f'<!doctype html><html lang="tr"><head><meta charset="utf-8"><style>{ONIZ_CSS}</style>'
              "<script>window.addEventListener('load',function(){document.body.dataset.h=document.documentElement.scrollHeight;});</script>"
              f'</head><body><div class="sut">{body}</div></body></html>')
        yol_p = os.path.join(cikti, "gorsel", "kaynak", f"onizleme-parca-{m.group(1)}.html")
        open(yol_p, "w", encoding="utf-8").write(pg)
        url = "file:///" + yol_p.replace("\\", "/")
        r = edge("--window-size=700,2000", "--dump-dom", url)
        h = re.search(r'data-h="(\d+)"', r.stdout)
        if not h: raise SystemExit("önizleme yüksekliği ölçülemedi")
        h = int(h.group(1)); out = os.path.join(cikti, f"onizleme-parca-{m.group(1)}.png")
        edge("--force-device-scale-factor=1", f"--window-size=700,{h}", f"--screenshot={out}", url, timeout=180)
        print(f"onizleme-parca-{m.group(1)}.png  yükseklik {h}  PNG {png_boyut(out)}")


# =========================================================== modül kipi (--modul 3.1)
# Birim modüldür: modülün bütün konuları tek yazıda, sırayla. Çıktı: yazilar\moduller\<aşama.modül>\
#   {yazi.html, yazi.md, gorsel\, gist\ (+ gistler.json), elle.json, donusum-raporu.txt}
# elle.json (betik yazmaz): baslik_alt, onizleme_baslik, kazanimlar [..], ozet [..], konu_kisa_ad {"1": ..}, satir_ici {..}
# Konuların satır içi formül düzeltmeleri yazilar\dersler\<aşama.ders>\elle.json içinden (satir_ici) okunur.
sys.path.insert(0, os.path.join(os.path.dirname(KOK), "araclar"))


def modul_bilgisi(kod):
    """'3.1' -> (aşama no, modül sözlüğü, aşama sözlüğü, konu haritası)."""
    from dizin_uret import asama_oku
    from modul_sayfasi_uret import konu_haritasi
    an, mn = (int(x) for x in kod.split("."))
    a = asama_oku(an)
    mo = next((m for m in a["moduller"] if m["no"] == mn), None)
    if mo is None: raise SystemExit(f"modül yok: {kod}")
    return an, mo, a, konu_haritasi(a)


def modul_cikti(kod): return CIKTI_UST[0] or os.path.join(YAZI, "moduller", kod)


def yayin_url(kod):
    """yayin.json değeri: modül anahtarı ("3.1") -> adres ya da {"1": adres}."""
    v = YAYIN.get(kod)
    return v.get("1") if isinstance(v, dict) else v


def konulari_yukle(kod):
    """Modülün konu derslerini Ders nesnesi olarak yükler (göndermeler çevrilmiş, görsel adları "kK-" önekli)."""
    global ELLE
    from modul_sayfasi_uret import html_gonderme_cevir
    an, mo, a, harita = modul_bilgisi(kod)
    cikti = modul_cikti(kod)
    me = {}
    if os.path.exists(os.path.join(cikti, "elle.json")):
        me = json.load(open(os.path.join(cikti, "elle.json"), encoding="utf-8"))
    yayin_yukle(); GISTURL.clear()
    yol_gl = os.path.join(cikti, "gist", "gistler.json")
    if os.path.exists(yol_gl):
        for g in json.load(open(yol_gl, encoding="utf-8")):
            if g.get("url"): GISTURL[g["dosya"]] = g["url"]
    ST.update(toplam=0, oto=0, elle=0, yedek=0, yedek_liste={})
    konular = []
    for k, dd in enumerate(mo["dersler"], 1):
        dkl = os.path.join(YAZI, "dersler", f"{an}.{dd['sira']:02d}")
        de = json.load(open(os.path.join(dkl, "elle.json"), encoding="utf-8")) if os.path.exists(os.path.join(dkl, "elle.json")) else {}
        ELLE = {"parcalar": {}, "baglantilar": {}, "satir_ici": {**de.get("satir_ici", {}), **me.get("satir_ici", {})}}
        ON_ISLE[0] = lambda s, an=an, mn=mo["no"]: html_gonderme_cevir(s, an, mn, harita)
        DOSYA_ONEK[0] = f"k{k}-"
        try:
            d = Ders(os.path.join(KOK, "lessons", dd["dosya"]))
        finally:
            ON_ISLE[0] = None; DOSYA_ONEK[0] = ""
        d.konu_no, d.konu_ad, d.ders_klasoru = k, dd["ad"], dkl
        kisa = me.get("konu_kisa_ad", {}).get(str(k)) or de.get("gist_kisa_ad") or re.sub(r"^\d+-", "", dd["dosya"][:-5])
        konu_gist_adlandir(d, an, mo, kisa)
        konular.append(d)
    return an, mo, me, konular, cikti


def konu_gist_adlandir(d, an, mo, kisa):
    """Gist: ders-<a>-<m>-<konu-kisa-adi>.py / -cikti.txt; birden çok blok varsa -1, -2."""
    onek = f"ders-{an}-{mo['no']}-{kisa}"
    eh = [b for b, h in d._kodlar if not kisa_pre(b["t"])]
    nk = sum(1 for b in eh if not b["cikti"]); nc = sum(1 for b in eh if b["cikti"])
    d.gistler = []; ik = ic = 0
    for b, h in d._kodlar: b["gist"] = None
    for b in eh:
        if b["cikti"]:
            ic += 1; sfx = f"-{ic}" if nc > 1 else ""
            b["gist"] = f"{onek}{sfx}-cikti.txt"; ac = "kod çıktısı" + (f" {ic}" if nc > 1 else "")
        else:
            ik += 1; sfx = f"-{ik}" if nk > 1 else ""
            b["gist"] = f"{onek}{sfx}.py"; ac = "kod" + (f" {ik}" if nk > 1 else "")
        d.gistler.append({"dosya": b["gist"], "aciklama": f"{SERI} {an}.{mo['no']} — {mo['ad']}: {d.konu_ad} ({ac})",
                          "icerik": b["t"]})


def konu_basligi(d): return f"Konu {d.konu_no}: {d.konu_ad}"


def kaynak_birlestir(konular):
    """Konuların birincil kaynak listelerini birleştirir; aynı adres bir kez yazılır, açıklamalar konu konu eklenir."""
    sira, har = [], {}
    for d in konular:
        for sid, h2, bl in d.bolumler:
            if sid != "kaynak": continue
            for b in bl:
                if b["k"] != "list": continue
                for it in b["items"]:
                    it = strip_ends(it)
                    if it and it[0][0] == "a":
                        anahtar, bas, geri = it[0][1], [it[0]], it[1:]
                    else:
                        anahtar, bas, geri = t_plain(it), [], it
                    if geri and geri[0][0] == "t": geri = [("t", re.sub(r"^\s*—\s*", "", geri[0][1]))] + geri[1:]
                    geri = strip_ends(geri)
                    if anahtar not in har:
                        har[anahtar] = {"bas": bas, "aciklama": []}; sira.append(anahtar)
                    har[anahtar]["aciklama"].append((d.konu_no, geri))
    out = []
    for i, an in enumerate(sira, 1):
        v = har[an]; t = [("t", f"Kaynak {i}: ")] + v["bas"]
        for j, (k, g) in enumerate(v["aciklama"]):
            if not g: continue
            if j and not re.search(r"[.!?]$", t_plain(t)): t.append(("t", "."))
            t += [("t", " — " if j == 0 else " "), ("t", f"Konu {k}: ")] + g
        out.append(t)
    return out


def konu_ogeleri(d):
    """Konunun gövdesi: bölüm başlıkları H3, alt başlıklar H4; kaynak bölümü sona taşınır."""
    o = []
    for sid, h2, bl in d.bolumler:
        if sid == "kaynak": continue
        o.append(("h", 3, h2))
        no = 0
        for b in bl:
            if b["k"] == "h3": o.append(("h", 4, b["t"])); continue
            if b["k"] == "hatirla":
                no += 1; o += ogeler(dict(b, no=no)); continue
            if b["k"] == "p" and b.get("sinav_giris"):
                o.append(("p", strip_ends(b["t"]) + [("t", " Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.")]))
                continue
            o += ogeler(b)
    return o


def konu_bloklari(d, kaynak_dahil=False):
    return [b for sid, h2, bl in d.bolumler if kaynak_dahil or sid != "kaynak" for b in bl]


def kod_dizisi(bl):
    """Kod metinleri belge sırasıyla; yan yana iki kısa blok yazıda tek satır dizisi olur, birleştirilir."""
    NL = chr(10)
    out = []; onceki_kisa = False
    for b in bl:
        if b["k"] == "kutu": out += kod_dizisi(b["bloklar"]); onceki_kisa = False; continue
        if b["k"] != "kod": onceki_kisa = False; continue
        x = b["t"].strip(NL)
        if kisa_pre(x):
            x = NL.join(l.rstrip() for l in x.split(NL) if l.strip())
            if onceki_kisa: out[-1] += NL + x
            else: out.append(x)
            onceki_kisa = True
        else: out.append(x); onceki_kisa = False
    return out


def modul_yazi(an, mo, me, konular):
    kod = f"{an}.{mo['no']}"
    tum = [b for d in konular for b in konu_bloklari(d)]
    kaynaklar = kaynak_birlestir(konular)
    sure = sure_dk(tum) + sum(len(re.findall(r"\w+", t_plain(x))) for x in kaynaklar) / DK_KELIME
    dk = max(1, round(sure))
    alt = me.get("baslik_alt", "")
    baslik = f"{SERI} {kod} — {mo['ad']}" + (f": {alt}" if alt else "")
    ob = me.get("onizleme_baslik") or (baslik if len(baslik) <= BASLIK_MAX else None)
    o = [("p", [("t", f"Derin Öğrenme Türkçe · Aşama {an} · Ders {kod} · Okuma süresi: yaklaşık {dk} dk")])]
    o.append(("p", [("b", [("t", "Bu dersin sonunda:")])]))
    if me.get("kazanimlar"): o.append(("list", False, [mini(x) for x in me["kazanimlar"]]))
    else: o.append(("c", "YAZ: kazanimlar (elle.json)"))
    o.append(("h", 2, [("t", "Bu derste")]))
    o.append(("list", False, [[("t", konu_basligi(d))] for d in konular]))
    for d in konular:
        o.append(("h", 2, [("t", konu_basligi(d))]))
        o += konu_ogeleri(d)
    # cevaplar: konu konu
    o.append(("h", 2, [("t", "Cevaplar")]))
    for d in konular:
        hat = [b for sid, h2, bl in d.bolumler if sid == "hatirla" for b in bl if b["k"] == "hatirla"]
        sor = [b for b in konu_bloklari(d) if b["k"] == "soru"]
        if not hat and not sor: continue
        o.append(("h", 3, [("t", konu_basligi(d))]))
        if hat:
            o.append(("h", 4, [("t", "Önce hatırla")]))
            for j, b in enumerate(hat, 1):
                for a in b["a"]: o.append(("p", [("b", [("t", f"Soru {j}.")]), ("t", " ")] + a))
        if sor:
            o.append(("h", 4, [("t", "Kendini sına")]))
            for b in sor:
                o.append(("p", [("b", [("t", f"Soru {b['no']}: {'abcd'[b['dogru']]})")]), ("t", " ")] + b["acik"]))
    o.append(("h", 2, [("t", "Ders özeti")]))
    if me.get("ozet"): o.append(("list", False, [mini(x) for x in me["ozet"]]))
    else: o.append(("c", "YAZ: ozet (elle.json)"))
    # gezinme: modül komşuları
    o.append(("h", 2, [("t", "Gezinme")]))
    from dizin_uret import asama_oku
    mods = asama_oku(an)["moduller"]
    def komsu(no, etiket):
        m = next((x for x in mods if x["no"] == no), None)
        if not m: return [("t", f"{etiket}: yok")]
        ad = f"{SERI} {an}.{no} — {m['ad']}"; u = yayin_url(f"{an}.{no}")
        return [("t", f"{etiket}: ")] + ([("a", u, [("t", ad)])] if u else [("t", ad + " (yakında)")])
    gz = [komsu(mo["no"] - 1, "Önceki ders"), komsu(mo["no"] + 1, "Sonraki ders"),
          [("t", "Aşama dizini: "), ("a", DIZIN_URL, [("t", f"{SERI} {an} — {asama_adi()}: dizin")])],
          [("t", "Kod (depo): "), ("a", DEPO, [("t", DEPO)])]]
    o.append(("list", False, gz))
    o.append(("h", 2, [("t", "Kaynaklar")]))
    o += [("p", x) for x in kaynaklar]
    o.append(("p", [("t", KAPANIS)]))
    resim = sum(resim_say(b) for b in tum)
    kelime_say = sum(kelime(b) for b in tum)
    return {"baslik": baslik, "onizleme": ob, "dk": dk, "ogeler": o, "resim": resim, "kelime": kelime_say,
            "baslik_eksik": not alt}


def modul_uret(kod, gorselsiz=False):
    an, mo, me, konular, cikti = konulari_yukle(kod)
    os.makedirs(cikti, exist_ok=True)
    y = modul_yazi(an, mo, me, konular)
    # gist
    kl = os.path.join(cikti, "gist"); os.makedirs(kl, exist_ok=True)
    gl = [g for d in konular for g in d.gistler]
    for g in gl:
        with open(os.path.join(kl, g["dosya"]), "w", encoding="utf-8", newline="\n") as f: f.write(g["icerik"] + "\n")
    liste = [{"dosya": g["dosya"], "aciklama": g["aciklama"], "url": GISTURL.get(g["dosya"])} for g in gl]
    with open(os.path.join(kl, "gistler.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(liste, f, ensure_ascii=False, indent=2); f.write("\n")
    eski = set(os.listdir(kl)) - {g["dosya"] for g in gl} - {"gistler.json"}
    for f in eski: os.remove(os.path.join(kl, f))          # artık kullanılmayan Gist dosyaları
    p = {"baslik": y["baslik"], "baslik_eksik": y["baslik_eksik"], "n": 1, "ogeler": y["ogeler"]}
    with open(os.path.join(cikti, "yazi.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(parca_html(p).replace("parcalar.1.baslik_alt", "baslik_alt"))
    with open(os.path.join(cikti, "yazi.md"), "w", encoding="utf-8", newline="\n") as f: f.write(parca_md(p))
    man = {}; sayac = Counter(); yeni = []
    if not gorselsiz:
        for d in konular:
            _, s = gorselleri_uret(d, cikti, man=man, yedek=(os.path.join(d.ders_klasoru, "gorsel"), f"k{d.konu_no}-"))
            for k, v in s.items():
                if isinstance(v, list): sayac[k] = sayac.get(k, []) + v
                else: sayac[k] += v
        g = os.path.join(cikti, "gorsel")
        for f in os.listdir(g):                                # artık kullanılmayan görseller
            if f.endswith(".png") and f[:-4] not in man: os.remove(os.path.join(g, f))
    L = [f"Dönüşüm raporu: Ders {kod} (modül {mo['no']}: {mo['ad']}) -> yazilar/moduller/{kod}", "",
         f"Konular: " + "; ".join(f"{d.konu_no}. {os.path.basename(d.yol)}" for d in konular),
         f"Okuma: ~{y['dk']} dk, {y['kelime']} kelime, {y['resim']} görsel (okuma = kelime/{DK_KELIME} + görsel×{GORSEL_SN} sn)", "",
         f"Tam başlık ({len(y['baslik'])} karakter): {y['baslik']}",
         f"Önizleme ({len(y['onizleme'] or '')} karakter): " + (y["onizleme"] or "YAZ: onizleme_baslik (elle.json)"), "",
         f"Gist dosyaları: {len(liste)} (gist\\gistler.json; adresi yazılan {sum(1 for g in liste if g['url'])})"]
    L += [f"  {g['dosya']}  |  {g['aciklama']}  |  {g['url'] or 'adres yok'}" for g in liste]
    kisa = sum(1 for d in konular for b, h in d._kodlar if kisa_pre(b["t"]))
    if kisa: L.append(f"  Gist olmayan kısa blok: {kisa} (satır içi <code> satırları)")
    L += ["", f"Satır içi formül: {ST['toplam']} (otomatik {ST['oto']}, elle.json ile {ST['elle']}, işaretli {ST['toplam'] - ST['oto'] - ST['elle']})",
          f"  otomatik olanların {ST['yedek']} tanesi <code> içinde düz ASCII simge:"]
    L += [f"    {t}   ->   <code>{c}</code>" for t, c in sorted(ST["yedek_liste"].items())]
    if not gorselsiz:
        L += [f"Görsel: {len(man)} dosya ({sayac['üretildi']} üretildi, {sayac['önbellek']} önbellekten; "
              f"bunun {sayac['ders önbelleği']} tanesi konu dersinin klasöründen kopyalandı)"]
        if sayac.get("yeni"): L.append("  yeniden çizilen (gözle denetle): " + ", ".join(sayac["yeni"]))
        if sayac.get("bolunen"): L.append("  satırlara bölünen formül: " + ", ".join(sayac["bolunen"]))
        if sayac.get("tasan"): L.append("  UYARI: en küçük boyutta da sığmayan görsel (gözle bak): " + ", ".join(sayac["tasan"]))
    for d in konular:
        for i, k in d.svg_onarim:
            L.append(f"  DERS HATASI: konu {d.konu_no} şekil {i} SVG'sinde {k} bozuk nokta çifti PNG'de onarıldı")
    # türetme kartındaki formüller PNG'de MathJax ile çizilir; yalnız yazıda kalan işaretler sayılır
    isaretli = sorted({html.unescape(t) for t in re.findall(r'<mark data-tex="([^"]*)"',
                                                           open(os.path.join(cikti, "yazi.html"), encoding="utf-8").read())})
    if isaretli: L += ["", "İŞARETLİ satır içi formüller (yazi.html içinde <mark data-tex=...>):"] + [f"  {t}" for t in isaretli]
    yer = sum(1 for x in y["ogeler"] if x[0] == "c" and x[1].startswith("YAZ")) + y["baslik_eksik"]
    if yer: L += ["", f"ELLE YAZILACAK: {yer} yer (elle.json)"]
    open(os.path.join(cikti, "donusum-raporu.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def _govde_sayilari(d):
    """Konu dersindeki sayılar: başlık/gezinme, SVG, pre, kaynak bölümü ve kapanış kutusu hariç (göndermeler çevrilmiş)."""
    ham = re.sub(r"<svg.*?</svg>", "", d.kaynak, flags=re.S)
    ham = re.sub(r"<pre.*?</pre>", "", ham, flags=re.S)
    govde = re.search(r"</header>(.*)<nav class=\"alt\">", ham, re.S).group(1)
    govde = re.sub(r'<section id="kaynak">.*?</section>', "", govde, flags=re.S)
    return sayilar(html.unescape(re.sub(r"<[^>]+>", " ", govde)))


def modul_denetle(kod):
    an, mo, me, konular, cikti = konulari_yukle(kod)
    yol = os.path.join(cikti, "yazi.html")
    if not os.path.exists(yol): raise SystemExit("yazi.html yok: önce dönüştür")
    s = open(yol, encoding="utf-8").read()
    man = json.load(open(os.path.join(cikti, "gorsel", "manifest.json"), encoding="utf-8")) if os.path.exists(os.path.join(cikti, "gorsel", "manifest.json")) else {}
    gliste = json.load(open(os.path.join(cikti, "gist", "gistler.json"), encoding="utf-8"))
    g_dosya = {g["dosya"] for g in gliste}; g_url = {g["url"]: g["dosya"] for g in gliste if g.get("url")}
    eksik, bilgi = [], []
    # ---- kurallar
    yorumsuz = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    if "<pre" in s: eksik.append("<pre> var (kod Gist olmalı)")
    if "<figcaption" in s: eksik.append("<figcaption> var")
    if "Claude" in yorumsuz: eksik.append("'Claude' geçiyor")
    if re.search(r"<li>\s*<a[\s>]", yorumsuz): eksik.append("bağlantıyla başlayan <li> var")
    if re.search(r"<p>\s*</p>", yorumsuz): eksik.append("boş <p> var")
    gv = re.search(r"<body>\n(.*)\n</body>", s, re.S)
    if gv and any(not ln.strip() for ln in gv.group(1).split("\n")): eksik.append("boş satır var")
    if "<mark" in s: eksik.append(f"{s.count('<mark')} işaretli (<mark>) satır içi formül")
    if "YAZ:" in s: eksik.append(f"{s.count('YAZ:')} YAZ yer tutucusu")
    for dsy in re.findall(r"<p>GIST:([^<]+)</p>", s):
        if dsy not in g_dosya: eksik.append(f"GIST:{dsy} gistler.json'da yok")
    ob = me.get("onizleme_baslik") or html.unescape(re.search(r"<title>(.*?)</title>", s, re.S).group(1))
    bilgi.append(f"BİLGİ  önizleme başlığı {len(ob)} karakter: {ob}")
    if len(ob) > BASLIK_MAX: eksik.append(f"önizleme başlığı {len(ob)} karakter (en çok {BASLIK_MAX})")
    for ad, v in man.items():
        if v["boyut"][1] > 6000 or v["boyut"][0] != 2800 and v["tur"] != "formul": eksik.append(f"görsel boyutu şüpheli: {ad} {v['boyut']}")
    # ---- yazıyı bölümlere ayır
    body = find_all(parse_html(re.sub(r"<!--.*?-->", "", s, flags=re.S)), "body")[0]
    kisim = {}; ad = "baş"; cev_konu = None
    for k in body.kids:
        if not isinstance(k, Node) or k.tag == "h1": continue
        if k.tag == "h2":
            t = text_of(k).strip(); m = re.match(r"Konu (\d+): ", t)
            ad = f"konu{m.group(1)}" if m else t; cev_konu = None; continue
        if ad == "Cevaplar" and k.tag == "h3":
            m = re.match(r"Konu (\d+): ", text_of(k).strip()); cev_konu = m.group(1) if m else None; continue
        anahtar = f"cevap{cev_konu}" if ad == "Cevaplar" and cev_konu else ad
        kisim.setdefault(anahtar, []).append(k)
    for zorunlu in ("Bu derste", "Cevaplar", "Ders özeti", "Gezinme", "Kaynaklar"):
        if zorunlu not in kisim and not (zorunlu == "Cevaplar"): eksik.append(f"bölüm yok: {zorunlu}")
    kaynak_metin = " ".join(text_of(x) for x in kisim.get("Kaynaklar", []))
    kaynak_href = {a.a.get("href") for x in kisim.get("Kaynaklar", []) for a in ([x] if x.tag == "a" else find_all(x, "a"))}
    toplam_kaynak_ders = Counter(); toplam = Counter(); gorulen_kaynak = set()
    for d in konular:
        n = d.konu_no; et = f"konu {n}"
        dugum = kisim.get(f"konu{n}", []); cev = kisim.get(f"cevap{n}", [])
        if not dugum: eksik.append(f"{et}: yazıda yok"); continue
        h3, h4, pre, img, say = [], [], [], Counter(), Counter()
        soru = secenek = hat = ali = 0; bolum = ""; tampon = []
        for k in dugum:
            ks = (k.tag == "p" and len(k.kids) == 1 and isinstance(k.kids[0], Node) and k.kids[0].tag == "code")
            if not ks and tampon: pre.append("\n".join(tampon)); tampon = []
            if ks: tampon.append(text_of(k).rstrip()); continue
            if k.tag == "h3": bolum = text_of(k).strip(); h3.append(bolum); say.update(sayilar(bolum)); continue
            if k.tag == "h4": h4.append(text_of(k).strip()); say.update(sayilar(text_of(k))); continue
            tt = text_of(k).strip()
            if k.tag == "p" and (tt.startswith("GIST:") or tt in g_url):
                dsy = tt[5:] if tt.startswith("GIST:") else g_url[tt]
                yg = os.path.join(cikti, "gist", dsy)
                pre.append(open(yg, encoding="utf-8").read().strip("\n") if os.path.exists(yg) else "")
                if not os.path.exists(yg): eksik.append(f"Gist dosyası yok: {dsy}")
                continue
            for x in [k] + find_all(k):
                if x.tag == "img":
                    src = x.a.get("src", ""); nm = os.path.basename(src)[:-4]
                    if not nm.startswith(f"k{n}-"): eksik.append(f"{et}: başka konunun görseli: {nm}")
                    img[nm.split("-")[1]] += 1
                    if not os.path.exists(os.path.join(cikti, src.replace("/", os.sep))): eksik.append(f"PNG yok: {src}")
                    for tx in man.get(nm, {}).get("tex", []): say.update(gorsel_tex_sayilari(man.get(nm, {}), tx))
                elif x.tag == "li" and bolum == "Kendin yap": ali += 1
            if k.tag == "p":
                if bolum == "Önce hatırla" and re.match(r"Soru \d+( \((Ders|Konu) [^)]*\))?\.", tt): hat += 1
                elif re.match(r"Soru \d+\.", tt): soru += 1
                elif re.match(r"[abcd]\) ", tt): secenek += 1
            say.update(sayilar(text_of(k)))
        if tampon: pre.append("\n".join(tampon))
        p_cevap = sum(1 for x in cev if x.tag == "p")
        for x in cev: say.update(sayilar(text_of(x)))
        # ders tarafı
        ders_h2 = [t_plain(h2) for sid, h2, bl in d.bolumler if sid != "kaynak"]
        ders_h3 = [t_plain(b["t"]) for b in konu_bloklari(d) if b["k"] == "h3"]
        ders_pre = kod_dizisi(konu_bloklari(d))
        sec = {x.a.get("id"): x for x in find_all(d.dom, "section")}
        n_quiz = len(find_all(d.dom, "div", "quiz")); n_hat = hatirla_say(d.dom)
        n_ali = len(find_all(sec["alistirma"], "li")) if "alistirma" in sec else 0
        n_disp = len(re.findall(r"(?<!\\)\\\[", re.sub(r"<svg.*?</svg>", "", d.kaynak, flags=re.S)))
        kart_disp = sum(v.get("disp", 0) for a_, v in man.items() if a_.startswith(f"k{n}-"))
        def kars(ad_, a, b):
            ok = a == b
            if isinstance(a, list):
                if ok: bilgi.append(f"TAMAM  {et} {ad_}: {len(a)} öğe"); return
                fark = [x for x in a if x not in b] + [x for x in b if x not in a]
                a, b = f"{len(a)} öğe", f"{len(b)} öğe; farklı: {[x[:60] for x in fark][:4]}"
            bilgi.append(f"{'TAMAM ' if ok else 'EKSİK '} {et} {ad_}: ders {a}, yazı {b}")
            if not ok: eksik.append(f"{et} {ad_}: ders {a}, yazı {b}")
        kars("bölüm (h2 -> H3)", ders_h2, h3)
        kars("alt başlık (h3 -> H4)", ders_h3, h4)
        kars("şekil", len(d.svgs), img["sek"])
        kars("tablo", len(find_all(d.dom, "table")), img["tab"])
        kars("kod blokları (birebir metin)", ders_pre, pre)
        kars("Gist dosyası", sum(1 for x in ders_pre if not kisa_pre(x)), len(d.gistler))
        kars("ayrı satır formül", n_disp, img["form"] + kart_disp)
        kars("sınav sorusu", n_quiz, soru)
        kars("sınav şıkkı", n_quiz * 4, secenek)
        kars("hatırla sorusu", n_hat, hat)
        kars("alıştırma", n_ali, ali)
        kars("cevap paragrafı", n_hat + n_quiz, p_cevap)
        ds = _govde_sayilari(d); noksan = ds - say
        bilgi.append(f"{'TAMAM ' if not noksan else 'EKSİK '} {et} sayılar: {sum(ds.values())} belirteç, eksik {sum(noksan.values())}")
        if noksan: eksik.append(f"{et} eksik sayılar: " + ", ".join(f"{k}×{v}" for k, v in sorted(noksan.items())))
        # kaynak
        ks_ = sec.get("kaynak")
        for a in find_all(ks_, "a") if ks_ is not None else []:
            if a.a.get("href") not in kaynak_href: eksik.append(f"{et}: kaynak bağlantısı yok: {a.a.get('href')}")
        if ks_ is not None:
            for li in find_all(ks_, "li"):
                toplam_kaynak_ders.update(sayilar(text_of(li)))
                a0 = find_all(li, "a")
                if a0 and a0[0].a.get("href") in gorulen_kaynak:      # aynı kaynak yazıda bir kez: adı bir kez sayılır
                    toplam_kaynak_ders.subtract(sayilar(text_of(a0[0])))
                if a0: gorulen_kaynak.add(a0[0].a.get("href"))
        for g in d.gistler: toplam["gist"] += 1
    ks_yazi = sayilar(re.sub(r"(Kaynak|Konu) \d+:", " ", kaynak_metin))
    noksan = toplam_kaynak_ders - ks_yazi
    bilgi.append(f"{'TAMAM ' if not noksan else 'EKSİK '} kaynak sayıları: eksik {sum(noksan.values())}; "
                 f"{len(kaynak_href)} ayrı kaynak bağlantısı")
    if noksan: eksik.append("Kaynaklar'da eksik sayılar: " + ", ".join(f"{k}×{v}" for k, v in sorted(noksan.items())))
    gecen = set(re.findall(r"<p>GIST:([^<]+)</p>", s)) | {g_url[u] for u in re.findall(r"<p>(https://gist\.github\.com/[^<\s]+)</p>", s) if u in g_url}
    if g_dosya - gecen: eksik.append("gistler.json'da olup yazıda geçmeyen: " + ", ".join(sorted(g_dosya - gecen)))
    print("\n".join(bilgi))
    print("\nSONUÇ: " + ("hiç eksik yok" if not eksik else f"{len(eksik)} eksik:"))
    for e in eksik: print("  - " + e)
    return not eksik


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dersi Medium parçalarına dönüştürür.")
    ap.add_argument("ders", nargs="?"); ap.add_argument("--denetle", action="store_true")
    ap.add_argument("--modul", default=None, help="modül kipi: aşama.modül (ör. 3.1); konuların hepsi tek yazı")
    ap.add_argument("--onizleme", action="store_true"); ap.add_argument("--gorselsiz", action="store_true")
    ap.add_argument("--bol", action="store_true", help="dersi eski düzende 2-4 parçaya böler (varsayılan: tek yazı)")
    ap.add_argument("--cikti", default=None, help="çıktı klasörü (varsayılan yazilar\\dersler\\<ders>)")
    a = ap.parse_args()
    if a.cikti: CIKTI_UST[0] = os.path.abspath(a.cikti)
    BOL[0] = a.bol
    if a.modul:
        if a.denetle: sys.exit(0 if modul_denetle(a.modul) else 1)
        modul_uret(a.modul, a.gorselsiz); sys.exit(0)
    if not a.ders: ap.error("ders dosyası ya da --modul gerekli")
    yol = a.ders if os.path.isabs(a.ders) else os.path.join(KOK, a.ders)
    if a.denetle: sys.exit(0 if denetle(yol) else 1)
    elif a.onizleme: onizleme(yol)
    else: uret(yol, a.gorselsiz)
