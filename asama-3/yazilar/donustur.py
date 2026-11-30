# Dersi Medium parçalarına dönüştürür (kural: YAZI-PLANI.md).
# Kullanım (asama-3 klasöründen):
#   .venv\Scripts\python.exe yazilar\donustur.py lessons\0001-noron-ve-dogrusal-katman.html
#   ... --denetle      ders ile üretilen parçaları karşılaştırır (başlık, şekil, kod, soru, sayı)
#   ... --onizleme     parçaları 700 px Medium sütununda PNG'ye çevirir
#   ... --gorselsiz    PNG üretmeden yalnız metin dosyalarını yazar
#   ... --cikti KLASOR çıktıyı yazilar\dersler\<ders> yerine KLASOR'e yazar (elle.json oradan okunur)
# Çıktı: yazilar\dersler\<aşama.ders>\{parca-N.html, parca-N.md, gorsel\*.png, gist\*, donusum-raporu.txt}
# Elle yazılan metinler: yazilar\dersler\<aşama.ders>\elle.json (betik bu dosyaya yazmaz).
# Gist: dersteki her <pre> (8 satır ve üstü) gist\ altına dosya olur; parçada yalnız Gist adresi (ya da GIST:<dosya>
#   yer tutucusu) durur. Adresleri gist\gistler.json içine elle yaz; betik yeniden çalışınca yerine koyar.
# Yayın haritası: yazilar\yayin.json  {"3.01": {"1": "<Medium adresi>", "2": "..."}}  (gezinme bağlantıları)
import argparse, hashlib, html, json, math, os, re, shutil, subprocess, sys, tempfile
from collections import Counter
from html.parser import HTMLParser

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # asama-3
YAZI = os.path.join(KOK, "yazilar")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
MJ = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js"
DEPO = "https://github.com/rose-omer/ml-yol-haritasi"
SERI = "Derin Öğrenme"
HEDEF_DK = 15          # parça üst sınırı (dakika)
DK_KELIME = 200        # dakikada kelime
GORSEL_SN = 12         # görsel başına saniye
INLINE_KOD = True      # satır içi kod <code> olarak yazılır (planda yok; AKTARMA.md'ye bak)
NBSP = "\u00a0"
DIZIN_URL = "https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html"
BASLIK_MAX = 100       # Medium \u00f6nizleme ba\u015fl\u0131\u011f\u0131 \u00fcst s\u0131n\u0131r\u0131
KISA_KOD = 8           # bundan az sat\u0131rl\u0131 <pre> Gist olmaz; sat\u0131r i\u00e7i <code> sat\u0131rlar\u0131 olur
CIKTI_UST = [None]     # --cikti ile verilen klas\u00f6r
GISTURL = {}           # gist dosya ad\u0131 -> adres (gistler.json)
YAYIN = {}             # yayin.json
KAPANIS = "Tak\u0131ld\u0131\u011f\u0131n ad\u0131m\u0131 yorumlara yaz; ders numaras\u0131n\u0131 ve ad\u0131m\u0131 belirt."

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
        self.t = _TOK.findall(tex); self.i = 0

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
        ps = []
        while True:
            p = self.peek()
            if p is None:
                if end: raise Unconv("kapanmayan grup")
                return ps
            if p == end:
                self.next(); return ps
            ps += self.item()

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
            n, d = self.arg(), self.arg()
            def basit(p): return not any(k in ("bin", "rel", "sp") or " " in t for t, k, s in p)
            lp = [] if basit(n) else [("(", "open", None)]
            return (lp + n + ([] if basit(n) else [(")", "close", None)]) + [("/", "ord", None)]
                    + ([] if basit(d) else [("(", "open", None)]) + d + ([] if basit(d) else [(")", "close", None)]))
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
        for sec in [k for k in main.kids if isinstance(k, Node) and k.tag == "section"]:
            sid = sec.a.get("id", "")
            h2 = [k for k in sec.kids if isinstance(k, Node) and k.tag == "h2"][0]
            rest = [k for k in sec.kids if k is not h2]
            self.bolumler.append((sid, strip_ends(inl(h2.kids)), self.bolum_bloklari(sid, rest)))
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
        return f"{onek}-{self.cnt[onek]:02d}"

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
                q = strip_ends(inl(sm.kids))
                if q and q[0][0] == "t": q[0] = ("t", re.sub(r"^Soru \d+:\s*", "", q[0][1]))
                a = [strip_ends(inl(x.kids)) for x in k.kids if isinstance(x, Node) and x.tag == "p"]
                out.append({"k": "hatirla", "q": q, "a": a})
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
            elif tg == "p":
                if re.match(r"\s*Takıldığın yeri Claude", text_of(k)):
                    out.append({"k": "p", "t": [("t", KAPANIS)], "raw": KAPANIS})   # Medium'da "Claude" yok
                else:
                    out += self.bloklar(k.kids)
            elif tg in ("ul", "ol"):
                items = [x for x in k.kids if isinstance(x, Node) and x.tag == "li"]
                if "adim" in k.cls():
                    steps = [{"t": strip_ends(inl(x.kids)), "raw": ser(x.kids)} for x in items]
                    out.append({"k": "adim", "steps": steps, "mat": any("\\(" in s["raw"] or "\\[" in s["raw"] for s in steps)})
                else:
                    out.append({"k": "list", "ord": tg == "ol", "items": [strip_ends(inl(x.kids)) for x in items]})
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
                out.append({"k": "kutu", "tur": tur, "etiket": text_of(et[0]).strip() if et else "",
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
    if k == "hatirla": return [("p", [("b", [("t", f"Soru {b['no']}.")]), ("t", " ")] + b["q"])]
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
    gruplar = [g for g in (fikir, mat, uyg) if g]
    if len(gruplar) == 3 and sure_dk(fikir) + sure_dk(mat) <= HEDEF_DK:
        gruplar = [fikir + mat, uyg]
    parts = []
    for g in gruplar: parts += sinir_bol(g)
    return parts


# =========================================================== parça gövdesi
def baslik_ad(d): return d.baslik


def parca_basligi(d, n, N, alt):
    return f"{SERI} {d.kod} · {n}/{N} — {d.baslik}" + (f": {alt}" if alt else "")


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
    o.append([("t", "Aşama dizini: ")] + bag(DIZIN_URL, f"{SERI} {d.asama} — Derin öğrenme çekirdeği: dizin"))
    o.append([("t", "Kod (depo): "), ("a", DEPO, [("t", DEPO)])])
    return o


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
    o.append(("p", [("t", f"Derin Öğrenme Türkçe · Aşama {d.asama} · Ders {d.no:02d} · Parça {n}/{N} · Okuma süresi: yaklaşık {dk} dk")]))
    if e.get("on_kosul"): o.append(("p", [("b", [("t", "Ön koşul: ")])] + mini(e["on_kosul"])))
    else: o.append(("c", "YAZ: on_kosul (elle.json: parcalar.%d.on_kosul)" % n))
    # 2 bu parçada
    o.append(("h", 2, [("t", "Bu parçada")]))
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
            t = strip_ends(b["t"]) + [("t", " Cevap anahtarı ve açıklamalar bu parçanın sonundaki Cevaplar bölümünde.")]
            o.append(("p", t)); continue
        o += ogeler(b)
    # 5 parça özeti
    o.append(("h", 2, [("t", "Parça özeti")]))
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
css = open(os.path.join(KOK, "assets", "ders.css"), encoding="utf-8").read()
css = re.sub(r"@media \(prefers-color-scheme:dark\)\{:root\{.*?\}\}", "", css, flags=re.S)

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
"""
SHRINK = ("var m=document.querySelectorAll('.m');m.forEach(function(e){var fs=parseFloat(getComputedStyle(e).fontSize);"
          "var c=e.querySelector('mjx-container');while(c&&c.scrollWidth>c.clientWidth+1&&fs>20){fs-=2;e.style.fontSize=fs+'px';}});")


def sayfa_html(govde, math):
    # getBBox kırpılmış (clip-path) öğeleri de sayar; kırpma dersin kendi viewBox'ı ile sınırlanır
    kirp = ("var sv=document.querySelector('.sayfa>svg');if(sv){var bb=sv.getBBox();var vb=sv.viewBox.baseVal;"
            "var x0=bb.x-10,y0=bb.y-10,x1=bb.x+bb.width+10,y1=bb.y+bb.height+10;"
            "if(vb&&vb.width){x0=Math.max(x0,vb.x);y0=Math.max(y0,vb.y);x1=Math.min(x1,vb.x+vb.width);y1=Math.min(y1,vb.y+vb.height);}"
            "sv.setAttribute('viewBox',[x0,y0,x1-x0,y1-y0].join(' '));"
            "sv.style.width=Math.min(1336,(x1-x0)*2.4)+'px';sv.style.margin='0 auto';}")
    olc = kirp + "document.body.dataset.h=Math.ceil(document.querySelector('.sayfa').getBoundingClientRect().height);"
    if math:
        cfg = ("<script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']]},"
               "startup:{pageReady(){return MathJax.startup.defaultPageReady().then(function(){" + SHRINK + olc + "});}}};</script>"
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
        os.makedirs(self.kaynak, exist_ok=True); self.sayac = Counter()

    def render(self, ad, govde, math=False):
        yol = os.path.join(self.kaynak, ad + ".html"); out = os.path.join(self.gorsel, ad + ".png")
        s = sayfa_html(govde, math)
        if os.path.exists(out) and os.path.exists(yol) and open(yol, encoding="utf-8").read() == s:
            self.sayac["önbellek"] += 1; return png_boyut(out)
        open(yol, "w", encoding="utf-8").write(s)
        url = "file:///" + yol.replace("\\", "/")
        r = edge("--window-size=1400,3000", "--dump-dom", url)
        m = re.search(r'data-h="(\d+)"', r.stdout)
        if not m: raise SystemExit(f"{ad}: yükseklik ölçülemedi (MathJax yüklenmedi mi?)")
        edge("--force-device-scale-factor=2", f"--window-size=1400,{int(m.group(1))}", f"--screenshot={out}", url)
        self.sayac["üretildi"] += 1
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


def kart_govde(b):
    g = f'<div class="baslik">Türetme: {b["baslik"]}</div>'
    for i, s in enumerate(b["steps"], 1):
        g += f'<div class="adim"><div class="no">{i}</div><div class="ne">{s["raw"]}</div></div>'
    if b["sonuc"]:
        g += '<div class="sonuc"><span class="etiket">' + (b["sonuc"]["etiket"] or "Sonuç") + "</span>"
        for x in b["sonuc"]["bloklar"]:
            if x["k"] == "formul": g += f'<div class="m">\\[{html.escape(x["tex"], quote=False)}\\]</div>'
            elif x["k"] == "p": g += "<p>" + ser_toks_raw(x) + "</p>"
        g += "</div>"
    return g


def ser_toks_raw(p): return p["raw"]


def gorselleri_uret(d, cikti):
    u = Uretici(cikti); man = {}
    def kayit(ad, tur, **kw):
        man[ad] = dict(tur=tur, **kw)
    def gez(bl):
        for b in bl:
            k = b["k"]
            if k == "formul":
                w, h = u.render(b["dosya"], f'<div class="m">\\[{html.escape(b["tex"], quote=False)}\\]</div>', math=True)
                kayit(b["dosya"], "formul", tex=[b["tex"]], boyut=[w, h])
            elif k == "sekil":
                w, h = u.render(b["dosya"], svg_virgul(b["svg"]))
                kayit(b["dosya"], "sekil", boyut=[w, h], aria=b["aria"])
            elif k == "tablo" and b["resim"]:
                w, h = u.render(b["dosya"], tablo_govde(b), math=True)
                kayit(b["dosya"], "tablo", tex=[h[1] for h in (b["head"] or [])] + [c[1] for r in b["rows"] for c in r], boyut=[w, h])
            elif k == "turetme":
                w, h = u.render(b["dosya"], kart_govde(b), math=True)
                tex = [s["raw"] for s in b["steps"]]; disp = 0
                if b["sonuc"]:
                    for x in b["sonuc"]["bloklar"]:
                        tex.append(x["tex"] if x["k"] == "formul" else x.get("raw", "")); disp += x["k"] == "formul"
                kayit(b["dosya"], "turetme", tex=tex, disp=disp, boyut=[w, h])
            elif k == "kutu": gez(b["bloklar"])
    for sid, h2, bl in d.bolumler: gez(bl)
    json.dump(man, open(os.path.join(u.gorsel, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return man, u.sayac


# =========================================================== ana akış
def cikti_klasoru(d): return CIKTI_UST[0] or os.path.join(YAZI, "dersler", d.kod)


def yayin_yukle():
    """yayin.json: {"3.01": {"1": url, ...}}; yoksa pilot haritasıyla oluşturulur."""
    global YAYIN
    yol = os.path.join(YAZI, "yayin.json")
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
    ders_hatirla = len(find_all(d.dom, "details"))
    ders_ali = len(find_all([s for s in find_all(d.dom, "section") if s.a.get("id") == "alistirma"][0], "li"))
    ders_kaynak = len(find_all([s for s in find_all(d.dom, "section") if s.a.get("id") == "kaynak"][0], "a"))
    ders_display = len(re.findall(r"\\\[", re.sub(r"<svg.*?</svg>", "", d.kaynak, flags=re.S)))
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
                gen = bolum in ("Bu parçada", "Parça özeti", "Gezinme")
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
                        for tx in man.get(nm, {}).get("tex", []): p_say.update(sayilar(re.sub(r"<[^>]+>", " ", html.unescape(tx))))
                    elif x.tag == "p":
                        t = text_of(x)
                        if bolum == "Önce hatırla" and re.match(r"Soru \d+\.", t): p_hat += 1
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dersi Medium parçalarına dönüştürür.")
    ap.add_argument("ders"); ap.add_argument("--denetle", action="store_true")
    ap.add_argument("--onizleme", action="store_true"); ap.add_argument("--gorselsiz", action="store_true")
    ap.add_argument("--cikti", default=None, help="çıktı klasörü (varsayılan yazilar\\dersler\\<ders>)")
    a = ap.parse_args()
    if a.cikti: CIKTI_UST[0] = os.path.abspath(a.cikti)
    yol = a.ders if os.path.isabs(a.ders) else os.path.join(KOK, a.ders)
    if a.denetle: sys.exit(0 if denetle(yol) else 1)
    elif a.onizleme: onizleme(yol)
    else: uret(yol, a.gorselsiz)
