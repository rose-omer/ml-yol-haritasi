"""Ders 0010 — Açık kaynağa katkı: küçük bir kütüphaneye yöntem eklemek.

Bu betik bir katkının bütün yaşamını bu makinede yürütür:
  1. Sorun (issue): eski uygulamadaki (Ders 07'deki beklenen_en_iyi) sessiz hatayı en küçük
     yeniden üretim örneğiyle gösterir; sürüm bilgisini toplar; sorun metnini yazar.
  2. Elle örnek: yeni (sıralama tabanlı) uygulamanın sayılarını, kaba kuvvetle ve eski
     uygulamayla karşılaştırır.
  3. Küçük kütüphane "kucukolcut": depo dosyalarını kod/cikti/0010_kutuphane/ altına yazar
     (modül, birim testi, ölçüm betiği, belge, pre-commit, CI, PR şablonu, lisans).
  4. CI'ı yerelde çalıştırır: .github/workflows/ci.yml içindeki run: adımlarını okur ve sırayla koşar.
  5. Hakem yorumu: yorumdaki durumu teste çevirir; test kalır; düzeltme sonrası geçer.
  6. pre-commit: git deposu kurar; ilk koşuda kancalar dosyaları düzeltir; ikinci koşuda geçer.
  7. Ölçüm betiğini çalıştırır: kaba kuvvet, eski uygulama, Monte Carlo, süre; iki PNG çizer.
  8. Kendi deposunu yayımlama: küçük bir ağırlık dosyası ve model kartı (Hugging Face Hub
     biçimi) üretir; YAML başlığını ve SHA-256 özetini denetler. Yükleme yapılmaz (ağ ve hesap ister).

Çalıştırma (depo kökünden):
  asama-2/.venv/Scripts/python.exe asama-9/kod/0010_katki_ornegi.py
Gerekenler: numpy, matplotlib, scikit-learn, pyyaml, pytest, ruff, pre-commit, git.
pre-commit kancaları ilk koşuda GitHub'dan indirilir (ağ gerekir); önbellek asama-9/.denetim/ altındadır.
"""

import hashlib
import itertools
import json
import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

BURASI = Path(__file__).resolve().parent
CIKTI = BURASI / "cikti"
DEPO = CIKTI / "0010_kutuphane"
ONBELLEK = BURASI.parent / ".denetim" / "0010_pre_commit_onbellek"
TOHUM = 0
ESIK_KESIN = 1e-12  # kaba kuvvet ve eski uygulama ile en büyük mutlak fark
ESIK_Z = 4.0  # Monte Carlo farkı en çok 4 standart hata


def baslik(metin):
    print(f"\n=== {metin} ===")


# ---------------------------------------------------------------- 1. Eski uygulama ve sorun
def beklenen_en_iyi_eski(degerler, n):
    """Ders 07'deki uygulama, değiştirilmeden kopyalandı (Dodge ve ark. Denklem 8)."""
    v = np.asarray(degerler, dtype=float)
    N = len(v)
    toplam = 0.0
    for u in np.unique(v):
        f_le = np.sum(v <= u) / N
        f_lt = np.sum(v < u) / N
        toplam += u * (f_le**n - f_lt**n)
    return toplam


def surum_bilgisi():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "isletim_sistemi": f"{platform.system()} {platform.release()}",
    }


def sorun_metni(gozlenen, surum):
    satirlar = [
        "### Başlık: beklenen_en_iyi geçersiz n ve boş girdide hata vermeden sayı döndürüyor",
        "",
        "**En küçük yeniden üretim örneği**",
        "```python",
        "from ders07 import beklenen_en_iyi",
        "print(beklenen_en_iyi([0.90, 0.92], 0))    # n = 0",
        "print(beklenen_en_iyi([0.90, 0.92], 2.5))  # tamsayı olmayan n",
        "print(beklenen_en_iyi([], 3))              # boş girdi",
        "```",
        "**Beklenen davranış:** üç çağrı da hata verir (n >= 1 tamsayı; girdi boş değil).",
        f"**Gözlenen davranış:** {gozlenen[0]!r}, {gozlenen[1]!r}, {gozlenen[2]!r} döner; uyarı yok.",
        "**Sürümler:** "
        + ", ".join(f"{k} {v}" for k, v in surum.items()),
        "**Ek:** n >= 1 için sonuçlar doğru (kaba kuvvetle aynı). Sorun yalnız girdi denetiminde.",
    ]
    return "\n".join(satirlar)


# ---------------------------------------------------------------- 2. Yeni uygulama (elle örnek için)
def agirliklar(N, n):
    """w_i = (i/N)^n - ((i-1)/N)^n, i = 1..N (sıralı değerlerin ağırlıkları)."""
    p = np.arange(N + 1) / N
    return np.diff(p**n)


def kaba_kuvvet(v, n):
    """N^n sıralı n'liğin hepsini dolaşır; her n'liğin en büyüğünün ortalaması."""
    return float(np.mean([max(t) for t in itertools.product(v, repeat=n)]))


# ---------------------------------------------------------------- 3. Depo dosyaları
MODUL_V1 = '''\
"""Ayar bütçesine göre beklenen en iyi doğrulama değeri.

Kaynak: Dodge ve ark. (2019), "Show Your Work: Improved Reporting of Experimental
Results", Bölüm 3, Denklem 8. Değerler sıralanır; i. sıradaki değerin ağırlığı
(i/N)^n - ((i-1)/N)^n olur. Bu toplam Denklem 8 ile aynıdır (eşit değerlerin
ağırlıkları teleskop toplamla birleşir).
"""

from __future__ import annotations

import numbers

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["beklenen_en_iyi", "beklenen_en_iyi_egrisi"]


def _degerleri_denetle(degerler: ArrayLike) -> np.ndarray:
    v = np.asarray(degerler, dtype=float)
    if v.ndim != 1:
        raise ValueError("degerler tek boyutlu olmalı")
    if v.size == 0:
        raise ValueError("degerler boş olamaz")
    if not np.all(np.isfinite(v)):
        raise ValueError("degerler NaN ya da sonsuz içeremez")
    return np.sort(v)


def _n_denetle(n: int) -> int:
    if not isinstance(n, numbers.Integral):
        raise TypeError("n tamsayı olmalı")
    if n < 1:
        raise ValueError("n en az 1 olmalı")
    return int(n)


def _agirliklar(N: int, n: np.ndarray) -> np.ndarray:
    p = np.arange(N + 1) / N
    return np.diff(p[None, :] ** n[:, None], axis=1)


def beklenen_en_iyi(degerler: ArrayLike, n: int) -> float:
    """N gözlemden, n denemelik bütçede beklenen en iyi değer (Denklem 8).

    Args:
        degerler: N doğrulama değeri (ör. rastgele aramanın N denemesi).
        n: Bütçe, deneme sayısı (n >= 1 tamsayı). n > N olabilir.

    Returns:
        Beklenen en iyi değer. n = 1 iken ortalamadır; her n için en büyük değeri aşmaz.
    """
    v = _degerleri_denetle(degerler)
    n = _n_denetle(n)
    return float(_agirliklar(v.size, np.array([n]))[0] @ v)


def beklenen_en_iyi_egrisi(degerler: ArrayLike, n_en_cok: int | None = None) -> np.ndarray:
    """n = 1, ..., n_en_cok için beklenen en iyi değerler (varsayılan n_en_cok = N)."""
    v = _degerleri_denetle(degerler)
    n_en_cok = v.size if n_en_cok is None else _n_denetle(n_en_cok)
    n = np.arange(1, n_en_cok + 1)
    return _agirliklar(v.size, n) @ v
'''

# Hakem yorumundan sonra: bool da Integral alt sınıfıdır; ayrıca reddedilir.
MODUL_V2 = MODUL_V1.replace(
    "    if not isinstance(n, numbers.Integral):\n",
    "    if isinstance(n, bool) or not isinstance(n, numbers.Integral):\n",
)

INIT = '''\
"""kucukolcut: deney sonuçları için küçük ölçüt yardımcıları."""

from kucukolcut.ayar_butcesi import beklenen_en_iyi, beklenen_en_iyi_egrisi
from kucukolcut.ozet import ortalama_std

__all__ = ["beklenen_en_iyi", "beklenen_en_iyi_egrisi", "ortalama_std"]
__version__ = "0.3.0"
'''

OZET = '''\
"""Kütüphanede önceden var olan modül: tohumlar üzerinde özet."""

import numpy as np


def ortalama_std(x):
    """Ortalama ve örneklem standart sapması (ddof=1)."""
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1))
'''

TEST_V1 = '''\
import itertools

import numpy as np
import pytest

from kucukolcut import beklenen_en_iyi, beklenen_en_iyi_egrisi

ELLE = [0.80, 0.85, 0.85, 0.90, 0.95]


@pytest.mark.parametrize(("n", "beklenen"), [(1, 0.87), (2, 0.898), (3, 0.9132)])
def test_elle_ornek(n, beklenen):
    assert beklenen_en_iyi(ELLE, n) == pytest.approx(beklenen, abs=1e-12)


def test_kaba_kuvvetle_ayni():
    rng = np.random.default_rng(0)
    v = rng.integers(0, 4, size=5) / 4  # eşit değerler bilerek var
    for n in (1, 2, 3, 4):
        kaba = np.mean([max(t) for t in itertools.product(v, repeat=n)])
        assert beklenen_en_iyi(v, n) == pytest.approx(kaba, abs=1e-12)


def test_n1_ortalama_ve_ust_sinir():
    rng = np.random.default_rng(1)
    v = rng.normal(0.9, 0.02, size=40)
    egri = beklenen_en_iyi_egrisi(v, 200)
    assert egri[0] == pytest.approx(v.mean(), abs=1e-12)
    assert np.all(np.diff(egri) >= -1e-15)  # n ile azalmaz
    assert egri[-1] <= v.max() + 1e-15


def test_sira_kaydirma_olcekleme():
    rng = np.random.default_rng(2)
    v = rng.normal(size=30)
    a, b = 2.5, -1.0
    assert beklenen_en_iyi(v[::-1], 7) == pytest.approx(beklenen_en_iyi(v, 7), abs=1e-12)
    assert beklenen_en_iyi(a * v + b, 7) == pytest.approx(a * beklenen_en_iyi(v, 7) + b, abs=1e-12)


def test_egri_tek_degerle_ayni():
    egri = beklenen_en_iyi_egrisi(ELLE, 6)
    tek = [beklenen_en_iyi(ELLE, n) for n in range(1, 7)]
    assert np.allclose(egri, tek, rtol=0, atol=1e-12)


def test_monte_carlo():
    rng = np.random.default_rng(3)
    v = rng.normal(0.88, 0.02, size=30)
    R, n = 20_000, 5
    enbuyuk = rng.choice(v, size=(R, n), replace=True).max(axis=1)
    se = enbuyuk.std(ddof=1) / np.sqrt(R)
    assert abs(enbuyuk.mean() - beklenen_en_iyi(v, n)) <= 4 * se


@pytest.mark.parametrize(
    ("degerler", "n", "hata"),
    [
        ([0.9, 0.92], 0, ValueError),
        ([0.9, 0.92], 2.5, TypeError),
        ([], 3, ValueError),
        ([0.9, float("nan")], 2, ValueError),
        ([[0.9], [0.92]], 2, ValueError),
    ],
)
def test_gecersiz_girdi(degerler, n, hata):
    with pytest.raises(hata):
        beklenen_en_iyi(degerler, n)
'''

TEST_EK = '''

def test_bool_reddedilir():
    # Hakem yorumu: True, Integral alt sınıfıdır; sessizce n = 1 sayılmamalı.
    with pytest.raises(TypeError):
        beklenen_en_iyi(ELLE, True)
'''

OLCUM_TEMIZ = '''\
"""Ölçüm betiği: beklenen_en_iyi için doğruluk ve süre ölçümü.

Kullanım: python benchmarks/olcum_ayar_butcesi.py <cikti.json>
"""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kucukolcut import beklenen_en_iyi, beklenen_en_iyi_egrisi  # noqa: E402


def eski(degerler, n):
    """Önceki döngülü uygulama (karşılaştırma için)."""
    v = np.asarray(degerler, dtype=float)
    N = len(v)
    toplam = 0.0
    for u in np.unique(v):
        toplam += u * ((np.sum(v <= u) / N) ** n - (np.sum(v < u) / N) ** n)
    return toplam


def en_kisa_sure(f, tekrar=3):
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        sureler.append(time.perf_counter() - t0)
    return min(sureler)


def main(yol):
    rng = np.random.default_rng(0)
    sonuc = {}

    # 1. Kaba kuvvet: N^n sıralı n'lik, eşit değerli küçük kümeler
    fark = 0.0
    for _ in range(20):
        v = rng.integers(0, 5, size=6) / 5
        for n in (1, 2, 3, 4):
            kaba = np.mean([max(t) for t in itertools.product(v, repeat=n)])
            fark = max(fark, abs(beklenen_en_iyi(v, n) - kaba))
    sonuc["kaba_kuvvet_en_buyuk_fark"] = fark

    # 2. Eski uygulamayla uyum: N = 200, üç ondalığa yuvarlanmış (eşitlik çok)
    v = np.round(rng.normal(0.9, 0.02, size=200), 3)
    egri = beklenen_en_iyi_egrisi(v, 50)
    sonuc["eski_en_buyuk_fark"] = max(abs(egri[n - 1] - eski(v, n)) for n in range(1, 51))
    sonuc["esit_deger_sayisi"] = int(v.size - np.unique(v).size)

    # 3. Monte Carlo: n çekilişin en büyüğünün ortalaması
    v = np.round(rng.normal(0.88, 0.02, size=30), 4)
    R = 20_000
    mc = []
    for n in (1, 2, 3, 5, 10, 20, 30):
        enbuyuk = rng.choice(v, size=(R, n), replace=True).max(axis=1)
        ort, se = enbuyuk.mean(), enbuyuk.std(ddof=1) / np.sqrt(R)
        formul = beklenen_en_iyi(v, n)
        mc.append({"n": n, "formul": formul, "mc": ort, "se": se, "z": (ort - formul) / se})
    sonuc["monte_carlo"] = mc
    sonuc["mc_degerler"] = v.tolist()
    sonuc["mc_egri"] = beklenen_en_iyi_egrisi(v, 30).tolist()

    # 4. Süre: n = 1..20 eğrisi, N büyürken
    sure = []
    for N in (100, 300, 1000, 3000):
        v = np.round(rng.normal(0.9, 0.02, size=N), 4)
        t_eski = en_kisa_sure(lambda v=v: [eski(v, n) for n in range(1, 21)])
        t_yeni = en_kisa_sure(lambda v=v: beklenen_en_iyi_egrisi(v, 20))
        sure.append({"N": N, "eski_s": t_eski, "yeni_s": t_yeni})
    sonuc["sure"] = sure

    Path(yol).write_text(json.dumps(sonuc, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
'''

# pre-commit gösterimi için kirli sürüm: kullanılmayan içe aktarma ve biçimsiz atama.
OLCUM_KIRLI = OLCUM_TEMIZ.replace("import json\n", "import json\nimport os\n", 1).replace(
    "    sonuc = {}\n", "    sonuc={}\n", 1
)

PYPROJECT = """\
[project]
name = "kucukolcut"
version = "0.3.0"
description = "Deney sonuçları için küçük ölçüt yardımcıları"
license = "MIT"
requires-python = ">=3.10"
dependencies = ["numpy>=1.24"]

[project.optional-dependencies]
test = ["pytest>=8", "ruff"]

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
"""

PRE_COMMIT = """\
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v6.0.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.17.6
    hooks:
      - id: ruff-check
        args: [--fix]
      - id: ruff-format
  - repo: local
    hooks:
      - id: pytest
        name: pytest
        entry: python -m pytest -q
        language: unsupported
        pass_filenames: false
        types: [python]
"""

CI = """\
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: python -m pip install -e .[test]
      - run: python -m ruff check --output-format=concise .
      - run: python -m ruff format --check .
      - run: python -m pytest -q
"""

PR_SABLON = """\
## Ne değişiyor
<!-- Tek konu. Bir cümle. -->

## Neden
<!-- Bağlı sorun: #... -->

## Nasıl sınandı
- [ ] `python -m pytest -q`
- [ ] `pre-commit run --all-files`

## Ölçüm (gerekiyorsa)
<!-- Önce / sonra; komut ve donanım -->

## Belge
- [ ] docstring
- [ ] docs/ ve CHANGELOG.md
"""

CONTRIBUTING = """\
# Katkı rehberi

1. Önce bir sorun (issue) aç ya da var olanı seç; büyük değişikliği önce tartış.
2. Depoyu çatalla (fork); `main`'den yeni bir dal aç.
3. `pip install -e .[test]` ve `pre-commit install` çalıştır.
4. Her yeni davranış için test yaz; `python -m pytest -q` geçmeli.
5. Çekme isteğini (pull request) şablona göre doldur. Bir istek, bir konu.

Davranış kuralları: CODE_OF_CONDUCT.md.
"""

CODE_OF_CONDUCT = """\
# Davranış kuralları

- Saygılı ve yapıcı yaz; kişiyi değil kodu eleştir.
- Taciz, aşağılama ve kişisel saldırı kabul edilmez.
- Sorunu bakımcılara sorun takipçisinden bildir.
"""

BELGE_KIRLI = """\
# Ayar bütçesi: beklenen en iyi değer

`beklenen_en_iyi(degerler, n)` N doğrulama değerinden, n denemelik bütçede beklenen
en iyi değeri verir (Dodge ve ark., 2019, Denklem 8).   \n
```python
from kucukolcut import beklenen_en_iyi_egrisi

egri = beklenen_en_iyi_egrisi([0.80, 0.85, 0.85, 0.90, 0.95])
# [0.87, 0.898, 0.9132, 0.92296, 0.929712]
```

Sınırlar: denemeler bağımsız ve aynı dağılımlı olmalıdır (rastgele arama).
Izgara aramasında varsayım bozulur.
"""

CHANGELOG_KIRLI = """\
# Değişiklik günlüğü

## Yayımlanmamış
- Eklendi: `beklenen_en_iyi`, `beklenen_en_iyi_egrisi` (Dodge ve ark., 2019, Denklem 8).
- Ölçüm: `benchmarks/olcum_ayar_butcesi.py`."""  # son satır sonu yok: end-of-file-fixer ekler

README = """\
# kucukolcut

Deney sonuçları için küçük ölçüt yardımcıları.

## Kurulum
    pip install -e .

## Örnek
    from kucukolcut import ortalama_std, beklenen_en_iyi
    print(ortalama_std([97.6, 97.8, 97.3]))
    print(beklenen_en_iyi([0.80, 0.85, 0.85, 0.90, 0.95], 2))  # 0.898

## Ölçüm
    python benchmarks/olcum_ayar_butcesi.py olcum.json
Eski kaba kuvvet ile kapalı formülü N = 100, 300, 1000, 3000 için karşılaştırır.

## Lisans
MIT. Ayrıntı: LICENSE.
"""

LISANS = """\
MIT License

Copyright (c) 2026 kucukolcut katkıcıları

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def yaz(yol, icerik):
    yol = DEPO / yol
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(icerik, encoding="utf-8", newline="\n")


def salt_okunur_sil(islev, yol, _):
    os.chmod(yol, stat.S_IWRITE)  # .git nesneleri Windows'ta salt okunur
    islev(yol)


def depoyu_kur():
    if DEPO.exists():
        shutil.rmtree(DEPO, onexc=salt_okunur_sil)
    dosyalar = {
        "pyproject.toml": PYPROJECT,
        "README.md": README,
        "LICENSE": LISANS,
        "CONTRIBUTING.md": CONTRIBUTING,
        "CODE_OF_CONDUCT.md": CODE_OF_CONDUCT,
        ".pre-commit-config.yaml": PRE_COMMIT,
        ".github/workflows/ci.yml": CI,
        ".github/pull_request_template.md": PR_SABLON,
        "src/kucukolcut/__init__.py": INIT,
        "src/kucukolcut/ozet.py": OZET,
        # --- çekme isteğinin ekledikleri ---
        "src/kucukolcut/ayar_butcesi.py": MODUL_V1,
        "tests/test_ayar_butcesi.py": TEST_V1,
        "benchmarks/olcum_ayar_butcesi.py": OLCUM_KIRLI,
        "docs/ayar_butcesi.md": BELGE_KIRLI,
        "CHANGELOG.md": CHANGELOG_KIRLI,
    }
    for yol, icerik in dosyalar.items():
        yaz(yol, icerik)
    return dosyalar


def ortam():
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PRE_COMMIT_HOME"] = str(ONBELLEK)
    env["PYTHONUTF8"] = "1"
    return env


def calistir(komut, goster=True, atla=()):
    """Komutu depo kökünde çalıştırır; çıkış kodunu ve çıktıyı döndürür."""
    s = subprocess.run(komut, cwd=DEPO, env=ortam(), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    metin = (s.stdout + s.stderr).rstrip()
    satirlar = [x for x in metin.splitlines() if not any(x.startswith(a) for a in atla)]
    if goster and satirlar:
        print(textwrap.indent("\n".join(satirlar), "  | "))
    return s.returncode, metin


def python_komutu(satir):
    parca = shlex.split(satir)
    if parca[0] == "python":
        parca[0] = sys.executable
    return parca


def ci_yerel():
    """ci.yml'deki run: adımlarını sırayla koşar; pip kurulumu yerelde atlanır."""
    kodlar = []
    adimlar = [a["run"] for a in yaml.safe_load(CI)["jobs"]["test"]["steps"] if "run" in a]
    for satir in adimlar:
        if "pip install" in satir:
            print(f"$ {satir}   [yerelde atlandı: ortam hazır]")
            continue
        print(f"$ {satir}")
        kod, _ = calistir(python_komutu(satir))
        print(f"  çıkış kodu = {kod}")
        kodlar.append(kod)
    return kodlar


# ---------------------------------------------------------------- 8. Model kartı
def model_karti_uret():
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    model = LogisticRegression(max_iter=2000).fit(Xe, ye)
    dogruluk = 100 * model.score(Xt, yt)
    klasor = DEPO / "hub_ornegi"
    klasor.mkdir(parents=True, exist_ok=True)
    agirlik = klasor / "model.npz"
    with open(agirlik, "wb") as f:  # sabit içerik: aynı veri, aynı ağırlık
        np.savez(f, W=model.coef_.astype(np.float32), b=model.intercept_.astype(np.float32))
    ozet = hashlib.sha256(agirlik.read_bytes()).hexdigest()
    kart = f"""---
license: mit
library_name: numpy
tags:
- image-classification
- digits
datasets:
- sklearn-digits
metrics:
- accuracy
---
# digits-lojistik (örnek)

8x8 rakam görüntüleri için lojistik regresyon. Ders 10 örneğidir; üretimde kullanma.

## Değerlendirme
- Test doğruluğu: {dogruluk:.2f} (450 örnek, stratify, random_state=0)

## Dosyalar
- `model.npz`: W (10x64), b (10); float32
- SHA-256: `{ozet}`

## Sınırlar
Yalnız sklearn digits dağılımında sınandı. Girdi 0-16 aralığından 16'ya bölünür.
"""
    (klasor / "README.md").write_text(kart, encoding="utf-8", newline="\n")
    bas = yaml.safe_load(kart.split("---")[1])
    return dogruluk, agirlik.stat().st_size, ozet, bas


# ---------------------------------------------------------------- ana akış
def main():
    np.set_printoptions(precision=6, suppress=True)
    CIKTI.mkdir(exist_ok=True)

    baslik("1. Sorun raporu: en küçük yeniden üretim örneği (eski uygulama)")
    gozlenen = [
        float(beklenen_en_iyi_eski([0.90, 0.92], 0)),
        float(beklenen_en_iyi_eski([0.90, 0.92], 2.5)),
        float(beklenen_en_iyi_eski([], 3)),
    ]
    print("n = 0      ->", gozlenen[0])
    print("n = 2.5    ->", round(gozlenen[1], 6))
    print("boş girdi  ->", gozlenen[2])
    print("neden n = 0 sıfır: 0.0**0 =", 0.0**0, "-> her terim u*(1 - 1) = 0")
    print()
    print(sorun_metni([gozlenen[0], round(gozlenen[1], 6), gozlenen[2]], surum_bilgisi()))

    baslik("2. Elle örnek: v = [0.80, 0.85, 0.85, 0.90, 0.95]")
    v = np.array([0.80, 0.85, 0.85, 0.90, 0.95])
    for n in (1, 2, 3):
        w = agirliklar(v.size, n)
        yeni = float(w @ v)
        print(f"n={n}: w*{v.size**n} = {np.round(w * v.size**n).astype(int)}, "
              f"toplam w = {w.sum():.6f}, E = {yeni:.6f}, kaba kuvvet = {kaba_kuvvet(v, n):.6f}, "
              f"eski = {beklenen_en_iyi_eski(v, n):.6f}")
    sayim = {}
    for t in itertools.product(v, repeat=2):
        sayim[max(t)] = sayim.get(max(t), 0) + 1
    print("n=2, 25 çiftin en büyüğü (değer: sayı):", {float(k): c for k, c in sorted(sayim.items())})

    baslik("3. Kütüphane deposu: kucukolcut (kod/cikti/0010_kutuphane)")
    dosyalar = depoyu_kur()
    pr = ["src/kucukolcut/ayar_butcesi.py", "tests/test_ayar_butcesi.py",
          "benchmarks/olcum_ayar_butcesi.py", "docs/ayar_butcesi.md", "CHANGELOG.md"]
    for yol, icerik in dosyalar.items():
        isaret = "+" if yol in pr else " "
        print(f" {isaret} {yol:40s} {icerik.count(chr(10)) + (not icerik.endswith(chr(10))):4d} satır")
    toplam = sum(dosyalar[y].count("\n") + (not dosyalar[y].endswith("\n")) for y in pr)
    print(f"Çekme isteğinin eklediği: {len(pr)} dosya, {toplam} satır (eşik: 400 satır altı)")

    baslik("4. CI'ı yerelde çalıştırma (.github/workflows/ci.yml içindeki run: adımları)")
    ci_yerel()

    baslik("5. Hakem yorumu: 'beklenen_en_iyi(v, True) sessizce n = 1 sayıyor'")
    yaz("tests/test_ayar_butcesi.py", TEST_V1 + TEST_EK)
    print("Önce test eklendi (düzeltmeden önce):")
    kod1, _ = calistir([sys.executable, "-m", "pytest", "-q", "--tb=line", "-p", "no:cacheprovider"])
    print(f"  çıkış kodu = {kod1} (beklenen: 1, test kalmalı)")
    yaz("src/kucukolcut/ayar_butcesi.py", MODUL_V2)
    print("Düzeltmeden sonra:")
    kod2, _ = calistir([sys.executable, "-m", "pytest", "-q", "--tb=line", "-p", "no:cacheprovider"])
    print(f"  çıkış kodu = {kod2} (beklenen: 0)")

    baslik("6. pre-commit: kancalar ([INFO] satırları atlandı)")
    calistir(["git", "init", "-q"], goster=False)
    calistir(["git", "config", "core.autocrlf", "false"], goster=False)
    calistir(["git", "add", "-A"], goster=False)
    print("1. koşu (kirli dosyalarla):")
    kod_a, _ = calistir([sys.executable, "-m", "pre_commit", "run", "--all-files"], atla=("[INFO]",))
    print(f"  çıkış kodu = {kod_a}")
    calistir(["git", "add", "-A"], goster=False)
    print("2. koşu (kancaların düzelttiği dosyalarla):")
    kod_b, _ = calistir([sys.executable, "-m", "pre_commit", "run", "--all-files"], atla=("[INFO]",))
    print(f"  çıkış kodu = {kod_b}")
    olcum_dosya = (DEPO / "benchmarks/olcum_ayar_butcesi.py").read_text(encoding="utf-8")
    print("ölçüm betiği temiz sürümle aynı:", olcum_dosya == OLCUM_TEMIZ)
    print("CHANGELOG.md satır sonuyla bitiyor:",
          (DEPO / "CHANGELOG.md").read_text(encoding="utf-8").endswith("\n"))
    print("CI yeniden (yerelde):")
    kodlar = ci_yerel()
    print("bütün CI adımları geçti:", all(k == 0 for k in kodlar))

    baslik("7. Ölçüm betiği: benchmarks/olcum_ayar_butcesi.py")
    json_yol = CIKTI / "0010_olcum.json"
    kod_o, _ = calistir([sys.executable, "benchmarks/olcum_ayar_butcesi.py", str(json_yol)])
    print("çıkış kodu =", kod_o)
    s = json.loads(json_yol.read_text(encoding="utf-8"))
    print(f"kaba kuvvet ile en büyük fark : {s['kaba_kuvvet_en_buyuk_fark']:.2e} "
          f"(eşik {ESIK_KESIN:.0e}) -> {s['kaba_kuvvet_en_buyuk_fark'] <= ESIK_KESIN}")
    print(f"eski uygulama ile en büyük fark: {s['eski_en_buyuk_fark']:.2e} "
          f"(N=200, {s['esit_deger_sayisi']} eşit değer, n=1..50) -> {s['eski_en_buyuk_fark'] <= ESIK_KESIN}")
    print("Monte Carlo (R = 20000):")
    print("   n   formül     MC         SE        z")
    for r in s["monte_carlo"]:
        print(f"  {r['n']:2d}  {r['formul']:.6f}  {r['mc']:.6f}  {r['se']:.2e}  {r['z']:+.2f}")
    zmax = max(abs(r["z"]) for r in s["monte_carlo"])
    print(f"en büyük |z| = {zmax:.2f} (eşik {ESIK_Z}) -> {zmax <= ESIK_Z}")
    print("Süre (n = 1..20 eğrisi, 3 tekrarın en kısası):")
    for r in s["sure"]:
        print(f"  N={r['N']:5d}  eski {r['eski_s'] * 1e3:9.2f} ms   yeni {r['yeni_s'] * 1e3:7.3f} ms"
              f"   hızlanma {r['eski_s'] / r['yeni_s']:7.1f}x")

    baslik("8. Kendi deposunu yayımlama: model kartı ve ağırlık (yükleme yapılmadı)")
    dogruluk, boyut, ozet, bas = model_karti_uret()
    print(f"test doğruluğu = {dogruluk:.2f}, model.npz = {boyut} bayt")
    print("SHA-256 =", ozet)
    print("YAML başlığı:", bas)
    eksik = [a for a in ("license", "library_name", "tags") if a not in bas]
    print("zorunlu alan eksik:", eksik or "yok")

    # ---------------------------------------------------------------- şekiller
    mc = s["monte_carlo"]
    egri = np.array(s["mc_egri"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(np.arange(1, 31), egri, color="tab:blue", label="formül (Denklem 8, sıralı ağırlık)")
    ax.errorbar([r["n"] for r in mc], [r["mc"] for r in mc], yerr=[2 * r["se"] for r in mc],
                fmt="o", color="tab:orange", capsize=3, label="Monte Carlo ± 2 SE (R = 20000)")
    ax.axhline(max(s["mc_degerler"]), ls=":", color="gray", label="gözlenen en büyük")
    ax.axhline(np.mean(s["mc_degerler"]), ls="--", color="gray", lw=0.8, label="ortalama (n = 1)")
    ax.set_xlabel("bütçe n (deneme sayısı)")
    ax.set_ylabel("beklenen en iyi doğrulama değeri")
    ax.set_title("Ölçüm betiği: formül ile simülasyon aynı (N = 30)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(CIKTI / "0010_dogrulama.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    N = [r["N"] for r in s["sure"]]
    ax.loglog(N, [r["eski_s"] * 1e3 for r in s["sure"]], "o-", label="eski: benzersiz değer döngüsü")
    ax.loglog(N, [r["yeni_s"] * 1e3 for r in s["sure"]], "s-", label="yeni: sıralama + ağırlık")
    ax.set_xlabel("gözlem sayısı N")
    ax.set_ylabel("süre (ms), n = 1..20 eğrisi")
    ax.set_title("Ölçüm betiği: süre karşılaştırması")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0010_sure.png", dpi=130)
    plt.close(fig)
    print("\nPNG: cikti/0010_dogrulama.png, cikti/0010_sure.png")


if __name__ == "__main__":
    main()
