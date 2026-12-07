## Ne değişiyor
Ayar bütçesine göre beklenen en iyi doğrulama değeri eklenir:
beklenen_en_iyi ve beklenen_en_iyi_egrisi (Dodge ve ark. 2019, Denklem 8).

## Neden
Bağlı sorun: #12 (eski uygulama n = 0 ve boş girdide sessizce 0.0 döndürüyor).

## Nasıl sınandı
- [x] `python -m pytest -q`  -> 14 passed
- [x] `pre-commit run --all-files`  -> hepsi Passed

## Ölçüm (gerekiyorsa)
python benchmarks/olcum_ayar_butcesi.py olcum.json
Kaba kuvvetle fark 2.2e-16; eski uygulamayla 4.4e-16; Monte Carlo |z| <= 1.46.
n = 1..20 eğrisi, N = 3000: eski 201 ms, yeni 1.0 ms (Windows, Python 3.12, tek çekirdek).

## Belge
- [x] docstring
- [x] docs/ ve CHANGELOG.md
