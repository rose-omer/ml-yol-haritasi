# Ablation tablosu

| # | Koşul | Tür | Değişiklik | lr | Doğrulama (%) | Test (%) | Δ test | s_d | n | Not |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tam | referans | — | 0.03 | 89.51 ± 0.85 | 91.15 ± 0.24 | — | — | 5 | referans satırı |
| 2 | eksi_G | cikarma | artirma=yok | 0.03 | 88.69 ± 0.27 | 89.15 ± 0.19 | -2.01 | 0.33 | 5 |  |
| 3 | eksi_S | cikarma | standardizasyon=False | 0.01 | 89.34 ± 0.59 | 90.99 ± 0.63 | -0.16 | 0.69 | 5 | gürültü içinde |
| 4 | eksi_C | cikarma | alpha=0.0 | 0.01 | 88.20 ± 0.85 | 89.75 ± 0.82 | -1.40 | 0.65 | 5 |  |
| 5 | G_yerine_kaydirma | degistirme | artirma=kaydirma | 0.01 | 88.60 ± 0.67 | 90.11 ± 0.67 | -1.04 | 0.88 | 5 |  |
| 6 | sigma_0.05 | tarama | sigma=0.05 | 0.03 | 88.91 ± 0.41 | 89.79 ± 0.37 | -1.36 | 0.46 | 5 |  |
| 7 | sigma_0.30 | tarama | sigma=0.3 | 0.03 | 89.43 ± 1.51 | 91.39 ± 0.47 | +0.24 | 0.26 | 5 | gürültü içinde |
| 8 | eksi_G_eksi_C | faktoriyel | artirma=yok, alpha=0.0 | 0.01 | 84.80 ± 0.64 | 86.00 ± 1.13 | -5.16 | 1.23 | 5 |  |
| 9 | temel | temel_cizgi | artirma=yok, standardizasyon=False, alpha=0.0 | 0.003 | 88.86 ± 0.86 | 90.75 ± 0.66 | -0.40 | 0.65 | 5 | gürültü içinde |
