# Aşama 4, Modül 5 — kaynak notu (Ders 0021-0025)

Ortak kaynaklar: `ortak.md`. SZ §8.1, §8.4 (optik akış), §7.4 (demet ayarı, §7.4.1 seyreklik ve Schur), §6.2 (poz, PnP); BM (Lucas-Kanade 20 yıl: §2 LK türetmesi, Gauss-Newton yorumu; §3 ileri toplamsal); HS (Horn-Schunck: kısıt denklemi, düzgünlük, yineleme); TRIGGS (§2-3 problem ve parametreleştirme, §5 ağ yapısı ve seyreklik, §6.1 Schur tümleyeni, §9 ayar serbestliği); COLMAP (§2 artımlı SfM, §4 katkılar: sahne grafı, sonraki en iyi görüntü, sağlam üçgenleme, BA); ORBS3 (§3 sistem özeti, §4 kamera modeli, §5 görsel-ataletsel, §6 harita birleştirme, §7 deneyler).

## Dikkat
- Horn-Schunck Jacobi: \(u^{k+1} = \bar u^k - I_x(I_x\bar u^k + I_y\bar v^k + I_t)/(\alpha^2 + I_x^2 + I_y^2)\) (HS'deki biçimi ve \(\alpha\) ölçeğini metinden doğrula).
- `cv2.calcOpticalFlowPyrLK` durum ve hata döndürür; ileri-geri denetimi elle yazılır.
- Demet ayarı: `scipy.optimize.least_squares(..., jac_sparsity=A, method="trf", x_scale="jac")` seyrek Jacobian'ı destekler (`method="lm"` seyreklik desteklemez).
- Ayar serbestliği: 7 (dönme 3, öteleme 3, ölçek 1).
- Umeyama hizalaması: Sim(3) kapalı çözüm (Umeyama 1991; makale indirilmedi, formül derste türetilir).
- **COLMAP:** `pycolmap 4.2.1` kurulu (CPU). Komut satırı COLMAP ikilisi kurulu değil; aynı aşamalar `pycolmap.extract_features`, `pycolmap.match_sequential` / `match_exhaustive`, `pycolmap.incremental_mapping` ile çalıştırılır; komut satırı karşılıkları derste yazılır. API adları kurulu sürümde denenir.
- **Video:** kamera yok. `veri/opencv/vtest.avi` sabit kamera olduğu için SfM'e uygun değildir. Hareketli kamera verisi: TUM RGB-D `freiburg1_xyz` (yer gerçeği yörüngeli). İndirme ~0,5 GB; `asama-4/veri/tum/` altına; kod ilk 200 kareyi kullanır. İndirme başarısızsa sentetik sahne kullanılır.
- **ORB-SLAM3:** Windows'ta derlenmiş paket yok; bu makinede çalıştırılmadı. Ders ve proje adımları Linux için yazılır ve "bu makinede çalıştırılmadı" diye işaretlenir. Projede ORB-SLAM3 yerine çalıştırılabilen bir görsel odometri (OpenCV: ORB + esas matris + PnP) aynı ölçümlerle karşılaştırılır; ORB-SLAM3 sütunu boş kalır ve sabah notuna yazılır.
