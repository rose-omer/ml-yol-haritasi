# Ders 0029 — model kalite kapısı iş akışı. Dosya yolu depoda: .github/workflows/model-kapisi.yml
# GitHub'da çalıştırılmadı; yapı denetimi 0029_mlflow_kapi.py Bölüm 8'de (yaml.safe_load).
name: model-kapisi

on:
  pull_request:
    paths: ["egitim/**", "veri_sema/**", "params.yaml", "requirements.txt"]
  push:
    branches: [main]

permissions:
  contents: read        # en az yetki; kayıt sunucusuna erişim sırdan gelir

concurrency:            # aynı dalda eski koşu iptal: kuyruk birikmez
  group: model-kapisi-${{ github.ref }}
  cancel-in-progress: true

env:
  MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
  MODEL_ADI: tesis-sinifla

jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip                       # anahtar: requirements dosyalarının özeti
          cache-dependency-path: requirements.txt
      - name: Bağımlılıkları kur
        run: pip install -r requirements.txt
      - name: Birim testi ve veri şeması testi
        run: pytest -q tests/
      - name: Duman eğitimi (256 örnek, 2 epoch, CPU)
        run: python egitim/egit.py --duman

  kapi:
    needs: test                            # test kırmızıysa kapı hiç koşmaz
    runs-on: [self-hosted, gpu]            # gecikme hedef donanımda ölçülür; bulut koşucusunda değil
    timeout-minutes: 45
    steps:
      - uses: actions/checkout@v4
      - name: Aday modeli eğit ve kayda yaz
        run: python egitim/egit.py --kaydet "$MODEL_ADI"
      - name: Kalite kapısı (mAP ve gecikme gerilemesi)
        run: |
          python egitim/kapi.py kapi --model "$MODEL_ADI" --surum "$(cat son_surum.txt)" ${{ github.ref == 'refs/heads/main' && '--promote' || '' }}
      # Motor derleme (TensorRT) burada yok: .engine dosyası GPU mimarisine ve sürümüne bağlıdır;
      # hedef cihazda, champion değişince derlenir.

  yayin-bildirimi:
    needs: kapi
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - name: Champion değişti
        run: echo "champion güncellendi; hedef cihazlar motoru yeniden derlesin"
