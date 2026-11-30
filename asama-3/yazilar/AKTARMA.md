# Medium'a aktarma: değerlendirme

Durum: yalnız yerelde ve yardım sayfası özetleriyle değerlendirildi. Medium'da hesaba girilmedi, taslak açılmadı.
help.medium.com sayfaları doğrudan okunamadı (HTTP 403); aşağıdaki Medium bilgileri arama özetlerinden ve genel bilgiden gelir.
Kaynaklar:
- Kod blokları ve satır içi kod: https://help.medium.com/hc/en-us/articles/35756844492439-Using-code-blocks-and-inline-code
- Yazı düzenleyici: https://help.medium.com/hc/en-us/articles/215194537-Using-the-story-editor
- İçe aktarma: https://help.medium.com/hc/en-us/articles/214550207-Import-post
- İçe aktarma sorunları: https://help.medium.com/hc/en-us/articles/360033931713-Trouble-importing-content-using-the-import-tool

## Yöntem A: tarayıcıdan kopyala, düzenleyiciye yapıştır

Adımlar:
1. `parca-N.html` dosyasını tarayıcıda aç (yerel `file:///` yeter).
2. Tümünü seç, kopyala.
3. Medium'da yeni taslakta yapıştır.
4. Başlığı (h1) denetle; `<!-- YAZ -->` kalmadığını denetle.
5. Görselleri (`gorsel\*.png`) yerlerine elle yükle.

Beklenen ve denenmedi:
- h1 başlık, h2 büyük başlık, h3 küçük başlık, paragraf, liste, kalın, italik, bağlantı, alıntı: yapıştırmada korunması beklenir. Denenmedi.
- Kod bloğu (`<pre>`): kod bloğu olarak gelmesi beklenir; gelmezse yeni blokta (`{ }` düğmesi ya da ``` ``` ```) yapıştır. Denenmedi.
- Satır içi kod (`<code>`): Medium satır içi kodu destekler (backtick). Yapıştırmada korunup korunmadığı denenmedi.
- Görsel: yerel dosya yoludur (`gorsel/form-01.png`); Medium yerel yolu çekemez. Görseller gelmez, elle yüklenir. Parça 1'de 15, parça 2'de 4 görsel var.
- Unicode simgeler (ᵢₙ, ℝ, ‖): metin olarak korunur; yazı tipinde glif yoksa yedek yazı tipiyle görünür. Medium'da denenmedi.
- Medium'da tablo ve LaTeX yok (yardım sayfası özeti); bu yüzden tablo ve formül PNG'dir.

## Yöntem B: "Import a story"

- Araç, yazının açık bir adresinden (URL) içeriği çeker; sayfanın internetten, girişsiz açılması gerekir.
- Yerel dosya ya da `localhost` çalışmaz. Sayfa GitHub Pages'te yayımlanmalı; göreli görseller de orada olmalı.
- Araç içe aktarılan yazıya kanonik bağlantı (canonical link) ekler; kaynak sayfa kalıcı olarak yayında kalır ve arama motorunda yazının kopyası görünür.
- Yalnız hakkın olan içeriği aktarabilirsin (kendi yazın: sorun yok).
- Görsellerin gelip gelmediği, kod bloklarının korunması ve başlıkların eşlenmesi denenmedi.
- Plan notu: bu yol depoya yayın sayfası ekler ve kanonik adresi Medium dışına bağlar.

## Öneri

Yöntem A. Gerekçe:
- Depoda yeni yayın altyapısı gerekmez; kanonik bağlantı sorunu olmaz.
- Görselleri her iki yöntemde de elle gözden geçirmek gerekir; B bunu garanti etmez (denenmedi).

İş akışı (parça başına, tahminen 10 dakika, yalnız Ömer yapar):
1. `donustur.py` çalıştır, `--denetle` sonucu "hiç eksik yok" olsun.
2. `parca-N.md` ya da `onizleme-parca-N.png` ile gözle son okuma.
3. `parca-N.html`'i kopyala-yapıştır; görselleri sırayla yükle (dosya adları yazı sırasıyla artar: `form-`, `tur-`, `sek-`, `tab-`).
4. Etiketleri ekle: Derin Öğrenme, Yapay Zeka, Türkçe + konuya özgü iki etiket.
5. Taslak olarak bırak; yayımlamayı Ömer yapar.

## Bilinen sınırlar

- Kod satırları uzun: dersteki kod en çok yaklaşık 90 karakter. Medium kod bloğunun yatay kayması ve satır kırması denenmedi.
- Medium'da başlık düzeyi iki: h2 büyük, h3 küçük. Derste h2/h3 yapısı bunu aşmıyor.
- Kapak görseli seçimi elle yapılır; `sek-01.png` aday.
- Görsel altyazısı: Medium'da altyazı elle yazılır; `<figcaption>` içeriği `parca-N.md`'de hazır.
