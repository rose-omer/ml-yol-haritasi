# Yazı planı — Medium'da Türkçe derin öğrenme kaynağı

Kararlar (2026-11-30, Ömer):
- Birim modüldür. Her modül tek ders sayfası (`asama-N/modul-M.html`) ve tek Medium yazısıdır.
- Ders numarası aşama.modül: `3.1` … `3.6`. Müfredattaki `### NNNN-…` maddeleri modülün konularıdır; konu dersleri `lessons/` altında kalır.
- Bir modülde ne işleniyorsa tek anlatımda olur; yazı parçalara bölünmez. Uzunluk sorun değil.
- Okur: 2-3 yıl deneyimli, derinleşmek isteyen mühendis.
- Taslakları ajanlar yazar; Ömer'in revizeleri sonra gelir.
- Kapsam: yol haritasının 9 aşaması; önce Aşama 3. Hedef derinlik, hız değil.

Kaynak: `lessons/` altındaki doğrulanmış dersler. Medium metni dersten üretilir; yeni iddia içermez.

## Üç katman

| Katman | Adet | İçerik |
|---|---|---|
| Harita yazısı | 1 | Yol haritası, 9 aşama, aşama dizinlerine bağlantı; profilde sabit |
| Aşama dizini | aşama başına 1 | Amaç, ders listesi sırayla, ön koşullar, kaynaklar |
| Ders yazısı | modül başına 1 | Modülün bütün konuları, tek yazıda |

Ek tür: bulgu yazısı (kendi ölçümü ya da şaşırtan sonuç; kısa, kanca başlıklı). `yazilar/01-03` bu türün pilotudur.

## Adlandırma

- Ders yazısı: `Derin Öğrenme 3.1 — Yapı taşları: nöron, aktivasyon, kayıp ve zincir kuralı`
  - Dizi adı `Derin Öğrenme` tam yazılır (`DÖ` kısaltması yok); `3.1` aşama.modül.
  - Önizleme başlığı en çok 100 karakter.
- Konu: yazıda `Konu 1: Nöron ve doğrusal katman`; sitede `1. Nöron ve doğrusal katman`.
- Konu derslerindeki göndermeler çevrilir: aynı modülde "Ders 4'te" → "Konu 4'te"; başka modülde "Ders 5'te" → "Ders 3.2'de" (ek, yeni sayının okunuşuna uyar). Kod blokları değişmez.
- Aşama dizini: `Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin`
- Harita: `Derin Öğrenme Türkçe: yol haritası`
- Etiketler: `Derin Öğrenme`, `Yapay Zeka`, `Türkçe` + konuya özgü iki etiket.

## Eski parça düzeni (yalnız 3.01-3.03)

- 3.01-3.03 eski düzende yayımlandı: konu başına bir ders, ders başına 2 parça (`--bol`).
- Modül 1 (3.1) tek yazı olarak yayımlanınca eski 3.01-3.03 yazıları listeden kaldırılır (`yayin.json`, `taslaklar.json`, portfolyodaki `dersler-elle.ts`).
- `donustur.py <ders> --bol` eski düzeni hâlâ üretir; yeni yazı için kullanılmaz.

## Medium'un sınırları ve karşılığı

| Derste | Medium'da |
|---|---|
| Satır içi formül | Unicode metin: η, θₜ₋₁, ∂L/∂W, ‖g‖, √, Σ, ℝᵐˣⁿ; değişkenler italik. Unicode alt/üst simge yoksa `<code>` içinde düz ASCII: `x_D`, `W_M`, `1_N`, `R^(D_in)` |
| Ayrı satır formül | PNG görsel (tek formül kartı) |
| Numaralı türetme | Tek PNG "türetme kartı": adımlar numaralı, sonuç kutusu altta. Adımlar kartın altında düz yazı olarak tekrarlanmaz; yalnız tek cümlelik alt yazı |
| Satır içi kod | `<code>` (Medium destekler) |
| Tablo | Her tablo PNG görsel (açık tema, beyaz zemin, belirgin başlık satırı, hücre içi formüller MathJax, ondalık virgül). İçerik düz yazıda tekrarlanmaz |
| SVG şekil | PNG (açık tema, 1400 px, 2× ölçek); figcaption italik alt yazı olur |
| Kod | Medium kod bloğu, dersteki tam kod; çıktı ayrı kod bloğu |
| Sınav (etkileşimli) | Sorular ve şıklar düz yazı; cevap anahtarı ve açıklamalar yazının sonunda, konu konu |
| "Önce hatırla" | Her konunun başında 3 soru; cevaplar yazının sonunda, konu konu |
| İç bağlantı | İlgili Medium ders yazısına; yayımlanmadıysa "yakında" |

## Ders yazısının iskeleti

1. Künye: `Derin Öğrenme Türkçe · Aşama 3 · Ders 3.1 · Okuma süresi: yaklaşık N dk`.
2. "Bu dersin sonunda": kazanımlar (elle yazılır).
3. "Bu derste": konular listesi.
4. Her konu: H2 `Konu k: <ad>`; altında konu dersinin bölümleri H3 (Önce hatırla, Neden gerekli, Sezgi, Matematik, Elle örnek, Kod, Sık hatalar, Kendini sına, Kendin yap), alt başlıklar H4.
5. Cevaplar: konu konu (H3), Önce hatırla ve Kendini sına (H4).
6. Ders özeti (elle yazılır).
7. Gezinme: önceki ders · sonraki ders (modül) · aşama dizini · kod (depo).
8. Kaynaklar: konuların birincil kaynakları birleşik; aynı adres bir kez, açıklamalar "Konu k:" ile.

Anlatım düz yazı ve numaralı adımlarla; tablo yalnız karşılaştırmada. Görsel, anlattığı paragraftan hemen sonra.

## Üretim hattı

| Adım | Kim | Çıktı |
|---|---|---|
| 1 | Dönüştürücü betik (`yazilar/donustur.py --modul 3.1`) | Modülün konularını tek yazıda birleştirir; formül kartı, tablo ve şekilleri PNG yapar; satır içi TeX'i Unicode'a çevirir; çeviremediğini işaretler |
| 1b | Dönüştürücü betik | Her kod ve çıktı bloğunu `gist/` altına dosya yapar, `gist/gistler.json` üretir; parçada yalnız Gist adresi (ya da `GIST:<dosya>` yer tutucusu) durur |
| 1c | Ömer | Gist'leri oluşturur, adresleri `gistler.json` içindeki `url` alanlarına yazar; betik yeniden çalışınca adresleri parçaya koyar |
| 2 | Yazı ajanı (ders başına) | İşaretli yerleri elle düzeltir; künye, "bu parçada", özet ve gezinmeyi yazar; her PNG'yi gözle denetler |
| 3 | Denetçi ajan | Parçayı dersle karşılaştırır: eksik bölüm, değişen sayı, bozuk formül var mı |
| 4 | Ana model | Plan, yerleşim kararları, örnekleme ile son okuma |
| 5 | Ömer | Taslağı Medium'da okur ve yayımlar |

Çıktı: `yazilar/moduller/3.1/yazi.html` (Medium'a aktarılacak sade HTML), `yazi.md` (okuma kopyası), `gorsel/k1-sek-01.png` (görsel adı konu önekli), `gist/` (`ders-3-1-<konu-kisa-adi>.py`, `-cikti.txt`, `gistler.json`), `donusum-raporu.txt`.
- Elle yazılan metin: `yazilar/moduller/3.1/elle.json` (`baslik_alt`, `onizleme_baslik`, `kazanimlar`, `ozet`, isteğe bağlı `konu_kisa_ad`, `satir_ici`). Konuların satır içi formül düzeltmeleri `yazilar/dersler/3.0X/elle.json` içinden okunur.
- Görseller konu dersinin önbelleğinden (`yazilar/dersler/3.0X/gorsel/kaynak/`) aynı sayfa ise kopyalanır; değilse yeniden çizilir. Rapor yeniden çizilenleri listeler; her biri gözle denetlenir.
- Denetim: `donustur.py --modul 3.1 --denetle` (konu konu bölüm, alt başlık, şekil, tablo, formül, kod, sınav, alıştırma, cevap, sayı; kaynak bağlantıları; Medium kuralları).
- Site: `araclar/modul_sayfasi_uret.py` modül sayfalarını (`asama-N/modul-M.html`) konu derslerinden üretir.

Medium'a aktarma (pilot sonucu, `yazilar/AKTARMA.md`): sade HTML tarayıcıdan kopyalanıp düzenleyiciye yapıştırılır; taslak olarak kalır, yayımlamayı Ömer yapar. Açık soru: görseller. Yerel dosyadan yapıştırmada görseller gelmez; elle yüklenir (ders başına yaklaşık 20 görsel). Denenecek kısayol: görseller depoda açık adreste dururken yapıştırmak (Medium açık adresteki görseli kendi sunucusuna alabilir); bu, deponun GitHub'a gönderilmesini gerektirir ve henüz denenmedi.

## Sıra

1. Dönüştürücü + Ders 3.01 pilotu (eski parça düzeni). Tamamlandı.
2. Pilot onayı: biçim, görsel boyutu, aktarma yöntemi. Tamamlandı.
3. Aşama 3'ün 6 dersi (modülü), tek yazı olarak: 3.1 ve 3.2 üretildi; 3.3-3.6 sırada.
4. Harita yazısı ve Aşama 3 dizini.
5. Sonraki aşamalar: önce konu dersleri yazılır ve denetlenir, sonra aynı hat.

Tempo: Medium sınırı 24 saatte 5 yazı; bir modül tek yazı olduğundan sınır sorun olmaz.

## Kurallar

- Sayı, kod ve çıktı dersten birebir alınır.
- Görsellerde ondalık ayırıcı virgül; kod çıktısında nokta.
- Ölçüm sayısı kullanılan donanım ve sürümle yazılır.
- Dil: Türkçe; terim ilk geçişte "Türkçe (English)"; `NOTES.md` sözlüğü ve gösterim kuralları.
- Tek yeni bağlantı istisnası: depo (`https://github.com/rose-omer/ml-yol-haritasi`).

## Medium'a aktarma: denenmiş yol (2026-11-30, Ders 3.01)

1. Parça HTML'i ve görseller depoya gönderilir; GitHub Pages yayımlar (`https://rose-omer.github.io/ml-yol-haritasi/asama-3/yazilar/dersler/<ders>/parca-N.html`).
2. `medium.com/p/import` sayfasına adres verilir; Medium metni ve görselleri çeker, taslak oluşur.
3. Kod blokları için: kod ve çıktı ayrı GitHub Gist olur; parça HTML'inde `<pre>` yerine yalnız Gist adresini içeren paragraf durur. Aktarmadan sonra taslakta her adresin sonuna gidip Enter'a basılır; Medium adresi gömülü koda çevirir.
4. Yayımlamayı Ömer yapar.

Sınırlar (denendi):
- İç tarayıcıda kopyala-yapıştır ve dosya yükleme çalışmaz.
- `<figcaption>` içeren `<figure>` tümüyle atılır: alt yazı ayrı paragraf olmalı.
- Uzun `<pre>` içe aktarmayı tümüyle bozar ("Import failed"); kısa `<pre>` aktarılır ama satır sonları kaybolur. Kod her zaman Gist ile verilir.
- İçe aktarma sayfasındaki adres alanı klavye girişini yer tutucunun içine yazar; alan doğrudan doldurulmalı.
- Taslakta var olan bir paragrafı seçip üstüne yazmak kaydı bozar ("cannot save your story"); yalnız satır sonuna gidip Enter'a basmak güvenlidir.
- Medium yazının sonuna "Originally published at rose-omer.github.io" satırı ekler.
- Pages yeni sürümü yaklaşık 30-40 saniyede yayımlar; aktarmadan önce adres denetlenmeli.
- Medium her başlığın ardına boş bir başlık ekler (h2/h3/h4 hepsi). Kaynakta önlenmez; taslakta silinir.
- Günlük sınır: 24 saatte 5 yazı (zamanlama da sayılır).

Uzun modül yazısı (2026-11-30, Ders 3.1 ve 3.2):
- Medium uzun yazıyı sunucuya dakikalarca parça parça kaydeder. Bu sürede yapılan düzenleme kaybolur, başlık boşalır.
1. Aktar. Sayfayı yeniden yükleyip bekle: bütün görseller `cdn-images` adresinde ve kelime sayısı tam olmalı.
2. Boş başlıkları yavaş sil: her silmede 300 ms; her 15 silmede "Saved" yazısını bekle.
3. Boş `.graf--title` alanına tıkla, başlığı yaz.
4. Gist adreslerini göm: adresin sonunda Enter, her biri arasında 7 sn.
5. "Saved" bekle, sayfayı yeniden yükle; başlık, görsel sayısı, iframe sayısı ve boş başlık (0) denetlenir.

Tamamlandı (2026-11-30, `donustur.py`):
- Kod ve çıktı blokları: 8 satır ve üstü her `<pre>` `yazilar/dersler/<ders>/gist/` altına dosya olur (`ders-3-02-<kisa-ad>.py`, `...-cikti.txt`; birden çok blok varsa `-1`, `-2`). `gist/gistler.json`: `[{"dosya", "aciklama", "url"}]`. Parçada yalnız `<p>URL</p>`; `url` boşken `<p>GIST:<dosya></p>`. Betik yeniden çalışınca dolu `url` değerlerini korur ve parçaya koyar. 8 satırdan kısa blok Gist olmaz: her satır `<p><code>…</code></p>`. `.md` kopyasında kod tam metin kalır.
- Kaynak listesi: öğesi bağlantıyla başlayan her liste paragraflara çevrilir; "Birincil kaynak" bölümü `Kaynak N: <bağlantı> — …` olur.
- Kapanış cümlesi: "Takıldığın yeri Claude'a sor" kutusu "Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt." olur.
- Gezinme (modül kipi): `yazilar/yayin.json` anahtarı modül numarasıdır: `{"3.1": "<Medium adresi>"}` (ya da `{"3.1": {"1": "<adres>"}}`). Yayımlanmamış ders "(yakında)" kalır. Eski `"3.01"` anahtarları yalnız eski parçalar içindir.
- Gezinme (eski parça kipi): `yazilar/yayin.json` (`{"3.01": {"1": "<Medium adresi>", "2": "…"}}`) okunur. Yayımlanmış parça bağlantı olur; yayımlanmamış olan "(yakında)" kalır. Önceki ders bağlantısı o dersin son parçasına, sonraki ders bağlantısı 1. parçasına gider. Aşama dizini `https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html` adresine bağlanır.
- Başlık: Medium önizleme başlığı en çok 100 karakter. `elle.json` içinde parça başına `onizleme_baslik`; tam başlık 100'ü geçmiyorsa yazılmasa da olur. `donusum-raporu.txt` her ikisini listeler. Tam başlığı da 100'ün altında tut.
- `--denetle` şunları da denetler: parçada `<pre>`, `<figcaption>`, "Claude", boş `<p>`/boş satır, bağlantıyla başlayan `<li>` yok; her `GIST:` yer tutucusu `gistler.json`'da var; önizleme başlığı <= 100; şüpheli görsel boyutu yok.
- SVG: dersteki bozuk nokta çiftleri (boşluk eksik) PNG'de onarılır ve raporda "DERS HATASI" olarak yazılır. Kırpma, dersin kendi `viewBox`'ı ile sınırlanır.

Yapılacak (Ömer): Gist adreslerini `gistler.json` içine yaz; aktarmadan sonra taslakta her adresin sonunda Enter'a bas.

Ek sınırlar (denendi):
- Aktarmadan sonra sayfadan hemen çıkılmaz: görseller Medium'a yüklenene kadar (yaklaşık 20-30 sn) beklenir. Erken çıkılırsa taslak yarım kaydedilir (başlık boş, görseller yok, metin kırpık). Denetim: sayfa yeniden yüklenir; bütün görsellerin adresi `cdn-images` olmalı, kelime sayısı tutmalı.
- Başlık 100 karakteri geçerse Medium önizleme başlığını ilk ayırıcıda keser.
- Açık kusur: Medium her başlığın altına boş bir başlık satırı ekliyor (boşluk olarak görünür); nedeni bulunamadı.

## Aktarma sonrası temizlik: tek adım (2026-11-30, Ders 3.02-3.04)

- Boş başlık satırlarının nedeni kaynaktaki satır sonları değil (sıkıştırılmış HTML ile denendi; aynı). Medium her başlığın altına kendisi ekliyor.
- Temizlik ve Gist gömme, sayfada çalışan tek bir betikle yapılır: boş başlık seçilir ve düzenleyiciye `Backspace` tuş olayı gönderilir; yalnız Gist adresi içeren paragrafın sonuna gidilip `Enter` tuş olayı gönderilir (her Gist için yaklaşık 7 sn beklenir). Medium bu olayları işler ve kaydeder.
- Sayfadan çıkmadan önce üst çubukta "Saved" yazısı beklenir; sonra sayfa yeniden yüklenip görsel sayısı (hepsi `cdn-images`), Gist sayısı ve boş başlık sayısı (0) kaynakla karşılaştırılır.
- Taslak adresleri `yazilar/taslaklar.json` dosyasında; yayımlanınca `yazilar/yayin.json` dosyasına ve portfolyodaki `dersler.ts` dosyasına eklenir.
- Medium günlük sınırı: 24 saatte en çok 5 yazı yayımlanır ya da zamanlanır (2026-11-30'da 6. yazıda görüldü: "maximum number of stories allowed in the past 24 hours"). Zamanlama da sayılır. Tempo planı buna göre: günde en çok 5 parça.
