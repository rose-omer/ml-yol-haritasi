// Ortak ders betiği: MathJax ayarı, sınav bileşeni, ders tamamlama kaydı.
window.MathJax = {
  tex: { inlineMath: [['\\(', '\\)']], displayMath: [['\\[', '\\]']] },
  svg: { fontCache: 'global' },
  startup: {
    pageReady: function () {
      return MathJax.startup.defaultPageReady().then(kucukTasmayiGizle);
    }
  }
};

// Satır içi formül yalnız gerçekten uzunsa kaysın: alt piksel yuvarlamasından
// gelen 1-4 piksellik taşmada kaydırma çubuğu çıkmasın. Pencere boyu değişince yeniden bakılır.
function kucukTasmayiGizle() {
  var ogeler = document.querySelectorAll('mjx-container:not([display="true"])');
  for (var i = 0; i < ogeler.length; i++) {
    var e = ogeler[i];
    e.style.overflowX = '';
    var fark = e.scrollWidth - e.clientWidth;
    if (fark > 0 && fark <= 4) e.style.overflowX = 'hidden';
  }
}
var tasmaZamanlayici;
window.addEventListener('resize', function () {
  clearTimeout(tasmaZamanlayici);
  tasmaZamanlayici = setTimeout(function () {
    if (window.MathJax && MathJax.startup && MathJax.startup.document) kucukTasmayiGizle();
  }, 300);
});

// Kayıt anahtarı aşamaya göre: asama1, asama3, … (dosya adları aşamalar arasında çakışır).
var KAYIT = 'asama' + ((location.pathname.match(/asama-(\d)/) || [0, '3'])[1]);

function saklaOku(anahtar) {
  try { return JSON.parse(localStorage.getItem(anahtar)); } catch (e) { return null; }
}
function saklaYaz(anahtar, deger) {
  try { localStorage.setItem(anahtar, JSON.stringify(deger)); } catch (e) { /* depolama yoksa geç */ }
}

document.addEventListener('DOMContentLoaded', function () {
  // Sınav: <div class="quiz" data-dogru="2"> içinde <button> seçenekleri (0'dan sayılır).
  // Puan, sorunun bölümündeki (section) #puan ya da "-puan" ile biten öğeye yazılır;
  // modül sayfasında her konunun sınavı ayrı sayılır.
  var bolumler = [];
  document.querySelectorAll('.quiz').forEach(function (q) {
    var kap = q.closest('section') || document.body;
    var s = null;
    bolumler.forEach(function (x) { if (x.kap === kap) s = x; });
    if (!s) {
      s = { kap: kap, dogru: 0, cevap: 0, toplam: kap.querySelectorAll('.quiz').length,
            puan: kap.querySelector('#puan, [id$="-puan"]') };
      bolumler.push(s);
    }
    var dogru = Number(q.dataset.dogru);
    var dugmeler = q.querySelectorAll('button');
    dugmeler.forEach(function (b, i) {
      b.addEventListener('click', function () {
        if (q.classList.contains('bitti')) return;
        q.classList.add('bitti');
        dugmeler.forEach(function (d) { d.disabled = true; });
        dugmeler[dogru].classList.add('dogru');
        if (i === dogru) s.dogru++; else b.classList.add('yanlis');
        s.cevap++;
        if (s.puan) s.puan.textContent = s.dogru + ' / ' + s.cevap + ' doğru (toplam ' + s.toplam + ' soru)';
        if (s.cevap === s.toplam) {
          var ad = location.pathname.split('/').pop();
          if (bolumler.length > 1 && kap.id) ad += '#' + kap.id;
          var kayit = saklaOku(KAYIT) || {};
          kayit[ad] = { dogru: s.dogru, toplam: s.toplam };
          saklaYaz(KAYIT, kayit);
        }
      });
    });
  });

  // Dizin sayfası: tamamlanan dersleri işaretle.
  var kayit = saklaOku(KAYIT) || {};
  document.querySelectorAll('ul.dersler a').forEach(function (a) {
    var ad = a.getAttribute('href').split('/').pop();
    if (kayit[ad]) {
      var s = document.createElement('span');
      s.textContent = '✓ ' + kayit[ad].dogru + '/' + kayit[ad].toplam;
      s.style.color = 'var(--dogru)';
      s.style.marginLeft = 'auto';
      a.parentElement.appendChild(s);
    }
  });
});
