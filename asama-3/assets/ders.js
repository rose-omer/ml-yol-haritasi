// Ortak ders betiği: MathJax ayarı, sınav bileşeni, ders tamamlama kaydı.
window.MathJax = {
  tex: { inlineMath: [['\\(', '\\)']], displayMath: [['\\[', '\\]']] },
  svg: { fontCache: 'global' }
};

function saklaOku(anahtar) {
  try { return JSON.parse(localStorage.getItem(anahtar)); } catch (e) { return null; }
}
function saklaYaz(anahtar, deger) {
  try { localStorage.setItem(anahtar, JSON.stringify(deger)); } catch (e) { /* depolama yoksa geç */ }
}

document.addEventListener('DOMContentLoaded', function () {
  // Sınav: <div class="quiz" data-dogru="2"> içinde <button> seçenekleri (0'dan sayılır).
  var sinavlar = document.querySelectorAll('.quiz');
  var dogruSayisi = 0, cevaplanan = 0;
  var puan = document.getElementById('puan');
  sinavlar.forEach(function (q) {
    var dogru = Number(q.dataset.dogru);
    var dugmeler = q.querySelectorAll('button');
    dugmeler.forEach(function (b, i) {
      b.addEventListener('click', function () {
        if (q.classList.contains('bitti')) return;
        q.classList.add('bitti');
        dugmeler.forEach(function (d) { d.disabled = true; });
        dugmeler[dogru].classList.add('dogru');
        if (i === dogru) dogruSayisi++; else b.classList.add('yanlis');
        cevaplanan++;
        if (puan) puan.textContent = dogruSayisi + ' / ' + cevaplanan + ' doğru (toplam ' + sinavlar.length + ' soru)';
        if (cevaplanan === sinavlar.length) {
          var ad = location.pathname.split('/').pop();
          var kayit = saklaOku('asama3') || {};
          kayit[ad] = { dogru: dogruSayisi, toplam: sinavlar.length };
          saklaYaz('asama3', kayit);
        }
      });
    });
  });

  // Dizin sayfası: tamamlanan dersleri işaretle.
  var kayit = saklaOku('asama3') || {};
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
