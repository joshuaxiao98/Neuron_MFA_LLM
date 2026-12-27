(function () {
  'use strict';
  const byId = id => document.getElementById(id);
  const zh = document.documentElement.lang.startsWith('zh');
  document.documentElement.classList.add('js');
  if (byId('copy')) {
    byId('copy').addEventListener('click', async () => {
      const bib = byId('bib');
      try {
        await navigator.clipboard.writeText(bib.textContent.trim());
        byId('copied').textContent = zh ? '已复制' : 'Copied';
      } catch {
        const range = document.createRange();
        range.selectNodeContents(bib);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        byId('copied').textContent = zh ? '已选中，请手动复制' : 'Text selected. Copy it manually.';
      }
    });
  }
  const links = Array.from(document.querySelectorAll('.toc a[href^="#"]'));
  if (links.length) {
    const headings = links.map(a => byId(a.hash.slice(1)));
    let current;
    function highlight() {
      const index = headings.filter(h => h.getBoundingClientRect().top <= 96).length-1;
      if (current === index) return;
      current = index;
      links.forEach((a,i) => {
        a.classList.toggle('current', i === current);
        if (i === current) a.setAttribute('aria-current','location');
        else a.removeAttribute('aria-current');
      });
    }
    highlight();
    window.addEventListener('scroll',highlight,{passive:true});
  }
  if (byId('digits')) {
    function percent(x) {
      if (x > 0 && x < 0.0001) return '<0.01%';
      if (x < 1 && x > 0.9999) return '>99.99%';
      return (100 * x).toFixed(2) + '%';
    }
    function calculate() {
      const n = Number(byId('digits').value);
      const odds = Number(byId('odds').value);
      const success = Math.pow(odds / 100, n);
      const zero = Math.pow(1 - success, 50);
      byId('nd').textContent = n;
      byId('np').textContent = odds + '%';
      byId('odds').setAttribute('aria-valuetext', odds + '%');
      byId('perfect').textContent = percent(success);
      byId('none').textContent = percent(zero);
      byId('pbar').style.width = success * 100 + '%';
      byId('zbar').style.width = zero * 100 + '%';
    }
    ['digits', 'odds'].forEach(id => byId(id).addEventListener('input', calculate));
    calculate();
  }
})();
