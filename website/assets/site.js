(function () {
  'use strict';
  const byId = id => document.getElementById(id);
  const zh = document.documentElement.lang.startsWith('zh');
  document.documentElement.classList.add('js');
  const menu = document.querySelector('.mobilemenu');
  const nav = byId('site-nav');
  if(menu && nav) {
    function openMenu(show) {
      menu.setAttribute('aria-expanded',String(show));
      nav.classList.toggle('open',show);
    }
    menu.addEventListener('click',()=>openMenu(menu.getAttribute('aria-expanded')!=='true'));
    nav.addEventListener('click',()=>openMenu(false));
    document.addEventListener('keydown',e=>{
      if(e.key==='Escape' && menu.getAttribute('aria-expanded')==='true'){
        openMenu(false); menu.focus();
      }
    });
    document.addEventListener('click',e=>{ if(!nav.contains(e.target)&&!menu.contains(e.target))openMenu(false); });
  }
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
    const digits = byId('digits'), odds = byId('odds');
    const presets = [80, 90];
    let announcement;
    function probabilities(n, rate) {
      const success = Math.pow(rate / 100, n);
      return [success, Math.pow(1 - success, 50)];
    }
    const [baseSuccess, baseZero] = probabilities(20, 80);
    byId('pref').style.left = baseSuccess * 100 + '%';
    byId('zref').style.left = baseZero * 100 + '%';
    function percent(x) {
      if (x > 0 && x < 0.0001) return '<0.01%';
      if (x < 1 && x > 0.9999) return '>99.99%';
      return (100 * x).toFixed(2) + '%';
    }
    function calculate(announce = false) {
      const n = Number(digits.value), rate = Number(odds.value);
      const [success, zero] = probabilities(n, rate);
      presets.forEach(p => byId('copy' + p).setAttribute('aria-current', String(n === 20 && p === rate)));
      byId('nd').textContent = n;
      byId('np').textContent = rate + '%';
      odds.setAttribute('aria-valuetext', rate + '%');
      byId('perfect').textContent = percent(success);
      byId('none').textContent = percent(zero);
      byId('pbar').style.width = success * 100 + '%';
      byId('zbar').style.width = zero * 100 + '%';
      if (!announce) return;
      clearTimeout(announcement);
      announcement = setTimeout(() => {
        const spoken = x => percent(x).replace('<', 'less than ').replace('>', 'more than ');
        byId('copystatus').textContent = `${n} ${n === 1 ? 'digit' : 'digits'} at ${rate}% per digit. ` +
          `Perfect copy on one trial, ${spoken(success)}. No perfect copies in 50 independent trials, ${spoken(zero)}.`;
      }, 220);
    }
    presets.forEach(p => byId('copy' + p).addEventListener('click', () => {
      digits.value = 20;
      odds.value = p;
      calculate(true);
    }));
    [digits, odds].forEach(input => input.addEventListener('input', () => calculate(true)));
    calculate();
  }
})();
