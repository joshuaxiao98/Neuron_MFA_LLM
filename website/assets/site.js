(function () {
  'use strict';
  const byId = id => document.getElementById(id);
  const zh = document.documentElement.lang.startsWith('zh');
  document.documentElement.classList.add('js');
  const menu = byId('menu');
  const hamburger = document.querySelector('.hamb');
  function openMenu(open) {
    menu.classList.toggle('open', open);
    hamburger.setAttribute('aria-expanded', String(open));
    if (open) menu.querySelector('a').focus();
  }
  hamburger.addEventListener('click', () => openMenu(!menu.classList.contains('open')));
  menu.addEventListener('click', () => openMenu(false));
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && menu.classList.contains('open')) {
      openMenu(false);
      hamburger.focus();
    }
  });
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
  if (!byId('records')) return;
  const records = JSON.parse(byId('records').textContent);
  const model = byId('model'), task = byId('task'), step = byId('step'), plot = byId('plot');
  const left = 37, right = 21;
  const blue = '#3456d0', orange = '#c14c14';
  function render() {
    const rows = records.filter(r => r.model === model.value);
    const selected = Number(step.value);
    const row = rows[selected];
    const trainingStep = row.checkpoint.toLocaleString('en-US');
    byId('stepval').textContent = trainingStep;
    step.setAttribute('aria-valuetext', trainingStep);
    byId('struct').textContent = row.E.toFixed(2);
    byId('tname').textContent = task.value;
    byId('score').textContent = row.scores[task.value].toFixed(2);
    const w = plot.clientWidth, h = plot.clientHeight;
    if (w < 80) return;
    const x = i => left + (w - left - right) * i / (rows.length - 1);
    const y = v => 13 + (h - 46) * (1 - v);
    let svg = '';
    for (let i = 0; i <= 5; i++) {
      const Y = y(i / 5);
      svg += `<path d="M${left} ${Y}H${w-right}" stroke="#dae2ef" stroke-dasharray="${i?'4 4':'none'}"/>
        <text x="${left-10}" y="${Y+4}" text-anchor="end">${(i / 5).toFixed(1)}</text>`;
    }
    rows.forEach((r,i) => {
      if (w < 510 && i % 3 !== 0) return;
      const label = r.checkpoint >= 1000 ? r.checkpoint / 1000 + 'k' : r.checkpoint;
      svg += `<text x="${x(i)}" y="${h-5}" text-anchor="middle">${label}</text>`;
    });
    svg += `<path d="M${x(selected)} 8V${y(0)}" stroke="#798cab" stroke-dasharray="4 4"/>`;
    function series(color, value, square) {
      const points = rows.map((r,i) => x(i) + ',' + y(value(r))).join(' ');
      svg += `<polyline points="${points}" fill="none" stroke="${color}" stroke-width="2.8" stroke-linejoin="round"/>`;
      rows.forEach((r,i) => {
        const X = x(i), Y = y(value(r)), size = i === selected ? 6.5 : 4.5;
        if (i === selected) svg += `<circle cx="${X}" cy="${Y}" r="13" fill="${color}" opacity=".12"/>`;
        const attrs = `fill="${color}" stroke="white" stroke-width="1.6"/>`;
        svg += square ? `<rect x="${X-size+1}" y="${Y-size+1}" width="${2*size-2}" height="${2*size-2}" rx="1" ${attrs}` :
          `<circle cx="${X}" cy="${Y}" r="${size}" ${attrs}`;
      });
    }
    series(blue, r => r.E, false);
    series(orange, r => r.scores[task.value], true);
    plot.innerHTML = `<svg aria-hidden="true" viewBox="0 0 ${w} ${h}">${svg}</svg>`;
  }
  function choose(e) {
    const box = plot.getBoundingClientRect();
    const index = Math.round((e.clientX - box.left - left) / (box.width - left - right) * Number(step.max));
    const next = Math.max(0,Math.min(Number(step.max), index));
    if (next !== Number(step.value)) { step.value = next; render(); }
  }
  plot.addEventListener('pointerdown', choose);
  plot.addEventListener('pointermove', e => { if (e.pointerType === 'mouse' || e.buttons === 1) choose(e); });
  step.addEventListener('input', render);
  [model, task].forEach(el => el.addEventListener('change', render));
  if (typeof ResizeObserver === 'function') new ResizeObserver(render).observe(plot);
  else window.addEventListener('resize', render);
  render();
})();
