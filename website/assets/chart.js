(() => {
  'use strict';
  const ids = 'records model task plot step stepval refE refSciQ refTask struct sciq score tname tname2';
  const ui = {};
  for (const id of ids.split(' ')) {
    ui[id] = document.getElementById(id);
    if (!ui[id]) return;
  }

  const { model, task, plot, step } = ui;
  const finding = document.getElementById('finding');
  const status = document.getElementById('chartstatus');
  const prev = document.getElementById('prev'), next = document.getElementById('next');
  if (!finding || !prev || !next) return;
  const intro = finding.innerHTML;
  const data = JSON.parse(ui.records.textContent);
  const percent = n => Math.round(n * 100) + '%';
  const colors = ['#b64615', '#116968', '#63567e'];
  const zh = document.documentElement.lang.startsWith('zh');
  let rows, ref, positions, width, height, drag;
  const left = 36, right = 18, top = 13;
  const x = n => left + Math.sqrt(n / 143000) * (width - left - right);
  const y = n => top + (1 - n) * (height - 32 - top);
  const fmt = n => +n.toFixed(2);
  const values = r => [r.E, r.scores.SciQ, r.scores[task.value]];
  let ready = false, announcement;

  // Keep rapid changes silent until the user settles on a checkpoint.
  function announceSelection() {
    if (!ready || !status) return;
    clearTimeout(announcement);
    announcement = setTimeout(() => {
      const label = ui.stepval.textContent;
      const scores = [`E ${ui.struct.textContent}`, `SciQ ${ui.sciq.textContent}`,
        `${task.value} ${ui.score.textContent}`];
      status.textContent = zh
        ? `${model.value}，第 ${label} 步，${scores.join('，')}。`
        : `${model.value}, step ${label}, ${scores.join(', ')}.`;
    }, 200);
  }

  function draw() {
    if (!rows || !rows.length) return;
    width = plot.clientWidth;
    height = plot.clientHeight || 285;
    if (width < 100 || height < 80) return;
    const font = width < 420 ? 11 : 12;
    const i = +step.value;
    positions = rows.map(r => x(r.checkpoint));
    const selected = positions[i];
    const bottom = y(0);
    const out = [];
    for (const v of [0, .25, .5, .75, 1]) {
      out.push(`<path d="M${left} ${y(v)}H${width-right}" stroke="#dce2e0" stroke-dasharray="3 4"/>
        <text x="${left-9}" y="${y(v)+4}" text-anchor="end">${v}</text>`);
    }

    // Keep the endpoints and reference legible before fitting intermediate labels.
    const ticks = [];
    for (const n of [0, 143000, 3000, 53000, 103000, 23000, 13000, 73000, 1000, 512]) {
      const label = n < 1000 ? String(n) : n / 1000 + 'k';
      const half = label.length * font * .30;
      if (ticks.some(t => Math.abs(t.pos - x(n)) < t.half + half + 6)) continue;
      ticks.push({ pos: x(n), half });
      out.push(`<text x="${fmt(x(n))}" y="${height-7}" text-anchor="middle">${label}</text>`);
    }

    out.push(`<rect x="${fmt(selected-7)}" width="14" y="${top}" height="${bottom-top}" fill="#132d34" opacity=".045"/>
      <path d="M${fmt(x(3000))} ${top}V${bottom}" stroke="#8c918e" stroke-dasharray="3 4"/>`);
    if (i !== ref) out.push(`<path d="M${fmt(selected)} ${top}V${bottom}" stroke="#6b7978"/>`);

    const points = rows.map(values);
    colors.forEach((color, j) => {
      const line = positions.map((px, k) => fmt(px) + ',' + fmt(y(points[k][j]))).join(' ');
      out.push(`<polyline points="${line}" fill="none" stroke="${color}" stroke-width="${width < 420 ? 1.8 : 2.2}" stroke-linejoin="round"/>`);
    });

    // Paint the selection last. Concentric marks retain both series at a tie.
    function mark(k) {
      const active = k === i;
      const tight = (k === 1 || k === 2) && width < 410;
      const size = active ? 5 : tight ? 2.05 : width < 420 ? 2.8 : 3.6;
      points[k].forEach((v, j) => {
        const overlap = points[k].slice(j + 1).includes(v);
        const r = fmt(size + (overlap ? 2.6 : 0));
        const color = colors[j];
        const shape = [
          `<circle r="${r}"/>`,
          `<rect x="-${r}" y="-${r}" width="${r*2}" height="${r*2}"/>`,
          `<path d="M0 -${r} L${r} 0 0 ${r} -${r} 0Z"/>`
        ][j];
        const halo = active ? `<circle r="10" fill="${color}" opacity=".15" stroke="none"/>` : '';
        out.push(`<g transform="translate(${fmt(positions[k])} ${fmt(y(v))})" fill="${color}" stroke="white" stroke-width="${active ? 1.65 : 1}">${halo}${shape}</g>`);
      });
    }
    rows.forEach((_, k) => { if (k !== i) mark(k); });
    mark(i);
    plot.innerHTML = `<svg aria-hidden="true" viewBox="0 0 ${width} ${height}" width="100%" height="${height}" style="display:block;pointer-events:none" fill="#586460"><g font-size="${font}" font-family="inherit">${out.join('')}</g></svg>`;
  }

  function update() {
    const row = rows[+step.value];
    const label = row.checkpoint.toLocaleString('en-US');
    ui.stepval.textContent = label;
    const base = rows[ref];
    const key = task.value;
    if (model.value === 'Pythia-1B' && key === 'WSC' && row.checkpoint === 53000) {
      finding.innerHTML = intro;
    } else if (+step.value === ref) {
      finding.textContent = zh
        ? model.value + ' 第 3,000 步是对照点。请在图中选择另一个检查点，比较结构指标与任务表现。'
        : 'Step 3,000 is the reference checkpoint for ' + model.value + '. Select another point to compare structure and accuracy.';
    } else {
      const [a,b] = row.checkpoint < 3000 ? [row,base] : [base,row];
      const lo = a.checkpoint.toLocaleString('en-US'), hi = b.checkpoint.toLocaleString('en-US');
      const change = (first,last) => first === last
        ? (zh ? '两端均为 ' + first : 'was ' + first + ' at both endpoints')
        : (zh ? '从 ' + first + ' 变为 ' + last : 'went from ' + first + ' to ' + last);
      const e = change(a.E.toFixed(2),b.E.toFixed(2));
      const first = change(percent(a.scores.SciQ),percent(b.scores.SciQ));
      const second = change(percent(a.scores[key]),percent(b.scores[key]));
      finding.textContent = zh
        ? `${model.value} 第 ${lo} 步至第 ${hi} 步，结构指标 ${e}。SciQ 准确率${first}，${key} 准确率${second}。`
        : `In ${model.value}, between steps ${lo} and ${hi}, the structural index ${e}. SciQ accuracy ${first}. ${key} accuracy ${second}.`;
    }
    ui.struct.textContent = row.E.toFixed(2);
    ui.sciq.textContent = percent(row.scores.SciQ);
    ui.score.textContent = percent(row.scores[task.value]);
    const firstStep = +step.value === 0, lastStep = +step.value === rows.length - 1;
    // Move focus before disabling its current owner at either endpoint.
    if ((firstStep && document.activeElement === prev) || (lastStep && document.activeElement === next)) {
      step.focus({ preventScroll: true });
    }
    prev.disabled = firstStep;
    next.disabled = lastStep;
    draw();
    announceSelection();
  }

  function load() {
    rows = data.filter(r => r.model === model.value).sort((a, b) => a.checkpoint - b.checkpoint);
    ref = rows.findIndex(r => r.checkpoint === 3000);
    if (ref < 0) return;
    const r = rows[ref];
    ui.tname.textContent = ui.tname2.textContent = task.value;
    ui.refE.textContent = r.E.toFixed(2);
    ui.refSciQ.textContent = percent(r.scores.SciQ);
    ui.refTask.textContent = percent(r.scores[task.value]);
    update();
  }

  function select(clientX) {
    if (!positions) return;
    const rect = plot.getBoundingClientRect();
    const px = (clientX - rect.left) * width / rect.width;
    const distance = k => Math.abs(positions[k] - px);
    const i = positions.reduce((best, _, k) => distance(k) < distance(best) ? k : best, 0);
    if (i !== +step.value) {
      step.value = i;
      update();
    }
  }

  plot.style.touchAction = 'pan-y pinch-zoom';
  plot.addEventListener('pointerdown', e => {
    if (e.button !== 0 || !e.isPrimary) return;
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, moving: false };
    plot.setPointerCapture(e.pointerId);
  });
  plot.addEventListener('pointermove', e => {
    if (!drag || e.pointerId !== drag.id) return;
    if (!drag.moving) {
      const dx = Math.abs(e.clientX - drag.x), dy = Math.abs(e.clientY - drag.y);
      if (Math.max(dx, dy) < 6) return;
      if (dy >= dx) { drag = null; return; }
      drag.moving = true;
    }
    select(e.clientX);
  });
  plot.addEventListener('pointerup', e => {
    if (!drag || e.pointerId !== drag.id) return;
    if (drag.moving || Math.abs(e.clientY - drag.y) < 6) select(e.clientX);
    drag = null;
  });
  for (const type of ['pointercancel', 'lostpointercapture']) {
    plot.addEventListener(type, e => { if (drag && e.pointerId === drag.id) drag = null; });
  }
  model.addEventListener('change', load);
  task.addEventListener('change', load);
  prev.addEventListener('click',()=>{step.value=+step.value-1;update();});
  next.addEventListener('click',()=>{step.value=+step.value+1;update();});
  step.addEventListener('change', update);
  step.value = 6;
  task.value = 'WSC';
  load();
  ready = true;
  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(() => {
      if (plot.clientWidth !== width || plot.clientHeight !== height) draw();
    }).observe(plot);
  } else window.addEventListener('resize', draw);
})();
