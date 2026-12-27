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
  const deltas = ['dE','dSciQ','dTask'].map(id => document.getElementById(id));
  const data = JSON.parse(ui.records.textContent);
  const percent = n => Math.round(n * 100) + '%';
  const colors = ['#b64615', '#116968', '#63567e'];
  const zh = document.documentElement.lang.startsWith('zh');
  let rows, ref, positions, width, height, drag;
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
    height = plot.clientHeight || 315;
    if (width < 150 || height < 140) return;
    const narrow = width < 420, short = height < 260;
    const font = narrow ? 12 : 13;
    const titleSize = short || narrow ? 13 : 15;
    const start = narrow ? 39 : 43;
    // Allow the data to fill smaller screens when both endpoint labels are short.
    const gutter = { WSC:43, PIQA:44, LogiQA:56, LAMBADA:69, 'ARC-easy':63, 'ARC-challenge':68 };
    const end = width - (narrow ? (gutter[task.value] || 78) : 109);
    const topY = short ? 23 : 30, gap = short ? 34 : 44;
    const bottom = height - (short ? 22 : 27);
    const track = (bottom - topY - gap) / 2;
    const floors = [topY + track, bottom];
    const scaleX = n => start + Math.sqrt(n / 143000) * (end - start);
    const scaleY = (j, v) => floors[j ? 1 : 0] - track * v / (j ? 1 : .8);
    positions = rows.map(r => scaleX(r.checkpoint));
    const i = +step.value, selected = positions[i], points = rows.map(values);
    const checkpoint = rows[i].checkpoint.toLocaleString('en-US');
    const names = ['E', 'SciQ', task.value];
    const titles = zh ? ['结构指标', '任务准确率'] : ['Structural score', 'Task accuracy'];
    const out = [];
    for (let t = 0; t < 2; t++) {
      const floor = floors[t], ceiling = floor - track;
      const baseline = ceiling - (short ? 11 : 14);
      out.push(`<text x="${start}" y="${baseline}" font-size="${titleSize}" font-weight="620" fill="#263437">${titles[t]}</text>`);
      if (!t) out.push(`<text x="${width-3}" y="${baseline}" text-anchor="end" font-weight="580" fill="#39494e">${zh ? '第 ' + checkpoint + ' 步' : 'Step ' + checkpoint}</text>`);
      for (const f of [0, .5, 1]) {
        const py = floor - f * track;
        out.push(`<path d="M${start} ${py}H${end}" stroke="#d8dfe0" ${f ? 'stroke-dasharray="3 4"' : ''}/>
          <text x="${start-9}" y="${py+4}" text-anchor="end">${t ? percent(f) : (.8*f).toFixed(1)}</text>`);
      }
      out.push(`<rect x="${fmt(selected-5)}" y="${ceiling}" width="10" height="${track}" fill="#183a44" opacity=".05"/>
        <path d="M${fmt(positions[ref])} ${ceiling}V${floor}" stroke="#808d90" stroke-dasharray="3 4"/>`);
      if (i !== ref) out.push(`<path d="M${fmt(selected)} ${ceiling}V${floor}" stroke="#586b71"/>`);
    }

    // Keep the tick set fixed while scrubbing, even when early checkpoints nearly coincide.
    const ticks = [];
    for (const n of [0, 143000, 3000, 53000, 23000, 103000, 13000, 73000, 1000, 512]) {
      const label = n < 1000 ? String(n) : n / 1000 + 'k';
      const px = scaleX(n), half = label.length * font * .3;
      if (ticks.some(t => Math.abs(px-t.px) < half + t.half + 6)) continue;
      ticks.push({px, half});
      out.push(`<text x="${fmt(px)}" y="${height-5}" text-anchor="middle">${label}</text>`);
    }

    colors.forEach((color, j) => {
      const line = positions.map((px,k) => fmt(px) + ',' + fmt(scaleY(j, points[k][j]))).join(' ');
      out.push(`<polyline points="${line}" fill="none" stroke="${color}" stroke-width="${narrow ? 1.8 : 2.1}" stroke-linejoin="round"/>`);
    });
    function mark(k) {
      const active = k === i;
      const tight = k === 1 || k === 2;
      points[k].forEach((v,j) => {
        const color = colors[j];
        const size = active ? 4.6 : narrow ? 2.7 : 3.3;
        const limit = tight ? (positions[2] - positions[1]) * (active ? .61 : .43) : size;
        const tie = j === 1 && v === points[k][2];
        const r = fmt(Math.min(size, limit) + (tie ? 2 : 0));
        const shape = j === 0 ? `<circle r="${r}"/>` : j === 1
          ? `<rect x="-${r}" y="-${r}" width="${2*r}" height="${2*r}"/>`
          : `<path d="M0 -${r} L${r} 0 0 ${r} -${r} 0Z"/>`;
        const halo = active ? `<circle r="8" opacity=".14" stroke="none"/>` : '';
        out.push(`<g transform="translate(${fmt(positions[k])} ${fmt(scaleY(j,v))})" fill="${color}" stroke="white" stroke-width="${active ? 1.35 : .85}">${halo}${shape}</g>`);
      });
    }
    rows.forEach((_,k) => { if (k !== i) mark(k); });
    mark(i);

    // Label endpoints directly. Split the longest name at its hyphen on phones.
    const last = points[points.length - 1];
    const anchors = last.map((v,j) => scaleY(j,v));
    const labelSize = narrow ? 12 : 14;
    const split = narrow && task.value === 'ARC-challenge';
    const space = labelSize + 4 + (split ? 6 : 0);
    const lower = anchors[1] < anchors[2] ? 2 : 1;
    anchors[lower] = Math.max(anchors[lower], anchors[3-lower] + space);
    names.forEach((name,j) => {
      const lines = j === 2 && split ? ['ARC-', 'challenge'] : [name];
      const base = anchors[j] + 4 - (lines.length - 1)*6;
      lines.forEach((s,k) => out.push(`<text x="${end+10}" y="${fmt(base+13*k)}" font-size="${labelSize}" font-weight="620" fill="${colors[j]}">${s}</text>`));
    });
    const description = zh
      ? `${model.value} 的结构指标 E 和任务准确率。共用训练步横轴，虚线表示第 3,000 步。`
      : `${model.value} structural score E and task accuracy by training step. The dashed line marks step 3,000.`;
    const selectedText = `${zh ? '第 ' + checkpoint + ' 步' : 'Step ' + checkpoint}, E ${points[i][0].toFixed(2)}, SciQ ${percent(points[i][1])}, ${task.value} ${percent(points[i][2])}.`;
    plot.innerHTML = `<svg role="img" aria-label="${description} ${selectedText}" viewBox="0 0 ${width} ${height}" width="100%" height="${height}" style="display:block;pointer-events:none">
      <g font-size="${font}" font-family="inherit" fill="#536166">${out.join('')}</g></svg>`;
  }

  function update() {
    const row = rows[+step.value];
    const label = row.checkpoint.toLocaleString('en-US');
    ui.stepval.textContent = label;
    const base = rows[ref];
    const key = task.value;
    const diff = values(row).map((v,i) =>
      Math.round(v*100) - Math.round(values(base)[i]*100));
    const signed = (v,i) => {
      const sign = v > 0 ? '+' : v < 0 ? '−' : '';
      const n = Math.abs(v);
      return sign + (i ? n + (zh ? ' 点' : ' pp') : (n/100).toFixed(2));
    };
    deltas.forEach((cell,i) => { if (cell) cell.textContent = signed(diff[i],i); });
    if (row.checkpoint === 3000) {
      finding.textContent = zh ? '第 3,000 步是基准。请在图上选择另一个训练步。'
        : 'Step 3,000 is the reference. Select a different checkpoint on the chart.';
    } else {
      const [de, ds, dt] = diff;
      const change = (d, asScore=false) => {
        if (d === 0) return zh ? '相同' : 'the same';
        const n = asScore ? (Math.abs(d)/100).toFixed(2) : Math.abs(d);
        if (zh) return (d > 0 ? '高 ' : '低 ') + n + (asScore ? '' : ' 个百分点');
        return n + (asScore ? '' : Math.abs(d)===1 ? ' percentage point' : ' percentage points') +
          (d > 0 ? ' higher' : ' lower');
      };
      if (zh) {
        finding.textContent = `与第 3,000 步相比，第 ${label} 步的结构指标 E ${change(de,true)}。SciQ 准确率${change(ds)}，${key} 准确率${change(dt)}。`;
      } else {
        finding.textContent = `At step ${label}, E was ${change(de,true)} ${de===0 ? 'as' : 'than'} at step 3,000. SciQ accuracy was ${change(ds)}. ${key} accuracy was ${change(dt)}.`;
      }
      if (key === 'WSC' && row.checkpoint === 53000 && model.value === 'Pythia-1B'){
        finding.textContent = zh ? '从第 3,000 步到第 53,000 步，结构指标 E 从 0.23 升至 0.72。SciQ 准确率提高了 13 个百分点，WSC 在这两个检查点均为 37%。' :
          'From step 3,000 to 53,000, the structural score E rose from 0.23 to 0.72. SciQ gained 13 percentage points. WSC was 37% at both steps.';
      }
    }
    ui.struct.textContent = row.E.toFixed(2);
    ui.sciq.textContent = percent(row.scores.SciQ);
    ui.score.textContent = percent(row.scores[task.value]);
    const name = document.getElementById('modelname');
    if (name) name.textContent = model.value;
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
