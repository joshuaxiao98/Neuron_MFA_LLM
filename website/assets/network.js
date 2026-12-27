/* A one-hop star with illustrative weights. Each plotted radius is
   d = 1 / abs(weight) + 1. The final 1 is the penalty for a single hop. */
(function () {
  'use strict';
  const tau = Math.PI * 2;
  let seed = 137;
  function random() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const nodes = [];
  for (let arm = 0; arm < 40; arm++) {
    const theta = arm * tau / 40 + random() * .084;
    const outer = .72 + .23 * random() + .045 * Math.sin(theta * 5);
    const count = 8 + Math.round(random() * 16);
    for (let i = 0; i < count; i++) {
      const a = theta + (random() - .5) * (arm % 3 === 0 ? .026 : .144);
      const d = 10 * (.125 + (outer - .125) * Math.pow(random(), .48));
      const weight = 1 / (d - 1);
      const dist = 1 / Math.abs(weight) + 1;
      const r = .9 + 2.6 * Math.pow(random(), 3);
      nodes.push({a, d:dist, size:r});
    }
  }
  const coord = (a, d) => {
    const x = 28.3 * Math.cos(a) * d, y = 14.45 * Math.sin(a) * d;
    return [(321 + .966*x + .259*y).toFixed(2), (180 - .259*x + .966*y).toFixed(2)];
  };
  nodes.forEach(n => { n.p = coord(n.a,n.d); });
  nodes.sort((a,b)=>a.p[1]-b.p[1]);
  const ring = (d,style) => `<ellipse transform="rotate(-15 321 180)" cx="321" cy="180" rx="${28.3*d}" ry="${14.45*d}" ${style}/>`;
  const ray = node => 'M321 180L'+node.p.join(' ');
  function paint(radius, live=false) {
    const on=nodes.filter(n=>n.d<=radius),off=nodes.filter(n=>n.d>radius);
    let html=ring(10,'stroke="#a8b0b3" stroke-dasharray="1 5" fill="none"') +
      ring(radius,'fill="#e56c20" fill-opacity=".046" stroke="#bd4b14" stroke-width="1.15"');
    for(let d=2;d<10;d+=2) html+=ring(d,'fill="none" stroke="#53626a" stroke-width=".55" opacity=".33"');
    for(let i=0;i<120;i++) {
      let a=i*tau/120;
      html+='<path stroke="#6e7c83" opacity=".7" stroke-width=".65" d="M'+coord(a,10.12).join(' ')+' L'+coord(a,i%5?10.23:10.43).join(' ')+'"/>';
    }
    if (live) {
      for (const n of nodes) {
        html+='<path fill="none" stroke="#43525a" stroke-width=".56" opacity=".22" d="'+ray(n)+'"/>';
      }
    } else for (const [list,col,opacity] of [[off,'#43525a',.23],[on,'#c05214',.41]]) {
      for (let i=0;i<list.length;i+=7) {
        html+='<path fill="none" stroke="'+col+'" stroke-width=".59" opacity="'+opacity+'" d="'+list.slice(i,i+7).map(ray).join('')+'"/>';
      }
    }
    for (const n of nodes) {
      const fill=n.d<=radius?(n.size>2.4?'#aa3607':'#df6020'):(n.size>2.4?'#37474e':'#63727b');
      html+='<circle cx="'+n.p[0]+'" cy="'+n.p[1]+'" r="'+n.size.toFixed(2)+'" fill="'+fill+'" stroke="#fafafa" stroke-width=".5"/>';
    }
    const end=coord(Math.PI,radius);
    html+='<path stroke="#fbf7f2" stroke-width="4" d="M321 180L'+end.join(' ')+'"/>';
    html+='<path stroke="#712e10" stroke-width="1.25" d="M321 180L'+end.join(' ')+'"/>';
    html+='<circle cx="'+end[0]+'" cy="'+end[1]+'" r="4.5" fill="#fff" stroke="#943c13" stroke-width="2"/>';
    html+='<circle cx="321" cy="180" r="6.8" fill="#18272d" stroke="white" stroke-width="2"/>';
    return {html, count:on.length, total:nodes.length};
  }
  if (typeof module !== 'undefined') {module.exports=paint;return;}
  const el = id => document.getElementById(id);
  const input=el('radius'), svg=el('graph'),button=el('play');
  if (!input || !svg) return;
  const zh=document.documentElement.lang.startsWith('zh');
  // Keep the SVG geometry in place while the reader moves the radius.
  svg.innerHTML=paint(1,true).html;
  const dots=svg.querySelectorAll('circle');
  const lines=svg.querySelectorAll('path');
  const boundary=svg.querySelectorAll('ellipse')[1];
  let timer, last=1;
  function applyRadius(radius) {
    let count=0;
    const tip=coord(Math.PI,radius);
    boundary.setAttribute('rx',28.3*radius);
    boundary.setAttribute('ry',14.45*radius);
    for(const path of [lines[lines.length-1],lines[lines.length-2]]) {
      path.setAttribute('d','M321 180L'+tip.join(' '));
    }
    dots[nodes.length].setAttribute('cx',tip[0]);
    dots[nodes.length].setAttribute('cy',tip[1]);
    nodes.forEach((n,i) => {
      const hit=n.d<=radius;
      if(hit) count++;
      if(hit===(n.d<=last)) return;
      dots[i].setAttribute('fill',hit?(n.size>2.4?'#aa3607':'#df6020'):(n.size>2.4?'#37474e':'#63727b'));
      const line=lines[lines.length-2-nodes.length+i];
      line.setAttribute('stroke',hit?'#c05214':'#43525a');
      line.setAttribute('opacity',hit?'.41':'.22');
    });
    last=radius;
    return {count, total:nodes.length};
  }
  function update(){
    const d=+input.value;
    const result=applyRadius(d);
    el('radval').textContent=d.toFixed(1);
    el('reached').textContent=result.count;
    el('size').textContent=result.total;
    input.setAttribute('aria-valuetext',zh?('半径 '+d.toFixed(1)+'，覆盖 '+result.count+' 个邻居'):('Radius '+d.toFixed(1)+', '+result.count+' neighbors'));
  }
  function pause(){
    clearInterval(timer);timer=null;
    button.setAttribute('aria-label',zh?'播放半径变化':'Play radius sweep');
    button.classList.remove('playing');
  }
  button.addEventListener('click',()=>{
    if(timer){pause();return;}
    button.classList.add('playing');
    button.setAttribute('aria-label',zh?'暂停':'Pause radius sweep');
    input.value=1; update();
    timer=setInterval(()=>{
      input.value=(+input.value+.1).toFixed(1);
      update();
      if (+input.value>=10) pause();
    },90);
  });
  input.addEventListener('input',()=>{pause();update()});
  function setFromPoint(e){
    const t=svg.getBoundingClientRect();
    const x=(e.clientX-t.left)*640/t.width-321;
    const y=(e.clientY-t.top)*360/t.height-180;
    input.value=Math.hypot((x*.966-y*.259)/28.3,(y*.966+x*.259)/14.45).toFixed(1);
    pause();update();
  }
  let pointer;
  svg.addEventListener('pointerdown',e=>{
    if(!e.isPrimary||e.button!==0)return;
    pointer=e.pointerId;svg.setPointerCapture(pointer);
  });
  svg.addEventListener('pointermove',e=>{
    if(pointer===e.pointerId)setFromPoint(e);
  });
  svg.addEventListener('pointerup',e=>{if(pointer===e.pointerId)setFromPoint(e);pointer=null;});
  svg.addEventListener('lostpointercapture',()=>{pointer=null;});
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
  if('IntersectionObserver' in window) new IntersectionObserver(entries=>{
    if(!entries[0].isIntersecting)pause();
  }).observe(svg);
  update();
  el('controls').hidden=false;
})();
