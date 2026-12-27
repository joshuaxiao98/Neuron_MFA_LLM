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
  // Compare the same number of outgoing edges with a second distribution
  // of illustrative weights. These counts are separate from the Pythia tables.
  const compare = el('compare'), curves = el('curves'), label = el('compare-text');
  const distancesA=nodes.map(n=>n.d).sort((a,b)=>a-b);
  const distancesB=distancesA.map(d=>1+9*Math.pow((d-1)/9,2.15));
  const countAt=(distances,r)=>distances.reduce((n,x)=>n+(x<=r),0);
  const toX=d=>62+510*(d-1)/9, toY=v=>291-230*v/nodes.length;
  function stair(ds) {
    return 'M62 291'+ds.map((d,i)=>'H'+toX(d).toFixed(2)+'V'+toY(i+1).toFixed(2)).join('')+'H572';
  }
  const grid = [0,200,400,654].map(k=>'<path d="M62 '+toY(k)+'H572" stroke="#bec7c8" stroke-dasharray="4 5"/><text x="50" y="'+(toY(k)+6)+'" text-anchor="end">'+k+'</text>').join('');
  const ticks = [1,2,4,6,8,10].map(k=>'<text x="'+toX(k)+'" y="317" text-anchor="middle">'+k+'</text>').join('');
  curves.innerHTML=`<g font-family="inherit" font-size="19" fill="#435055">
   <text x="62" y="33" fill="#202729" font-weight="600">${zh?'邻居数':'Neighbors'}</text>
   <path d="M220 26h48" stroke="#a73f0c" stroke-width="3"/>
   <circle cx="244" cy="26" r="6" fill="#a73f0c"/>
   <text x="279" y="33" fill="#a73f0c" font-weight="590">${zh?'神经元 A':'Neuron A'}</text>
   <path d="M409 26h48" stroke="#116968" stroke-width="3" stroke-dasharray="8 3"/>
   <rect x="427" y="20" width="12" height="12" fill="#116968"/>
   <text x="468" y="33" fill="#116968" font-weight="590">${zh?'神经元 B':'Neuron B'}</text>
   ${grid}${ticks}
   <text x="317" y="347" text-anchor="middle">${zh?'半径':'Radius'}</text>
   <path d="${stair(distancesB)}" stroke="#116968" stroke-width="2.8" fill="none" stroke-dasharray="8 3"/>
   <path d="${stair(distancesA)}" stroke="#ae4312" stroke-width="2.8" fill="none"/>
   <path id="guide" stroke="#46535a" stroke-width="1.3"/>
   <rect id="bdot" width="14" height="14" fill="#116968" stroke="#fff" stroke-width="2"/>
   <circle id="adot" r="5.5" fill="#ae4312" stroke="#fff" stroke-width="2"/>
  </g>`;
  function updateCurves(r,countA) {
    const countB=countAt(distancesB,r);
    const x=toX(r);
    el('guide').setAttribute('d','M'+x+' 58V291');
    el('adot').setAttribute('cx',x);
    el('adot').setAttribute('cy',toY(countA));
    el('bdot').setAttribute('x',x-7);
    el('bdot').setAttribute('y',toY(countB)-7);
    el('othercount').textContent=countB;
    return countB;
  }
  let comparing=false;
  function changeView(){
    const show = !comparing;
    comparing = show;

    svg.style.visibility=show?'hidden':'visible';
    curves.style.visibility=show?'visible':'hidden';
    el('other').hidden=!show;
    el('normal').hidden=show;
    label.textContent=show?(zh?'查看神经元 A':'Show neuron A'):(zh?'比较两个神经元':'Compare neurons');
    el('fixed').textContent=show?(zh?'合成示例，各 654 条出边':'Synthetic · 654 edges each'):(zh?'合成权重示例':'Synthetic weights');
    update();
    el('neighborhoodstatus').textContent=input.getAttribute('aria-valuetext');
  }
  compare.addEventListener('click',changeView);
  compare.hidden=false;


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
    const b=updateCurves(d,result.count);
    el('firstcount').textContent=result.count;
    el('radval').textContent=d.toFixed(1);
    el('reached').textContent=result.count;
    el('size').textContent=result.total;
    if(comparing){
      input.setAttribute('aria-valuetext',(zh?'半径 ':'Radius ')+d.toFixed(1)+', A '+result.count+', B '+b);
    } else input.setAttribute('aria-valuetext',zh?('半径 '+d.toFixed(1)+'，覆盖 '+result.count+' 个邻居，共 '+result.total+' 个'):('Radius '+d.toFixed(1)+', '+result.count+' of '+result.total+' neighbors'));
  }
  function pause(announce=true){
    if(timer && announce)el('neighborhoodstatus').textContent=input.getAttribute('aria-valuetext');
    clearInterval(timer);timer=null;
    button.setAttribute('aria-label',zh?'播放半径变化':'Play radius sweep');
    button.classList.remove('playing');
  }
  button.addEventListener('click',()=>{
    if(timer){pause();return;}
    button.classList.add('playing');
    button.setAttribute('aria-label',zh?'暂停':'Pause radius sweep');
    if(+input.value>=10 || !button.dataset.started) input.value=1;
    button.dataset.started='yes'; update();
    timer=setInterval(()=>{
      input.value=(+input.value+.1).toFixed(1);
      update();
      if (+input.value>=10) pause();
    },90);
  });
  input.addEventListener('input',()=>{pause(false);update()});
  function setFromPoint(e){
    const t=e.currentTarget.getBoundingClientRect();
    const x=(e.clientX-t.left)*640/t.width-321;
    const y=(e.clientY-t.top)*360/t.height-180;
    input.value=(e.currentTarget===curves? 1+(x+321-62)*9/510:Math.hypot((x*.966-y*.259)/28.3,(y*.966+x*.259)/14.45)).toFixed(1);
    pause(false);update();
  }
  for (const panel of [svg,curves]) {
  let drag;
  panel.addEventListener('pointerdown',e=>{
    if(!e.isPrimary || e.button!==0) return;
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,dragging:false};
    panel.setPointerCapture(e.pointerId);
  });
  panel.addEventListener('pointermove',e=>{
    if(!drag || drag.id!==e.pointerId) return;
    if(!drag.dragging){
      const dx=Math.abs(e.clientX-drag.x),dy=Math.abs(e.clientY-drag.y);
      if(Math.max(dx,dy)<7)return;
      if(e.pointerType!=='mouse' && dy>=dx){drag=null;return;}
      drag.dragging=true;
    }
    setFromPoint(e);
  });
  panel.addEventListener('pointerup',e=>{
    if(!drag || drag.id!==e.pointerId)return;
    if(drag.dragging || Math.abs(drag.y-e.clientY)<7){
      setFromPoint(e);
      el('neighborhoodstatus').textContent=input.getAttribute('aria-valuetext');
    }
    drag=null;
  });
  ['pointercancel','lostpointercapture'].forEach(t=>panel.addEventListener(t,()=>{drag=null;}));
  }
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
  if('IntersectionObserver' in window) new IntersectionObserver(entries=>{
    if(!entries[0].isIntersecting)pause();
  }).observe(svg);
  update();
  el('poster').hidden=true;
  el('controls').hidden=false;
})();
