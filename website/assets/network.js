/* A deterministic schematic. Coordinates and edges are illustrative. */
(function () {
  'use strict';
  function scene(tilt, twist, line, dot) {
    let seed=33;
    function rand(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296;}
    const a=tilt, cos=Math.cos, sin=Math.sin, groups=[], colors=['#5846b7','#6146dd','#4b5de2','#366aec','#177dda','#009eae','#007f88'];
    for (let i=0;i<7;i++){
      const points=[], r=[174,154,121,94,115,156,175][i];
      const b=(i-3)*82;
      for(let j=0;j<200;j++){
        const u=(j%40)*Math.PI/20+twist+i*.13;
        const v=(.34+.157*Math.floor(j/40))*(1+.065*sin(3*u+2*i*.7));
        const y=r*cos(u)*v, z=r*sin(u)*v;
        const x=b+sin(u*2+1.3*i)*v*14+z*.06;
        const X=x*cos(a)+z*sin(a),Z=-x*sin(a)+z*cos(a);
        const Y=y+34*sin((i-3)*.96)+Z*.18;
        const adj=1+Z/1800;
        points.push({x:380+(X*.947+Y*.32)*adj*.95,y:246+(Y*.947-X*.32)*adj*.915,z:Z,c:colors[i],
          r:(.72+Math.pow(rand(),4)*2.65)*(1+Z/670),hi:j===90||j===95||j===143});
      }
      groups.push(points);
    }
    for(let i=0;i<7;i++){
      const points=groups[i],next=groups[i+1];
      for(let j=0;j<points.length;j++){
        const p=points[j],front=(p.z+300)/600;
        line(p,points[Math.floor(j/40)*40+(j+1)%40],p.c,.62,.19+.37*front);
        if(j>=40)line(p,points[j-40],p.c,.45,.18+.12*front);
        if(!next)continue;
        for(let h=0;h<4;h++){
          const near=(j+Number(h!==0)*Math.round((rand()-.5)*(h===1?8:47))+200)%200;
          const k=h===3?Math.floor(rand()*200):near;
          line(p,next[k],p.c,h===0?.74:.42,(h===0?.19:h===1?.11:.055)*(1+.5*front));
        }
      }
    }
    for(let i=0;i<7;i++){
      for(const p of groups[i]){
        const op=Math.min(1,.7+p.z/720);
        if(p.r>2.6)dot(p,p.r*1.83,p.c,.12);
        dot(p,p.r,p.c,op);
      }
    }
    // An example set of highlighted connections, unrelated to the data below.
    const ids=[[149,189],[142,103,110],[93,134],[93],[125,126,168],[120,163,165,78],[116,119,160,161]];
    for(let i=0;i<7;i++)for(const j of ids[i]){
      if(i>0)for(const k of ids[i-1])line(groups[i][j],groups[i-1][k],'#ef631c',1.55,.88);
    }
    for(let i=0;i<7;i++)for(const j of ids[i]){
      const p=groups[i][j];dot(p,10,'#ff8946',.18);dot(p,5.2,'#fff',1);dot(p,4.1,'#ef601b',1);
    }
  }
  if(typeof module!=='undefined'){module.exports=scene;return;}
  const el=document.getElementById('neuron');if(!el)return;
  const c=el.getContext('2d');if(!c)return;
  const draw=()=>{
    c.clearRect(0,0,760,520);
    scene(angle,twist,(p,q,col,s,a)=>{
      c.globalAlpha=a;c.strokeStyle=col;c.lineWidth=s;c.beginPath();c.moveTo(p.x,p.y);c.lineTo(q.x,q.y);c.stroke();
    },(p,r,col,a)=>{c.globalAlpha=a;c.fillStyle=col;c.beginPath();c.arc(p.x,p.y,r,0,Math.PI*2);c.fill()});
  };
  let angle=.47,twist=0,last=null,pending=false;
  function update(dx,dy){
    angle=Math.min(1.38,Math.max(-1.38,angle+dx*.006));twist+=dy*.009;
    if(!pending){pending=true;requestAnimationFrame(()=>{draw();pending=false})}
  }
  c.scale(2,2);draw();el.hidden=false;
  document.getElementById('poster').hidden=true;
  document.getElementById('rotation').hidden=false;
  el.addEventListener('pointerdown',e=>{el.setPointerCapture(e.pointerId);last=e;});
  el.addEventListener('pointermove',e=>{
    if(last && last.pointerId===e.pointerId){update(e.clientX-last.clientX,e.clientY-last.clientY);last=e;}
  });
  el.addEventListener('lostpointercapture',()=>{last=null;});
  el.addEventListener('keydown',e=>{
    const d={ArrowLeft:[-24,0],ArrowRight:[24,0],ArrowDown:[0,24],ArrowUp:[0,-24]}[e.key];
    if(d){e.preventDefault();update(...d);}
    if(e.key==='Home'){e.preventDefault();reset();}
  });
  function reset(){angle=.47;twist=0;update(0,0)}
  document.querySelector('#rotate').addEventListener('click',()=>update(angle>1?-210:50,32));
  document.querySelector('#restore').addEventListener('click',reset);
})();
