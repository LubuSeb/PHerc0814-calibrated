"use strict";
(() => {
 const el = id => document.getElementById(id);
 const data = JSON.parse(el("data").textContent);
 const figures = [...document.querySelectorAll("canvas")];
 const areas = [];
 const signed = n => (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n).toFixed(n!==0 && Math.abs(n)<.0005 ? 4 : 3);
 const exact = n => String(n).replace("-","−");
 const placed = n => (n+.2)/.6*100;
 let index = 0, mode = "fitted", kind = "raw", zoom = false, token = 0, current = [];
 function label(d) { return d.name.split("-h").join("  /  "); }
 function compact(d) { return d.name.slice(-7).replace("-h"," · "); }
 function press(node,b) { node.setAttribute("aria-pressed",String(b)); }
 function choose() {
  const name = location.hash.slice(1);
  const position = data.findIndex(row => row.name===name);
  if (position!==-1) index=position;
  el("area").selectedIndex=index;
 }
 function navigate(i,assist=false) {
  index=(i+data.length)%data.length;
  el("area").selectedIndex=index;
  if (location.hash.slice(1)!==data[index].name) location.hash=data[index].name;
  if (assist && window.innerWidth<=1040) {
   el("area").focus({preventScroll:true});
   el("inspect").scrollIntoView({block:"start"});
  }
  refresh();
 }
 function chart() {
  let wins=0,positive=0,both=0,aTotal=0,fTotal=0;
  data.forEach((item,i) => {
   const {fresh:f,cubic:a}=item.scores[mode];
   aTotal+=a; fTotal+=f;
   wins+=Number(f>a); positive+=Number(f>0); both+=Number(f>0 && f>a);
   const p=placed(a),q=placed(f);
   const node=areas[i];
   press(node,i===index);
   node.classList.toggle("loss",f<a);
   const name=label(item)+", archive "+signed(a)+", fresh "+signed(f)+", difference "+signed(f-a);
   node.setAttribute("aria-label",name);
   node.title=name;
   const line=node.children[1];
   const [stem,aPoint,fPoint]=line.children;
   stem.style.left=Math.min(p,q)+"%";
   stem.style.width=Math.abs(p-q)+"%";
   aPoint.style.left=p+"%";
   fPoint.style.left=q+"%";
   node.children[2].textContent=signed(f-a);
  });
  const n=data.length;
  el("overall").innerHTML="<strong>"+wins+" of "+n+" areas</strong> favor the fresh render. In "+both+", it also has a positive match.";
  el("means").textContent="Mean   "+(aTotal/n).toFixed(3)+" archive  /  "+(fTotal/n).toFixed(3)+" fresh";
  el("count").textContent="Fresh agreement is positive in "+positive+" areas. In "+both+", it is positive and beats the archive.";
 }
 function load(encoded) {
  return new Promise((ok,fail) => {
   const a=new Image();
   a.onload=()=>a.width===384 && a.height===384 ? ok(a) : fail();
   a.onerror=fail;
   a.src="data:image/png;base64,"+encoded;
  });
 }
 function draw(point=null) {
  if (current.length!==3) return;
  const start=zoom?96:0;
  const width=zoom?192:384;
  figures.forEach((canvas,i) => {
   const ctx=canvas.getContext("2d",{alpha:false});
   ctx.imageSmoothingEnabled=false;
   ctx.drawImage(current[i],start,start,width,width,0,0,384,384);
   ctx.fillStyle="rgba(13,20,20,.75)";
   const bar=100/2.399*384/width;
   ctx.fillRect(10,357,bar+14,16);
   ctx.fillStyle="white";
   ctx.fillRect(17,364,bar,3);
   if (point) {
    ctx.strokeStyle="#74fff3";ctx.lineWidth=1.5;
    const [x,y]=point;
    ctx.beginPath();
    for (const [dx,dy] of [[0,1],[0,-1],[-1,0],[1,0]]) {
     ctx.moveTo(x+4*dx,y+4*dy);ctx.lineTo(x+17*dx,y+17*dy);
    }
    ctx.stroke();
   }
  });
 }
 function refresh() {
  const id=++token;
  el("error").hidden=true;
  const d=data[index];
  const {fresh:f,cubic:a}=d.scores[mode];
  const shifts=mode==="fitted" ? d.shift : [0,0];
  const item=mode==="fitted"?"after border alignment":"at the original position";
  const delta=f-a;
  el("aScore").textContent=signed(a);
  el("fScore").textContent=signed(f);
  el("shift").textContent="("+shifts.map(exact).join(", ")+")";
  el("meaning").textContent=(delta>0?"The fresh render":"The enlarged archive")+" leads by "+Math.abs(delta).toFixed(3)+" here "+item+"."+
   (f<=0 && a<=0 ? " Both matches are negative." : f<=0 ? " The fresh match is negative." : "");
  el("explain").textContent=kind==="raw"
    ? "All three panels use the same 0–255 grayscale. Values are rounded for display. Scores use only the fine frequencies in the full 384 × 384 center."
    : "Only the scored frequencies are shown. Each view is normalized separately for visibility. The repeating fades come from the 64 × 64 analysis windows. They are not features in the papyrus.";
  el("scale").textContent= "White bars ≈ 100 µm · "+(zoom?"192":"384")+" px across";
  const c=zoom?224:128;
  el("origin").textContent="March origin ("+d.start.map(k=>k+c).join(", ")+") · row, col";
  for (const m of ["zero","fitted"]) press(el(m),m===mode);
  for (const v of ["raw","band"]) press(el(v),v===kind);
  press(el("zoom"),zoom);
  chart();
  current=[];
  el("photos").setAttribute("aria-busy","true");
  Promise.all(["cubic","fresh",mode].map(k=>load(d.images[k][kind])))
  .then(images=>{
    if (id!==token) return;
    current=images;draw();el("photos").setAttribute("aria-busy","false");
  }).catch(()=>{
    if (id!==token) return;
    el("error").hidden=false;
    el("error").textContent="Incomplete images for this field. Open the complete local HTML file.";
  });
 }
 for (const n of [-.2,0,.2,.4]) {
  const tick=document.createElement("i");
  tick.style.left=placed(n)+"%";
  tick.textContent=exact(n);
  el("ticks").append(tick);
 }
 data.forEach((row,i)=>{
  const option=document.createElement("option");
  option.textContent=label(row);
  option.value=row.name;
  el("area").append(option);
  const button=document.createElement("button");
  button.type="button";button.className="row";
  button.innerHTML='<span></span><span class="line"><i class="stem"></i><i class="token hollow"></i><i class="token"></i></span><b></b>';
  button.children[0].textContent=compact(row);
  button.onclick=()=>navigate(i,true);
  areas.push(button);el("rows").append(button);
 });
 for (const canvas of figures) {
  canvas.addEventListener("pointermove",e=>{
   const rect=canvas.getBoundingClientRect();
   draw([(e.clientX-rect.left)*384/rect.width,(e.clientY-rect.top)*384/rect.height]);
  });
  canvas.addEventListener("pointerleave",()=>draw());
 }
 el("area").onchange=()=>navigate(el("area").selectedIndex);
 el("prev").onclick=()=>navigate(index-1);
 el("next").onclick=()=>navigate(index+1);
 for (const m of ["zero","fitted"]) el(m).onclick=()=>{mode=m;refresh();};
 for (const v of ["raw","band"]) el(v).onclick=()=>{kind=v;refresh();};
 el("zoom").onclick=()=>{zoom=!zoom;refresh();};
 window.addEventListener("hashchange",()=>{
  if (location.hash.slice(1)!==data[index].name) { choose();refresh(); }
 });
 choose();
 refresh();
})();
