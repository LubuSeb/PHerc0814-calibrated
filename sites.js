"use strict";
(() => {
const $=id=>document.getElementById(id);
const set=(id,v)=>{$(id).textContent=v;};
const records=JSON.parse($("dataset").textContent);
$("dataset").remove();
let data=records.entries, all=Object.keys(data).sort();
const primary=all.filter(n=>!n.includes("-"));
const screens=Array.from(document.querySelectorAll("canvas"));
const sign=v=>(v>0?"+":v<0?"−":"")+Math.abs(v).toFixed(3);
const pressed=(id,value)=>$(id).setAttribute("aria-pressed",String(value));
const label=k=>k==="04-alt1"?"04 · alternate":k;
const coords=([y,x])=>"r "+y+"  c "+x;
let mode="fitted",kind="raw",zoom=1,selected="01",fromOld=true;
let loaded=[],epoch=0,marker=null;
function delta(n){
  const q=data[n][mode];
  return q.fresh-q.archive;
}
function chart(){
  pressed("zero",mode==="zero");pressed("fitted",mode==="fitted");
  const stats=fromOld?records.summary:records.sensitivity;
  const q=stats.all[mode],sep=stats.separated[mode];
  set("wins",sep.wins+" of "+sep.n);
  set("means","Mean "+sep.fresh.toFixed(3)+"  ·  archive "+sep.cubic.toFixed(3));
  set("separate",q.wins+" of "+q.n+" across all published sites");
  for(const n of primary){
    const shift=delta(n),btn=$("bar"+n),c=btn.firstElementChild;
    const h=Math.max(1,Math.round(Math.abs(shift)*158));
    c.style.height=h+"px";c.style.top=(54-(shift>=0?h:0))+"px";
    c.classList.toggle("down",shift<0);
    const title="Site "+n+" · "+sign(shift)+(data[n].separate?" · in subset":"");
    btn.dataset.subset=data[n].separate?"yes":"no";
    btn.setAttribute("aria-label",title);btn.title=title;
  }
}
function draw(){
  if(loaded.length!==3)return;
  const sourceSize=384/zoom,start=(384-sourceSize)/2;
  for(let i=0;i<screens.length;i++){
    const canvas=screens[i],ctx=canvas.getContext("2d");
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(loaded[i],start,start,sourceSize,sourceSize,0,0,384,384);
    if(!marker)continue;
    const [x,y]=marker;
    const a=ctx.canvas.width/Math.max(1,canvas.clientWidth);
    for(const [color,w] of [["#162b2d",4],["#ffe15b",2]]){
      ctx.lineWidth=w*a;ctx.strokeStyle=color;ctx.beginPath();
      for(const [u,v] of [[0,1],[0,-1],[1,0],[-1,0]]){
        ctx.moveTo(x+4*a*u,y+4*a*v);ctx.lineTo(x+14*a*u,y+14*a*v);
      }
      ctx.stroke();
    }
  }
}
async function show(){
  const stamp=++epoch;
  loaded=[];marker=null;
  $("error").hidden=true;
  const q=data[selected],trial=q[mode];
  for(const c of screens)c.getContext("2d").clearRect(0,0,384,384);
  pressed("raw",kind==="raw");pressed("band",kind==="band");pressed("zoom",zoom===2);
  set("interpretation",kind==="raw"?
    "Center planes on a common 0–255 scale. Hover or tap to compare a position. The scores use fine texture in the full square.":
    "The scored frequencies, with each image scaled to equal contrast. The square boundaries come from the analysis windows. Scores still use the full square.");
  const group=selected.includes("-")?"Rounding check · excluded":q.separate?"In the 13-site subset":"Outside the 13-site subset";
  set("status",group+(zoom===2?" · 2×":""));
  set("aScore",sign(trial.archive));set("fScore",sign(trial.fresh));
  set("shift",mode==="fitted"?q.shift.join(", "):"0, 0");
  const gain=delta(selected);
  set("gain",sign(gain)+" vs archive");
  $("gain").classList.toggle("less",gain<0);
  $("site").value=selected;
  for(const n of primary)$("bar"+n).setAttribute("aria-current",String(n===selected));
  try{
    const next=await Promise.all([q.archive,q.scan,trial.may].map(async v=>{
      const image=new Image();
      image.src="data:image/png;base64,"+v[kind];
      await image.decode();
      if(image.width!==384||image.height!==384)throw Error("Invalid image size");
      return image;
    }));
    if(stamp!==epoch)return;
    loaded=next;draw();
  }catch(e){
    if(stamp!==epoch)return;
    set("error","Could not decode this image. Reopen the original file.");
    $("error").hidden=false;
  }
}
function handoff(){
  const q=data[selected],sid=records.segment,n=selected.slice(0,2);
  const a=fromOld?q.source:q.direct,b=fromOld?q.yx:q.direct;
  const code=fromOld?q.intensity:q.directCode;
  const grid=fromOld?"archive":"fresh",cost=fromOld?q.cost:q.directCost;
  const hash=sid+"/"+q.source.join(",");
  pressed("fromOld",fromOld);pressed("fromPaper",!fromOld);
  const inputs="Published u "+q.u+", v "+q.v+". ";
  const step=fromOld?"Starting from the original full-size pixel.":"Starting directly from the printed fractions.";
  const ambiguous=["01","02","06","15"].includes(n);
  const oldNote=n==="04"?" Published rounding permits either original column 675 or 674. The alternate is excluded from counts.":"";
  const tip=ambiguous?" A different fine pixel is possible within the published rounding.":"";
  set("notice",inputs+step+(fromOld?oldNote:tip)+(n==="19"?" The better image changes with the starting point under the perimeter fit.":""));
  set("address",(fromOld?"Original "+coords(a):"Printed fractions")+" → "+coords(b));
  set("ct","Fresh plane 54 reads "+code+" at this point. "+cost+" MiB of raw CT for the crop.");
  $("open").href="Chart-"+sid+".html#"+b.join(",");
  $("locator").href="Find-a-point.html#"+hash;
  $("locator").hidden=!fromOld;
  set("command","python find_point.py "+sid+" "+a.join(" ")+" --grid "+grid+" --cache cache --fetch --limit-mib "+cost+
      " --output site-"+selected+"-"+grid);
}
function pick(n,save=true){
  if(!all.includes(n))return;
  selected=n;show();handoff();
  if(save)saveLocation();
}
function saveLocation(){
  const fragment="#"+selected+(fromOld?"":"/direct")+(mode==="zero"?"/original":"")+(kind==="band"?"/detail":"");
  try{history.replaceState(null,"",fragment);}catch(e){ /* Static file. */ }
}
function anchor(which){
  fromOld=which;
  data=which?records.entries:records.direct;
  all=Object.keys(data).sort();
  $("site").replaceChildren();
  for(const n of all)$("site").add(new Option("Site "+label(n),n));
  if(!all.includes(selected))selected="04";
}
for(const n of primary){
  const button=document.createElement("button"),line=document.createElement("span"),text=document.createElement("b");
  button.type="button";button.id="bar"+n;text.textContent=n;
  button.append(line,text);button.addEventListener("click",()=>pick(n));
  $("chart").append(button);
}
for(const k of ["zero","fitted"])$(k).addEventListener("click",()=>{mode=k;chart();pick(selected);});
for(const k of ["raw","band"])$(k).addEventListener("click",()=>{kind=k;pick(selected);});
$("zoom").addEventListener("click",()=>{zoom=3-zoom;show();});
$("site").addEventListener("change",()=>pick($("site").value));
for(const [id,d] of [["next",1],["prev",-1]])$(id).addEventListener("click",()=>{
  pick(all[(all.indexOf(selected)+d+all.length)%all.length]);
});
$("loss").addEventListener("click",()=>{
  const seq=primary.filter(n=>delta(n)<0);
  pick(seq[(seq.indexOf(selected)+1)%seq.length]);
});
for(const id of ["fromOld","fromPaper"])$(id).addEventListener("click",()=>{
  anchor(id==="fromOld");chart();pick(selected);
});
for(const canvas of screens){
  function mark(event){
    const box=canvas.getBoundingClientRect();
    marker=[384*(event.clientX-box.left)/box.width,384*(event.clientY-box.top)/box.height];
    draw();
  }
  canvas.addEventListener("pointermove",mark);
  canvas.addEventListener("pointerdown",mark);
  canvas.addEventListener("pointerleave",e=>{if(e.pointerType!=="touch"){marker=null;draw();}});
}
window.addEventListener("resize",draw);
function start(){
  const match=/^#(\d{2}(?:-alt1)?)(\/direct)?(\/original)?(\/detail)?$/.exec(location.hash||"#01");
  if(match){
    anchor(!match[2]);
    mode=match[3]?"zero":"fitted";
    kind=match[4]?"band":"raw";
    if(all.includes(match[1])){chart();pick(match[1]);return;}
  }
  mode="fitted";kind="raw";zoom=1;
  anchor(true);chart();pick("01",false);
  $("error").hidden=false;
  set("error","Unknown site link. Showing the first site. Select a numbered bar or choose a site.");
}
window.addEventListener("hashchange",start);
start();
})();
