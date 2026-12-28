"use strict";
const el = id => document.getElementById(id);
const fields = JSON.parse(el("data").textContent);
const side = 128, area = side*side, layers = 109;
const topAt = (x,y) => y*side+x;
const at = (x,y,z) => z*area+topAt(x,y);
const clamp = (n,high) => Math.min(high,Math.max(0,n));
const ready = raw => {
  const b = atob(raw), out = new Uint8Array(b.length);
  for (let i=0; i<b.length; i++) out[i]=b.charCodeAt(i);
  return out;
};
let d, i=0, x=64, y=64, z=54, chart=0;
function select(which) {
  i = which;
  d = fields[which];
  for (const key of ["archive","fresh","cubic","projected","near","gap","first","last"]) {
    if (typeof d[key] === "string") d[key]=ready(d[key]);
    if (d[key].length !== (["fresh","archive","cubic"].includes(key)?area*layers:area)) {
      throw new Error("Missing depth data");
    }
  }
  el("sid").textContent=d.segment;
  [...el("sites").children].forEach((b,k) => b.setAttribute("aria-pressed",k===which));
  x=64; y=64; z=d.plane;
  draw();
}
function warning(q,plane) {
  return d.projected[q] && (!d.first[q] || plane+1<d.first[q] || plane+1>d.last[q]);
}
const tile = document.createElement("canvas");
function image(id,old,cut) {
  const canvas = el(id), h = cut?layers:side;
  const panel=old?d[el("display").value]:d.fresh;
  const valid=old?d.near:d.projected;
  const show=el("warn").checked, boost=el("boost").checked;
  tile.width=side; tile.height=h;
  const ctx=tile.getContext("2d"), px=ctx.createImageData(side,h), a=px.data;
  let count=0;
  for(let r=0;r<h;r++) {
    const row=cut?y:r, plane=cut?r:z;
    for(let col=0;col<side;col++) {
      const q=topAt(col,row), j=4*(r*side+col);
      if(!valid[q]) {
        const c = (r+col)%8<3?64:32;
        a[j]=a[j+1]=a[j+2]=c;
      } else {
        const b=panel[plane*area+q], v=boost?clamp((b-35)*1.5,255):b;
        const problem=!old && warning(q,plane);
        if(problem) count++;
        if(show&&problem) {
          a[j]=.53*v+120; a[j+1]=.42*v+36; a[j+2]=.44*v+15;
        } else a[j]=a[j+1]=a[j+2]=v;
      }
      a[j+3]=255;
    }
  }
  ctx.putImageData(px,0,0);
  const c=canvas.getContext("2d"), scale=6;
  canvas.width=side*scale; canvas.height=h*scale;
  c.imageSmoothingEnabled=false;
  c.drawImage(tile,0,0,canvas.width,canvas.height);
  const rx=(x+.5)*scale, ry=((cut?z:y)+.5)*scale;
  const mark=(color,size) => {
    c.strokeStyle=color; c.lineWidth=size; c.beginPath();
    for (const [u,v] of [[1,0],[-1,0],[0,1],[0,-1]]) {
      c.moveTo(rx+u*9,ry+v*9); c.lineTo(rx+u*35,ry+v*35);
    }
    c.stroke();
  };
  mark("#101f22",7);mark("#ffda65",3.5);
  return count;
}
function profile() {
  const canvas=el("series");
  const w=Math.max(200,canvas.clientWidth), h=Math.max(98,canvas.clientHeight);
  const scale=Math.max(1.5,window.devicePixelRatio || 1);
  canvas.width=Math.round(w*scale); canvas.height=Math.round(h*scale);
  const c=canvas.getContext("2d");
  c.setTransform(canvas.width/w,0,0,canvas.height/h,0,0);
  const left=28, top=10, height=h-33, size=w-left-13;
  chart={left, size};
  const u=t=>left+size*t/108, v=b=>top+height-b*height/255;
  c.font='11px "Cascadia Mono",Consolas,monospace';
  c.fillStyle="#dbe8df";c.fillRect(u(22.5),top,u(84.5)-u(22.5),height);
  const q=topAt(x,y);
  c.fillStyle="#f1c6b5";
  for(let t=0;t<=108;t++) if(warning(q,t)) {
    c.fillRect(Math.max(u(0),u(t-.5)),top,((t===0||t===108) ? .5 : 1)*size/108+.3,height);
  }
  c.textAlign="right";
  for(const a of [0,128,255]) {
    c.fillStyle="#acbdb4";c.fillRect(left,v(a),size,.7);
    c.fillStyle="#475c5a";c.fillText(String(a),left-5,v(a)+3.5);
  }
  c.textAlign="center";
  for(const t of [0,23,54,84,108]) c.fillText(String(t),u(t),h-5);
  const stroke=(seq,color)=>{
    c.strokeStyle=color;c.lineWidth=1.65;c.lineJoin="round";
    c.beginPath();
    for(let t=0;t<=108;t++) c.lineTo(u(t),v(seq[t*area+q]));
    c.stroke(); c.fillStyle=color;
    c.beginPath();c.arc(u(z),v(seq[z*area+q]),3.4,0,2*Math.PI);c.fill();
  };
  c.save();
  c.strokeStyle="#594728";c.lineWidth=1;c.setLineDash([3,3]);
  c.beginPath();c.moveTo(u(z),top);c.lineTo(u(z),top+height);c.stroke();c.restore();
  if(d.near[q]) stroke(d[el("display").value],"#ad3e20");
  if(d.projected[q]) stroke(d.fresh,"#043f3d");
}

function target() {
  const q=topAt(x,y);
  if(!d.projected[q]) return null;
  if(!d.first[q]) return 54;
  const lo=d.first[q]-1, hi=d.last[q]-1;
  if(lo===0 && hi===108) return null;
  if(lo>0 && (hi===108 || 54-lo<=hi-54)) return lo-1;
  return hi+1;
}
const fmt = n => n.toLocaleString("en-US");
function draw() {
  const t=(id,s)=>{el(id).textContent=s;};
  const q=topAt(x,y), p=at(x,y,z), nearest=el("display").value==="archive";
  const valid=d.projected[q], alert=warning(q,z);
  const a=d.first[q]-1, b=d.last[q]-1, jump=target();
  t("plane",z);
  t("offset",(z>54?"+":"")+(2.399*(z-54)).toFixed(2)+" µm");
  el("z").value=z;
  el("z").setAttribute("aria-valuetext","Plane "+z+" of 0 through 108");
  el("prev").disabled=z===0;el("next").disabled=z===108;
  t("oldByte",d.near[q] ? (nearest?"CT ":"Est. ")+d[el("display").value][p] : "No signal");
  t("newByte",valid ? "CT "+d.fresh[p] : "No projection");
  t("xy","r "+(d.start[0]+y)+"  c "+(d.start[1]+x));
  t("oldxy","r "+d.y[y]+"  c "+d.x[x]);
  t("leftLabel",!d.near[q]?"Gap":nearest?"Original pixel":"Near CT "+d.archive[p]);
  const gap = !nearest && d.gap[q];
  el("gap").hidden=!gap;
  t("gap",gap?"Cubic interpolation touches a gap here. Zeros can darken the estimate. Select Nearest to see the original CT.":"");
  image("archive",true,false);
  const count=image("fresh",false,false);
  image("oldRow",true,true);image("newRow",false,true);
  profile();
  t("span",!valid?"Off mesh":a<0?"None":a+" – "+b);
  t("summary", !valid?"Outside the surface":alert?"Orientation warning at "+z:
    "Passes through plane "+z);
  t("detail", !valid?"No depth interval is defined here.":a<0?
    "No plane connects to the center without a warning.":jump===null?
    "All 109 planes pass at this point.":a<=23&&b>=84?
    "All model planes pass here. The first warning is at "+jump+".":
    "The warning reaches the model input at this point.");
  el("status").classList.toggle("warn",Boolean(alert||!valid));
  el("jump").disabled=jump===null;
  t("jump",jump===null?"First warning":"First warning · "+jump);
  t("warningText",count?fmt(count)+" "+(count===1?"point":"points")+" flagged on this plane"+
    (el("warn").checked?"":" (tint off)"):"No points flagged on this plane");
  el("warningKey").querySelector("i").style.opacity=count&&el("warn").checked?1:.18;
}
function go(k) {
  z=clamp(k,layers-1);
  draw();
}
for (const [j,field] of fields.entries()) {
  const b=document.createElement("button");
  b.textContent=field.name;
  b.addEventListener("click",()=>select(j));
  el("sites").appendChild(b);
}
for (const key of ["display","boost","warn"]) el(key).addEventListener("change",draw);
el("z").addEventListener("input",e=>go(Number(e.target.value)));
el("prev").addEventListener("click",()=>go(z-1));
el("next").addEventListener("click",()=>go(z+1));
el("center").addEventListener("click",()=>go(54));
el("reset").addEventListener("click",()=>select(i));
el("jump").addEventListener("click",()=>{
  const k=target();
  if(k!==null) go(k);
});
for (const id of ["fresh","archive","oldRow","newRow","series"]) {
  const c=el(id), cut=id.endsWith("Row"), trace=id==="series";
  const point=e=>{
    const box=c.getBoundingClientRect();
    const u=e.clientX-box.left, v=e.clientY-box.top;
    if(trace) go(Math.round(108*(u-chart.left)/chart.size));
    else {
      x=clamp(Math.floor(side*u/box.width),side-1);
      const n=cut?layers:side;
      const r=clamp(Math.floor(n*v/box.height),n-1);
      if(cut) z=r; else y=r;
      draw();
    }
  };
  c.addEventListener("pointerdown",e=>{
    if(!e.isPrimary || e.button!==0) return;
    c.setPointerCapture(e.pointerId);
    point(e);
  });
  c.addEventListener("pointermove",e=>{
    if(e.isPrimary && c.hasPointerCapture(e.pointerId)) point(e);
  });
  c.addEventListener("keydown",e=>{
    if(e.altKey||e.ctrlKey||e.metaKey) return;
    const dx=Number(e.key==="ArrowRight")-Number(e.key==="ArrowLeft");
    const dy=Number(e.key==="ArrowDown")-Number(e.key==="ArrowUp");
    if(!(dx||dy)) return;
    e.preventDefault();
    const step=e.shiftKey?8:1;
    if(trace) go(z+(dx||dy)*step);
    else {
      x=clamp(x+step*dx,side-1);
      if(cut) z=clamp(z+step*dy,layers-1);
      else y=clamp(y+step*dy,side-1);
      draw();
    }
  });
}
select(0);
window.addEventListener("resize",profile);
