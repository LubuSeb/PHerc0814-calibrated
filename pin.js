"use strict";
(() => {
/* SCANNER */
const $ = id=>document.getElementById(id);
const set = (id,value)=>{$(id).textContent=value;};
const entries = JSON.parse($("data").textContent);
$("data").remove();
const collection = new Map(entries.map(q=>[q.id,q]));
const SIGNAL=1, VALID=2, CONTEXT=4, BEND=8;
const VOLUME="20260309142202";
const ensure=(test,problem)=>{if(!test)throw Error(problem);};
const fmt=v=>v.toLocaleString("en-US");
const clamp=(v,n)=>Math.max(0,Math.min(v,n-1));
const bytes = s => Uint8Array.from(atob(s),x=>x.charCodeAt(0));
const overview = document.createElement("canvas");
let data, picture, mesh, august, mayMesh, cost, r, c, side=193, epoch=0, revision=0, pending=false, authoring=false;
function error(message) {
  $("error").hidden=!message;
  set("error",message);
}
function available(d,y,x) {
  return Number.isInteger(y)&&Number.isInteger(x)&&y>=0&&y<d.h&&x>=0&&x<d.w;
}
function gray(v) {
  return $("contrast").checked ? Math.round(255*Math.pow(v/255,.64)) : v;
}
function makeOverview() {
  const {w,h}=data;
  const shrink=Math.min(1,1800/w,1280/h);
  overview.width=Math.round(w*shrink);
  overview.height=Math.round(h*shrink);
  const buffer=document.createElement("canvas");
  buffer.width=w;buffer.height=h;
  const ctx=buffer.getContext("2d");
  const frame=ctx.createImageData(w,h), target=frame.data;
  const lut=Uint8Array.from({length:256},(_,i)=>gray(i));
  for(let i=0;i<target.length;i+=4) {
    const v=lut[picture[i]],live=picture[i+2]&SIGNAL;
    target[i]=live?v:17;target[i+1]=live?v:32;target[i+2]=live?v:34;target[i+3]=255;
  }
  ctx.putImageData(frame,0,0);
  const q=overview.getContext("2d");
  q.imageSmoothingQuality="high";
  q.drawImage(buffer,0,0,overview.width,overview.height);
  buffer.width=buffer.height=0;
}
function reticle(canvas,x,y,extent) {
  const ctx=canvas.getContext("2d");
  const k=canvas.width/Math.max(10,canvas.clientWidth);
  function stroke(col,weight) {
    ctx.strokeStyle=col; ctx.lineWidth=weight*k;
    ctx.beginPath();
    for (const [a,b] of [[1,0],[-1,0],[0,1],[0,-1]]) {
      ctx.moveTo(x+a*4*k,y+b*4*k);ctx.lineTo(x+a*15*k,y+b*15*k);
    }
    ctx.stroke();
  }
  if(extent) {
    const [w,h]=extent;
    ctx.lineWidth=1.5*k; ctx.strokeStyle="#ffe483";
    ctx.strokeRect(x-w/2,y-h/2,w,h);
  }
  stroke("#152527",4);stroke("#ffde6e",2);
}
function drawMap() {
  const cv=$("overview"),w=cv.width=overview.width,h=cv.height=overview.height;
  cv.getContext("2d").drawImage(overview,0,0);
  reticle(cv,(c+.5)*w/data.w,(r+.5)*h/data.h,[side*w/data.w,side*h/data.h]);
}
function drawDetail(id,channel) {
  const cv=$(id), ctx=cv.getContext("2d");
  const tile=document.createElement("canvas");
  tile.width=tile.height=side;
  const pane=tile.getContext("2d"), record=pane.createImageData(side,side), pix=record.data;
  const center=(side-1)/2;
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const u=r+y-center,v=c+x-center,m=4*(u*data.w+v),p=4*(y*side+x);
    const valid=available(data,u,v) && (picture[m+2]&(channel?VALID:SIGNAL));
    const b=valid?gray(picture[m+channel]):((u+v)%10<4?47:26);
    pix[p]=b;pix[p+1]=pix[p+2]=valid?b:b+11;pix[p+3]=255;
  }
  pane.putImageData(record,0,0);
  const full=side*Math.ceil(690/side);
  cv.width=cv.height=full;
  ctx.imageSmoothingEnabled=false;
  ctx.drawImage(tile,0,0,full,full);
  reticle(cv,full/2,full/2,null);
}
function interpolate(grid,rows,cols,u,v){
  if(!grid||!(u>=0&&v>=0&&u<rows-1&&v<cols-1))return null;
  const i=Math.floor(u),j=Math.floor(v),a=u-i,b=v-j;
  const sample=(row,col)=>grid.subarray(3*(row*cols+col),3*(row*cols+col)+3);
  const p=sample(i,j),q=sample(i,j+1),s=sample(i+1,j),t=sample(i+1,j+1);
  if(![p,q,s,t].every(uvw=>uvw.length===3&&uvw.every(n=>Number.isFinite(n)&&n>=0)))return null;
  const xyz=[0,1,2].map(k=>(1-a)*((1-b)*p[k]+b*q[k])+a*((1-b)*s[k]+b*t[k]));
  const gap=Math.min(a*b,(1-a)*(1-b))*Math.hypot(...[0,1,2].map(k=>p[k]+t[k]-q[k]-s[k]));
  return {xyz,gap};
}
function position(){
  const point=interpolate(mesh,data.rows,data.cols,(r+.5)/20,(c+.5)/20);
  ensure(point,"The archive and mesh do not agree at this point.");
  return point;
}
function scannerLinks(xyz){
  const u=(r+.5)/20,v=(c+.5)/20;
  const aug=xyz&&interpolate(august,data.rows,data.cols,u,v);
  // May has its own mesh dimensions. Transfer the normalized knot center
  // only. A local translation from a separate test cannot be assumed here.
  const may=xyz&&data.may&&interpolate(mayMesh,data.may.rows,data.may.cols,
      (u+.5)*data.may.rows/data.rows-.5,(v+.5)*data.may.cols/data.cols-.5);
  updateScanner("march",xyz,"March 2026");
  updateScanner("august",aug?.xyz,"August 2025 · T2 mesh");
  updateScanner("may",may?.xyz,"May 2026 · estimated");
  $("scans").hidden=!xyz;
  set("noMay",!xyz||!$("ct-may").hidden?"":data.may?
      "No complete May cell in range here.":"No May mesh included for this surface.");
}
async function vertexData(block){
  if(!block)return null;
  const buf=bytes(block.data);
  ensure(buf.length===block.rows*block.cols*12,"Wrong XYZ dimensions.");
  if(globalThis.crypto?.subtle){
    const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",buf));
    ensure([...hash].map(n=>n.toString(16).padStart(2,"0")).join("")===block.sha256,
           "The scanner coordinates failed the geometry check.");
  }
  return new Float32Array(buf.buffer);
}
function costAt(y,x){
  const half=t=>2*Math.floor((t-64)/128)+Number((t-64)%128!==0);
  return cost[half(y)*data.costs.columns+half(x)];
}
function formURL(){
  const url="#"+data.id+"/"+r+","+c;
  if(location.hash!==url) {
    try{history.replaceState(null,"",url);}catch(e){ /* Old local browser. */ }
  }
}
function current(){
  return data&&!pending&&!$("work").hidden&&$("row").valueAsNumber===r&&$("col").valueAsNumber===c;
}
function editing(){
  ++revision;
  pending=true;
  scannerLinks(null);
  error("");
  $("destination").parentElement.dataset.level="limited";
  set("destination","Waiting for Locate");
  set("status","Press Locate to apply the new coordinates. The images still show r "+r+" c "+c+".");
  for(const key of ["cells","nextFile","budget","method","snippet","notice","xyz","support","saved"])set(key,"");
  $("copyBox").hidden=true;
  $("copy").disabled=true;
  $("bookmark").disabled=true;
  $("open").removeAttribute("href");
  $("open").setAttribute("aria-disabled","true");
}
function redraw(){
  if(!data||$("work").hidden)return;
  drawMap();drawDetail("archive",0);drawDetail("fresh",1);
}
function draw(sync=true) {
  if(!data||$("work").hidden)return;
  const k=4*(r*data.w+c),flags=picture[k+2];
  const live=!!(flags&SIGNAL),ok=!!(flags&VALID),strict=!!(flags&CONTEXT);
  const y=data.nearest[0][r],x=data.nearest[1][c];
  pending=false;++revision;
  $("row").value=r;$("col").value=c;
  set("originalCode",live?picture[k]:"Gap");
  set("newCode",ok?picture[k+1]:"—");
  const level=!ok?"empty":(!live||!strict)?"limited":"full";
  $("destination").parentElement.dataset.level=level;
  set("destination",ok?"r "+y+"   c "+x:"Off surface");
  set("status",!ok?"No complete mesh cell here.":(!live?"Archive gap. ":"")+
      (strict?"Complete local context.":flags&BEND?"Bend warning. Review the geometry.":"Limited context. Check the mask.")+
      (strict?"":" To inspect the fresh score, clear “Complete context only” on the full chart."));
  const [yr,xr]=data.edges;
  set("cells",!ok?"Choose a point on the visible surface.":"Rows "+yr[r]+"–"+(yr[r+1]-1)+
      ", columns "+xr[c]+"–"+(xr[c+1]-1)+" all map to this archive pixel.");
  const chart="Chart-"+data.id+".html";
  $("open").setAttribute("aria-disabled",String(!ok));
  if(ok)$("open").href=chart+"#"+y+","+x;
  else $("open").removeAttribute("href");
  set("nextFile",ok?"Keep "+chart+" beside this file.":"");
  $("copyBox").hidden=!ok;
  $("copy").disabled=!ok;
  set("copy","Copy");
  if(ok) {
    const limit=costAt(y,x);
    ensure(limit&&limit%2===0,"Missing download estimate.");
    set("budget",limit+" MiB raw CT");
    const point=live?r+" "+c:y+" "+x;
    const mode=live?"archive":"fresh";
    const dir="pin-"+data.id+"-"+r+"-"+c;
    set("method",live?"Start from this mark on the archived TIFF.":"Sample fresh CT at the missing archive position.");
    set("snippet","python find_point.py "+data.id+" "+point+" --grid "+mode+" --limit-mib "+limit+
      " --cache cache --fetch --output "+dir);
    set("notice","Run from the kit. Open compare.html in the new folder.");
  }else{
    set("budget","");set("snippet","");set("method","No crop available here.");set("notice","");
  }
  $("bookmark").disabled=!live||authoring||!globalThis.crypto?.subtle;
  set("saved","");
  $("support").classList.remove("caution");
  if(live){
    const {xyz,gap}=position();
    scannerLinks(xyz);
    set("xyz","XYZ  "+xyz.map(t=>t.toFixed(2)).join("  ·  "));
    $("support").classList.toggle("caution",gap>=2.49);
    set("support",(gap>=2.49?"The local triangle differs. A link may be missing. ":"")+
        "Full-resolution voxels. Keep this archive address and check any automatic link.");
    if(!globalThis.crypto?.subtle)set("saved","Use the command above to save the same bookmark.");
  }else{
    scannerLinks(null);
    set("xyz","No archive bookmark here.");
    set("support",ok?"The command saves the fresh point instead.":"");
  }
  redraw();
  if(sync)formURL();
}
async function savePoint(){
  if(!current()||authoring||$("bookmark").disabled||!(picture[4*(r*data.w+c)+2]&SIGNAL))return;
  const version=revision;
  const [y,x,sid,url]=[r,c,data.id,data.source];
  const {xyz}=position();
  authoring=true;
  $("bookmark").disabled=true;
  try {
    // Standard URL namespace and name-based UUID, same as the Python exporter.
    const ns=[0x6b,0xa7,0xb8,0x11,0x9d,0xad,0x11,0xd1,0x80,0xb4,0x00,0xc0,0x4f,0xd4,0x30,0xc8];
    const label=url+"#review-v1/archive/"+y+"/"+x;
    const raw=new Uint8Array([...ns,...new TextEncoder().encode(label)]);
    const id=new Uint8Array(await crypto.subtle.digest("SHA-1",raw)).slice(0,16);
    if(!current()||version!==revision)return;
    id[6]=(id[6]&15)|80;id[8]=(id[8]&63)|128;
    const uuid=[...id].map((v,i)=>([4,6,8,10].includes(i)?"-":"")+v.toString(16).padStart(2,"0")).join("");
    const name="PHerc0814 "+sid+" archive r"+y+" c"+x;
    const record={uuid,name,coordinates:{volume_uuid:VOLUME,scale_factor:1},
      tags:{volume_uuid:VOLUME,segment:sid,grid:"archive",row:String(y),column:String(x),
            use:"review",units:"full resolution XYZ voxels"},
      color:[1,.63,.1],points:{"1":{p:xyz}}};
    const out={vc_pointcollections_json_version:"1",collections:{"1":record}};
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)+"\n"],{type:"application/json"}));
    link.download="PHerc0814-"+sid+"-r"+y+"-c"+x+".json";
    document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(link.href),60000);
    set("saved","Requested "+link.download);
  }catch(e){if(version===revision)set("saved","The browser could not save the file. Use the command above.");}
  finally {
    authoring=false;
    $("bookmark").disabled=!current()||!(picture[4*(r*data.w+c)+2]&SIGNAL);
  }
}
function select(y,x) {
  if(!available(data,y,x)){
    error("Use a row from 0 to "+(data.h-1)+" and a column from 0 to "+(data.w-1)+".");
    return;
  }
  r=y;c=x;error("");draw();
}
async function load(d,mark){
  const k=++epoch;
  ++revision;
  error("");
  $("surface").value=d.id;
  $("work").hidden=true;
  if(data)scannerLinks(null);
  $("loading").hidden=false;
  try {
    const img=new Image();
    img.src="data:image/png;base64,"+d.png;
    await img.decode();
    if(k!==epoch)return;
    ensure(img.width===d.w&&img.height===d.h,"Unexpected raster dimensions.");
    const tmp=document.createElement("canvas");
    tmp.width=d.w;tmp.height=d.h;
    const ctx=tmp.getContext("2d",{willReadFrequently:true});
    ctx.drawImage(img,0,0);
    const pixels=ctx.getImageData(0,0,d.w,d.h).data;
    tmp.width=tmp.height=0;
    for(const [y,x,a,b,m] of d.checks) {
      const t=4*(y*d.w+x);
      ensure(pixels[t]===a&&pixels[t+1]===b&&pixels[t+2]===m,"Image data failed the point check.");
    }
    if(globalThis.crypto?.subtle){
      const triplets=new Uint8Array(d.w*d.h*3);
      for(let i=0,j=0;i<pixels.length;i+=4){
        triplets[j++]=pixels[i];triplets[j++]=pixels[i+1];triplets[j++]=pixels[i+2];
      }
      const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",triplets));
      if(k!==epoch)return;
      ensure([...digest].map(n=>n.toString(16).padStart(2,"0")).join("")===d.pixels,
             "The browser changed the decoded pixel values.");
    }
    ensure(d.august?.rows===d.rows&&d.august?.cols===d.cols,"Wrong August grid.");
    const [grid,aug,may]=await Promise.all([
      vertexData({data:d.mesh,rows:d.rows,cols:d.cols,sha256:d.meshHash}),
      vertexData(d.august),vertexData(d.may)
    ]);
    if(k!==epoch)return;
    august=aug;mayMesh=may;
    ensure(grid.length===d.rows*d.cols*3&&d.h===20*d.rows&&d.w===20*d.cols,"Mismatched geometry.");
    data=d;mesh=grid;picture=pixels;cost=bytes(d.costs.data);
    $("row").max=d.h-1;$("col").max=d.w-1;
    set("dimensions",fmt(d.h)+" rows × "+fmt(d.w)+" columns");
    $("origin").href=d.source;set("origin",d.source.split("/").pop());
    set("srcHash",d.sourceHash);set("regHash",d.registration);set("pixHash",d.pixels);
    [r,c]=mark&&available(d,...mark)?mark:d.picks.example;
    const invalid=mark&&!available(d,...mark);
    $("work").hidden=false;makeOverview();draw(!invalid);
    if(invalid){
      $("row").value=mark[0];$("col").value=mark[1];
      editing();
      error("The link points outside this grid. Select a valid address to continue.");
    }
  }catch(e){
    if(k!==epoch)return;
    $("work").hidden=true;
    error("Could not display this surface. "+e.message);
  }finally{if(k===epoch)$("loading").hidden=true;}
}
function openHash(){
  ++epoch;
  const m=/^#(\d{14})\/(\d{1,5}),(\d{1,5})$/.exec(location.hash);
  if(m&&collection.has(m[1]))load(collection.get(m[1]),[Number(m[2]),Number(m[3])]);
  else if(!location.hash)load(collection.get("20260225160055")||entries[0]);
  else {
    $("work").hidden=true;$("loading").hidden=true;
    if(data)scannerLinks(null);
    error("Unknown surface or location. Select a surface or open this file without a fragment.");
    $("surface").selectedIndex=-1;
  }
}
for(const d of entries) {
  $("surface").add(new Option(d.id,d.id));
}
$("surface").addEventListener("change",()=>load(collection.get($("surface").value)));
for(const key of ["row","col"])$(key).addEventListener("input",editing);
$("open").addEventListener("click",event=>{if(!current())event.preventDefault();});
$("address").addEventListener("submit",e=>{
  e.preventDefault();select($("row").valueAsNumber,$("col").valueAsNumber);
});
for(const k of ["example","gap","limited"]) $(k).addEventListener("click",()=>select(...data.picks[k]));
$("contrast").addEventListener("change",()=>{makeOverview();redraw();});
for(const btn of $("span").children)btn.addEventListener("click",()=>{
  side=Number(btn.dataset.side);
  for(const other of $("span").children)other.setAttribute("aria-pressed",String(other===btn));
  redraw();
});
for(const id of ["overview","archive","fresh"]){
  const cv=$(id);
  cv.addEventListener("click",event=>{
    const box=cv.getBoundingClientRect();
    const u=(event.clientY-box.top)/box.height, v=(event.clientX-box.left)/box.width;
    if(id==="overview")select(clamp(Math.floor(u*data.h),data.h),clamp(Math.floor(v*data.w),data.w));
    else select(r+Math.floor(u*side)-Math.floor(side/2),c+Math.floor(v*side)-Math.floor(side/2));
  });
  cv.addEventListener("keydown",event=>{
    const d={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[event.key];
    if(d){
      event.preventDefault();
      select(clamp(r+d[0],data.h),clamp(c+d[1],data.w));
    }
  });
}
$("bookmark").addEventListener("click",savePoint);
$("copy").addEventListener("click",async()=>{
  if(!current()||$("copy").disabled)return;
  const text=$("snippet").textContent,version=revision;
  try {
    await navigator.clipboard.writeText(text);
    if(version===revision&&current()&&$("snippet").textContent===text)set("copy","Copied");
  }catch(e) {
    if(version!==revision||!current())return;
    const range=document.createRange(),selection=getSelection();
    range.selectNodeContents($("snippet"));selection.removeAllRanges();selection.addRange(range);
    set("notice","Copy the highlighted command with Ctrl+C or ⌘C.");
  }
});
window.addEventListener("hashchange",openHash);
window.addEventListener("resize",redraw);
openHash();
})();
