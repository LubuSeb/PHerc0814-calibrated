"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const fields = JSON.parse($("data").textContent);
  const codes = ["archive","native","xy"], labels = ["grayOld","grayNew","grayXY"];
  const chooser=$("surface"), slider=$("position"), body=$("results");
  const canvases = codes.map($);
  const clip = (x,lo,hi) => Math.min(Math.max(x,lo),hi);
  const d3 = n => Number(n).toFixed(3);
  const d1 = n => Number(n).toFixed(1);
  let page=0, place=0, zoom=1, key=0, images=null, held=null, info=null;
  function failed(e) {
    $("failure").textContent="The local images could not be verified. " + (e.message || e);
    $("failure").hidden=false;
    $("loading").hidden=true;
  }
  window.addEventListener("unhandledrejection", e=>failed(e.reason));
  window.addEventListener("error", e=>failed(e.error||e.message));
  const rows=[];
  for(const [j,f] of fields.entries()){
    if(!/^[0-9]{14}$/.test(f.segment)) throw Error("Unexpected segment");
    chooser.add(new Option((j+1)+" / 6   ·   "+f.segment, String(j)));
    const tr=body.insertRow(); rows.push(tr);
    for(const text of [f.segment,f.start.join(", "),f.scan_z,d3(f.old),d3(f.native),
                         d3(f.between_old),d3(f.between_native)]) tr.insertCell().textContent=text;
  }
  function nearest(points,x,y) {
    let best=Infinity,index=0;
    for (let j=0;j<points.length;j++){
      const d=(points[j][0]-x)**2+(points[j][1]-y)**2;
      if(d<best){best=d;index=j;}
    }
    return index;
  }
  function colors(code){
    const stops=[[20,36,53],[48,89,109],[69,155,152],[239,181,104],[255,245,213]];
    const intensity=code*16/255,limits=[0,2,4,8,16];
    let j=0;
    while(intensity>limits[j+1])j++;
    const t=(intensity-limits[j])/(limits[j+1]-limits[j]);
    return stops[j].map((c,k)=>Math.round(c*(1-t)+stops[j+1][k]*t));
  }
  const lookup=Array.from({length:256},(_,c)=>colors(c));
  async function residual(i,f){
    const src=new Image();
    src.src=f.residuals[i];
    await src.decode();
    if(src.naturalWidth!==384 || src.naturalHeight!==384)throw Error("Wrong error geometry");
    const q=document.createElement("canvas");
    q.width=q.height=384;
    const c=q.getContext("2d",{willReadFrequently:true});
    c.drawImage(src,0,0);
    const p=c.getImageData(0,0,384,384);
    for(const [j,point] of f.marks[1].entries()){
      const [x,y]=point.map(Math.round);
      const e=p.data[(y*384+x)*4]*16/255;
      if(Math.abs(e-Math.min(16,f.errors[i][j]))>.0314)throw Error("Error scale does not match");
    }
    for(let n=0;n<p.data.length;n+=4) {
      const col=lookup[p.data[n]];
      p.data[n]=col[0]; p.data[n+1]=col[1]; p.data[n+2]=col[2];
    }
    c.putImageData(p,0,0);
    return q;
  }
  async function decode(i,f) {
    const im=new Image();
    im.src=f.frames[codes[i]];
    await im.decode();
    const s=i===2?224:384;
    if(im.naturalWidth!==s || im.naturalHeight!==s) throw Error("Invalid source dimensions");
    const result=[im];
    const v=document.createElement("canvas");
    v.width=v.height=s;
    const c=v.getContext("2d",{willReadFrequently:true});
    c.drawImage(im,0,0);
    const p=c.getImageData(0,0,s,s);
    const line=f.marks[i===2?0:1];
    if(line.length!==f.samples[i].length || line.length!==f.marks[0].length) throw Error("Missing CT values");
    for (const [j,point] of line.entries()){
      if(!point.every(x=>Number.isFinite(x) && x>=0 && x<=s-1)) throw Error("Trace outside image");
      const [x,y]=point.map(Math.round);
      const n=(y*s+x)*4;
      if(p.data[n]!==f.samples[i][j] || p.data[n+1]!==p.data[n] ||
         p.data[n+2]!==p.data[n] || p.data[n+3]!==255) throw Error("Displayed pixel mismatch");
    }
    for(let n=0;n<p.data.length;n+=4) {
      const t=clip((p.data[n]-25)*255/160,0,255);
      p.data[n]=p.data[n+1]=p.data[n+2]=t;
    }
    c.putImageData(p,0,0);
    result.push(v);
    if(i!==2)result.push(await residual(i,f));
    return result;
  }
  function geometry(i,line,width) {
    const side=i===2?224:384;
    const size=side/zoom;
    const [x,y]=line[place].map(v=>Math.round(clip(v+.5-size/2,0,side-size)));
    return {x,y,size,ratio:width/size};
  }
  function draw(i) {
    const canvas=canvases[i];
    const rect=canvas.getBoundingClientRect();
    const width=Math.max(1,Math.round(rect.width*Math.min(3,window.devicePixelRatio || 1)));
    if(canvas.width!==width || canvas.height!==width) canvas.width=canvas.height=width;
    const ctx=canvas.getContext("2d",{alpha:false});
    const line=info.marks[i===2?0:1];
    const view=held && held.index===i ? held.view : geometry(i,line,width);
    const ratio=width/view.size;
    canvas.currentView=view;
    ctx.imageSmoothingEnabled=zoom===1;
    ctx.imageSmoothingQuality="high";
    const error=$("errors").checked && i!==2;
    ctx.drawImage(images[i][error?2:+$("contrast").checked],view.x,view.y,view.size,view.size,0,0,width,width);
    $(labels[i]).textContent=error?info.errors[i][place].toFixed(2):info.samples[i][place];
    if(!$("line").checked) return;
    const addr=([x,y])=>[(x+.5-view.x)*ratio,(y+.5-view.y)*ratio];
    const scale=width/rect.width;
    ctx.beginPath();
    for(let j=0;j<line.length;j++){
      const [x,y]=addr(line[j]);
      if(j===0)ctx.moveTo(x,y); else ctx.lineTo(x,y);
    }
    ctx.lineJoin="round";
    ctx.lineWidth=scale*3.2;
    ctx.strokeStyle="#10252ad9"; ctx.stroke();
    ctx.strokeStyle="#83f4df"; ctx.lineWidth=scale*1.35; ctx.stroke();
    const [x,y]=addr(line[place]);
    ctx.beginPath();
    ctx.arc(x,y,scale*6,0,2*Math.PI);
    ctx.strokeStyle="#10252a"; ctx.lineWidth=scale*4; ctx.stroke();
    ctx.strokeStyle="#ffca68"; ctx.lineWidth=scale*2.15; ctx.stroke();
  }
  const graph=$("profilePlot"), plane=$("sliceIndex");
  const sign=n=>n>0?"+"+n:String(n).replace("-","−");
  function setOrigin() {
    place=info.traces.address.findIndex(([y,x])=>y===info.start[0]+192&&x===info.start[1]+192);
    if(place<0)throw Error("Missing registered center");
    plane.value="54";
  }
  function plotDepth() {
    if(!images||!info.traces)return;
    const t=info.traces,z=Number(plane.value),[old,now]=t.samples[place];
    const [y,x]=t.address[place], [yo,xo]=t.previous[place];
    const diff=now.map((v,i)=>v-old[i]), delta=$("difference").checked;
    $("planeName").textContent="Plane "+z;
    const offset=Number(((z-54)*2.399).toFixed(3));
    $("distance").textContent=sign(offset)+" µm";
    $("curveA").textContent=old[z];$("curveB").textContent=now[z];
    $("curveDelta").textContent=sign(diff[z]);
    $("depthAddress").textContent="Row "+y+" · Col "+x;
    $("oldAddress").textContent="The closest calibrated pixel is row "+y+", column "+x+". Its nearest archived pixel is row "+yo+", column "+xo+". The graph uses the enlarged archive at the calibrated location.";
    $("tileCmd").textContent="python read_tiles.py "+info.segment+" fine --start "+y+" "+x+" --size 1 1 --plan";
    plane.setAttribute("aria-valuetext","Plane "+z+", enlarged "+old[z]+", calibrated "+now[z]+", change "+sign(diff[z]));
    const W=graph.clientWidth,H=graph.clientHeight,d=Math.min(window.devicePixelRatio||1,3);
    if(W<96||H<76)return;
    if(graph.width!==Math.round(W*d)||graph.height!==Math.round(H*d)){
      graph.width=Math.round(W*d);graph.height=Math.round(H*d);
    }
    const g=graph.getContext("2d");
    g.setTransform(graph.width/W,0,0,graph.height/H,0,0);
    g.clearRect(0,0,W,H);
    const top=delta?Math.max(8,Math.ceil(Math.max(...diff.map(Math.abs))/8)*8):255,bottom=delta?-top:0;
    const X=i=>36+i*(W-50)/108, Y=v=>12+(H-24)*(top-v)/(top-bottom);
    g.fillStyle="#e1e9e1";
    g.fillRect(X(22.5),12,X(84.5)-X(22.5),H-24);
    g.font='12px Consolas, monospace';g.textAlign="right";g.textBaseline="middle";
    for(const n of [bottom,delta?0:128,top]){
      g.fillStyle="#506060";g.fillText(String(n),29,Y(n));
      g.fillStyle=delta&&n===0?"#859f98":"#c4c9bf";g.fillRect(X(0),Y(n),X(108)-X(0),1);
    }
    function curve(values,color,broken){
      g.strokeStyle=color;g.lineWidth=2;g.setLineDash(broken?[5,4]:[]);
      g.beginPath();
      values.forEach((v,i)=>{if(i)g.lineTo(X(i),Y(v));else g.moveTo(X(i),Y(v))});
      g.stroke();g.setLineDash([]);
    }
    if(delta)curve(diff,"#253b39",false);
    else{curve(now,"#00645d",false);curve(old,"#aa4824",true)}
    g.fillStyle="#36504f";g.fillRect(X(z)-.7,3,1.4,H-6);
    function dot(v,color,s){
      g.beginPath();g.arc(X(z),Y(v),s,0,Math.PI*2);g.fillStyle=color;g.fill();
      g.lineWidth=1.5;g.strokeStyle="#fff";g.stroke();
    }
    if(delta)dot(diff[z],"#253b39",5);
    else{dot(old[z],"#aa4824",6);dot(now[z],"#00645d",4)}
  }
  function follow(e){
    if(!images)return;
    const q=graph.getBoundingClientRect();
    plane.value=String(clip(Math.round((e.clientX-q.left-36)/(q.width-50)*108),0,108));
    plotDepth();
  }
  graph.onpointerdown=e=>{
    if(!e.isPrimary||e.button!==0)return;
    graph.setPointerCapture(e.pointerId);follow(e);
  };
  graph.onpointermove=e=>{if(graph.hasPointerCapture(e.pointerId))follow(e)};
  $("rewind").onclick=()=>{if(images){setOrigin();$("line").checked=true;paint()}};
  plane.oninput=$("difference").onchange=plotDepth;
  $("saveProfile").onclick=()=>{
    if(!images||!info.traces)return;
    const t=info.traces,[y,x]=t.address[place],[yo,xo]=t.previous[place];
    const [old,now,nearest]=t.samples[place];
    const rows=["segment,march_row,march_column,archive_row,archive_column,plane,offset_um,archive_nearest,archive_cubic,fresh,change,model_input"];
    for(let i=0;i<109;i++){
      rows.push([info.segment,y,x,yo,xo,i,((i-54)*2.399).toFixed(3),nearest[i],old[i],now[i],now[i]-old[i],+(i>=23&&i<85)].join(","));
    }
    const link=document.createElement("a");
    const uri=URL.createObjectURL(new Blob([rows.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
    link.href=uri;link.download="PHerc0814-"+info.segment+"-"+y+"-"+x+".csv";
    document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(uri),30000);
  };
  function paint() {
    if(!images)return;
    const on=$("errors").checked;
    $("error-key").hidden=!on;
    for(const label of document.querySelectorAll(".code"))label.textContent=on?"Error":"CT";
    for(let i=0;i<3;i++)draw(i);
    const [col,row]=info.marks[1][place], [x,y]=info.marks[0][place];
    $("rc").textContent="Row "+d1(row+info.start[0])+" · Col "+d1(col+info.start[1]);
    $("xyz").textContent="X "+d1(x+info.xy_start[0])+" · Y "+d1(y+info.xy_start[1])+" · Z "+info.scan_z;
    $("positionLabel").textContent=(place+1)+" / "+info.marks[0].length;
    slider.value=String(place);
    plotDepth();
    slider.setAttribute("aria-valuetext",$("rc").textContent);
  }
  async function show(index) {
    const run=++key;
    held=null; images=null;
    $("profiles").hidden=true;
    page=(index+fields.length)%fields.length;
    const f=fields[page];
    chooser.value=String(page);
    $("loading").hidden=false;
    slider.disabled=true;
    for(const el of canvases)el.style.visibility="hidden";
    const next=await Promise.all(codes.map((_,i)=>decode(i,f)));
    if(key!==run)return;
    $("loading").hidden=true;
    $("failure").hidden=true;
    slider.disabled=false;
    for(const el of canvases)el.style.visibility="";
    rows.forEach((tr,i)=>tr.classList.toggle("current",i===page));
    info=f;images=next;
    $("profiles").hidden=!info.traces;
    $("maeOld").textContent=d3(f.old);
    $("maeNew").textContent=d3(f.native);
    $("depth").textContent="Raw · Z "+f.scan_z;
    slider.max=String(f.marks[0].length-1);
    setOrigin();
    paint();
  }
  function select(index){
    const target=fields[(index+fields.length)%fields.length].segment;
    if(location.hash!=="#"+target) location.hash=target; else show(index);
  }
  const route=()=>{
    const page=fields.findIndex(f=>f.segment===location.hash.slice(1));
    show(page<0?1:page);
  };
  $("prev").onclick=()=>select(page-1);
  $("next").onclick=()=>select(page+1);
  chooser.onchange=()=>select(Number(chooser.value));
  for(const el of document.querySelectorAll("button[data-zoom]")){
    el.onclick=()=>{
      zoom=Number(el.dataset.zoom);
      for(const b of document.querySelectorAll("button[data-zoom]"))
        b.setAttribute("aria-pressed",String(b===el));
      paint();
    };
  }
  slider.oninput=()=>{place=Number(slider.value);$("line").checked=true;paint();};
  $("line").onchange=$("contrast").onchange=$("errors").onchange=paint;
  for(const [i,c] of canvases.entries()){
    function move(e) {
      if(!images || !held || held.id!==e.pointerId || held.index!==i)return;
      const rect=c.getBoundingClientRect(), v=held.view;
      const x=v.x-.5+(e.clientX-rect.left)*v.size/rect.width;
      const y=v.y-.5+(e.clientY-rect.top)*v.size/rect.height;
      place=nearest(info.marks[i===2?0:1],x,y);
      $("line").checked=true;paint();
    }
    c.onpointerdown=e=>{
      if(!images || !e.isPrimary || e.button!==0)return;
      c.setPointerCapture(e.pointerId);
      held={index:i,id:e.pointerId,view:c.currentView};
      move(e);
    };
    c.onpointermove=move;
    c.onlostpointercapture=e=>{
      if(held && held.id===e.pointerId){held=null;paint();}
    };
  }
  window.addEventListener("resize",paint);
  window.addEventListener("hashchange",route);
  route();
})();
