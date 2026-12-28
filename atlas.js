"use strict";
(() => {
  const id = name => document.getElementById(name);
  const charts = JSON.parse(id("data").textContent);
  const fixed = (x,k=2) => x.toLocaleString("en-US",{minimumFractionDigits:k,maximumFractionDigits:k});
  const int = x => Math.round(x).toLocaleString("en-US");
  const text = (name,val) => {id(name).textContent=val};
  const down = (name,pressed) => id(name).setAttribute("aria-pressed",String(pressed));
  const bound = (x,l,h) => Math.min(h,Math.max(l,x));
  const box = id("segment");
  const cv = ["archive","result","xy"].map(id);
  const trace = id("trace"), overlay=id("show");
  const options = kind => charts.filter(d=>d.resolution===kind);
  let page, images, group, ix, generation=0, zoom=1, center, point, direct=false, visible=false;
  const readImage = src => new Promise((ok,no)=>{
    const image=new Image();
    image.onload=() => {
      const field=document.createElement("canvas");
      field.width=image.width;
      field.height=image.height;
      const ctx=field.getContext("2d");
      ctx.drawImage(image,0,0);
      ok({image,bytes:ctx.getImageData(0,0,image.width,image.height).data});
    };
    image.onerror=no;
    image.src=src;
  });
  const locate = () => Math.min(Number(trace.value),page.xy.length-1);
  function reset(){
    zoom=1;
    center=[page.side/2,page.side/2];
    point=[Math.floor(page.side/2),Math.floor(page.side/2)];
    let best=Infinity,at=0;
    page.surface.forEach(([x,y],i)=>{
      const d=(x+0.5-center[0])**2+(y+0.5-center[1])**2;
      if(d<best){best=d;at=i}
    });
    trace.max=page.xy.length-1;
    trace.value=at;
    direct=false;
  }
  function frame(){
    const n=page.side/zoom;
    const c=center.map(v=>bound(Math.round(v-n/2),0,page.side-n));
    return {start:c,size:n};
  }
  function updateCaption(){
    const newCT=direct||!images.render;
    text("newTitle",newCT?"Direct CT":"Calibrated");
    text("newCaption",newCT?"Trilinear sampling":"Villa render");
    text("direct",direct?"Return to the render":"Show direct CT instead");
    down("direct",direct);
    down("coarse",page.resolution==="coarse");
    down("fine",page.resolution==="fine");
    [1,2,4].forEach(z=>down("z"+z,z===zoom));
    const a=locate();
    const [x,y]=page.xy[a].map((v,i)=>v+page.xyStart[i]);
    text("point","X\u00a0"+fixed(x,1)+"   Y\u00a0"+fixed(y,1)+"   Z\u00a0"+int(page.z));
    const [u,v]=point.map(k=>bound(Math.round(k),0,page.side-1));
    const address=(v*page.side+u)*4;
    text("oldValue","Level "+images.archive.bytes[address]);
    text("newValue","Level "+(newCT?images.direct:images.render).bytes[address]);
    text("surfacePoint","Surface pixel    X "+int(page.origin[1]+u)+"    Y "+int(page.origin[0]+v));
    id("viewMode").hidden=!images.render;
  }
  function drawPanel(canvas,key,scanner){
    const ctx=canvas.getContext("2d");
    const span=canvas.width;
    const {start,size}=scanner?{start:[0,0],size:page.width}:frame();
    const length=span/size;
    const xy=([x,y])=>[(x+.5-start[0])*length,(y+.5-start[1])*length];
    ctx.clearRect(0,0,span,span);
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(images[key].image,start[0],start[1],size,size,0,0,span,span);
    const px=span/Math.max(1,canvas.getBoundingClientRect().width);
    if(overlay.checked){
      const series=scanner?page.xy:page.surface;
      const path=new Path2D();
      series.forEach((v,i)=>i?path.lineTo(...xy(v)):path.moveTo(...xy(v)));
      ctx.lineWidth=3.1*px;
      ctx.strokeStyle="rgba(0,18,24,.81)";
      ctx.stroke(path);
      ctx.lineWidth=1.5*px;
      ctx.strokeStyle="#74f6ff";
      ctx.stroke(path);
      const [x,y]=xy(series[locate()]);
      ctx.beginPath();ctx.arc(x,y,5*px,0,2*Math.PI);
      ctx.fillStyle="#ffb05a";
      ctx.fill();
      ctx.strokeStyle="#172527";ctx.lineWidth=1.5*px;ctx.stroke();
    }
    if(!scanner && visible){
      const [x,y]=xy(point);
      const hair=new Path2D();
      for(const sign of [-1,1]){
        hair.moveTo(x+4*sign*px,y);hair.lineTo(x+12*sign*px,y);
        hair.moveTo(x,y+4*sign*px);hair.lineTo(x,y+12*sign*px);
      }
      ctx.strokeStyle="rgba(0,0,0,.8)";ctx.lineWidth=3*px;ctx.stroke(hair);
      ctx.strokeStyle="#fdfcf8";ctx.lineWidth=1.3*px;ctx.stroke(hair);
    }
    const bar=[1000,500,200,100,50,20,10].find(a=>a<=size*page.pitch*.24);
    const barWidth=bar/page.pitch*length;
    const caption=bar>=1000?bar/1000+" mm":bar+" µm";
    ctx.font="bold "+(11*px)+"px Consolas, monospace";
    ctx.fillStyle="rgba(7,15,16,.82)";
    ctx.fillRect(7*px,span-39*px,Math.max(barWidth,ctx.measureText(caption).width)+16*px,32*px);
    ctx.fillStyle="white";
    ctx.fillText(caption,15*px,span-24*px);
    ctx.fillRect(15*px,span-17*px,barWidth,3*px);
  }
  function redraw(){
    if(!images)return;
    for(const canvas of cv){
      const side=Math.max(512,Math.round(canvas.getBoundingClientRect().width*window.devicePixelRatio));
      const d=Math.min(2200,Math.max(side,canvas===cv[2]?page.width:page.side));
      if(canvas.width!==d){canvas.width=d;canvas.height=d}
    }
    drawPanel(cv[0],"archive",false);
    drawPanel(cv[1],direct||!images.render?"direct":"render",false);
    drawPanel(cv[2],"xy",true);
    updateCaption();
  }
  let pending=false;
  function paint(){
    if(!pending){
      pending=true;
      requestAnimationFrame(()=>{pending=false;redraw()});
    }
  }
  function explain(){
    const q=page;
    const physical=fixed(q.side*q.pitch/1000,3);
    const ratio=fixed(q.oldPitch/q.pitch);
    text("position","FIELD "+String(charts.indexOf(q)+1).padStart(2,"0")+" / "+String(charts.length).padStart(2,"0"));
    text("subtitle","Both views show the same "+physical+" mm field. The calibrated grid samples "+ratio+"× as often on each axis.");
    const other=options(q.resolution==="fine"?"coarse":"fine");
    id("switchInfo").hidden=other.length===0;
    if(other.length)text("switchInfo",other.some(v=>v.segment===q.segment)?
      "Switching scans shows a different area of this segment.":
      "Switching scans opens a different segment ("+other[0].segment+").");
    text("old","≈ "+fixed(q.oldPitch,2)+" µm");
    text("pitch",fixed(q.pitch,3)+" µm");
    text("sectionZ","Z "+int(q.z));
    text("sample",int(q.side*q.side)+" positions · plane "+q.plane+" of "+q.depth+" (zero-based)");
    text("err0",fixed(q.metric,3));
    id("native").hidden=q.nativeError==null;
    if(q.nativeError!=null)text("err1",fixed(q.nativeError,3));
    text("note","The mesh vertices stay fixed. Correcting the spacing changes the number of samples. The left image uses cubic interpolation to fit the calibrated grid. "+
      (q.resolution==="fine"?"The comparison adds half a gray level to nonzero old samples to compensate for quantization. ":"")+
      "All images use the same grayscale. Scale bars show nominal distances. Local stretching and compression remain.");
    text("provenance","PHerc. 0814, segment "+q.segment+", volume "+q.volume+". Upper left at X "+q.origin[1]+", Y "+q.origin[0]+". "+
      (q.offset===0?"Layer 54 is centered on the mesh.":"Layer 14 lies "+fixed(q.offset,3)+" µm along the flipped normal. The center lies between layers 13 and 14.")+
      " The XY view is a raw scan at the integer Z nearest the middle of the field.");
    text("limits","Across "+int(q.between)+" positions at least a quarter of an old pixel from the nearest old center on both axes, the cubic error is "+fixed(q.middle,3)+" levels. "+
      (q.turns?"The surface turns locally in Z away from the section shown here. Each column intersects the selected plane once. ":"")+
      "This checks sampling on the supplied mesh. Neither image establishes legibility or tracing accuracy.");
  }
  async function setField(i){
    const change=++generation;
    images=null;
    ix=(i+group.length)%group.length;
    box.selectedIndex=ix;
    id("failure").hidden=true;
    const next=group[ix];
    document.querySelector(".bench").setAttribute("aria-busy","true");
    for(const c of cv)c.getContext("2d").clearRect(0,0,c.width,c.height);
    try{
      const data=await Promise.all(Object.entries(next.sources).map(async([k,url])=>[k,await readImage(url)]));
      if(change!==generation)return;
      page=next;
      images=Object.fromEntries(data);
      visible=false;
      reset();
      explain();
      redraw();
    }catch(error){
      if(change!==generation)return;
      text("failure","Could not decode this field. Open the complete page in a current desktop browser.");
      id("failure").hidden=false;
      console.error(error);
    }finally{
      if(change===generation)document.querySelector(".bench").setAttribute("aria-busy","false");
    }
  }
  function resolution(kind,segment=page?.segment){
    group=options(kind);
    box.replaceChildren(...group.map(q=>new Option(q.segment)));
    id("prev").disabled=id("next").disabled=box.disabled=group.length===1;
    setField(Math.max(0,group.findIndex(q=>q.segment===segment)));
  }
  function traceLocation(at){
    if(!images)return;
    trace.value=bound(Math.round(at),0,page.xy.length-1);
    overlay.checked=true;
    point=page.surface[locate()].slice();
    center=point.map(v=>v+.5);
    visible=false;
    paint();
  }
  function eventPoint(canvas,event,scanner){
    const rect=canvas.getBoundingClientRect();
    const {start,size}=scanner?{start:[0,0],size:page.width}:frame();
    return [event.clientX-rect.left,event.clientY-rect.top].map((v,i)=>start[i]+bound(Math.floor(size*v/rect.width),0,size-1));
  }
  for(const canvas of cv.slice(0,2)){
    canvas.addEventListener("pointermove",e=>{
      if(!images||e.pointerType==="touch")return;
      point=eventPoint(canvas,e,false);visible=true;paint();
    });
    canvas.addEventListener("pointerleave",()=>{visible=false;paint()});
    canvas.addEventListener("click",e=>{
      if(!images)return;
      point=eventPoint(canvas,e,false);
      center=point.map(v=>v+.5);
      visible=true;
      if(zoom<4)zoom*=2;
      paint();
    });
    canvas.addEventListener("keydown",e=>{
      if(!images)return;
      const move={"ArrowLeft":[-1,0],"ArrowRight":[1,0],"ArrowUp":[0,-1],"ArrowDown":[0,1]}[e.key];
      if(move){
        e.preventDefault();
        if(zoom===1)zoom=2;
        center=center.map((a,i)=>bound(a+move[i]*page.side/(zoom*8),page.side/(2*zoom),page.side-page.side/(2*zoom)));
        point=center.map(Math.floor);visible=true;
      }else if(e.key==="Enter"||e.key===" "){
        e.preventDefault();zoom=zoom===4?1:zoom*2;
      }else if(e.key==="Escape")reset();else return;
      paint();
    });
  }
  cv[2].addEventListener("click",e=>{
    if(!images)return;
    const [u,v]=eventPoint(cv[2],e,true);
    let at=0,best=Infinity;
    page.xy.forEach(([x,y],i)=>{
      const d=(x-u)**2+(y-v)**2;
      if(d<best){at=i;best=d}
    });
    traceLocation(at);
  });
  trace.addEventListener("input",()=>traceLocation(+trace.value));
  overlay.addEventListener("change",()=>{if(overlay.checked)traceLocation(locate());else paint()});
  box.addEventListener("change",()=>setField(box.selectedIndex));
  id("prev").onclick=()=>setField(ix-1);
  id("next").onclick=()=>setField(ix+1);
  id("reset").onclick=()=>{if(images){reset();visible=false;paint()}};
  id("direct").onclick=()=>{direct=!direct;paint()};
  for(const b of document.querySelectorAll("[data-z]"))b.onclick=()=>{zoom=Number(b.dataset.z);paint()};
  for(const k of ["coarse","fine"]){
    id(k).disabled=options(k).length===0;
    id(k).onclick=()=>resolution(k);
  }
  overlay.checked=true;
  window.addEventListener("resize",paint);
  function route(){
    const match=charts.find(q=>location.hash==="#"+q.segment+"-"+q.resolution);
    const target=match||charts[0];
    resolution(target.resolution,target.segment);
  }
  window.addEventListener("hashchange",route);
  route();
})();
