"use strict";
(() => {
  const $=id=>document.getElementById(id);
  const W=JSON.parse($("data").textContent), panels=[$("left"),$("right")], side=W.side;
  const count=n=>n.toLocaleString("en-US");
  const clip=(v,l,h)=>Math.min(h,Math.max(v,l));
  const inside=(x,y)=>x>=0 && y>=0 && x<W.w && y<W.h;
  const cache=new Map();
  const fail=e=>{
    $("warning").textContent="Could not verify or display the local map. "+(e.message||e);
    $("warning").hidden=false;
    $("loading").hidden=true;
  };
  window.addEventListener("unhandledrejection",e=>fail(e.reason));
  window.addEventListener("error",e=>fail(e.error||e.message));
  // The PNG has four vertically packed grayscale planes. Read its bytes once.
  // Never use transparency to carry data through browser color conversion.
  function tile(level,x,y){
    const key="t"+level+"-"+x+"-"+y;
    if(cache.has(key)){
      const entry=cache.get(key);
      cache.delete(key);cache.set(key,entry);
      return entry;
    }
    const result=(async()=>{
      const data=$(key);
      if(!data)throw Error("Missing "+key);
      const im=new Image();
      im.src="data:image/png;base64,"+data.textContent;
      await im.decode();
      const f=2**level;
      const w=Math.min(side,Math.ceil(W.w/f)-x*side), h=Math.min(side,Math.ceil(W.h/f)-y*side);
      if(im.naturalWidth!==w || im.naturalHeight!==4*h || h<=0 || w<=0)throw Error("Tile extent "+key);
      const cell=document.createElement("canvas");
      cell.width=w;cell.height=h*4;
      const c=cell.getContext("2d",{willReadFrequently:true});
      c.drawImage(im,0,0);
      const pixels=c.getImageData(0,0,w,h*4).data;
      const raw=new Uint8Array(4*w*h);
      for(let j=0;j<raw.length;j++)raw[j]=pixels[4*j];
      cell.height=h;
      return {raw,w,h,x,y,cell,c,drawn:""};
    })();
    cache.set(key,result);
    if(cache.size>36)cache.delete(cache.keys().next().value);
    return result;
  }
  async function point(x,y) {
    if(!inside(x,y))throw Error("Point outside chart");
    const a=await tile(0,Math.floor(x/side),Math.floor(y/side));
    const j=(y%side)*a.w+(x%side), n=a.w*a.h;
    return [a.raw[j],a.raw[n+j],a.raw[2*n+j],a.raw[3*n+j]];
  }
  function world(grid,u,v){
    const h=grid.length,w=grid[0].length;
    if(u<0 || v<0 || u>w-1 || v>h-1)return null;
    const c=Math.min(Math.floor(u),w-2),r=Math.min(Math.floor(v),h-2),out=[0,0,0];
    const x=[1-u+c,u-c],y=[1-v+r,v-r];
    for(let j=0;j<2;j++)for(let i=0;i<2;i++){
      const p=grid[r+j][c+i];
      if(p.some(t=>t<0))return null;
      for(let k=0;k<3;k++)out[k]+=p[k]*x[i]*y[j];
    }
    return out;
  }
  const enabled=f=>!!(f&($("restricted").checked?2:1));
  const xyz=p=>p?p.map(c=>c.toFixed(2)).join(", "):"Outside the mesh";
  let selected=W.picks.example.slice(),center=selected.slice();
  let src="archive",mode="ct",zoom=0,fit=0,width,height,drag=null,load=0,task=0,frame=0;

  async function inspect(){
    const token=++load,[x,y]=selected;
    $("row").value=y;$("col").value=x;
    const [old,gray,code,bits]=await point(x,y);
    if(token!==load)return;
    const u=Math.fround((x+W.offset[1])*W.step),v=Math.fround((y+W.offset[0])*W.step);
    const m=world(W.grid,u,v),a=world(W.paired,u,v);
    if(!!(bits&4)!==!!m || !!m!==!!a)throw Error("Mesh registration");
    const r=Math.floor(20*v),c=Math.floor(20*u),addr=r+", "+c;
    $("rc").textContent=y+", "+x;
    $("march").textContent=xyz(m); $("aug").textContent=xyz(a);
    $("coarse").textContent=m && r<20*(W.grid.length-1) && c<20*(W.grid[0].length-1)?addr:"—";
    $("rightValue").textContent=m?gray:"—";
    $("leftValue").textContent=src==="archive"?(bits&8?old:"—"):(m?gray:"—");
    $("old").textContent=m?addr+(bits&8?"":" · blank"):"—";
    $("code").textContent=enabled(bits)?code+" / 255":"—";
    $("why").classList.toggle("clear",!!(bits&2));
    $("why").textContent=!(bits&4)?"Outside the mesh":!(bits&1)?"No input signal":
      bits&2?"Complete local context":(bits&16?"Bend at this point":"Limited context")+
        (enabled(bits)?" · shown":" · hidden");
    $("prior").textContent=!W.picks.earlier?"The earlier separation test did not cover this chart.":
      bits&64?"The earlier conservative CPU map includes this point.":bits&32?
      "Only the broader map from the earlier CPU pass covers this point.":
      "This point lies outside the earlier CPU maps.";
    $("command").textContent="python read_chart.py \"MAPS\" --start "+y+" "+x+" --size 1 1 "+
      ($("restricted").checked?"":"--basic ")+"--coordinates \"RESTORED\" --save pixel.npz";
  }
  const scores=Array.from({length:256},(_,j)=>{
    const a=Math.min(1,2*j/255),b=Math.max(0,2*j/255-1);
    return [25+197*a+33*b,37+54*a+154*b,53+21*a+139*b];
  });
  function color(t,what){
    const guard=$("restricted").checked,boost=$("boost").checked;
    const style=[what,guard,boost].join();
    if(t.drawn===style)return t.cell;
    const {w,h,c,raw}=t, n=w*h;
    const pic=c.createImageData(w,h),out=pic.data;
    const flag=guard?2:1;
    for(let j=0;j<n;j++){
      const bits=raw[3*n+j],value=raw[2*n+j],base=raw[(what==="archive"?0:n)+j];
      const gray=boost?clip((base-25)*255/160,0,255):base;
      const live=bits&flag;
      let r=gray,g=gray,b=gray;
      // A bend can touch the edge of a group containing missing mesh.
      // Keep that warning visible in Masks without assigning any score.
      if(what==="masks" && (bits&16)){
        r=198;g=67;b=67;
      }else if(!(bits&(what==="archive"?8:4)) || (what==="score"&&!live)){
        r=g=b=((t.x*side+j%w+t.y*side+Math.floor(j/w))%13)<2?58:36;
      }else if(what==="masks"){
        if(bits&2){r=54;g=175;b=155;}
        else if(bits&1){r=236;g=151;b=72;}
        else r=g=b=gray*.45;
      }else if(what==="score" || what==="overlay"){
        if(!live)r=g=b=gray*.48;
        else{
          const mix=what==="score"?1:.14+.78*value/255;
          const tone=scores[value];
          r=gray*(1-mix)+tone[0]*mix;g=gray*(1-mix)+tone[1]*mix;b=gray*(1-mix)+tone[2]*mix;
        }
      }
      out[4*j]=r;out[4*j+1]=g;out[4*j+2]=b;out[4*j+3]=255;
    }
    c.putImageData(pic,0,0); t.drawn=style;return t.cell;
  }
  const screen=(x,y)=>[(x-center[0])*zoom+width/2,(y-center[1])*zoom+height/2];
  const address=(x,y)=>[center[0]+(x-width/2)/zoom,center[1]+(y-height/2)/zoom];
  const mosaic=document.createElement("canvas"), brush=mosaic.getContext("2d",{alpha:false});
  function display(pic,what,images,left,top,pixel){
    const scale=Math.min(2,window.devicePixelRatio || 1);
    const w=Math.round(scale*width),h=Math.round(scale*height);
    if(pic.width!==w || pic.height!==h){pic.width=w;pic.height=h;}
    const c=pic.getContext("2d",{alpha:false});
    c.setTransform(w/width,0,0,h/height,0,0);
    c.fillStyle="#142123";c.fillRect(0,0,width,height);
    c.save();c.beginPath();c.rect(left,top,W.w*zoom,W.h*zoom);c.clip();
    if(images.length){
      const x0=Math.min(...images.map(t=>t.x)),y0=Math.min(...images.map(t=>t.y));
      const mw=Math.max(...images.map(t=>(t.x-x0)*side+t.w));
      const mh=Math.max(...images.map(t=>(t.y-y0)*side+t.h));
      if(mosaic.width!==mw || mosaic.height!==mh){mosaic.width=mw;mosaic.height=mh;}
      for(const t of images)brush.drawImage(color(t,what),(t.x-x0)*side,(t.y-y0)*side);
      c.imageSmoothingEnabled=false;
      c.drawImage(mosaic,left+x0*side*pixel,top+y0*side*pixel,mw*pixel,mh*pixel);
    }
    c.restore();
    const [x,y]=screen(...selected);
    c.beginPath();
    for(const [a,b] of [[0,1],[0,-1],[1,0],[-1,0]]){
      c.moveTo(x+5*a,y+5*b);c.lineTo(x+17*a,y+17*b);
    }
    c.lineWidth=4;c.strokeStyle="#102023";c.stroke();
    c.lineWidth=2;c.strokeStyle="#ffd468";c.stroke();
  }
  async function draw(revision){
    if(!width || !height || !zoom)return;
    const level=clip(Math.floor(Math.log2(1/zoom)),0,W.level);
    const f=2**level,pixel=zoom*f,stride=side*pixel;
    const [left,top]=screen(-.5,-.5),jobs=[];
    for(let y=0;y*side*f<W.h;y++)for(let x=0;x*side*f<W.w;x++){
      const tx=left+x*stride,ty=top+y*stride;
      if(tx>=width || ty>=height || tx+stride<=0 || ty+stride<=0)continue;
      jobs.push(tile(level,x,y));
    }
    const images=await Promise.all(jobs);
    if(revision!==task)return;
    display(panels[0],src,images,left,top,pixel);
    display(panels[1],mode,images,left,top,pixel);
    const length=[2,5,10,20,50,100,200,500,1000,2000,5000].filter(n=>n*zoom/2.399<=95).pop() || 2;
    $("bar").style.width=(length*zoom/2.399)+"px";
    $("span").textContent=(length>=1000?length/1000+" mm":length+" µm");
    $("zoom").textContent=(100*zoom).toFixed(zoom<.1?1:0)+"%";
    $("scale").textContent=level?f+" × "+f+" overview · mixed score groups hidden":"Full grid · 2.399 µm";
    $("loading").hidden=true;
  }

  function queue(){
    ++task;
    if(!frame)frame=requestAnimationFrame(()=>{frame=0;draw(task).catch(fail);});
  }
  function pan(x,y){
    center=[clip(center[0]+x,0,W.w-1),clip(center[1]+y,0,W.h-1)];
    queue();
  }
  function magnify(ratio,x=width/2,y=height/2){
    const was=address(x,y);
    zoom=clip(zoom*ratio,fit,24);
    const now=address(x,y);pan(was[0]-now[0],was[1]-now[1]);
  }
  function choose(x,y,move){
    selected=[clip(Math.round(x),0,W.w-1),clip(Math.round(y),0,W.h-1)];
    if(move)center=selected.slice();
    inspect().catch(fail);queue();
  }
  function fitAll(){
    zoom=fit;center=[(W.w-1)/2,(W.h-1)/2];queue();
  }
  function resize(){
    const fitted=zoom && zoom===fit;
    width=panels[0].clientWidth;height=panels[0].clientHeight;
    if(!width||!height)return;
    fit=Math.min(width/W.w,height/W.h);
    if(fitted)fitAll();
    else{
      if(!zoom)zoom=Math.max(fit,Math.min(width,height)/384);
      zoom=Math.max(zoom,fit);queue();
    }
  }
  function settings(){
    for(const n of ["modes","sources"]) for(const b of $(n).children){
      b.setAttribute("aria-pressed",String(b.id===(n==="sources"?src:mode)));
    }
    $("leftnote").textContent=src==="archive"?"Nearest archived center · 9.362 µm":"Fresh CT · 2.399 µm";
    $("legend").innerHTML=mode==="ct"?"Fresh CT · 2.399 µm":
      mode==="masks"?'<i class="swatch" style="background:#36af9b"></i>Complete <i class="swatch" style="background:#ec9748"></i>Limited <i class="swatch" style="background:#c64343"></i>Bend':
      '0 <i class="ramp"></i> 255 · '+(mode==="score"?"Hatched outside":"Dimmed outside");
    inspect().catch(fail);queue();
  }
  function controls(){
    for(const b of $("modes").children)b.onclick=()=>{mode=b.id;settings();};
    for(const b of $("sources").children)b.onclick=()=>{src=b.id;settings();};
    $("locator").onsubmit=e=>{
      e.preventDefault();
      zoom=Math.max(zoom,1);
      choose(Number($("col").value),Number($("row").value),true);
    };
    $("fit").onclick=fitAll;
    $("in").onclick=()=>magnify(1.5);
    $("out").onclick=()=>magnify(1/1.5);
    $("native").onclick=()=>{zoom=1;choose(...selected,true);};
    $("restricted").onchange=$("boost").onchange=settings;
    for(const [name,point] of Object.entries(W.picks)){
      $(name).hidden=!point;
      $(name).onclick=()=>{
        zoom=Math.max(fit,Math.min(width,height)/(name==="example"?384:232));
        if(["limited","bend","earlier"].includes(name)){
          src="fresh";mode=name==="earlier"?"overlay":"masks";
        }else{src="archive";mode="ct";}
        choose(...point,true);settings();
      };
    }
    for(const canvas of panels){
      canvas.onkeydown=e=>{
        if(e.key==="+" || e.key==="=" || e.key==="-"){
          magnify(e.key==="-"?1/1.5:1.5); e.preventDefault();return;
        }
        const step={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
        if(!step)return;
        e.preventDefault();
        const [x,y]=selected.map((v,k)=>v+step[k]),[a,b]=screen(x,y);
        choose(x,y,a<16||a>width-16||b<16||b>height-16);
      };
      canvas.onwheel=e=>{
        e.preventDefault();
        magnify(e.deltaY<0?1.22:1/1.22,e.offsetX,e.offsetY);
      };
      canvas.onpointerdown=e=>{
        if(drag||e.button!==0)return;
        drag={id:e.pointerId,x:e.clientX,y:e.clientY,moved:false};
        canvas.setPointerCapture(e.pointerId);
      };
      canvas.onpointermove=e=>{
        if(!drag||drag.id!==e.pointerId)return;
        const dx=drag.x-e.clientX,dy=drag.y-e.clientY;
        if(!drag.moved && Math.abs(dx)+Math.abs(dy)<4)return;
        drag.moved=true;drag.x=e.clientX;drag.y=e.clientY;
        canvas.classList.add("moving");pan(dx/zoom,dy/zoom);
      };
      canvas.onpointerup=e=>{
        if(!drag || drag.id!==e.pointerId)return;
        if(!drag.moved){
          const [x,y]=address(e.offsetX,e.offsetY);
          if(inside(Math.round(x),Math.round(y)))choose(x,y,false);
        }
        drag=null;canvas.classList.remove("moving");
      };
      canvas.onlostpointercapture=()=>{drag=null;canvas.classList.remove("moving");};
    }
    new ResizeObserver(resize).observe(panels[0]);
  }
  function go(){
    const link=location.hash.slice(1);
    if(/^\d{1,5},\d{1,5}$/.test(link)){
      const [y,x]=link.split(",").map(Number);
      if(inside(x,y)){zoom=Math.max(zoom,1);choose(x,y,true);return;}
    }
    if(Object.hasOwn(W.picks,link) && W.picks[link])$(link).click();
  }
  async function start(){
    document.title="PHerc0814 · "+W.segment+" · Surface comparison";
    $("sid").textContent=W.segment;
    $("receipt").textContent=W.source.slice(0,12);
    $("dimensions").textContent=count(W.h)+" rows × "+count(W.w)+" columns";
    $("coverage").textContent=count(W.counts.supported)+" scored positions · "+
        count(W.counts.context)+" with complete local context";
    $("col").max=W.w-1;$("row").max=W.h-1;
    for(const [x,y,...wanted] of W.checks){
      const p=await point(x,y);
      if(wanted.some((v,i)=>v!==p[i]))throw Error("Image readback failed at "+y+", "+x);
    }
    resize();controls();settings();go();
    window.addEventListener("hashchange",go);
  }
  start().catch(fail);
})();
