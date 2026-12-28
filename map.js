"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const W = JSON.parse($("meta").textContent);
  const S = W.section, side = W.side, pic = $("photo"), xy = $("xy"), first = W.picks.core;
  const [oy, ox] = W.base, [dy, dx] = W.offset;
  const fmt = n => n.toLocaleString("en-US");
  const minmax = (x, a, b) => Math.min(b, Math.max(a, x));
  const pad = (s, n) => Number(s).toFixed(n);
  const inRange = (x,y) => x >= 0 && y >= 0 && x < W.width && y < W.height;
  const error = e => {
    $("error").hidden = false;
    $("error").textContent = "Could not verify or display the local map. " + (e.message || e);
    $("loading").hidden = true;
  };
  window.addEventListener("unhandledrejection", e => error(e.reason));
  const ctx = pic.getContext("2d", {alpha:false});
  const sectionImage = new Image();
  sectionImage.src = S.image;
  const cache = new Map();
  // Place visible blocks on integer boundaries, then scale this canvas once.
  // Fractional destination rectangles can leave dark hairlines at every join.
  const region = document.createElement("canvas");
  const brush = region.getContext("2d",{alpha:false});
  let width, height, zoom, fit, selected = first.slice(), center = first.slice();
  let mode = "surface", active = 0, pending = 0, raf = 0;
  let trace = S.focus, drag = null;

  // RGB stores CT, truncated score and support bits. All pixels are opaque.
  function tile(level,x,y) {
    const key = "t"+level+"-"+x+"-"+y;
    if (cache.has(key)) {
      const t = cache.get(key);
      cache.delete(key); cache.set(key,t);
      return t;
    }
    const work = (async () => {
      const src = $(key);
      if (!src) throw Error("Missing image tile " + key);
      const img = new Image();
      img.src = "data:image/png;base64," + src.textContent;
      await img.decode();
      const p = document.createElement("canvas");
      p.width = img.naturalWidth; p.height = img.naturalHeight;
      const c = p.getContext("2d", {willReadFrequently:true});
      c.drawImage(img,0,0);
      const raw = c.getImageData(0,0,p.width,p.height);
      return {raw, p, c, rendered:""};
    })();
    cache.set(key,work);
    if (cache.size>48) cache.delete(cache.keys().next().value);
    return work;
  }
  async function point(x,y) {
    if (!inRange(x,y)) throw Error("Point outside the surface");
    const {raw} = await tile(0,Math.floor(x/side),Math.floor(y/side));
    const i = 4*((y%side)*raw.width + (x%side));
    return raw.data.slice(i,i+3);
  }
  function world(x,y,raster=false) {
    // Villa selects a cell after converting each continuous raster address
    // to float32. The mathematical intersection line stays in float64.
    let u=(x+ox+dx)*W.step, v=(y+oy+dy)*W.step;
    if (raster) { u=Math.fround(u); v=Math.fround(v); }
    const nx=W.grid[0].length, ny=W.grid.length;
    if (u<0 || v<0 || u>nx-1 || v>ny-1) return null;
    const c=Math.min(Math.floor(u),nx-2), r=Math.min(Math.floor(v),ny-2), out=[0,0,0];
    const weight = [1-u+c,u-c], row = [1-v+r,v-r];
    for (let j=0;j<2;j++) for (let i=0;i<2;i++) {
      const p = W.grid[r+j]?.[c+i];
      if (!p || p.some(t=>t<0)) return null;
      for (let k=0;k<3;k++) out[k] += p[k]*weight[i]*row[j];
    }
    return out;
  }
  function repaint(t) {
    const tight = $("restricted").checked, windowed = $("contrast").checked;
    const style = [mode,tight,windowed].join();
    if (t.rendered===style) return t.p;
    const data = t.raw.data, output = t.c.createImageData(t.p.width,t.p.height), out=output.data;
    for (let i=0;i<data.length;i+=4) {
      const bits=data[i+2], live = !!(bits & (tight ? 8 : 1)), s=data[i+1]/255;
      const g = windowed ? minmax((data[i]-30)*1.7,0,255) : data[i];
      let r=g, b=g, a=g;
      if (mode==="support") {
        if (bits&8) {r=54; a=175; b=155;}
        else if (bits&1) {r=232; a=139; b=67;}
        else r=a=b=g*.36;
      } else if (mode!=="surface") {
        if (!live) {
          if (mode==="model") {
            const j=i>>2, stripe=(j%t.p.width+Math.floor(j/t.p.width))%12;
            r=a=b=stripe<2?58:38;
          }
          else r=a=b=g*.52;
        } else {
          const low=Math.min(1,2*s), high=Math.max(0,2*s-1);
          const f=mode==="model" ? 1 : .22+.66*s;
          r=g*(1-f)+(27+194*low+34*high)*f;
          a=g*(1-f)+(38+53*low+144*high)*f;
          b=g*(1-f)+(53-17*low+120*high)*f;
        }
      }
      out[i]=r; out[i+1]=a; out[i+2]=b; out[i+3]=255;
    }
    t.c.putImageData(output,0,0); t.rendered=style;
    return t.p;
  }
  function screen(x,y) {
    return [(x-center[0])*zoom+width/2,(y-center[1])*zoom+height/2];
  }
  function imageAt(x,y) {
    return [center[0]+(x-width/2)/zoom,center[1]+(y-height/2)/zoom];
  }
  function ring(c,x,y,r) {
    c.beginPath(); c.arc(x,y,r,0,Math.PI*2);
    c.lineWidth=4; c.strokeStyle="#102023"; c.stroke();
    c.lineWidth=2; c.strokeStyle="#ffd468"; c.stroke();
  }
  function drawLine(c,line) {
    c.beginPath();
    for (let i=0;i<line.length;i++) {
      const [x,y]=line[i];
      if (!i) c.moveTo(x,y); else c.lineTo(x,y);
    }
    c.lineWidth=3.6; c.strokeStyle="#113c42"; c.stroke();
    c.lineWidth=1.6; c.strokeStyle="#77ffff"; c.stroke();
  }
  function paintXY() {
    xy.width=xy.height=S.width;
    const c=xy.getContext("2d");
    c.drawImage(sectionImage,0,0);
    const line=S.xy.map(([x,y])=>[x+.5,y+.5]);
    drawLine(c,line); ring(c,...line[trace],6);
  }
  function queue() {
    active++;
    if (!raf) raf=requestAnimationFrame(()=>{ raf=0; draw(active).catch(error); });
  }
  async function draw(revision) {
    const high = window.devicePixelRatio || 1, ratio=Math.min(2,high);
    const level=minmax(Math.floor(Math.log2(1/zoom)),0,W.level), f=2**level;
    const [left,top]=screen(-.5,-.5);
    const px=zoom*f, step=side*px;
    const cells=[];
    for (let y=0;y*side*f<W.height;y++) for (let x=0;x*side*f<W.width;x++) {
      const a=left+x*step, b=top+y*step;
      if (a+step<=0||b+step<=0||a>=width||b>=height) continue;
      cells.push(tile(level,x,y).then(t=>[t,x,y]));
    }
    const visible=await Promise.all(cells);
    if (revision!==active) return;
    if (pic.width!==Math.round(width*ratio)||pic.height!==Math.round(height*ratio)) {
      pic.width=Math.round(width*ratio); pic.height=Math.round(height*ratio);
    }
    ctx.setTransform(pic.width/width,0,0,pic.height/height,0,0);
    ctx.fillStyle="#10191c"; ctx.fillRect(0,0,width,height);
    ctx.save(); ctx.beginPath(); ctx.rect(left,top,W.width*zoom,W.height*zoom); ctx.clip();
    ctx.imageSmoothingEnabled=false;
    if (visible.length) {
      const col = Math.min(...visible.map(a=>a[1]));
      const row = Math.min(...visible.map(a=>a[2]));
      const w = Math.max(...visible.map(([t,x])=>(x-col)*side+t.p.width));
      const h = Math.max(...visible.map(([t,x,y])=>(y-row)*side+t.p.height));
      if (region.width!==w || region.height!==h) { region.width=w; region.height=h; }
      for (const [t,x,y] of visible) brush.drawImage(repaint(t),(x-col)*side,(y-row)*side);
      ctx.drawImage(region,left+col*step,top+row*step,w*px,h*px);
    }
    if ($("line").checked) {
      const path=S.surface.map(p=>screen(...p));
      drawLine(ctx,path);
      ring(ctx,...path[trace],5);
    }
    const [cx,cy]=screen(...selected);
    ctx.beginPath();
    for (const [x,y] of [[0,1],[1,0],[0,-1],[-1,0]]) {
      ctx.moveTo(cx+5*x,cy+5*y); ctx.lineTo(cx+16*x,cy+16*y);
    }
    ctx.strokeStyle="#182227"; ctx.lineWidth=4; ctx.stroke();
    ctx.lineWidth=2; ctx.strokeStyle="#fff"; ctx.stroke();
    ctx.restore();
    const length=[2,5,10,20,50,100,200,500,1000,2000,5000].filter(n=>n*zoom/2.399<=110).pop() || 2;
    $("bar").style.width=(length*zoom/2.399)+"px";
    $("distance").textContent=length>=1000 ? length/1000+" mm" : length+" µm";
    $("zoom").value=(zoom<.1?pad(zoom*100,1):Math.round(zoom*100))+"%";
    $("detail").textContent=level ? f+" × "+f+" overview · mixed support hidden" : "Original grid · 2.399 µm";
    $("loading").hidden=true;
  }
  async function inspect() {
    const local=++pending, [x,y]=selected;
    $("col").value=x+ox; $("row").value=y+oy;
    const [gray,code,bits]=await point(x,y);
    if (local!==pending) return;
    const live=!!(bits&($("restricted").checked?8:1));
    const xyz=world(x,y,true);
    const uv=W.pixel_to_uv.map(([a,b,c])=>a*x+b*y+c);
    $("sub").textContent="Local row "+y+" · column "+x;
    $("xyz").textContent=xyz?xyz.map(n=>pad(n,2)).join(", "):"Outside mesh";
    $("uv").textContent=uv.map(n=>pad(n,3)).join(", ");
    const row=Math.floor(20*Math.fround((y+oy+dy)*W.step));
    const col=Math.floor(20*Math.fround((x+ox+dx)*W.step));
    const onChart=xyz && row<20*(W.grid.length-1) && col<20*(W.grid[0].length-1);
    $("august").textContent=onChart?row+", "+col:"Outside mesh";
    $("gray").textContent=xyz?String(gray):"—";
    $("signal").textContent=(bits&16)?"Some nonzero voxels":xyz?"All 62 are zero":"Outside mesh";
    $("code").textContent=live?code+" / 255":"—";
    const note=$("eligibility");
    note.classList.toggle("good",!!(bits&8));
    note.textContent=bits&8 ? "Inside the conservative mask" : bits&1 ?
      (live ? "Only in the broader score mask" : "Excluded by the conservative mask") :
      "No prediction at this location";
    const cmd="python read_map.py BUNDLE --portable --start "+y+" "+x+" --size 1 1";
    $("command").textContent=cmd+" --save pixel.npz";
    $("locate").textContent=cmd+" --coordinates RESTORED --save location.npz";
  }
  function choose(x,y,move) {
    selected=[minmax(Math.round(x),0,W.width-1),minmax(Math.round(y),0,W.height-1)];
    if (move) center=selected.slice();
    inspect().catch(error); queue();
  }
  function changeZoom(factor,x=width/2,y=height/2) {
    const pos=imageAt(x,y);
    zoom=minmax(zoom*factor,fit,24);
    const next=imageAt(x,y);
    pan(pos[0]-next[0],pos[1]-next[1]); queue();
  }
  function pan(x,y) {
    center=[minmax(center[0]+x,0,W.width-1),minmax(center[1]+y,0,W.height-1)];
  }
  function reset() {
    zoom=fit;
    center=[(W.width-1)/2,(W.height-1)/2];
    queue();
  }
  function resize() {
    const wasFit=!zoom||zoom===fit;
    width=pic.clientWidth; height=pic.clientHeight;
    fit=Math.min(width/W.width,height/W.height,24);
    if (!width || !height) return;
    if (wasFit) reset(); else { zoom=Math.max(zoom,fit); queue(); }
  }
  function selectMode(next) {
    mode=next;
    for (const b of $("modes").children) b.setAttribute("aria-pressed",b.id===mode);
    const range=$("contrast").checked?"30 — 180":"0 — 255";
    const ramp='<span class="ramp score"></span>';
    $("legend").innerHTML=mode==="surface" ? 'CT <span class="ramp"></span>'+range :
      mode==="support" ? '<span class="key" style="background:#36af9b"></span> Conservative <span class="key" style="background:#e88b43"></span> Broader only · Gray outside' :
      'Code 0 '+ramp+' 255 · '+(mode==="model"?"Hatched outside mask":"Dimmed outside mask");
    $("contrast").disabled=mode==="model";
    queue();
  }
  function locateTrace() {
    trace=Number($("trace").value);
    $("line").checked=true;
    const a=S.surface[trace];
    if (!W.example) zoom=Math.max(zoom,1);
    choose(...a,!W.example || zoom>fit); paintXY();
  }
  function bind() {
    for (const b of $("modes").children) b.onclick=()=>selectMode(b.id);
    $("locator").onsubmit=e=>{
      e.preventDefault();
      if (!W.example) zoom=Math.max(zoom,1);
      choose(Number($("col").value)-ox,Number($("row").value)-oy,true);
    };
    for (const [key,target] of Object.entries(W.picks)) {
      $(key).hidden=!target;
      $(key).onclick=()=>{zoom=Math.max(fit,Math.min(width,height)/240);choose(...target,true);};
    }
    $("in").onclick=()=>changeZoom(1.5);
    $("out").onclick=()=>changeZoom(1/1.5);
    $("fit").onclick=reset;
    $("line").onchange=queue;
    $("contrast").onchange=()=>selectMode(mode);
    $("restricted").onchange=()=>{inspect().catch(error);queue();};
    $("jump").onclick=locateTrace;
    $("trace").oninput=locateTrace;
    pic.onkeydown=e=>{
      const key=e.key;
      if (key==="+"||key==="="||key==="-") {
        changeZoom(key==="-"?1/1.5:1.5); e.preventDefault(); return;
      }
      const step={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowDown:[0,1],ArrowUp:[0,-1]}[key];
      if (!step) return;
      e.preventDefault();
      const [x,y]=selected.map((v,i)=>v+step[i]);
      const [a,b]=screen(x,y);
      choose(x,y,a<16||b<16||a>=width-16||b>=height-16);
    };
    pic.onwheel=e=>{
      e.preventDefault();
      changeZoom(e.deltaY<0?1.2:1/1.2,e.offsetX,e.offsetY);
    };
    pic.onpointerdown=e=>{
      if (drag||e.button!==0) return;
      drag={id:e.pointerId,x:e.clientX,y:e.clientY,moved:false}; pic.setPointerCapture(e.pointerId);
    };
    pic.onpointermove=e=>{
      if (!drag||drag.id!==e.pointerId) return;
      const dx=drag.x-e.clientX, dy=drag.y-e.clientY;
      if (!drag.moved && Math.abs(dx)+Math.abs(dy)<4) return;
      drag.moved=true; drag.x=e.clientX; drag.y=e.clientY;
      pic.classList.add("moving"); pan(dx/zoom,dy/zoom); queue();
    };
    pic.onpointerup=e=>{
      if (!drag||e.pointerId!==drag.id) return;
      if (!drag.moved) {
        const [x,y]=imageAt(e.offsetX,e.offsetY);
        if (inRange(Math.round(x),Math.round(y))) choose(x,y,false);
      }
      drag=null; pic.classList.remove("moving");
    };
    pic.onlostpointercapture=()=>{drag=null; pic.classList.remove("moving");};
    new ResizeObserver(resize).observe(pic);
  }
  async function start() {
    $("segment").textContent=W.segment;
    document.title="PHerc0814 · "+W.segment+" · Registered surface";
    $("type").textContent=W.example?"EXAMPLE CROP":"FULL SURFACE";
    $("signature").textContent="Bundle "+W.source.slice(0,12);
    $("z").textContent="Z "+fmt(S.z);
    $("col").min=ox; $("col").max=ox+W.width-1;
    $("row").min=oy; $("row").max=oy+W.height-1;
    $("trace").max=S.xy.length-1; $("trace").value=trace;
    $("limits").textContent="Of "+fmt(W.width*W.height)+" raster positions, "+fmt(W.total)+" have model scores. The conservative mask retains "+fmt(W.guarded)+". A missing score is distinct from a score of zero. A zero CT value alone cannot identify blank papyrus.";
    await sectionImage.decode();
    for (const [x,y,r,g,b] of W.checks) {
      const p=await point(x,y);
      if (p[0]!==r||p[1]!==g||p[2]!==b) throw Error("Pixel decode check failed");
    }
    for (const [x,y,valid] of W.edges) {
      if (!!world(x,y,true)!==valid) throw Error("Grid boundary check failed");
    }
    for (let i=0;i<S.xy.length;i++) {
      const x=world(...S.surface[i]), p=S.xy[i], q=[p[0]+S.origin[0],p[1]+S.origin[1],S.z];
      if (!x || x.some((v,j)=>Math.abs(v-q[j])>1e-4)) throw Error("Section registration check failed");
    }
    paintXY(); resize(); bind(); selectMode("surface");
    await inspect();
  }
  start().catch(error);
})();
