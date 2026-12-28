"use strict";
(() => {
  /* SCANNER */
  const get = id => document.getElementById(id);
  const text = (id,val) => {get(id).textContent=val;};
  const source = get("data");
  const {info,words,contrast} = JSON.parse(source.textContent);
  source.remove();
  const values = {};
  for (const [k,v] of Object.entries(words)) {
    const raw = atob(v), data = Uint8Array.from(raw,c=>c.charCodeAt(0));
    // Retain full precision at scanner coordinates where rounding a float32
    // approximation to two decimals can choose an adjacent hundredth.
    values[k] = k.endsWith("_residual") ? new Float32Array(data.buffer) : new Float64Array(data.buffer);
    if (values[k].length !== 384*384*(k.endsWith("_xyz")?3:1)) {
      throw new Error("Incomplete exported coordinates");
    }
    delete words[k];
  }
  const N=384, origin=info.origin_yx, node=[get("march"),get("may")];
  const move=info.center.shifted.shift, warp=info.starting_geometry==="r2";
  const signed=(n,d=0)=>(n>0?"+":"")+n.toFixed(d).replace("-","−");
  const pair=v=>v.map(n=>signed(n)).join(", ");
  const clamp=(n,max)=>Math.max(0,Math.min(max,n));
  const options={place:"zero",mode:"raw",zoom:"1"};
  let y=192,x=192,top=0,left=0;
  text("site","Segment " + info.segment + (info.site?" · "+info.site.split("-").pop().toUpperCase():""));
  text("subtitle","Start with "+(warp?"the public R2 transform":"the published paired surfaces")+
    ". Check whether shifting the May view helps you follow the same detail.");
  text("meta","March 20260309142202 · May 20260521123630 · August 20250804134230");
  // Probe the selected neighborhood *after* placement. Use exactly the bins,
  // local mean and 64-point symmetric Hann taper in location_score.features.
  // Compute just the required half-plane by separable sums.
  function neighborhood(){
    const n=64, tau=Math.PI*2;
    const h=Array.from({length:n},(_,i)=>.5-.5*Math.cos(tau*i/(n-1)));
    const axes=[];
    for(let k=0;k<=18;k++){
      const c=new Float64Array(n),s=new Float64Array(n);
      for(let j=0;j<n;j++){
        const a=tau*k*j/n;
        c[j]=h[j]*Math.cos(a);
        s[j]=-h[j]*Math.sin(a);
      }
      axes.push({c,s});
    }
    const bins=[];
    for(let k=0;k<=18;k++){
      const col=[];
      for(let l=-18;l<=18;l++){
        const radius=Math.hypot(k,l)/n;
        if((k===0&&l<=0)||radius<2/n||radius>.29) continue;
        const band=radius<=.10?"low":Math.max(k,Math.abs(l))<12?"middle":"high";
        col.push({axis:axes[Math.abs(l)],sign:l<0?-1:1,band});
      }
      bins.push(col);
    }
    function spectrum(im,r,c){
      const bands={high:[],middle:[],low:[]};
      let m=0,lo=Infinity,hi=-Infinity;
      for(let j=0;j<n;j++)for(let i=0;i<n;i++){
        const val=im[(r+j)*N+c+i];
        m+=val;lo=Math.min(lo,val);hi=Math.max(hi,val);
      }
      m/=n*n;
      if(lo===hi)return bands;
      const re=new Float64Array(n),ii=new Float64Array(n);
      for(let k=0;k<bins.length;k++){
        const horiz=axes[k];
        for(let j=0;j<n;j++){
          const base=(r+j)*N+c;
          let a=0,b=0;
          for(let i=0;i<n;i++){
            const t=im[base+i]-m;
            a+=t*horiz.c[i];b+=t*horiz.s[i];
          }
          re[j]=a;ii[j]=b;
        }
        for(const {axis,sign,band} of bins[k]){
          let a=0,b=0;
          for(let j=0;j<n;j++){
            const u=axis.c[j],v=axis.s[j]*sign;
            a+=re[j]*u-ii[j]*v;
            b+=re[j]*v+ii[j]*u;
          }
          bands[band].push(a,b);
        }
      }
      return bands;
    }
    function agree(a,b){
      let dot=0,aa=0,bb=0;
      if(a.length!==b.length)return null;
      for(let j=0;j<a.length;j++){
        dot+=a[j]*b[j];aa+=a[j]*a[j];bb+=b[j]*b[j];
      }
      return aa>0&&bb>0?dot/Math.sqrt(aa*bb):null;
    }
    return function(original,baseline,candidate,r,c){
      const march=spectrum(original,r,c),out={};
      for(const [key,im] of [["zero",baseline],["shifted",candidate]]){
        const may=spectrum(im,r,c);
        out[key]={};
        for(const band of Object.keys(march))out[key][band]=agree(march[band],may[band]);
      }
      return out;
    };
  }
  const scoreAt=neighborhood();
  const baseline=warp?"R2 start":"Mesh start";
  text("baseline",baseline);
  for(const label of document.querySelectorAll("th.start"))label.textContent=baseline;
  text("method","Perimeter fit "+info.perimeter.score.toFixed(3)+" at row, column "+pair(move)+
    ". The next choice "+pair(info.perimeter.runner_up)+" trails by "+info.perimeter.margin.toFixed(5)+
    ". Broad features alone suggest "+pair(info.center.low_only.shift)+".");
  for (const message of info.warnings){
    const li=document.createElement("li");li.textContent=message;get("alerts").append(li);
  }
  function metrics(id,scores){
    get(id).replaceChildren();
    for(const [band,name] of [["high","Fine"],["middle","Mid"],["low","Broad"]]){
      const a=scores.zero[band],b=scores.shifted[band];
      const tr=document.createElement("tr");
      [name,a===null?"—":a.toFixed(3),b===null?"—":b.toFixed(3),
          a===null||b===null?"—":signed(b-a,3)].forEach((value,i)=>{
        const cell=document.createElement(i===0?"th":"td");
        cell.textContent=value;
        if(!i)cell.scope="row";
        if(i===3&&a!==null&&b!==null&&b<a)cell.className="loss";
        tr.append(cell);
      });
      get(id).append(tr);
    }
  }
  metrics("metrics",info.center);
  let region=-1;
  function local(){
    const r=clamp(y-32,N-64),c=clamp(x-32,N-64),key=r*N+c;
    if(region!==key){
      const v=scoreAt(values.march,values.may_zero,values.may_shifted,r,c);
      metrics("near",v);
      text("area","Rows "+(r+origin[0])+"–"+(r+origin[0]+63)+", columns "+(c+origin[1])+"–"+(c+origin[1]+63)+".");
      const a=v.zero.high,b=v.shifted.high,all=info.center.shifted.high-info.center.zero.high;
      const diff=a===null||b===null?null:b-a;
      text("note",diff===null?"No measurable fine texture here.":diff*all<0?
        (diff<0?"Fine agreement falls here even though it rises across the patch.":
         "Fine agreement rises here even though it falls across the patch."):
        diff<0?"Fine detail agrees less near this point after the move.":
        diff>0?"Fine detail agrees more near this point after the move.":"Fine detail is unchanged here.");
      region=key;
    }
    return [r,c];
  }

  const planes=new Map();
  function bitmap(key,mode){
    const id=key+mode;
    if(planes.has(id))return planes.get(id);
    const raw=values[key],signal=values[key+"_residual"],ref=values.march_residual;
    const c=document.createElement("canvas");c.width=N;c.height=N;
    const ctx=c.getContext("2d"),im=ctx.createImageData(N,N);
    const encode=z=>clamp(127.5+127.5*z/contrast,255);
    for(let i=0;i<raw.length;i++){
      const channel=mode==="raw"?raw[i]:encode(signal[i]);
      im.data[4*i]=mode==="color"?encode(ref[i]):channel;
      im.data[4*i+1]=channel;
      im.data[4*i+2]=channel;
      im.data[4*i+3]=255;
    }
    ctx.putImageData(im,0,0);
    planes.set(id,c);
    return c;
  }
  function draw(canvas,key,mode,zoom){
    const ctx=canvas.getContext("2d",{alpha:false});
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(bitmap(key,mode),left,top,N/zoom,N/zoom,0,0,N,N);
    if(get("showfield").checked){
      const [r,c]=local();
      ctx.save();
      for(const [w,color] of [[3,"rgba(0,0,0,.8)"],[1,"#e8e4a5"]]){
        ctx.lineWidth=w;ctx.strokeStyle=color;
        ctx.strokeRect((c-left)*zoom+.5,(r-top)*zoom+.5,64*zoom-1,64*zoom-1);
      }
      ctx.restore();
    }
    const u=Math.floor((x-left+.5)*zoom)+.5,v=Math.floor((y-top+.5)*zoom)+.5;
    for(const [n,c] of [[3,"rgba(0,0,0,.84)"],[1,"#ffdf78"]]){
      ctx.lineWidth=n;ctx.strokeStyle=c;ctx.beginPath();
      for(const s of [-1,1]){
        ctx.moveTo(u+5*s,v);ctx.lineTo(u+17*s,v);
        ctx.moveTo(u,v+5*s);ctx.lineTo(u,v+17*s);
      }
      ctx.stroke();
    }
  }
  function refresh(announce=false){
    const zoom=Number(options.zoom),width=N/zoom;
    const other=options.place==="shifted"?"may_shifted":"may_zero";
    const shift=options.place==="shifted"?move:[0,0];
    const overlay=options.mode==="color";
    const detail=options.mode!=="raw",i=y*N+x;
    for(const [key,value] of Object.entries(options)){
      get(key).querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b.value===value)));
    }
    local();
    document.querySelectorAll("th,td").forEach(c=>{
      c.classList.toggle("active",c.cellIndex===(options.place==="shifted"?2:1));
    });
    draw(node[0],"march",detail?"fine":"raw",zoom);
    draw(node[1],other,options.mode,zoom);
    text("ma","CT "+values.march[i].toFixed(2));
    text("mb","CT "+values[other][i].toFixed(2));
    text("other",overlay?"March + May":"May · L1");
    text("yx",[y+origin[0],x+origin[1]].join(", "));
    text("delta","Row, col "+pair(shift));
    text("chart","Fixed chart");
    text("scale",width+" px · nominal "+(width*2.399).toFixed(1)+" µm");
    const notes={raw:"Same 0–255 gray scale. Both use the 2.399 µm March chart grid.",
      fine:"Fine texture after subtracting a 1.5 px Gaussian blur. Both views use the same contrast.",
      color:"Right image combines March in red and May in cyan. Gray indicates similar detail. Colors have no ink meaning."};
    text("caption",notes[options.mode]);
    for(const [label,key] of [["a","march"],["b",other],["c","august"]]){
      const numbers=values[key+"_xyz"].subarray(i*3,i*3+3);
      text(label,Array.from(numbers,n=>n.toFixed(2)).join(", "));
      const scan = key.startsWith("may_") ? "may" : key;
      if(scan==="may") {
        const method = options.place==="shifted" ? "fitted" : warp ? "R2" : "mesh";
        get("ct-may").firstChild.nodeValue = "May CT ("+method+") ";
      }
      updateScanner(scan,numbers,scan==="may" ? get("ct-may").textContent : scan+" CT");
    }
    if(announce)text("announce","March "+get("yx").textContent+". May XYZ "+get("b").textContent+
                             ". Shift "+pair(shift));
  }
  function center(){
    const z=Number(options.zoom),w=N/z;
    top=clamp(y-w/2,N-w);left=clamp(x-w/2,N-w);
  }
  for(const k of Object.keys(options)){
    get(k).querySelectorAll("button").forEach(b=>b.addEventListener("click",()=>{
      options[k]=b.value;
      if(k==="zoom")center();
      refresh(k==="place");
    }));
  }
  for(const canvas of node){
    canvas.addEventListener("click",e=>{
      const r=canvas.getBoundingClientRect(),width=N/Number(options.zoom);
      x=left+clamp(Math.floor(width*(e.clientX-r.left)/r.width),width-1);
      y=top+clamp(Math.floor(width*(e.clientY-r.top)/r.height),width-1);
      refresh(true);
    });
    canvas.addEventListener("keydown",e=>{
      if(e.altKey||e.ctrlKey||e.metaKey)return;
      if(e.key===" "){
        e.preventDefault();
        if(!e.repeat){options.place=options.place==="zero"?"shifted":"zero";refresh(true);}
        return;
      }
      const step={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];
      if(!step)return;
      e.preventDefault();
      const f=e.shiftKey?10:1,width=N/Number(options.zoom);
      y=clamp(y+f*step[0],N-1);
      x=clamp(x+f*step[1],N-1);
      if(y<top||y>=top+width||x<left||x>=left+width)center();
      refresh(true);
    });
  }
  get("showfield").addEventListener("change",()=>refresh());
  get("reset").addEventListener("click",()=>{x=y=192;center();refresh(true);});
  refresh();
})();
