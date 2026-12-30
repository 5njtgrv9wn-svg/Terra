"use strict";
// Offline, display-only reader. No network requests or external dependencies.
const by = id => document.getElementById(id);
const DATA = JSON.parse(by("data").textContent);
by("data").remove();
const scene = by("scene"), chart = by("chart");
const text = (id, v) => by(id).textContent = v;
const css = name => getComputedStyle(document.documentElement).getPropertyValue("--"+name);
const clamp = (x,lo=0,hi=1) => Math.max(lo,Math.min(x,hi));
const fmt = x => Math.abs(x)<1e-15 ? "0" : (Math.abs(x)>9999 || Math.abs(x)<.001 ? x.toExponential(2) : Number(x.toPrecision(4)).toString());
const shown = (id,v) => {by(id).hidden=!v};
const count = n => n.toLocaleString("en-US");
function options(id, rows) {
  let select=by(id);
  select.replaceChildren(...rows.map((v,i)=>new Option(v,String(i))));
  select.selectedIndex=0;
}
function problem(e) {
  shown("busy",false); shown("error",true); text("error","Cannot display this result. "+e.message);
}
const colors=[[28,53,97],[32,107,153],[39,156,163],[116,197,143],[234,217,110],[247,150,72],[205,64,44]];
const diverge=[[42,79,160],[54,151,204],[158,214,223],[246,245,234],[244,188,135],[222,107,78],[138,37,64]];
function color(t,palette=colors) {
  let f=clamp(t)*(palette.length-1), j=Math.min(Math.floor(f),palette.length-2);
  return palette[j].map((v,i)=>Math.round(v+(f-j)*(palette[j+1][i]-v)));
}
function gradient(pal) {
  return "linear-gradient(to right,"+pal.map(v=>"rgb("+v.join(",")+")").join(",")+")";
}
async function inflate(v) {
  if (!v || typeof v!=="object" || ArrayBuffer.isView(v)) return;
  if (v.z && v.type && v.shape) {
    const raw=Uint8Array.from(atob(v.z), c=>c.charCodeAt(0));
    const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream("deflate"));
    const buf=await new Response(stream).arrayBuffer();
    v.data=new ({f:Float32Array,i:Int32Array,u:Uint32Array})[v.type](buf);
    if (v.data.length!==v.shape.reduce((a,b)=>a*b,1)) throw new Error("Incomplete field");
    delete v.z;
  } else {
    await Promise.all(Object.values(v).map(inflate));
  }
}
let model, frame=0, selected=-1, angle, elevation, zoom=1, flow=false, pick, running=false;
let paintQueued=false,generation=0, drag=null, chartX, flowPick=null;
function configureSurface(canvas) {
  const scale=Math.min(window.devicePixelRatio||1,2);
  let w=Math.round(canvas.clientWidth*scale),h=Math.round(canvas.clientHeight*scale);
  if (canvas.width!==w || canvas.height!==h) { canvas.width=w;canvas.height=h }
  const ctx=canvas.getContext("2d");
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,w,h);
  return {ctx,w,h,scale};
}
function home() {
  angle=model.sheet ? 1.07 : model.kind.includes("wing") ? .92 : .43;
  elevation=model.sheet ? .78 : model.kind.includes("wing") || model.kind==="solid-design" ? .62 : .32;
  zoom=1; selected=-1; queue();
}
function isTube(){return ["tube","sleeve-design","crossflow"].includes(model.kind)}
function camera(x,y,z) {
  if(isTube()) [x,y,z]=[z,x,y];
  let c=Math.cos(angle),s=Math.sin(angle),p=Math.sin(elevation),q=Math.cos(elevation);
  return [c*x+s*y, p*(s*x-c*y)-q*z, q*(s*x-c*y)+p*z];
}
const regionKeys=["", "retained", "removed", "restored"];
const regionRGB=[[0,0,0],[139,165,183],[224,107,45],[0,151,116]];
function regionName(m,id){
  return (m.priorIDs?["Absent in both","Retained","Removed","Restored"]:["","In cut","Outside cut"])[id];
}
function prepareDesign(m){
  const previous=new Uint8Array(m.n);
  if(m.priorIDs)m.priorIDs.data.forEach(i=>previous[i]=1);else previous.fill(1);
  m.binary=new Uint8Array(m.n);
  m.compact=new Int32Array(m.n);m.compact.fill(-1);
  m.binaryIDs.data.forEach((i,j)=>{m.binary[i]=1;m.compact[i]=j});
  m.region=new Uint8Array(m.n);
  m.counts=[0,0,0,0];
  for(let i=0;i<m.n;i++){
    const k=m.binary[i]?(previous[i]?1:3):(previous[i]?2:0);
    m.region[i]=k;m.counts[k]++;
  }
  m.energy=m.fields.find(f=>f.role==="energy")?.values.data;
  m.stress=m.fields.find(f=>f.role==="stress")?.values.data;
}
function regionEnabled(k){
  return k&&by(regionKeys[k]).getAttribute("aria-pressed")==="true";
}
function initDesign(m){
  shown("sequence",m.design);
  shown("findCell",m.design||!!m.peakState);
  shown("jumpPeak",!!m.peakState);shown("missingCell",false);
  if(m.peakState){
    by("cellID").removeAttribute("max");
    by("cellID").value="";
  }
  shown("paired",m.flowCase!=null||m.designCase!=null);by("paired").disabled=false;
  text("paired",m.design?"Coupled run":"Design");
  text("historyLabel",m.design?"Fractional history":"History");
  shown("cellHint",false);
  if(!m.design)return;
  const base=m.previousCase!=null?DATA.models[m.previousCase].name:m.priorIDs?"Seed cut":"Full envelope";
  text("compare",base+" → "+m.name);
  shown("navigate",m.previousCase!=null||m.nextCase!=null);
  by("previous").disabled=m.previousCase==null;
  by("next").disabled=m.nextCase==null;
  by("cellID").max=m.n-1;by("cellID").value="";
  for(let k=1;k<=3;k++){
    const id=regionKeys[k], b=by(id);
    shown(id,k!==3||!!m.priorIDs);
    b.style.setProperty("--dot","rgb("+regionRGB[k].join(",")+")");
    b.setAttribute("aria-pressed","true");b.disabled=!m.counts[k];
    text(id,(regionName(m,k)||"")+" "+count(m.counts[k]));
  }
  options("loadCase",["All loads",...(m.loadLabels||[])]);
}
function alongSpan() {
  angle=0;elevation=0;zoom=1;selected=-1;by("spanAll").checked=false;
  queue();
}
function selectField(){
  const m=model, field=(flow&&m.flow?m.flow.fields:m.fields)[+by("field").value];
  const fraction=m.design&&!(field.binary||field.changes);
  shown("changes",!!field.changes);
  shown("densityBar",fraction);
  shown("loadGroup",!!field.cases);
  if(field.cases)by("loadCase").options[0].text=field.role==="stress"?"All loads · peak":"All loads · mean";
  const chamber=field.chamber==null?null:m.flow.chambers[field.chamber];
  shown("chamberGroup",!!chamber);
  shown("wallChoice",flow&&!chamber&&!!m.flow?.wallSections);
  if(chamber){
    const station=by("chamberStation");
    station.max=chamber.y.length-1;
    station.value=chamber.position??Math.floor(chamber.y.length/2);
    station.disabled=chamber.y.length===1;
  }
  shown("timeline",m.times.length>1&&(!m.design||fraction));
  if(!m.design)shown("cellHint",false);
  shown("spanGroup",!!field.section);
  by("clipText").parentElement.hidden=!!m.sheet||!!field.section;
  by("clip").parentElement.hidden=!!m.sheet||!!field.section;
  if(field.section){
    if(!m.showSection)alongSpan();
    by("spanStation").max=m.sections.y.length-1;
    if(!m.peakState){
      if(by("quantity").options.length===m.series.length)
        by("quantity").add(new Option("Elastic section total","-1"));
      by("quantity").value="-1";
    }
  } else if(by("quantity").lastElementChild?.value==="-1"){
    by("quantity").lastElementChild.remove();
    if(by("quantity").selectedIndex<0)by("quantity").selectedIndex=0;
    if(m.showSection)home();
  }
  m.showSection=!!field.section;
}
function jump(index){
  if(index==null)return;
  const original=selected<0?-1:model.originalCells?.data[selected]??selected;
  const view={original,angle,elevation,zoom,clip:by("clip").value,axis:by("direction").selectedIndex,
    field:model.design?model.fields[+by("field").value].label:null,regions:regionKeys.map((_,k)=>!!regionEnabled(k))};
  by("run").value=index;
  loadCase(index,view).catch(problem);
}
function prepare(m) {
  let lo=[Infinity,Infinity,Infinity],hi=lo.map(v=>-v);
  let pts=m.points.data;
  for(let i=0;i<pts.length;i++) {
    let j=i%3;
    lo[j]=Math.min(lo[j],pts[i]);hi[j]=Math.max(hi[j],pts[i]);
  }
  m.center=lo.map((v,j)=>(v+hi[j])/2);
  m.span=hi.map((v,j)=>v-lo[j]); m.lo=lo;
  m.n=m.cells.shape[0];
  m.sheet=m.kind==="vortex"||m.kind==="square-flag"||m.kind==="plunge";
  const corners=m.sheet?4:8;
  m.middle=new Float32Array(3*m.n);
  for(let k=0;k<m.n;k++)for(let j=0;j<corners;j++)for(let i=0;i<3;i++)
    m.middle[3*k+i]+=pts[m.cells.data[k*corners+j]*3+i]/corners;
  if(m.design)prepareDesign(m);
  for(let field of m.fields) {
    if(field.changes||field.geometry)continue;
    let max=0;
    for(let x of field.values.data) max=Math.max(max,Math.abs(x));
    field.max=m.design&&!field.binary?1:max;
  }
  m.ready=true;
}
function closest(t,times) {
  let k=0;
  for(let i=1;i<times.length;i++)if(Math.abs(times[i]-t)<Math.abs(times[k]-t)) k=i;
  return k;
}
function mode(v) {
  flow=v; selected=-1; flowPick=null;
  by("solid").setAttribute("aria-pressed",String(!v));
  by("fluid").setAttribute("aria-pressed",String(v));
  shown("clipGroup",!v);shown("home",!v);
  shown("scaleBar",!v&&!!model.u);
  let fields=flow&&model.flow?model.flow.fields:model.fields;
  options("field",fields.map(f=>f.label));
  shown("fieldGroup",!flow||!!model.flow);
  if(model.design)by("field").selectedIndex=fields.length-(model.priorIDs||model.nextCase!=null?1:2);
  selectField();
  text("axisHint",v?"Select a location to inspect the sampled flow.":model.sheet?
    "Drag to rotate, scroll to zoom, click a panel to inspect.":"Drag to rotate, scroll to zoom, click to inspect.");
  scene.style.cursor=flow?"crosshair":"grab";
  queue();
}
function setFrame(k) {
  frame=clamp(k,0,model.times.length-1);
  if(model.design&&frame!==model.times.length-1) {
    by("field").selectedIndex=0;selectField();
  }
  by("step").value=frame;
  queue();
}
async function loadCase(i,view=null) {
  stop();
  const n=++generation, m=DATA.models[i];
  shown("busy",true); shown("app",false); shown("error",false);
  if(!m.ready) { await inflate(m); prepare(m) }
  if(n!==generation)return;
  model=m;
  shown("app",true);shown("busy",false);
  text("title",m.title);
  text("description",m.description||count(m.points.shape[0])+" nodes · "+count(m.n)+" Hex8 elements");
  scene.setAttribute("aria-label",m.sheet?"Interactive three-dimensional panel surface":"Interactive three-dimensional finite element mesh");
  // A lifting sheet has no interior. Keep the edge toggle in the same group.
  by("clipText").parentElement.hidden=m.sheet;
  by("clip").parentElement.hidden=m.sheet;
  by("edges").parentElement.lastChild.textContent=m.sheet?" Panel edges":" Element edges";
  text("material",m.material);text("condition",m.condition);
  let facts=by("facts");facts.replaceChildren();
  for(let [k,v] of m.facts){
    const row=document.createElement("div");row.className="spread item";
    let val=document.createElement("strong");val.textContent=v;
    row.append(k,val);facts.append(row);
  }
  const hasFluid=m.flow||m.pressure||m.velocity;
  shown("solid",hasFluid);shown("fluid",hasFluid);
  by("step").max=m.times.length-1;shown("timeline",m.times.length>1);
  by("clip").value=0;by("direction").selectedIndex=isTube()?1:2;
  by("spanStation").value=0;by("spanAll").checked=false;
  by("fluidWall").checked=true;initDesign(m);
  by("density").value=.32;
  by("scale").disabled=m.kind==="pitch";
  by("scale").value=m.kind==="pitch"?0:clamp(Math.log10(.065*Math.max(...m.span)/(m.peakMovement||1)),0,6);
  options("quantity",m.series.map(s=>s.title));shown("plotPanel",m.series.length);
  text("foot",m.design?
    "Changes compare physical cuts by original cell ID. The full envelope is the reference when no prior cut is available. Static fields use the final load cases on the cut solid. The loading can change between designs. Select the chart or Material fraction to inspect optimization updates."+
      (m.recoveredFields?" Static fields were recomputed from the archived loads.":""):
    m.kind==="plunge"?
    "The root follows a prescribed translation. Relative displacement subtracts that translation. The water slice shows the moving centre surface at midspan, at physical scale. The chart includes work done by the water and by the support.":
    m.kind==="square-flag"?
    "The free sheet rotates at its pinned leading edge. The dark curve follows the material centre line in the midspan flow slice at physical scale. Plate fields are panel values. A completed simulation can still miss the published flapping cycle.":
    m.kind==="blade"?
    "The flow slice shows a blade clamped at its base. The structural view shows the moving sections of a bending strip. Bending energy is integrated over each segment. Flow values at sites inside the blade are masked.":
    m.kind==="flag-dynamic"?
    "The channel shows the flow past the cylinder and the current beam. The structural view shows beam motion. The time history includes startup and the field snapshots cover the final interval.":
    m.kind==="flag"?
    "The channel shows the final steady state. The history follows convergence in blocks of flow steps. The structural view shows the beam alone.":
    m.kind==="pitch"?
    "Rotation is shown at physical scale. Power is positive when the air drives the wing. The flow uses the current orientation. Mean lift and drag cover the second half of the record.":
    m.kind==="beam-wing"&&m.beamMotion==="rotating"?
    "An inextensible beam carries a rotating skin. Each section has a bending moment and a torque. The model allows planar bending and twist. The geometric cells do not resolve material stress. Use 1× motion to inspect the actual section shape.":
    m.kind==="beam-wing"?
    "The skin follows a bending and twisting beam. Signed moments and torque apply to each whole section. The geometric cells do not resolve material stress. Magnification applies to the structure only. Check that rotations remain small before interpreting growth.":
    m.kind==="rigid-wing"?
    "The wing is fixed. The surface view shows nodal reaction magnitudes averaged over the eight nodes of each cell. The means at right cover the last quarter of the run.":
    m.sheet?
    "This linear lifting surface uses a planar wake, independent of ASTRA LES. Positive pressure difference gives upward lift. Panel displacement averages the four corners. Motion scale affects only the geometry. The chart shows the recorded release. Pole and neutral values come from the linear stability calculation.":
    m.kind==="wing"&&m.flow?.chambers?
    "Choose Flow and a chamber field to inspect the inner fluid at a span station. ASTRA shows occupied lattice sites. Acoustic pressure is averaged over each reference cell. Switching fields keeps the same saved time. The solid view alone magnifies motion.":
    m.peakState?
    "All structural fields and loads show the accepted step of maximum stress. Fields labelled over all steps and Step of cell peak summarize the full record. The chart cursor marks this state. Nodal forces averaged at cell corners cannot be added as cell resultants.":
    m.kind==="wing"&&m.envelope?
    "The full-run peak map uses each cell’s own peak step. The critical stress field is simultaneous at step "+m.envelope.stress_step+". These maps stay fixed as the geometry moves through the saved snapshots.":
    m.kind==="wing"?
    "Each snapshot pairs a converged structural state with its physical-time flow. Motion scale affects the structure view only. The midspan slice uses physical displacements. Sustained inlet forcing can drive vibration without flutter.":
    m.kind==="crossflow"&&m.flow.fields.some(f=>f.bore)?
    "Choose Flow to switch between the exterior gas and the interior liquid. The two pressure cuts in the liquid use the reference mesh. The cross section subtracts its area-weighted mean.":
    m.kind==="crossflow"?
    "This clamped pipe span repeats along the axis. The slice shows the outer gas. The bore-pressure history comes from a separate liquid model coupled to the same elastic wall.":
    m.kind==="tube"?
    "The structure is three-dimensional. The two independent acoustic flow models resolve axial waves with section-averaged pressure. The chart cursor follows the stored snapshots.":
    m.kind==="sandwich"?
    "Two independent fluid grids exchange shear with the elastic layer. The outer plate moves. The inner plate stays fixed. Fields cover the last cycle while the history includes startup.":
    "Values are computed on the reference mesh. A section cut exposes internal load paths. Peak von Mises is the largest of the eight sampled values in each element.");
  mode(m.kind==="rigid-wing"||m.kind==="pitch"||m.kind.startsWith("flag"));home();
  let initial=m.times.length-1;
  if(m.u && m.times.length>1) {
    let peak=0;
    m.fields[0].values.data.forEach((x,j)=>{
      const value=m.sheet?Math.abs(x):x;
      if(value>peak){peak=value;initial=Math.floor(j/m.n)}
    });
  }
  if(view){
    angle=view.angle;elevation=view.elevation;zoom=view.zoom;
    by("clip").value=view.clip;by("direction").selectedIndex=view.axis;
    if(view.original>=0)selected=m.originalCells?m.originalCells.data.indexOf(view.original):view.original;
    if(m.design&&view.field){
      const j=m.fields.findIndex(f=>f.label===view.field);
      if(j>=0)by("field").selectedIndex=j;
      if(view.regions.some((v,k)=>v&&m.counts[k]))for(let k=1;k<=3;k++)
        by(regionKeys[k]).setAttribute("aria-pressed",String(view.regions[k]));
      selectField();
    }
  }
  if(m.peakState&&!view)selected=m.originalCells.data.indexOf(m.peakState.stress_cell_id);
  setFrame(initial);
}
function legend(label,unit,max,div=false,root=true) {
  shown("legend",true);
  text("legendTitle",label+(unit?" · "+unit:"")+(root?" · √ scale":""));
  by("line").style.background=gradient(div?diverge:colors);
  text("low",div?fmt(-max):"0");
  text("middle",div?"0":fmt(root?.25*max:.5*max));
  text("high",fmt(max));
}

// A depth buffer for exposed Hex8 faces or a two-sided quadrilateral sheet.
// Picking and display share the same pixels on a 2D canvas without WebGL.
function raster(ctx,w,h,scale,points,visible,field,values,limit,highlight) {
  const m=model;
  const image=ctx.createImageData(w,h),pixels=image.data,depth=new Float32Array(w*h);
  depth.fill(-Infinity);
  pick=new Int32Array(w*h);pick.fill(-1);
  let lines=by("edges").checked;
  function triangle(A,B,C,id,fill) {
    const a=points[A],b=points[B],c=points[C];
    const muted=field.changes&&highlight&&values[id]===1&&id!==selected;
    const layer=(m.design||m.originalCells)&&id===selected?2:field.changes&&values[id]>1?1:0;
    const z0=a[2]+layer*12*(w+h);
    const x0=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0])));
    const x1=Math.min(w-1,Math.ceil(Math.max(a[0],b[0],c[0])));
    const y0=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1])));
    const y1=Math.min(h-1,Math.ceil(Math.max(a[1],b[1],c[1])));
    let u=b[0]-a[0],v=b[1]-a[1],r=c[0]-a[0],s=c[1]-a[1],
        p=b[2]-a[2],q=c[2]-a[2];
    let det=u*s-r*v;
    if(Math.abs(det)<1e-8)return;
    let light=m.sheet?1:.80+.20*Math.abs(det)/Math.hypot(det,v*q-p*s,p*r-u*q);
    let inv=1/det, edge=.4*scale;
    let outer=lines?edge*Math.hypot(u-r,v-s)*Math.abs(inv):0,
        near=lines?edge*Math.hypot(u,v)*Math.abs(inv):0;
    for(let y=y0;y<=y1;y++){
      const dy=y+.5-a[1];
      for(let x=x0;x<=x1;x++){
        const dx=x+.5-a[0];
        const m1=(dx*s-dy*r)*inv,m2=(u*dy-v*dx)*inv,m0=1-m1-m2;
        if(m1<0||m2<0||m0<0)continue;
        const i=y*w+x,z=z0+m1*p+m2*q;
        if(z<depth[i])continue;
        depth[i]=z;pick[i]=id;
        const shade=light*((m0<outer||m2<near)?.60:1);
        pixels[i*4]=fill[0]*shade;pixels[i*4+1]=fill[1]*shade;pixels[i*4+2]=fill[2]*shade;pixels[i*4+3]=muted?99:255;
      }
    }
  }
  const ids=m.cells.data;
  for(let i=0;i<m.n;i++)if(visible[i]){
    const t=values[i]/(limit||1);
    const fill=i===selected?[247,82,155]:field.changes?regionRGB[values[i]]:field.geometry?[43,151,144]:field.diverging?color(.5+.5*t,diverge):color(m.design&&!field.binary?t:Math.sqrt(t));
    if(m.sheet){
      const j=4*i;
      triangle(ids[j],ids[j+1],ids[j+2],i,fill);
      triangle(ids[j+2],ids[j+3],ids[j],i,fill);
      continue;
    }
    for(let f=0;f<6;f++){
      const j=m.neighbor.data[6*i+f];
      if(j>=0&&visible[j]&&!((m.design||m.originalCells)&&i===selected)&&
          !(field.changes&&values[i]>1&&values[i]!==values[j]))continue;
      const side=DATA.sides[f], a=ids[8*i+side[0]],b=ids[8*i+side[1]],
            c=ids[8*i+side[2]],d=ids[8*i+side[3]];
      triangle(a,b,c,i,fill);triangle(c,d,a,i,fill);
    }
  }
  ctx.putImageData(image,0,0);
}
function drawSolid() {
  const m=model,field=m.fields[+by("field").value];
  const {ctx,w,h,scale}=configureSurface(scene);
  const abc=by("direction").selectedIndex, clip=m.sheet||field.section?0:+by("clip").value/100;
  const station=+by("spanStation").value;
  const isolate=field.section&&!by("spanAll").checked;
  if(field.section)by("spanStation").disabled=!isolate;
  const factor=m.design?0:10**(+by("scale").value);
  const cutoff=+by("density").value;
  const positions=m.points.data,move=m.u?.data;
  const load=field.cases?by("loadCase").selectedIndex-1:-1;
  const values=field.changes?m.region:field.geometry?m.binary:load>=0?field.cases.data.subarray(load*m.n,(load+1)*m.n):
    field.binary?field.values.data:field.values.data.subarray(frame*m.n,(frame+1)*m.n);
  let limit=field.bounds?field.bounds[load>=0?1:0]:field.max;
  text("factor",fmt(factor)+"×");text("level",cutoff.toFixed(2));
  text("clipText",Math.round(100*clip)+"%");
  const visible=new Uint8Array(m.n);
  const regions=field.changes?[false,regionEnabled(1),regionEnabled(2),regionEnabled(3)]:null;
  let peak=-1,peakID=-1,active=0,highlight=0;
  for(let i=0;i<m.n;i++){
    const inside=isolate?m.sections.station.data[i]===station:(!clip||m.middle[3*i+abc]<=m.lo[abc]+m.span[abc]*(1-clip));
    const included=!m.design||(regions?regions[m.region[i]]:field.binary?m.binary[i]:values[i]>=cutoff);
    if(inside&&included){
      visible[i]=1;active++;
      if(regions&&m.region[i]>1)highlight++;
      if(Math.abs(values[i])>peak){peak=Math.abs(values[i]);peakID=i}
    }
  }
  let pts=[],width=0,height=0;
  if(isolate)limit=peak>0?peak:1;
  const y0=isolate?m.sections.y[station]*.001:0;
  const y1=isolate?(m.sections.y[station+1]!=null?m.sections.y[station+1]*.001:m.lo[1]+m.span[1]):0;
  for(let i=0;i<positions.length;i+=3) {
    const x=[0,1,2].map(j=>positions[i+j]-m.center[j]);
    if(isolate)x[1]=positions[i+1]-.5*(y0+y1);
    const ref=camera(...x);
    if(!isolate||Math.abs(x[1])<=.5*(y1-y0)+1e-6*m.span[1]){
      width=Math.max(width,Math.abs(ref[0])); height=Math.max(height,Math.abs(ref[1]));
    }
    if(move) for(let j=0;j<3;j++) x[j]+=factor*move[frame*positions.length+i+j];
    pts.push(camera(...x));
  }
  const compact=w<540*scale;
  const k=zoom*Math.min(.43*w/width,(compact?.285:.35)*h/height);
  for(let p of pts){p[0]=p[0]*k+w*.50;p[1]=p[1]*k+h*(compact?.43:.465);p[2]*=k}
  if(selected>=m.n||(!m.design&&!visible[selected]))selected=-1;
  raster(ctx,w,h,scale,pts,visible,field,values,limit,highlight);
  if(selected>=0&&m.peakState){
    let x=0,y=0;
    for(let k=8*selected;k<8*selected+8;k++){
      const vertex=pts[m.cells.data[k]];
      x+=vertex[0]/8;y+=vertex[1]/8;
    }
    // Keep a narrow element visible even at the leading or trailing edge.
    ctx.beginPath();ctx.arc(x,y,9*scale,0,2*Math.PI);
    ctx.strokeStyle="#fff";ctx.lineWidth=4*scale;ctx.stroke();
    ctx.strokeStyle="#9c145b";ctx.lineWidth=2*scale;ctx.stroke();
  }
  // Camera triad and a reference axis colour per world direction.
  ctx.lineWidth=1.8*scale;ctx.font=12*scale+"px system-ui";
  for(const [axis,c] of [[0,"#ce6348"],[1,"#20946c"],[2,"#5081cf"]]){
    let a=camera(...[0,1,2].map(j=>+(j===axis)));
    const size=compact?.7:1;
    let ox=w-52*scale*size,oy=h-52*scale*size;
    ctx.strokeStyle=c;ctx.fillStyle=c;ctx.beginPath();ctx.moveTo(ox,oy);
    ctx.lineTo(ox+28*scale*size*a[0],oy+28*scale*size*a[1]);ctx.stroke();
    ctx.fillText("XYZ"[axis],ox+(a[0]*40*size-4)*scale,oy+(a[1]*40*size+4)*scale);
  }
  const i=selected>=0?selected:peakID;
  const original=m.originalCells?.data[i]??i;
  const label=m.sheet?"Panel ":m.design||m.originalCells?"Original cell ":"Cell ";
  const peakLabel=selected<0&&!field.changes&&!field.geometry?(field.diverging?"Peak magnitude · ":"Maximum · "):"";
  text("probeLabel",i<0?"Empty section":peakLabel+(field.resultant?"Whole section":label+count(original)));
  if(m.peakState&&document.activeElement!==by("cellID")&&by("missingCell").hidden){
    by("cellID").value=selected>=0?original:"";
  }
  if(m.design){
    if(document.activeElement!==by("cellID"))by("cellID").value=selected>=0?selected:"";
    const absent=selected>=0&&!m.binary[selected];
    by("paired").disabled=absent; text("paired",absent?"No coupled cell":"Coupled run");
  }
  const state=i<0||!m.design?"":regionName(m,m.region[i]);
  const noValue=m.design&&field.binary&&i>=0&&!m.binary[i];
  text("probeValue",i<0?"—":field.changes||field.geometry||noValue?state:fmt(values[i])+" "+field.unit);
  const material=m.design?(m.binary[i]?m.cutMaterials?.[m.compact[i]]:m.priorMaterials?.[i]):m.cellMaterials?.[i];
  const place=i<0?"":field.resultant?
    "Span station "+fmt(m.middle[3*i+1]*1000)+" mm":m.sheet?
    "x "+fmt(m.middle[3*i])+" m · y "+fmt(m.middle[3*i+1])+" m":
    "Centre ("+[0,1,2].map(j=>fmt(m.middle[3*i+j]*1000)).join(", ")+") mm";
  text("probeLocation",i<0?"Adjust the cut or filter.":
    [material,m.design&&m.protected.data[i]?"Protected":null,place].filter(Boolean).join(" · "));
  if(m.design) {
    const lines=[];
    if(i>=0){
      if(field.binary&&!field.geometry&&!noValue)lines.push(state+(field.role==="stress"&&load<0?" · "+m.loadLabels[m.peakCase.data[i]]:""));
      if(field.changes||field.geometry||noValue){
        if(m.previousEnergy&&(m.region[i]===1||m.region[i]===2))
          lines.push("Prior mean energy "+fmt(m.previousEnergy.data[i])+" J");
        if(m.binary[i]&&m.energy)lines.push("Mean energy "+fmt(m.energy[i])+" J");
        if(m.binary[i]&&m.stress)lines.push("Peak stress "+fmt(m.stress[i])+" Pa · case "+m.peakCase.data[i]);
        if(!m.binary[i])lines.push("No cell in the current cut");
      }
      if(selected>=0&&!visible[i]&&!noValue)lines.push("Outside visible section");
    }
    shown("cellHint",!!lines.length);text("cellHint",lines.join("\n"));
  }
  if(field.section){
    const info=m.sections,j=i<0?station:info.station.data[i],layer=i<0?0:info.layer.data[i];
    const q=frame*info.y.length+j;
    const total=field.section.totals.data[q],part=field.section.layers.data[q*info.layers+layer];
    const unit=" "+field.unit;
    if(!isolate)by("spanStation").value=j;
    text("stationValue",fmt(info.y[j])+" mm");
    const option=by("quantity").lastElementChild;
    if(option?.value==="-1"){
      const title=field.label.split(" contribution")[0]+" total · "+fmt(info.y[j])+" mm";
      if(option.text!==title)option.text=title;
    }
    m.probedStation=j;
    shown("cellHint",i>=0);
    text("cellHint","Layer "+layer+" total   "+fmt(part)+unit+"\nSection "+j+" total   "+fmt(total)+unit);
  }
  text("flag",field.section?(isolate?"Elastic cut · local scale · ":"Elastic contributions · ")+count(active)+" cells":field.changes?
     (!active?"No regions shown":highlight?count(highlight)+(m.priorIDs?" changed":" outside cut")+
        (active>highlight?" · shown through retained material":" · isolated"):
        m.priorIDs&&!m.counts[2]&&!m.counts[3]?"Cut unchanged":count(active)+" retained cells shown"):
     field.geometry?count(active)+" full-material cells":field.binary?count(active)+" cut cells · "+(load<0?field.cases?"all loads":"saved load":m.loadLabels[load])+(field.shared?" · shared scale":""):
     m.design?count(active)+" cells above threshold":!m.u?count(active)+" cells shown":
       "Motion ×"+fmt(factor)+" · "+count(active)+(m.sheet?" panels":" cells"));
  if(!field.changes&&!field.geometry)legend(field.cases&&load<0&&field.role!=="stress"?"Mean "+field.label.toLowerCase():field.label,
    field.unit,limit,!!field.diverging,!field.diverging&&(!m.design||field.binary===true));
  else shown("legend",false);
}
function drawCellSlice(field,ctx,w,h,scale) {
  const chamber=field.chamber==null?null:model.flow.chambers[field.chamber];
  const xy=(chamber?.xz||field.bore).data, a=field.values.data, n=field.values.shape[1], limit=field.limit||1;
  let start=0,end=n;
  if(chamber){
    const station=+by("chamberStation").value;
    chamber.position=station;
    start=chamber.offsets[station];end=chamber.offsets[station+1];
    text("chamberValue",fmt(chamber.y[station])+" mm");
  }
  let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
  for(let i=8*start;i<8*end;i+=2) {
    xmin=Math.min(xmin,xy[i]);xmax=Math.max(xmax,xy[i]);
    ymin=Math.min(ymin,xy[i+1]);ymax=Math.max(ymax,xy[i+1]);
  }
  const unit=Math.min(.83*w/(xmax-xmin),.65*h/(ymax-ymin));
  const X=v=>.5*w+unit*(v-.5*(xmin+xmax));
  const Y=v=>.455*h-unit*(v-.5*(ymin+ymax));
  const face=i=>{
    ctx.beginPath();
    ctx.moveTo(X(xy[8*i]),Y(xy[8*i+1]));
    for(let j=2;j<8;j+=2)ctx.lineTo(X(xy[8*i+j]),Y(xy[8*i+j+1]));
    ctx.closePath();
  };
  let distance=Infinity, sample=-1, mx=0, my=0;
  const k=frame*n, active=chamber?.active?.data;
  for(let i=start;i<end;i++){
    if(active&&!active[k+i])continue;
    let x=0,y=0;
    for(let j=0;j<8;j+=2) {x+=xy[8*i+j]*.25;y+=xy[8*i+j+1]*.25}
    const d=flowPick?Math.hypot(X(x)-flowPick.x,Y(y)-flowPick.y):-Math.abs(a[k+i]);
    if(d<distance){distance=d;sample=i;mx=x;my=y}
    face(i);
    const rgb=field.diverging?color(.5+.5*a[k+i]/limit,diverge):color(a[k+i]/limit);
    ctx.fillStyle="rgb("+rgb.join(",")+")";
    ctx.fill();
    ctx.strokeStyle="rgba(17,46,63,.25)";ctx.lineWidth=.7*scale;ctx.stroke();
  }
  text("flag",chamber?chamber.plane+" · "+chamber.name:field.plane+" · liquid");
  if(sample<0){
    text("probeLabel","No occupied sites");text("probeValue","—");
    text("probeLocation","Choose another station");shown("legend",false);return;
  }
  face(sample);ctx.strokeStyle="#142f40";ctx.lineWidth=1.6*scale;ctx.stroke();
  ctx.font=(12*scale)+"px system-ui";ctx.fillStyle="#183645";ctx.textAlign="center";
  const [x,y]=field.axes;
  ctx.fillText(x+"  ("+fmt(xmin)+" to "+fmt(xmax)+" mm)",w*.5,Y(ymin)+23*scale);
  ctx.save();ctx.translate(X(xmin)-20*scale,.455*h);ctx.rotate(-Math.PI/2);
  ctx.fillText(y+"  ("+fmt(ymin)+" to "+fmt(ymax)+" mm)",0,0);
  ctx.restore();
  text("probeLabel",flowPick?"Selected cell center":"Largest cell magnitude");
  text("probeValue",fmt(a[k+sample])+" "+field.unit);
  text("probeLocation",x+" "+fmt(mx)+" mm · "+y+" "+fmt(my)+" mm");
  legend("99.5% scale",field.unit,limit,field.diverging,false);
}
function drawFlow() {
  const {ctx,w,h,scale} = configureSurface(scene);
  const m=model;
  pick=null;
  if(m.pressure||m.velocity) {
    const profile=m.pressure||m.velocity;
    const n=profile.shape[2],data=profile.data;
    const conversion=m.pressure ? .001 : 1000;
    const units=m.pressure?"kPa":"mm/s";
    const labels=m.pressure?["Bore","Annulus"]:["Inner","Outer"];
    const left=65*scale, right=w-28*scale, top=h*.18,bottom=h*.78;
    let ymax=0;
    for(let p of data) ymax=Math.max(ymax,Math.abs(p));
    const X=j=>left+(right-left)*(m.pressure?(j+.5)/n:j/(n-1));
    const Y=v=>(bottom+top)/2-(bottom-top)*v/(2*(ymax||1));
    ctx.font=scale*12+"px system-ui";ctx.lineWidth=scale;
    for(let i=-2;i<=2;i++){
      let v=ymax*i/2;
      ctx.strokeStyle=css("grid");ctx.beginPath();ctx.moveTo(left,Y(v));ctx.lineTo(right,Y(v));ctx.stroke();
      ctx.textAlign="right";ctx.fillStyle=css("soft");ctx.fillText(fmt(v*conversion),left-8*scale,Y(v)+4*scale);
    }
    ctx.fillText(units,left-8*scale,top-18*scale);
    const px=flowPick===null ? .5 : (flowPick.x-left)/(right-left);
    const j=clamp(m.pressure?Math.floor(px*n):Math.round(px*(n-1)),0,n-1);
    for(let k=0;k<2;k++){
      const idx=2*n*frame+k*n;
      ctx.strokeStyle=k?css("active"):css("green");ctx.fillStyle=ctx.strokeStyle;
      ctx.lineWidth=2.5*scale;ctx.beginPath();ctx.moveTo(X(0),Y(data[idx]));
      for(let i=1;i<n;i++)ctx.lineTo(X(i),Y(data[idx+i]));
      ctx.stroke();ctx.beginPath();ctx.arc(X(j),Y(data[idx+j]),4*scale,0,2*Math.PI);ctx.fill();
      ctx.textAlign=k?"right":"left";
      ctx.fillText(labels[k],k?right:left,top-18*scale);
    }
    ctx.fillStyle=css("soft");ctx.textAlign="center";
    ctx.fillText(m.pressure?"Axial position   ·   inlet to outlet":"Distance from solid face to plate",(right+left)/2,bottom+32*scale);
    text("flag",m.pressure?"Pressure in both flow regions":"Tangential velocity in both fluids");shown("legend",false);
    text("probeLabel",labels[0]+" · "+(m.pressure?"axial cell ":"layer ")+j);
    text("probeValue",fmt(data[2*n*frame+j]*conversion)+" "+units);
    text("probeLocation",labels[1]+" · "+fmt(data[2*n*frame+j+n]*conversion)+" "+units);
    return;
  }
  let flow=m.flow, field=flow.fields[+by("field").value];
  if(field.bore||field.chamber!=null)return drawCellSlice(field,ctx,w,h,scale);
  let [frames,nx,nz]=field.values.shape, a=field.values.data, limit=field.limit||1;
  let unit=Math.min(.92*w/nx,.72*h/nz);
  let left=(w-unit*nx)/2,top=(h*.94-unit*nz)/2;
  let off=document.createElement("canvas");off.width=nx;off.height=nz;
  const small=off.getContext("2d"),img=small.createImageData(nx,nz);
  let k=frame*nx*nz, max=0, idx=0;
  for(let i=0;i<nx;i++)for(let j=0;j<nz;j++){
    let value=a[k+i*nz+j];
    if(Math.abs(value)>max){max=Math.abs(value);idx=i*nz+j}
    let rgb=field.diverging?color(.5+.5*value/limit,diverge):color(value/limit);
    let p=((nz-1-j)*nx+i)*4;
    img.data.set(rgb,p);img.data[p+3]=255;
  }
  small.putImageData(img,0,0);
  ctx.drawImage(off,left,top,nx*unit,nz*unit);
  const pts=m.points.data,displ=m.u?.data;
  function location(id,axis){
    let offset=3*id+axis;
    return (pts[offset]+(displ ? displ[frame*pts.length+offset]:0)-flow.origin[axis])/flow.dx+.5;
  }
  ctx.fillStyle="#223b42";ctx.strokeStyle="#f7faf5";ctx.lineWidth=.75*scale;
  ctx.beginPath();
  const contour=flow.wallSections&&by("fluidWall").checked?
    flow.wallSections[flow.wallSections.length===1?0:frame].data:null;
  const amount=contour?contour.length/2:flow.section[0].length;
  for(let j=0;j<amount;j++){
    let pos=d=>contour?(contour[2*j+(d===0?0:1)]-flow.origin[d])/flow.dx+.5:
      location(flow.section[0][j],d)*(1-flow.blend)+location(flow.section[1][j],d)*flow.blend;
    let x=left+pos(0)*unit,y=top+(nz-pos(flow.axis||2))*unit;
    if(j===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);
  }
  if(flow.openContour){
    ctx.lineCap="round";ctx.lineJoin="round";ctx.lineWidth=4*scale;ctx.stroke();
    ctx.strokeStyle="#153343";ctx.lineWidth=2*scale;ctx.stroke();
  }else{
    ctx.closePath();ctx.fill();ctx.stroke();
  }
  if(flow.cylinder){
    const [x,z,r]=flow.cylinder;
    ctx.beginPath();
    ctx.arc(left+((x-flow.origin[0])/flow.dx+.5)*unit,
            top+(nz-.5-(z-flow.origin[2])/flow.dx)*unit,r*unit/flow.dx,0,2*Math.PI);
    ctx.fill();ctx.stroke();
  }
  if(flowPick){
    let i=clamp(Math.floor((flowPick.x-left)/unit),0,nx-1);
    let j=clamp(nz-1-Math.floor((flowPick.y-top)/unit),0,nz-1);
    idx=i*nz+j;
    ctx.beginPath();ctx.arc(left+(i+.5)*unit,top+(nz-j-.5)*unit,5*scale,0,2*Math.PI);
    ctx.strokeStyle="#182f39";ctx.lineWidth=1.7*scale;ctx.stroke();
  }
  text("probeLabel",flowPick?"Selected sample":"Largest magnitude");
  text("probeValue",fmt(a[k+idx])+" "+field.unit);
  const length=flow.diameter||flow.chord;
  const X=(flow.origin[0]+Math.floor(idx/nz)*flow.dx)/length;
  const Z=(flow.origin[flow.axis||2]+(idx%nz)*flow.dx)/length;
  text("probeLocation",flow.lengthLabel?"x/"+flow.lengthLabel+" "+fmt(X)+" · z/"+flow.lengthLabel+" "+fmt(Z):
    flow.cylinder?"x/D "+fmt(X)+" · z/D "+fmt(Z):
    flow.axis?"x/D "+fmt(X)+" · y/D "+fmt(Z):"x/c "+fmt(X)+" · z/c "+fmt(Z));
  text("flag",flow.openContour?"Material centre line · physical scale":flow.cylinder?"Channel · physical scale":
    "Slice at "+(flow.axis?"z/length ":"y/span ")+fmt(flow.y/flow.span)+" · physical scale"+
    (contour?" · fluid wall":flow.wallSections||flow.structuralOnly?" · structural section":""));
  legend("99.5% scale",field.unit,limit,field.diverging,false);
}
function plot(){
  if(!model.series.length)return;
  let s=model.series[+by("quantity").value];
  if(!s&&model.showSection){
    const field=model.fields[+by("field").value];
    const y=model.times.map((_,k)=>field.section.totals.data[k*model.sections.y.length+model.probedStation]);
    s={time:model.times,y,unit:field.unit};
  }
  if(!s)return;
  const size=configureSurface(chart),ctx=size.ctx,scale=size.scale;
  const w=size.w/scale,h=size.h/scale;
  ctx.scale(scale,scale);
  const x=s.time, t=model.times[frame];
  const maxJ=model.design&&s.unit==="J"?Math.max(...s.y):0;
  const factor=!maxJ||maxJ>=1?1:maxJ>=.001?1e3:maxJ>=1e-6?1e6:1e9;
  const unit=factor===1?s.unit:factor===1e3?"mJ":factor===1e6?"µJ":"nJ";
  const y=factor===1?s.y:s.y.map(v=>v*factor);
  const min=Math.min(...y),max=Math.max(...y),dy=max-min||1;
  // Late design updates can have nearly the same absolute compliance.
  const digits=clamp(Math.ceil(Math.log10(8/dy)),0,10);
  const fmtY=v=>model.design&&max>0&&dy<.01*max?v.toFixed(digits):
    model.sheet&&v!==0&&Math.abs(v)<1e-15?v.toExponential(2):fmt(v);
  ctx.font="12px system-ui";
  const left=Math.max(72,ctx.measureText(fmtY(max)).width+15),right=w-24,top=12,bottom=h-34;
  const start=x[0],end=Math.max(x[x.length-1],model.times[model.times.length-1]);
  const X=v=>left+(right-left)*(v-start)/(end-start||1);
  const Y=v=>bottom-(v-min)/dy*(bottom-top);
  chartX=v=>start+clamp((v-left)/(right-left))*(end-start);
  ctx.font="12px system-ui";
  for(let i=0;i<=4;i++){
    let v=min+i*dy/4;
    ctx.strokeStyle=css("grid");ctx.beginPath();ctx.moveTo(left,Y(v));ctx.lineTo(right,Y(v));ctx.stroke();
    ctx.fillStyle=css("soft");ctx.textAlign="right";ctx.fillText(fmtY(v),left-9,Y(v)+4);
  }
  let ntick=w>650?7:3;
  if(model.design)ntick=Math.min(w>650?5:2,end-start)||1;
  for(let i=0;i<=ntick;i++){
    const v=model.design?Math.round(start+i*(end-start)/ntick):start+i*(end-start)/ntick;
    ctx.fillStyle=css("soft");ctx.textAlign=i===ntick?"right":i===0?"left":"center";
    ctx.fillText(fmt(v)+(i===ntick?" "+(model.design?"updates":model.timeUnit):""),X(v),bottom+22);
  }
  ctx.strokeStyle=css("green");ctx.lineWidth=1.8;
  ctx.beginPath();ctx.moveTo(left,Y(y[0]));
  x.forEach((v,i)=>ctx.lineTo(X(v),Y(y[i])));
  ctx.stroke();
  let j=closest(t,x);
  ctx.strokeStyle=css("active");ctx.beginPath();ctx.moveTo(X(t),top);ctx.lineTo(X(t),bottom);ctx.stroke();
  ctx.fillStyle=css("active");ctx.beginPath();ctx.arc(X(x[j]),Y(y[j]),4.2,0,2*Math.PI);ctx.fill();
  text("readout",fmtY(y[j])+" "+unit);
}
function draw(){
  paintQueued=false;
  if(!model||by("app").hidden)return;
  const t=model.times[frame];
  text("current",model.design?"Update "+t:fmt(t)+" "+model.timeUnit);
  try{if(flow)drawFlow();else drawSolid();plot()}catch(e){problem(e);stop()}
}
function queue(){
  if(!paintQueued){paintQueued=true;requestAnimationFrame(draw)}
}
function stop(){ running=false;text("play","Play") }
let last=0;
function tick(now){
  if(!running)return;
  if(now-last>110){
    setFrame((frame+1)%model.times.length);last=now;
  }
  requestAnimationFrame(tick);
}
by("play").onclick=()=>{if(running){stop();return}running=true;text("play","Pause");requestAnimationFrame(tick)};
by("step").oninput=e=>{stop();setFrame(+e.target.value)};
by("scale").oninput=by("clip").oninput=by("density").oninput=queue;
by("spanStation").oninput=()=>{selected=-1;queue()};
by("alongSpan").onclick=alongSpan;
by("spanAll").onchange=()=>{if(by("spanAll").checked)home();else alongSpan()};
by("chamberStation").oninput=()=>{flowPick=null;queue()};
by("field").onchange=()=>{
  flowPick=null;
  if(model.design){
    stop();
    if(+by("field").value>0)setFrame(model.times.length-1);
  }
  selectField();queue();
};
by("previous").onclick=()=>jump(model.previousCase);
by("next").onclick=()=>jump(model.nextCase);
by("paired").onclick=()=>jump(model.design?model.flowCase:model.designCase);
for(let k=1;k<=3;k++)by(regionKeys[k]).onclick=e=>{
  const b=e.currentTarget;
  b.setAttribute("aria-pressed",String(!regionEnabled(k)));
  if(selected>=0&&!regionEnabled(model.region[selected]))selected=-1;
  queue();
};
function locatePeakCell(id){
  const index=model.originalCells.data.indexOf(id);
  shown("missingCell",index<0);
  if(index<0){
    text("missingCell","Cell "+id+" is absent from this mesh. The selection is unchanged.");
    return;
  }
  by("cellID").value=id;
  by("clip").value=0;
  if(model.showSection)by("spanStation").value=model.sections.station.data[index];
  selected=index;
  queue();
}
by("jumpPeak").onclick=()=>{
  if(!model.peakState)return;
  by("field").selectedIndex=0;selectField();home();
  locatePeakCell(model.peakState.stress_cell_id);
};
by("cellID").oninput=()=>shown("missingCell",false);
by("findCell").onsubmit=e=>{
  e.preventDefault();stop();
  if(!by("cellID").checkValidity())return;
  if(model.peakState){locatePeakCell(+by("cellID").value);return}
  if(!model.design)return;
  selected=+by("cellID").value;
  const k=model.region[selected],f=model.fields[+by("field").value];
  if(f.changes&&k)by(regionKeys[k]).setAttribute("aria-pressed","true");
  if(!f.binary&&!f.changes)by("density").value=0;
  by("clip").value=0;
  queue();
};
for(let k of ["direction","edges","quantity","loadCase","fluidWall"])by(k).onchange=queue;
by("home").onclick=home;
by("solid").onclick=()=>mode(false);
by("fluid").onclick=()=>mode(true);
by("run").onchange=()=>loadCase(+by("run").value).catch(problem);
scene.onpointerdown=e=>{
  drag={x:e.clientX,y:e.clientY,a:angle,b:elevation};
  scene.setPointerCapture(e.pointerId);
};
scene.onpointermove=e=>{
  if(!drag||flow)return;
  angle=drag.a+(e.clientX-drag.x)/150;
  elevation=clamp(drag.b+(e.clientY-drag.y)/150,-Math.PI*.498,Math.PI*.498);
  queue();
};
scene.onpointerup=e=>{
  if(drag&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<4){
    const r=scene.getBoundingClientRect();
    const x=Math.floor((e.clientX-r.left)*scene.width/r.width), y=Math.floor((e.clientY-r.top)*scene.height/r.height);
    if(flow)flowPick={x,y};else if(pick)selected=pick[y*scene.width+x]??-1;
    queue();
  }
  drag=null;
};
scene.onpointercancel=()=>{drag=null};
scene.addEventListener("wheel",e=>{
  if(flow)return;
  e.preventDefault();zoom=clamp(zoom*Math.exp(-.001*e.deltaY),.5,6);queue();
},{passive:false});
function scrub(e) {
  if(!chartX)return;
  if(model.design){by("field").selectedIndex=0;selectField()}
  stop();setFrame(closest(chartX(e.clientX-chart.getBoundingClientRect().left),model.times));
}
chart.onpointerdown=e=>{chart.setPointerCapture(e.pointerId);scrub(e)};
chart.onpointermove=e=>{if(chart.hasPointerCapture(e.pointerId))scrub(e)};
window.addEventListener("resize",queue);
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change",queue);
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
options("run",DATA.models.map(m=>m.title+" · "+m.name));
loadCase(0).catch(problem);
