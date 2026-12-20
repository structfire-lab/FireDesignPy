"""Offline HTML review; exact samples and display-only geometry transforms."""


def render_review_html(raw_json: str) -> str:
    # Prevent user strings from closing the inert data script or injecting markup.
    data = raw_json.replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    return _HEAD + data + _TAIL


_HEAD = '''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FireDesignPy | M1 result review</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f8;color:#172b3a;font:15px system-ui,sans-serif}
header{padding:22px 26px;background:#122b3b;color:white}h1{margin:0 0 8px;font-size:24px}
main{max-width:1440px;margin:auto;padding:18px}.controls,article{background:white;border:1px solid #d9e0e7;border-radius:8px;padding:15px;margin-bottom:12px}
.controls{display:flex;gap:16px;flex-wrap:wrap;align-items:center}label{display:inline-flex;gap:7px;align-items:center}select,input,button{font:inherit;padding:5px;max-width:100%}
.grid{display:grid;grid-template-columns:1.3fr 1fr;gap:12px}h2{font-size:17px;margin:0 0 8px}canvas{width:100%;height:auto;background:#fff;border:1px solid #e2e8ee}
small,p{overflow-wrap:anywhere}small{color:#516579}header small{color:#c4d5df}.meta{font:12px monospace;overflow-wrap:anywhere}#summary{font-weight:600;margin:10px 0}
@media(max-width:850px){.grid{grid-template-columns:1fr}}@media print{.controls,button{display:none}body{background:white}.grid{display:block}article{break-inside:avoid}}
</style></head><body><header><h1>M1 / Structural result review</h1>
<small>Ambient development candidate · physical validation HOLD · read-only · exact stored stages</small></header>
<main><div class="controls"><label>Stage <select id="stage"></select></label>
<label>Shape scale <input id="scale" type="number" min="0" max="10000" step="any" value="1"></label>
<button id="auto">Auto scale</button><label>Azimuth <input id="az" type="range" min="-180" max="180" value="-30"></label>
<label>Elevation <input id="el" type="range" min="-90" max="90" value="25"></label>
<button id="print">Print review</button></div>
<div id="summary"></div><div class="grid"><article><h2>Mesh &amp; deformed shape</h2>
<canvas id="model" width="760" height="420"></canvas><small>Gray: reference · teal: displaced node chords · orange: supports · dashed: rigid links. NODE_TRANSLATION_PREVIEW, not curved FE geometry.</small>
<p id="nodeInfo"></p><label>Node <select id="node"></select></label><canvas id="history" width="760" height="180"></canvas></article>
<article><h2>Member &amp; section inspector</h2><label>Member <select id="member"></select></label>
<label>Quantity <select id="quantity"><option value="axial_force_N">N (N)</option><option value="moment_y_Nm">My (N m)</option><option value="moment_z_Nm">Mz (N m)</option></select></label>
<canvas id="forces" width="640" height="200"></canvas><small>Stored section samples by element; equal-position Lobatto endpoints remain separate. Lines are display guides only.</small>
<p><label>Element <select id="element"></select></label> <label>IP <select id="station"></select></label></p>
<label>Fiber quantity <select id="fiberQuantity"><option value="stress_Pa">Stress (MPa)</option><option value="strain_total">Total strain</option><option value="strain_plastic_accumulated">Accumulated plastic strain</option></select></label>
<canvas id="fiber" width="640" height="330"></canvas><p id="fiberInfo"></p><small>Quadrature points only; not a cell contour. Blue: negative · gray: zero · red: positive. Color range is per selected IP, based on unscaled values.</small></article></div>
<article><h2>Provenance &amp; limitations</h2><p class="meta" id="provenance"></p>
<p>Force output: N, My, Mz (section basis 1,z,-y). Element end wrenches are global, not local member forces. Distributed load = translational nodal discretization. No time interpolation, no thermal binding, no execution authority. Verify manifest externally before opening.</p></article></main>
<script id="result-data" type="application/json">'''

_TAIL = '''</script><script>
"use strict";
const D=JSON.parse(document.getElementById('result-data').textContent), $=id=>document.getElementById(id);
const idx=new Map(D.nodes.map((n,i)=>[n.node_id,i])), byKey=new Map(D.nodes.filter(n=>n.node_key!==null).map(n=>[n.node_key,n.node_id]));
const f=()=>D.frames[Number($('stage').value)], fmt=x=>Number(x).toPrecision(6);
function options(id,rows,keep=true){const el=$(id),old=el.value;el.replaceChildren();for(const [v,t] of rows){const o=document.createElement('option');o.value=v;o.textContent=t;el.append(o)}if(keep&&rows.some(r=>String(r[0])===old))el.value=old}
function line(c,a,b,color,width=1,dash=[]){c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();c.setLineDash([])}
function dot(c,p,color,r=3){c.fillStyle=color;c.beginPath();c.arc(...p,r,0,Math.PI*2);c.fill()}
function text(c,t,x,y,color='#172b3a'){c.fillStyle=color;c.font='12px system-ui';c.fillText(t,x,y)}
function ctx(id){const e=$(id),c=e.getContext('2d');c.clearRect(0,0,e.width,e.height);return c}
const mag=a=>Math.hypot(...a), peak=Math.max(...D.frames.map(r=>r.displacement_m.reduce((m,u)=>Math.max(m,mag(u)),0)));
const origin=D.nodes[0].reference_position_m, local=D.nodes.map(n=>n.reference_position_m.map((v,i)=>v-origin[i]));
const size=Math.max(1e-30,...[0,1,2].map(i=>Math.max(...local.map(p=>p[i]))-Math.min(...local.map(p=>p[i]))));
function scale(){const n=Number($('scale').value);return $('scale').value!==''&&Number.isFinite(n)&&n>=0&&n<=10000?n:1}
function project(p){const a=Number($('az').value)*Math.PI/180,b=Number($('el').value)*Math.PI/180;return [p[0]*Math.cos(a)-p[1]*Math.sin(a),-(p[0]*Math.sin(a)+p[1]*Math.cos(a))*Math.sin(b)-p[2]*Math.cos(b)]}
function model(){const c=ctx('model'),r=f(),a=local.map(project),b=local.map((p,i)=>project(p.map((v,k)=>v+scale()*r.displacement_m[i][k]))),all=a.concat(b);
const lo=[0,1].map(i=>Math.min(...all.map(p=>p[i]))),hi=[0,1].map(i=>Math.max(...all.map(p=>p[i]))),k=Math.min(680/Math.max(hi[0]-lo[0],size*.02),340/Math.max(hi[1]-lo[1],size*.02));
const screen=p=>[380+(p[0]-(hi[0]+lo[0])/2)*k,210+(p[1]-(hi[1]+lo[1])/2)*k];
for(const e of D.elements){const i=idx.get(e.i_node_id),j=idx.get(e.j_node_id);line(c,screen(a[i]),screen(a[j]),'#94a3b8',3);line(c,screen(b[i]),screen(b[j]),e.member_key===$('member').value?'#0d9488':'#24576b',4)}
for(const link of Object.values(D.connections.rigid_links)){const i=idx.get(byKey.get(link.master_key)),j=idx.get(byKey.get(link.slave_key));line(c,screen(b[i]),screen(b[j]),'#a16207',2,[5,4])}
D.nodes.forEach((n,i)=>{const p=screen(b[i]);dot(c,p,n.fixed_dofs.length?'#d97706':'#0d9488',n.fixed_dofs.length?5:3);if(n.node_key!==null)text(c,n.node_key,p[0]+6,p[1]-7)});
text(c,'Shape ×'+fmt(scale())+' | actual peak '+fmt(peak*1000)+' mm',12,18)}
function graph(id,groups,xlabel,ylabel){const c=ctx(id),w=c.canvas.width,h=c.canvas.height,all=groups.flat();if(!all.length)return;let x0=Math.min(...all.map(p=>p[0])),x1=Math.max(...all.map(p=>p[0])),y0=Math.min(0,...all.map(p=>p[1])),y1=Math.max(0,...all.map(p=>p[1]));if(x0===x1)x1=x0+1;if(y0===y1){y0=-1;y1=1}const s=p=>[80+(p[0]-x0)/(x1-x0)*(w-110),h-35-(p[1]-y0)/(y1-y0)*(h-65)];line(c,[80,20],[80,h-35],'#9aa9b5');line(c,[80,h-35],[w-30,h-35],'#9aa9b5');text(c,fmt(y1),5,24);text(c,fmt(y0),5,h-34);text(c,fmt(x0),80,h-16);text(c,fmt(x1),w-92,h-16);text(c,xlabel,w/2-20,h-5);text(c,ylabel,82,13);groups.forEach((g,i)=>{const color=i%2?'#527c99':'#0d9488';g.forEach((p,j)=>{if(j)line(c,s(g[j-1]),s(p),color,1);dot(c,s(p),color,3)})});return s}
function history(){const i=Number($('node').value),g=D.frames.map(r=>[r.stage.time_s,mag(r.displacement_m[i])*1000]);const s=graph('history',[g],'Time (s)','|u| (mm)');if(s)dot($('history').getContext('2d'),s(g[Number($('stage').value)]),'#d97706',5);const n=D.nodes[i],p=f().physical.find(v=>v.node_id===n.node_id);$('nodeInfo').textContent='Current global displacement (mm): '+f().displacement_m[i].map(v=>fmt(v*1000)).join(', ')+' | applied (N): '+f().applied_force_N[i].map(fmt).join(', ')+(p?' | support reaction (N): '+p.reaction_N.map(fmt).join(', '):' | interior mesh node: physical reaction not published')}
function member(){return f().members.members.find(m=>m.member_key===$('member').value)}
function element(){return member().elements[Number($('element').value)]}
function refreshElements(){options('element',member().elements.map((e,i)=>[i,e.section_key+' / '+fmt(e.s_start_m)+'–'+fmt(e.s_end_m)+' m']));refreshStations()}
function refreshStations(){options('station',element().stations.map((s,i)=>[i,'IP '+i+' · s='+fmt(s.s_m)+' m']));fiber()}
function forces(){const q=$('quantity').value;graph('forces',member().elements.map(e=>e.stations.map(s=>[s.s_m,s[q]])),'s (m)',q)}
function fiber(){const c=ctx('fiber'),s=element().stations[Number($('station').value)],q=$('fiberQuantity').value,div=q==='stress_Pa'?1e6:1,pts=s.fibers,extent=Math.max(1e-12,...pts.map(p=>Math.max(...p.centroid_loc_yz_m.map(Math.abs)))),k=135/extent;let max=pts.reduce((m,p)=>Math.max(m,Math.abs(p[q]/div)),0);if(max===0)max=1;line(c,[170,160],[470,160],'#cbd5e1');line(c,[320,10],[320,310],'#cbd5e1');for(const p of pts){const v=p[q]/div,t=v/max,color=v>=0?`rgb(${Math.round(180+70*t)},${Math.round(200-145*t)},${Math.round(205-155*t)})`:`rgb(${Math.round(180+130*t)},${Math.round(200+100*t)},${Math.round(205-35*t)})`;dot(c,[320+p.centroid_loc_yz_m[0]*k,160-p.centroid_loc_yz_m[1]*k],color,3)}text(c,'z',330,15);text(c,'y',475,160);text(c,'Color range ±'+fmt(max)+(div===1e6?' MPa':''),12,320);$('fiberInfo').textContent='IP '+s.station_index+' · '+pts.length+' points · N='+fmt(s.axial_force_N)+' N · My='+fmt(s.moment_y_Nm)+' N m · Mz='+fmt(s.moment_z_Nm)+' N m'}
function redraw(){model();history();forces();fiber();$('summary').textContent='t = '+fmt(f().stage.time_s)+' s | generation '+f().generation+' | residual '+f().scaled_residual.toExponential(3)}
options('stage',D.frames.map((r,i)=>[i,'Stage '+(i+1)+' · '+r.stage.time_s+' s']));options('node',D.nodes.map((n,i)=>[i,n.node_key??('mesh '+n.node_id)]));options('member',f().members.members.map(m=>[m.member_key,m.member_key]));refreshElements();
$('provenance').textContent='Scope: '+D.scope+' | input SHA256: '+D.document_sha256+' | declared Git commit: '+D.source_commit_declared;
for(const id of ['scale','az','el','node','quantity','fiberQuantity'])$(id).addEventListener('input',redraw);
$('stage').addEventListener('change',()=>{refreshElements();redraw()});$('member').addEventListener('change',()=>{refreshElements();redraw()});$('element').addEventListener('change',()=>{refreshStations();redraw()});$('station').addEventListener('change',fiber);
$('auto').addEventListener('click',()=>{$('scale').value=peak>0?Math.min(10000,.08*size/peak):1;redraw()});$('print').addEventListener('click',()=>window.print());redraw();
</script></body></html>'''
