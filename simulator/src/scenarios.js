'use strict';
// Run with "python src/build.py --outputs" from the project directory.
const fs=require('fs'),path=require('path'),assert=require('assert/strict');
const {CASES,simulator,km,ground}=require('./engine.js');
const data=JSON.parse(fs.readFileSync(0,'utf8')),sim=simulator(data);
const out=path.resolve(__dirname,'../outputs');
fs.mkdirSync(out,{recursive:true});
const sum=xs=>xs.reduce((a,b)=>a+b,0);
function validate(r){
 const {sites,zones,pairs,trips,assigned,timeline,p}=r;
 assert.equal(sum(zones.map(z=>z.qty)),294);
 assert.equal(assigned,sum(sites.map(a=>a.qty)));
 assert.equal(pairs.length,sites.length*Math.max(0,sites.length-1)/2);
 assert(pairs.every(b=>b.km>=10));
 zones.forEach((z,j)=>{
   assert(z.unassigned>=0);
   assert.equal(sum(sites.map(a=>a.flows[j]))+z.unassigned,z.qty);
 });
 for(const a of sites){
   assert(a.qty>0&&a.qty<=a.cap&&a.pga<p.limit);
   assert.equal(a.qty,sum(a.flows));
   assert(a.flows.every((v,j)=>v>=0&&Number.isInteger(v)&&(!v||km(sim.N[a.id],zones[j])<=p.radius)));
   assert.equal(a.reserve+a.remaining+sum(trips.filter(t=>t.i===a.id).map(t=>t.qty)),a.qty);
 }
 const loads={},sources={};
 for(const t of trips){
   assert(t.first<=2&&t.last<=5&&t.path.length>=2);
   assert(t.qty<=5&&t.qty>0&&t.depart>=0&&t.depart<t.rail&&t.rail<t.exit&&t.exit<t.arrive&&t.arrive<=720);
   assert(r.g[t.d]<.55&&r.g[t.s]<.45&&r.g[t.e]<.45);
   assert.equal(t.path[0],t.s);assert.equal(t.path.at(-1),t.e);
   for(let j=1;j<t.path.length;j++){
     const a=t.path[j-1],b=t.path[j];
     assert(sim.edges.some(([x,y],k)=>!r.blocked[k]&&((x===a&&y===b)||(x===b&&y===a))));
   }
   for(const k of [t.s+'@'+t.rail,t.e+'@'+t.exit]){
     loads[k]=(loads[k]||0)+t.qty;assert(loads[k]<=30);
   }
   sources[t.d]=(sources[t.d]||0)+t.qty;assert(sources[t.d]<=data.config.source_stock[t.d]);
 }
 assert.equal(timeline.length,25);
 assert.equal(timeline.at(-1).gap+timeline.at(-1).received,294);
 assert.equal(timeline.at(-1).gap,294-assigned+sum(sites.map(a=>a.remaining)));
 assert(timeline.every(a=>a.gap>=0&&a.gap<=a.need));
}
const summary=[['scenario','layout','Mw','depth_km','position_pct','latitude','longitude','eligible','active','hospital_ids','min_pair_km','coverage_pct','covered_km','assigned_kits','initial_reserve','external_receipts','peak_gap','gap_4h','gap_8h','gap_12h','closed_stations','blocked_edges']];
const sites=[['scenario','layout','hospital_id','name_fa','latitude','longitude','PGA_g','capacity_basis','capacity_kits','assigned','reserve','first_arrival_min','undelivered_assigned']];
const pairs=[['scenario','layout','hospital_A','hospital_B','distance_km']];
const trips=[['scenario','layout','depot','entry','exit','hospital','kits','depart_min','rail_min','exit_min','arrive_min','station_path']];
const timeline=[['scenario','layout','minute','need','opening_plus_receipts','backlog']];
const volumes=[['scenario','layout','demand_point','lat','lon','hospital_id','kits']];
for(const layout of ['original','line'])for(const x of CASES){
 const r=sim.run({...x,layout});validate(r);
 const key=[x.id,layout];
 summary.push([...key,x.mw,x.depth,x.position,r.ep.lat,r.ep.lon,r.eligible,r.sites.length,r.sites.map(a=>a.id).join(' '),r.minimum??'',100*r.coverage,sim.length*r.coverage,r.assigned,sum(r.sites.map(a=>a.reserve)),sum(r.trips.map(t=>t.qty)),Math.max(...r.timeline.map(t=>t.gap)),...[8,16,24].map(j=>r.timeline[j].gap),r.shut.length,r.blocked.filter(Boolean).length]);
 for(const a of r.sites){
   const n=sim.N[a.id];
   sites.push([...key,a.id,n.name,n.lat,n.lon,a.pga,a.assumed?'assumption':'beds_proxy',a.cap,a.qty,a.reserve,a.first??'',a.remaining]);
 }
 for(const v of r.pairs)pairs.push([...key,v.a,v.b,v.km]);
 for(const t of r.trips)trips.push([...key,t.d,t.s,t.e,t.i,t.qty,t.depart,t.rail,t.exit,t.arrive,t.path.join(' ')]);
 for(const t of r.timeline)timeline.push([...key,t.time,t.need,t.received,t.gap]);
 r.zones.forEach((z,j)=>{
   for(const a of r.sites)if(a.flows[j])volumes.push([...key,z.id,z.lat,z.lon,a.id,a.flows[j]]);
   if(z.unassigned)volumes.push([...key,z.id,z.lat,z.lon,'UNASSIGNED',z.unassigned]);
 });
}
assert(Math.abs(km({lat:0,lon:0},{lat:0,lon:1})-111.31949079)<1e-6);
assert(Math.abs(ground(6.5,10,0,750)-.482)<.001);
let tests=0;
for(const mw of [5,6.2,7.5])for(const position of [0,25,50,75,100])for(const depth of [5,20])for(const layout of ['original','line']){
 const r=sim.run({mw,position,depth,layout,proxy:position===50?0:150,vs:depth===5?360:750,limit:depth===5?.4:.7,radius:depth===5?8:15});
 validate(r);tests++;
}
for(const [file,rows] of Object.entries({summary,sites,pairs,trips,timeline,allocations:volumes})){
 const quote=v=>'"'+String(v).replaceAll('"','""')+'"';
 fs.writeFileSync(path.join(out,file+'.csv'),'\ufeff'+rows.map(a=>a.map(quote).join(',')).join('\r\n')+'\r\n');
}
console.log('Validated '+(summary.length-1)+' preset runs and '+tests+' sensitivity runs.');
