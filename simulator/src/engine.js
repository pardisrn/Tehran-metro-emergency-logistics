'use strict';
// The same engine drives interactive scenarios and the reproducible batch analysis.
const BASE={mw:6.5,depth:12,position:50,vs:750,radius:10,proxy:100,layout:'original',limit:0.55};
const CASES=[
 ['مرکز · مبنا',6.5,12,50],['مرکز · عمیق‌تر',6.5,20,50],['مرکز · کم‌عمق',6.5,5,50],
 ['غرب · متوسط',6,12,24],['غرب · شدید',7,8,24],['شرق · متوسط',6,12,70],
 ['شرق · شدید',7,8,70],['مرکز · شدید',7.4,6,50],['مرکز · خفیف‌تر',5.5,15,50]
].map(([label,mw,depth,position],i)=>({label,id:'S'+(i+1),mw,depth,position}));
const rad=Math.PI/180;
// Vincenty's inverse on WGS84. All input pairs are local to Tehran.
function km(a,b){
 const f=1/298.257223563, R=6378.137*(1-f);
 const u=Math.atan((1-f)*Math.tan(a.lat*rad)),v=Math.atan((1-f)*Math.tan(b.lat*rad));
 const su=Math.sin(u),sv=Math.sin(v),cu=Math.cos(u),cv=Math.cos(v),L=(b.lon-a.lon)*rad;
 let l=L,c,s,t,q,m;
 for(let i=0;i<15;i++){
   s=Math.hypot(cv*Math.sin(l),cu*sv-su*cv*Math.cos(l)); if(!s)return 0;
   c=su*sv+cu*cv*Math.cos(l); t=Math.atan2(s,c);
   const p=cu*cv*Math.sin(l)/s; q=1-p*p;m=q?c-2*su*sv/q:0;
   const C=f*q*(4+f*(4-3*q))/16;
   const next=L+(1-C)*f*p*(t+C*s*(m+C*c*(2*m*m-1)));
   if(Math.abs(l-next)<1e-13)break; l=next;
 }
 const z=q*(6378.137**2/R**2-1), A=1+z*(4096+z*(-768+z*(320-175*z)))/16384;
 const B=z*(256+z*(-128+z*(74-47*z)))/1024;
 return R*A*(t-B*s*(m+B/4*(c*(2*m*m-1)-B*m*(4*s*s-3)*(4*m*m-3)/6)));
}
// Akkar, Sandikkaya & Bommer (2014), Rhyp model, horizontal median PGA in g.
// The fault metadata give rake 60 degrees, hence the reverse term.
function ground(m,h,d,vs){
 const x=m-6.75,u=Math.min(vs,1000)/750;
 const rock=Math.exp(3.26685+(x<=0?.0029:-.5096)*x-.04846*(8.5-m)**2+
        (-1.47905+.2529*x)*Math.log(Math.hypot(d,h,7.5))+.0937);
 const factor=-.41997*Math.log(u)-(u<1?.28846*Math.log((rock+2.5*u**3.2)/((rock+2.5)*u**3.2)):0);
 return rock*Math.exp(factor);
}
function simulator(data){
 const {nodes:N,edges,config:C,ops:O,selection:P}=data;
 const group=k=>Object.keys(N).filter(id=>id.startsWith(k)).sort();
 const depots=group('C'),hospitals=group('H'),stations=group('S');
 const fault=data.fault.map(([lon,lat])=>({lon,lat}));
 let length=0;fault[0].s=0;
 for(let i=1;i<fault.length;i++)fault[i].s=length+=km(fault[i-1],fault[i]);
 function along(f){
   const b=fault.findIndex((v,i)=>i>0&&v.s>=length*f-1e-8),p=fault[b-1],q=fault[b];
   const r=(length*f-p.s)/(q.s-p.s);
   return {lat:p.lat+r*(q.lat-p.lat),lon:p.lon+r*(q.lon-p.lon)};
 }
 const count=Math.ceil(length/.2);
 const samples=Array.from({length:count},(_,i)=>along((i+.5)/count));
 const cache=new Map();
 function distance(i,j){
   const k=i<j?i+j:j+i;
   if(!cache.has(k))cache.set(k,km(N[i],N[j]));
   return cache.get(k);
 }
 const corridor=hospitals.filter(i=>N[i].fault>=3&&N[i].fault<=10);
 const sampleDistances=Object.fromEntries(corridor.map(i=>[i,samples.map(p=>km(N[i],p))]));
 const feeders=O.hubs.flatMap(s=>depots.filter(d=>distance(s,d)<=2).map(d=>({d,s,first:distance(s,d)})));
 const step=30,slot=t=>step*Math.ceil(t/step);
 function run(input={}){
   const p={...BASE,...input},ep=along(p.position/100);
   const shock=a=>ground(p.mw,p.depth,km(a,ep),p.vs);
   const g=Object.fromEntries(Object.keys(N).map(k=>[k,shock(N[k])]));
   const zones=p.layout==='original'?P.zones.map(id=>({...N[id],qty:42})):
     Array.from({length:14},(_,i)=>({...along((i+.5)/14),id:'Z'+(i+1),name:'بخش '+(i+1),qty:21}));
   const shut=stations.filter(k=>g[k]>=.55);
   const blocked=edges.map(([a,b])=>Math.max(g[a],g[b],shock({lat:(N[a].lat+N[b].lat)/2,lon:(N[a].lon+N[b].lon)/2}))>=.5);
   const adj={};
   edges.forEach(([a,b,l,d],i)=>{
     if(blocked[i])return;
     for(const [x,y] of [[a,b],[b,a]])(adj[x]??=[]).push({y,l,d});
   });
   // Dijkstra on station-line pairs, including interchange time.
   function paths(s){
     let queue=[{id:s,l:'',path:[s],t:0}],seen=new Set(),best={};
     while(queue.length){
       queue.sort((a,b)=>b.t-a.t);
       const u=queue.pop(),key=u.id+'-'+u.l;
       if(seen.has(key))continue;seen.add(key);best[u.id]??=u;
       for(const {y,l,d} of adj[u.id]||[]){
         if(!seen.has(y+'-'+l))queue.push({id:y,l,t:u.t+d*60/C.rail_kph+(u.l&&l!==u.l?C.rail_transfer_min:0),path:[...u.path,y]});
       }
     }
     return best;
   }
   const access=feeders.filter(r=>g[r.d]<.55&&g[r.s]<.45&&adj[r.s]);
   const tree=Object.fromEntries([...new Set(access.map(r=>r.s))].map(s=>[s,paths(s)]));
   const drive=(d,a,b)=>slot(C.load_and_unload_min+60*d*C.road_detour_factor*(1+Math.min(1.5,3*Math.max(g[a],g[b])))/C.motor_kph);
   const routes={},screen={},eligible=[];
   for(const i of hospitals){
     const n=N[i],assumed=!n.beds,nominal=assumed?p.proxy:Math.floor(n.beds*.21);
     const factor=g[i]>=p.limit?0:g[i]>=.75*p.limit?.5:g[i]>=.5*p.limit?.75:1;
     const cap=Math.floor(nominal*factor);
     const info=screen[i]={id:i,pga:g[i],assumed,nominal,cap,reason:''};
     if(!corridor.includes(i)){info.reason='band';continue}
     if(!factor){info.reason='shaking';continue}
     if(!cap){info.reason='unknown';continue}
     const near=zones.map(z=>km(z,n));
     if(Math.min(...near)>p.radius){info.reason='reach';continue}
     const options=[];
     for(const e of O.hubs){
       const last=distance(i,e);if(last>5||g[e]>=.45)continue;
       for(const {d,s,first} of access){
         const rail=tree[s][e];if(!rail||e===s)continue;
         const peak=Math.max(...rail.path.map(a=>g[a]));
         const open=Math.max(O.hub_open_min[s],O.hub_open_min[e],peak>=.35?240:peak>=.25?180:peak>=.15?120:60);
         const t1=drive(first,d,s),t2=slot(rail.t+C.rail_wait_min+C.handling_out_min),t3=drive(last,e,i);
         const start=Math.max(open,slot(t1+C.handling_in_min));
         if(start+t2+t3<=720)options.push({d,s,e,i,first,last,path:rail.path,start,t1,t2,t3,score:start+t2+t3+first+last+rail.t*.1});
       }
     }
     if(!options.length){info.reason='rail';continue}
     options.sort((a,b)=>a.score-b.score);
     routes[i]=options;
     eligible.push({i,cap,near,mask:sampleDistances[i].map(x=>x<=p.radius)});
   }
   // Enumerate all spaced sets. Each selected site must receive a positive allocation.
   // Integral max flow with one guaranteed unit per site in the first phase.
   function allocate(set){
     const n=set.length,m=zones.length,end=n+m+1,rows=Array.from({length:end+1},()=>new Int16Array(end+1));
     const graph=rows.map(()=>[]);
     function link(i,j,u){rows[i][j]=u;graph[i].push(j);graph[j].push(i)}
     zones.forEach((z,k)=>link(1+n+k,end,z.qty));
     set.forEach(({near},k)=>{
       link(0,k+1,1);
       near.map((d,j)=>({d,j})).filter(x=>x.d<=p.radius).sort((a,b)=>a.d-b.d).forEach(({j})=>link(k+1,1+n+j,294));
     });
     let total=0;
     function push(){
       for(;;){
         const prev=new Int16Array(end+1).fill(-1),q=[0];prev[0]=0;
         for(let a=0;a<q.length&&prev[end]===-1;a++){
           const u=q[a];
           for(const b of graph[u])if(rows[u][b]>0&&prev[b]===-1){prev[b]=u;q.push(b)}
         }
         if(prev[end]===-1)return;
         let x=294;
         for(let u=end;u;u=prev[u])x=Math.min(x,rows[prev[u]][u]);
         for(let u=end;u;u=prev[u]){rows[prev[u]][u]-=x;rows[u][prev[u]]+=x}
         total+=x;
       }
     }
     push();if(total<n)return null;
     set.forEach((a,k)=>rows[0][k+1]=a.cap-1);push();
     const flows=set.map((a,k)=>zones.map((z,j)=>rows[1+n+j][1+k]));
     return {flows,total};
   }
   let best={ids:[],total:0,covered:0,cost:Infinity,flows:[]},tested=0;
   function search(set,tail){
     for(let k=0;k<tail.length;k++){
       const a=tail[k],next=set.concat(a);tested++;
       const res=allocate(next);if(!res)continue;
       if(res.total>=best.total){
         let covered=0;
         for(let j=0;j<count;j++)if(next.some(o=>o.mask[j]))covered++;
         const cost=next.reduce((sum,o,j)=>sum+res.flows[j].reduce((r,x,t)=>r+x*(o.near[t]+10*g[o.i]+routes[o.i][0].score/60),0),0);
         if(res.total>best.total||covered>best.covered||(covered===best.covered&&cost<best.cost))
           best={...res,ids:next.map(o=>o.i),covered,cost};
       }
       search(next,tail.slice(k+1).filter(b=>distance(a.i,b.i)>=10));
     }
   }
   search([],eligible);
   const ids=best.ids,pairs=ids.flatMap((i,k)=>ids.slice(k+1).map(j=>({a:i,b:j,km:distance(i,j)})));
   const cover=samples.map((_,j)=>ids.some(i=>sampleDistances[i][j]<=p.radius));
   const sites=ids.map((i,k)=>{
     const qty=best.flows[k].reduce((x,y)=>x+y,0);
     return {...screen[i],qty,reserve:Math.min(8,qty),flows:best.flows[k]};
   });
   zones.forEach((z,j)=>z.unassigned=z.qty-sites.reduce((a,t)=>a+t.flows[j],0));
   // Earliest arrival dispatch with shared entry and exit limits per 30-minute slot.
   const used={},draw={},trips=[];
   for(const a of sites)a.remaining=a.qty-a.reserve;
   let more=true;
   while(more){
     more=false;
     for(const a of sites){
       if(!a.remaining)continue;
       let win=null;
       for(const r of routes[a.id]){
         const stock=C.source_stock[r.d]-(draw[r.d]||0);
         if(stock<=0)continue;
         for(let t=r.start;t+r.t2+r.t3<=720;t+=step){
           const arrive=t+r.t2+r.t3;
           if(win&&arrive>=win.arrive)break;
           const keys=[r.s+'@'+t,r.e+'@'+(t+r.t2)];
           const qty=Math.min(a.remaining,5,stock,...keys.map(k=>30-(used[k]||0)));
           if(qty<=0)continue;
           win={...r,depart:t-slot(r.t1+C.handling_in_min),rail:t,exit:t+r.t2,arrive,qty,keys};break;
         }
       }
       if(!win)continue;
       more=true;
       for(const k of win.keys)used[k]=(used[k]||0)+win.qty;
       draw[win.d]=(draw[win.d]||0)+win.qty;a.remaining-=win.qty;trips.push(win);
     }
   }
   for(const a of sites)a.first=trips.find(t=>t.i===a.id)?.arrive??null;
   const timeline=Array.from({length:25},(_,j)=>{
     const time=j*30,local=sites.map(a=>{
       const received=trips.reduce((v,t)=>v+(t.i===a.id&&t.arrive<=time?t.qty:0),0)+a.reserve;
       const need=Math.ceil(a.qty*j/24);
       return {id:a.id,received,need,gap:Math.max(0,need-received)};
     });
     const lost=Math.ceil((294-best.total)*j/24);
     return {time,local,need:local.reduce((s,v)=>s+v.need,lost),gap:local.reduce((s,v)=>s+v.gap,lost),received:local.reduce((s,v)=>s+v.received,0)};
   });
   return {p,ep,g,zones,shut,blocked,screen,sites,pairs,cover,eligible:eligible.length,tested,assigned:best.total,coverage:best.covered/count,minimum:pairs.length?Math.min(...pairs.map(a=>a.km)):null,trips,timeline};
 }
 return {run,length,along,fault,samples,N,edges,stations,hospitals,depots};
}
if(typeof module!=='undefined')module.exports={BASE,CASES,simulator,km,ground};
