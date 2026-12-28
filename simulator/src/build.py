"""Rebuild the offline application. Python 3.9+, standard library only."""
import gzip, json, sqlite3, base64, re, subprocess, sys
from pathlib import Path
src = Path(__file__).resolve().parent
root = src.parent
def data():
    db=sqlite3.connect(src/'data.sqlite')
    db.row_factory=sqlite3.Row
    cfg={k:json.loads(v) for k,v in db.execute('select * from settings')}
    nodes={}
    for table in ('stations','hospitals','depots'):
        for r in db.execute('select * from '+table):
            nodes[r[0]]=dict(id=r[0],name=r['name_fa'],lon=r['lon'],lat=r['lat'])
    for k,b in db.execute('select hospital_id,beds_proxy from evidence'):
        nodes[k]['beds']=b
    for k,d in db.execute('select hospital_id,ntf_min_km from distance_check'):
        nodes[k]['fault']=d
    fault=json.loads(db.execute("select geometry from faults where catalog_id='ME_IR108'").fetchone()[0])['coordinates'][::-1]
    edges=[(r[0],r[1],str(r[4]),r[5]/1000) for r in db.execute('select * from edges')]
    db.close()
    return dict(nodes=nodes,edges=edges,fault=fault,ops=cfg['operations'],config=cfg['assumptions'],selection=cfg['selection'])
def build():
    raw=json.dumps(data(),ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    doc=(src/'panel.html').read_text(encoding='utf8').replace('/*DATA*/',raw).replace('/*ENGINE*/',(src/'engine.js').read_text(encoding='utf8'))
    b64=base64.b64encode(gzip.compress(doc.encode(),mtime=0)).decode()
    page=(src/'original.html').read_text(encoding='utf8')
    page=page.replace('id="crisis-tab" role="tab" aria-selected="true"','id="crisis-tab" role="tab" tabindex="-1" aria-selected="false"').replace('<section id="crisis-panel"','<section hidden id="crisis-panel"')
    page=page.replace('<button type="button" id="crisis-tab"', '<button type="button" id="quake-tab" role="tab" aria-selected="true" aria-controls="quake-panel">زلزله و انتخاب مقصد</button>\n<button type="button" id="crisis-tab"')
    page=page.replace('<main>', '''<main>
<section id="quake-panel" role="tabpanel" aria-labelledby="quake-tab"><p class="notice" id="quake-status">در حال بارگذاری…</p><iframe hidden id="quake-frame" title="انتخاب مقصد بر اساس زلزله" sandbox="allow-scripts allow-downloads"></iframe></section>''')
    page=page.replace('<script id="crisis-payload"',f'<script id="quake-payload" type="application/octet-stream">{b64}</script>\n<script id="crisis-payload"')
    page=page.replace("modes=['crisis'", "modes=['quake','crisis'").replace("descriptions={crisis:", "descriptions={quake:'گسل شمال تهران · تحلیل سناریوهای فرضی در ۱۲ ساعت نخست',crisis:").replace("activate('crisis');","activate('quake');").replace('(i+1)%modes.length',"(i+(e.key==='ArrowLeft'?1:modes.length-1))%modes.length")
    page=page.replace('</style>', '''@media(max-width:700px){header .caption{display:none}header .inner{gap:4px}header nav{width:100%;flex-wrap:nowrap}header button{padding:3px;font-size:11px;flex:auto}}main{grid-template-rows:minmax(0,1fr);grid-template-columns:minmax(0,1fr)}</style>''',1)
    (root/'index.html').write_text(page,encoding='utf8')
if __name__=='__main__':
    build()
    if '--outputs' in sys.argv:
        subprocess.run(['node',str(src/'scenarios.js')],input=json.dumps(data()),text=True,check=True)
    if '--legacy' in sys.argv:
        # Unpack both original standalone documents, including their JS and inputs.
        original=(src/'original.html').read_text(encoding='utf8')
        for mode,filename in [('fault','Tehran_Fault.html'),('crisis','Crisis.html')]:
            block=re.search(r'<script id="'+mode+r'-payload"[^>]*>(.*?)</script>',original,re.S)
            (src/'legacy'/filename).write_bytes(gzip.decompress(base64.b64decode(block.group(1))))
        (src/'legacy'/'data.sqlite').write_bytes((src/'data.sqlite').read_bytes())
