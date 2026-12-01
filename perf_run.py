import http.client, json, os, re, statistics, time, urllib.parse
LOG='/home/marisa/code1/AliceEdge/log/log.txt'
BASE=['拓扑学','青铜器','宋词','京剧','剪纸','中医','书法','围棋','火锅','茶道','丝绸','瓷器','园林','武术','昆曲','篆刻','皮影','榫卯','周易','诗经']
TRE=re.compile(r"TIMING query='([^']*)' topK=(-?\d+) \| encode=([\d.]+) phase1_sql=([\d.]+) dot=([\d.]+) sort=([\d.]+) phase2_sql=([\d.]+) json=([\d.]+) total=([\d.]+) ms")
def once(t, topk=200):
    p='/search?q=%s&topk=%d'%(urllib.parse.quote(t),topk)
    t0=time.time(); c=http.client.HTTPConnection('127.0.0.1',8080,timeout=180)
    c.request('GET',p); r=c.getresponse(); b=r.read(); dt=(time.time()-t0)*1000; c.close()
    return dt
def uniq(i, salt): return BASE[i%len(BASE)]+chr(0x4e00+(i*53)%1500)+chr(0x4e00+(i*47+salt)%1500)
for i in range(10): once(uniq(9000+i, 0))
off=os.path.getsize(LOG); e2e=[]
for i in range(30): e2e.append(once(uniq(i, int(time.time())%1000)))
txt=''
with open(LOG,'r',encoding='utf-8',errors='ignore') as f:
    f.seek(off); txt=f.read()
rows=[]
for m in TRE.finditer(txt):
    rows.append(dict(zip(['encode','p1','dot','sort','p2','json','total'],[float(x) for x in m.groups()[2:]])))
if not rows:
    print('  [无 TIMING 数据]'); raise SystemExit(1)
out={}
for k in ('encode','p1','dot','sort','p2','json','total'):
    v=sorted(r[k] for r in rows)
    out[k]=(statistics.mean(v), statistics.median(v), v[int(len(v)*0.9)])
e2e.sort()
out['e2e']=(statistics.mean(sorted(e2e)), statistics.median(sorted(e2e)), sorted(e2e)[int(len(e2e)*0.9)])
print('  %-10s %9s %9s %9s' % ('阶段','avg','p50','p90'))
for k,label in (('encode','encode'),('p1','选簇'),('dot','粗排+精排'),('p2','回表'),('total','total'),('e2e','端到端')):
    a,b,c=out[k]
    print('  %-10s %9.2f %9.2f %9.2f' % (label,a,b,c))
