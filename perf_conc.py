import http.client, statistics, threading, time, urllib.parse
BASE=['拓扑学','青铜器','宋词','京剧','剪纸','中医','书法','围棋','火锅','茶道','丝绸','瓷器','园林','武术','昆曲','篆刻','皮影','榫卯','周易','诗经']
def uniq(i, salt):
    return BASE[i%len(BASE)] + chr(0x4e00+(i*53+salt)%1500) + chr(0x4e00+(i*47)%1500)
def once(t, topk=200, timeout=120):
    p='/search?q=%s&topk=%d'%(urllib.parse.quote(t),topk)
    t0=time.time(); c=http.client.HTTPConnection('127.0.0.1',8080,timeout=timeout)
    c.request('GET',p); r=c.getresponse(); r.read(); dt=(time.time()-t0)*1000; c.close()
    return dt
print('  %-8s %8s %9s %9s %9s %9s' % ('线程','QPS','p50','p90','p95','p99'))
for nt in (1,2,4,8,16):
    stop=time.time()+8; lock=threading.Lock(); lat=[]; err=[0]; salt=int(time.time()*1000)%100000
    def w(idx):
        i=0
        while time.time()<stop:
            try:
                dt=once(uniq(idx*1000+i, salt))
                with lock: lat.append(dt)
            except Exception:
                with lock: err[0]+=1
            i+=1
    ths=[threading.Thread(target=w,args=(k,)) for k in range(nt)]
    t0=time.time(); [t.start() for t in ths]; [t.join() for t in ths]; el=time.time()-t0
    lat.sort()
    if not lat:
        print('  %-8d 全部失败' % nt); continue
    qps=len(lat)/el
    def q(p): return lat[min(int(len(lat)*p), len(lat)-1)]
    print('  %-8d %8.1f %9.1f %9.1f %9.1f %9.1f%s' % (
        nt, qps, statistics.median(lat), q(0.90), q(0.95), q(0.99),
        ('  错误 %d' % err[0]) if err[0] else ''))
