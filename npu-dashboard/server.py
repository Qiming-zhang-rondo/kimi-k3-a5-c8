import json, time, re, subprocess, threading, concurrent.futures, os
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parent
inventory=json.loads((ROOT/'inventory.json').read_text())
if not inventory or any(not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*',a) for a in inventory):raise ValueError("Invalid SSH alias")
hosts={h:a for a,h in reversed(list(inventory.items()))}
def num(v):
    try:return float(v)
    except ValueError:return None
def parse(data,h):
    lines=data.splitlines()
    if lines[0].strip()!=h:raise ValueError('identity')
    counts={}
    for row in lines:
        m=re.search(r'No running processes found in NPU (\d+)',row)
        if m: counts[int(m[1])]=0
        m=re.match(r'\|\s*(\d+)\s*\|\s*\d+\s*\|',row)
        if m:
            k=int(m[1]);counts[k]=counts.get(k,0)+1
    cards=[]
    for i,row in enumerate(lines):
        if 'Ascend950DT' not in row:continue
        a=row.split();b=lines[i+1].split()
        k=int(a[1]); health=a[5]; power=num(a[7]); temp=num(a[8]);util=num(b[5])
        used,total=int(b[-4]),int(b[-2]);p=counts.get(k)
        if health!='OK':state='warning'
        elif p or used>8192 or (util and util>0):state='busy'
        elif p==0 and util==0 and total>0:state='idle'
        else:state='unknown'
        cards.append(dict(id=k,health=health,power=power,temp=temp,util=util,used=used,total=total,processes=p,state=state))
    if sorted(c['id'] for c in cards)!=list(range(8)):raise ValueError('missing')
    return sorted(cards,key=lambda c:c['id'])
def initial(h,a):
    group='服务集群' if a.startswith('kimi') else '实验集群' if a.startswith('p') else '算子开发' if a.startswith('dev-') else '1P1D'
    return dict(hostname=h,alias=a,aliases=[n for n,v in inventory.items() if v==h],group=group,updated=None,error='采集中',cards=[])
cache={h:initial(h,a) for h,a in hosts.items()}
def poll(h):
    old=cache[h]
    try:
        out=subprocess.check_output(['/usr/bin/ssh','-T','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oConnectTimeout=6','-oServerAliveInterval=5','-oServerAliveCountMax=1',hosts[h],'hostname && LC_ALL=C npu-smi info'],stderr=subprocess.DEVNULL,timeout=14,text=True)
        cards=parse(out,h)
        cache[h]=dict(old,updated=int(time.time()),cards=cards,error=None)
    except subprocess.SubprocessError:cache[h]=dict(old,error='SSH 或采集失败',cards=[])
    except Exception:cache[h]=dict(old,error='主机或卡信息不完整',cards=[])
def loop():
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        while True:
            start=time.monotonic()
            list(pool.map(poll,hosts))
            time.sleep(max(5,30-time.monotonic()+start))
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.headers.get('Host') not in ('localhost:18765','127.0.0.1:18765'):return self.send_error(403)
        path=urlsplit(self.path).path
        if path=='/':body=(ROOT/'dashboard.html').read_bytes();kind='text/html'
        elif path=='/api/status':
            now=int(time.time())
            rows=[dict(r,error='数据过期',cards=[]) if r['updated'] and now-r['updated']>90 else r for r in cache.values()]
            body=json.dumps(dict(now=now,hosts=rows)).encode();kind='application/json'
        else:return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'")
        self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',18765),Handler)
    threading.Thread(target=loop,daemon=True).start()
    server.serve_forever()
