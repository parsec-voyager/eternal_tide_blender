import json,sys,struct
f=lambda w:struct.unpack('<d',struct.pack('<Q',w))[0]; g=lambda w:struct.unpack('<f',struct.pack('<I',w))[0]
A,B=(json.load(open(p)) for p in sys.argv[1:3])
print('constants same',A['constants']==B['constants'],'worlds same',A['worlds']==B['worlds'])
for i,(a,b) in enumerate(zip(A['builds'],B['builds'])):
    ask=[k for k in a if k!='answer' and a[k]!=b[k]]
    x,y=a['answer'],b['answer']; d=[k for k in x if x[k]!=y[k] and k not in('sample','record')]
    r=[k for k in x['record'] if x['record'][k]!=y['record'][k]]
    reach=f(a['reach']); off=0;n=0;shape=0
    for s,t in zip(x['sample'],y['sample']):
        if (s['at'],s['size'],s['code'])!=(t['at'],t['size'],t['code']): shape+=1; continue
        for p,q in zip(s['corners'],t['corners']):
            if p!=q: n+=1; off=max(off,abs(g(p)-g(q))/reach)
    su=max([abs(f(p)-f(q))/f(w) if f(w) else 0 for p,q,w in zip(x['sum'],y['sum'],x['sum_abs'])]+[0])
    if ask or d or r or n or shape: print(i,a['from'],'coarse' if a['coarse'] else 'plain',a['wide'] and 'wide' or '','ask',ask,'|',d,'record',r,f"faces {x['faces']}>{y['faces']} corners {x['corners']}>{y['corners']} sum off {su:.1e} sampled floats {n} worst {off:.1e} shape {shape}")
