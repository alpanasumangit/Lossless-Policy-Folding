"""Actor-only tests. No trained checkpoint, workload or simulator is used here.
Python 3.12 + NumPy. Use --out to avoid overwriting a previous measurement.
"""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import argparse,csv,gc,platform,sys,time,itertools,json,hashlib
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_info, threadpool_limits
PARSER=argparse.ArgumentParser(description=__doc__)
PARSER.add_argument('--out',type=Path,default=Path(__file__).parent/'rerun')
PARSER.add_argument('--skip-timing',action='store_true')
SEED=1729
# Analysis ordering, not a claim about the original checkpoint serialization.
labels=['local','nearest','cloud','defer','least','neighbor','HEFT','reliability','balanced','energy']
groups=np.array([0,0,0,0,1,1,1,2,2,2])
masks=[np.array(a) for a in [[1,4,5,6,7,8,9],[1,4,5,6,7,8],[4,6,7,8]]]
active=masks[0]
names=['nominal','elevated','high']
anchor=7
rows=active[active!=anchor]
H=128

def savecsv(path,records):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)

def sample(r):
    W=(r.standard_normal((13,H))/np.sqrt(H)).astype(np.float32)
    b=(.1*r.standard_normal(13)).astype(np.float32)
    return W,b

def fuse(X):
    a=X.astype(np.float64)
    return a[:10]+a[10:][groups]

def contrast(a):
    return a[rows]-a[anchor]

def softmax(z):
    e=np.exp(z-z.max(1,keepdims=True))
    return e/e.sum(1,keepdims=True)

def lookup(a):
    idx={v:i for i,v in enumerate(a)}
    return [np.array([idx[v] for v in m]) for m in masks]

def components(family):
    blocks=[set(m) for m in family]
    out=[]
    while blocks:
        b=blocks.pop()
        while True:
            linked=[m for m in blocks if m & b]
            if not linked:break
            for m in linked:
                b.update(m);blocks.remove(m)
        out.append(sorted(b))
    return sorted(out)

def exhaust():
    # Every nonempty family of nonempty masks on four named actions.
    rr=np.random.default_rng(2721)
    menus=[tuple(i for i in range(4) if (u>>i)&1) for u in range(1,16)]
    W=rr.standard_normal((4,5))
    h=np.r_[rr.standard_normal(4),1.]
    z=W@h
    # Cache an independent incidence-rank calculation for each of 64 edge sets.
    edges=list(itertools.combinations(range(4),2))
    inc={e:np.eye(4)[e[0]]-np.eye(4)[e[1]] for e in edges}
    ranks={}
    hist=np.zeros(4,int);checks=0;err=0.;bad=0
    for k in range(1,2**len(menus)):
        fam=[m for j,m in enumerate(menus) if (k>>j)&1]
        comps=components(fam)
        E=frozenset(e for m in fam for e in itertools.combinations(m,2))
        if E not in ranks:
            ranks[E]=int(np.linalg.matrix_rank(np.stack([inc[e] for e in E]))) if E else 0
        rank=sum(len(c)-1 for c in comps)
        assert ranks[E]==rank
        hist[rank]+=1
        recon=np.full(4,np.nan)
        for c in comps:
            recon[c]=(W[c]-W[c[0]])@h
        for m in fam:
            ids=list(m);x=z[ids];y=recon[ids]
            err=max(err,float(np.max(np.abs((x-x[0])-(y-y[0])))))
            bad+=int(np.argmax(x)!=np.argmax(y))
            checks+=1
    assert not bad and checks==245760 and err<1e-12
    return dict(families=int(hist.sum()),comparisons=checks,rank_histogram=hist.tolist(),
                max_contrast_error=err,changed_decisions=bad,distinct_graphs=len(ranks))

def decisions():
    r=np.random.default_rng(SEED); rec=[]
    by7=lookup(active); by6=lookup(np.r_[rows,anchor])
    for a in range(48):
        W,b=sample(r);F=fuse(W);d=fuse(b)
        for k,m in enumerate(masks):
            x=r.standard_normal((256,H)).astype(np.float32)
            truth=x.astype(float)@F[m].T+d[m]
            pair=np.argsort(-truth,axis=1,kind='stable')[:,:2]
            u,v=m[pair[:,0]],m[pair[:,1]]
            diff=F[u]-F[v]
            gap=(x*diff).sum(1)+d[u]-d[v]
            # Fix the difference for the original top pair. Keep every projected row,
            # even when a third strategy overtakes the constructed pair.
            y=(x.astype(float)-diff*((gap-1e-4)/np.sum(diff**2,axis=1))[:,None]).astype(np.float32)
            for design,X in [('Gaussian',x),('projected',y)]:
                L=X@W[:10].T+b[:10];G=X@W[10:].T+b[10:]
                Z=(L+G[:,groups])[:,m].astype(float)
                best=Z.argmax(axis=1)
                sort=np.sort(Z,axis=1);margin=sort[:,-1]-sort[:,-2]
                prob=softmax(Z)
                for count,U,t,idx in [(10,F,d,m),(7,F[active],d[active],by7[k]),(6,contrast(F),contrast(d),by6[k])]:
                    for storage in [32,16]:
                        typ=np.float32 if storage==32 else np.float16
                        A=U.astype(typ).astype(np.float32);B=t.astype(typ).astype(np.float32)
                        Q=X@A.T+B
                        if count==6: Q=np.column_stack([Q,np.zeros(len(Q),np.float32)])
                        pred=Q[:,idx].astype(float)
                        dev=pred-Z
                        osc=np.ptp(dev,axis=1)
                        cert=margin>osc
                        changed=pred.argmax(1)!=best
                        assert not np.any(cert & changed)
                        diffp=np.max(np.abs(softmax(pred)-prob),axis=1)
                        rec.append(dict(actor=a,mask=names[k],design=design,outputs=count,storage=storage,
                            n=len(X),certified=int(cert.sum()),changed=int(changed.sum()),false_cert=int((cert&changed).sum()),
                            max_osc=float(osc.max()),max_prob_error=float(diffp.max()),n_gap_lt_2e4=int((margin<2e-4).sum())))
    return rec

def bench():
    rng=np.random.default_rng(9473)
    by7=lookup(active); by6=lookup(np.r_[rows,anchor]);records=[]
    for actor in range(40):
        W,b=sample(rng);F=fuse(W).astype('f');d=fuse(b).astype('f')
        C=contrast(fuse(W)).astype('f');e=contrast(fuse(b)).astype('f')
        U=F[active];v=d[active]
        L=W[:10];u=b[:10];G=W[10:];t=b[10:]
        # Grouped active-only: remove the three never-admitted low-level rows.
        L7=L[active];u7=u[active];g7=groups[active]
        def split(x):return L@x+u+(G@x+t)[groups]
        def packed(x):
            a=W@x+b
            return a[:10]+a[10:][groups]
        def sparse(x):return L7@x+u7+(G@x+t)[g7]
        def ten(x):return F@x+d
        def seven(x):return U@x+v
        def six(x):return C@x+e
        functions=dict(split=split,packed=packed,group7=sparse,fold10=ten,fold7=seven,contrast6=six)
        maps=dict(split=masks,packed=masks,group7=by7,fold10=masks,fold7=by7,contrast6=by6)
        xs=list(rng.standard_normal((300,H)).astype('f'))
        seq=[(x,i%3) for i,x in enumerate(xs)]
        scratch=np.zeros(7,dtype='f')
        def run(name,mode):
            f=functions[name];mm=maps[name];tag=0
            if mode=='project':
                for x in xs:out=f(x)
            elif name=='contrast6':
                for x,i in seq:
                    scratch[:6]=f(x)
                    tag+=int(masks[i][scratch[mm[i]].argmax()])
            else:
                for x,i in seq:tag+=int(masks[i][f(x)[mm[i]].argmax()])
            return tag
        jobs=list(itertools.product(functions,['project','greedy']))
        order=rng.permutation(len(jobs))
        for j in order:run(*jobs[j])
        for rep in range(7):
            tags=set()
            for j in rng.permutation(len(jobs)):
                name,mode=jobs[j]
                t0=time.perf_counter_ns()
                tag=run(name,mode)
                elapsed=time.perf_counter_ns()-t0
                if mode=='greedy': tags.add(tag)
                records.append(dict(actor=actor,rep=rep,variant=name,mode=mode,n=len(xs),
                                    ns_per_call=elapsed/len(xs),checksum=tag))
            if len(tags)!=1: print('Greedy checksums differ in timing block',actor,rep)
    return records

def summarize(rows,times):
    tests=[];speed=[]
    for design,count,storage in itertools.product(['Gaussian','projected'],[10,7,6],[32,16]):
        parts=[r for r in rows if (r['design'],r['outputs'],r['storage'])==(design,count,storage)]
        line=dict(design=design,outputs=count,storage=storage)
        for key in ['n','changed','certified','false_cert','n_gap_lt_2e4']:line[key]=sum(r[key] for r in parts)
        for key in ['max_prob_error','max_osc']:line[key]=max(r[key] for r in parts)
        tests.append(line)
    if times:
        for variant in ['split','packed','group7','fold10','fold7','contrast6']:
            for mode in ['project','greedy']:
                vals=[np.median([r['ns_per_call'] for r in times if r['variant']==variant and r['mode']==mode and r['actor']==a])/1000 for a in range(40)]
                speed.append(dict(variant=variant,mode=mode,p50=float(np.median(vals)),p95=float(np.percentile(vals,95))))
    return dict(tests=tests,timing_us=speed)

def main():
    args=PARSER.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    if any((out/s).exists() for s in ['summary.json','cases.csv','timing.csv']):raise SystemExit('Choose a new --out directory.')
    with threadpool_limits(limits=1):
        info=[{k:v for k,v in x.items() if k in ('internal_api','version','threading_layer','num_threads','architecture')} for x in threadpool_info()]
        g=exhaust()
        rec=decisions()
        gc.disable()
        try: times=[] if args.skip_timing else bench()
        finally: gc.enable()
    savecsv(out/'cases.csv',rec)
    if times:savecsv(out/'timing.csv',times)
    s=summarize(rec,times);s['graph_check']=g
    s['platform']=dict(system=platform.platform(),python=sys.version.split()[0],numpy=np.__version__,threadpools=info)
    s['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'summary.json').write_text(json.dumps(s,indent=2)+'\n',encoding='utf8')
    print(g)
    for a in s['tests']:print(a['design'],a['outputs'],a['storage'],a['changed'],a['certified'],a['n_gap_lt_2e4'],'%.3g'%a['max_prob_error'])
    for z in s['timing_us']:print(z['variant'],z['mode'],round(z['p50'],4),round(z['p95'],4))

if __name__=='__main__': main()
