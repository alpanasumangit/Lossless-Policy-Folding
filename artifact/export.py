"""Linear actor export and additive mask-family updates. No training code required.
Inputs are bias-augmented arrays. Action IDs are zero-based and ordered.
All functions expect simultaneous affine heads with a common input.
"""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import argparse
import csv,json,io
import numpy as np

def fold(low,group,ids):
    low=np.asarray(low,dtype='float64')
    group=np.asarray(group,dtype='float64')
    ids=np.asarray(ids)
    if (low.ndim!=2 or group.ndim!=2 or low.shape[1]!=group.shape[1] or
        ids.shape!=(len(low),) or ids.dtype.kind not in 'iu' or
        (ids<0).any() or (ids>=len(group)).any()): raise ValueError('Inconsistent actor shapes')
    result=low+group[ids]
    if not np.isfinite(result).all():raise ValueError('Nonfinite scores')
    return result

def mask_key(mask):
    out=tuple(sorted(set(int(a) for a in mask)))
    if not out or out[0]<0:raise ValueError('A mask must contain at least one action')
    return out

def blocks(masks):
    all_sets=[]
    for m in masks:
        both=set(mask_key(m));keep=[]
        for c in all_sets:
            if c & both: both.update(c)
            else:keep.append(c)
        all_sets=keep+[both]
    if not all_sets:raise ValueError('Empty support family')
    return sorted(tuple(sorted(s)) for s in all_sets)

@dataclass
class Head:
    # A forest. Each non-root node stores child minus parent coefficients.
    roots:tuple
    links:tuple
    coeff:np.ndarray

    def decode(self):
        result={r:(r,np.zeros(self.coeff.shape[1],dtype=float)) for r in self.roots}
        for (a,b),v in zip(self.links,self.coeff):
            if a in result or b not in result:raise ValueError('Invalid forest')
            r,u=result[b];result[a]=(r,u+v)
        return result

    def logits(self,mask,u):
        m=mask_key(mask);ref=self.decode()
        if any(i not in ref for i in m) or len({ref[i][0] for i in m})!=1:
            raise ValueError('Unknown action or missing relative offset. Update before use.')
        return np.array([ref[i][1]@u for i in m])

    def save(self,target):
        # A real rollout would bind these tensors to a policy and mask version.
        np.savez(target,roots=np.array(self.roots,dtype=int),
                 links=np.array(self.links,dtype=int).reshape(-1,2),coeff=self.coeff)

    @staticmethod
    def load(source):
        with np.load(source,allow_pickle=False) as z:
            h=Head(tuple(z['roots'].tolist()),tuple(map(tuple,z['links'].tolist())),z['coeff'])
        if h.coeff.ndim!=2 or len(h.links)!=len(h.coeff):raise ValueError('Missing row')
        h.decode()
        return h

def compile_head(F,masks,preferred=None):
    roots=[];edges=[]
    for c in blocks(masks):
        r=preferred if preferred in c else c[0]
        roots.append(r);edges.extend((i,r) for i in c if i!=r)
    return Head(tuple(roots),tuple(edges),np.array([F[i]-F[j] for i,j in edges]).reshape(-1,F.shape[1]))

def patch(F,head,new_mask):
    # Run at the server. F is the original absolute matrix for exactly this version.
    m=mask_key(new_mask);ref=head.decode()
    unseen=tuple(a for a in m if a not in ref)
    joined=sorted({ref[a][0] for a in m if a in ref})+list(unseen)
    edges=tuple((a,joined[0]) for a in joined[1:])
    return unseen,edges,np.array([F[i]-F[j] for i,j in edges]).reshape(-1,F.shape[1])

def apply_patch(head,message):
    # Run at the receiver. No original absolute coefficients are needed here.
    unseen,new,co=message
    if head.coeff.dtype!=co.dtype:raise ValueError('Use matching precision')
    roots=set(head.roots).union(unseen)
    for a,b in new:
        if a not in roots or b not in roots or a==b:raise ValueError('Invalid offset')
        roots.remove(a)
    # Add offsets before existing links to keep topological order.
    result=Head(tuple(sorted(roots)),new+head.links,np.concatenate([co,head.coeff],axis=0))
    result.decode()
    return result

def roundtrip(head):
    buf=io.BytesIO();head.save(buf);buf.seek(0)
    return Head.load(buf)

def study(out):
    rng=np.random.default_rng(8219)
    F=fold(rng.standard_normal((10,129)),rng.standard_normal((3,129)),[0,0,0,0,1,1,1,2,2,2])
    masks=[[1,4,5,6,7,8,9],[1,4,5,6,7,8],[4,6,7,8]]
    start=roundtrip(compile_head(F,masks,preferred=7))
    assert len(start.links)==6
    rows=[]
    for bits in range(1,1024):
        m=[j for j in range(10) if bits&(1<<j)]
        msg=patch(F,start,m);new=apply_patch(start,msg)
        C=blocks(masks+[m]);rank=sum(len(c)-1 for c in C)
        assert len(new.links)==rank and len(msg[1])==rank-6
        base=new.decode();err=0
        for component in C:
            first=component[0]
            for a in component:
                assert base[a][0]==base[first][0]
                err=max(err,float(np.max(np.abs((base[a][1]-base[first][1])-(F[a]-F[first])))))
        assert err<1e-12
        rows.append(dict(bitmask=bits,added_ids=len(msg[0]),new_rows=len(msg[1]),max_coefficient_error=err))
    # Disconnected test: link two components through a non-root action.
    sep=roundtrip(compile_head(F,[[0,1],[2,3]]))
    try: sep.logits([1,3],np.ones(129))
    except ValueError:pass
    else:raise AssertionError('Merge should require a new offset')
    msg=patch(F,sep,[1,3]);assert len(msg[1])==1
    joint=roundtrip(apply_patch(sep,msg))
    assert np.allclose(np.diff(joint.logits([1,3],np.ones(129))),np.diff(F[[1,3]]@np.ones(129)))
    print('Number of one-mask updates by additional rows:',np.bincount([r['new_rows'] for r in rows]))
    print('Worst absolute coefficient discrepancy:',max(r['max_coefficient_error'] for r in rows))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'updates.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'rerun')
    study(p.parse_args().out)
