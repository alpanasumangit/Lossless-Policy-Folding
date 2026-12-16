"""Build eight editable draw.io pages from the paper and archived actor results.
All sizes below are expressed in approximate typeset points. S scales to canvas units.
Run this only to regenerate the diagrams from data. Preserve any manual edits separately.
"""
from pathlib import Path
import argparse, csv, json, math, subprocess, os
import xml.etree.ElementTree as ET
from contextlib import contextmanager
import numpy as np

D = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=D.parent/'generated')
parser.add_argument('--drawio', type=Path, help='Path to draw.io Desktop to export all eight individual pages as PDFs')
parser.add_argument('--results', type=Path, default=D/'results')
opt = parser.parse_args()
out = opt.out.resolve()
pages = out/'pages'
pdfs = out/'figures'
pages.mkdir(exist_ok=True, parents=True)
pdfs.mkdir(exist_ok=True)
paper = json.loads((D/'reported.json').read_text(encoding='utf-8'))
def records(name):
    with (opt.results/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

INK='#19222C'
BLUE='#204F7A'
GREY='#4B5661'
MID='#798692'
GRID='#C9D0D7'
TINT='#EEF3F8'
W='#FFFFFF'
S=4
def num(t):
    return f'{t*S:.4f}'.rstrip('0').rstrip('.') or '0'
def write_xml(path,elem):
    ET.indent(elem)
    ET.ElementTree(elem).write(path,encoding='utf-8',xml_declaration=True)
book=ET.Element('mxfile',host='app.diagrams.net',type='device',compressed='false')
class Page:
    def __init__(self,name,title,w,h):
        self.name=name
        self.n=len(book)+1
        self.page=ET.SubElement(book,'diagram',id=f'fig-{self.n}-{name}',name=f'{self.n:02}  {title}')
        model=ET.SubElement(self.page,'mxGraphModel',dx='0',dy='0',grid='0',gridSize='4',guides='1',tooltips='1',
            connect='1',arrows='1',fold='0',page='1',pageScale='1',pageWidth=num(w),pageHeight=num(h),
            background=W,math='0',shadow='0')
        self.root=ET.SubElement(model,'root')
        ET.SubElement(self.root,'mxCell',id='0')
        ET.SubElement(self.root,'mxCell',id='1',parent='0')
        self.parent='1'
        self.ox=self.oy=0
        self.w,self.h=w,h
        self.rect(0,0,w,h,W,'none',extra='pointerEvents=0;locked=1;movable=0;selectable=0;connectable=0;')
    def save(self):
        single=ET.Element('mxfile',host='app.diagrams.net',type='device',compressed='false')
        single.append(self.page)
        write_xml(pages/(self.name+'.drawio'),single)
    def cell(self,style,kind='vertex',value='',uid=None,**kw):
        return ET.SubElement(self.root,'mxCell',id=uid or f'{self.name}-{len(self.root)}',value=value,
            style=style,parent=self.parent,**{kind:'1'},**kw)
    def vertex(self,x,y,w,h,style,value='',uid=None):
        c=self.cell(style,value=value,uid=uid)
        ET.SubElement(c,'mxGeometry',x=num(x-self.ox),y=num(y-self.oy),width=num(w),height=num(h),**{'as':'geometry'})
        return c.get('id')
    @contextmanager
    def group(self,uid,x,y,w,h):
        old=self.parent,self.ox,self.oy
        self.parent=self.vertex(x,y,w,h,'group;collapsible=0;recursiveResize=1;',uid=uid)
        self.ox,self.oy=x,y
        yield
        self.parent,self.ox,self.oy=old
    def rect(self,x,y,w,h,fc=W,ec=GREY,lw=.65,extra='',shape='rectangle',uid=None):
        return self.vertex(x,y,w,h,f'shape={shape};rounded=0;fillColor={fc};strokeColor={ec};strokeWidth={num(lw)};shadow=0;gradientColor=none;'+extra,uid=uid)
    def text(self,x,y,t,size=8,c=INK,bold=False,a='center',w=None,italic=False,serif=False,html=False,rotation=0,bg='none',uid=None):
        t=str(t)
        font='Times New Roman' if serif else 'Arial'
        style=(f'text;html={int(html)};whiteSpace=nowrap;align={a};verticalAlign=middle;fontColor={c};fontFamily={font};'
               f'fontSize={num(size)};fontStyle={int(bold)+2*int(italic)};overflow=visible;strokeColor=none;'
               f'fillColor={bg};spacing=0;spacingTop=0;spacingBottom=0;spacingLeft=0;spacingRight=0;rotation={rotation};')
        if w is None:w=min(len(t)*size*.6+2, self.w)
        h=size*1.24
        return self.vertex(x-{'left':0,'center':w/2,'right':w}[a],y-h/2,w,h,style,t,uid)
    def stroke(self,pts,c=GREY,lw=.8,dash=False,arrow=False,uid=None,links=None):
        style=(f'edgeStyle=none;noEdgeStyle=1;rounded=0;curved=0;html=0;startArrow=none;endArrow={"block" if arrow else "none"};'
               f'endFill=1;endSize={num(3.9)};strokeColor={c};strokeWidth={num(lw)};'
               f'dashed={int(dash)};dashPattern=4 3;')
        opts={}
        if links:
            (src,sx,sy),(tgt,tx,ty)=links
            style+=f'exitX={sx};exitY={sy};exitDx=0;exitDy=0;entryX={tx};entryY={ty};entryDx=0;entryDy=0;exitPerimeter=0;entryPerimeter=0;'
            opts=dict(source=src,target=tgt)
        cell=self.cell(style,'edge',uid=uid,**opts)
        geo=ET.SubElement(cell,'mxGeometry',relative='1',**{'as':'geometry'})
        def point(parent,xy,**kw):
            x,y=xy
            ET.SubElement(parent,'mxPoint',x=num(x-self.ox),y=num(y-self.oy),**kw)
        if not links:
            point(geo,pts[0],**{'as':'sourcePoint'})
            point(geo,pts[-1],**{'as':'targetPoint'})
        if len(pts)>2:
            arr=ET.SubElement(geo,'Array',**{'as':'points'})
            for p in pts[1:-1]:point(arr,p)
        return cell.get('id')
    def line(self,x,y,X,Y,c=GREY,lw=.7,**kw):
        return self.stroke([(x,y),(X,Y)],c,lw,**kw)
    def link(self,src,tgt,path=(),start=(1,.5),end=(0,.5),c=GREY,lw=.9,dash=False,arrow=True):
        self.stroke([None,*path,None],c,lw,dash,arrow,links=((src,*start),(tgt,*end)))
    def box(self,uid,x,y,w,h,title,sub,hl=False):
        with self.group(uid,x,y,w,h):
            self.rect(x,y,w,h,TINT if hl else W,BLUE if hl else GREY,.95 if hl else .68)
            self.text(x+w/2,y+h/2-5.2,title,8.5,BLUE if hl else INK,True,w=w-1)
            self.text(x+w/2,y+h/2+5.8,sub,7.9,GREY,w=w-1)

# 1. The two paths and the arrows connecting the trained and serving versions.
p=Page('architecture','Regional service management',516,168)
p.text(2,7,'(a)  Federated training',9.3,INK,True,'left',130)
p.text(514,7,'Six synchronous rounds',8,GREY,False,'right',130)
for uid,x,w,t,s in [('streams',2,101,'Regional workloads','Three clients'),('local',121,102,'Local graph PPO','60 slots per client'),
                    ('mean',241,127,'Task-weighted mean','Interpolation factor β = 0.75'),('frozen',386,128,'Frozen checkpoint','Encoder, actor and critic')]:
    p.box(uid,x,19,w,34,t,s,uid=='frozen')
for a,b in [('streams','local'),('local','mean'),('mean','frozen')]:p.link(a,b)
p.link('mean','local',[(304.5,65),(172,65)],(.5,1),(.5,1),c=GREY,dash=True,lw=.78)
p.text(238.25,72,'Next round',7.8,GREY)
p.text(2,87,'(b)  Service decisions',9.3,INK,True,'left',140)
for uid,x,w,t,s in [('state',2,95,'Workload state','Graph + 22 features'),('body',113,94,'Encoder and body','128 features'),
                    ('actor',223,108,'Exported actor','Scores or contrasts'),('mask',347,70,'Risk mask','Eligible set'),('route',433,81,'Scheduler','Assign tasks')]:
    p.box(uid,x,100,w,34,t,s,uid=='actor')
for a,b in [('state','body'),('body','actor'),('actor','mask'),('mask','route')]:p.link(a,b)
p.link('frozen','actor',[(450,80),(277,80)],(.5,1),(.5,0),c=BLUE,lw=1.12)
p.text(368,72,'Export once',8.2,BLUE,True)
p.link('state','mask',[(49.5,146),(382,146)],(.5,1),(.5,1),c=GREY,lw=.8)
p.text(216,156,'State-dependent risk rule',8,GREY)
p.text(514,148,'Local, edge or cloud',7.75,GREY,False,'right',96)
p.save()

# 2. Every eligible cell is a native two-segment check, independent of font coverage.
p=Page('masks','Strategy eligibility',252,163)
allowed=([1,4,5,6,7,8,9],[1,4,5,6,7,8],[4,6,7,8])
labels=['Local','Nearest','Cloud','Defer','Least loaded','Neighbor','HEFT','Reliability','Balanced','Energy']
xcols=[146,190,233]
p.line(1,1,251,1,INK,.88)
for x,t,w in [(3,'Group',40),(52,'Strategy',70),(146,'Nominal',41),(190,'Elevated',41),(233,'High',33)]:
    p.text(x,9,t,8.2,INK,True,'left' if x<120 else 'center',w)
p.line(1,17,251,17,INK,.58)
for i,n,t in [(0,4,'Direct'),(4,3,'Load / DAG'),(7,3,'Adaptive')]:
    y=18+i*12.55
    if i:p.line(1,y,251,y,MID,.46)
    p.text(3,y+n*12.55/2,t,7.9,GREY,True,'left',48)
for i,lab in enumerate(labels):
    y=18+(i+.5)*12.55
    with p.group('strategy-'+str(i),51,y-6,199,12):
        p.text(52,y,lab,8.35,INK,False,'left',68)
        for j,x in enumerate(xcols):
            if i in allowed[j]:
                p.stroke([(x-3.15,y-.12),(x-1,y+2.14),(x+3.35,y-2.94)],BLUE,1.47,uid=f'tick-{i}-{j}')
            else:p.line(x-1.95,y,x+1.95,y,MID,.7,uid=f'blocked-{i}-{j}')
p.line(1,144,251,144,INK,.58)
p.text(3,152.5,'Eligible strategies',8.3,INK,True,'left',110)
for j,x in enumerate(xcols):p.text(x,152.5,len(allowed[j]),8.65,BLUE,True,w=16)
p.line(1,161.5,251,161.5,INK,.88)
p.save()

# 3. Additive fold, followed by a choice of reference on the active set.
p=Page('folding','Policy folding',516,127)
for x,t in [(2,'(a)  Trained actor'),(181,'(b)  Full export'),(349,'(c)  Fixed masks')]:
    p.text(x,7,t,9.3,INK,True,'left',144)
for x in [170,338]:
    p.line(x,2,x,48,GRID,.52)
    p.line(x,75,x,124,GRID,.52)
with p.group('features',2,49,21,25):
    p.rect(2,49,21,25)
    p.text(12.5,61.5,'u',11,INK,False,w=12,serif=True,italic=True)
for y,t,s,uid in [(20,'Action head','Lu', 'action'),(70,'Group head','PBu','group')]:
    with p.group(uid,43,y,89,33):
        p.rect(43,y,89,33)
        p.text(87.5,y+10.5,t,8.35,INK,True,w=87)
        p.text(87.5,y+22.4,'<i>'+s+'</i>  ·  '+('10 scores' if uid=='action' else '3 groups'),9.0,INK,w=87,serif=True,html=True)
    p.link('features',uid,[(31.5,61.5),(31.5,y+16.5)],lw=.8)
with p.group('sum',144,53.5,16,16):
    p.rect(144,53.5,16,16,W,INK,.95,shape='ellipse')
    p.text(152,61,'+',12.5,INK,False,w=15)
p.link('action','sum',[(152,36.5)],end=(.5,0),arrow=False)
p.link('group','sum',[(152,86.5)],end=(.5,1),arrow=False)
with p.group('flat',183,31,140,61):
    p.rect(183,31,140,61,TINT,BLUE,.87)
    p.text(253,43,'One affine head',8.8,BLUE,True,w=138)
    p.text(253,60.5,'F = L + PB',11.5,INK,False,w=138,italic=True,serif=True)
    p.text(253,79,'10 absolute scores',8.4,INK,w=138)
p.link('sum','flat',c=INK)
with p.group('contrast',352,20,161,83):
    p.rect(352,20,161,83,W,GREY,.72)
    p.text(432.5,32,'7 eligible actions',8.65,INK,True,w=158)
    for j in range(7):
        x=432.5+21.5*(j-3)
        p.rect(x-9,43,18,18,BLUE if j==4 else W,BLUE if j==4 else MID,.6)
        if j==4:p.text(x,52,'0',9.1,W,True,w=14)
        else:p.text(x,51.5,f'<i>d</i><sub>{j+1}</sub>',9.7,INK,w=15,serif=True,html=True)
    p.text(432.5,73.4,'<i>d</i><sub><i>a</i></sub> = (<i>F</i><sub><i>a</i></sub> − <i>F</i><sub><i>r</i></sub>)<i>u</i>',10.1,INK,w=154,serif=True,html=True)
    p.text(432.5,91,'6 contrasts and a zero reference',8.0,BLUE,True,w=157)
p.link('flat','contrast',c=INK)
for x,t in [(82,'Shared input and fixed groups'),(253,'Preserves every raw score'),(432.5,'Preserves masked probabilities')]:
    p.text(x,116,t,8.1,GREY,w=158)
p.save()

# 4. Native, linked vertices for an update connecting two components.
p=Page('bridge','Joining two components',252,113)
p.line(125,1,125,96,GRID,.52)
for k,(x,t) in enumerate([(0,'(a)  Existing masks'),(127,'(b)  Add mask {2, 4}')]):
    p.text(x+62,7,t,8.75,INK,True,w=119)
    for j,y in enumerate([30,72]):
        for i,xx in enumerate([x+19,x+105]):
            a=2*j+i+1
            with p.group(f'node-{k}-{a}',xx-8.5,y-8.5,17,17):
                p.rect(xx-8.5,y-8.5,17,17,BLUE if i==0 else W,BLUE if i==0 else GREY,.93)
                p.text(xx,y,a,8.8,W if i==0 else INK,True,w=14)
        p.link(f'node-{k}-{2*j+1}',f'node-{k}-{2*j+2}',arrow=False,lw=.95)
        p.text(x+62,y-7,f'<i>F</i><sub>{2*j+2}</sub> − <i>F</i><sub>{2*j+1}</sub>',9.1,INK,w=60,html=True,serif=True)
    p.text(x+62,92,['2 components, 2 rows','1 component, 3 rows'][k],8,INK,True,w=118)
p.link('node-1-1','node-1-3',start=(.5,1),end=(.5,0),c=BLUE,lw=1.65,arrow=False)
p.link('node-1-2','node-1-4',start=(.5,1),end=(.5,0),c=GREY,lw=.9,arrow=False,dash=True)
p.text(189,44,'New offset',7.55,BLUE,True,w=70)
p.text(189,54,'<i>F</i><sub>3</sub> − <i>F</i><sub>1</sub>',9.3,BLUE,w=70,html=True,serif=True)
p.text(126,106,'Filled squares mark the original reference actions.',7.9,GREY,w=246)
p.save()

# 5. Intervals and estimates in their respective units. Endpoints come from the study.
p=Page('equivalence','Service equivalence',516,132)
for k,(name,l,h,lo,hi,target,ttl,ticks) in enumerate([
    ('latency',.935,1.065,.95,1.05,1.,'(a)  Latency ratio, H / F',[.94,.96,.98,1,1.02,1.04,1.06]),
    ('violation_pp',-.62,.62,-.5,.5,0.,'(b)  Deadline violations, H − F (pp)',[-.5,-.25,0,.25,.5])]):
    a=2+262*k
    X=lambda v:a+40+(v-l)/(h-l)*205
    p.text(a,7.5,ttl,9.3,INK,True,'left',243)
    with p.group(name+'-scale',a+39,21,207,109):
        p.rect(X(lo),21,X(hi)-X(lo),90,TINT,'none')
        for m in (lo,hi):p.line(X(m),21,X(m),111,BLUE,.68,dash=True)
        p.line(X(target),21,X(target),111,GREY,.73)
        p.line(X(l),111,X(h),111,GREY,.56)
        for v in ticks:
            p.line(X(v),111,X(v),114,GREY,.55)
            p.text(X(v),121.5,(f'{v:.2f}' if k==0 else f'{v:g}').replace('-','−'),8.05,GREY,w=25)
    for j,(v,r,s) in enumerate(paper[name]):
        y=51+j*44
        col=BLUE if j==0 else INK
        with p.group(name+'-'+paper['engines'][j],a,y-25,245,32):
            p.text(a+33,y,paper['engines'][j],8.35,INK,False,'right',33)
            p.line(X(r),y,X(s),y,col,1.5)
            for end in (r,s):p.line(X(end),y-3.65,X(end),y+3.65,col,.98)
            z=4.75 if j==0 else 6.3
            p.rect(X(v)-z/2,y-z/2,z,z,BLUE if not j else W,col,1.0,shape='rectangle' if not j else 'rhombus')
            label=(f'{v:.4f}   [{r:.4f}, {s:.4f}]' if k==0 else f'{v:.3f}   [{r:.3f}, {s:.3f}]').replace('-','−')
            p.text(X(target),y-15.85,label,8.25,INK,w=119,bg=TINT)
p.save()

# 6. Baseline-aligned bars, with a filled and an outlined series.
p=Page('strategy','Routing choices',252,139)
for j,(x,lab,width) in enumerate([(18,'H-FedGMRL',61),(106,'FedGraph-PPO+Safety',118)]):
    p.rect(x,4.6,12,5.8,BLUE if j==0 else W,BLUE if j==0 else GREY,.8)
    p.text(x+16,7.6,lab,8.15,INK,False,'left',width)
X=lambda v:52+4.83*v
for v in [0,10,20,30,40]:
    p.line(X(v),19,X(v),109,GREY if v==0 else GRID,.6 if v==0 else .45)
    p.text(X(v),116,v,7.95,GREY,w=12)
for j,lab in enumerate(paper['strategies']):
    y=34+30*j
    with p.group('policy-'+lab,1,y-12,245,24):
        p.text(45.5,y,lab,8.45,INK,False,'right',44)
        for k,v in enumerate([paper['H_pct'][j],paper['F_pct'][j]]):
            col=[BLUE,GREY][k]
            yy=y-5.15+k*10.3
            p.rect(X(0),yy-3.14,X(v)-X(0),6.28,BLUE if k==0 else W,col,.7)
            p.text(X(v)+3.1,yy,f'{v:.1f}',8.0,col,k==0,'left',18,bg=W)
p.text(147,131,'Share of decisions (%)',8.45,INK,w=185)
p.save()

# 7. Empirical CDF and box plots for the projected-input stress test.
case=records('cases.csv')
def metrics(rows,bits,key,op):
    sub=[z for z in case if z['design']=='projected' and int(z['outputs'])==rows and int(z['storage'])==bits]
    assert len(sub)==48*3
    return np.array([op([float(z[key]) for z in sub if int(z['actor'])==n]) for n in range(48)])
p=Page('precision','Storage precision',516,151)
p.text(2,7,'(a)  Maximum probability error',9.3,INK,True,'left',224)
p.text(268,7,'(b)  Action changes after FP16 storage',9.3,INK,True,'left',242)
X=lambda v:36+(math.log10(v)+7)*52
Y=lambda v:116-91*v
for j in range(5):
    xx=X(10.**(j-7))
    p.line(xx,22,xx,116,MID if j==2 else GRID,.48,dash=j==2)
    p.text(xx,124.5,'10<sup>−'+str(7-j)+'</sup>',8.05,GREY,w=22,html=True)
    p.text(29.5,Y(j/4),f'{j/4:.2f}',7.8,GREY,False,'right',20)
    p.line(33,Y(j/4),36,Y(j/4),GREY,.56)
p.line(36,22,36,116,GREY,.56)
p.line(36,116,244,116,GREY,.56)
p.text(6.5,69.5,'Fraction of actors',8.1,INK,w=89,rotation=270)
p.text(140,141,'Maximum absolute error per actor',8.3,INK,w=210)
for q in [32,16]:
    for n,c in [(10,BLUE),(6,INK)]:
        vals=np.sort(metrics(n,q,'max_prob_error',max))
        assert 1e-7<vals[0] and vals[-1]<1e-3
        x0,x1=(36,140) if q==32 else (140,244)
        assert x0<X(vals[0])<X(vals[-1])<x1
        pts=[(x0,Y(0))]
        for i,v in enumerate(vals):
            pts.extend([(X(v),Y(i/48)),(X(v),Y((i+1)/48))])
        pts.append((x1,Y(1)))
        p.stroke(pts,c,1.12,dash=(n==6),uid=f'ecdf-{q}-{n}')
for x,t in [(51,'FP32'),(181,'FP16')]:p.text(x,41,t,7.95,INK,True,w=28)
for j,t in enumerate(['10 rows','6 rows']):
    yy=76+14*j
    p.line(150,yy,165,yy,INK if j else BLUE,1.1,dash=bool(j))
    p.text(169,yy,t,8.05,INK,False,'left',28,bg=W)
X=lambda v:308+(v-34)*11.5
for v in range(34,49,2):
    p.line(X(v),28,X(v),116,GRID,.48)
    p.text(X(v),124.5,v,7.85,GREY,w=14)
p.line(X(34),116,X(48),116,GREY,.56)
p.text(512,21,'Mean',7.9,INK,True,'right',31)
for j,n in enumerate([10,7,6]):
    y=42+j*29
    vals=metrics(n,16,'changed',sum)/768*100
    low,q1,med,q3,high=np.percentile(vals,[0,25,50,75,100])
    assert 34<=low and high<=48
    with p.group(f'box-{n}',267,y-8,246,16):
        p.text(301,y,f'{n} rows',8.2,INK,False,'right',34)
        p.line(X(low),y,X(high),y,GREY,.85)
        for v in [low,high]:p.line(X(v),y-3.1,X(v),y+3.1,GREY,.88)
        p.rect(X(q1),y-4.9,X(q3)-X(q1),9.8,TINT,BLUE,.9)
        p.line(X(med),y-4.9,X(med),y+4.9,INK,1.5)
        p.text(512,y,f'{vals.mean():.2f}%',8.1,BLUE,True,'right',34)
p.text(388.5,141,'Projected decisions changed (%)',8.3,INK,w=194)
p.save()

# 8. Entire ranges and central 90% of the 40 actor-level times.
times=records('timing.csv')
p=Page('timing','Actor CPU timings',516,174)
labels=['Two heads','Packed','Grouped (7)','Flat (10)','Flat (7)','Contrast (6)']
for i,(mode,title) in enumerate([('project','(a)  Output computation'),('greedy','(b)  Greedy selection')]):
    a=2+263*i
    p.text(a,7,title,9.3,INK,True,'left',180)
    X=lambda v:a+51+(v-.5)*32.0
    p.text(a+211,22.5,'P50',8.05,INK,True,'right',29)
    p.text(a+246,22.5,'P95',8.05,INK,True,'right',29)
    for v in [1,2,3,4]:
        p.line(X(v),28,X(v),142,GRID,.48)
        p.text(X(v),150,v,7.9,GREY,w=12)
    p.line(X(.5),142,X(4.6),142,GREY,.56)
    p.text(X(2.55),165,'Time per call (µs)',8.25,INK,w=123)
    for j,v in enumerate(['split','packed','group7','fold10','fold7','contrast6']):
        y=37+j*18.8
        sub=[t for t in times if t['variant']==v and t['mode']==mode]
        assert len(sub)==40*7
        vals=np.array([np.median([float(t['ns_per_call']) for t in sub if int(t['actor'])==k])/1000 for k in range(40)])
        lo,p05,med,p95,hi=np.percentile(vals,[0,5,50,95,100])
        assert .5<=lo and hi<=4.6
        with p.group(mode+'-'+v,a,y-7,246,14):
            p.text(a+45,y,labels[j],8.0,INK,False,'right',45)
            p.line(X(lo),y,X(hi),y,MID,.75)
            for q in [lo,hi]:p.line(X(q),y-2.2,X(q),y+2.2,MID,.73)
            p.line(X(p05),y,X(p95),y,BLUE,4.05)
            p.line(X(med),y-4.5,X(med),y+4.5,INK,1.14)
            p.text(a+211,y,f'{med:.3f}',8,INK,False,'right',28)
            p.text(a+246,y,f'{p95:.3f}',8,INK,False,'right',28)
p.save()
assert len(book)==8
write_xml(out/'TNSM_Figures.drawio',book)
for page in book:
    cells=page.findall('.//mxCell')
    ids={z.attrib['id'] for z in cells}
    assert len(ids)==len(cells)
    for z in cells:
        for attr in ['parent','source','target']:
            if attr in z.attrib:assert z.attrib[attr] in ids
    print(page.attrib['name'],len(cells)-2,'native elements')
if opt.drawio:
    subprocess.run([str(opt.drawio.resolve()),'-x','-f','pdf','--theme','light','--crop','-o',str(pdfs),str(pages)],
                   check=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    for f in pages.glob('*.drawio'):
        assert (pdfs/(f.stem+'.pdf')).is_file(), f
