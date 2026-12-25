# %% Settings
import torch, math, time, random, json, shutil
from torch import nn
import torch.nn.functional as F
import pandas as pd
from pathlib import Path
D='cuda' if torch.cuda.is_available() else 'cpu'
# %% Local digital descriptors
class Lift(nn.Module):
 def __init__(self,soft=False):
  super().__init__();self.soft=soft
  if soft:self.t=nn.Parameter(torch.logit(torch.arange(1,5)/5))
 def forward(self,x):
  if not self.soft:m=(x[:,:,None]>x.new_tensor([.2,.4,.6,.8])[None,None,:,None,None]).float().flatten(1,2)
  if self.soft:m=((x[:,:,None]-self.t.sigmoid()[None,None,:,None,None])*16).sigmoid().flatten(1,2)
  m=F.pad(m,(2,)*4)
  def s(z,h,w): return F.avg_pool2d(z,(h,w),1,divisor_override=1)
  a=s(m,5,5); u=m[...,1:]*m[...,:-1]
  e=s(u,5,4)+s(m[:,:,1:]*m[:,:,:-1],4,5)
  f=s(u[:,:,1:]*u[:,:,:-1],4,4)
  return torch.cat([a/25,(4*a-2*e)/(5*math.sqrt(2*math.pi)),a-e+f],1)
# %% Algebra and control operators
# Basis area, half perimeter, Euler. Product is reversal of convolution.
# alt alternates within each block; dual is a learned Toeplitz extension.
class Val(nn.Module):
 def __init__(self,i,o,k,stride,kind):
  super().__init__();self.kind=kind;self.s=stride;self.p=k//2
  n={'tri':6,'dual':5}.get(kind,3)
  self.w=nn.Parameter(torch.randn(n,o,i,k,k)/math.sqrt(i*k*k))
  r=torch.randn(3,3,3,generator=torch.Generator().manual_seed(TABLE))
  self.register_buffer('r',r/r.square().sum((1,2),keepdim=True).sqrt())
 def kernel(self):
  a,b,c,*d=self.w.unbind();z=torch.zeros_like(a);k=self.kind
  h=math.pi/2
  rows=[[a,z,z],[b,a,z],[c,h*b,a]]
  if k=='product':rows=[[c,h*b,a],[z,c,b],[z,z,c]]
  if k=='tri':rows=[[a,z,z],[b,c,z],d]
  if k=='shuffle':rows=[[b,z,z],[a,c,z],[a,h*b,a]]
  if k=='dual':rows=[[a,d[0],d[1]],[b,a,d[0]],[c,b,a]]
  if k=='random':
   t=torch.einsum('ijk,kopxy->iojpxy',self.r,self.w)
   return t.flatten(0,1).flatten(1,2)
  return torch.cat([torch.cat(row,1) for row in rows])
 def forward(self,x):return F.conv2d(x,self.kernel(),stride=self.s,padding=self.p)
class Act(nn.Module):
 def forward(self,x):
  a,b,c=x.chunk(3,1);s=a.sigmoid();d=s*(1-s);g=s+a*d
  return torch.cat([a*s,g*b,g*c+.5*(2*d+a*d*(1-2*s))*b.square()],1)
class Block(nn.Module):
 def __init__(self,i,o,s,kind):
  super().__init__()
  def conv(i,o,k,s,second=False):
   op=('product' if second else 'conv') if kind=='alt' else kind
   return nn.Conv2d(3*i,3*o,k,s,k//2,bias=False) if kind.startswith('dense') else Val(i,o,k,s,op)
  act=Act if kind=='jet' else nn.SiLU
  self.f=nn.Sequential(conv(i,o,3,s),nn.BatchNorm2d(3*o),act(),conv(o,o,3,1,True),nn.BatchNorm2d(3*o))
  self.skip=nn.Identity() if i==o and s==1 else nn.Sequential(conv(i,o,1,s),nn.BatchNorm2d(3*o))
  self.act=act()
 def forward(self,x):return self.act(self.f(x)+self.skip(x))
class Hybrid(nn.Module):
 def __init__(self,soft):super().__init__();self.lift=Lift(soft is True);self.zero=soft is None
 def forward(self,x):return torch.cat([torch.cat([u,v],1) for u,v in zip(x.chunk(3,1),(x.new_zeros(len(x),36,*x.shape[2:]) if self.zero else self.lift(x)).chunk(3,1))],1)
def net(kind,w):
 hybrid=kind in ('soft','hard','zero');i=13 if hybrid else 1
 layers=[Hybrid(None) if kind=='zero' else Hybrid(kind=='soft') if hybrid else nn.Identity()]
 for j in range(3):
  o=w*2**j;layers.append(Block(i,o,1 if j==0 else 2,kind));i=o
 return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(3*i,C))
def params(m):return sum(p.numel() for p in m.parameters())
TABLE=17
# %% Verify against dense triangular kernel
v=Val(2,3,3,1,'val').double();x=torch.randn(4,6,8,8,dtype=torch.double);a,b,c=v.w.unbind();z=torch.zeros_like(a)
K=torch.cat([torch.cat(row,1) for row in [[a,z,z],[b,a,z],[c,b*math.pi/2,a]]]);torch.testing.assert_close(v(x),F.conv2d(x,K,padding=1))
assert Lift()(torch.ones(1,3,8,8))[0,-1,4,4]==1
p=Val(2,3,3,1,'product').double()
with torch.no_grad():p.w.copy_(v.w.flip(0))
def rev(x):return torch.cat(x.chunk(3,1)[::-1],1)
torch.testing.assert_close(p(x),rev(v(rev(x))))
def clock():
 if D=='cuda':torch.cuda.synchronize()
 return time.perf_counter()
@torch.no_grad()
def acc(m):
 m.eval();return 100*torch.cat([m(X[ix].to(D)).argmax(1).cpu() for ix in va.split(B)]).eq(Y[va]).float().mean().item()
import os,numpy as np,hashlib
from scipy.ndimage import label,binary_fill_holes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
MODE=os.getenv('V3_MODE','pilot');N,E,seeds,w,B={'smoke':(32,1,[42],3,16),'pilot':(1500,10,[42],12,128),'full':(6000,25,[42,43,44],12,128)}[MODE]
if D=='cpu':torch.set_num_threads(2)
root=Path(os.getenv('V3_OUT','results'))/('ValConv_V3_'+MODE+'_'+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]);root.mkdir(exist_ok=True,parents=True)
shutil.copyfile(__file__,root/'source.py')
def synth(n,s):
 rng=np.random.default_rng(2026+s);xs=[];ys=[];stats=[];Y0,X0=np.mgrid[:32,:32]
 for _ in range(n*300):
  y=len(xs)%C;m=np.zeros((32,32),bool)
  for j in rng.choice(4,y+1 if task=='components' else rng.integers(1,5),replace=False):
   x,z=rng.uniform(-1,1,2)+[8+15*(j%2),8+15*(j//2)]
   t=rng.uniform(-.12,.12)+(rng.uniform(.5,1.05) if task=='rotation' and s==2 else 0)
   u=(X0-x)*np.cos(t)+(Y0-z)*np.sin(t);v=(Y0-z)*np.cos(t)-(X0-x)*np.sin(t)
   if task=='deformation' and s==2:u+=1.5*np.sin(v*.7)
   q=(u/rng.uniform(4.2,6))**2+(v/rng.uniform(3.6,5))**2
   m|=(q<=1)&(q>rng.choice([-.1,-.1,.18]))
  c=label(m)[1];h=label(binary_fill_holes(m,structure=np.ones((3,3))) & ~m,np.ones((3,3)))[1]
  a=int(m.sum());p=4*a-2*int((m[:,1:]&m[:,:-1]).sum()+(m[1:]&m[:-1]).sum())
  if {'components':c-1,'area':int(a>=160),'perimeter':int(p>=110)}.get(task,c-h)!=y:continue
  k=m.tobytes()
  if k in seen:continue
  seen.add(k);xs.append(m);ys.append(y);stats.append([a,p])
  if len(xs)==n:break
 assert len(xs)==n
 return torch.tensor(np.stack(xs),dtype=torch.float32)[:,None].repeat(1,3,1,1),torch.tensor(ys),np.array(stats)
def run(kind,seed,f):
 global TABLE,va
 TABLE=int(kind[6:]) if kind.startswith('random') else 17
 key=f'{task}_{kind}_{seed}_{f}';path=root/(key+'.json')
 if path.exists():return
 op='random' if kind.startswith('random') else kind;width=w
 if kind.startswith('dense'):
  target=params(net('dual' if kind=='dense_dual' else 'conv',w));width=min(range(1,w+1),key=lambda j:abs(params(net('dense',j))-target))
 torch.manual_seed(seed);m=net(op,width).to(D);opt=torch.optim.AdamW(m.parameters(),lr=.002);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
 idx=tr if f==1 else torch.tensor(train_test_split(tr.numpy(),train_size=f,stratify=Y[tr].numpy(),random_state=42)[0]);rows=[];best=-1;elapsed=0;va=valid
 for ep in range(epochs):
  m.train();start=clock();ls=0
  for ix in idx[torch.randperm(len(idx),generator=torch.Generator().manual_seed(seed+ep))].split(B):
   opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(X[ix].to(D)),Y[ix].to(D));loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();ls=ls+loss.detach()*len(ix)
  sch.step();fit=clock()-start;v=acc(m);elapsed+=clock()-start
  if v>best:best=v;state={k:t.detach().cpu().clone() for k,t in m.state_dict().items()};be=ep+1
  rows.append(dict(epoch=ep+1,loss=ls.item()/len(idx),val=v,train_s=fit,total_s=elapsed))
 m.load_state_dict(state);va=test;score=acc(m);pd.DataFrame(rows).to_csv(root/(key+'.csv'),index=False)
 r=dict(task=task,kind=kind,seed=seed,fraction=f,n=len(idx),params=params(m),width=width,best_epoch=be,val=best,test=score,seconds=elapsed)
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r));tmp.replace(path);print(key,round(score,2),flush=True)
kinds='dense_matched dense_dual conv alt dual shuffle random17 random31 random73'.split()
try:
 for task in 'euler components rotation deformation area perimeter'.split()+(['cifar'] if MODE=='full' else []):
  C=10 if task=='cifar' else 2 if task in ('area','perimeter') else 4;epochs=40 if task=='cifar' else E
  if task=='cifar':
   from torchvision.datasets import CIFAR10
   ds=[CIFAR10('./data',train=b,download=True) for b in [True,False]];X=torch.from_numpy(np.concatenate([d.data for d in ds])).permute(0,3,1,2).float()/255;Y=torch.tensor(ds[0].targets+ds[1].targets)
   tr,valid=map(torch.tensor,train_test_split(np.arange(50000),train_size=45000,stratify=ds[0].targets,random_state=42));test=torch.arange(50000,60000)
  else:
   seen=set();n=max(32,N//3);sets=[synth(l,i) for i,l in enumerate([N,n,n])];X,Y=[torch.cat(z) for z in list(zip(*sets))[:2]];tr,valid,test=torch.arange(len(Y)).split([N,n,n]);checks=[]
   for name,cols in [('area',[0]),('perimeter',[1]),('both',[0,1])]:
    if task in ('area','perimeter') and name in (task,'both'):continue
    clf=RandomForestClassifier(n_estimators=40,random_state=17).fit(sets[0][2][:,cols],Y[tr].numpy());checks.append(dict(feature=name,test=100*clf.score(sets[2][2][:,cols],Y[test].numpy())))
   pd.DataFrame(checks).to_csv(root/(task+'_shortcuts.csv'),index=False)
  for seed in seeds:
   for kind in kinds:
    for f in ([1,.01,.05,.1] if MODE=='full' and task=='euler' and kind in kinds[:2]+['alt','dual'] else [1]):run(kind,seed,f)
finally:
 df=pd.DataFrame([json.loads(p.read_text()) for p in root.glob('*.json')]);df.to_csv(root/'runs.csv',index=False)
 if len(df):df.groupby(['task','fraction','kind']).test.agg(['mean','std','count']).to_csv(root/'summary.csv')
 print(shutil.make_archive(str(root),'zip',root))
