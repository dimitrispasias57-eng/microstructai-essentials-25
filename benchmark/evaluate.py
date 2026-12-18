from legacy.accepted_beta6.research.product import runtime_profile as profile
profile.configure()
import sys
sys.path.insert(0,'../legacy/accepted_beta6/research/engine')
from exam import *
import aggregate as a,rims,csv
from scipy import ndimage as nd
def ref(y,pad):
 lab,n=nd.label(nd.binary_dilation(y>0,iterations=pad) if pad else y>0,a.conn)
 lab[y==0]=0
 edge=set(np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]]))
 rec=[]
 for j,s in enumerate(nd.find_objects(lab),1):
  if j not in edge and s:
   r=lab[s]==j;rec.append([len(np.unique(y[s][r])),int(r.sum())])
 return rec
def metrics(recs):
 groups=[r for r in recs if r[0]>=2]
 return [len(groups),np.mean([r[0] for r in groups]) if groups else None,np.mean([r[1] for r in groups]) if groups else None,sum(r[0] for r in recs)]
def run():
 with open('scores.csv','w',newline='') as f:
  w=csv.writer(f)
  w.writerow(['id','subset','method','pad','dice','refcount','refsize','refarea','refcells','count','size','area','cells'])
  for idx,i in enumerate(ids):
   g,y=load(i);mask=y>0
   for mode in ('brightfield','raw','original','local'):
    m=rims.brightfield(g,True,56) if mode=='brightfield' else a.foreground(a.processed(g,mode),56)
    dice=2*(m&mask).sum()/(m.sum()+mask.sum())
    for pad in ([0,2] if mode=='brightfield' else [0]):
     refm=metrics(ref(y,pad))
     v,_,_,_,why=a.split(m,56,pad)
     w.writerow([i,'development' if idx<42 else 'test',mode,pad,dice,*refm,*v[:3],v[4]])
    if i in (1,2,3) and mode=='brightfield':
     Image.fromarray(a.overlay(g,m,a.split(m,56)[2])).resize((440,440)).save('bf%d.png'%i)
   if idx%10==0:f.flush();print(idx,flush=True)
if __name__=='__main__':run()

