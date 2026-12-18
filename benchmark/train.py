from exam import *
import rims,torch,time
from scipy import ndimage as nd
torch.manual_seed(24);torch.set_num_threads(6)
rng=np.random.default_rng(24)
X=[];Y=[]
for i in ids[:42]:
 x,y=load(i);X.append(rims.norm(nd.zoom(x,32/56,order=1)));Y.append(nd.zoom(y>0,32/56,order=0))
m=rims.net().to(memory_format=torch.channels_last)
opt=torch.optim.AdamW(m.parameters(),lr=.004)
start=time.monotonic()
for step in range(650):
 batch=[]
 for j in range(8):
  i=rng.integers(len(X));s=rng.integers(87,128);a,b=rng.integers(X[i].shape[0]-s,size=2)
  p=np.stack([X[i][a:a+s,b:b+s],Y[i][a:a+s,b:b+s]])
  p=np.rot90(p,int(rng.integers(4)),(1,2))
  if rng.random()<.5:p=p[:,:,::-1]
  p[0]*=rng.uniform(.65,1.35)
  batch.append(torch.nn.functional.interpolate(torch.tensor(p.copy())[None],size=(96,96),mode='bilinear',align_corners=False))
 x,y=torch.cat(batch).split(1,1)
 pred=m(x)
 loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,y)
 opt.zero_grad();loss.backward();opt.step()
 if step==500:opt.param_groups[0]['lr']=.001
 if step%100==0 or step==649:
  print(step,round(time.monotonic()-start),loss.item(),flush=True)
  np.savez('rims.npz',**{k:v.numpy() for k,v in m.state_dict().items()})

