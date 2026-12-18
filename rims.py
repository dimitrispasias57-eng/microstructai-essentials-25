"""Small brightfield foreground model. See REDTELL.md for scope and attribution."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import ndimage as nd

def net():
    import torch
    from torch import nn
    def block(n,k):
        return nn.Sequential(nn.Conv2d(n,k,3,padding=1),nn.BatchNorm2d(k),nn.ReLU(),
                             nn.Conv2d(k,k,3,padding=1),nn.BatchNorm2d(k),nn.ReLU())
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc=block(1,8);self.mid=block(8,16);self.deep=block(16,24);self.base=block(24,32)
            self.up=block(56,24);self.high=block(40,16);self.top=block(24,8)
            self.out=nn.Conv2d(8,1,1)
        def forward(self,x):
            def join(x,y):return torch.cat([x,nn.functional.interpolate(y,size=x.shape[-2:],mode='nearest')],1)
            pool=nn.functional.max_pool2d
            a=self.enc(x);b=self.mid(pool(a,2));c=self.deep(pool(b,2))
            return self.out(self.top(join(a,self.high(join(b,self.up(join(c,self.base(pool(c,2)))))))))
    return Model()

def norm(g):
    g=g.astype('float32')
    return np.clip((g-nd.uniform_filter(g,65))/max(g.std(),3),-5.,5.)

@lru_cache(maxsize=1)
def model():
    import torch
    torch.set_num_threads(2)
    m=net()
    with np.load(Path(__file__).with_name('rims.npz'),allow_pickle=False) as z:
        m.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return m.eval()

def brightfield(g,dark,diameter):
    import torch
    if np.std(g)<2: return np.zeros(g.shape,bool)
    factor=32/diameter
    if g.size*factor**2>1600000 or min(g.shape)*factor<32:
        raise ValueError('Crop around a few cells or check the diameter for the brightfield model.')
    scaled=nd.zoom(g if dark else 255-g,factor,order=1)
    with torch.inference_mode():
        z=model()(torch.from_numpy(norm(scaled))[None,None])
        m=torch.nn.functional.interpolate(z,size=g.shape,mode='bilinear',align_corners=False)[0,0].numpy()>0
    labels,n=nd.label(m,np.ones((3,3)))
    ok=np.bincount(labels.ravel())>.12*diameter**2
    ok[0]=False
    return ok[labels]
