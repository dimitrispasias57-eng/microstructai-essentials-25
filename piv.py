"""Single pass correlation of image texture. No imputed or interpolated vectors."""
import numpy as np
from scipy import fft
from PIL import Image,ImageDraw
import aggregate as ag
from functools import lru_cache

@lru_cache(maxsize=3)
def taper(w):
    a=np.hanning(w).astype('float32')
    return np.outer(a,a)

def prepare(g,w=48,profile='local'):
    if min(g.shape)<w*2:raise ValueError('Use a crop at least two windows wide and high.')
    z=ag.residual(g) if profile=='local' else ag.processed(g,profile).astype('float32')
    p=np.lib.stride_tricks.sliding_window_view(z,(w,w))[::w//2,::w//2].reshape(-1,w,w)
    sd=p.std((1,2))
    t=taper(w)
    p=(p-(p*t).sum((1,2),keepdims=True)/t.sum())*t
    p/=np.maximum(np.sqrt((p*p).sum((1,2),keepdims=True)),1e-6)
    return fft.rfft2(p),sd

def pair(a,b,w=48):
    f,u=a;g,v=b
    cc=fft.irfft2(f.conj()*g)
    n=len(cc);i=np.arange(n)
    k=cc.reshape(n,-1).argmax(1);y,x=np.divmod(k,w)
    peak=cc[i,y,x].copy()
    def refine(l,r):
        return np.clip(.5*(l-r)/np.minimum(l+r-2*peak,-1e-7),-.5,.5)
    dx=(x+w//2)%w-w//2+refine(cc[i,y,x-1],cc[i,y,(x+1)%w])
    dy=(y+w//2)%w-w//2+refine(cc[i,y-1,x],cc[i,(y+1)%w,x])
    for h in range(-3,4):
        for j in range(-3,4):cc[i,(y+h)%w,(x+j)%w]=-1
    ratio=peak/np.maximum(cc.max((1,2)),.01)
    valid=(np.minimum(u,v)>=2)&(peak>=.45)&(ratio>=1.35)&(np.hypot(dx,dy)<w/4)
    return dx,dy,peak,ratio,valid

def summarize(result,fps):
    dx,dy,peak,ratio,ok=result
    n=int(ok.sum());coverage=100*n/len(ok)
    stats=[None]*3
    if n>=4 and coverage>=30:
        stats=[float(np.median(v[ok])*fps) for v in (np.hypot(dx,dy),dx,dy)]
    return [*stats,coverage,n,float(np.median(peak))]

def vectors(g,result,w):
    dx,dy,peak,ratio,ok=result
    im=Image.fromarray(g).convert('RGB');draw=ImageDraw.Draw(im)
    ny,nx=g.shape
    y,x=np.mgrid[w//2:ny-w//2+1:w//2,w//2:nx-w//2+1:w//2]
    for i,(cx,cy) in enumerate(zip(x.ravel(),y.ravel())):
        cx=int(cx);cy=int(cy)
        if not ok[i]:
            draw.line((cx-2,cy-2,cx+2,cy+2),'#ffb34f',2)
            draw.line((cx-2,cy+2,cx+2,cy-2),'#ffb34f',2)
        else:
            p=cx+3*dx[i];q=cy+3*dy[i]
            draw.line((cx,cy,p,q),'#062f38',4);draw.line((cx,cy,p,q),'#58fff1',2)
            if np.hypot(dx[i],dy[i])>.5:
                r=np.arctan2(dy[i],dx[i])
                for b in (-.6,.6):draw.line((p,q,p-4*np.cos(r+b),q-4*np.sin(r+b)),'#58fff1',2)
            draw.ellipse((cx-1,cy-1,cx+1,cy+1),'#043236')
        yield [cx,cy,float(dx[i]) if ok[i] else None,float(dy[i]) if ok[i] else None,float(peak[i]),float(ratio[i]),int(ok[i])]
    yield im
