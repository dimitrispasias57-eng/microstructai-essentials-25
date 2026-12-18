import studio as s, numpy as np, piv,base64,io,zipfile
from pathlib import Path
from aggregate_tests import workflow,invalid
from PIL import Image
root=Path('web/Samples')
def test():
    clip=(root/'Motion.mp4').read_bytes()
    opts=dict(method='piv',input='video',scale=.5,profile='local',practice=True)
    d=s.run('movie',[clip],opts)
    print('motion',d['rows'][0]['v'])
    assert len(d['rows'])==11 and d['rows'][0]['t']==.25
    for r in d['rows']:
        assert np.allclose(r['v'][:3],[7.2111,6,4],atol=.25) and r['v'][-1]==.5*r['v'][0]
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(d['downloads']['vectors']))) as f:
        assert len(f.read('vectors.csv').splitlines())==11*8*11+1
    flat=[bytes(448*336)]*2
    params=dict(method='piv',compact=True,crop=70,fps=1,input='images')
    assert s.run('movie',flat,params)['rows'][0]['v'][0] is None
    invalid(lambda:s.run('movie',flat[:1],params))
    invalid(lambda:s.run('movie',flat,dict(params,window=42)))
    rng=np.random.default_rng(42)
    a,b=rng.integers(0,255,(2,336,448),dtype=np.uint8)
    for w in (32,48,64):
        for profile in ('local','raw','original'):
            first=piv.prepare(a,w,profile)
            for x,y in [(0,0),(-2,1),(4,-3)]:
                z=piv.summarize(piv.pair(first,piv.prepare(np.roll(a,(y,x),(0,1)),w,profile),w),1)
                assert np.allclose(z[1:3],[x,y],atol=.2)
            assert piv.summarize(piv.pair(first,piv.prepare(b,w,profile),w),1)[0] is None
    opts=dict(input='images',method='aggregate',diameter=56,resolved=True,profile='brightfield')
    sample=(root/'Brightfield.png').read_bytes()
    p=s.run('movie',[sample],opts)
    m=s.e.load(base64.b64decode(p['frames'][0]['mask'].split(',')[1]))>0
    gt=np.asarray(Image.open(root/'Brightfield-reference.png'))>0
    assert 2*(m&gt).sum()/(m.sum()+gt.sum())>.86
    assert workflow([sample],dict(opts,pad=2))['cols'][0][0]=='Proximity groups'
    for mode in ('structure','cell','track','movie','compare'):
        for profile in ('original','local','raw'):
            assert s.run(mode,[(root/'CellField.png').read_bytes()],dict(input='images',method='dark',profile=profile))['editor']
    print('PIV, brightfield and optional processing checks passed')
if __name__=='__main__':test()
