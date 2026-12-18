import studio as s
import base64,io,csv,zipfile
import numpy as np
from pathlib import Path
from aggregate_tests import invalid,workflow,pack
from PIL import Image
import aggregate as ag
root=Path('web/Samples')
def test():
    clip=[(root/'EMBIO.mp4').read_bytes()]
    c=dict(method='embio',input='video',practice=True,crop=70)
    run=lambda files,opts:s.run('movie',files,opts)
    d=run(clip,c)
    print(d['notes'][1])
    assert len(d['rows'])==12 and d['meta']['width']==224 and len(d['matrix'])==8
    assert len(d['rows'][0]['pics'])==4 and len(d['rows'][-1]['pics'])==3
    assert d['rows'][-1]['v'][2] is None and d['rows'][0]['pairTime']==.5
    def unzip(key):return zipfile.ZipFile(io.BytesIO(base64.b64decode(d['downloads'][key])))
    assert unzip('xlsx').testzip() is None
    assert base64.b64decode(d['downloads']['pdf']).startswith(b'%PDF')
    z=unzip('evidence')
    assert len(z.namelist())==14
    frames,_=s.inputs(clip,c)
    fields=[ag.crop(ag.gray(s.e.load(f)),70) for f in frames]
    png=[s.b.native.png_bytes(g) for g in fields]
    gap=s.e.analyse('movie',png,dict(input='images',fps=1,settings=dict(cropFrac=1.)))
    piv=run(clip,dict(c,method='piv',profile='original'))
    tex=run(clip,dict(c,method='texture'))
    for i,r in enumerate(d['rows']):
        assert r['t']==i
        original=gap['frames'][i]
        same=lambda x,y:np.allclose(np.array(x,float),np.array(y,float),equal_nan=True,atol=1e-5)
        assert np.array_equal(s.e.load(z.read(f'gaps/{i+1:03}.png')),s.e.load(base64.b64decode(original['pics'][1].split(',')[1])))
        assert same([r['v'][j] for j in (0,3,5,6,12,4,13,14)],original['values'][:2]+gap['extra'][i][0])
        assert same([r['v'][j] for j in (1,7,11)],[tex['rows'][i]['v'][j] for j in (0,3,4)])
        if i<11:assert same([r['v'][j] for j in (2,9,10,8)],piv['rows'][i]['v'][:4])
    print('All masks and measurements match separate tools')
    opts=dict(method='embio',input='images',compact=True,crop=70,fps=1)
    flat=[bytes(448*336)]*3
    invalid(lambda:run(flat[:2],opts))
    invalid(lambda:run(flat,dict(opts,fps=0)))
    invalid(lambda:run(flat,dict(opts,crop=90)))
    invalid(lambda:run([*flat[:2],b'123'],opts))
    d=run(flat,opts)
    assert all(r['v'][2] is None and r['v'][7] is None and r['v'][5] is None for r in d['rows'])
    f=[(root/'Bridges.png').read_bytes()]
    base=dict(input='images',method='aggregate',resolved=True,diameter=56,crop=100,profile='raw')
    for method in ('off','gentle','strong'):
        p=dict(base,bridges=method)
        d=workflow(f,p)
        print(method,d['rows'][0]['v'])
        assert d['rows'][0]['v'][0]==(4 if method=='off' else 2) and d['rows'][0]['v'][4]==8
    def restore(v,out):
        original=s.e.load(base64.b64decode(out['frames'][0]['unfiltered'].split(',')[1]))>0
        v['edits']['0']=pack(original)
    assert workflow(f,p,restore)['rows'][0]['v'][0]==4
    invalid(lambda:run(f,dict(base,bridges='invalid')))
    for mode in ('gentle','strong'):
        d=workflow([(root/'Groups.mp4').read_bytes()],dict(base,input='video',diameter=28,bridges=mode))
        assert [r['v'][0] for r in d['rows']]==[0,0,3,3,3,3,3,3,3,3,0,0]
    print('Combined analysis and bridge checks passed')
if __name__=='__main__':test()
