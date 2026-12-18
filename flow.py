"""Paired image correlation with a transparent per-window export."""
import io,csv,base64,zipfile
import numpy as np
from PIL import Image
import analysis as a,engine as e,reports,aggregate as ag,piv

def run(files,c):
    from studio import inputs
    frames,fps=inputs(files,c)
    if not 2<=len(frames)<=200 or not fps:raise ValueError('Choose a clip or 2–200 ordered images with a known frame rate.')
    w=int(c.get('window',48))
    if w not in (32,48,64):raise ValueError('Choose a window of 32, 48 or 64 pixels.')
    compact=c.get('compact') is True
    crop=a.number(c.get('crop',100),40,100)
    scale=a.number(c['scale'],1e-6,1e4) if c.get('scale') else None
    profile=c.get('profile','local')
    if profile not in ('local','raw','original'):raise ValueError('Choose a motion processing method.')
    cols=[('Median speed','px/s','Median magnitude across retained image vectors.'),
          ('Horizontal velocity','px/s','Median horizontal component. Right is positive.'),
          ('Vertical velocity','px/s','Median vertical component. Down is positive.'),
          ('Valid windows','%','Share of windows passing contrast, peak, ambiguity and displacement checks.'),
          ('Kept vectors','','Accepted windows before the pair coverage check.'),
          ('Median peak','','Median normalized correlation peak over all windows.')]
    if scale:cols.append(('Scaled speed','µm/s','Median speed using the supplied scale.'))
    meta=dict(view='piv',method='PIV',metric_count=len(cols),version='Essentials 2.4',processing=profile,
              crop=crop,window=w,fps=fps,user_um_per_pixel=scale,compact=compact,sha256=[e.b.native.sha_bytes(f) for f in files])
    rows=[];pixels=0
    buf=io.StringIO()
    table=csv.writer(buf);table.writerow(['pair','time_s','x_px','y_px','dx_px','dy_px','correlation','peak_ratio','accepted','vx_px_s','vy_px_s'])
    for j,f in enumerate(frames):
        if compact and (c['input']!='images' or len(f)!=448*336 or crop!=70):raise ValueError('Use 70% cropped frames for compact processing.')
        g=np.frombuffer(f,np.uint8).reshape((336,448)) if compact else ag.crop(ag.gray(e.load(f)),crop)
        if j and prev.shape!=g.shape:raise ValueError('Use a consistent frame grid.')
        pixels+=g.size
        if pixels>32000000:raise ValueError('Use a shorter sequence under 32 million crop pixels.')
        current=piv.prepare(g,w,profile)
        if j:
            t=(j-.5)/fps
            result=piv.pair(first,current,w)
            values=piv.summarize(result,fps)
            if scale:values.append(values[0]*scale if values[0] is not None else None)
            *vectors,im=piv.vectors(prev,result,w)
            for record in vectors:
                table.writerow([j,t,*record,*[v*fps if v is not None else None for v in record[2:4]]])
            im.thumbnail((512,384))
            img=io.BytesIO();im.save(img,'JPEG',quality=88,subsampling=0)
            ok=values[0] is not None
            note='Apparent pattern motion only. Check direction and camera stability.' if ok else 'Speed withheld. Too few reliable windows. Check contrast and frame spacing.'
            rows.append(a.row(values,['data:image/jpeg;base64,'+base64.b64encode(img.getvalue()).decode()],
                              'Review' if ok else 'Withheld',note,t,f'Frames {j} to {j+1}'))
        prev=g;first=current
    meta.update(height=g.shape[0],width=g.shape[1])
    notes=['Cyan arrows show pattern displacement enlarged 3 times. Orange crosses mark rejected windows. Check for camera motion or changing texture. This is not a measurement of blood flow or cell adhesion.',
           f'{w} px windows, 50% overlap, {profile} preprocessing, {crop:g}% centre crop. One pass with a cosine taper. Correlation peak at least 0.45, ratio at least 1.35, contrast at least 2, displacement below {w/4:g} px.',
           'Velocity summaries need four vectors and 30% coverage. Times are pair midpoints. Vector CSV coordinates start at the top left of the crop. Rejected displacements are blank.']
    if compact:notes.append('Input fingerprints refer to grayscale crops.')
    if c.get('practice'):notes.insert(0,'Practice motion: 3 pixels right and 2 down per pair at 2 fps. Expected speed 7.21 px/s.')
    d=reports.finish(e.b.json_safe(dict(title='PIV · Image motion',mode='movie',demo=bool(c.get('practice')),meta=meta,rows=rows,cols=cols,notes=notes)))
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('vectors.csv',buf.getvalue())
    d['downloads']['vectors']=base64.b64encode(archive.getvalue()).decode()
    return d
