"""One timebase for automatic gap, texture and motion measurements."""
import analysis as a,engine as e,aggregate as ag,piv,reports
import numpy as np,pandas as pd
import io,base64,csv,zipfile,warnings
from PIL import Image
from scipy import ndimage as nd
b=e.b

def summary(engine,records,p):
    # Apply the original quality and normalization steps once across the whole run.
    issues=[]
    tab=pd.DataFrame(records)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        tab=engine.add_large_gap_artefact_summary(tab,p,issues)
        tab=engine.compute_rbc_aggregation_scores(tab)
        tab=engine.add_rbc_qc_classification(tab,p,issues)
        tab,_=engine.add_startup_transient_fallback_flags(tab,p,'RBC Gap Mode',issues)
        tab=engine.add_rbc_mask_based_score_columns(tab,p)
        tab=engine.add_rbc_qc_aware_score_columns(tab,p)
        tab=engine.apply_normalized_syllectogram_outputs(tab,p)
    if len(tab)!=len(records) or list(tab.imageIndex)!=list(range(len(records))):
        raise ValueError('Gap analysis lost frame alignment. Check input order.')
    return a.movie_metrics(tab),issues

def gap(engine,g,j,p,last):
    r,row=engine.analyze_rbc_frame_with_optional_repair(g,f'frame_{j:03}.png',p)
    row.update(engine.image_index_metadata(None,j))
    row.update(time_s=j/p['matlab_fps'],matlabTime_s=j/p['matlab_fps'],rbcMode=p['rbcAnalysisMethod'],
               selectedRBCMethod=p['rbcAnalysisMethod'],finalPreprocessingSource=p['rbcSegmentationInputSource'],
               finalMaskSource='Standard RBC seed-grow mask',finalAreaFracSource='areaFrac',
               areaFracFinal=row['areaFrac'],standardAreaFrac=row['areaFrac'],standardNObjects=row['nObjects'],
               nObjectsFinal=row['nObjects'])
    camera=r.get('camera_crop_gray',r['crop_gray'])
    if p.get('enableStartupTransientFallback',False):
        row.update(engine.compute_startup_transient_metrics(camera,last,p))
    return r['gap_mask'].astype(bool),row,camera

def thumb(im):
    if isinstance(im,np.ndarray):im=Image.fromarray(im)
    im.thumbnail((288,216))
    data=io.BytesIO()
    im.save(data,'JPEG',quality=84,subsampling=0)
    return 'data:image/jpeg;base64,'+reports.b64(data.getvalue())

def run(files,c):
    from studio import inputs
    frames,fps=inputs(files,c)
    n=len(frames)
    if not 3<=n<=200 or not fps:raise ValueError('Choose 3–200 consecutive frames or a constant-rate clip with at least three frames.')
    compact=c.get('compact') is True
    crop=a.number(c.get('crop',70),40,100)
    scale=a.number(c['scale'],1e-6,1e4) if c.get('scale') else None
    if compact and (crop!=70 or c['input']!='images'):raise ValueError('Compact mode requires a 70% crop and numbered PNGs.')
    w=48
    engine=b.rbc_engine()
    p=b.rbc_defaults()
    p.update(matlab_fps=fps,cropFrac=1.,enableStructuralIntelligence=False)
    cols=[a.cols['movie'][0],ag.texture_cols[0],
          ('Apparent speed','px/s','Median image speed from this frame to the next. The last frame has no next pair.'),
          a.cols['movie'][1],a.cols['movie'][5],a.cols['movie'][2],a.cols['movie'][3],ag.texture_cols[3],
          ('Valid windows','%','Share of windows passing PIV checks for the next pair.'),
          ('Horizontal motion','px/s','Median velocity toward the right.'),
          ('Vertical motion','px/s','Median velocity downward.'),
          ag.texture_cols[4],a.cols['movie'][4],a.cols['movie'][6],a.cols['movie'][7]]
    if scale:cols.append(('Scaled motion','µm/s','Apparent speed using the supplied spatial scale.'))
    meta=dict(view='embio',method='Automatic EMBIO',version='Essentials 2.5',fps=fps,window=w,
              crop=crop,compact=compact,user_um_per_pixel=scale,metric_count=8,
              sha256=[b.native.sha_bytes(f) for f in files],processing='Iraw01, original gap analysis and PIV. Texture from camera grayscale.',
              timing='Frame timestamps. Motion from each frame to the next. Midpoints included in exports.')
    rows=[];records=[];last=None;pixels=0
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w',zipfile.ZIP_DEFLATED) as z:
        with io.StringIO() as buf:
            table=csv.writer(buf)
            table.writerow(['frame','next','midpoint_s','x_px','y_px','dx_px','dy_px','correlation','ratio','window_ok','pair_ok','vx_px_s','vy_px_s'])
            for j,f in enumerate(frames):
                if compact and len(f)!=448*336:raise ValueError('Invalid cropped frame.')
                g=np.frombuffer(f,np.uint8).reshape((336,448)) if compact else ag.crop(ag.gray(e.load(f)),crop)
                if j and g.shape!=prev.shape:raise ValueError('Use one consistent frame grid.')
                pixels+=g.size
                if min(g.shape)<2*w or pixels>32000000:raise ValueError('Use a crop at least 96 px per side and at most 32 million crop pixels in total.')
                mask,record,last=gap(engine,g,j,p,last)
                records.append(record)
                if mask.shape!=g.shape:raise ValueError('Gap grid mismatch. No measurements exported.')
                z.writestr(f'gaps/{j+1:03}.png',b.native.png_bytes(mask.astype('uint8')*255))
                texture=ag.texture(g)
                processed=ag.processed(g,'original')
                current=piv.prepare(processed,w,'raw')
                if j:
                    result=piv.pair(first,current,w)
                    speed,vx,vy,coverage,kept,peak=piv.summarize(result,fps)
                    *vectors,im=piv.vectors(prev,result,w)
                    pair_time=(j-.5)/fps
                    for v in vectors:
                        table.writerow([j,j+1,pair_time,*v,int(speed is not None),*[x*fps if x is not None and speed is not None else None for x in v[2:4]]])
                    prevrow=rows[-1]
                    prevrow['v'][2]=speed
                    prevrow['v'][8:11]=coverage,vx,vy
                    if scale and speed is not None:prevrow['v'][-1]=speed*scale
                    prevrow['pics'].append(thumb(im))
                    prevrow['pairTime']=pair_time
                rim=np.repeat(g[...,None],3,axis=2)
                rim[mask&~nd.binary_erosion(mask)]=[255,164,50]
                v=[mask.mean()*100,texture[0],None,record['nObjects'],None,None,None,texture[3],None,None,None,texture[4],None,None,None]
                if scale:v.append(None)
                rows.append(a.row(v,[thumb(g),thumb(processed),thumb(rim)],'Review','',j/fps))
                prev=g;first=current
            z.writestr('vectors.csv',buf.getvalue())
        z.writestr('Read me.txt','White = automatic bright gap pixels on centre crops. Check the overlays. Vectors are in crop pixels (+x right, +y down). Rejected windows and pair velocities are blank. Each time is the pair midpoint.')
    extra,issues=summary(engine,records,p)
    meta.update(width=g.shape[1],height=g.shape[0],gap_warnings=list(map(str,issues))[:6])
    for j,(r,(vals,status,why)) in enumerate(zip(rows,extra)):
        v=r['v']
        v[5],v[6],v[12],v[4],v[13],v[14]=vals
        r['gapQC']=status
        r['note']='Automatic gap mask. '+('Gap score withheld. ' if v[5] is None else 'Inspect orange outlines. ')
        if v[7] is None:r['note']+='No reliable texture length. '
        if j==n-1:r['note']+='End of sequence. No next pair.'
        elif v[2] is None:r['note']+='Motion withheld for low vector coverage.'
        else:r['note']+=f'Motion to frame {j+2} at {r["pairTime"]:.4g} s (midpoint).'
        if why:r['note']+=' '+str(why).split(';')[0].strip().rstrip('.')+'.'
    counts=[sum(r['v'][k] is not None for r in rows) for k in (5,7,2)]
    notes=[f'{counts[0]}/{n} gap scores, {counts[1]}/{n} texture lengths and {counts[2]}/{n-1} motion pairs available. Automatic masks have not been manually reviewed.',
           f'{fps:g} fps. Centre {crop:g}% of each dimension. Iraw01 corrects background, filters noise and removes column offsets. Original gap scores are relative to this run. Inspect orange outlines before comparing.',
           'Texture uses camera grayscale with local background removal. A blank value means insufficient evidence. Gap area and count describe the automatic mask even when the score is withheld.',
           'PIV uses 48 px windows with half overlap. Each frame carries motion to the next. Cyan arrows show 3x displacement. Orange crosses mark rejected windows. At least 30% coverage and four vectors are required.',
           'Changing texture and camera motion can bias apparent speed. These measures cannot establish cell counts, adhesion or blood flow. Use Gap analysis to correct masks separately.']
    if compact:notes.append('Input fingerprints refer to grayscale crops prepared in the browser.')
    if c.get('practice'):notes.insert(0,'Synthetic practice only. This changing texture has no verified aggregation. Gap geometry remains visible when quality checks withhold normalized scores.')
    d=reports.finish(b.json_safe(dict(title='EMBIO · Combined analysis',mode='movie',demo=bool(c.get('practice')),meta=meta,rows=rows,cols=cols,notes=notes)))
    d['downloads']['evidence']=reports.b64(data.getvalue())
    return d