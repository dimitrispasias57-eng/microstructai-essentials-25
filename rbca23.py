"""Input preparation and reports for resolved-cell and dense-field workflows."""
import analysis as a
import engine as e
import aggregate as ag
import reports,io,csv
import numpy as np
from PIL import Image
b=e.b

def options(c):
    settings=dict(pad=int(c.get('pad',0)),profile=c.get('profile','raw'),crop=a.number(c.get('crop',100),40,100),
        diameter=a.number(c.get('diameter') or 0,8,200),dark=c.get('polarity','dark')=='dark')
    if not c.get('resolved') is True:
        raise ValueError('Only use aggregates where individual cells can be distinguished. For dense fields, choose Field texture.')
    settings['bridges']=c.get('bridges','off')
    if settings['bridges'] not in ('off','gentle','strong'):raise ValueError('Select a supported bridge filter.')
    return settings

def propose(d,payloads,c):
    opts=options(c);frames=[];pixels=0
    d['meta'].update(view='aggregate',processing=opts,method='aggregate',metric_count=8)
    d.update(title='RBC aggregates · Contact groups',cols=ag.group_cols.copy())
    for raw in payloads:
        img=e.load(raw)
        pixels+=img.size
        if pixels>16000000:raise ValueError('Limit input to 16 million channel pixels.')
        img=ag.crop(img,opts['crop'])
        if min(img.shape[:2])<2*opts['diameter']:raise ValueError('Choose a field at least two cell diameters across.')
        if frames and frames[0][0].shape!=img.shape:raise ValueError('All frames must use the same grid and channels.')
        if opts['profile']=='brightfield':
            import rims
            m=rims.brightfield(ag.gray(img),opts['dark'],opts['diameter'])
        else:
            g=ag.processed(img,opts['profile'])
            m=ag.foreground(g,opts['diameter'],opts['dark'])
        before=None
        if opts['bridges']!='off':
            from bridges import separate
            filtered=separate(m,opts['diameter'],.10 if opts['bridges']=='gentle' else .18)
            if np.any(m!=filtered):before=m
            m=filtered
        frames.append((img,m,before))
    d['meta'].update(height=img.shape[0],width=img.shape[1])
    return d,frames

def preview(img,m,c,before=None):
    v,_,cells,groups,why=ag.split(m,float(c['diameter']),int(c.get('pad',0)))
    notice='Brightfield outlines can bridge neighboring cells. Check every group and erase false bridges before approval.' if c.get('profile')=='brightfield' else ''
    original={}
    if before is not None:
        lost=int(before.sum()-m.sum())
        original['unfiltered']=e.uri(before.astype('uint8')*255)
        notice=f'Bridge filter removed {lost} pixels. Confirm these splits or restore the unfiltered mask. Reset returns to the filtered result.'
    return dict(**original,boundaries=e.uri(ag.overlay(img,m,cells)),warning=" ".join(filter(None,[why,notice])),
                splitNote='Counts withheld' if why else f'{v[4]} candidates · {v[0]} groups · {v[7]} excluded regions')

def groups(d,frames,masks,c,skip):
    meta=d['meta'];fps=meta['fps'];opts=meta['processing']
    scale=a.number(c['scale'],1e-6,1e4) if c.get('scale') else None
    d['objects']=[['Frame','Seconds','Region ID','Cells','Area px²','Area µm²','Type']]
    labels=[]
    if scale:
        meta['user_um_per_pixel']=scale
        d['cols'].append(('Mean group area','µm²','Projected area using your supplied isotropic pixel scale.'))
    for i,((img,_,_),m) in enumerate(zip(frames,masks)):
        t=i/fps if fps else None
        if i in skip:
            d['history'][i].update(quality='Excluded')
            d['rows'].append(a.row([None]*len(d['cols']),[e.uri(img)],'Withheld','Excluded in review.',t))
            continue
        v,objects,cells,regions,why=ag.split(m,opts['diameter'],opts['pad'])
        for key,count,area in objects:
            d['objects'].append([i+1,t,key,count,area,area*scale**2 if scale else None,'Group' if count>=2 else 'Single'])
        if len(d['objects'])>50000:raise ValueError('Too many objects to export. Use a smaller field.')
        if not why:labels.append((i+1,ag.label_png(cells),ag.label_png(regions)))
        if scale:v.append(v[2]*scale**2 if v[2] is not None else None)
        note=why or (f'{v[7]} edge or unresolved regions excluded.' if v[7] else 'Check cyan splits and group outlines.')
        caution=opts['profile']=='brightfield' or opts['pad'] or opts['bridges']!='off'
        if caution and not why:note+=' Exploratory grouping. Small gaps can change counts.'
        d['history'][i].update(quality=why or 'Reviewed')
        pics=[e.uri(img),e.uri(m.astype('uint8')*255),e.uri(ag.overlay(img,m,cells))]
        d['rows'].append(a.row(v,pics,'Withheld' if why else 'Review' if v[7] or caution else 'Pass',note,t))
    d['notes']=[
        'Orange marks foreground outlines. Cyan marks cell splits. An aggregate is a connected group with at least two cell candidates. Contact in a 2D image does not establish adhesion.',
        f"Diameter {opts['diameter']:g} px · {opts['profile']} processing · centre {opts['crop']:g}%. Counts are independent per frame. IDs reset each frame.",
        'Incomplete edge groups and implausible splits are excluded. Zero groups means only singles were detected. Missing counts indicate insufficient evidence. Use Field texture when cells are unresolved.',
        'The workbook and ZIP contain individual areas, group membership counts and single regions. Corrections trigger a new separation on the final mask.']
    if opts['bridges']!='off':
        d['notes'].append(f"Bridge filter: {opts['bridges']}. Thin links were cut before review. Verify narrow contacts. Edits are respected without a second cut.")
    if opts['pad']:
        d['title']='RBC proximity groups'
        d['cols'][0]=('Proximity groups','','Groups formed after expanding each mask for the proximity test only.')
        d['notes'][0]=f"Proximity only. Each region expands by {opts['pad']} px using 4-neighbour steps for grouping. Areas and splits use the original foreground. Orange outlines can belong to a shared group. IDs reset every frame."
    if opts['profile']=='brightfield':
        d['notes'].append('Brightfield model trained on RedTell DSE images (Makhro et al., doi:10.5281/zenodo.7801430). Check all rims and bridges. Group counts are exploratory.')
    return labels

def archive(z,d,labels):
    for frame,cells,regions in labels:
        z.writestr(f'cells/{frame:03}.png',cells)
        z.writestr(f'groups/{frame:03}.png',regions)
    f=io.StringIO();csv.writer(f).writerows(d['objects'])
    z.writestr('regions.csv',f.getvalue().encode('utf-8-sig'))
    z.writestr('Read me.txt','Cell and group files are 16-bit integer labels. Zero is background or excluded. Compare pixels on the same grid for membership. Group IDs match regions.csv and reset each frame.')

def texture(files,c):
    from studio import inputs
    payloads,fps=inputs(files,c)
    compact=c.get('compact') is True
    crop=a.number(c.get('crop',70),40,100)
    rows=[];pixels=0
    for i,raw in enumerate(payloads):
        if compact and (len(raw)!=336*448 or c['input']!='images' or crop!=70):raise ValueError('Compact mode requires a 70% grayscale EMBIO crop.')
        g=np.frombuffer(raw,np.uint8).reshape((336,448)) if compact else ag.crop(ag.gray(e.load(raw)),crop)
        if i and g.shape!=shape:raise ValueError('Use one consistent resolution.')
        shape=g.shape;pixels+=g.size
        if min(g.shape)<32 or pixels>32000000:raise ValueError('Use at least 32 pixels per dimension and at most 32 million crop pixels.')
        v=ag.texture(g)
        img=Image.fromarray(g)
        detail=Image.fromarray(np.uint8(np.clip(128+4*ag.residual(g),0,255)))
        detail.thumbnail((320,240))
        img.thumbnail((320,240))
        rows.append(a.row(v,[e.uri(np.array(img)),e.uri(np.array(detail))],'Review' if v[3] is None else 'Pass',
                          'Low contrast or missing correlation crossing. Length withheld.' if v[3] is None else 'Texture only. Cell counts are unavailable.',i/fps if fps else None))
    meta=dict(view='texture',metric_count=5,version='Essentials 2.5',method='Field texture',fps=fps,crop=crop,height=shape[0],width=shape[1],
              sha256=[b.native.sha_bytes(f) for f in files],compact=compact)
    notes=['Texture describes how intensity varies across the field. It cannot determine aggregate count, cells per group or adhesion.',
        f'Centre crop {crop:g}% of each dimension. Gaussian smoothing at 1 pixel and local background removal over 25 pixels. The second preview shows residuals at fixed 4x contrast for inspection only.',
        'Half-correlation length is reported above a contrast screen of 2 gray levels when a crossing exists. Compare only under constant optics and exposure.']
    if compact:notes.append('Inputs are browser-prepared grayscale crops. Fingerprints refer to those crops.')
    if c.get('practice'):notes.insert(0,'Practice example only.')
    return reports.finish(b.json_safe(dict(title='RBC field texture',mode='movie',demo=bool(c.get('practice')),meta=meta,rows=rows,cols=ag.texture_cols.copy(),notes=notes)))