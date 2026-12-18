"""Remove only the narrow interfaces between robust cores of the same mask."""
import numpy as np
from scipy import ndimage as nd
from skimage.segmentation import watershed

def separate(mask,diameter,fraction=.18):
    if not mask.any() or mask.mean()>.62:return mask.copy()
    conn=np.ones((3,3),bool)
    dist=nd.distance_transform_edt(mask)
    cores,n=nd.label(dist>max(1.5,diameter*fraction),conn)
    if n<2 or n>5000:return mask.copy()
    keep=np.bincount(cores.ravel())>=.035*diameter**2
    keep[0]=False
    keep[1:] &= nd.maximum(dist,cores,np.arange(1,n+1))>=.26*diameter
    cores[~keep[cores]]=0
    if keep.sum()<2:return mask.copy()
    owner=watershed(-dist,cores,mask=mask,connectivity=conn)
    # A two-sided seam also disconnects diagonal contacts. Never grow the foreground.
    seam=(owner>0)&(nd.maximum_filter(owner,3)>owner)
    seam|=(owner>0)&(nd.minimum_filter(np.where(owner,owner,n+1),3)<owner)
    return mask&~seam
