import numpy as np,zipfile,io,tifffile
from PIL import Image,ImageOps
z=zipfile.ZipFile("dse_data.zip")
def load(i):
 return [tifffile.imread(io.BytesIO(z.read('dse_data/'+k+'/'+str(i)+'.tif'))) for k in ['images','annotations']]
ids=sorted([int(k.split('/')[-1][:-4]) for k in z.namelist() if '/images/' in k and k.endswith('tif')])

