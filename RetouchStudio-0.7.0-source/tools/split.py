import cv2, numpy as np, sys
from scipy import ndimage as ndi
ids=[4,10,17,24,31,36]
ins0=[];ins1=[];out0=[];out1=[]
for i in ids:
    b=cv2.imread(f'{i}_b.png').astype(np.float32); a=cv2.imread(f'{i}_a.png').astype(np.float32); o=cv2.imread(f'o_{i}_out.png').astype(np.float32)
    d=np.load(f'{i}_d.npy').astype(np.float32)
    m=ndi.binary_dilation(ndi.binary_closing(d>14,iterations=2),iterations=3)
    e0=np.abs(b-a).mean(2); e1=np.abs(o-a).mean(2)
    ins0.append(e0[m].mean()); ins1.append(e1[m].mean()); out0.append(e0[~m].mean()); out1.append(e1[~m].mean())
print('inside your edit regions: error before->ours  %.2f -> %.2f  (lower is better; %.0f%% of the gap closed)'%(np.mean(ins0),np.mean(ins1),100*(1-np.mean(ins1)/np.mean(ins0))))
print('outside edit regions   : error before->ours  %.2f -> %.2f  (extra damage)'%(np.mean(out0),np.mean(out1)))
