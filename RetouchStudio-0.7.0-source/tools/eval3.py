import cv2, numpy as np, subprocess, os, sys
from scipy import ndimage as ndi
B='/home/claude/retouch/target/x86_64-unknown-linux-gnu/release/retouch-cli'
def psnr(a,b): return 10*np.log10(255**2/max(((a.astype(float)-b.astype(float))**2).mean(),1e-9))
def run(ids,tau,strength=0.45,extra=None):
    R=[];P=[];T=[];G0=[];G1=[]
    for i in ids:
        env=dict(os.environ,HEAL_TAU_HI=str(tau),HEAL_DUMP=f'/tmp/pd2/{i}.txt')
        if extra: env.update(extra)
        if os.path.exists(env['HEAL_DUMP']): os.remove(env['HEAL_DUMP'])
        subprocess.run([B,f'/tmp/pd2/{i}_b.png',f'/tmp/pd2/o_{i}',str(strength),'0','0'],env=env,capture_output=True)
        d=np.load(f'/tmp/pd2/{i}_d.npy').astype(np.float32)
        m=ndi.binary_closing(d>14,iterations=2); lab,n=ndi.label(m); sizes=ndi.sum(m,lab,range(1,n+1))
        ks=[k+1 for k,s in enumerate(sizes) if 6<=s<=3000]
        det=[tuple(map(float,l.split())) for l in open(env['HEAL_DUMP'])] if os.path.exists(env['HEAL_DUMP']) else []
        h,w=m.shape
        dm=ndi.binary_dilation(m,iterations=6)
        pts=[(int(round(y)),int(round(x))) for x,y,a in det if 0<=int(round(y))<h and 0<=int(round(x))<w]
        P.append(np.mean([dm[y,x] for y,x in pts]) if pts else 1.0)
        dl=np.zeros((h,w),bool)
        for y,x in pts: dl[y,x]=True
        dl=ndi.binary_dilation(dl,iterations=8)
        R.append(np.mean([dl[lab==k].any() for k in ks]) if ks else 1.0)
        T.append(len(det))
        b=cv2.imread(f'/tmp/pd2/{i}_b.png'); a=cv2.imread(f'/tmp/pd2/{i}_a.png'); o=cv2.imread(f'/tmp/pd2/o_{i}_out.png')
        G0.append(psnr(b,a)); G1.append(psnr(o,a))
    print(f'tau {tau:4.1f} str {strength}: recall {np.mean(R):.2f} precision {np.mean(P):.2f} dets/img {np.mean(T):5.0f} | PSNR vs your retouch: before {np.mean(G0):.2f} -> ours {np.mean(G1):.2f} (gain {np.mean(G1)-np.mean(G0):+.2f} dB)')
if __name__=='__main__':
    ids=[int(x) for x in sys.argv[2].split(',')]
    for t in sys.argv[1].split(','): run(ids,float(t))
