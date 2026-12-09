"""Evaluate a detector recalibration, never edit Rust sources automatically.

Usage: calibrate_pairs062.py PAIRS WORK BASELINE_CLI BASELINE_RS [--glow ACNE_ONNX]
PAIRS contains correctly matched before (N).jpg and after (N).jpg. Use a new WORK
folder for each dataset/baseline. WORK includes private diagnostics; never ship it.
Requires numpy, opencv-python-headless, scikit-learn (and onnxruntime for --glow).
Set ORT_DYLIB_PATH for the Rust CLI. Pairs 4/8/12/16/20 are locked validation.
Reference labels describe localized edits, not a medical annotation of acne.
"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from calibrate_pairs04 import blur, labels, read_rgb

HOLDOUT = {4, 8, 12, 16, 20}
TAU = 2.42  # Heal 45%: 2.35 - 1.4*(.45-.50)
LEVELS = (0.12, 0.25, 0.45, 0.70, 1.0)


def extract(pairs, work, cli, w0, b0):
    frames = []
    for path in sorted(pairs.glob('before (*.jpg'), key=lambda p: int(p.stem.split('(')[1][:-1])):
        i = int(path.stem.split('(')[1][:-1]); p = work / str(i)
        f = p.with_suffix('.f'); skin_file = p.with_suffix('.f.skin'); log = p.with_suffix('.log')
        orig = work / f'{i}_orig.png'
        if not (f.exists() and skin_file.exists() and log.exists() and orig.exists()):
            log.write_text(subprocess.check_output([cli, path, p, '.45', '0', '0'], text=True,
                env=dict(os.environ, HEAL_PASSES='1', HEAL_F_FILE=str(f), RETOUCH_MEDIAPIPE='0')))
        if not skin_file.exists():
            print(f'{i}: no skin mask'); continue
        b = read_rgb(orig); a = read_rgb(pairs / f'after ({i}).jpg')
        if a.shape != b.shape:
            raise ValueError(f'{i}: expected identical dimensions, got {b.shape} and {a.shape}')
        h, w = b.shape[:2]
        skin = np.fromfile(skin_file, np.uint8).reshape(h, w) > 175
        try:
            pos, neg = labels(b, a, skin)
        except ValueError as e:
            print(f'{i}: {e}'); continue
        masks = [np.flatnonzero(z) for z in (pos, neg)]
        npos, nneg = map(len, masks)
        print(f'{i}: edit pixels {npos}, stable skin pixels {nneg}', flush=True)
        # Without reliable positive labels a frame cannot measure ranking.
        if min(npos, nneg) < 20:
            continue
        cv2.imwrite(str(p.with_suffix('.labels.png')), pos.astype(np.uint8)*255+neg.astype(np.uint8)*127)
        rng = np.random.default_rng(4200+i)
        inds = np.r_[*[rng.choice(z, min(n, m), replace=False) for z,n,m in zip(masks,(npos,nneg),(6000,28000))]]
        y = np.arange(len(inds)) < min(npos,6000)
        s = np.where(y,npos/y.sum(),nneg/(~y).sum())  # preserve natural AP prevalence
        k = max(.01, float(re.search(r'scale ([\d.]+)', log.read_text())[1]) / 1713.)
        r,g,bb = (b.astype(np.float32)/255).transpose(2,0,1)
        x = np.stack([(blur(ch, max(sig*k,.8)) - blur(ch,max(3*sig*k,2.4))).ravel()[inds]
                      for sig in (1.2,2.5,5.) for ch in (r,g,bb)], axis=1)
        sc = max(15*k,4)
        x = np.c_[x,blur(.299*r+.587*g+.114*bb,sc).ravel()[inds],blur(r-g,sc).ravel()[inds],np.maximum(x,0),np.maximum(-x,0)]
        base = np.fromfile(f,'<f4')[inds]
        err = np.quantile(np.abs(base-x@w0-b0),.95)
        if err > .10:
            raise ValueError(f'{i}: baseline features differ from Rust (p95 = {err:.3f})')
        frames.append((i,x,y,base,s,inds))
    return frames


def fit(frames, level):
    x,y,base = [np.concatenate([f[j] for f in frames]) for j in (1,2,3)]
    sample = np.concatenate([np.where(f[2], .45/f[2].sum(), .55/(~f[2]).sum()) for f in frames])
    sample *= len(x)/sample.sum()
    d = np.maximum(x.std(0), 0.001)
    model = LogisticRegression(C=.015, max_iter=220, tol=1e-5)
    # Learn a correction to the old logit, not a new model from scratch.
    model.fit(np.c_[x/d,base], y, sample_weight=sample)
    dw = level * model.coef_[0,:29]/d
    return dw


def metrics(f, score):
    _, _,y,_,s,_=f
    return np.array([roc_auc_score(y,score,sample_weight=s),average_precision_score(y,score,sample_weight=s),
        (score[y]>TAU).mean(),(score[~y]>TAU).mean()])


def glow(onnx, work, frames):
    import onnxruntime as ort
    so=ort.SessionOptions(); so.intra_op_num_threads=3
    sess=ort.InferenceSession(str(onnx), sess_options=so, providers=['CPUExecutionProvider'])
    for f in frames:
        if f[0] not in HOLDOUT:
            continue
        b=read_rgb(work/f'{f[0]}_orig.png'); h,w=b.shape[:2]; k=640/max(w,h)
        nw,nh=round(w*k),round(h*k); x=(640-nw)//2; y=(640-nh)//2
        pad=np.full((640,640,3),114,np.uint8); pad[y:y+nh,x:x+nw]=cv2.resize(b,(nw,nh),interpolation=cv2.INTER_AREA)
        out=sess.run(None,{sess.get_inputs()[0].name:np.ascontiguousarray(pad.transpose(2,0,1)[None],dtype=np.float32)/255})[0]
        assert out.shape==(1,5,8400),out.shape
        # Dense diagnostic: max score of any proposal covering a pixel; NMS not needed for this ranking.
        heat=np.zeros((640,640),np.float32)
        for cx,cy,bw,bh,conf in out[0].T:
            x0,x1=np.clip([int(cx-bw/2),int(np.ceil(cx+bw/2)),],0,640)
            y0,y1=np.clip([int(cy-bh/2),int(np.ceil(cy+bh/2)),],0,640)
            heat[y0:y1,x0:x1]=np.maximum(heat[y0:y1,x0:x1],conf)
        m=metrics(f,cv2.resize(heat[y:y+nh,x:x+nw],(w,h),interpolation=cv2.INTER_NEAREST).ravel()[f[5]])
        print(f'Glowlytics full-frame {f[0]}: AUC={m[0]:.4f} AP={m[1]:.4f}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('pairs','work','cli','baseline'):
        p.add_argument(n,type=Path)
    p.add_argument('--glow',type=Path)
    a=p.parse_args(); cv2.setNumThreads(2); a.work.mkdir(parents=True,exist_ok=True)
    text=a.baseline.read_text(); w=np.fromstring(re.search(r'W: \[f32; 29\] = \[(.*?)\]',text,re.S)[1],sep=','); b=float(re.search(r'BIAS: f32 = ([\d.-]+)',text)[1])
    frames=extract(a.pairs,a.work,a.cli.resolve(),w,b)
    train=[f for f in frames if f[0] not in HOLDOUT]; hold=[f for f in frames if f[0] in HOLDOUT]
    if len(train)<8 or len(hold)<4:
        raise ValueError('Not enough pairs with both labels to run the intended validation')
    base=np.mean([metrics(f,f[3]) for f in train],axis=0)
    print('Training CV baseline: AUC, AP, true/false seed rates:',base)
    # Four photo-disjoint folds on training only. The five holdout photos never influence selection or fitting.
    acc={v:[] for v in LEVELS}
    for j in range(4):
        tr=[f for k,f in enumerate(train) if k%4!=j]; va=[f for k,f in enumerate(train) if k%4==j]
        dw=fit(tr,1.)
        for level in LEVELS:
            # For scaled correction, recompute cutoff on training only.
            d=dw*level
            shift=calibrate(tr,d)
            acc[level].extend(metrics(f,f[3]+f[1]@d+shift) for f in va)
    means={l:np.mean(m,0) for l,m in acc.items()}
    for l,m in means.items(): print('CV',l,m)
    good=[l for l,m in means.items() if m[0]>base[0] and m[2]>base[2] and m[3]<=base[3]*1.12]
    level=max(good or LEVELS,key=lambda l:means[l][1]); d=fit(train,level); db=calibrate(train,d)
    both=[]
    for f in hold:
        pair=np.stack([metrics(f,f[3]),metrics(f,f[3]+f[1]@d+db)]); both.append(pair)
        print('Locked',f[0],pair.tolist())
    avg=np.mean(both,0); print('Locked means:',avg)
    passed=bool(good and avg[1,0]>avg[0,0] and avg[1,1]>avg[0,1] and avg[1,2]>avg[0,2] and avg[1,3]<=avg[0,3]*1.15)
    (a.work/'metrics.json').write_text(json.dumps(dict(level=level, train=[f[0] for f in train],hold=[f[0] for f in hold],locked=avg.tolist(),passed=passed),indent=2))
    if passed:
        (a.work/'candidate.txt').write_text('pub const W: [f32; 29] = ['+', '.join(f'{z:.6f}' for z in w+d)+f'];\npub const BIAS: f32 = {b+db:.6f};\n')
    else:
        (a.work/'candidate.txt').unlink(missing_ok=True)
    if a.glow: glow(a.glow,a.work,frames)


def calibrate(frames,d):
    neg=[f[3][~f[2]] for f in frames]; prev=np.mean([np.mean(z>TAU) for z in neg]);
    after=np.concatenate([z+f[1][~f[2]]@d for f,z in zip(frames,neg)])
    order=np.argsort(after); rates=np.concatenate([np.full(len(z),1/len(z)) for z in neg])[order]
    j=np.searchsorted(np.cumsum(rates),(1-prev)*len(frames)).clip(0,len(after)-1)
    return TAU-after[order[j]]


if __name__=='__main__': main()
