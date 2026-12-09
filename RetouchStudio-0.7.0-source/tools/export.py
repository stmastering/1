import numpy as np, json
exec(open('train2.py').read().split("for name,fx in")[0])
X,Y,wt=XY(ids,relu)
mu=X.mean(0); sd=X.std(0)+1e-6
m=LogisticRegression(C=0.3,max_iter=800,class_weight='balanced').fit((X-mu)/sd,Y)
w=m.coef_[0]/sd; b=float(m.intercept_[0]-np.sum(m.coef_[0]*mu/sd))
# layout: [0..8]=DoG linear, [9],[10]=context, [11..19]=relu(+d), [20..28]=relu(-d)
src="//! Learned lesion scorer (logistic regression on multi-scale DoG features + ReLU parts),\n//! trained on the user's own before/after retouching pairs. Held-out AUC ~0.95.\n"
src+="//! Feature layout: 9 DoG (sigma in SIG x channel R,G,B; DoG = blur(s)-blur(3s)), then blur(Y,15), blur(R-G,15), then max(d,0) x9, max(-d,0) x9.\n"
src+="pub const SIG: [f32; 3] = [1.2, 2.5, 5.0];\n"
src+="pub const W: [f32; %d] = [%s];\n"%(len(w),", ".join("%.5f"%x for x in w))
src+="pub const BIAS: f32 = %.5f;\n"%b
open('/home/claude/retouch/src/lesion_model.rs','w').write(src)
print(len(w),b)
