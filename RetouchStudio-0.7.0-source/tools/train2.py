import numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
ids=[1,2,3,4,5,6,8,9,10,11,12,13,14,16,17,18,19,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,37]
test=[4,10,17,24,31,36]; train=[i for i in ids if i not in test]
D={i:np.load(f'F{i}.npz') for i in ids}
def XY(ns,fx):
    X=np.concatenate([np.concatenate([fx(D[n]['P']),fx(D[n]['N'])]) for n in ns])
    Y=np.concatenate([np.r_[np.ones(len(D[n]['P'])),np.zeros(len(D[n]['N']))] for n in ns]); 
    wt=np.concatenate([np.r_[np.full(len(D[n]['P']),1.0/max(len(D[n]['P']),1)),np.full(len(D[n]['N']),1.0/len(D[n]['N']))] for n in ns])
    return X,Y,wt
lin=lambda F:F
def relu(F):
    d=F[:,:9]; return np.concatenate([F,np.maximum(d,0),np.maximum(-d,0)],1)
def prods(F):   # add pairwise products of the 3 mid-scale channel DoGs + abs
    d=F[:,:9]; return np.concatenate([relu(F),np.abs(d),d[:,3:4]*d[:,4:5],d[:,3:4]*d[:,5:6],d[:,4:5]*d[:,5:6]],1)
for name,fx in (('linear',lin),('linear+relu',relu),('+abs/products',prods)):
    X,Y,wt=XY(train,fx); Xt,Yt,_=XY(test,fx)
    mu=X.mean(0); sd=X.std(0)+1e-6
    m=LogisticRegression(C=0.3,max_iter=600,class_weight='balanced').fit((X-mu)/sd,Y)
    s=m.decision_function((Xt-mu)/sd)
    print(f'{name:16s} held-out AUC {roc_auc_score(Yt,s):.3f}  AP {average_precision_score(Yt,s):.3f}  (pos rate {Yt.mean():.2f})')
