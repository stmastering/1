import json
import numpy as np

ids = [2,5,6,23,36,1,7,16,20]
old = {}
for f in ("old_small.json", "old_subset.json"):
    for r in json.load(open("/workspace/work/meas/" + f)):
        old[r["id"]] = r
new = {r["id"]: r for r in json.load(open("/workspace/work/meas/new_final9.json"))}

def agg(d):
    v = [d[i] for i in ids if i in d]
    return dict(n=len(v),
                recall=float(np.mean([r["recall"] for r in v])),
                prec=float(np.mean([r["precision"] for r in v])),
                dets=float(np.mean([r["dets"] for r in v])),
                psnr0=float(np.mean([r["psnr_before"] for r in v])),
                psnr=float(np.mean([r["psnr_ours"] for r in v])))

o = agg(old)
n = agg(new)
print("%-26s %10s %10s" % ("", "старая 0.2", "новая 0.3"))
print("%-26s %10.3f %10.3f" % ("recall", o["recall"], n["recall"]))
print("%-26s %10.3f %10.3f" % ("precision", o["prec"], n["prec"]))
print("%-26s %10.0f %10.0f" % ("находок на кадр", o["dets"], n["dets"]))
print("%-26s %10.2f %10.2f" % ("PSNR фото к вашей ретуши", o["psnr0"], n["psnr0"]))
print("%-26s %10.2f %10.2f" % ("PSNR наш результат к вашей", o["psnr"], n["psnr"]))
print("%-26s %10.2f %10.2f" % ("разница, дБ", o["psnr"]-o["psnr0"], n["psnr"]-n["psnr0"]))
