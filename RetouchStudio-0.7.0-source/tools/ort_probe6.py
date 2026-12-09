import cv2, numpy as np, onnxruntime as ort
M = "/workspace/work/retouch-studio/ai_engine/models/face_detection_yunet_2023mar.onnx"
s = ort.InferenceSession(M)

def outputs(img, rgb):
    r = cv2.resize(img, (640,640)).astype(np.float32)
    if rgb:
        r = r[:, :, ::-1]
    x = r.transpose(2,0,1)[None]
    outs = s.run(None, {"input": x})
    d = {o.name: v for o, v in zip(s.get_outputs(), outs)}
    cls = np.concatenate([d["cls_8"].reshape(-1), d["cls_16"].reshape(-1), d["cls_32"].reshape(-1)])
    obj = np.concatenate([d["obj_8"].reshape(-1), d["obj_16"].reshape(-1), d["obj_32"].reshape(-1)])
    kps = np.concatenate([d["kps_8"].reshape(-1,10), d["kps_16"].reshape(-1,10), d["kps_32"].reshape(-1,10)])
    score = np.sqrt(np.clip(cls,0,1)*np.clip(obj,0,1))
    return score, kps

def anchor_grid(order, corner):
    out = []
    for st in (8,16,32):
        n = 640//st
        for a in range(n):
            for b in range(n):
                i, j = (a, b) if order == "row" else (b, a)
                off = 0.0 if corner == "tl" else st/2.0
                out.append((i*st+off, j*st+off, st))
    return out

names = ["demo_skin_retouching", "fixture_p_1062", "fixture_p_823", "fixture_p_453"]
for name in names:
    img = cv2.imread("/workspace/work/testpix/%s.jpg" % name)
    H, W = img.shape[:2]
    net = cv2.FaceDetectorYN.create(M, "", (320, 320), 0.6, 0.3, 5000)
    net.setInputSize((W, H))
    _, dets = net.detect(img)
    if dets is None or len(dets) == 0:
        print("==", name, "нет лиц")
        continue
    ref = dets[0][4:14].reshape(5,2).astype(np.float64)
    print("==", name, "opencv lm", np.round(ref,1).tolist())
    for rgb in (True, False):
        score, kps = outputs(img, rgb)
        for order in ("row", "col"):
            for corner in ("tl", "ctr"):
                for sgn in (1.0, -1.0):
                    anchors = anchor_grid(order, corner)
                    best = None
                    for k in np.argsort(-score)[:300]:
                        ax, ay, st = anchors[k]
                        kp = (np.array([ax, ay]) + sgn*kps[k].reshape(5,2)*st) * np.array([W/640.0, H/640.0])
                        err = float(np.abs(kp - ref).mean())
                        if best is None or err < best[0]:
                            best = (err, float(score[k]))
                    if best[0] < 8.0:
                        print("   MATCH rgb=%-5s order=%s corner=%s sgn=%+.0f err=%5.1f score=%.3f" % (rgb, order, corner, sgn, best[0], best[1]))
