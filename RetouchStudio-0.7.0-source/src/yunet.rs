//! YuNet (OpenCV Zoo, MIT): local face landmarks, never sends an image off-device.
use crate::{face::{Face, Geometry}, img::Img};
use ort::{session::Session, value::Tensor};
use std::sync::{Mutex, OnceLock};

const MODEL: &[u8] = include_bytes!("../models/yunet.onnx");
const SIDE: usize = 640;
static SESSION: OnceLock<Result<Mutex<Session>, String>> = OnceLock::new();

pub(crate) fn init_runtime() -> Result<(), String> {
    static RUNTIME: OnceLock<Result<(), String>> = OnceLock::new();
    RUNTIME.get_or_init(load_runtime).clone()
}

fn load_runtime() -> Result<(), String> {
    #[cfg(target_os = "windows")]
    const LIB: &str = "onnxruntime.dll";
    #[cfg(target_os = "linux")]
    const LIB: &str = "libonnxruntime.so.1.23.2";
    #[cfg(all(not(target_os = "linux"), not(target_os = "windows")))]
    const LIB: &str = "libonnxruntime.dylib";
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let local = exe.with_file_name(LIB);
    #[cfg(target_os = "windows")]
    let path = local;
    #[cfg(not(target_os = "windows"))]
    let path = std::env::var_os("ORT_DYLIB_PATH").map(std::path::PathBuf::from).unwrap_or(local);
    ort::init_from(&path).map_err(|e| format!("{}: {e}", path.display()))?.commit();
    Ok(())
}

fn init() -> Result<Mutex<Session>, String> {
    init_runtime()?;
    let session = Session::builder().map_err(|e| e.to_string())?
        .with_intra_threads(2).map_err(|e| e.to_string())?
        .commit_from_memory(MODEL).map_err(|e| e.to_string())?;
    Ok(Mutex::new(session))
}

pub fn runtime_error() -> Option<String> {
    SESSION.get().and_then(|r| r.as_ref().err()).cloned()
}

#[derive(Clone, Copy)]
struct Candidate { bounds: [f32; 4], face: Face }

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let common = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    if common == 0.0 { return 0.0; }
    common / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - common)
}

fn infer(img: &Img) -> Result<Vec<Face>, String> {
    let scale = SIDE as f32 / img.w.max(img.h) as f32;
    let (w, h) = (((img.w as f32 * scale).round() as usize).clamp(1, SIDE), ((img.h as f32 * scale).round() as usize).clamp(1, SIDE));
    let (sx, sy) = (img.w as f32 / w as f32, img.h as f32 / h as f32);
    let buf = image::imageops::resize(&img.to_rgb8(), w as u32, h as u32, image::imageops::FilterType::Triangle);
    let mut bgr = vec![0.0f32; SIDE * SIDE * 3];
    for (x, y, p) in buf.enumerate_pixels() {
        let i = y as usize * SIDE + x as usize;
        for ch in 0..3 { bgr[ch * SIDE * SIDE + i] = p[2-ch] as f32; }
    }
    let mut session = SESSION.get_or_init(init).as_ref().map_err(|e| e.clone())?.lock().map_err(|e| e.to_string())?;
    let tensor = Tensor::from_array(([1, 3, SIDE, SIDE], bgr)).map_err(|e| e.to_string())?;
    let outputs = session.run(ort::inputs![tensor]).map_err(|e| e.to_string())?;
    let get = |name: &str| -> Result<&[f32], String> {
        outputs.get(name).ok_or_else(|| format!("Output {name} missing"))?.try_extract_tensor::<f32>().map(|(_, data)| data).map_err(|e| e.to_string())
    };
    let mut candidates = Vec::new();
    for stride in [8, 16, 32] {
        let cols = SIDE / stride;
        let cls = get(&format!("cls_{stride}"))?;
        let obj = get(&format!("obj_{stride}"))?;
        let bbox = get(&format!("bbox_{stride}"))?;
        let kps = get(&format!("kps_{stride}"))?;
        if cls.len() != cols*cols || obj.len() != cls.len() || bbox.len() != cls.len()*4 || kps.len() != cls.len()*10 { return Err("Shape mismatch".into()); }
        for i in 0..cls.len() {
            let score = (cls[i].clamp(0.0,1.0) * obj[i].clamp(0.0,1.0)).sqrt();
            if !score.is_finite() || score < 0.80 { continue; }
            let (x, y, st) = ((i % cols) as f32, (i / cols) as f32, stride as f32);
            let (cx, cy) = ((x+bbox[4*i])*st, (y+bbox[4*i+1])*st);
            if !(0.0..w as f32).contains(&cx) || !(0.0..h as f32).contains(&cy) { continue; }
            let (hw, hh) = (0.5*bbox[4*i+2].exp()*st, 0.5*bbox[4*i+3].exp()*st);
            if !hw.is_finite() || !hh.is_finite() || hw.min(hh) < 4.0 { continue; }
            let lm = std::array::from_fn(|k| [(x+kps[10*i+2*k])*st*sx, (y+kps[10*i+2*k+1])*st*sy]);
            if lm.iter().flatten().any(|v| !v.is_finite()) { continue; }
            let g = Geometry::of_points(&lm);
            if g.eye_dist < 7.0 || g.eye_to_mouth < 7.0 || g.eye_dist > 2.4*g.eye_to_mouth || g.eye_to_mouth > 2.8*g.eye_dist { continue; }
            candidates.push(Candidate { bounds: [cx-hw, cy-hh, cx+hw, cy+hh], face: Face::from_landmarks(lm, score, img.w) });
        }
    }
    candidates.sort_by(|a,b| b.face.score.total_cmp(&a.face.score));
    let mut selected: Vec<Candidate> = Vec::new();
    for item in candidates {
        if selected.iter().all(|s| iou(item.bounds, s.bounds) < 0.30) {
            selected.push(item);
            if selected.len() == 12 { break; }
        }
    }
    Ok(selected.into_iter().map(|c| c.face).collect())
}

pub fn detect(img: &Img) -> Vec<Face> {
    infer(img).unwrap_or_else(|e| { eprintln!("YuNet: {e}"); Vec::new() })
}
