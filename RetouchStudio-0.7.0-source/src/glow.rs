//! Опциональный второй источник кандидатов: YOLOv8s acne_detector (Glowlytics, MIT).
//!
//! Модель НЕ встроена в программу: файл models/acne_detector.onnx кладётся рядом
//! с EXE (путь можно задать переменной окружения RETOUCH_ACNE_MODEL).
//! Если файла нет или источник выключен — программа работает как обычно.
//!
//! Замер на 39 парах «до/после» пользователя (tools/eval_glowlytics.py и
//! tools/sweep_glowlytics.py): при пороге 0,05 модель даёт 79 рамок на кадр,
//! из них 27 % попадают в правки пользователя, накрыто 12 % правок; на новых
//! парах (свадебные кадры) рамок нет вовсе. Поэтому по умолчанию источник
//! выключен и включается только вручную: RETOUCH_ACNE=1 или флажок в окне.
use crate::img::Img;
use ort::{session::Session, value::Tensor};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

/// Минимальная уверенность, при которой рамка вообще рассматривается.
pub const CONF_MIN: f32 = 0.25;
const SIDE: usize = 640;

pub struct Hit {
    /// центр рамки в пикселях кадра
    pub cx: f32,
    pub cy: f32,
    /// размер рамки в пикселях кадра
    pub w: f32,
    pub h: f32,
    pub conf: f32,
}

static SESSION: OnceLock<Result<Mutex<Session>, String>> = OnceLock::new();

/// Путь к модели: переменная окружения или models/acne_detector.onnx рядом с программой.
pub fn model_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("RETOUCH_ACNE_MODEL") {
        let p = PathBuf::from(p);
        return if p.is_file() { Some(p) } else { None };
    }
    let exe = std::env::current_exe().ok()?;
    let p = exe.parent()?.join("models").join("acne_detector.onnx");
    if p.is_file() { Some(p) } else { None }
}

/// Модель найдена — источник можно включать.
pub fn available() -> bool {
    model_path().is_some()
}

fn init(path: &PathBuf) -> Result<Mutex<Session>, String> {
    crate::ort_runtime::init_runtime()?;
    let model = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let session = Session::builder().map_err(|e| e.to_string())?
        .with_intra_threads(2).map_err(|e| e.to_string())?
        .commit_from_memory(&model).map_err(|e| e.to_string())?;
    Ok(Mutex::new(session))
}

/// Рамки детектора в координатах кадра.
pub fn detect(img: &Img) -> Vec<Hit> {
    let Some(path) = model_path() else { return Vec::new(); };
    let init_result = SESSION.get_or_init(|| init(&path));
    let mut session = match init_result {
        Ok(s) => match s.lock() {
            Ok(g) => g,
            Err(e) => { eprintln!("acne_detector: {e}"); return Vec::new(); }
        },
        Err(e) => { eprintln!("acne_detector: {e}"); return Vec::new(); }
    };
    // кадр вписывается в квадрат 640, поля — 114 (как при обучении модели)
    let k = SIDE as f32 / img.w.max(img.h) as f32;
    let (w, h) = (
        ((img.w as f32 * k).round() as usize).clamp(1, SIDE),
        ((img.h as f32 * k).round() as usize).clamp(1, SIDE),
    );
    let (ox, oy) = ((SIDE - w) / 2, (SIDE - h) / 2);
    let src = img.to_rgb8();
    let small = image::imageops::resize(&src, w as u32, h as u32, image::imageops::FilterType::Triangle);
    let mut buf = vec![114.0f32 / 255.0; SIDE * SIDE * 3];
    for (x, y, p) in small.enumerate_pixels() {
        let i = y as usize * SIDE + x as usize;
        for ch in 0..3 {
            buf[ch * SIDE * SIDE + i] = p[ch] as f32 / 255.0;
        }
    }
    let tensor = match Tensor::from_array(([1, 3, SIDE, SIDE], buf)) {
        Ok(t) => t,
        Err(e) => { eprintln!("acne_detector: {e}"); return Vec::new(); }
    };
    let outputs = match session.run(ort::inputs![tensor]) {
        Ok(o) => o,
        Err(e) => { eprintln!("acne_detector: {e}"); return Vec::new(); }
    };
    let data = match outputs.get("output0").and_then(|v| v.try_extract_tensor::<f32>().ok()) {
        Some((_, d)) => d,
        None => { eprintln!("acne_detector: в выходе нет output0"); return Vec::new(); }
    };
    // output0: [1, 5, 8400] — cx, cy, w, h, conf в координатах квадрата 640
    if data.len() < 5 * 8400 {
        return Vec::new();
    }
    let sx = img.w as f32 / w as f32;
    let sy = img.h as f32 / h as f32;
    let mut hits = Vec::new();
    for i in 0..8400 {
        let cf = data[4 * 8400 + i];
        if cf < CONF_MIN {
            continue;
        }
        let cx = (data[i] - ox as f32) * sx;
        let cy = (data[8400 + i] - oy as f32) * sy;
        let bw = data[2 * 8400 + i] * sx;
        let bh = data[3 * 8400 + i] * sy;
        if !cx.is_finite() || !cy.is_finite() || bw <= 0.0 || bh <= 0.0 {
            continue;
        }
        hits.push(Hit { cx, cy, w: bw, h: bh, conf: cf });
    }
    hits
}
