//! Local MediaPipe Selfie Multiclass veto; never adds eligible retouch pixels.
use crate::{face::{Face, Geometry}, filters::smoothstep, img::Img};
use ort::{session::Session, value::Tensor};
use std::sync::{Mutex, OnceLock};

const SIDE: usize = 256;
const MODEL: &[u8] = include_bytes!("../models/selfie_multiclass.onnx");
static SESSION: OnceLock<Result<Mutex<Session>, String>> = OnceLock::new();

#[derive(Clone, Copy)]
struct Crop {
    x: f32,
    y: f32,
    step: f32,
}

impl Crop {
    fn around(f: &Face) -> Self {
        let g = Geometry::of(f);
        let span = (4.4 * g.eye_dist.max(g.eye_to_mouth)).max(32.0);
        // Take in enough forehead/hair while retaining the whole retouch ellipse.
        let shift = 0.16 * g.eye_to_mouth;
        Self { x: g.eye_mid.0 + g.axis.0 * shift - span / 2.0,
            y: g.eye_mid.1 + g.axis.1 * shift - span / 2.0, step: span / SIDE as f32 }
    }
    fn image_index(self, x: usize, y: usize) -> (f32, f32) {
        (self.x + (x as f32 + 0.5) * self.step - 0.5,
         self.y + (y as f32 + 0.5) * self.step - 0.5)
    }
    fn model_index(self, x: f32, y: f32) -> (f32, f32) {
        ((x + 0.5 - self.x) / self.step - 0.5, (y + 0.5 - self.y) / self.step - 0.5)
    }
}

fn axis(p: f32, len: usize) -> (usize, usize, f32) {
    let p = p.clamp(0.0, (len - 1) as f32);
    let i = p as usize;
    (i, (i + 1).min(len - 1), p.fract())
}
fn sample(x: f32, y: f32, w: usize, h: usize, at: impl Fn(usize) -> f32) -> f32 {
    let (x0, x1, fx) = axis(x, w);
    let (y0, y1, fy) = axis(y, h);
    let u = at(y0 * w + x0) * (1.0 - fx) + at(y0 * w + x1) * fx;
    let v = at(y1 * w + x0) * (1.0 - fx) + at(y1 * w + x1) * fx;
    u * (1.0 - fy) + v * fy
}

fn keep(logits: &[f32]) -> f32 {
    // Order: background, hair, body-skin, face-skin, clothes, others.
    // These are logits, not probabilities. Only veto well-separated target
    // classes; do not treat ambiguous `others` or body-skin as proof.
    let protected = logits[0].max(logits[1]).max(logits[4]);
    let competing = logits[2].max(logits[3]).max(logits[5]);
    1.0 - smoothstep(1.15, 2.80, protected - competing)
}

pub(crate) struct Veto { crop: Crop, keep: Vec<f32> }
impl Veto {
    pub(crate) fn at(&self, i: usize, w: usize) -> f32 {
        let (x, y) = self.crop.model_index((i % w) as f32, (i / w) as f32);
        sample(x, y, SIDE, SIDE, |i| self.keep[i])
    }
}

fn init() -> Result<Mutex<Session>, String> {
    crate::ort_runtime::init_runtime()?;
    let session = Session::builder().map_err(|e| e.to_string())?
        .with_intra_threads(2).map_err(|e| e.to_string())?
        .commit_from_memory(MODEL).map_err(|e| e.to_string())?;
    Ok(Mutex::new(session))
}

pub(crate) fn infer(img: &Img, f: &Face) -> Result<Veto, String> {
    let crop = Crop::around(f);
    let mut rgb = Vec::with_capacity(SIDE * SIDE * 3);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let (sx, sy) = crop.image_index(x, y);
            for c in 0..3 {
                rgb.push(2.0 * sample(sx, sy, img.w, img.h, |i| img.d[3*i+c]) - 1.0);
            }
        }
    }
    let t = Tensor::from_array(([1, SIDE, SIDE, 3], rgb)).map_err(|e| e.to_string())?;
    let mut s = SESSION.get_or_init(init).as_ref().map_err(Clone::clone)?.lock().map_err(|e| e.to_string())?;
    let outputs = s.run(ort::inputs![t]).map_err(|e| e.to_string())?;
    let (shape, data) = outputs.get("Identity").ok_or("MediaPipe: missing output")?
        .try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
    if &shape[..] != [1, SIDE as i64, SIDE as i64, 6] || data.len() != SIDE * SIDE * 6
        || data.iter().any(|p| !p.is_finite()) {
        return Err("MediaPipe: invalid output".into());
    }
    Ok(Veto { crop, keep: data.chunks_exact(6).map(keep).collect() })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conservative_class_veto() {
        assert_eq!(keep(&[0., 4., 0., 0., 0., 0.]), 0.);
        assert_eq!(keep(&[4., 0., 0., 0., 0., 0.]), 0.);
        assert_eq!(keep(&[0., 0., 0., 0., 4., 0.]), 0.);
        assert_eq!(keep(&[0., 4., 0., 3., 0., 0.]), 1.);
        assert_eq!(keep(&[0., 2., 3., 0., 0., 0.]), 1.);
        assert_eq!(keep(&[0., 0., 0., 0., 0., 4.]), 1.);
        assert!((0.0..1.0).contains(&keep(&[0., 2., 0., 0., 0., 0.])));
    }
    #[test]
    fn crop_maps_pixel_centres_and_clamps_edges() {
        let c = Crop { x: -30.0, y: 20.0, step: 2.0 };
        let (a,b) = c.image_index(11, 200);
        assert_eq!(c.model_index(a,b), (11.,200.));
        let data = [1.,2.,3.,4.];
        assert_eq!(sample(-10.,4.,2,2,|i| data[i]), 3.);
        assert_eq!(sample(0.5,0.5,2,2,|i| data[i]), 2.5);
    }
}
