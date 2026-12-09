//! Маска кожи: цветовой порог (YCbCr) + область лица + адаптивный цветовой гейт.
//!
//! Гейт нужен, чтобы эталон кожи брался с настоящей кожи: волосы, пирсинг,
//! блики и фон отсекаются, и в ремонт не попадают.
use crate::face::{self, Face, LM_NOSE};
use crate::filters::*;
use crate::facemesh::FaceMesh;
use crate::img::Img;
use rayon::prelude::*;

/// Набор масок для движка ретуши.
pub struct Masks {
    /// мягкая маска кожи (0..1) — по ней ищутся дефекты
    pub soft: Plane,
    /// «сырая» цветовая маска (0/1) — для оценки окружения дефекта
    pub raw: Plane,
    /// настоящая кожа (0/1) — только её можно брать эталоном (донор, заливка)
    pub clean: Plane,
    pub scale: f32,
}

/// sRGB (0..1, гамма) -> CIE L*a*b* (D65).
pub fn srgb_to_lab(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let lin = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    let (r, g, b) = (lin(r), lin(g), lin(b));
    let x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;
    let f = |t: f32| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let (fx, fy, fz) = (f(x / 0.95047), f(y / 1.0), f(z / 1.08883));
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

/// Плоскости Lab кадра.
pub fn to_lab(img: &Img) -> (Plane, Plane, Plane) {
    let n = img.w * img.h;
    let mut l = vec![0f32; n];
    let mut a = vec![0f32; n];
    let mut b = vec![0f32; n];
    l.par_iter_mut()
        .zip(a.par_iter_mut())
        .zip(b.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((lo, ao), bo))| {
            let (ll, aa, bb) = srgb_to_lab(img.d[3 * i], img.d[3 * i + 1], img.d[3 * i + 2]);
            *lo = ll;
            *ao = aa;
            *bo = bb;
        });
    (l, a, b)
}

fn median(v: &mut Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[v.len() / 2]
}

/// Устойчивый разброс (MAD -> сигма).
fn robust_scale(v: &[f32], med: f32) -> f32 {
    let mut d: Vec<f32> = v.iter().map(|&x| (x - med).abs()).collect();
    (median(&mut d) * 1.4826).max(1.0)
}

/// Адаптивный цветовой гейт: «настоящая кожа» рядом с опорным тоном.
/// Опорный тон снимается с маленького участка у носа — там кожа есть всегда.
pub fn colour_gate(lab: &(Plane, Plane, Plane), region: &Plane, seed: &Plane, sigma: f32, w: usize, h: usize) -> Plane {
    let (l, a, b) = lab;
    let n = l.len();
    let mut sl: Vec<f32> = Vec::new();
    let mut sa: Vec<f32> = Vec::new();
    let mut sb: Vec<f32> = Vec::new();
    for i in 0..n {
        if seed[i] > 0.5 {
            sl.push(l[i]);
            sa.push(a[i]);
            sb.push(b[i]);
        }
    }
    if sl.len() < 12 {
        sl.clear();
        sa.clear();
        sb.clear();
        for i in 0..n {
            if region[i] > 0.5 {
                sl.push(l[i]);
                sa.push(a[i]);
                sb.push(b[i]);
            }
        }
    }
    if sl.len() < 12 {
        return vec![1.0; n];
    }
    let (ml, ma, mb) = (median(&mut sl), median(&mut sa), median(&mut sb));
    let (kl, ka, kb) = (robust_scale(&sl, ml), robust_scale(&sa, ma), robust_scale(&sb, mb));
    let dist: Plane = (0..n)
        .into_par_iter()
        .map(|i| {
            let dl = (l[i] - ml) / kl;
            let da = (a[i] - ma) / ka;
            let db = (b[i] - mb) / kb;
            (dl * dl + da * da + db * db).sqrt()
        })
        .collect();
    let dist = blur(&dist, w, h, sigma);
    // порог: собственная разбросистость опорной области, но не меньше 2.6 сигм
    let step = (n / 200_000).max(1);
    let mut vals: Vec<f32> = (0..n).step_by(step).filter(|&i| region[i] > 0.5).map(|i| dist[i]).collect();
    let cut = if vals.is_empty() { 2.6 } else { median(&mut vals).max(2.6) };
    (0..n).map(|i| (1.0 - (dist[i] - cut) / cut).clamp(0.0, 1.0)).collect()
}

/// Маленький участок у носа — заведомо кожа.
fn nose_seed(w: usize, h: usize, face: &Face) -> Plane {
    let mut s = vec![0f32; w * h];
    let g = face::Geometry::of(face);
    let nose = face.landmarks[LM_NOSE];
    face::ellipse(&mut s, w, h, (nose[0], nose[1]), g.eye_dist * 0.45, g.eye_dist * 0.45, 0.0);
    s
}

/// Цветовая маска кожи по всему кадру (YCbCr + majority-фильтр).
pub fn color_mask(img: &Img) -> (Plane, Plane, f32) {
    let (w, h) = (img.w, img.h);
    let n = w * h;
    let dim = w.max(h) as f32;
    let mut m = vec![0f32; n];
    m.par_iter_mut().enumerate().for_each(|(i, o)| {
        let r = img.d[3 * i] * 255.0;
        let g = img.d[3 * i + 1] * 255.0;
        let b = img.d[3 * i + 2] * 255.0;
        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
        let ok = y > 30.0 && (77.0..=127.0).contains(&cb) && (133.0..=175.0).contains(&cr) && r > g && r > b;
        *o = if ok { 1.0 } else { 0.0 };
    });
    let b1 = threshold(&blur(&m, w, h, 0.003 * dim), 0.5);
    let b2 = threshold(&blur(&b1, w, h, 0.006 * dim), 0.5);
    let area: f32 = b2.par_iter().sum();
    let scale = if area < 0.01 * n as f32 { (0.1 * n as f32).sqrt() } else { area.sqrt() };
    let soft_all = blur(&b2, w, h, 0.0015 * dim);
    (soft_all, m, scale)
}

/// Маски кожи для кадра. Без достоверного лица все рабочие маски пустые.
pub fn masks(img: &Img, faces: &[Face]) -> Masks {
    let (soft_all, raw, scale) = color_mask(img);
    masks_from(img, faces, soft_all, raw, scale)
}

/// Маски кожи на основе уже посчитанной цветовой маски.
pub fn masks_from(img: &Img, faces: &[Face], soft_all: Plane, m: Plane, scale: f32) -> Masks {
    masks_with_protection(img, faces, soft_all, m, scale, false).expect("protection disabled")
}

pub(crate) fn masks_with_protection(img: &Img, faces: &[Face], soft_all: Plane, m: Plane,
                                   scale: f32, protect: bool) -> Result<Masks, String> {
    let (w, h) = (img.w, img.h);
    let n = w * h;
    let usable: Vec<&Face> = faces.iter().filter(|f| f.has_landmarks()).collect();
    if usable.is_empty() {
        // Fail closed: without a trustworthy face mesh there is no retouchable
        // region. Never fall back to a skin-colour mask over the whole frame.
        return Ok(Masks {
            soft: vec![0.0; n],
            raw: vec![0.0; n],
            clean: vec![0.0; n],
            scale,
        });
    }

    // Combine per-face masks independently. The colour of one face must not
    // suppress the tone of another face or allow spill outside its region.
    let lab = to_lab(img);
    let mut clean = vec![0f32; n];
    let mut soft = vec![0f32; n];
    for f in &usable {
        let fr = face::face_region_mask(w, h, f);
        let seed = nose_seed(w, h, f);
        let g = face::Geometry::of(f);
        let sigma = (g.eye_dist * 0.22).max(4.0);
        let gate = colour_gate(&lab, &fr, &seed, sigma, w, h);
        let cm: Plane = fr.par_iter().zip(gate.par_iter()).map(|(r, gt)|
            if *r > 0.5 && *gt > 0.35 { 1.0 } else { 0.0 }).collect();
        let closed = close(&cm, w, h, 2);
        let veto = if protect { Some(crate::semantic::infer(img, f)?) } else { None };
        clean.par_iter_mut().zip(soft.par_iter_mut()).enumerate().for_each(|(i, (c, s))| {
            if fr[i] <= 0.0 { return; }
            let keep = veto.as_ref().map_or(1.0, |v| v.at(i, w));
            *c = (*c).max(closed[i] * fr[i] * keep);
            *s = (*s).max(soft_all[i] * fr[i] * smoothstep(0.05, 0.25, gate[i]) * keep);
        });
    }

    Ok(Masks { soft, raw: m, clean, scale })
}

/// Build retouch masks from dense MediaPipe face meshes.
/// Eye, eyelid, eyebrow and lip contours are excluded from both candidates and donors.
pub(crate) fn masks_with_face_meshes(
    img: &Img,
    faces: &[FaceMesh],
    soft_all: Plane,
    m: Plane,
    scale: f32,
    protect: bool,
) -> Result<Masks, String> {
    let (w, h) = (img.w, img.h);
    let n = w * h;
    let usable: Vec<&FaceMesh> = faces.iter().filter(|f| f.is_valid()).collect();
    if usable.is_empty() {
        return Ok(Masks {
            soft: vec![0.0; n],
            raw: vec![0.0; n],
            clean: vec![0.0; n],
            scale,
        });
    }

    let lab = to_lab(img);
    let mut clean = vec![0.0f32; n];
    let mut soft = vec![0.0f32; n];
    let mut raw = vec![0.0f32; n];

    for mesh in usable {
        let region = mesh.face_region_mask(w, h);
        if !region.iter().any(|&v| v > 0.5) {
            continue;
        }
        let exclusions = mesh.exclusion_mask(w, h);
        let seed = nose_seed(w, h, &mesh.face);
        let geometry = face::Geometry::of(&mesh.face);
        let sigma = (geometry.eye_dist * 0.22).max(4.0);
        let gate = colour_gate(&lab, &region, &seed, sigma, w, h);
        let candidates: Plane = region
            .par_iter()
            .zip(gate.par_iter())
            .map(|(r, gt)| if *r > 0.5 && *gt > 0.35 { 1.0 } else { 0.0 })
            .collect();
        let closed = close(&candidates, w, h, 2);
        let veto = if protect {
            Some(crate::semantic::infer(img, &mesh.face)?)
        } else {
            None
        };

        clean
            .par_iter_mut()
            .zip(soft.par_iter_mut())
            .zip(raw.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((c, s), r))| {
                if region[i] <= 0.0 {
                    return;
                }
                let semantic_keep = veto.as_ref().map_or(1.0, |v| v.at(i, w));
                let feature_keep = 1.0 - exclusions[i].clamp(0.0, 1.0);
                let keep = semantic_keep * feature_keep * region[i];
                *c = (*c).max(closed[i] * keep);
                *s = (*s).max(
                    soft_all[i] * smoothstep(0.05, 0.25, gate[i]) * keep,
                );
                *r = (*r).max(m[i] * keep);
            });
    }

    Ok(Masks { soft, raw, clean, scale })
}

/// Морфологическое закрытие маски (закрыть дырки).
fn close(mask: &Plane, w: usize, h: usize, r: usize) -> Plane {
    if r == 0 {
        return mask.clone();
    }
    let d = dilate(mask, w, h, r);
    erode(&d, w, h, r as i32)
}

/// Эрозия квадратной маски.
fn erode(mask: &Plane, w: usize, h: usize, r: i32) -> Plane {
    if r <= 0 {
        return mask.clone();
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut ok = 1.0f32;
            let ya = (y as i32 - r).max(0) as usize;
            let yb = ((y as i32 + r) as usize + 1).min(h);
            let xa = (x as i32 - r).max(0) as usize;
            let xb = ((x as i32 + r) as usize + 1).min(w);
            let mut stop = false;
            for yy in ya..yb {
                if stop {
                    break;
                }
                for xx in xa..xb {
                    if mask[yy * w + xx] < 0.5 {
                        ok = 0.0;
                        stop = true;
                        break;
                    }
                }
            }
            out[y * w + x] = ok;
        }
    }
    out
}

/// Цветовая маска кожи без учёта лица (старый API).
pub fn skin_mask(img: &Img) -> (Plane, Plane, f32) {
    color_mask(img)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lab_of_skin_is_plausible() {
        let (l, a, b) = srgb_to_lab(0.85, 0.68, 0.58);
        assert!(l > 60.0 && l < 95.0, "L = {l}");
        assert!(a > 5.0 && a < 25.0, "a = {a}");
        assert!(b > 5.0 && b < 35.0, "b = {b}");
    }

    #[test]
    fn lab_of_metal_is_not_skin() {
        let (_l, a, b) = srgb_to_lab(0.75, 0.75, 0.76);
        assert!(a < 5.0, "металл должен отличаться по a*: a = {a}");
        assert!(b < 12.0, "металл должен отличаться по b*: b = {b}");
    }

    #[test]
    fn robust_scale_ignores_outliers() {
        let v = vec![10.0, 10.0, 10.0, 10.0, 10.0, 200.0];
        let s = robust_scale(&v, 10.0);
        assert!(s < 5.0, "разброс должен быть устойчивым: {s}");
    }

    #[test]
    fn no_face_yields_empty_working_masks() {
        let img = Img { w: 12, h: 12, d: vec![0.72; 12 * 12 * 3] };
        let masks = masks(&img, &[]);
        assert!(masks.soft.iter().all(|&v| v == 0.0));
        assert!(masks.raw.iter().all(|&v| v == 0.0));
        assert!(masks.clean.iter().all(|&v| v == 0.0));
    }
}
