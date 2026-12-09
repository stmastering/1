//! Portrait Volumes: smooth volume map from a face template (highlights on forehead/nose/
//! cheekbones/chin, shadows on temples/under cheekbones/jaw), applied as a low-frequency gain.
use crate::face::Face;
use crate::filters::*;
use crate::img::Img;
use crate::{Cancelled, Ctl};
use rayon::prelude::*;

fn g(u: f32, v: f32, u0: f32, v0: f32, su: f32, sv: f32) -> f32 {
    (-0.5 * (((u - u0) / su).powi(2) + ((v - v0) / sv).powi(2))).exp()
}

pub fn volumes(img: &Img, skin: &[f32], scale: f32, face: &Face, strength: f32, ctl: &Ctl) -> Result<Img, Cancelled> {
    let (w, h) = (img.w, img.h);
    let wf = w as f32;
    let (cx, cy) = (face.cx * wf, face.cy * wf);
    let (a, b) = ((face.fw * wf / 2.0).max(4.0), (face.fh * wf / 2.0).max(4.0));
    let (sn, cs) = face.angle.to_radians().sin_cos();
    let st = ((w.max(h) as f32 / 700.0).round() as usize).max(1);
    let (gw, gh) = (w.div_ceil(st), h.div_ceil(st));
    ctl.check()?;
    let mut grid = vec![0f32; gw * gh];
    grid.par_iter_mut().enumerate().for_each(|(i, o)| {
        let x = (i % gw * st) as f32 - cx;
        let y = (i / gw * st) as f32 - cy;
        let u = (x * cs + y * sn) / a;
        let v = (-x * sn + y * cs) / b;
        let au = u.abs();
        let hi = 0.9 * g(u, v, 0.0, -0.55, 0.45, 0.2)
            + 1.0 * g(u, v, 0.0, 0.05, 0.13, 0.35)
            + 0.8 * g(au, v, 0.5, 0.08, 0.2, 0.15)
            + 0.6 * g(u, v, 0.0, 0.82, 0.25, 0.12);
        let sh = 0.8 * g(au, v, 0.95, -0.35, 0.15, 0.3)
            + 1.0 * g(au, v, 0.62, 0.45, 0.17, 0.16)
            + 0.9 * g(au, v, 0.92, 0.5, 0.15, 0.3)
            + 0.4 * g(au, v, 0.3, 0.2, 0.1, 0.2);
        let r = (u * u + v * v).sqrt();
        let fall = 1.0 - smoothstep(0.9, 1.25, r);
        *o = (hi - sh).clamp(-1.0, 1.0) * fall;
    });
    let grid = blur(&grid, gw, gh, (0.03 * scale / st as f32).max(1.0));
    let mut map = upsample(&grid, gw, gh, st, w, h);
    ctl.set(0.6);
    map.par_iter_mut().zip(skin.par_iter()).for_each(|(m, s)| *m *= s);
    let e = 0.5 * strength.clamp(0.0, 1.0);
    let mut out = img.clone();
    out.d.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
        let gain = (map[i] * e).exp2();
        for c in 0..3 {
            px[c] = (px[c] * gain).clamp(0.0, 1.0);
        }
    });
    ctl.set(1.0);
    Ok(out)
}
