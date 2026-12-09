//! Dodge & Burn: separate tone (low freq) from texture, flatten local shadows/highlights
//! with a smooth multiplicative gain, so texture is untouched. Also builds a Soft Light layer.
use crate::filters::*;
use crate::img::Img;
use crate::{Cancelled, Ctl};
use rayon::prelude::*;

pub struct DbOut {
    pub img: Img,
    /// Soft Light layer, 0.5 = neutral.
    pub layer: Plane,
}

fn soft(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        b - (1.0 - 2.0 * s) * b * (1.0 - b)
    } else {
        let d = if b <= 0.25 { ((16.0 * b - 12.0) * b + 4.0) * b } else { b.sqrt() };
        b + (2.0 * s - 1.0) * (d - b)
    }
}

/// Find layer value s so that soft_light(b, s) == t.
pub fn soft_light_inverse(b: f32, t: f32) -> f32 {
    if (t - b).abs() < 1e-5 {
        return 0.5;
    }
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..14 {
        let m = 0.5 * (lo + hi);
        if soft(b, m) < t {
            lo = m
        } else {
            hi = m
        }
    }
    0.5 * (lo + hi)
}

pub fn dodge_burn(img: &Img, skin: &[f32], scale: f32, strength: f32, ctl: &Ctl) -> Result<DbOut, Cancelled> {
    let (w, h) = (img.w, img.h);
    let n = w * h;
    let y = img.luma();
    let s1 = (0.006 * scale).max(1.5);
    let s2 = (0.035 * scale).max(6.0);
    ctl.check()?;
    let low = blur(&y, w, h, s1);
    ctl.scoped(0.0, 1.0).set(0.3);
    let mid = blur(&y, w, h, s2);
    ctl.check()?;
    ctl.set(0.6);
    // мягче: растяжка тона не должна давать жёстких перепадов
    let alpha = strength.clamp(0.0, 1.0) * 0.7;
    let mut gain: Plane = (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, yy) = (i % w, i / w);
            let l = |dx: isize, dy: isize| {
                let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                let yv = (yy as isize + dy).clamp(0, h as isize - 1) as usize;
                low[yv * w + xx]
            };
            let gx = (l(1, 0) - l(-1, 0)) * 0.5;
            let gy = (l(0, 1) - l(0, -1)) * 0.5;
            let gm = (gx * gx + gy * gy).sqrt();
            let wgt = 1.0 / (1.0 + (gm / 0.02).powi(2));
            let d = (low[i] - mid[i]).clamp(-0.1, 0.1);
            let target = low[i] - alpha * d * wgt;
            let g = (target / low[i].max(0.02)).clamp(0.68, 1.45);
            1.0 + (g - 1.0) * skin[i]
        })
        .collect();
    drop(low);
    drop(mid);
    let g1: Plane = gain.iter().map(|g| g - 1.0).collect();
    let g1 = blur(&g1, w, h, s1 * 0.8);
    gain.par_iter_mut().zip(g1.par_iter()).for_each(|(g, s)| *g = 1.0 + s);
    drop(g1);
    ctl.set(0.85);

    let mut out = img.clone();
    out.d.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
        for c in 0..3 {
            px[c] = (px[c] * gain[i]).clamp(0.0, 1.0);
        }
    });
    let layer: Plane = (0..n)
        .into_par_iter()
        .map(|i| soft_light_inverse(y[i], (y[i] * gain[i]).clamp(0.0, 1.0)))
        .collect();
    ctl.set(1.0);
    Ok(DbOut { img: out, layer })
}
