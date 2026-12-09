//! Auto Heal: detect spots, estimate unblemished skin tone from a local
//! annulus, retain fine texture, and feather the correction beyond the core.
use crate::filters::*;
use crate::img::Img;
use crate::{Cancelled, Ctl};
use rayon::prelude::*;

pub struct HealResult {
    pub img: Img,
    pub count: usize,
}

struct Comp {
    px: Vec<u32>,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

/// Override for diagnostics; by default do not redetect on already healed skin.
fn pass_count() -> usize {
    std::env::var("HEAL_PASSES").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 4)
}

/// Проверка «эталона кожи»: маска реальной кожи (1.0 — подходит).
/// Если маски нет (лицо не найдено), берётся обычная маска кожи.
fn base_mask<'a>(clean: &'a [f32], skin: &'a [f32]) -> &'a [f32] {
    if clean.is_empty() {
        skin
    } else {
        clean
    }
}

/// Пятно — это отклонение тона: оно темнее или краснее кожи вокруг.
/// Блик, засветка и светлый волос дефектом не являются, их ретушь не трогает.
fn contrast_ok(
    y: &[f32],
    rg: &[f32],
    score: &[f32],
    t_hi: f32,
    core: &[u32],
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    ring: i32,
    base: &[f32],
    w: usize,
    h: usize,
) -> bool {
    if core.is_empty() {
        return true;
    }
    // тон измеряем по сильной части дефекта (score выше порога), иначе
    // в среднее попадает окружающая кожа и контраст теряется
    let strong: Vec<u32> = core.iter().copied().filter(|&p| score[p as usize] > t_hi).collect();
    let core: &[u32] = if strong.len() >= 3 { &strong } else { core };
    let mut sy = 0f64;
    let mut sr = 0f64;
    for &p in core {
        let i = p as usize;
        sy += y[i] as f64;
        sr += rg[i] as f64;
    }
    let n = core.len() as f64;
    let (cy, cr) = (sy / n, sr / n);
    let (mut ry, mut rr, mut m) = (0f64, 0f64, 0f64);
    let ya = (y0 - ring).max(0) as usize;
    let yb = (y1 + ring).min(h as i32 - 1) as usize;
    let xa = (x0 - ring).max(0) as usize;
    let xb = (x1 + ring).min(w as i32 - 1) as usize;
    for yy in ya..=yb {
        for xx in xa..=xb {
            if xx as i32 >= x0 && xx as i32 <= x1 && yy as i32 >= y0 && yy as i32 <= y1 {
                continue;
            }
            let i = yy * w + xx;
            if base[i] < 0.5 {
                continue;
            }
            ry += y[i] as f64;
            rr += rg[i] as f64;
            m += 1.0;
        }
    }
    if m < 16.0 {
        return true; // контекста мало — не судим
    }
    let (ry, rr) = (ry / m, rr / m);
    cy < ry || cr > rr
}

pub fn heal(
    img: &Img,
    skin: &[f32],
    raw: &[f32],
    clean: &[f32],
    scale: f32,
    strength: f32,
    extra: &[crate::glow::Hit],
    ctl: &Ctl,
) -> Result<HealResult, Cancelled> {
    let passes = pass_count();
    let mut cur = img.clone();
    let mut count = 0usize;
    for p in 0..passes {
        let sub = ctl.scoped(p as f32 / passes as f32, 1.0 / passes as f32);
        let r = heal_pass(&cur, skin, raw, clean, scale, strength, extra, &sub)?;
        count += r.count;
        cur = r.img;
    }
    Ok(HealResult { img: cur, count })
}

fn heal_pass(
    img: &Img,
    skin: &[f32],
    raw: &[f32],
    clean: &[f32],
    scale: f32,
    strength: f32,
    extra: &[crate::glow::Hit],
    ctl: &Ctl,
) -> Result<HealResult, Cancelled> {
    let (w, h) = (img.w, img.h);
    let n = w * h;
    let envf = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
    if strength <= 0.001 {
        return Ok(HealResult { img: img.clone(), count: 0 });
    }
    let base = base_mask(clean, skin);
    let y = img.luma();

    // ---- detection: learned linear multi-scale scorer (lesion_model.rs: calibrated on paired retouch edits)
    use crate::lesion_model as lm;
    let kk = (scale / 1713.0).max(0.01);
    let chans3 = [img.plane(0), img.plane(1), img.plane(2)];
    let mut f = vec![lm::BIAS; n];
    let mut wi = 0usize;
    for (si, &s0) in lm::SIG.iter().enumerate() {
        ctl.check()?;
        ctl.scoped(0.0, 0.3).set(si as f32 / 3.0);
        let sa = (s0 * kk).max(0.8);
        let sb = (3.0 * s0 * kk).max(2.4);
        for c in 0..3 {
            let a = blur(&chans3[c], w, h, sa);
            let b = blur(&chans3[c], w, h, sb);
            let (wl, wp, wn) = (lm::W[wi], lm::W[11 + wi], lm::W[20 + wi]);
            wi += 1;
            f.par_iter_mut().zip(a.par_iter().zip(b.par_iter())).for_each(|(o, (a, b))| {
                let d = a - b;
                *o += wl * d + wp * d.max(0.0) + wn * (-d).max(0.0);
            });
        }
    }
    let rg: Plane = (0..n).map(|i| chans3[0][i] - chans3[1][i]).collect();
    {
        let sc = (15.0 * kk).max(4.0);
        let yl = blur(&y, w, h, sc);
        let rgl = blur(&rg, w, h, sc);
        let (w1, w2) = (lm::W[9], lm::W[10]);
        f.par_iter_mut().enumerate().for_each(|(i, o)| *o += w1 * yl[i] + w2 * rgl[i]);
    }
    drop(chans3);
    // dark structures (iris, lashes, brows, nostrils, lip line, hair): much darker than the local skin level.
    // They and their surroundings are protected - lesions are never that dark relative to skin.
    let ratio = envf("HEAL_DARK_RATIO", 0.5);
    let dr = envf("HEAL_DARK_R", 0.02);
    let yb = blur(&y, w, h, (0.03 * scale).max(4.0));
    let strong: Plane = (0..n).into_par_iter().map(|i| if y[i] < ratio * yb[i] && skin[i] > 0.2 { 1.0 } else { 0.0 }).collect();
    drop(yb);
    let guard = dilate(&strong, w, h, ((dr * scale) as usize).max(2));
    drop(strong);
    ctl.scoped(0.0, 0.5).set(0.7);

    if let Ok(path) = std::env::var("HEAL_F_FILE") {
        let mut b = Vec::with_capacity(n * 4);
        for v in &f {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let _ = std::fs::write(&path, b);
        let b3: Vec<u8> = skin.iter().map(|&v| (v * 255.0) as u8).collect();
        let _ = std::fs::write(format!("{path}.skin"), b3);
    }
    // Меняем порог детекции мягче, чем силу самой коррекции.
    let t_hi = envf("HEAL_TAU_HI", 2.35 - 1.4 * (strength - 0.5));
    let t_lo = (t_hi - envf("HEAL_DLO", 1.5)).max(envf("HEAL_LOFLOOR", 1.0));

    // ---- дополнительный источник кандидатов (внешний детектор, если включён).
    // Рамка поднимает оценку только в своём ядре, поэтому дальше проходят те же
    // проверки, что и для основного детектора: размер, форма, контраст с
    // окружающей кожей, защита тёмных структур. Файл .f при этом не меняется:
    // в нём остаётся чистый вклад модели, поэтому калибровка не сбивается.
    for hit in extra {
        let (cj, ci) = (hit.cx as i32, hit.cy as i32);
        if ci < 0 || cj < 0 || ci >= h as i32 || cj >= w as i32 {
            continue;
        }
        let idx = ci as usize * w + cj as usize;
        if skin[idx] <= 0.5 {
            continue; // рамка не на коже — не ретушируем
        }
        let rx = (hit.w * 0.35).max(1.0) as i32;
        let ry = (hit.h * 0.35).max(1.0) as i32;
        for yy in (ci - ry).max(0)..(ci + ry).min(h as i32 - 1) {
            for xx in (cj - rx).max(0)..(cj + rx).min(w as i32 - 1) {
                let i = yy as usize * w + xx as usize;
                if skin[i] <= 0.35 {
                    continue;
                }
                if f[i] <= t_hi {
                    f[i] = t_hi + 0.3;
                }
            }
        }
    }

    // integral image of the raw colour mask: used to reject "defects" near eyes, hair, edges
    let iw = w + 1;
    let mut integ = vec![0f64; iw * (h + 1)];
    for yy in 0..h {
        let mut row = 0f64;
        for xx in 0..w {
            row += raw[yy * w + xx] as f64;
            integ[(yy + 1) * iw + xx + 1] = integ[yy * iw + xx + 1] + row;
        }
    }
    let rect = |x0: i32, y0: i32, x1: i32, y1: i32| -> (f64, f64) {
        let (x0, y0) = (x0.max(0) as usize, y0.max(0) as usize);
        let (x1, y1) = ((x1 + 1).min(w as i32) as usize, (y1 + 1).min(h as i32) as usize);
        let s = integ[y1 * iw + x1] - integ[y0 * iw + x1] - integ[y1 * iw + x0] + integ[y0 * iw + x0];
        (s, ((x1 - x0) * (y1 - y0)) as f64)
    };
    let amax = (std::f32::consts::PI * (0.035 * scale).powi(2)) as usize;
    let dmax = (0.09 * scale) as i32;
    let cap = (amax as f32 * 1.6) as usize;
    let mut visited = vec![false; n];
    let mut comps: Vec<Comp> = Vec::new();
    let mut dbg: Option<String> = std::env::var("HEAL_DEBUG_FILE").ok().map(|_| String::new());
    let mut q: Vec<u32> = Vec::new();
    for s in 0..n {
        if visited[s] || f[s] <= t_hi || skin[s] <= 0.5 {
            continue;
        }
        q.clear();
        q.push(s as u32);
        visited[s] = true;
        let mut head = 0;
        let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        let mut aborted = false;
        while head < q.len() {
            let p = q[head] as usize;
            head += 1;
            let (px, py) = ((p % w) as i32, (p / w) as i32);
            x0 = x0.min(px);
            x1 = x1.max(px);
            y0 = y0.min(py);
            y1 = y1.max(py);
            if q.len() > cap {
                aborted = true;
                break;
            }
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = (px + dx, py + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let ni = ny as usize * w + nx as usize;
                if !visited[ni] && f[ni] > t_lo && skin[ni] > 0.35 {
                    visited[ni] = true;
                    q.push(ni as u32);
                }
            }
        }
        if aborted {
            if let Some(l) = dbg.as_mut() {
                let (mut sx, mut sy) = (0f64, 0f64);
                for &p in &q {
                    sx += (p as usize % w) as f64;
                    sy += (p as usize / w) as f64;
                }
                l.push_str(&format!("{} {} {} aborted\n", sx / q.len() as f64, sy / q.len() as f64, q.len()));
            }
            continue;
        }
        let area = q.len();
        let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
        let fill = area as f32 / (bw * bh) as f32;
        let aspect = bw.max(bh) as f32 / bw.min(bh) as f32;
        let ring = ((bw.max(bh) as f32 * 1.5) as i32).max(6);
        let touches_guard = q.iter().any(|&p| guard[p as usize] > 0.5);
        let mean_f = q.iter().map(|&p| f[p as usize]).sum::<f32>() / area as f32;
        let (sw, aw) = rect(x0 - ring, y0 - ring, x1 + ring, y1 + ring);
        let (sb, ab) = rect(x0, y0, x1, y1);
        let around = (sw - sb) / (aw - ab).max(1.0);
        // тон дефекта относительно кожи вокруг: темнее или краснее
        let contrast = if envf("HEAL_CONTRAST", 1.0) > 0.5 {
            contrast_ok(&y, &rg, &f, t_hi, &q, x0, y0, x1, y1, ring, base, w, h)
        } else {
            true
        };
        let reason = if area < 3 {
            "small"
        } else if area > amax {
            "big"
        } else if fill < 0.3 {
            "fill"
        } else if aspect > 4.0 {
            "aspect"
        } else if bw.max(bh) > dmax {
            "dmax"
        } else if around < 0.8 {
            "around"
        } else if !contrast {
            "contrast"
        } else if touches_guard && !(area <= 400 && mean_f >= t_hi + 1.5 && around >= 0.95) {
            "guard"
        } else {
            "ok"
        };
        if let Some(l) = dbg.as_mut() {
            let (mut sx, mut sy) = (0f64, 0f64);
            for &p in &q {
                sx += (p as usize % w) as f64;
                sy += (p as usize / w) as f64;
            }
            l.push_str(&format!("{} {} {} {}\n", sx / area as f64, sy / area as f64, area, reason));
        }
        if reason == "ok" {
            comps.push(Comp { px: q.clone(), x0, y0, x1, y1 });
        }
    }
    if let (Some(l), Ok(path)) = (&dbg, std::env::var("HEAL_DEBUG_FILE")) {
        let _ = std::fs::write(path, l);
    }
    drop(visited);
    drop(f);
    if let Ok(path) = std::env::var("HEAL_DUMP") {
        let mut t = String::new();
        for c in &comps {
            let (mut sx, mut sy) = (0f64, 0f64);
            for &p in &c.px {
                sx += (p as usize % w) as f64;
                sy += (p as usize / w) as f64;
            }
            let a = c.px.len() as f64;
            t.push_str(&format!("{} {} {}\n", sx / a, sy / a, c.px.len()));
        }
        // Дописываем для диагностических прогонов с несколькими проходами.
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            use std::io::Write;
            let _ = f.write_all(t.as_bytes());
        }
    }
    let count = comps.len();
    if count == 0 {
        return Ok(HealResult { img: img.clone(), count: 0 });
    }

    // Work in small patches; no full-frame dilation for every candidate.
    let tone: Vec<Plane> = (0..3).map(|ch| blur(&img.plane(ch), w, h, (scale * 0.0015).clamp(1.0, 2.0))).collect();
    let mut exclude = vec![0.0; n];
    for c in &comps {
        for &p in &c.px { exclude[p as usize] = 1.0; }
    }
    let near_spot = dist_to_zero(&exclude, w, h);
    let mut out = img.clone();
    let mut best = vec![0.0; n];
    let mut repaired = 0;
    // The old blend was already at maximum at 50%. Increase progressively.
    let opacity = 1.0 - (1.0 - strength.clamp(0.0, 1.0)).powf(2.8);
    for (ci, c) in comps.iter().enumerate() {
        ctl.check()?;
        ctl.scoped(0.5, 0.5).set(ci as f32 / count as f32);
        let diameter = (c.x1 - c.x0 + 1).max(c.y1 - c.y0 + 1) as f32;
        let feather = (diameter * 0.34 + 3.0).clamp(4.0, 25.0);
        let radius = (diameter * 0.85 + 9.0).clamp(12.0, 82.0);
        let gap = (diameter * 0.20 + 2.0).clamp(3.0, 15.0);
        let (cx, cy) = ((c.x0 + c.x1) as f32 * 0.5, (c.y0 + c.y1) as f32 * 0.5);
        let pad = (radius * 1.35).ceil() as i32;
        let (x0, y0) = ((cx as i32 - pad).max(0), (cy as i32 - pad).max(0));
        let (x1, y1) = ((cx as i32 + pad).min(w as i32 - 1), (cy as i32 + pad).min(h as i32 - 1));
        let mut samples = Vec::new();
        for py in (y0..=y1).step_by(2) {
            for px in (x0..=x1).step_by(2) {
                let i = py as usize * w + px as usize;
                if base[i] < 0.8 || guard[i] > 0.5 || near_spot[i] < gap { continue; }
                let x = (px as f32 - cx) / radius;
                let y = (py as f32 - cy) / radius;
                let d2 = x*x + y*y;
                if d2 > 1.7 || d2 < 0.10 { continue; }
                let rgb = [tone[0][i], tone[1][i], tone[2][i]];
                samples.push(([1.0, x, y], rgb, 1.0 / (0.18 + d2)));
            }
        }
        let Some(fit) = fit_tone(&samples, None).and_then(|fit| fit_tone(&samples, Some(fit))) else { continue; };
        let pad = (gap + feather).ceil() as i32;
        let x0 = (c.x0 - pad).max(0) as usize;
        let y0 = (c.y0 - pad).max(0) as usize;
        let x1 = (c.x1 + pad).min(w as i32 - 1) as usize;
        let y1 = (c.y1 + pad).min(h as i32 - 1) as usize;
        let (tw, th) = (x1 - x0 + 1, y1 - y0 + 1);
        let mut core = vec![0.0; tw * th];
        for &i in &c.px {
            let i = i as usize;
            core[(i / w - y0) * tw + i % w - x0] = 1.0;
        }
        let dist = dist_to_zero(&core, tw, th);
        for (k, &d) in dist.iter().enumerate() {
            let (px, py) = (x0 + k % tw, y0 + k / tw);
            let i = py * w + px;
            let alpha = (1.0 - smoothstep(0.35 * gap, gap + feather, d))
                * smoothstep(0.10, 0.75, skin[i]) * opacity;
            if alpha <= best[i] || guard[i] > 0.5 { continue; }
            // Correct only the difference from the local lighting plane. Limit
            // corrections at the fringe and keep the original fine-scale texture.
            let x = (px as f32 - cx) / radius;
            let y = (py as f32 - cy) / radius;
            let mut delta = [0.0; 3];
            for ch in 0..3 {
                let t = fit[ch][0] + fit[ch][1] * x + fit[ch][2] * y;
                delta[ch] = t - tone[ch][i];
            }
            let l = 0.299 * delta[0] + 0.587 * delta[1] + 0.114 * delta[2];
            let amount = delta.iter().fold(0.0f32, |v, d| v.max(d.abs()));
            let limit = if amount > 0.20 { 0.20 / amount } else { 1.0 };
            for ch in 0..3 {
                let original = img.d[3*i + ch];
                let texture = (original - tone[ch][i]).abs();
                let retain = 1.0 - 0.72 * smoothstep(0.013, 0.065, texture);
                // Do not turn the surrounding skin into a colour-matched disc:
                // use the low-frequency correction and keep pore contrast.
                let rgb = l + (delta[ch] - l) * 0.90;
                out.d[3*i + ch] = (original + alpha * (rgb * limit - (1.0 - retain) * (original - tone[ch][i]))).clamp(0.0, 1.0);
            }
            best[i] = alpha;
        }
        repaired += 1;
    }
    ctl.set(1.0);
    Ok(HealResult { img: out, count: repaired })
}

// Weighted plane fit with an optional robust second iteration. The first-order
// term keeps the light/shadow slope going through the repair instead of
// replacing it with the average colour of a ring.
fn fit_tone(samples: &[([f32; 3], [f32; 3], f32)], prior: Option<[[f32; 3]; 3]>) -> Option<[[f32; 3]; 3]> {
    if samples.len() < 16 { return None; }
    let mut a = [[0.0f64; 6]; 3];
    for &(p, rgb, mut weight) in samples {
        if let Some(fit) = prior {
            let mut err = 0.0f32;
            for ch in 0..3 {
                let pred = fit[ch][0] + fit[ch][1] * p[1] + fit[ch][2] * p[2];
                err = err.max((pred - rgb[ch]).abs());
            }
            weight *= 1.0 / (1.0 + (err / 0.035).powi(2));
        }
        let weight = weight as f64;
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] += weight * p[r] as f64 * p[c] as f64;
                a[r][c+3] += weight * p[r] as f64 * rgb[c] as f64;
            }
        }
    }
    // Do not extrapolate colour on a one-sided strip of valid skin.
    let mass = a[0][0];
    if mass < 4.0 { return None; }
    for r in 1..3 {
        if a[r][0].abs() > 0.64 * mass { return None; }
        a[r][r] += mass * 0.003;
    }
    for i in 0..3 {
        let peak = (i..3).max_by(|&r,&s| a[r][i].abs().total_cmp(&a[s][i].abs()))?;
        a.swap(i,peak);
        let d = a[i][i];
        if d.abs() < 0.035 * mass { return None; }
        for c in i..6 { a[i][c] /= d; }
        for r in 0..3 {
            if r == i { continue; }
            let scale = a[r][i];
            for c in i..6 { a[r][c] -= scale * a[i][c]; }
        }
    }
    Some(std::array::from_fn(|ch| std::array::from_fn(|j| a[j][3+ch] as f32)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tone_keeps_lighting_gradient() {
        let samples: Vec<_> = (-5..=5).flat_map(|i| (-5..=5).map(move |j| {
            let (x,y) = (i as f32 * 0.2, j as f32 * 0.2);
            ([1.0,x,y], [0.55+0.12*x-0.09*y,0.43+0.1*x,0.4+0.03*y], 1.0)
        })).collect();
        let fit = fit_tone(&samples,None).unwrap();
        for (a,b) in fit[0].into_iter().zip([0.55,0.12,-0.09]) { assert!((a-b).abs() < 0.001); }
    }
}
