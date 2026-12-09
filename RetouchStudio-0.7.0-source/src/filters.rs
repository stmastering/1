//! Separable blurs (box x3 ≈ gaussian for large sigma), masks, connected components.
use rayon::prelude::*;

pub type Plane = Vec<f32>;

pub fn transpose(src: &[f32], w: usize, h: usize) -> Plane {
    let mut dst = vec![0f32; w * h];
    dst.par_chunks_mut(h).enumerate().for_each(|(x, row)| {
        for y in 0..h {
            row[y] = src[y * w + x];
        }
    });
    dst
}

fn box_rows(buf: &mut [f32], w: usize, r: usize) {
    if r == 0 {
        return;
    }
    buf.par_chunks_mut(w).for_each(|row| {
        let src = row.to_vec();
        let n = w as isize;
        let r = r as isize;
        let at = |i: isize| src[i.clamp(0, n - 1) as usize] as f64;
        let mut sum = 0f64;
        for j in -r..=r {
            sum += at(j);
        }
        let inv = 1.0 / (2 * r + 1) as f64;
        for i in 0..n {
            row[i as usize] = (sum * inv) as f32;
            sum += at(i + r + 1) - at(i - r);
        }
    });
}

fn conv_rows(buf: &mut [f32], w: usize, k: &[f32]) {
    let r = (k.len() / 2) as isize;
    buf.par_chunks_mut(w).for_each(|row| {
        let src = row.to_vec();
        let n = w as isize;
        for i in 0..n {
            let mut a = 0f32;
            for (j, kv) in k.iter().enumerate() {
                a += kv * src[(i + j as isize - r).clamp(0, n - 1) as usize];
            }
            row[i as usize] = a;
        }
    });
}

fn pass(buf: &mut [f32], w: usize, sigma: f32) {
    if sigma < 2.5 {
        let r = (sigma * 3.0).ceil().max(1.0) as isize;
        let mut k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
        let s: f32 = k.iter().sum();
        k.iter_mut().for_each(|v| *v /= s);
        conv_rows(buf, w, &k);
    } else {
        let n = 3.0f32;
        let wi = (12.0 * sigma * sigma / n + 1.0).sqrt();
        let mut wl = wi.floor() as i32;
        if wl % 2 == 0 {
            wl -= 1;
        }
        let wu = wl + 2;
        let m = ((12.0 * sigma * sigma - n * (wl * wl) as f32 - 4.0 * n * wl as f32 - 3.0 * n)
            / (-4.0 * wl as f32 - 4.0))
            .round() as i32;
        for i in 0..3 {
            let size = if i < m { wl } else { wu };
            box_rows(buf, w, ((size - 1) / 2).max(0) as usize);
        }
    }
}

pub fn blur(src: &[f32], w: usize, h: usize, sigma: f32) -> Plane {
    if sigma < 0.35 {
        return src.to_vec();
    }
    let mut a = src.to_vec();
    pass(&mut a, w, sigma);
    let mut t = transpose(&a, w, h);
    drop(a);
    pass(&mut t, h, sigma);
    transpose(&t, h, w)
}

/// Exact square box blur of radius r (used for dilation).
pub fn box_blur(src: &[f32], w: usize, h: usize, r: usize) -> Plane {
    let mut a = src.to_vec();
    box_rows(&mut a, w, r);
    let mut t = transpose(&a, w, h);
    box_rows(&mut t, h, r);
    transpose(&t, h, w)
}

pub fn dilate(mask: &[f32], w: usize, h: usize, r: usize) -> Plane {
    box_blur(mask, w, h, r).into_iter().map(|v| if v > 1e-4 { 1.0 } else { 0.0 }).collect()
}

pub fn threshold(src: &[f32], t: f32) -> Plane {
    src.iter().map(|&v| if v > t { 1.0 } else { 0.0 }).collect()
}

pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bilinear upsample of a small plane (gw x gh, grid step `st`) to w x h.
pub fn upsample(grid: &[f32], gw: usize, gh: usize, st: usize, w: usize, h: usize) -> Plane {
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let fy = y as f32 / st as f32;
        let y0 = (fy.floor() as usize).min(gh - 1);
        let y1 = (y0 + 1).min(gh - 1);
        let ty = fy - y0 as f32;
        for x in 0..w {
            let fx = x as f32 / st as f32;
            let x0 = (fx.floor() as usize).min(gw - 1);
            let x1 = (x0 + 1).min(gw - 1);
            let tx = fx - x0 as f32;
            let a = grid[y0 * gw + x0] * (1.0 - tx) + grid[y0 * gw + x1] * tx;
            let b = grid[y1 * gw + x0] * (1.0 - tx) + grid[y1 * gw + x1] * tx;
            row[x] = a * (1.0 - ty) + b * ty;
        }
    });
    out
}


/// Расстояние (в пикселях) от каждого пикселя до ближайшего пикселя с mask == 0.
/// Внутри маски (mask != 0) расстояние равно 0. Двухпроходная аппроксимация 3-4 (chamfer).
/// Нужна для мягкой «кисти»: переход по расстоянию получается точнее, чем размытием маски.
pub fn dist_to_zero(mask: &[f32], w: usize, h: usize) -> Plane {
    const INF: f32 = 1e12;
    let mut d: Plane = mask.iter().map(|&v| if v > 0.5 { 0.0 } else { INF }).collect();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut v = d[i];
            if x > 0 {
                v = v.min(d[i - 1] + 1.0);
            }
            if y > 0 {
                v = v.min(d[i - w] + 1.0);
            }
            if x > 0 && y > 0 {
                v = v.min(d[i - w - 1] + 1.41421356);
            }
            if x + 1 < w && y > 0 {
                v = v.min(d[i - w + 1] + 1.41421356);
            }
            d[i] = v;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            let mut v = d[i];
            if x + 1 < w {
                v = v.min(d[i + 1] + 1.0);
            }
            if y + 1 < h {
                v = v.min(d[i + w] + 1.0);
            }
            if x + 1 < w && y + 1 < h {
                v = v.min(d[i + w + 1] + 1.41421356);
            }
            if x > 0 && y + 1 < h {
                v = v.min(d[i + w - 1] + 1.41421356);
            }
            d[i] = v;
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dist_to_zero_counts_pixels() {
        let (w, h) = (5, 5);
        let mut m = vec![0f32; w * h];
        m[2 * w + 2] = 1.0;
        let d = dist_to_zero(&m, w, h);
        assert_eq!(d[2 * w + 2], 0.0);
        assert_eq!(d[2 * w + 3], 1.0);
        assert_eq!(d[2 * w + 4], 2.0);
        // диагональ считается по шамферу: sqrt(2)*2
        assert!((d[0] - 2.8284).abs() < 0.01, "d[0] = {}", d[0]);
    }

    #[test]
    fn smoothstep_is_monotone() {
        assert_eq!(smoothstep(0.0, 1.0, 0.0), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 1.0), 1.0);
        assert!(smoothstep(0.0, 1.0, 0.5) > 0.4 && smoothstep(0.0, 1.0, 0.5) < 0.6);
    }
}
