//! Геометрический детектор лица: работает без нейросетей, по маске кожи.
//!
//! Задача — найти область лица и пять опорных точек (глаза, нос, уголки рта),
//! чтобы ретушь гарантированно не задевала глаза, брови и губы.
//! Опорные точки дают зоны-исключения (см. face.rs).
use crate::face::{Face, Geometry};
use crate::filters::{blur, Plane};
use crate::img::Img;

/// Найти лицо по маске кожи. None, если лицо не найдено.
pub fn detect(img: &Img, skin: &[f32]) -> Option<Face> {
    let (w, h) = (img.w, img.h);
    let n = w * h;
    let dbg = std::env::var("FACE_DEBUG").is_ok();
    let mask: Vec<bool> = skin.iter().map(|&v| v > 0.5).collect();

    // 1. крупнейшая связная область кожи
    let mut label = vec![0u32; n];
    let mut best = (0usize, 0u32);
    let mut next = 1u32;
    let mut q: Vec<u32> = Vec::new();
    for s in 0..n {
        if !mask[s] || label[s] != 0 {
            continue;
        }
        q.clear();
        q.push(s as u32);
        label[s] = next;
        let mut head = 0;
        while head < q.len() {
            let p = q[head] as usize;
            head += 1;
            let (x, y) = (p % w, p / w);
            let mut push = |nx: usize, ny: usize| {
                let ni = ny * w + nx;
                if mask[ni] && label[ni] == 0 {
                    label[ni] = next;
                    q.push(ni as u32);
                }
            };
            if x + 1 < w {
                push(x + 1, y);
            }
            if x > 0 {
                push(x - 1, y);
            }
            if y + 1 < h {
                push(x, y + 1);
            }
            if y > 0 {
                push(x, y - 1);
            }
        }
        if q.len() > best.0 {
            best = (q.len(), next);
        }
        next += 1;
    }
    if dbg {
        eprintln!("face: крупнейшая область кожи {} px (нужно >= {})", best.0, (w * h) / 200);
    }
    if best.0 < (w * h) / 200 {
        return None;
    }
    let lab = best.1;

    // 2. профиль области по строкам
    let mut xmin = vec![usize::MAX; h];
    let mut xmax = vec![0usize; h];
    let mut top = h;
    let mut bot = 0usize;
    for y in 0..h {
        for x in 0..w {
            if label[y * w + x] == lab {
                if xmin[y] == usize::MAX {
                    xmin[y] = x;
                }
                xmax[y] = x;
                top = top.min(y);
                bot = bot.max(y);
            }
        }
    }
    if top >= bot {
        return None;
    }

    // 3. грубая рамка: самая широкая часть области выше середины (щёки)
    let mut widest = 0f32;
    let mut wrow = 0usize;
    let upper = top + (bot - top) * 3 / 5;
    for y in top..upper.max(top + 1) {
        let wd = row_width(&xmin, &xmax, y);
        if wd > widest {
            widest = wd;
            wrow = y;
        }
    }
    if widest < (w as f32) * 0.05 {
        return None;
    }
    let mut face_top = wrow;
    for y in top..=wrow {
        if row_width(&xmin, &xmax, y) >= widest * 0.5 {
            face_top = y;
            break;
        }
    }
    let rough_w = widest.max(20.0);
    let rough_h = (rough_w * 1.35).max(24.0);
    let cx = (xmin[wrow].min(xmax[wrow]) as f32 + xmax[wrow] as f32) * 0.5;
    if dbg {
        eprintln!("face: top {top} bottom {bot} ширина {widest:.0} (строка {wrow}) -> грубая рамка {rough_w:.0}x{rough_h:.0} центр {cx:.0}");
    }

    // 4. карты «затемнения» (глаза) и «покраснения» (рот)
    let luma = img.luma();
    let rg: Plane = (0..n).map(|i| img.d[3 * i] - img.d[3 * i + 1]).collect();
    let s_blur = (rough_w * 0.05).max(2.0);
    let lbl = blur(&luma, w, h, s_blur);
    let rbl = blur(&rg, w, h, s_blur);
    let dark: Plane = (0..n).map(|i| lbl[i] - luma[i]).collect();
    let red: Plane = (0..n).map(|i| rg[i] - rbl[i]).collect();

    let mouth = find_mouth(&red, &label, lab, w, h, face_top, rough_h, rough_w, cx, dbg);

    // 5. линия глаз: строка с наибольшим суммарным затемнением в полосе над ртом
    let ey0 = ((mouth.1 - rough_h * 0.60).max(face_top as f32)) as usize;
    let ey1 = ((mouth.1 - rough_h * 0.15).max(face_top as f32 + rough_h * 0.12) as f32) as usize;
    let mut best_row = ey0;
    let mut best_score = f32::MIN;
    for yy in ey0.min(h - 1)..=ey1.min(h - 1) {
        let mut s = 0f32;
        let mut c = 0usize;
        for xx in 0..w {
            if label[yy * w + xx] != lab || (xx as f32 - cx).abs() > rough_w * 0.40 {
                continue;
            }
            let i = yy * w + xx;
            if dark[i] > 0.0 {
                s += dark[i];
                c += 1;
            }
        }
        if c > 4 {
            let score = s / (c as f32).sqrt();
            if score > best_score {
                best_score = score;
                best_row = yy;
            }
        }
    }

    // 6. глаза: ищем компактные тёмные пятна (широкие полосы — это брови)
    let mut left: Vec<(f32, f32, f32)> = Vec::new();
    let mut right: Vec<(f32, f32, f32)> = Vec::new();
    // окно шире: глаза лежат ниже бровей
    let ry0 = best_row.saturating_sub(6);
    let ry1 = (best_row + (rough_h * 0.18) as usize).min(h - 1);
    let mut dmax = 0f32;
    for yy in ry0..=ry1 {
        for xx in 0..w {
            if label[yy * w + xx] != lab {
                continue;
            }
            dmax = dmax.max(dark[yy * w + xx]);
        }
    }
    let dthr = dmax * 0.45;
    let max_run = (rough_w * 0.22) as usize;
    for yy in ry0..=ry1 {
        let mut xx = 0usize;
        while xx < w {
            if label[yy * w + xx] != lab || dark[yy * w + xx] < dthr {
                xx += 1;
                continue;
            }
            let start = xx;
            let mut sum = 0f32;
            while xx < w && label[yy * w + xx] == lab && dark[yy * w + xx] >= dthr {
                sum += dark[yy * w + xx];
                xx += 1;
            }
            let len = xx - start;
            if len < 2 || len > max_run {
                continue; // широкая полоса — бровь, а не глаз
            }
            let cxp = (start + xx) as f32 * 0.5;
            let v = sum / len as f32;
            let e = (v, cxp, yy as f32);
            if cxp < cx {
                left.push(e);
            } else {
                right.push(e);
            }
        }
    }
    left.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    right.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    left.truncate(16);
    right.truncate(16);

    let want = rough_w * 0.42;
    let mut best_pair: Option<(f32, (f32, f32), (f32, f32))> = None;
    for l in &left {
        for r in &right {
            let dist = r.1 - l.1;
            if (dist - want).abs() > rough_w * 0.25 {
                continue;
            }
            if (r.2 - l.2).abs() > rough_h * 0.12 {
                continue; // глаза примерно на одной высоте
            }
            let mid = (l.1 + r.1) * 0.5;
            if (mid - cx).abs() > rough_w * 0.12 {
                continue; // пара симметрична относительно оси лица
            }
            let score = l.0 + r.0;
            if best_pair.as_ref().map_or(true, |(b, _, _)| score > *b) {
                best_pair = Some((score, (l.1, l.2), (r.1, r.2)));
            }
        }
    }
    let (eye_l, eye_r) = match best_pair {
        Some((_, l, r)) => (l, r),
        None => {
            let ey = best_row as f32;
            ((cx - rough_w * 0.21, ey), (cx + rough_w * 0.21, ey))
        }
    };
    if dbg {
        eprintln!("face: линия глаз {best_row}, глаза {eye_l:?} {eye_r:?} (расстояние {:.0}, ждём {:.0})", (eye_r.0 - eye_l.0).abs(), want);
    }

    // 7. уточняем размер лица по расстоянию между глазами
    let eye_dist = (eye_r.0 - eye_l.0).abs();
    if eye_dist < rough_w * 0.15 {
        if dbg {
            eprintln!("face: расстояние между глазами неправдоподобно, лицо отброшено");
        }
        return None;
    }
    let face_w = (eye_dist / 0.45).max(20.0);
    let face_h = (face_w * 1.35).max(24.0);
    let face_top2 = ((eye_l.1 + eye_r.1) * 0.5 - face_h * 0.40).max(0.0);

    // 8. рот переищем в уточнённых границах
    let mouth = find_mouth(&red, &label, lab, w, h, face_top2 as usize, face_h, face_w, cx, false);
    let eye_mid_y = (eye_l.1 + eye_r.1) * 0.5;
    let nose = ((eye_l.0 + eye_r.0) * 0.5, eye_mid_y + (mouth.1 - eye_mid_y) * 0.55);
    let mouth_w = (face_w * 0.36).max(10.0);
    let lm = [
        [eye_r.0, eye_r.1],
        [eye_l.0, eye_l.1],
        [nose.0, nose.1],
        [mouth.0 + mouth_w * 0.5, mouth.1],
        [mouth.0 - mouth_w * 0.5, mouth.1],
    ];
    let face = Face::from_landmarks(lm, 0.5, w);
    let g = Geometry::of(&face);
    // лицо должно быть правдоподобным по размеру и пропорциям
    let ratio = face_w / face_h;
    if !(0.45..=1.05).contains(&ratio) || face_w > w as f32 * 0.95 || face_h > h as f32 * 1.1 {
        if dbg {
            eprintln!("face: неправдоподобные размеры {:.0}x{:.0} (соотношение {:.2}), лицо отброшено", face_w, face_h, ratio);
        }
        return None;
    }
    if g.eye_to_mouth < face_w * 0.12 || g.eye_dist < face_w * 0.15 {
        if dbg {
            eprintln!("face: точки неправдоподобны, лицо отброшено");
        }
        return None;
    }
    Some(face)
}

/// Самый «красный» участок в нижней части лица — это рот.
fn find_mouth(
    red: &[f32],
    label: &[u32],
    lab: u32,
    w: usize,
    h: usize,
    face_top: usize,
    face_h: f32,
    face_w: f32,
    cx: f32,
    dbg: bool,
) -> (f32, f32) {
    let mo0 = (face_top as f32 + face_h * 0.55) as usize;
    let mo1 = ((face_top as f32 + face_h * 0.98) as usize).min(h - 1);
    let mut mouth = (cx, face_top as f32 + face_h * 0.80);
    let mut bv = f32::MIN;
    for yy in mo0.min(h - 1)..=mo1 {
        for xx in 0..w {
            if label[yy * w + xx] != lab {
                continue;
            }
            if (xx as f32 - cx).abs() > face_w * 0.42 {
                continue;
            }
            let i = yy * w + xx;
            if red[i] > bv {
                bv = red[i];
                mouth = (xx as f32, yy as f32);
            }
        }
    }
    if dbg {
        eprintln!("face: рот в ({:.0},{:.0})", mouth.0, mouth.1);
    }
    mouth
}

fn row_width(xmin: &[usize], xmax: &[usize], y: usize) -> f32 {
    if xmin[y] == usize::MAX {
        return 0.0;
    }
    (xmax[y] as f32 - xmin[y] as f32).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_face_in_empty_image() {
        let img = Img { w: 40, h: 40, d: vec![0.2; 40 * 40 * 3] };
        let skin = vec![0.0; 40 * 40];
        assert!(detect(&img, &skin).is_none());
    }
}
