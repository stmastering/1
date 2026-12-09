//! Лицо: детекция и геометрия по 5 точкам (YuNet).
//! Геометрия нужна, чтобы ретушь гарантированно не задевала глаза, брови и губы:
//! лицо вписывается в эллипс, а зоны глаз/бровей/рта из него вырезаются.
use crate::filters::Plane;
use rayon::prelude::*;

pub const LM_EYE_R: usize = 0;
pub const LM_EYE_L: usize = 1;
pub const LM_NOSE: usize = 2;
pub const LM_MOUTH_R: usize = 3;
pub const LM_MOUTH_L: usize = 4;

// геометрия лица в долях от расстояния между глазами (как в Python-проекте)
const FACE_SIDE: f32 = 1.25;
const FACE_CENTRE: f32 = 0.40;
const EYE_RADIUS: f32 = 0.30;
const BROW_OFFSET: f32 = 0.35;
const BROW_AXIS_X: f32 = 0.32;
const BROW_AXIS_Y: f32 = 0.15;
const MOUTH_AXIS_X: f32 = 0.52;
const MOUTH_AXIS_Y: f32 = 0.24;
const EDGE_MARGIN: f32 = 0.05;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Face {
    /// центр лица в долях ширины кадра (для стилизации объёма)
    pub cx: f32,
    pub cy: f32,
    pub fw: f32,
    pub fh: f32,
    pub angle: f32,
    /// 5 точек в пикселях: правый глаз, левый глаз, нос, правый угол рта, левый угол рта
    pub landmarks: [[f32; 2]; 5],
    pub score: f32,
}

impl Face {
    pub fn empty() -> Face {
        Face { cx: 0.5, cy: 0.4, fw: 0.3, fh: 0.4, angle: 0.0, landmarks: [[0.0; 2]; 5], score: 0.0 }
    }

    /// Есть ли достоверные точки (без них зоны исключения строить нельзя).
    pub fn has_landmarks(&self) -> bool {
        self.score > 0.0 && self.landmarks[LM_NOSE][1] > 0.0
    }

    /// Собрать лицо из точек: центр, ширина и высота в долях кадра.
    pub fn from_landmarks(lm: [[f32; 2]; 5], score: f32, w: usize) -> Face {
        let g = Geometry::of_points(&lm);
        let fw = (g.eye_dist * 2.2).max(8.0);
        let fh = (g.eye_to_mouth * 2.1).max(12.0);
        let cx = g.eye_mid.0 + g.axis.0 * fh * 0.18;
        let cy = g.eye_mid.1 + g.axis.1 * fh * 0.18;
        Face {
            cx: cx / w as f32,
            cy: cy / w as f32,
            fw: fw / w as f32,
            fh: fh / w as f32,
            angle: g.angle_deg(),
            landmarks: lm,
            score,
        }
    }
}

/// Измерения, посчитанные по точкам лица.
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub eye_mid: (f32, f32),
    pub mouth_mid: (f32, f32),
    pub eye_dist: f32,
    pub mouth_width: f32,
    /// единичный вектор от глаз ко рту
    pub axis: (f32, f32),
    /// единичный вектор поперёк оси лица
    pub side: (f32, f32),
    pub eye_to_mouth: f32,
}

impl Geometry {
    pub fn of_points(lm: &[[f32; 2]; 5]) -> Geometry {
        let eye_mid = ((lm[LM_EYE_R][0] + lm[LM_EYE_L][0]) * 0.5, (lm[LM_EYE_R][1] + lm[LM_EYE_L][1]) * 0.5);
        let mouth_mid = ((lm[LM_MOUTH_R][0] + lm[LM_MOUTH_L][0]) * 0.5, (lm[LM_MOUTH_R][1] + lm[LM_MOUTH_L][1]) * 0.5);
        let eye_dist = dist(lm[LM_EYE_R], lm[LM_EYE_L]).max(1.0);
        let mouth_width = dist(lm[LM_MOUTH_R], lm[LM_MOUTH_L]).max(1.0);
        let (dx, dy) = (mouth_mid.0 - eye_mid.0, mouth_mid.1 - eye_mid.1);
        let len = (dx * dx + dy * dy).sqrt();
        let (axis, l) = if len < 1e-3 { ((0.0, 1.0), eye_dist) } else { ((dx / len, dy / len), len) };
        Geometry { eye_mid, mouth_mid, eye_dist, mouth_width, axis, side: (-axis.1, axis.0), eye_to_mouth: l }
    }

    pub fn of(face: &Face) -> Geometry {
        Geometry::of_points(&face.landmarks)
    }

    pub fn angle_deg(&self) -> f32 {
        self.axis.1.atan2(self.axis.0).to_degrees()
    }
}

fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Залить эллипс в маску. Угол в градусах; ax — полуось вдоль угла, ay — поперёк.
pub fn ellipse(mask: &mut Plane, w: usize, h: usize, c: (f32, f32), ax: f32, ay: f32, angle: f32) {
    if ax <= 0.0 || ay <= 0.0 {
        return;
    }
    let (sn, cs) = angle.to_radians().sin_cos();
    let rad = ax.max(ay) + 2.0;
    let x0 = ((c.0 - rad).max(0.0) as usize).min(w.saturating_sub(1));
    let x1 = (((c.0 + rad) as usize) + 1).min(w);
    let y0 = ((c.1 - rad).max(0.0) as usize).min(h.saturating_sub(1));
    let y1 = (((c.1 + rad) as usize) + 1).min(h);
    for y in y0..y1 {
        for x in x0..x1 {
            let px = x as f32 + 0.5 - c.0;
            let py = y as f32 + 0.5 - c.1;
            let u = px * cs + py * sn;
            let v = -px * sn + py * cs;
            if (u / ax).powi(2) + (v / ay).powi(2) <= 1.0 {
                mask[y * w + x] = 1.0;
            }
        }
    }
}

/// Зоны, которые ретушь трогать не должна: глаза, брови, рот.
pub fn exclusion_mask(w: usize, h: usize, face: &Face) -> Plane {
    let mut m = vec![0f32; w * h];
    if !face.has_landmarks() {
        return m;
    }
    let g = Geometry::of(face);
    let ang = g.angle_deg();
    for &eye in &[face.landmarks[LM_EYE_R], face.landmarks[LM_EYE_L]] {
        // зона глаза делается с запасом по вертикали: тёмная бровь и сам глаз
        // рядом, и точка может прийтись на любой из них
        let ry = (g.eye_dist * EYE_RADIUS).max(g.eye_to_mouth * 0.16);
        ellipse(&mut m, w, h, (eye[0], eye[1]), g.eye_dist * EYE_RADIUS, ry, 0.0);
        let brow = (eye[0] - g.axis.0 * g.eye_dist * BROW_OFFSET, eye[1] - g.axis.1 * g.eye_dist * BROW_OFFSET);
        ellipse(&mut m, w, h, brow, g.eye_dist * BROW_AXIS_Y, g.eye_dist * BROW_AXIS_X, ang);
    }
    ellipse(&mut m, w, h, g.mouth_mid, g.eye_dist * MOUTH_AXIS_Y, g.mouth_width * MOUTH_AXIS_X, ang);
    m
}

/// Область лица: эллипс по точкам, из него вырезаны глаза, брови и рот.
pub fn face_region_mask(w: usize, h: usize, face: &Face) -> Plane {
    let mut m = vec![0f32; w * h];
    if !face.has_landmarks() {
        return m;
    }
    let g = Geometry::of(face);
    let ang = g.angle_deg();
    let centre = (g.eye_mid.0 + g.axis.0 * g.eye_to_mouth * FACE_CENTRE, g.eye_mid.1 + g.axis.1 * g.eye_to_mouth * FACE_CENTRE);
    let semi_major = (g.eye_to_mouth * 1.35).max(g.eye_dist);
    let semi_minor = (g.eye_dist * FACE_SIDE).max(g.eye_to_mouth * 0.85);
    ellipse(&mut m, w, h, centre, semi_major, semi_minor, ang);
    // отступ от края эллипса, чтобы не зацепить волосы и фон
    let margin = ((g.eye_dist * EDGE_MARGIN).round() as i32).max(2);
    let mut eroded = erode(&m, w, h, margin);
    let excl = exclusion_mask(w, h, face);
    eroded.par_iter_mut().zip(excl.par_iter()).for_each(|(o, e)| *o *= 1.0 - e);
    eroded
}

/// Эрозия квадратной маски, радиус в пикселях.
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

/// Старый эвристический поиск лица по маске кожи — запасной вариант,
/// если нейросетевой детектор не сработал. Без точек, поэтому зоны исключения не строит.
pub fn detect(skin: &[f32], w: usize, h: usize) -> Face {
    let mask: Vec<bool> = skin.iter().map(|&v| v > 0.5).collect();
    let mut label = vec![0u32; w * h];
    let mut best = (0usize, 0u32);
    let mut next = 1u32;
    let mut q: Vec<u32> = Vec::new();
    for s in 0..w * h {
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
    let wf = w as f32;
    if best.0 == 0 {
        return Face::empty();
    }
    let lab = best.1;
    let mut xmin = vec![usize::MAX; h];
    let mut xmax = vec![0usize; h];
    let (mut top, mut bot) = (h, 0);
    for y in 0..h {
        for x in 0..w {
            if label[y * w + x] == lab {
                xmin[y] = xmin[y].min(x);
                xmax[y] = xmax[y].max(x);
                top = top.min(y);
                bot = bot.max(y);
            }
        }
    }
    let hh = (bot - top + 1) as f32;
    let lim = top + (0.5 * hh) as usize;
    let mut fw_px = 0f32;
    for y in top..=lim.min(h - 1) {
        if xmin[y] != usize::MAX {
            fw_px = fw_px.max((xmax[y] - xmin[y]) as f32);
        }
    }
    let fh_px = (1.45 * fw_px).min(hh);
    let (y_a, y_b) = (top + (0.2 * fh_px) as usize, (top + (0.8 * fh_px) as usize).min(h - 1));
    let (mut sum, mut cnt) = (0f32, 0f32);
    for y in y_a..=y_b {
        if xmin[y] != usize::MAX {
            sum += 0.5 * (xmin[y] + xmax[y]) as f32;
            cnt += 1.0;
        }
    }
    let cx = if cnt > 0.0 { sum / cnt } else { w as f32 / 2.0 };
    let cy = top as f32 + fh_px / 2.0;
    Face { cx: cx / wf, cy: cy / wf, fw: fw_px / wf, fh: fh_px / wf, angle: 0.0, landmarks: [[0.0; 2]; 5], score: 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_face() -> Face {
        let lm = [[120.0, 50.0], [40.0, 50.0], [80.0, 90.0], [100.0, 130.0], [60.0, 130.0]];
        Face::from_landmarks(lm, 0.9, 200)
    }

    #[test]
    fn geometry_measurements() {
        let f = demo_face();
        let g = Geometry::of(&f);
        assert!((g.eye_dist - 80.0).abs() < 0.01);
        assert!((g.eye_mid.0 - 80.0).abs() < 0.01);
        assert!((g.eye_to_mouth - 80.0).abs() < 0.01);
        assert!((g.mouth_width - 40.0).abs() < 0.01);
    }

    #[test]
    fn exclusion_covers_eyes_and_mouth() {
        let f = demo_face();
        let (w, h) = (200usize, 200usize);
        let ex = exclusion_mask(w, h, &f);
        assert!(ex[50 * w + 40] > 0.5);
        assert!(ex[50 * w + 120] > 0.5);
        assert!(ex[130 * w + 80] > 0.5);
        assert!(ex[90 * w + 20] < 0.5);
    }

    #[test]
    fn mouth_guard_is_wide_not_tall() {
        let f = demo_face();
        let m = exclusion_mask(200, 200, &f);
        assert_eq!(m[130 * 200 + 98], 1.0, "mouth corner is protected");
        assert_eq!(m[152 * 200 + 80], 0.0, "chin is not part of mouth guard");
        let lm = [[150., 80.], [150., 160.], [110., 120.], [70., 100.], [70., 140.]];
        let f = Face::from_landmarks(lm, 0.9, 200);
        let m = exclusion_mask(200, 200, &f);
        assert_eq!(m[138 * 200 + 70], 1.0, "rolled portrait");
        assert_eq!(m[120 * 200 + 48], 0.0);
    }

    #[test]
    fn region_excludes_mouth_but_keeps_cheek() {
        let f = demo_face();
        let (w, h) = (200usize, 200usize);
        let r = face_region_mask(w, h, &f);
        assert!(r[130 * w + 80] < 0.5, "рот должен быть вырезан");
        assert!(r[60 * w + 80] > 0.5, "нос должен быть в области лица");
    }
}
