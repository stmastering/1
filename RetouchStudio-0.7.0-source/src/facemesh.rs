//! MediaPipe Face Landmarker: dense 478-point facial mesh and feature masks.
//! All inference is local. Missing model/runtime or invalid landmarks is an error;
//! callers must fail closed rather than inventing a face region.
use crate::{
    face::{Face, Geometry},
    filters::Plane,
    img::Img,
};
use mediapipe::{FaceLandmarker, Image as MpImage, ModelSource, Size};
use std::{
    num::NonZeroU32,
    path::PathBuf,
    sync::{Mutex, OnceLock},
};

pub const LANDMARK_COUNT: usize = 478;

const FACE_OVAL: &[usize] = &[
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];
const RIGHT_EYE: &[usize] = &[
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
];
const LEFT_EYE: &[usize] = &[
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
];
const RIGHT_BROW: &[usize] = &[46, 53, 52, 65, 55, 70, 63, 105, 66, 107];
const LEFT_BROW: &[usize] = &[276, 283, 282, 295, 285, 300, 293, 334, 296, 336];
const LIPS: &[usize] = &[
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178,
    88, 95, 78,
];

static LANDMARKER: OnceLock<Result<Mutex<FaceLandmarker>, String>> = OnceLock::new();

#[derive(Clone, Debug)]
pub struct FaceMesh {
    /// Dense MediaPipe landmarks in source-image pixel coordinates (x, y, z).
    pub landmarks: Vec<[f32; 3]>,
    /// Five derived anchors retained for the optional volume-styling stage only.
    pub face: Face,
}

impl FaceMesh {
    pub fn is_valid(&self) -> bool {
        self.landmarks.len() == LANDMARK_COUNT
            && self.landmarks.iter().all(|p| {
                p[0].is_finite()
                    && p[1].is_finite()
                    && p[2].is_finite()
            })
            && self.face.has_landmarks()
    }

    /// Interior of the tracked facial oval, inset to avoid the hair/background edge.
    pub fn face_region_mask(&self, w: usize, h: usize) -> Plane {
        let mut region = polygon_mask(&self.landmarks, FACE_OVAL, w, h);
        let (min_x, max_x, min_y, max_y) = bounds(&self.landmarks, FACE_OVAL);
        let face_width = (max_x - min_x).max(1.0);
        let inset = ((face_width * 0.025).round() as usize).max(2);
        region = morph_square(&region, w, h, inset, false);
        // Reject degenerate or clipped meshes rather than creating an unbounded mask.
        let area = region.iter().filter(|&&v| v > 0.5).count();
        if area < (face_width * face_width * 0.04) as usize {
            return vec![0.0; w * h];
        }
        let _ = min_y;
        let _ = max_y;
        region
    }

    /// Eyelids, lashes, brows and lips are protected using their actual mesh contours.
    pub fn exclusion_mask(&self, w: usize, h: usize) -> Plane {
        let mut out = vec![0.0_f32; w * h];
        for contour in [RIGHT_EYE, LEFT_EYE, RIGHT_BROW, LEFT_BROW, LIPS] {
            let polygon = polygon_mask(&self.landmarks, contour, w, h);
            out.iter_mut().zip(polygon).for_each(|(a, b)| *a = (*a).max(b));
        }
        let eye_distance = Geometry::of(&self.face).eye_dist;
        let margin = ((eye_distance * 0.04).round() as usize).max(2);
        morph_square(&out, w, h, margin, true)
    }
}

fn model_path() -> Result<PathBuf, String> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.join("models").join("face_landmarker.task"));
            candidates.push(parent.join("face_landmarker.task"));
        }
    }
    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("face_landmarker.task"),
    );
    candidates
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            "MediaPipe Face Landmarker model is missing. Expected models/face_landmarker.task."
                .to_string()
        })
}

pub fn configure_bundled_runtime() {
    #[cfg(target_os = "windows")]
    if std::env::var_os("MEDIAPIPE_LIB").is_none() {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                let bundled = parent.join("libmediapipe.dll");
                if bundled.is_file() {
                    std::env::set_var("MEDIAPIPE_LIB", bundled);
                }
            }
        }
    }
}

fn init() -> Result<Mutex<FaceLandmarker>, String> {
    let path = model_path()?;
    // Read through Rust and pass the model bytes to MediaPipe. The native C API
    // opens path strings using its own Windows path handling; non-ASCII Windows
    // paths can fail even when Rust's Path::is_file() succeeds.
    let model = std::fs::read(&path)
        .map_err(|e| format!("Cannot read Face Landmarker model at {}: {e}", path.display()))?;
    if model.is_empty() {
        return Err(format!("Face Landmarker model is empty: {}", path.display()));
    }
    let task = FaceLandmarker::builder(ModelSource::bytes(model))
        .num_faces(NonZeroU32::new(8).expect("8 is non-zero"))
        .build()
        .map_err(|e| format!("MediaPipe Face Landmarker: {e}"))?;
    Ok(Mutex::new(task))
}

pub fn detect(img: &Img) -> Result<Vec<FaceMesh>, String> {
    if img.w == 0 || img.h == 0 || img.w > u32::MAX as usize || img.h > u32::MAX as usize {
        return Err("Invalid image dimensions for MediaPipe".into());
    }
    let rgb = img.to_rgb8();
    let input = MpImage::from_rgb(
        Size {
            width: img.w as u32,
            height: img.h as u32,
        },
        rgb.as_raw(),
    )
    .map_err(|e| format!("MediaPipe image conversion: {e}"))?;

    let mut task = LANDMARKER
        .get_or_init(init)
        .as_ref()
        .map_err(Clone::clone)?
        .lock()
        .map_err(|e| format!("MediaPipe lock: {e}"))?;
    let result = task
        .detect(&input)
        .map_err(|e| format!("MediaPipe Face Landmarker inference: {e}"))?;

    let mut faces = Vec::with_capacity(result.landmarks.len());
    for points in result.landmarks {
        if points.len() != LANDMARK_COUNT {
            continue;
        }
        let mesh: Vec<[f32; 3]> = points
            .iter()
            .map(|p| {
                [
                    p.point.x() * img.w as f32,
                    p.point.y() * img.h as f32,
                    p.point.z() * img.w as f32,
                ]
            })
            .collect();
        if mesh.iter().any(|p| {
            !p[0].is_finite()
                || !p[1].is_finite()
                || !p[2].is_finite()
                || p[0] < -(img.w as f32) * 0.05
                || p[0] > img.w as f32 * 1.05
                || p[1] < -(img.h as f32) * 0.05
                || p[1] > img.h as f32 * 1.05
        }) {
            continue;
        }

        let right_eye = average(&mesh, RIGHT_EYE);
        let left_eye = average(&mesh, LEFT_EYE);
        let nose = [mesh[1][0], mesh[1][1]];
        let mouth_right = [mesh[291][0], mesh[291][1]];
        let mouth_left = [mesh[61][0], mesh[61][1]];
        let anchors = [right_eye, left_eye, nose, mouth_right, mouth_left];
        let geometry = Geometry::of_points(&anchors);
        if geometry.eye_dist < img.w.min(img.h) as f32 * 0.015
            || geometry.eye_to_mouth < geometry.eye_dist * 0.18
            || geometry.eye_to_mouth > geometry.eye_dist * 2.5
            || geometry.mouth_width < geometry.eye_dist * 0.12
        {
            continue;
        }
        let face = Face::from_landmarks(anchors, 1.0, img.w);
        let mesh = FaceMesh {
            landmarks: mesh,
            face,
        };
        if mesh.is_valid() {
            faces.push(mesh);
        }
    }
    Ok(faces)
}

fn average(points: &[[f32; 3]], indices: &[usize]) -> [f32; 2] {
    let (x, y) = indices.iter().fold((0.0, 0.0), |(x, y), &i| {
        (x + points[i][0], y + points[i][1])
    });
    [x / indices.len() as f32, y / indices.len() as f32]
}

fn bounds(points: &[[f32; 3]], indices: &[usize]) -> (f32, f32, f32, f32) {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &i in indices {
        min_x = min_x.min(points[i][0]);
        max_x = max_x.max(points[i][0]);
        min_y = min_y.min(points[i][1]);
        max_y = max_y.max(points[i][1]);
    }
    (min_x, max_x, min_y, max_y)
}

fn polygon_mask(points: &[[f32; 3]], indices: &[usize], w: usize, h: usize) -> Plane {
    let mut out = vec![0.0; w * h];
    if indices.len() < 3 || w == 0 || h == 0 || indices.iter().any(|&i| i >= points.len()) {
        return out;
    }
    let (min_x, max_x, min_y, max_y) = bounds(points, indices);
    let x0 = (min_x.floor() as isize).clamp(0, w as isize - 1) as usize;
    let x1 = (max_x.ceil() as isize + 1).clamp(0, w as isize) as usize;
    let y0 = (min_y.floor() as isize).clamp(0, h as isize - 1) as usize;
    let y1 = (max_y.ceil() as isize + 1).clamp(0, h as isize) as usize;
    if x0 >= x1 || y0 >= y1 {
        return out;
    }
    for y in y0..y1 {
        for x in x0..x1 {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let mut inside = false;
            let mut j = indices.len() - 1;
            for i in 0..indices.len() {
                let a = points[indices[i]];
                let b = points[indices[j]];
                if (a[1] > py) != (b[1] > py)
                    && px < (b[0] - a[0]) * (py - a[1]) / (b[1] - a[1]) + a[0]
                {
                    inside = !inside;
                }
                j = i;
            }
            if inside {
                out[y * w + x] = 1.0;
            }
        }
    }
    out
}

/// Square morphology implemented with row/column prefix sums (linear in image size).
fn morph_square(input: &Plane, w: usize, h: usize, radius: usize, dilate: bool) -> Plane {
    if radius == 0 || w == 0 || h == 0 {
        return input.clone();
    }
    let mut horizontal = vec![0.0; w * h];
    for y in 0..h {
        let mut prefix = vec![0usize; w + 1];
        for x in 0..w {
            prefix[x + 1] = prefix[x] + if input[y * w + x] > 0.5 { 1 } else { 0 };
        }
        for x in 0..w {
            let a = x.saturating_sub(radius);
            let b = (x + radius + 1).min(w);
            let count = prefix[b] - prefix[a];
            horizontal[y * w + x] = if dilate {
                if count > 0 { 1.0 } else { 0.0 }
            } else if x >= radius && x + radius < w && count == radius * 2 + 1 {
                1.0
            } else {
                0.0
            };
        }
    }
    let mut out = vec![0.0; w * h];
    for x in 0..w {
        let mut prefix = vec![0usize; h + 1];
        for y in 0..h {
            prefix[y + 1] = prefix[y] + if horizontal[y * w + x] > 0.5 { 1 } else { 0 };
        }
        for y in 0..h {
            let a = y.saturating_sub(radius);
            let b = (y + radius + 1).min(h);
            let count = prefix[b] - prefix[a];
            out[y * w + x] = if dilate {
                if count > 0 { 1.0 } else { 0.0 }
            } else if y >= radius && y + radius < h && count == radius * 2 + 1 {
                1.0
            } else {
                0.0
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_dilation_expands_protection_mask() {
        let mut mask = vec![0.0; 25];
        mask[2 * 5 + 2] = 1.0;
        let expanded = morph_square(&mask, 5, 5, 1, true);
        assert_eq!(expanded[2 * 5 + 2], 1.0);
        assert_eq!(expanded[1 * 5 + 2], 1.0);
        assert_eq!(expanded[0], 0.0);
    }

    #[test]
    fn square_erosion_shrinks_face_region() {
        let mask = vec![1.0; 25];
        let inset = morph_square(&mask, 5, 5, 1, false);
        assert_eq!(inset[2 * 5 + 2], 1.0);
        assert_eq!(inset[0], 0.0);
    }

    fn synthetic_mesh() -> FaceMesh {
        let mut points = vec![[100.0, 105.0, 0.0]; LANDMARK_COUNT];
        for (i, &index) in FACE_OVAL.iter().enumerate() {
            let a = -std::f32::consts::FRAC_PI_2
                + i as f32 * std::f32::consts::TAU / FACE_OVAL.len() as f32;
            points[index] = [100.0 + 55.0 * a.cos(), 105.0 + 75.0 * a.sin(), 0.0];
        }
        for (indices, cx, cy, rx, ry) in [
            (RIGHT_EYE, 75.0, 85.0, 10.0, 4.0),
            (LEFT_EYE, 125.0, 85.0, 10.0, 4.0),
            (RIGHT_BROW, 75.0, 72.0, 12.0, 3.0),
            (LEFT_BROW, 125.0, 72.0, 12.0, 3.0),
            (LIPS, 100.0, 140.0, 10.0, 4.0),
        ] {
            for (i, &index) in indices.iter().enumerate() {
                let a = i as f32 * std::f32::consts::TAU / indices.len() as f32;
                points[index] = [cx + rx * a.cos(), cy + ry * a.sin(), 0.0];
            }
        }
        points[1] = [100.0, 110.0, 0.0];
        points[291] = [110.0, 140.0, 0.0];
        points[61] = [90.0, 140.0, 0.0];
        let face = Face::from_landmarks(
            [[75.0, 85.0], [125.0, 85.0], [100.0, 110.0], [110.0, 140.0], [90.0, 140.0]],
            1.0,
            200,
        );
        FaceMesh { landmarks: points, face }
    }

    #[test]
    fn polygon_mask_handles_empty_and_invalid_contours() {
        assert!(polygon_mask(&[], &[0, 1, 2], 4, 4).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn blank_synthetic_frame_does_not_produce_a_face() {
        use std::{sync::mpsc, thread, time::Duration};

        let img = Img {
            w: 256,
            h: 256,
            d: vec![0.5; 256 * 256 * 3],
        };
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(detect(&img));
        });
        let result = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("MediaPipe inference on a blank synthetic frame exceeded 30 seconds");
        let faces = result.expect("Face Landmarker runtime and model should initialize");
        assert!(faces.is_empty(), "a uniform synthetic frame must not create a face");
    }

    #[test]
    fn dense_contours_protect_eyes_brows_and_lips_but_keep_cheeks() {
        let mesh = synthetic_mesh();
        let region = mesh.face_region_mask(200, 200);
        let excluded = mesh.exclusion_mask(200, 200);
        assert!(region[120 * 200 + 75] > 0.5, "cheek remains eligible");
        assert!(excluded[85 * 200 + 75] > 0.5, "eyelids and lashes are protected");
        assert!(excluded[72 * 200 + 75] > 0.5, "eyebrow is protected");
        assert!(excluded[140 * 200 + 100] > 0.5, "lips are protected");
    }
}
