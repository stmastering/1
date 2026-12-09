use crate::filters::Plane;
use rayon::prelude::*;

/// RGB f32 image, values 0..1 (display-referred, i.e. gamma-encoded).
#[derive(Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub d: Vec<f32>,
}

impl Img {
    pub fn from_rgb8(im: &image::RgbImage) -> Img {
        let (w, h) = (im.width() as usize, im.height() as usize);
        let d: Vec<f32> = im.as_raw().par_iter().map(|&v| v as f32 / 255.0).collect();
        Img { w, h, d }
    }
    pub fn to_rgb8(&self) -> image::RgbImage {
        let raw: Vec<u8> = self.d.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
        image::RgbImage::from_raw(self.w as u32, self.h as u32, raw).unwrap()
    }
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut out = vec![255u8; self.w * self.h * 4];
        out.par_chunks_mut(4).enumerate().for_each(|(i, p)| {
            for c in 0..3 {
                p[c] = (self.d[3 * i + c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        });
        out
    }
    pub fn plane(&self, c: usize) -> Plane {
        (0..self.w * self.h).into_par_iter().map(|i| self.d[3 * i + c]).collect()
    }
    pub fn luma(&self) -> Plane {
        (0..self.w * self.h)
            .into_par_iter()
            .map(|i| 0.299 * self.d[3 * i] + 0.587 * self.d[3 * i + 1] + 0.114 * self.d[3 * i + 2])
            .collect()
    }
    pub fn from_planes(w: usize, h: usize, p: [&[f32]; 3]) -> Img {
        let mut d = vec![0f32; w * h * 3];
        d.par_chunks_mut(3).enumerate().for_each(|(i, o)| {
            o[0] = p[0][i];
            o[1] = p[1][i];
            o[2] = p[2][i];
        });
        Img { w, h, d }
    }
    /// Downscale so the long side is at most `max_side`.
    pub fn preview(rgb: &image::RgbImage, max_side: u32) -> Img {
        let (w, h) = rgb.dimensions();
        if w.max(h) <= max_side {
            return Img::from_rgb8(rgb);
        }
        let k = max_side as f32 / w.max(h) as f32;
        let (nw, nh) = (((w as f32 * k) as u32).max(1), ((h as f32 * k) as u32).max(1));
        let r = image::imageops::thumbnail(rgb, nw, nh);
        Img::from_rgb8(&r)
    }
}
