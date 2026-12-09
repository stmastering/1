//! Orientation-aware IO and memory-bounded export for automatic Heal.
use crate::{img::Img, pipeline::{self, Cache, Params, Prepared}, Cancelled, Ctl};
use image::{ImageDecoder, RgbImage};
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::Ordering;

pub const ANALYSIS_SIDE: u32 = 2400;
const MAX_PIXELS: u64 = 64_000_000;

pub fn load_rgb(path: &Path) -> Result<RgbImage, String> {
    fn decode(path: &Path) -> Result<RgbImage, Box<dyn std::error::Error>> {
        let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(32_768);
        limits.max_image_height = Some(32_768);
        limits.max_alloc = Some(768 * 1024 * 1024);
        reader.limits(limits.clone());
        let mut decoder = reader.into_decoder()?;
        let (w, h) = decoder.dimensions();
        limits.check_dimensions(w, h)?;
        if u64::from(w) * u64::from(h) > MAX_PIXELS {
            return Err("поддерживаются изображения до 64 Мп".into());
        }
        let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
        let mut img = image::DynamicImage::ImageRgb8(image::DynamicImage::from_decoder(decoder)?.into_rgb8());
        img.apply_orientation(orientation);
        Ok(img.into_rgb8())
    }
    decode(path).map_err(|e| format!("Не удалось открыть {}: {e}", path.display()))
}

/// Exclusive creation ensures we never overwrite originals or an existing export.
pub fn save_rgb(path: &Path, img: &RgbImage) -> Result<(), String> {
    use image::{ImageEncoder, ExtendedColorType::Rgb8};
    use std::io::{BufWriter, Write};
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    if !matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "tif" | "tiff") {
        return Err("Укажите расширение JPG, PNG или TIFF".into());
    }
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists { format!("Файл уже существует: {}", path.display()) }
        else { format!("Не удалось создать {}: {e}", path.display()) }
    })?;
    let result = (|| {
        let mut out = BufWriter::new(file);
        let (w, h) = img.dimensions();
        match ext.as_str() {
            "png" => image::codecs::png::PngEncoder::new(&mut out).write_image(img.as_raw(), w, h, Rgb8)?,
            "tif" | "tiff" => image::codecs::tiff::TiffEncoder::new(&mut out).write_image(img.as_raw(), w, h, Rgb8)?,
            _ => image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95).encode(img.as_raw(), w, h, Rgb8)?,
        }
        out.flush()?;
        Ok::<_, image::ImageError>(())
    })();
    result.map_err(|err| {
        let _ = std::fs::remove_file(path);
        format!("Не удалось сохранить {}: {err}", path.display())
    })
}

pub fn prepare(rgb: &RgbImage, max_side: u32) -> Prepared {
    Prepared::new(Img::preview(rgb, ANALYSIS_SIDE.min(max_side).max(1)))
}

/// Compute corrections once at screen scale, then add just the correction to
/// original pixels (never enlarge the preview itself). This preserves native detail.
pub fn export_heal(rgb: &mut RgbImage, p: &Prepared, strength: f32, acne: bool, cache: &mut Cache, ctl: &Ctl) -> Result<(), Cancelled> {
    ctl.check()?;
    if strength <= 0.0 { return Ok(()); }
    let mut params = Params::defaults(crate::face::Face::empty());
    params.heal.s = strength;
    params.acne = acne;
    let out = pipeline::run(p, &params, cache, &ctl.scoped(0.0, 0.82))?;
    if out.defects > 0 {
        apply_delta(rgb, &p.img, &out.img, &p.skin, ctl)?;
    }
    ctl.check()?;
    ctl.set(0.95);
    Ok(())
}

fn apply_delta(rgb: &mut RgbImage, src: &Img, dst: &Img, mask: &[f32], ctl: &Ctl) -> Result<(), Cancelled> {
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let (sw, sh) = (src.w, src.h);
    let delta: Vec<f32> = dst.d.par_iter().zip(&src.d).map(|(a, b)| (a - b) * 255.0).collect();
    let weights = |p: usize, size: usize, orig: usize| {
        let q = (((p as f64 + 0.5) * size as f64 / orig as f64) - 0.5).clamp(0.0, (size - 1) as f64);
        let i = q as usize;
        (i, (i + 1).min(size - 1), q.fract() as f32, q.round() as usize)
    };
    let xs: Vec<_> = (0..w).map(|p| weights(p, sw, w)).collect();
    let rows: Vec<bool> = delta.par_chunks(sw * 3).map(|row| row.iter().any(|v| *v != 0.0)).collect();
    rgb.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        if ctl.cancel.load(Ordering::Relaxed) { return; }
        let (y0, y1, fy, ny) = weights(y, sh, h);
        if !rows[y0] && !rows[y1] { return; }
        for (x, px) in row.chunks_exact_mut(3).enumerate() {
            let (x0, x1, fx, nx) = xs[x];
            // Do not let interpolation bleed across the protected mask boundary.
            if mask[ny * sw + nx] <= 0.0 { continue; }
            let a = (y0 * sw + x0) * 3;
            let b = (y0 * sw + x1) * 3;
            let c = (y1 * sw + x0) * 3;
            let d = (y1 * sw + x1) * 3;
            for k in 0..3 {
                let top = delta[a + k] * (1.0 - fx) + delta[b + k] * fx;
                let bot = delta[c + k] * (1.0 - fx) + delta[d + k] * fx;
                px[k] = (px[k] as f32 + top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    ctl.check()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn export_adds_only_local_delta_and_preserves_native_detail() {
        let mut full = RgbImage::from_fn(12, 8, |x, y| image::Rgb([100 + ((x+y) % 2) as u8, 100, 100]));
        let input = full.clone();
        let src = Img { w: 3, h: 2, d: vec![100.0 / 255.0; 18] };
        let mut dst = src.clone();
        dst.d[3] += 40.0 / 255.0;
        apply_delta(&mut full, &src, &dst, &[0., 1., 0., 0., 0., 0.], &Ctl::new()).unwrap();
        assert_eq!((12, 8), full.dimensions());
        for (x, y, p) in full.enumerate_pixels() {
            if !(4..8).contains(&x) || y >= 4 { assert_eq!(p, input.get_pixel(x, y)); }
        }
        assert!(full.get_pixel(5, 1)[0] > 125);
        assert_eq!(full.get_pixel(5, 1)[0]+1, full.get_pixel(6, 1)[0]);
    }

    #[test]
    fn jpeg_exif_orientations_are_applied() {
        let raw = RgbImage::from_fn(40, 24, |x, y| image::Rgb([(x*5) as u8, (y*8) as u8, 80]));
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 98).encode_image(&raw).unwrap();
        let base = image::load_from_memory(&jpeg).unwrap();
        let dir = std::env::temp_dir().join(format!("retouch-exif-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for n in 1..=8 {
            let mut exif = b"\xFF\xE1\x00\x22Exif\0\0II\x2A\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x01\0\0\0\0\0\0\0".to_vec();
            exif[28] = n;
            let path = dir.join(format!("{n}.jpg"));
            std::fs::write(&path, [&jpeg[..2], &exif, &jpeg[2..]].concat()).unwrap();
            let mut expected = base.clone();
            expected.apply_orientation(image::metadata::Orientation::from_exif(n).unwrap());
            assert_eq!(load_rgb(&path).unwrap(), expected.into_rgb8(), "orientation {n}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
