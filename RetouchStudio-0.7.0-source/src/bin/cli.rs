use retouch::img::Img;
use retouch::pipeline::*;
use retouch::{photo, Ctl};
use std::path::Path;
use std::time::Instant;

fn main() {
    retouch::facemesh::configure_bundled_runtime();
    let protect = std::env::var("RETOUCH_MEDIAPIPE").as_deref() != Ok("0");
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).is_some_and(|v| v == "--export") {
        if a.len() < 4 { eprintln!("usage: retouch-cli --export in.jpg out.png [strength]"); std::process::exit(2); }
        let result = (|| {
            let mut rgb = photo::load_rgb(Path::new(&a[2]))?;
            let prep = Prepared::with_protection(Img::preview(&rgb, photo::ANALYSIS_SIDE), protect);
            let strength = a.get(4).and_then(|s| s.parse::<f32>().ok()).filter(|s| (0.0..=1.0).contains(s)).unwrap_or(0.45);
            if strength > 0.0 {
                if let Some(e) = &prep.protection_error { return Err(format!("MediaPipe: {e}")); }
                if let Some(e) = retouch::ort_runtime::runtime_error() { return Err(format!("ONNX Runtime: {e}")); }
            }
            let acne = std::env::var("RETOUCH_ACNE").as_deref() == Ok("1");
            photo::export_heal(&mut rgb, &prep, strength, acne, &mut Cache::default(), &Ctl::new()).map_err(|_| "Cancelled")?;
            photo::save_rgb(Path::new(&a[3]), &rgb)?;
            println!("{}×{}, face detected: {}", rgb.width(), rgb.height(), !prep.faces.is_empty());
            Ok::<_, String>(())
        })();
        if let Err(err) = result { eprintln!("{err}"); std::process::exit(1); }
        return;
    }
    if a.len() < 3 {
        eprintln!("usage: retouch-cli in.jpg outprefix [heal db vol] (strengths 0..1, default .45 .5 .45)");
        return;
    }
    let sv = |i: usize, d: f32| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let rgb = photo::load_rgb(Path::new(&a[1])).unwrap();
    let t = Instant::now();
    let prep = Prepared::with_protection(Img::preview(&rgb, 2400), protect);
    if let Some(e) = &prep.protection_error { eprintln!("MediaPipe: {e}"); std::process::exit(1); }
    if std::env::var("RETOUCH_DUMP_MASK").as_deref() == Ok("1") {
        let pixels = prep.skin.iter().map(|v| (v * 65535.0).ceil() as u16).collect::<Vec<_>>();
        let mask = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(prep.img.w as u32, prep.img.h as u32, pixels).unwrap();
        mask.save(format!("{}_mask.png", a[2])).unwrap();
    }
    println!("skin: scale {:.0}  ({} ms)", prep.scale, t.elapsed().as_millis());
    let face = prep.face();
    println!("faces: {} -> {:?}", prep.faces.len(), face);
    println!("skin: clean px {}", prep.clean.iter().filter(|&&v| v > 0.5).count());
    // debug images: skin mask and face outline
    let mut dbg = prep.img.to_rgb8();
    for (i, px) in dbg.pixels_mut().enumerate() {
        let s = prep.skin[i];
        px.0[1] = (px.0[1] as f32 * (0.4 + 0.6 * s)) as u8;
        px.0[2] = (px.0[2] as f32 * (0.4 + 0.6 * s)) as u8;
    }
    let wf = prep.img.w as f32;
    for k in 0..720 {
        let t = (k as f32 / 2.0).to_radians();
        let x = face.cx * wf + t.cos() * face.fw * wf / 2.0;
        let y = face.cy * wf + t.sin() * face.fh * wf / 2.0;
        if x >= 0.0 && y >= 0.0 && (x as u32) < dbg.width() && (y as u32) < dbg.height() {
            dbg.put_pixel(x as u32, y as u32, image::Rgb([255, 255, 0]));
        }
    }
    // опорные точки лица: глаза, нос, уголки рта — рисуем, чтобы проверять детектор глазами
    if face.has_landmarks() {
        let cols = [[255, 0, 0], [255, 0, 0], [0, 255, 0], [0, 128, 255], [0, 128, 255]];
        for (k, p) in face.landmarks.iter().enumerate() {
            let (x, y) = (p[0] as i64, p[1] as i64);
            for dy in -4i64..=4 {
                for dx in -4i64..=4 {
                    if dx * dx + dy * dy > 16 {
                        continue;
                    }
                    let (xx, yy) = (x + dx, y + dy);
                    if xx >= 0 && yy >= 0 && (xx as u32) < dbg.width() && (yy as u32) < dbg.height() {
                        dbg.put_pixel(xx as u32, yy as u32, image::Rgb(cols[k]));
                    }
                }
            }
        }
    }
    dbg.save(format!("{}_skin.png", a[2])).unwrap();
    let mut par = Params::defaults(face);
    par.acne = std::env::var("RETOUCH_ACNE").as_deref() == Ok("1");
    par.heal = Stage { on: sv(3, 0.45) > 0.0, s: sv(3, 0.45) };
    par.db = Stage { on: sv(4, 0.5) > 0.0, s: sv(4, 0.5) };
    par.vol = Stage { on: sv(5, 0.45) > 0.0, s: sv(5, 0.45) };
    let ctl = Ctl::new();
    let mut cache = Cache::default();
    let t = Instant::now();
    let out = run(&prep, &par, &mut cache, &ctl).ok().unwrap();
    println!("pipeline: {} ms, defects found: {}", t.elapsed().as_millis(), out.defects);
    out.img.to_rgb8().save(format!("{}_out.png", a[2])).unwrap();
    prep.img.to_rgb8().save(format!("{}_orig.png", a[2])).unwrap();
    if let Some(l) = out.layer {
        let g = image::GrayImage::from_raw(prep.img.w as u32, prep.img.h as u32, l.iter().map(|v| (v * 255.0 + 0.5) as u8).collect()).unwrap();
        g.save(format!("{}_softlight.png", a[2])).unwrap();
    }
}
