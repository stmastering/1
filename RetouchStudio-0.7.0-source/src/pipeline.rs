use crate::face::Face;
use crate::filters::Plane;
use crate::img::Img;
use crate::{dodge_burn, heal, volumes, Cancelled, Ctl};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Stage {
    pub on: bool,
    pub s: f32,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Params {
    pub heal: Stage,
    pub db: Stage,
    pub vol: Stage,
    pub face: Face,
    /// второй источник кандидатов (внешний детектор), по умолчанию выключен
    pub acne: bool,
}

impl Params {
    pub fn defaults(face: Face) -> Params {
        Params {
            heal: Stage { on: true, s: 0.45 },
            db: Stage { on: false, s: 0.5 },
            vol: Stage { on: false, s: 0.45 },
            face,
            acne: false,
        }
    }
}

pub struct Prepared {
    pub img: Arc<Img>,
    /// мягкая маска кожи: цветовая, ограниченная областью лица
    pub skin: Arc<Plane>,
    /// «сырая» цветовая маска кожи без учёта лица
    pub raw: Arc<Plane>,
    /// настоящая кожа: только её можно брать эталоном (донор, заливка)
    pub clean: Arc<Plane>,
    pub scale: f32,
    pub protection_error: Option<String>,
    pub protection_enabled: bool,
    /// найденные лица (с опорными точками)
    pub faces: Arc<Vec<Face>>,
}

impl Prepared {
    pub fn new(img: Img) -> Prepared {
        Self::with_protection(img, false)
    }

    pub fn with_protection(img: Img, protect: bool) -> Prepared {
        Self::with_protection_shared(Arc::new(img), protect)
    }

    pub fn with_protection_shared(img: Arc<Img>, protect: bool) -> Prepared {
        // 1. цветовая маска кожи по всему кадру
        let (soft_all, raw, scale) = crate::skin::skin_mask(&img);
        // 2. лицо: по нему строятся зоны-исключения (глаза, брови, рот)
        let faces = crate::yunet::detect(&img);
        // 3. маски: кожа внутри лица + «настоящая кожа» по цветовому гейту
        let (skin, raw, clean, protection_error) = match crate::skin::masks_with_protection(&img, &faces, soft_all, raw, scale, protect) {
            Ok(m) => (m.soft, m.raw, m.clean, None),
            Err(err) => {
                let empty = vec![0.0; img.w * img.h];
                (empty.clone(), empty.clone(), empty, Some(err))
            }
        };
        Prepared {
            img,
            skin: Arc::new(skin),
            raw: Arc::new(raw),
            clean: Arc::new(clean),
            scale,
            protection_error,
            protection_enabled: protect,
            faces: Arc::new(faces),
        }
    }

    /// Лицо для стилизации объёма: найденное детектором, иначе запасное.
    pub fn face(&self) -> Face {
        self.faces.first().copied().unwrap_or_else(|| crate::face::detect(&self.skin, self.img.w, self.img.h))
    }
}

#[derive(Default)]
struct Entry {
    key: u64,
    img: Option<Arc<Img>>,
    layer: Option<Arc<Plane>>,
    count: usize,
}

#[derive(Default)]
pub struct Cache {
    e: [Entry; 3],
}

pub struct Out {
    pub img: Arc<Img>,
    pub layer: Option<Arc<Plane>>,
    pub defects: usize,
}

fn hash(prev: u64, tag: u8, s: f32, face: Option<&Face>) -> u64 {
    let mut h = DefaultHasher::new();
    prev.hash(&mut h);
    tag.hash(&mut h);
    s.to_bits().hash(&mut h);
    if let Some(f) = face {
        for v in [f.cx, f.cy, f.fw, f.fh, f.angle] {
            v.to_bits().hash(&mut h);
        }
    }
    h.finish()
}

pub fn run(p: &Prepared, par: &Params, cache: &mut Cache, ctl: &Ctl) -> Result<Out, Cancelled> {
    let mut cur = p.img.clone();
    if p.protection_error.is_some() {
        ctl.check()?;
        ctl.set(1.0);
        return Ok(Out { img: cur, layer: None, defects: 0 });
    }
    let mut key = 0u64;
    let mut layer = None;
    let mut defects = 0;
    // кандидаты от внешнего детектора (если он есть и включён)
    let extra: Vec<crate::glow::Hit> = if par.acne && par.heal.on {
        crate::glow::detect(p.img.as_ref())
    } else {
        Vec::new()
    };
    let stages = [(par.heal, 1u8), (par.db, 2u8), (par.vol, 3u8)];
    for (i, (st, tag)) in stages.iter().enumerate() {
        ctl.check()?;
        if !st.on {
            cache.e[i] = Entry::default();
            continue;
        }
        key = hash(key, *tag, st.s, if *tag == 3 { Some(&par.face) } else { None });
        if *tag == 1 {
            key = hash(key, 9, if par.acne { 1.0 } else { 0.0 }, None);
        }
        let sub = ctl.scoped(i as f32 / 3.0, 1.0 / 3.0);
        if cache.e[i].key == key && cache.e[i].img.is_some() {
            cur = cache.e[i].img.clone().unwrap();
            if *tag == 2 {
                layer = cache.e[i].layer.clone();
            }
            if *tag == 1 {
                defects = cache.e[i].count;
            }
            continue;
        }
        let mut ent = Entry { key, ..Default::default() };
        match tag {
            1 => {
                // Точные зоны-исключения (глаза, брови, рот) строятся по точкам лица.
                // Если лицо не найдено (крупный план, профиль), ретушь всё равно
                // делается, но только по маске кожи: тёмные структуры — глаза,
                // брови, ресницы, ноздри, губы — отсекаются гейтом по цвету и
                // защитой тёмных деталей в heal.rs.
                if !p.faces.iter().any(Face::has_landmarks)
                    && p.clean.iter().filter(|&&v| v > 0.5).count() < p.img.w * p.img.h / 200 {
                    // Нет ни лица, ни сколько-нибудь надёжной кожи — кадр не трогаем.
                    ent.img = Some(cur.clone());
                    cache.e[i] = ent;
                    continue;
                }
                let r = heal::heal(&cur, &p.skin, &p.raw, &p.clean, p.scale, st.s, &extra, &sub)?;
                defects = r.count;
                ent.count = r.count;
                cur = Arc::new(r.img);
            }
            2 => {
                let r = dodge_burn::dodge_burn(&cur, &p.skin, p.scale, st.s, &sub)?;
                let l = Arc::new(r.layer);
                ent.layer = Some(l.clone());
                layer = Some(l);
                cur = Arc::new(r.img);
            }
            _ => {
                let f = p.face();
                cur = Arc::new(volumes::volumes(&cur, &p.skin, p.scale, &f, st.s, &sub)?);
            }
        }
        ent.img = Some(cur.clone());
        cache.e[i] = ent;
    }
    ctl.set(1.0);
    Ok(Out { img: cur, layer, defects })
}
