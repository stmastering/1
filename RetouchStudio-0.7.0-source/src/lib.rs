//! Retouch core: no GUI dependencies. Classic (non-neural) algorithms; the `Effect`
//! stages in `pipeline` can later be swapped for ONNX-based ones.
pub mod dodge_burn;
pub mod face;
pub mod facemesh;
pub mod facedet;
pub mod filters;
pub mod glow;
pub mod heal;
pub mod img;
pub mod lesion_model;
pub mod pipeline;
pub mod photo;
mod semantic;
pub mod skin;
pub mod volumes;
pub mod ort_runtime;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

#[derive(Debug)]
pub struct Cancelled;

/// Cancellation token + progress reporting shared with the GUI thread.
#[derive(Clone)]
pub struct Ctl {
    pub cancel: Arc<AtomicBool>,
    pub progress: Arc<AtomicU32>,
    base: f32,
    span: f32,
}

impl Ctl {
    pub fn new() -> Self {
        Ctl { cancel: Arc::new(AtomicBool::new(false)), progress: Arc::new(AtomicU32::new(0)), base: 0.0, span: 1.0 }
    }
    pub fn check(&self) -> Result<(), Cancelled> {
        if self.cancel.load(Ordering::Relaxed) { Err(Cancelled) } else { Ok(()) }
    }
    pub fn set(&self, f: f32) {
        self.progress.store((self.base + self.span * f.clamp(0.0, 1.0)).to_bits(), Ordering::Relaxed);
    }
    pub fn get(&self) -> f32 {
        f32::from_bits(self.progress.load(Ordering::Relaxed))
    }
    pub fn scoped(&self, base: f32, span: f32) -> Ctl {
        Ctl { cancel: self.cancel.clone(), progress: self.progress.clone(), base: self.base + self.span * base, span: self.span * span }
    }
}

impl Default for Ctl {
    fn default() -> Self { Self::new() }
}
