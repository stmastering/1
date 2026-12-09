//! Shared ONNX Runtime loader used by the optional MediaPipe segmentation veto.
use std::sync::OnceLock;

static RUNTIME: OnceLock<Result<(), String>> = OnceLock::new();

pub(crate) fn init_runtime() -> Result<(), String> {
    RUNTIME.get_or_init(load_runtime).clone()
}

pub fn runtime_error() -> Option<String> {
    RUNTIME.get().and_then(|r| r.as_ref().err()).cloned()
}

fn load_runtime() -> Result<(), String> {
    #[cfg(target_os = "windows")]
    const LIB: &str = "onnxruntime.dll";
    #[cfg(target_os = "linux")]
    const LIB: &str = "libonnxruntime.so.1.23.2";
    #[cfg(all(not(target_os = "linux"), not(target_os = "windows")))]
    const LIB: &str = "libonnxruntime.dylib";
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let local = exe.with_file_name(LIB);
    #[cfg(target_os = "windows")]
    let path = local;
    #[cfg(not(target_os = "windows"))]
    let path = std::env::var_os("ORT_DYLIB_PATH")
        .map(std::path::PathBuf::from)
        .unwrap_or(local);
    ort::init_from(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .commit();
    Ok(())
}
