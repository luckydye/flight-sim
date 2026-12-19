//! `cfg(xr)`: the headset modes, where OpenXR is (as cheet-xr's own
//! dependencies are: not on Apple platforms or the web).
fn main() {
    println!("cargo::rustc-check-cfg=cfg(xr)");
    let vendor = std::env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if vendor != "apple" && arch != "wasm32" {
        println!("cargo::rustc-cfg=xr");
    }
}
