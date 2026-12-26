use std::env;
use std::path::PathBuf;

fn main() {
    if env::var_os("CARGO_FEATURE_FFI").is_some() {
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let build_dir = manifest_dir.parent().unwrap().join("build");
        println!("cargo:rustc-link-search=native={}", build_dir.display());
        println!("cargo:rustc-link-lib=dylib=ndarray_rattle");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", build_dir.display());
        println!("cargo:rerun-if-changed={}", build_dir.join("libndarray_rattle.so").display());
    }
}
