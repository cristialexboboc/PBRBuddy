use std::path::{Path, PathBuf};
use std::process::Command;

fn find_windres() -> Option<PathBuf> {
    if let Some(override_bin) = std::env::var_os("WINDRES") {
        let p = PathBuf::from(override_bin);
        if p.is_file() {
            return Some(p);
        }
    }

    let candidates = ["llvm-windres", "windres", "x86_64-w64-mingw32-windres"];
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in candidates {
                let p = dir.join(format!("{name}.exe"));
                if p.is_file() {
                    return Some(p);
                }
                let p_plain = dir.join(name);
                if p_plain.is_file() {
                    return Some(p_plain);
                }
            }
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=assets/pbrbuddy.rc");
    println!("cargo:rerun-if-changed=assets/pbrbuddy.ico");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let rc_path = Path::new("assets/pbrbuddy.rc");
    let ico_path = Path::new("assets/pbrbuddy.ico");
    if !rc_path.is_file() || !ico_path.is_file() {
        return;
    }

    let Some(windres) = find_windres() else {
        println!("cargo:warning=windres not found; skipping Windows icon resource embedding");
        return;
    };

    let Ok(out_dir) = std::env::var("OUT_DIR") else {
        return;
    };
    let res_obj = PathBuf::from(out_dir).join("pbrbuddy_res.o");

    let status = Command::new(&windres)
        .args([
            "-i",
            "assets/pbrbuddy.rc",
            "-O",
            "coff",
            "-o",
            &res_obj.to_string_lossy(),
        ])
        .status();

    match status {
        Ok(s) if s.success() && res_obj.is_file() => {
            println!("cargo:rustc-link-arg-bin=pbrbuddy={}", res_obj.display());
        }
        Ok(s) => {
            println!("cargo:warning=windres exited with {s}; skipping Windows icon resource embedding");
        }
        Err(e) => {
            println!("cargo:warning=failed to run windres ({e}); skipping Windows icon resource embedding");
        }
    }
}
