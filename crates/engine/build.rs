//! Compiles cuda/*.cu with nvcc into one static library and links it with cudart_static.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let cuda = PathBuf::from(env::var("CUDA_PATH").unwrap_or_else(|_| "D:/Tools/CUDA/v13.2".into()));
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let mut nvcc = Command::new(cuda.join("bin/nvcc.exe"));
    nvcc.arg("-ccbin").arg(cl_dir());
    // /MD: the same C runtime as the Rust side.
    nvcc.args(["-lib", "-O3", "--std=c++17", "-gencode", "arch=compute_120,code=sm_120", "-Xcompiler", "/MD"]);
    nvcc.arg("-o").arg(out.join("kernels.lib"));
    for f in ["gemv", "gemm", "ops", "attn"] {
        nvcc.arg(format!("cuda/{f}.cu"));
    }
    let done = nvcc.output().expect("could not start nvcc; set CUDA_PATH to the CUDA toolkit");
    if !done.status.success() {
        panic!("nvcc failed:\n{}\n{}", String::from_utf8_lossy(&done.stdout), String::from_utf8_lossy(&done.stderr));
    }

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", cuda.join("lib/x64").display());
    println!("cargo:rustc-link-lib=static=kernels");
    println!("cargo:rustc-link-lib=static=cudart_static");
    // cudart_static asks for the static C runtime as well; one runtime is enough.
    println!("cargo:rustc-link-arg=/NODEFAULTLIB:libcmt");
}

/// The x64 compiler directory of the newest Visual Studio or Build Tools, found with vswhere.
fn cl_dir() -> PathBuf {
    let programs = env::var("ProgramFiles(x86)").expect("ProgramFiles(x86) is not set");
    let vswhere = PathBuf::from(programs).join("Microsoft Visual Studio/Installer/vswhere.exe");
    let found = Command::new(vswhere)
        .args(["-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"])
        .args(["-property", "installationPath"])
        .output()
        .expect("vswhere failed");
    let root = PathBuf::from(String::from_utf8_lossy(&found.stdout).trim());
    let mut versions: Vec<PathBuf> = std::fs::read_dir(root.join("VC/Tools/MSVC"))
        .expect("MSVC tools not found")
        .filter_map(|e| Some(e.ok()?.path().join("bin/Hostx64/x64")))
        .filter(|p| p.join("cl.exe").exists())
        .collect();
    versions.sort();
    versions.pop().expect("cl.exe not found")
}
