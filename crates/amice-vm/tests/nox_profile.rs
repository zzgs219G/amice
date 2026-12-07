//! 验证 nox 的 vmp-profile-func 能被 amice 校验器接受。
//! 改 profile（尤其 decoder.vm 的步骤）后必须过这一关，否则云端编译 fail-fast。

use std::path::Path;
use std::path::PathBuf;

fn nox_profile_dir() -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../nox/scripts/so-guard/vmp-profile-func");
    if Path::new(&p).join("manifest.toml").exists() {
        Some(p)
    } else {
        None
    }
}

#[test]
fn nox_profile_parses_and_verifies() {
    let Some(dir) = nox_profile_dir() else {
        eprintln!("跳过：找不到 nox/vmp-profile-func（并列仓库布局不成立）");
        return;
    };
    let pkg = amice_vm::profile::ProfilePackage::load_from_path(&dir)
        .expect("nox profile 应能解析");
    println!("decoder 步数 = {}", pkg.decoder.steps.len());
    amice_vm::verify::verify_profile(&pkg).expect("nox profile 应通过校验");
    println!("✔ nox profile 校验通过（{} 步解码）", pkg.decoder.steps.len());
}
