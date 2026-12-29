fn main() {
    println!("cargo:rerun-if-changed=win-icon.rc");
    println!("cargo:rerun-if-changed=../../assets/icon.ico");
    embed_resource::compile("win-icon.rc", embed_resource::NONE)
        .manifest_optional()
        .expect("failed to embed Windows icon");
}
