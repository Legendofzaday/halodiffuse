use hf_hub::HFClientSync;
use std::{env, fs, path::PathBuf};
use winresource::WindowsResource;
const TOK_OWNER: &str = "Qwen";
const TOK_REPO: &str = "Qwen3-4B";
const TOK_REMOTE: &str = "tokenizer.json";
const TOK_LOCAL: &str = "tokenizer.json";
fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=app.manifest");
    println!("cargo:rustc-link-arg=/MANIFEST:NO");
    let mut res = WindowsResource::new();
    res.set_icon_with_id("assets/icon.ico", "1");
    res.set_manifest_file("app.manifest");
    res.compile().expect("failure to embed icon or manifest.");
    let dst = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set")).join(TOK_LOCAL);
    if !dst.exists() {
        let client = HFClientSync::new().expect("Failed to create HFClientSync");
        let src = client
            .model(TOK_OWNER, TOK_REPO)
            .download_file()
            .filename(TOK_REMOTE)
            .send()
            .expect("Failed to download tokenizer file");
        fs::copy(src, dst).expect("Failed to copy tokenizer file to OUT_DIR");
    }
}
