use winresource::WindowsResource;
fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    println!("cargo:rerun-if-changed=app.manifest");
    println!("cargo:rustc-link-arg=/MANIFEST:NO");
    let mut res = WindowsResource::new();
    res.set_icon_with_id("assets/icon.ico", "1");
    res.set_manifest_file("app.manifest");
    res.compile().expect("failure to embed icon or manifest.");
}
