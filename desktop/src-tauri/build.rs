fn main() {
    println!("cargo:rerun-if-env-changed=POSTHOG_PROJECT_TOKEN");
    println!("cargo:rerun-if-env-changed=POSTHOG_HOST");
    tauri_build::build()
}
