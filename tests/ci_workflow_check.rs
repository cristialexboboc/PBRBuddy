use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_workflow() -> String {
    let path = repo_root().join(".github/workflows/release.yml");
    assert!(
        path.is_file(),
        "expected workflow file at {}",
        path.display()
    );
    fs::read_to_string(&path).expect("release.yml should be valid UTF-8")
}

/// Checks whether single and double quotes on a YAML line (outside block scalars)
/// are balanced, respecting `#` comments outside quotes and YAML quote escaping.
fn has_balanced_yaml_quotes(line: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if in_single {
            if ch == '\'' {
                if i + 1 < chars.len() && chars[i + 1] == '\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if in_double {
            if ch == '\\' {
                i += 2;
                continue;
            }
            if ch == '"' {
                in_double = false;
            }
        } else {
            match ch {
                '#' => {
                    // Comment starts only at line start or after whitespace in YAML.
                    if i == 0 || chars[i - 1].is_whitespace() {
                        break;
                    }
                }
                '\'' => in_single = true,
                '"' => in_double = true,
                _ => {}
            }
        }
        i += 1;
    }
    !in_single && !in_double
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else {
            match b {
                b'#' if i == 0 || bytes[i - 1].is_ascii_whitespace() => {
                    return line[..i].trim_end();
                }
                b'\'' => in_single = true,
                b'"' => in_double = true,
                _ => {}
            }
        }
        i += 1;
    }
    line.trim_end()
}

/// Validates YAML lexical/indentation structure and returns top-level sections
/// plus `jobs.<job_name>` sub-blocks.
fn parse_and_validate_workflow_yaml(yaml: &str) -> (BTreeMap<String, String>, BTreeMap<String, String>) {
    assert!(!yaml.contains('\t'), "YAML must not contain tab characters");
    assert!(
        !yaml.trim().is_empty(),
        "release.yml must not be empty"
    );

    let lines: Vec<&str> = yaml.lines().collect();
    let mut block_scalar_parent_indent: Option<usize> = None;

    let mut top_sections: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    let mut current_top: Option<String> = None;

    let mut job_sections: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    let mut current_job: Option<String> = None;

    for (idx, &raw_line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed = line.trim();

        if trimmed.is_empty() {
            if let Some(ref top) = current_top {
                top_sections.entry(top.clone()).or_default().push(line);
            }
            if let Some(ref job) = current_job {
                job_sections.entry(job.clone()).or_default().push(line);
            }
            continue;
        }

        let indent = line.len() - line.trim_start_matches(' ').len();

        if let Some(parent_indent) = block_scalar_parent_indent {
            if indent > parent_indent {
                if let Some(ref top) = current_top {
                    top_sections.entry(top.clone()).or_default().push(line);
                }
                if let Some(ref job) = current_job {
                    job_sections.entry(job.clone()).or_default().push(line);
                }
                continue;
            }
            block_scalar_parent_indent = None;
        }

        if trimmed.starts_with('#') {
            continue;
        }

        assert_eq!(
            indent % 2,
            0,
            "YAML line {line_no} has odd indentation ({indent}): {line}"
        );
        assert!(
            has_balanced_yaml_quotes(line),
            "YAML line {line_no} has unbalanced quotes: {line}"
        );

        let clean = strip_yaml_comment(line);
        let clean_trimmed = clean.trim();

        // Check basic YAML mapping/sequence syntax outside block scalars.
        let effective = clean_trimmed.strip_prefix("- ").unwrap_or(clean_trimmed);
        let is_bare_seq_item = clean_trimmed.starts_with("- ");
        if !is_bare_seq_item {
            assert!(
                effective.contains(':'),
                "YAML line {line_no} outside block scalar is neither a sequence item nor key:value: {line}"
            );
        }

        if let Some(colon_pos) = effective.find(':') {
            let after_colon = effective[colon_pos + 1..].trim();
            if matches!(after_colon, "|" | "|-" | "|+" | ">" | ">-" | ">+") {
                block_scalar_parent_indent = Some(indent);
            }
        }

        if indent == 0 {
            let key = clean_trimmed
                .split(':')
                .next()
                .expect("top-level key")
                .trim()
                .to_string();
            current_top = Some(key.clone());
            current_job = None;
            top_sections.entry(key).or_default().push(line);
        } else {
            if let Some(ref top) = current_top {
                top_sections.entry(top.clone()).or_default().push(line);
                if top == "jobs" && indent == 2 {
                    let key = clean_trimmed
                        .split(':')
                        .next()
                        .expect("job key")
                        .trim()
                        .to_string();
                    current_job = Some(key.clone());
                    job_sections.entry(key).or_default().push(line);
                } else if top == "jobs" && indent > 2 {
                    if let Some(ref job) = current_job {
                        job_sections.entry(job.clone()).or_default().push(line);
                    }
                }
            }
        }
    }

    let top_map = top_sections
        .into_iter()
        .map(|(k, v)| (k, v.join("\n")))
        .collect();
    let job_map = job_sections
        .into_iter()
        .map(|(k, v)| (k, v.join("\n")))
        .collect();
    (top_map, job_map)
}

#[test]
fn release_workflow_exists_and_has_valid_yaml_structure() {
    let yaml = read_workflow();
    let (top, jobs) = parse_and_validate_workflow_yaml(&yaml);

    assert!(top.contains_key("name"), "missing top-level `name`");
    assert!(top.contains_key("on"), "missing top-level `on`");
    assert!(top.contains_key("jobs"), "missing top-level `jobs`");

    let on_block = &top["on"];
    assert!(on_block.contains("push:"), "`on` must contain `push:`");
    assert!(on_block.contains("tags:"), "`on.push` must contain `tags:`");
    assert!(
        on_block.contains("'v*'") || on_block.contains("\"v*\""),
        "`on.push.tags` must trigger on `'v*'`"
    );
    assert!(
        on_block.contains("workflow_dispatch:"),
        "`on` must allow manual `workflow_dispatch:`"
    );

    assert!(
        jobs.contains_key("build-windows"),
        "jobs must define `build-windows`"
    );
    assert!(
        jobs.contains_key("build-linux"),
        "jobs must define `build-linux`"
    );
    assert!(jobs.contains_key("release"), "jobs must define `release`");
}

#[test]
fn release_workflow_windows_job_configures_gnu_mingw_self_contained_build() {
    let yaml = read_workflow();
    let (_top, jobs) = parse_and_validate_workflow_yaml(&yaml);
    let win = &jobs["build-windows"];

    assert!(
        win.contains("runs-on: windows-latest"),
        "build-windows must run on windows-latest"
    );
    assert!(
        win.contains("uses: actions/checkout@v4"),
        "build-windows must check out repo with actions/checkout@v4"
    );
    assert!(
        win.contains("uses: dtolnay/rust-toolchain@stable"),
        "build-windows must install stable Rust toolchain"
    );
    assert!(
        win.contains("targets: x86_64-pc-windows-gnu"),
        "build-windows must target x86_64-pc-windows-gnu"
    );
    assert!(
        win.contains("uses: msys2/setup-msys2@v2"),
        "build-windows must set up MSYS2 via msys2/setup-msys2@v2"
    );
    assert!(
        win.contains("msystem: MINGW64"),
        "build-windows MSYS2 must use msystem: MINGW64"
    );
    assert!(
        win.contains("mingw-w64-x86_64-gcc") && win.contains("mingw-w64-x86_64-binutils"),
        "build-windows must install mingw-w64-x86_64-gcc and mingw-w64-x86_64-binutils (for gcc + windres)"
    );
    assert!(
        win.contains("-C link-self-contained=yes") && win.contains("-D warnings"),
        "build-windows must set RUSTFLAGS with -C link-self-contained=yes and -D warnings"
    );
    assert!(
        win.contains("cargo test --target x86_64-pc-windows-gnu --release -- --skip perf_4k_composite_rect_bit_exact_and_fast"),
        "build-windows must run release cargo test skipping perf_4k timing assertion"
    );
    assert!(
        win.contains("cargo build --release --target x86_64-pc-windows-gnu"),
        "build-windows must build release binary for x86_64-pc-windows-gnu"
    );
    assert!(
        win.contains("Compress-Archive")
            && win.contains("target/x86_64-pc-windows-gnu/release/pbrbuddy.exe")
            && win.contains("README.md")
            && win.contains("LICENSE")
            && win.contains("dist/pbrbuddy-windows-x86_64.zip"),
        "build-windows must package pbrbuddy.exe, README.md, and LICENSE into dist/pbrbuddy-windows-x86_64.zip"
    );
    assert!(
        win.contains("uses: actions/upload-artifact@v4"),
        "build-windows must upload artifact via actions/upload-artifact@v4"
    );
}

#[test]
fn release_workflow_linux_job_installs_gui_gl_deps_and_packages_tarball() {
    let yaml = read_workflow();
    let (_top, jobs) = parse_and_validate_workflow_yaml(&yaml);
    let linux = &jobs["build-linux"];

    assert!(
        linux.contains("runs-on: ubuntu-latest"),
        "build-linux must run on ubuntu-latest"
    );
    assert!(
        linux.contains("uses: actions/checkout@v4"),
        "build-linux must check out repo with actions/checkout@v4"
    );
    for pkg in [
        "pkg-config",
        "libgtk-3-dev",
        "libxkbcommon-dev",
        "libxkbcommon-x11-dev",
        "libwayland-dev",
        "libx11-dev",
        "libxrandr-dev",
        "libxi-dev",
        "libxcursor-dev",
        "libgl1-mesa-dev",
        "libxcb-render0-dev",
        "libxcb-shape0-dev",
        "libxcb-xfixes0-dev",
    ] {
        assert!(
            linux.contains(pkg),
            "build-linux must install system package `{pkg}`"
        );
    }
    assert!(
        linux.contains("uses: dtolnay/rust-toolchain@stable"),
        "build-linux must install stable Rust toolchain"
    );
    assert!(
        linux.contains("RUSTFLAGS: \"-D warnings\"") || linux.contains("RUSTFLAGS: '-D warnings'"),
        "build-linux must enforce RUSTFLAGS=-D warnings"
    );
    assert!(
        linux.contains("cargo test --release --no-fail-fast -- --skip perf_4k_composite_rect_bit_exact_and_fast"),
        "build-linux must run release cargo test skipping perf_4k timing assertion"
    );
    assert!(
        linux.contains("cargo build --release"),
        "build-linux must build release binary"
    );
    assert!(
        linux.contains("target/release/pbrbuddy")
            && linux.contains("README.md")
            && linux.contains("LICENSE")
            && linux.contains("dist/pbrbuddy-linux-x86_64.tar.gz"),
        "build-linux must package pbrbuddy, README.md, and LICENSE into dist/pbrbuddy-linux-x86_64.tar.gz"
    );
    assert!(
        linux.contains("uses: actions/upload-artifact@v4"),
        "build-linux must upload artifact via actions/upload-artifact@v4"
    );
}

#[test]
fn release_workflow_release_job_publishes_both_archives_on_version_tags() {
    let yaml = read_workflow();
    let (_top, jobs) = parse_and_validate_workflow_yaml(&yaml);
    let release = &jobs["release"];

    assert!(
        release.contains("needs: [build-windows, build-linux]"),
        "release job must depend on [build-windows, build-linux]"
    );
    assert!(
        release.contains("startsWith(github.ref, 'refs/tags/v')"),
        "release job must guard execution on version tags"
    );
    assert!(
        release.contains("permissions:") && release.contains("contents: write"),
        "release job must request contents: write permission"
    );
    assert!(
        release.contains("uses: actions/download-artifact@v4"),
        "release job must download artifacts using actions/download-artifact@v4"
    );
    assert!(
        release.contains("uses: softprops/action-gh-release@v2"),
        "release job must publish via softprops/action-gh-release@v2"
    );
    assert!(
        release.contains("dist/pbrbuddy-windows-x86_64.zip")
            && release.contains("dist/pbrbuddy-linux-x86_64.tar.gz"),
        "release job must attach both Windows and Linux release archives"
    );
}

#[test]
fn release_workflow_paths_match_repository_files() {
    let root = repo_root();
    assert!(root.join("README.md").is_file(), "README.md must exist");
    assert!(root.join("LICENSE").is_file(), "LICENSE must exist");

    let cargo_toml =
        fs::read_to_string(root.join("Cargo.toml")).expect("Cargo.toml should exist");
    assert!(
        cargo_toml.contains("name = \"pbrbuddy\""),
        "Cargo.toml package name should remain pbrbuddy"
    );

    let cargo_cfg = fs::read_to_string(root.join(".cargo/config.toml"))
        .expect(".cargo/config.toml should exist");
    assert!(
        cargo_cfg.contains("[target.x86_64-pc-windows-gnu]")
            && cargo_cfg.contains("linker = \"gcc\""),
        ".cargo/config.toml should configure x86_64-pc-windows-gnu linker = gcc"
    );

    let build_rs = fs::read_to_string(root.join("build.rs")).expect("build.rs should exist");
    assert!(
        build_rs.contains("windres"),
        "build.rs should reference windres for Windows icon embedding"
    );
}

#[test]
fn release_workflow_passes_pyyaml_if_installed() {
    let yaml = read_workflow();
    let py = ["python3", "python"].into_iter().find_map(|bin| {
        let out = Command::new(bin)
            .args(["-c", "import yaml"])
            .output()
            .ok()?;
        if out.status.success() {
            Some(bin)
        } else {
            None
        }
    });

    let Some(python_bin) = py else {
        // PyYAML not installed in local environment; pure-Rust structural validation covers all checks.
        return;
    };

    let script = r#"
import sys, yaml
doc = yaml.safe_load(sys.stdin.read())
assert isinstance(doc, dict)
assert 'name' in doc and 'jobs' in doc
on_cfg = doc.get('on') if 'on' in doc else doc.get(True)
assert isinstance(on_cfg, dict)
assert 'v*' in on_cfg['push']['tags']
assert 'workflow_dispatch' in on_cfg
assert set(['build-windows', 'build-linux', 'release']).issubset(doc['jobs'].keys())
"#;

    let mut child = Command::new(python_bin)
        .args(["-c", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python with PyYAML");

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(yaml.as_bytes())
            .expect("write workflow YAML to python stdin");
    }
    let output = child.wait_with_output().expect("wait for python");
    assert!(
        output.status.success(),
        "PyYAML validation failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
