use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use crate::types::{ControlAction, ControlBindings, KeyBinding};

impl ControlBindings {
    /// Resolves the controls config path given optional OS environment variables and exe directory.
    pub fn resolve_config_path(
        appdata: Option<&OsStr>,
        xdg_config: Option<&OsStr>,
        home: Option<&OsStr>,
        exe_dir: Option<&Path>,
    ) -> PathBuf {
        if let Some(appdata) = appdata.filter(|s| !s.is_empty()) {
            return PathBuf::from(appdata).join("PBRBuddy").join("controls.json");
        }
        if let Some(xdg) = xdg_config.filter(|s| !s.is_empty()) {
            return PathBuf::from(xdg).join("PBRBuddy").join("controls.json");
        }
        if let Some(home) = home.filter(|s| !s.is_empty()) {
            return PathBuf::from(home)
                .join(".config")
                .join("PBRBuddy")
                .join("controls.json");
        }
        if let Some(dir) = exe_dir.filter(|p| !p.as_os_str().is_empty()) {
            return dir.join("controls.json");
        }
        PathBuf::from("controls.json")
    }

    /// Returns the default OS config path (`%APPDATA%\PBRBuddy\controls.json` on Windows,
    /// `$XDG_CONFIG_HOME/PBRBuddy/controls.json` or `$HOME/.config/PBRBuddy/controls.json`
    /// on Unix, falling back to the executable directory or `./controls.json`).
    pub fn default_config_path() -> PathBuf {
        let exe = std::env::current_exe().ok();
        let exe_dir = exe.as_deref().and_then(|p| p.parent());
        Self::resolve_config_path(
            std::env::var_os("APPDATA").as_deref(),
            std::env::var_os("XDG_CONFIG_HOME").as_deref(),
            std::env::var_os("HOME").as_deref(),
            exe_dir,
        )
    }

    /// Returns the `KeyBinding` currently assigned to `action`.
    pub fn binding_for(&self, action: ControlAction) -> KeyBinding {
        self.bindings
            .get(&action)
            .copied()
            .unwrap_or_else(|| Self::default().bindings[&action])
    }

    /// Returns the first matching `ControlAction` for `binding`, if any.
    pub fn action_for_key(&self, binding: KeyBinding) -> Option<ControlAction> {
        self.bindings
            .iter()
            .find_map(|(&act, &kb)| if kb == binding { Some(act) } else { None })
    }

    /// Returns all `ControlAction`s currently bound to `binding`.
    pub fn actions_for_key(&self, binding: KeyBinding) -> Vec<ControlAction> {
        self.bindings
            .iter()
            .filter_map(|(&act, &kb)| if kb == binding { Some(act) } else { None })
            .collect()
    }

    /// Rebinds `action` to `binding`. If `binding` is already assigned to another
    /// action `other != action`, swaps `other` to `action`'s previous binding so no
    /// silent collision remains.
    pub fn rebind(&mut self, action: ControlAction, binding: KeyBinding) {
        let prev = self.binding_for(action);
        if prev == binding {
            self.bindings.insert(action, binding);
            return;
        }

        let conflicts: Vec<ControlAction> = self
            .bindings
            .iter()
            .filter_map(|(&other, &kb)| {
                if other != action && kb == binding {
                    Some(other)
                } else {
                    None
                }
            })
            .collect();

        for other in conflicts {
            self.bindings.insert(other, prev);
        }
        self.bindings.insert(action, binding);
    }

    /// Resets all control bindings to factory defaults.
    pub fn reset_to_defaults(&mut self) {
        *self = Self::default();
    }

    /// Fills any missing `ControlAction` entries with factory default bindings.
    pub fn fill_missing_defaults(&mut self) {
        let defaults = Self::default();
        for (act, kb) in defaults.bindings {
            self.bindings.entry(act).or_insert(kb);
        }
    }

    /// Saves the bindings as pretty JSON atomically to `path`, creating parent directories
    /// if needed and cleaning up any temporary file on failure.
    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "Failed to create config directory '{}': {e}",
                        parent.display()
                    )
                })?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize controls: {e}"))?;

        let tmp_path = sibling_temp_path(path);
        {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp_path).map_err(|e| {
                format!(
                    "Failed to create temp controls file '{}': {e}",
                    tmp_path.display()
                )
            })?;
            if let Err(e) = file.write_all(json.as_bytes()).and_then(|()| file.flush()) {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(format!(
                    "Failed to write temp controls file '{}': {e}",
                    tmp_path.display()
                ));
            }
        }
        if let Err(e) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed to save controls '{}': {e}",
                path.display()
            ));
        }
        Ok(())
    }

    /// Loads bindings from JSON at `path`, filling any missing actions with defaults.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read controls '{}': {e}", path.display()))?;
        let mut loaded: Self = serde_json::from_str(&text)
            .map_err(|e| format!("Failed to parse controls '{}': {e}", path.display()))?;
        loaded.fill_missing_defaults();
        Ok(loaded)
    }
}

fn sibling_temp_path(path: &Path) -> PathBuf {
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = std::process::id();
    let base_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("controls");
    let tmp_name = format!(".{base_name}.{pid}.{seq}.tmp");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::KeyCode;

    #[test]
    fn rebind_swaps_conflicting_action_without_collision() {
        let mut ctrl = ControlBindings::default();
        let old_reset = ctrl.binding_for(ControlAction::ResetCamera);
        let old_nav = ctrl.binding_for(ControlAction::ToggleNavMode);
        assert_ne!(old_reset, old_nav);

        ctrl.rebind(ControlAction::ResetCamera, old_nav);
        assert_eq!(ctrl.binding_for(ControlAction::ResetCamera), old_nav);
        assert_eq!(ctrl.binding_for(ControlAction::ToggleNavMode), old_reset);
    }

    #[test]
    fn save_and_load_round_trip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("nested").join("controls.json");

        let mut ctrl = ControlBindings::default();
        ctrl.rebind(
            ControlAction::Undo,
            KeyBinding::with_mods(KeyCode::U, true, false, false),
        );
        ctrl.save_to_file(&path).expect("save controls");

        let loaded = ControlBindings::load_from_file(&path).expect("load controls");
        assert_eq!(loaded, ctrl);
    }

    #[test]
    fn reset_to_defaults_restores_original_bindings() {
        let mut ctrl = ControlBindings::default();
        ctrl.rebind(ControlAction::ResetCamera, KeyBinding::new(KeyCode::F5));
        assert_ne!(ctrl, ControlBindings::default());
        ctrl.reset_to_defaults();
        assert_eq!(ctrl, ControlBindings::default());
    }

    #[test]
    fn atomic_save_overwrites_and_leaves_no_stray_tmp_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("controls.json");

        let mut ctrl = ControlBindings::default();
        ctrl.save_to_file(&path).expect("initial save");

        ctrl.rebind(ControlAction::ResetCamera, KeyBinding::new(KeyCode::F6));
        ctrl.save_to_file(&path).expect("overwrite save");

        let loaded = ControlBindings::load_from_file(&path).expect("reload");
        assert_eq!(loaded, ctrl);

        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].file_name(), "controls.json");
    }

    #[test]
    fn resolve_controls_path_supports_linux_xdg_and_home_fallback() {
        let exe = Path::new("/usr/bin");
        assert_eq!(
            ControlBindings::resolve_config_path(
                None,
                None,
                Some(OsStr::new("/home/linuxuser")),
                Some(exe),
            ),
            PathBuf::from("/home/linuxuser")
                .join(".config")
                .join("PBRBuddy")
                .join("controls.json")
        );
        assert_eq!(
            ControlBindings::resolve_config_path(
                None,
                Some(OsStr::new("/home/linuxuser/.cfg")),
                Some(OsStr::new("/home/linuxuser")),
                Some(exe),
            ),
            PathBuf::from("/home/linuxuser/.cfg")
                .join("PBRBuddy")
                .join("controls.json")
        );
    }
}
