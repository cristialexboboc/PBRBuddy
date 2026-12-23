use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, Receiver};

use eframe::egui;

use crate::export::{
    export_blender_py_with_options, export_glb_with_options, export_godot_tres_with_options,
    export_texture_set_with_options, resolve_godot_export_prefix, sanitize_asset_name,
    ExportReport, ImageExportFormat,
};
use crate::export_templates::builtin_channel_pack_templates;
use crate::presets::{builtin_material_presets, MaterialPreset};
use crate::project::{save_project, PbrProject};
use crate::theme::{vgui_button, vgui_panel_frame, ThemePalette};
use crate::types::{
    ChannelMask, ChannelPackSource, ChannelPackTemplate, ChannelParams, ChannelSlotSpec,
    DialogPurpose, DialogRequest, DialogResult, ExportOptions, ExportPresetKind, ExportTargetKind,
    GodotCullMode, GodotDiffuseMode, GodotMaterialSettings, GodotShadingMode, GodotSpecularMode,
    GodotTextureFilter, GodotTransparency, MeshData, PbrMaps, ResizeFilter,
};

/// Non-blocking STA file/folder dialog runner.
///
/// Spawns a dedicated background worker thread entering COM STA on Windows so modal
/// Win32 file/folder dialogs never run inside `eframe::App::update` or fail under
/// `RPC_E_CHANGED_MODE`.
#[derive(Default)]
pub struct DialogRunner {
    rx: Option<Receiver<DialogResult>>,
    busy: bool,
    pub dry_run: bool,
    pub recorded_requests: Vec<DialogRequest>,
}

impl DialogRunner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_dry_run() -> Self {
        Self {
            dry_run: true,
            ..Self::default()
        }
    }

    pub fn take_recorded_requests(&mut self) -> Vec<DialogRequest> {
        std::mem::take(&mut self.recorded_requests)
    }

    pub fn is_busy(&self) -> bool {
        self.busy
    }

    pub fn spawn(&mut self, req: DialogRequest, ctx: Option<&egui::Context>) {
        if self.dry_run {
            self.recorded_requests.push(req);
            return;
        }
        if self.busy {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = true;
        let ctx_clone = ctx.cloned();
        std::thread::spawn(move || {
            let outcome = run_dialog_on_worker(&req);
            let _ = tx.send(DialogResult {
                purpose: req.purpose,
                outcome,
            });
            if let Some(c) = ctx_clone {
                c.request_repaint();
            }
        });
    }

    pub fn poll(&mut self) -> Option<DialogResult> {
        let rx = self.rx.as_ref()?;
        match rx.try_recv() {
            Ok(res) => {
                self.busy = false;
                self.rx = None;
                Some(res)
            }
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.busy = false;
                self.rx = None;
                Some(DialogResult {
                    purpose: DialogPurpose::OpenProject,
                    outcome: Err("Dialog worker thread terminated unexpectedly".to_string()),
                })
            }
        }
    }
}

fn run_dialog_on_worker(req: &DialogRequest) -> Result<Option<PathBuf>, String> {
    #[cfg(windows)]
    {
        win32_sta::run_dialog_windows(req)
    }
    #[cfg(not(windows))]
    {
        run_rfd_dialog(req)
    }
}

fn run_rfd_dialog(req: &DialogRequest) -> Result<Option<PathBuf>, String> {
    let mut dlg = rfd::FileDialog::new();
    if !req.title.is_empty() {
        dlg = dlg.set_title(&req.title);
    }
    if let Some(ref dir) = req.default_dir {
        if !dir.as_os_str().is_empty() && dir.exists() {
            dlg = dlg.set_directory(dir);
        }
    }
    if let Some(ref name) = req.default_name {
        if !name.is_empty() {
            dlg = dlg.set_file_name(name);
        }
    }
    for (label, exts) in &req.filters {
        let ext_refs: Vec<&str> = exts.iter().map(String::as_str).collect();
        dlg = dlg.add_filter(label, &ext_refs);
    }

    let picked = if req.pick_folder {
        dlg.pick_folder()
    } else if req.save_dialog {
        dlg.save_file()
    } else {
        dlg.pick_file()
    };
    Ok(picked)
}

#[cfg(windows)]
mod win32_sta {
    use std::ffi::c_void;
    use std::path::{Path, PathBuf};

    use windows_sys::core::{GUID, HRESULT, PCWSTR, PWSTR};
    use windows_sys::Win32::Foundation::{ERROR_CANCELLED, HWND};
    use windows_sys::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE,
    };
    use windows_sys::Win32::UI::Shell::Common::COMDLG_FILTERSPEC;
    use windows_sys::Win32::UI::Shell::{
        FileOpenDialog, SHCreateItemFromParsingName, FDAP, FILEOPENDIALOGOPTIONS,
        FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, SIGDN, SIGDN_FILESYSPATH,
    };

    use super::run_rfd_dialog;
    use crate::types::DialogRequest;

    const IID_IFILEOPENDIALOG: GUID = GUID::from_u128(0xd57c7288_d4ad_4768_be02_9d969532d960);
    const IID_ISHELLITEM: GUID = GUID::from_u128(0x43826d1e_e718_42ee_bc55_a1e261c37bfe);
    const HRESULT_CANCELLED: HRESULT = (0x8007_0000u32 | ERROR_CANCELLED) as i32;

    struct ComStaGuard {
        active: bool,
    }

    impl ComStaGuard {
        fn init() -> Result<Self, String> {
            let hr = unsafe {
                CoInitializeEx(
                    std::ptr::null(),
                    (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32,
                )
            };
            if hr < 0 {
                return Err(format!(
                    "COM STA initialization failed (HRESULT 0x{:08X})",
                    hr as u32
                ));
            }
            Ok(Self { active: true })
        }
    }

    impl Drop for ComStaGuard {
        fn drop(&mut self) {
            if self.active {
                unsafe {
                    CoUninitialize();
                }
            }
        }
    }

    #[repr(C)]
    struct ComInterface<V> {
        vtable: *const V,
    }

    #[repr(C)]
    struct IUnknownV {
        query_interface: unsafe extern "system" fn(
            this: *mut c_void,
            riid: *const GUID,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
        add_ref: unsafe extern "system" fn(this: *mut c_void) -> u32,
        release: unsafe extern "system" fn(this: *mut c_void) -> u32,
    }

    #[repr(C)]
    struct IModalWindowV {
        base: IUnknownV,
        show: unsafe extern "system" fn(this: *mut c_void, hwnd_owner: HWND) -> HRESULT,
    }

    #[repr(C)]
    struct IFileDialogV {
        base: IModalWindowV,
        set_file_types: unsafe extern "system" fn(
            this: *mut c_void,
            c_file_types: u32,
            rg_filter_spec: *const COMDLG_FILTERSPEC,
        ) -> HRESULT,
        set_file_type_index:
            unsafe extern "system" fn(this: *mut c_void, i_file_type: u32) -> HRESULT,
        get_file_type_index:
            unsafe extern "system" fn(this: *mut c_void, pi_file_type: *mut u32) -> HRESULT,
        advise: unsafe extern "system" fn(
            this: *mut c_void,
            pfde: *mut c_void,
            pdw_cookie: *mut u32,
        ) -> HRESULT,
        unadvise: unsafe extern "system" fn(this: *mut c_void, dw_cookie: u32) -> HRESULT,
        set_options:
            unsafe extern "system" fn(this: *mut c_void, fos: FILEOPENDIALOGOPTIONS) -> HRESULT,
        get_options:
            unsafe extern "system" fn(this: *mut c_void, pfos: *mut FILEOPENDIALOGOPTIONS) -> HRESULT,
        set_default_folder:
            unsafe extern "system" fn(this: *mut c_void, psi: *mut c_void) -> HRESULT,
        set_folder: unsafe extern "system" fn(this: *mut c_void, psi: *mut c_void) -> HRESULT,
        get_folder: unsafe extern "system" fn(this: *mut c_void, ppsi: *mut *mut c_void) -> HRESULT,
        get_current_selection:
            unsafe extern "system" fn(this: *mut c_void, ppsi: *mut *mut c_void) -> HRESULT,
        set_file_name: unsafe extern "system" fn(this: *mut c_void, psz_name: PCWSTR) -> HRESULT,
        get_file_name:
            unsafe extern "system" fn(this: *mut c_void, psz_name: *mut PWSTR) -> HRESULT,
        set_title: unsafe extern "system" fn(this: *mut c_void, psz_title: PCWSTR) -> HRESULT,
        set_ok_button_label:
            unsafe extern "system" fn(this: *mut c_void, psz_text: PCWSTR) -> HRESULT,
        set_file_name_label:
            unsafe extern "system" fn(this: *mut c_void, psz_label: PCWSTR) -> HRESULT,
        get_result: unsafe extern "system" fn(this: *mut c_void, ppsi: *mut *mut c_void) -> HRESULT,
        add_place:
            unsafe extern "system" fn(this: *mut c_void, psi: *mut c_void, fdap: FDAP) -> HRESULT,
        set_default_extension:
            unsafe extern "system" fn(this: *mut c_void, psz_default_extension: PCWSTR) -> HRESULT,
        close: unsafe extern "system" fn(this: *mut c_void, hr: HRESULT) -> HRESULT,
        set_client_guid:
            unsafe extern "system" fn(this: *mut c_void, guid: *const GUID) -> HRESULT,
        clear_client_data: unsafe extern "system" fn(this: *mut c_void) -> HRESULT,
        set_filter: unsafe extern "system" fn(this: *mut c_void, p_filter: *mut c_void) -> HRESULT,
    }

    #[repr(C)]
    struct IShellItemV {
        base: IUnknownV,
        bind_to_handler: unsafe extern "system" fn(
            this: *mut c_void,
            pbc: *mut c_void,
            bhid: *const GUID,
            riid: *const GUID,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
        get_parent: unsafe extern "system" fn(this: *mut c_void, ppsi: *mut *mut c_void) -> HRESULT,
        get_display_name: unsafe extern "system" fn(
            this: *mut c_void,
            sigdn_name: SIGDN,
            ppsz_name: *mut PWSTR,
        ) -> HRESULT,
        get_attributes: unsafe extern "system" fn(
            this: *mut c_void,
            sfgao_mask: u32,
            psfgao_attribs: *mut u32,
        ) -> HRESULT,
        compare: unsafe extern "system" fn(
            this: *mut c_void,
            psi: *mut c_void,
            hint: u32,
            pi_order: *mut i32,
        ) -> HRESULT,
    }

    struct ComPtr<V> {
        ptr: *mut ComInterface<V>,
    }

    impl<V> Drop for ComPtr<V> {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let unk = &*self.ptr.cast::<ComInterface<IUnknownV>>();
                    ((*unk.vtable).release)(self.ptr.cast());
                }
            }
        }
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn wide_ptr_to_string(ptr: PWSTR) -> Result<String, String> {
        if ptr.is_null() {
            return Err("Shell returned null display name".to_string());
        }
        let mut len = 0usize;
        while *ptr.add(len) != 0 {
            len += 1;
        }
        let slice = std::slice::from_raw_parts(ptr, len);
        String::from_utf16(slice).map_err(|e| format!("Invalid UTF-16 path from shell: {e}"))
    }

    fn create_shell_item_for_dir(dir: &Path) -> Option<ComPtr<IShellItemV>> {
        if dir.as_os_str().is_empty() || !dir.exists() {
            return None;
        }
        let wide = to_wide_null(&dir.to_string_lossy());
        let mut raw: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            SHCreateItemFromParsingName(wide.as_ptr(), std::ptr::null_mut(), &IID_ISHELLITEM, &mut raw)
        };
        if hr >= 0 && !raw.is_null() {
            Some(ComPtr { ptr: raw.cast() })
        } else {
            None
        }
    }

    fn pick_folder_win32(req: &DialogRequest) -> Result<Option<PathBuf>, String> {
        let mut raw_dialog: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            CoCreateInstance(
                &FileOpenDialog,
                std::ptr::null_mut(),
                CLSCTX_INPROC_SERVER,
                &IID_IFILEOPENDIALOG,
                &mut raw_dialog,
            )
        };
        if hr < 0 || raw_dialog.is_null() {
            return Err(format!(
                "Failed to create Win32 IFileOpenDialog (HRESULT 0x{:08X})",
                hr as u32
            ));
        }

        let dialog = ComPtr {
            ptr: raw_dialog.cast::<ComInterface<IFileDialogV>>(),
        };
        let vtbl = unsafe { &*(*dialog.ptr).vtable };

        let mut opts: FILEOPENDIALOGOPTIONS = 0;
        let hr_get = unsafe { (vtbl.get_options)(dialog.ptr.cast(), &mut opts) };
        if hr_get < 0 {
            return Err(format!(
                "IFileOpenDialog::GetOptions failed (HRESULT 0x{:08X})",
                hr_get as u32
            ));
        }

        let merged_opts = opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST;
        let hr_set = unsafe { (vtbl.set_options)(dialog.ptr.cast(), merged_opts) };
        if hr_set < 0 {
            return Err(format!(
                "IFileOpenDialog::SetOptions failed (HRESULT 0x{:08X})",
                hr_set as u32
            ));
        }

        if !req.title.is_empty() {
            let wide_title = to_wide_null(&req.title);
            let hr_title = unsafe { (vtbl.set_title)(dialog.ptr.cast(), wide_title.as_ptr()) };
            if hr_title < 0 {
                return Err(format!(
                    "IFileOpenDialog::SetTitle failed (HRESULT 0x{:08X})",
                    hr_title as u32
                ));
            }
        }

        if let Some(ref dir) = req.default_dir {
            if let Some(folder_item) = create_shell_item_for_dir(dir) {
                let _ = unsafe { (vtbl.set_folder)(dialog.ptr.cast(), folder_item.ptr.cast()) };
            }
        }

        let hr_show = unsafe { (vtbl.base.show)(dialog.ptr.cast(), std::ptr::null_mut()) };
        if hr_show == HRESULT_CANCELLED {
            return Ok(None);
        }
        if hr_show < 0 {
            return Err(format!(
                "Folder dialog failed (HRESULT 0x{:08X})",
                hr_show as u32
            ));
        }

        let mut raw_item: *mut c_void = std::ptr::null_mut();
        let hr_res = unsafe { (vtbl.get_result)(dialog.ptr.cast(), &mut raw_item) };
        if hr_res < 0 || raw_item.is_null() {
            return Err(format!(
                "IFileOpenDialog::GetResult failed (HRESULT 0x{:08X})",
                hr_res as u32
            ));
        }
        let item = ComPtr {
            ptr: raw_item.cast::<ComInterface<IShellItemV>>(),
        };
        let item_vtbl = unsafe { &*(*item.ptr).vtable };

        let mut pwstr: PWSTR = std::ptr::null_mut();
        let hr_name =
            unsafe { (item_vtbl.get_display_name)(item.ptr.cast(), SIGDN_FILESYSPATH, &mut pwstr) };
        if hr_name < 0 {
            return Err(format!(
                "IShellItem::GetDisplayName failed (HRESULT 0x{:08X})",
                hr_name as u32
            ));
        }
        let path_res = unsafe { wide_ptr_to_string(pwstr) };
        unsafe {
            CoTaskMemFree(pwstr.cast());
        }
        path_res.map(|s| Some(PathBuf::from(s)))
    }

    pub(super) fn run_dialog_windows(req: &DialogRequest) -> Result<Option<PathBuf>, String> {
        let _sta_guard = ComStaGuard::init()?;
        if req.pick_folder {
            pick_folder_win32(req)
        } else {
            run_rfd_dialog(req)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportBannerKind {
    Info,
    Success,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportBanner {
    pub kind: ExportBannerKind,
    pub title: String,
    pub details: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ExportUiState {
    pub export_dir: String,
    pub pending_export: Option<ExportTargetKind>,
    pub banner: Option<ExportBanner>,
    pub last_report: Option<ExportReport>,
    pub show_suffix_editor: bool,
    pub show_godot_settings: bool,
    pub last_export_target: Option<ExportTargetKind>,
    pub pack_template_mode: usize,
    pub custom_pack_template: ChannelPackTemplate,
    pub batch_input_dir: Option<PathBuf>,
    pub batch_output_dir: Option<PathBuf>,
    pub batch_preset_idx: usize,
    pub batch_apply_retro_filters: bool,
    pub batch_export_godot_tres: bool,
    pub batch_last_report: Option<String>,
}

impl Default for ExportUiState {
    fn default() -> Self {
        let slot = |source: ChannelPackSource| ChannelSlotSpec {
            source,
            invert: false,
        };
        Self {
            export_dir: String::new(),
            pending_export: None,
            banner: None,
            last_report: None,
            show_suffix_editor: false,
            show_godot_settings: false,
            last_export_target: None,
            pack_template_mode: 0,
            custom_pack_template: ChannelPackTemplate {
                name: "Custom".to_string(),
                suffix: "_packed".to_string(),
                slots: [
                    slot(ChannelPackSource::Ao),
                    slot(ChannelPackSource::Roughness),
                    slot(ChannelPackSource::Metallic),
                    slot(ChannelPackSource::One),
                ],
                use_alpha: false,
            },
            batch_input_dir: None,
            batch_output_dir: None,
            batch_preset_idx: 0,
            batch_apply_retro_filters: true,
            batch_export_godot_tres: true,
            batch_last_report: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExportUiOutcome {
    pub status_message: Option<String>,
    pub export_dir_changed: Option<PathBuf>,
    pub options_changed: bool,
    pub export_report: Option<ExportReport>,
    pub error: Option<String>,
    pub quick_re_export_requested: bool,
    pub batch_convert_requested: bool,
    pub pack_template_changed: bool,
    pub dialog_request: Option<DialogRequest>,
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

pub fn export_preset_label(preset: ExportPresetKind) -> &'static str {
    match preset {
        ExportPresetKind::Custom => "Custom",
        ExportPresetKind::UnrealEngine => "Unreal Engine (ORM + DX -Y)",
        ExportPresetKind::Godot4 => "Godot 4 (ORM + OGL +Y)",
        ExportPresetKind::UnityUrp => "Unity URP (ORM + OGL +Y)",
        ExportPresetKind::Blender4 => "Blender 4 (ORM + OGL +Y)",
    }
}

pub fn apply_export_preset(options: &mut ExportOptions, preset: ExportPresetKind) {
    options.preset = preset;
    match preset {
        ExportPresetKind::UnrealEngine => {
            options.flip_normal_y_dx = true;
        }
        ExportPresetKind::Godot4 | ExportPresetKind::UnityUrp | ExportPresetKind::Blender4 => {
            options.flip_normal_y_dx = false;
        }
        ExportPresetKind::Custom => {}
    }
}

pub fn open_folder_in_os(dir: &Path) -> Result<(), String> {
    if dir.as_os_str().is_empty() {
        return Err("Export directory is empty".to_string());
    }
    if !dir.exists() {
        return Err(format!("Folder '{}' does not exist", dir.display()));
    }
    if !dir.is_dir() {
        return Err(format!("Path '{}' is not a directory", dir.display()));
    }

    #[cfg(target_os = "windows")]
    let mut cmd = Command::new("explorer");
    #[cfg(target_os = "macos")]
    let mut cmd = Command::new("open");
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let mut cmd = Command::new("xdg-open");

    cmd.arg(dir)
        .spawn()
        .map_err(|e| format!("Failed to open folder '{}': {e}", dir.display()))?;
    Ok(())
}

impl ExportUiState {
    pub fn new(initial_dir: Option<&Path>) -> Self {
        let mut s = Self::default();
        if let Some(dir) = initial_dir {
            if !dir.as_os_str().is_empty() {
                s.export_dir = dir.to_string_lossy().into_owned();
            }
        }
        s
    }

    pub fn export_dir_path(&self) -> Option<PathBuf> {
        let trimmed = self.export_dir.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(PathBuf::from(trimmed))
        }
    }

    pub fn set_export_dir(&mut self, dir: &Path) {
        self.export_dir = dir.to_string_lossy().into_owned();
    }

    pub fn active_pack_template(&self) -> Option<ChannelPackTemplate> {
        match self.pack_template_mode {
            0 => None,
            1..=4 => builtin_channel_pack_templates()
                .get(self.pack_template_mode - 1)
                .cloned(),
            _ => Some(self.custom_pack_template.clone()),
        }
    }

    pub fn sync_pack_template(&self, options: &mut ExportOptions) -> bool {
        let desired = self.active_pack_template();
        if options.pack_template != desired {
            options.pack_template = desired;
            true
        } else {
            false
        }
    }

    fn record_success(&mut self, heading: String, report: ExportReport) -> ExportReport {
        let mut details: Vec<String> = report
            .written_files
            .iter()
            .map(|p| {
                let sz = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                format!("{} ({})", p.display(), format_bytes(sz))
            })
            .collect();
        if !report.skipped_channels.is_empty() {
            details.push(format!(
                "Skipped disabled channels: {}",
                report
                    .skipped_channels
                    .iter()
                    .map(|c| format!("{c:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        self.banner = Some(ExportBanner {
            kind: ExportBannerKind::Success,
            title: format!(
                "{heading} — {} file(s), {}",
                report.written_files.len(),
                format_bytes(report.total_bytes)
            ),
            details,
        });
        self.last_report = Some(report.clone());
        report
    }

    fn record_error(&mut self, err: &str) {
        self.banner = Some(ExportBanner {
            kind: ExportBannerKind::Error,
            title: "Export Failed".to_string(),
            details: vec![err.to_string()],
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_export(
        &mut self,
        kind: ExportTargetKind,
        dir: &Path,
        asset_name: &str,
        maps: &PbrMaps,
        params: &ChannelParams,
        meshes: &[MeshData],
        fmt: ImageExportFormat,
        nearest_filter: bool,
        godot_res_prefix: &str,
        mask: &ChannelMask,
        options: &ExportOptions,
        project_snapshot: Option<&PbrProject>,
    ) -> Result<ExportReport, String> {
        if asset_name.trim().is_empty() {
            let msg = "Asset name cannot be empty".to_string();
            self.record_error(&msg);
            return Err(msg);
        }
        let safe_asset = sanitize_asset_name(asset_name);

        let res: Result<(String, ExportReport), String> = match kind {
            ExportTargetKind::TextureSet => export_texture_set_with_options(
                dir,
                asset_name,
                maps,
                fmt,
                mask,
                options,
            )
            .map(|rep| (format!("Exported Texture Set to '{}'", dir.display()), rep)),

            ExportTargetKind::GodotTres => {
                let mut combined =
                    export_texture_set_with_options(dir, asset_name, maps, fmt, mask, options)?;
                let effective_prefix = resolve_godot_export_prefix(
                    dir,
                    godot_res_prefix,
                    options.godot.auto_detect_paths,
                );
                let tres_path = dir.join(format!("{safe_asset}.tres"));
                let tres_rep = export_godot_tres_with_options(
                    &tres_path,
                    asset_name,
                    params,
                    fmt,
                    nearest_filter,
                    &effective_prefix,
                    mask,
                    options,
                )?;
                combined.written_files.extend(tres_rep.written_files);
                combined.total_bytes = combined.total_bytes.saturating_add(tres_rep.total_bytes);
                Ok((format!("Exported Godot 4 .tres to '{}'", tres_path.display()), combined))
            }

            ExportTargetKind::BlenderPy => {
                let mut combined =
                    export_texture_set_with_options(dir, asset_name, maps, fmt, mask, options)?;
                let py_path = dir.join(format!("{safe_asset}_material.py"));
                let py_rep = export_blender_py_with_options(
                    &py_path,
                    asset_name,
                    params,
                    fmt,
                    nearest_filter,
                    mask,
                    options,
                )?;
                combined.written_files.extend(py_rep.written_files);
                combined.total_bytes = combined.total_bytes.saturating_add(py_rep.total_bytes);
                Ok((format!("Exported Blender 4 .py to '{}'", py_path.display()), combined))
            }

            ExportTargetKind::Glb => {
                let glb_path = dir.join(format!("{safe_asset}.glb"));
                export_glb_with_options(&glb_path, meshes, maps, nearest_filter, mask, options)
                    .map(|rep| (format!("Exported GLB to '{}'", glb_path.display()), rep))
            }

            ExportTargetKind::AllPack => {
                let mut combined =
                    export_texture_set_with_options(dir, asset_name, maps, fmt, mask, options)?;

                let effective_prefix = resolve_godot_export_prefix(
                    dir,
                    godot_res_prefix,
                    options.godot.auto_detect_paths,
                );
                let tres_path = dir.join(format!("{safe_asset}.tres"));
                let tres_rep = export_godot_tres_with_options(
                    &tres_path,
                    asset_name,
                    params,
                    fmt,
                    nearest_filter,
                    &effective_prefix,
                    mask,
                    options,
                )?;
                combined.written_files.extend(tres_rep.written_files);
                combined.total_bytes = combined.total_bytes.saturating_add(tres_rep.total_bytes);

                let py_path = dir.join(format!("{safe_asset}_material.py"));
                let py_rep = export_blender_py_with_options(
                    &py_path,
                    asset_name,
                    params,
                    fmt,
                    nearest_filter,
                    mask,
                    options,
                )?;
                combined.written_files.extend(py_rep.written_files);
                combined.total_bytes = combined.total_bytes.saturating_add(py_rep.total_bytes);

                let glb_path = dir.join(format!("{safe_asset}.glb"));
                let glb_rep = export_glb_with_options(
                    &glb_path,
                    meshes,
                    maps,
                    nearest_filter,
                    mask,
                    options,
                )?;
                combined.written_files.extend(glb_rep.written_files);
                combined.total_bytes = combined.total_bytes.saturating_add(glb_rep.total_bytes);

                if let Some(proj) = project_snapshot {
                    let pbrb_path = dir.join(format!("{safe_asset}.pbrb"));
                    save_project(&pbrb_path, proj)?;
                    let pbrb_bytes = std::fs::metadata(&pbrb_path).map(|m| m.len()).unwrap_or(0);
                    combined.written_files.push(pbrb_path);
                    combined.total_bytes = combined.total_bytes.saturating_add(pbrb_bytes);
                }

                Ok((format!("Exported Full Material Pack to '{}'", dir.display()), combined))
            }
        };

        match res {
            Ok((heading, report)) => {
                self.last_export_target = Some(kind);
                Ok(self.record_success(heading, report))
            }
            Err(err) => {
                self.record_error(&err);
                Err(err)
            }
        }
    }

    pub fn execute_glb_save_as(
        &mut self,
        out_path: &Path,
        meshes: &[MeshData],
        maps: &PbrMaps,
        nearest_filter: bool,
        mask: &ChannelMask,
        options: &ExportOptions,
    ) -> Result<ExportReport, String> {
        match export_glb_with_options(out_path, meshes, maps, nearest_filter, mask, options) {
            Ok(report) => Ok(self.record_success(
                format!("Exported GLB to '{}'", out_path.display()),
                report,
            )),
            Err(err) => {
                self.record_error(&err);
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn request_or_run_export(
        &mut self,
        kind: ExportTargetKind,
        runner: &mut DialogRunner,
        ctx: Option<&egui::Context>,
        asset_name: &str,
        maps: &PbrMaps,
        params: &ChannelParams,
        meshes: &[MeshData],
        fmt: ImageExportFormat,
        nearest_filter: bool,
        godot_res_prefix: &str,
        mask: &ChannelMask,
        options: &ExportOptions,
        project_snapshot: Option<&PbrProject>,
    ) -> ExportUiOutcome {
        let mut outcome = ExportUiOutcome::default();
        if let Some(dir) = self.export_dir_path() {
            match self.execute_export(
                kind,
                &dir,
                asset_name,
                maps,
                params,
                meshes,
                fmt,
                nearest_filter,
                godot_res_prefix,
                mask,
                options,
                project_snapshot,
            ) {
                Ok(rep) => {
                    outcome.status_message = self.banner.as_ref().map(|b| b.title.clone());
                    outcome.export_report = Some(rep);
                }
                Err(e) => {
                    outcome.status_message = Some(format!("Export error: {e}"));
                    outcome.error = Some(e);
                }
            }
        } else {
            self.pending_export = Some(kind);
            self.banner = Some(ExportBanner {
                kind: ExportBannerKind::Info,
                title: "Select an export folder to continue...".to_string(),
                details: Vec::new(),
            });
            outcome.status_message = Some("Choose export folder...".to_string());
            runner.spawn(
                DialogRequest {
                    purpose: DialogPurpose::ExportFolder(kind),
                    title: "Select Export Folder".to_string(),
                    default_dir: None,
                    default_name: None,
                    filters: Vec::new(),
                    pick_folder: true,
                    save_dialog: false,
                },
                ctx,
            );
        }
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_dialog_result(
        &mut self,
        res: DialogResult,
        asset_name: &str,
        maps: &PbrMaps,
        params: &ChannelParams,
        meshes: &[MeshData],
        fmt: ImageExportFormat,
        nearest_filter: bool,
        godot_res_prefix: &str,
        mask: &ChannelMask,
        options: &ExportOptions,
        project_snapshot: Option<&PbrProject>,
    ) -> ExportUiOutcome {
        let mut outcome = ExportUiOutcome::default();
        match res.purpose {
            DialogPurpose::ExportFolder(_purpose_kind) => match res.outcome {
                Ok(Some(dir)) => {
                    self.set_export_dir(&dir);
                    outcome.export_dir_changed = Some(dir.clone());
                    if let Some(pending_kind) = self.pending_export.take() {
                        match self.execute_export(
                            pending_kind,
                            &dir,
                            asset_name,
                            maps,
                            params,
                            meshes,
                            fmt,
                            nearest_filter,
                            godot_res_prefix,
                            mask,
                            options,
                            project_snapshot,
                        ) {
                            Ok(rep) => {
                                outcome.status_message =
                                    self.banner.as_ref().map(|b| b.title.clone());
                                outcome.export_report = Some(rep);
                            }
                            Err(e) => {
                                outcome.status_message = Some(format!("Export error: {e}"));
                                outcome.error = Some(e);
                            }
                        }
                    } else {
                        let msg = format!("Export folder set to '{}'.", dir.display());
                        self.banner = Some(ExportBanner {
                            kind: ExportBannerKind::Info,
                            title: msg.clone(),
                            details: Vec::new(),
                        });
                        outcome.status_message = Some(msg);
                    }
                }
                Ok(None) => {
                    self.pending_export = None;
                    let msg = "Folder selection cancelled.".to_string();
                    self.banner = Some(ExportBanner {
                        kind: ExportBannerKind::Info,
                        title: msg.clone(),
                        details: Vec::new(),
                    });
                    outcome.status_message = Some(msg);
                }
                Err(e) => {
                    self.pending_export = None;
                    let msg = format!("Folder dialog error: {e}");
                    self.record_error(&msg);
                    outcome.status_message = Some(msg.clone());
                    outcome.error = Some(msg);
                }
            },
            DialogPurpose::ExportGlbSaveAs => match res.outcome {
                Ok(Some(path)) => {
                    if let Some(parent) = path.parent() {
                        if !parent.as_os_str().is_empty() && self.export_dir.trim().is_empty() {
                            self.set_export_dir(parent);
                            outcome.export_dir_changed = Some(parent.to_path_buf());
                        }
                    }
                    match self.execute_glb_save_as(
                        &path,
                        meshes,
                        maps,
                        nearest_filter,
                        mask,
                        options,
                    ) {
                        Ok(rep) => {
                            outcome.status_message = self.banner.as_ref().map(|b| b.title.clone());
                            outcome.export_report = Some(rep);
                        }
                        Err(e) => {
                            outcome.status_message = Some(format!("GLB export error: {e}"));
                            outcome.error = Some(e);
                        }
                    }
                }
                Ok(None) => {
                    let msg = "GLB Save As cancelled.".to_string();
                    self.banner = Some(ExportBanner {
                        kind: ExportBannerKind::Info,
                        title: msg.clone(),
                        details: Vec::new(),
                    });
                    outcome.status_message = Some(msg);
                }
                Err(e) => {
                    let msg = format!("GLB Save As dialog error: {e}");
                    self.record_error(&msg);
                    outcome.status_message = Some(msg.clone());
                    outcome.error = Some(msg);
                }
            },
            DialogPurpose::BatchConvertInput => {
                if let Ok(Some(dir)) = res.outcome {
                    self.batch_input_dir = Some(dir);
                }
            }
            DialogPurpose::BatchConvertOutput => {
                if let Ok(Some(dir)) = res.outcome {
                    self.batch_output_dir = Some(dir);
                }
            }
            _ => {}
        }
        outcome
    }
}

fn merge_outcomes(dst: &mut ExportUiOutcome, src: ExportUiOutcome) {
    if src.status_message.is_some() {
        dst.status_message = src.status_message;
    }
    if src.export_dir_changed.is_some() {
        dst.export_dir_changed = src.export_dir_changed;
    }
    dst.options_changed |= src.options_changed;
    if src.export_report.is_some() {
        dst.export_report = src.export_report;
    }
    if src.error.is_some() {
        dst.error = src.error;
    }
    dst.quick_re_export_requested |= src.quick_re_export_requested;
    dst.batch_convert_requested |= src.batch_convert_requested;
    dst.pack_template_changed |= src.pack_template_changed;
    if src.dialog_request.is_some() {
        dst.dialog_request = src.dialog_request;
    }
}

fn channel_pack_source_label(src: ChannelPackSource) -> &'static str {
    match src {
        ChannelPackSource::One => "1.0 (White)",
        ChannelPackSource::Zero => "0.0 (Black)",
        ChannelPackSource::Ao => "AO",
        ChannelPackSource::Roughness => "Roughness",
        ChannelPackSource::Smoothness => "Smoothness (1-R)",
        ChannelPackSource::Metallic => "Metallic",
        ChannelPackSource::Height => "Height",
        ChannelPackSource::DiffuseAlpha => "Diffuse Alpha",
    }
}

const ALL_PACK_SOURCES: [ChannelPackSource; 8] = [
    ChannelPackSource::One,
    ChannelPackSource::Zero,
    ChannelPackSource::Ao,
    ChannelPackSource::Roughness,
    ChannelPackSource::Smoothness,
    ChannelPackSource::Metallic,
    ChannelPackSource::Height,
    ChannelPackSource::DiffuseAlpha,
];

fn pack_template_mode_label(mode: usize, templates: &[ChannelPackTemplate]) -> String {
    match mode {
        0 => "Default ORM".to_string(),
        1..=4 => templates
            .get(mode - 1)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| "Custom".to_string()),
        _ => "Custom".to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn render_export_tab(
    ui: &mut egui::Ui,
    state: &mut ExportUiState,
    runner: &mut DialogRunner,
    asset_name: &mut String,
    godot_res_prefix: &mut String,
    export_format: &mut ImageExportFormat,
    nearest_filter: bool,
    options: &mut ExportOptions,
    mask: &ChannelMask,
    maps: &PbrMaps,
    params: &ChannelParams,
    meshes: &[MeshData],
    project_snapshot: Option<&PbrProject>,
    pal: &ThemePalette,
) -> ExportUiOutcome {
    let presets = builtin_material_presets();
    render_export_tab_ex(
        ui,
        state,
        runner,
        asset_name,
        godot_res_prefix,
        export_format,
        nearest_filter,
        options,
        mask,
        maps,
        params,
        meshes,
        project_snapshot,
        &presets,
        pal,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn render_export_tab_ex(
    ui: &mut egui::Ui,
    state: &mut ExportUiState,
    runner: &mut DialogRunner,
    asset_name: &mut String,
    godot_res_prefix: &mut String,
    export_format: &mut ImageExportFormat,
    nearest_filter: bool,
    options: &mut ExportOptions,
    mask: &ChannelMask,
    maps: &PbrMaps,
    params: &ChannelParams,
    meshes: &[MeshData],
    project_snapshot: Option<&PbrProject>,
    presets: &[MaterialPreset],
    pal: &ThemePalette,
) -> ExportUiOutcome {
    let mut outcome = ExportUiOutcome::default();

    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("EXPORT TARGET & PRESET")
                .strong()
                .color(pal.accent),
        );

        ui.horizontal_wrapped(|ui| {
            ui.label("Asset Name:");
            ui.text_edit_singleline(asset_name);
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Godot Prefix:");
            ui.text_edit_singleline(godot_res_prefix);
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Format:");
            let fmt_lbl = match *export_format {
                ImageExportFormat::Png => "PNG",
                ImageExportFormat::Jpg => "JPG",
                ImageExportFormat::Bmp => "BMP",
                ImageExportFormat::Tga => "TGA",
            };
            egui::ComboBox::from_id_salt("export_format_combo")
                .selected_text(fmt_lbl)
                .width(64.0)
                .show_ui(ui, |ui| {
                    for (fmt, lbl) in [
                        (ImageExportFormat::Png, "PNG"),
                        (ImageExportFormat::Jpg, "JPG"),
                        (ImageExportFormat::Bmp, "BMP"),
                        (ImageExportFormat::Tga, "TGA"),
                    ] {
                        ui.selectable_value(export_format, fmt, lbl);
                    }
                });

            ui.label("Preset:");
            egui::ComboBox::from_id_salt("export_preset_combo")
                .selected_text(export_preset_label(options.preset))
                .show_ui(ui, |ui| {
                    for preset in [
                        ExportPresetKind::Custom,
                        ExportPresetKind::UnrealEngine,
                        ExportPresetKind::Godot4,
                        ExportPresetKind::UnityUrp,
                        ExportPresetKind::Blender4,
                    ] {
                        if ui
                            .selectable_label(
                                options.preset == preset,
                                export_preset_label(preset),
                            )
                            .clicked()
                        {
                            apply_export_preset(options, preset);
                            outcome.options_changed = true;
                        }
                    }
                });
        });

        if ui
            .checkbox(
                &mut options.flip_normal_y_dx,
                "Flip Normal Y (DirectX -Y) on Export",
            )
            .changed()
        {
            options.preset = ExportPresetKind::Custom;
            outcome.options_changed = true;
        }

        ui.horizontal_wrapped(|ui| {
            ui.label("Resolution:");
            let res_lbl = match options.resolution {
                None => format!("Source ({}x{})", maps.width, maps.height),
                Some((rw, rh)) => format!("{rw}x{rh}"),
            };
            egui::ComboBox::from_id_salt("export_resolution_combo")
                .selected_text(res_lbl)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(
                            options.resolution.is_none(),
                            format!("Source ({}x{})", maps.width, maps.height),
                        )
                        .clicked()
                    {
                        options.resolution = None;
                        outcome.options_changed = true;
                    }
                    for sz in [128u32, 256, 512, 1024, 2048, 4096] {
                        let active = options.resolution == Some((sz, sz));
                        if ui.selectable_label(active, format!("{sz}x{sz}")).clicked() {
                            options.resolution = Some((sz, sz));
                            outcome.options_changed = true;
                        }
                    }
                });
        });

        if let Some((mut rw, mut rh)) = options.resolution {
            ui.horizontal_wrapped(|ui| {
                ui.label("Custom Size:");
                let mut changed = ui
                    .add(egui::DragValue::new(&mut rw).range(1..=4096).suffix(" w"))
                    .changed();
                changed |= ui
                    .add(egui::DragValue::new(&mut rh).range(1..=4096).suffix(" h"))
                    .changed();
                if changed {
                    options.resolution = Some((rw.clamp(1, 4096), rh.clamp(1, 4096)));
                    outcome.options_changed = true;
                }

                if vgui_button(
                    ui,
                    "Nearest",
                    options.resize_filter == ResizeFilter::Nearest,
                    pal,
                )
                .clicked()
                {
                    options.resize_filter = ResizeFilter::Nearest;
                    outcome.options_changed = true;
                }
                if vgui_button(
                    ui,
                    "Bilinear",
                    options.resize_filter == ResizeFilter::Bilinear,
                    pal,
                )
                .clicked()
                {
                    options.resize_filter = ResizeFilter::Bilinear;
                    outcome.options_changed = true;
                }
            });
        }

        ui.horizontal_wrapped(|ui| {
            let enabled_count = [
                mask.diffuse,
                mask.height,
                mask.normal,
                mask.roughness,
                mask.metallic,
                mask.ao,
                mask.emission,
            ]
            .into_iter()
            .filter(|&b| b)
            .count();
            let ch_color = if enabled_count == 0 {
                pal.danger
            } else if enabled_count < 7 {
                pal.accent
            } else {
                pal.ok
            };
            ui.label(
                egui::RichText::new(format!("Active Channels: {enabled_count}/7"))
                    .small()
                    .color(ch_color),
            );
            if vgui_button(ui, "Channel Suffixes...", state.show_suffix_editor, pal).clicked() {
                state.show_suffix_editor = !state.show_suffix_editor;
            }
            if vgui_button(ui, "Godot 4.x Material...", state.show_godot_settings, pal).clicked() {
                state.show_godot_settings = !state.show_godot_settings;
            }
        });

        if state.show_godot_settings {
            ui.indent("export_godot_settings", |ui| {
                let g = &mut options.godot;
                let mut changed = false;

                ui.horizontal_wrapped(|ui| {
                    ui.label("Presets:");
                    if vgui_button(ui, "Standard PBR", false, pal).clicked() {
                        *g = GodotMaterialSettings::default();
                        changed = true;
                    }
                    if vgui_button(ui, "PS1 Retro", false, pal).clicked() {
                        *g = GodotMaterialSettings {
                            shading_mode: GodotShadingMode::PerVertex,
                            diffuse_mode: GodotDiffuseMode::Lambert,
                            specular_mode: GodotSpecularMode::Disabled,
                            texture_filter_override: Some(GodotTextureFilter::Nearest),
                            ..GodotMaterialSettings::default()
                        };
                        changed = true;
                    }
                    if vgui_button(ui, "Foliage Cutout", false, pal).clicked() {
                        *g = GodotMaterialSettings {
                            cull_mode: GodotCullMode::Disabled,
                            transparency: GodotTransparency::AlphaScissor,
                            alpha_scissor_threshold: 0.5,
                            ..GodotMaterialSettings::default()
                        };
                        changed = true;
                    }
                    if vgui_button(ui, "Parallax Relief", false, pal).clicked() {
                        *g = GodotMaterialSettings {
                            heightmap_enabled: true,
                            heightmap_scale: 5.0,
                            heightmap_deep_parallax: true,
                            ..GodotMaterialSettings::default()
                        };
                        changed = true;
                    }
                });

                changed |= ui
                    .checkbox(&mut g.use_packed_orm, "Pack ORM Texture (vs Separate Maps)")
                    .changed();
                changed |= ui
                    .checkbox(
                        &mut g.auto_detect_paths,
                        "Auto-detect Godot res:// / Relative Paths",
                    )
                    .on_hover_text(
                        "Automatically uses the exact res:// path if exporting inside a Godot project, or portable relative sibling paths otherwise.",
                    )
                    .changed();
                if g.auto_detect_paths {
                    let active_hint = match state.export_dir_path() {
                        Some(dir) => {
                            let resolved =
                                resolve_godot_export_prefix(&dir, godot_res_prefix, true);
                            if resolved.is_empty() {
                                "Active path: relative sibling files (portable folder)"
                                    .to_string()
                            } else {
                                format!("Active path: {resolved}/")
                            }
                        }
                        None => "Active path: auto on export (res:// if inside Godot project, else relative)"
                            .to_string(),
                    };
                    ui.label(
                        egui::RichText::new(active_hint)
                            .small()
                            .color(pal.text_muted),
                    );
                }

                ui.horizontal_wrapped(|ui| {
                    ui.label("Shading:");
                    egui::ComboBox::from_id_salt("godot_shading_combo")
                        .selected_text(format!("{:?}", g.shading_mode))
                        .show_ui(ui, |ui| {
                            for m in [
                                GodotShadingMode::PerPixel,
                                GodotShadingMode::PerVertex,
                                GodotShadingMode::Unshaded,
                            ] {
                                if ui.selectable_label(g.shading_mode == m, format!("{m:?}")).clicked() {
                                    g.shading_mode = m;
                                    changed = true;
                                }
                            }
                        });

                    ui.label("Cull:");
                    egui::ComboBox::from_id_salt("godot_cull_combo")
                        .selected_text(format!("{:?}", g.cull_mode))
                        .show_ui(ui, |ui| {
                            for c in [
                                GodotCullMode::Back,
                                GodotCullMode::Front,
                                GodotCullMode::Disabled,
                            ] {
                                if ui.selectable_label(g.cull_mode == c, format!("{c:?}")).clicked() {
                                    g.cull_mode = c;
                                    changed = true;
                                }
                            }
                        });
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Transparency:");
                    egui::ComboBox::from_id_salt("godot_transp_combo")
                        .selected_text(format!("{:?}", g.transparency))
                        .show_ui(ui, |ui| {
                            for t in [
                                GodotTransparency::Disabled,
                                GodotTransparency::Alpha,
                                GodotTransparency::AlphaScissor,
                                GodotTransparency::AlphaHash,
                            ] {
                                if ui.selectable_label(g.transparency == t, format!("{t:?}")).clicked() {
                                    g.transparency = t;
                                    changed = true;
                                }
                            }
                        });
                    if g.transparency == GodotTransparency::AlphaScissor {
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut g.alpha_scissor_threshold, 0.0..=1.0)
                                    .text("Scissor"),
                            )
                            .changed();
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Diffuse:");
                    egui::ComboBox::from_id_salt("godot_diff_combo")
                        .selected_text(format!("{:?}", g.diffuse_mode))
                        .show_ui(ui, |ui| {
                            for d in [
                                GodotDiffuseMode::Burley,
                                GodotDiffuseMode::Lambert,
                                GodotDiffuseMode::LambertWrap,
                                GodotDiffuseMode::Toon,
                            ] {
                                if ui.selectable_label(g.diffuse_mode == d, format!("{d:?}")).clicked() {
                                    g.diffuse_mode = d;
                                    changed = true;
                                }
                            }
                        });
                    ui.label("Specular:");
                    egui::ComboBox::from_id_salt("godot_spec_combo")
                        .selected_text(format!("{:?}", g.specular_mode))
                        .show_ui(ui, |ui| {
                            for s in [
                                GodotSpecularMode::SchlickGgx,
                                GodotSpecularMode::Toon,
                                GodotSpecularMode::Disabled,
                            ] {
                                if ui.selectable_label(g.specular_mode == s, format!("{s:?}")).clicked() {
                                    g.specular_mode = s;
                                    changed = true;
                                }
                            }
                        });
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Filter:");
                    let flt_lbl = match g.texture_filter_override {
                        None => "Auto (Viewport)",
                        Some(GodotTextureFilter::Nearest) => "Nearest",
                        Some(GodotTextureFilter::Linear) => "Linear",
                        Some(GodotTextureFilter::NearestMipmap) => "NearestMipmap",
                        Some(GodotTextureFilter::LinearMipmap) => "LinearMipmap",
                        Some(GodotTextureFilter::NearestMipmapAniso) => "NearestAniso",
                        Some(GodotTextureFilter::LinearMipmapAniso) => "LinearAniso",
                    };
                    egui::ComboBox::from_id_salt("godot_filter_combo")
                        .selected_text(flt_lbl)
                        .show_ui(ui, |ui| {
                            for (opt, lbl) in [
                                (None, "Auto (Viewport)"),
                                (Some(GodotTextureFilter::Nearest), "Nearest"),
                                (Some(GodotTextureFilter::Linear), "Linear"),
                                (Some(GodotTextureFilter::NearestMipmap), "NearestMipmap"),
                                (Some(GodotTextureFilter::LinearMipmap), "LinearMipmap"),
                                (Some(GodotTextureFilter::NearestMipmapAniso), "NearestAniso"),
                                (Some(GodotTextureFilter::LinearMipmapAniso), "LinearAniso"),
                            ] {
                                if ui
                                    .selectable_label(g.texture_filter_override == opt, lbl)
                                    .clicked()
                                {
                                    g.texture_filter_override = opt;
                                    changed = true;
                                }
                            }
                        });
                    changed |= ui.checkbox(&mut g.texture_repeat, "Repeat").changed();
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("UV1 Scale:");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut g.uv1_scale[0])
                                .speed(0.05)
                                .range(0.05..=64.0)
                                .prefix("X "),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut g.uv1_scale[1])
                                .speed(0.05)
                                .range(0.05..=64.0)
                                .prefix("Y "),
                        )
                        .changed();
                    changed |= ui.checkbox(&mut g.uv1_triplanar, "Triplanar").changed();
                    if g.uv1_triplanar {
                        changed |= ui
                            .checkbox(&mut g.uv1_world_triplanar, "World")
                            .changed();
                    }
                });

                changed |= ui
                    .checkbox(&mut g.heightmap_enabled, "Heightmap Parallax (uses Height map)")
                    .changed();
                if g.heightmap_enabled {
                    ui.horizontal_wrapped(|ui| {
                        changed |= ui
                            .add(egui::Slider::new(&mut g.heightmap_scale, 0.0..=20.0).text("Scale"))
                            .changed();
                        changed |= ui
                            .checkbox(&mut g.heightmap_deep_parallax, "Deep Parallax")
                            .changed();
                    });
                }

                changed |= ui
                    .add(egui::Slider::new(&mut g.ao_light_affect, 0.0..=1.0).text("AO Light Affect"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.metallic_specular, 0.0..=1.0).text("Specular"))
                    .changed();

                ui.horizontal_wrapped(|ui| {
                    changed |= ui
                        .checkbox(&mut g.vertex_color_use_as_albedo, "Vertex Color Albedo")
                        .changed();
                    changed |= ui.checkbox(&mut g.disable_fog, "No Fog").changed();
                    changed |= ui
                        .checkbox(&mut g.disable_ambient_light, "No Ambient")
                        .changed();
                });

                if changed {
                    g.sanitize_finite();
                    outcome.options_changed = true;
                }
            });
        }

        if state.show_suffix_editor {
            ui.indent("export_suffix_editor", |ui| {
                let mut changed = false;
                egui::Grid::new("export_suffix_grid")
                    .num_columns(2)
                    .spacing(egui::Vec2::new(6.0, 2.0))
                    .show(ui, |ui| {
                        for (lbl, field) in [
                            ("Diffuse:", &mut options.suffixes.diffuse),
                            ("ORM:", &mut options.suffixes.orm),
                            ("Normal:", &mut options.suffixes.normal),
                            ("Height:", &mut options.suffixes.height),
                            ("Roughness:", &mut options.suffixes.roughness),
                            ("Metallic:", &mut options.suffixes.metallic),
                            ("AO:", &mut options.suffixes.ao),
                            ("Emission:", &mut options.suffixes.emission),
                        ] {
                            ui.label(lbl);
                            changed |= ui.text_edit_singleline(field).changed();
                            ui.end_row();
                        }
                    });
                if changed {
                    outcome.options_changed = true;
                }
            });
        }

        ui.separator();
        ui.label(
            egui::RichText::new("OUTPUT FOLDER")
                .strong()
                .color(pal.accent),
        );

        ui.horizontal_wrapped(|ui| {
            let dir_resp = ui.add(
                egui::TextEdit::singleline(&mut state.export_dir)
                    .hint_text("Enter output folder path or click Browse...")
                    .desired_width(210.0),
            );
            if dir_resp.changed() {
                if let Some(p) = state.export_dir_path() {
                    outcome.export_dir_changed = Some(p);
                }
            }

            let busy = runner.is_busy();
            ui.add_enabled_ui(!busy, |ui| {
                if vgui_button(ui, "Browse...", false, pal).clicked() {
                    state.pending_export = None;
                    let req = DialogRequest {
                        purpose: DialogPurpose::ExportFolder(ExportTargetKind::TextureSet),
                        title: "Select Export Folder".to_string(),
                        default_dir: state.export_dir_path(),
                        default_name: None,
                        filters: Vec::new(),
                        pick_folder: true,
                        save_dialog: false,
                    };
                    outcome.dialog_request = Some(req.clone());
                    runner.spawn(req, Some(ui.ctx()));
                }
            });

            if vgui_button(ui, "Open Folder", false, pal).clicked() {
                match state.export_dir_path() {
                    Some(dir) => match open_folder_in_os(&dir) {
                        Ok(()) => {
                            let msg = format!("Opened folder '{}'.", dir.display());
                            state.banner = Some(ExportBanner {
                                kind: ExportBannerKind::Info,
                                title: msg.clone(),
                                details: Vec::new(),
                            });
                            outcome.status_message = Some(msg);
                        }
                        Err(e) => {
                            state.record_error(&e);
                            outcome.status_message = Some(e.clone());
                            outcome.error = Some(e);
                        }
                    },
                    None => {
                        let msg = "Set an export folder first before opening.".to_string();
                        state.record_error(&msg);
                        outcome.status_message = Some(msg.clone());
                        outcome.error = Some(msg);
                    }
                }
            }
        });

        ui.add_space(4.0);
        let busy = runner.is_busy();
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal_wrapped(|ui| {
                if vgui_button(ui, "Export All Pack", true, pal).clicked() {
                    let o = state.request_or_run_export(
                        ExportTargetKind::AllPack,
                        runner,
                        Some(ui.ctx()),
                        asset_name,
                        maps,
                        params,
                        meshes,
                        *export_format,
                        nearest_filter,
                        godot_res_prefix,
                        mask,
                        options,
                        project_snapshot,
                    );
                    merge_outcomes(&mut outcome, o);
                }

                if vgui_button(ui, "Quick Re-Export (Ctrl+Shift+E)", false, pal)
                    .on_hover_text("Re-export immediately to the remembered project export folder")
                    .clicked()
                {
                    outcome.quick_re_export_requested = true;
                }

                ui.menu_button("Export Target ▾", |ui| {
                    for (label, kind) in [
                        ("Export Texture Set", ExportTargetKind::TextureSet),
                        ("Export Godot .tres", ExportTargetKind::GodotTres),
                        ("Export Blender .py", ExportTargetKind::BlenderPy),
                        ("Export .glb", ExportTargetKind::Glb),
                    ] {
                        if ui.button(label).clicked() {
                            let o = state.request_or_run_export(
                                kind,
                                runner,
                                Some(ui.ctx()),
                                asset_name,
                                maps,
                                params,
                                meshes,
                                *export_format,
                                nearest_filter,
                                godot_res_prefix,
                                mask,
                                options,
                                project_snapshot,
                            );
                            merge_outcomes(&mut outcome, o);
                            ui.close_menu();
                        }
                    }
                    ui.separator();
                    if ui.button("Export .glb As...").clicked() {
                        let safe = sanitize_asset_name(asset_name);
                        let req = DialogRequest {
                            purpose: DialogPurpose::ExportGlbSaveAs,
                            title: "Export GLB As".to_string(),
                            default_dir: state.export_dir_path(),
                            default_name: Some(format!("{safe}.glb")),
                            filters: vec![("glTF Binary".to_string(), vec!["glb".to_string()])],
                            pick_folder: false,
                            save_dialog: true,
                        };
                        outcome.dialog_request = Some(req.clone());
                        runner.spawn(req, Some(ui.ctx()));
                        ui.close_menu();
                    }
                });
            });
        });

        ui.add_space(4.0);

        // Channel Packing Template collapsible section
        let builtin_templates = builtin_channel_pack_templates();
        vgui_panel_frame(pal, false).show(ui, |ui| {
            egui::CollapsingHeader::new(
                egui::RichText::new("Channel Packing Template")
                    .strong()
                    .color(pal.accent),
            )
            .id_salt("export_pack_template_header")
            .default_open(true)
            .show(ui, |ui| {
                let mut tpl_changed = false;
                let selected_txt = pack_template_mode_label(state.pack_template_mode, &builtin_templates);
                ui.horizontal_wrapped(|ui| {
                    ui.label("Template:");
                    egui::ComboBox::from_id_salt("export_pack_template_combo")
                        .selected_text(selected_txt)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(state.pack_template_mode == 0, "Default ORM")
                                .clicked()
                            {
                                state.pack_template_mode = 0;
                                tpl_changed = true;
                            }
                            for (idx, tpl) in builtin_templates.iter().enumerate() {
                                let mode = idx + 1;
                                if ui
                                    .selectable_label(state.pack_template_mode == mode, &tpl.name)
                                    .clicked()
                                {
                                    state.pack_template_mode = mode;
                                    tpl_changed = true;
                                }
                            }
                            if ui
                                .selectable_label(state.pack_template_mode == 5, "Custom")
                                .clicked()
                            {
                                state.pack_template_mode = 5;
                                tpl_changed = true;
                            }
                        });
                });

                if state.pack_template_mode == 5 {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Suffix:");
                        tpl_changed |= ui
                            .add(
                                egui::TextEdit::singleline(&mut state.custom_pack_template.suffix)
                                    .desired_width(110.0),
                            )
                            .changed();
                        tpl_changed |= ui
                            .checkbox(&mut state.custom_pack_template.use_alpha, "Use Alpha (A)")
                            .changed();
                    });

                    for (slot_idx, slot_lbl) in [(0, "R"), (1, "G"), (2, "B"), (3, "A")] {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(format!("{slot_lbl}:"));
                            let slot = &mut state.custom_pack_template.slots[slot_idx];
                            egui::ComboBox::from_id_salt(("custom_pack_slot", slot_idx))
                                .selected_text(channel_pack_source_label(slot.source))
                                .show_ui(ui, |ui| {
                                    for src in ALL_PACK_SOURCES {
                                        if ui
                                            .selectable_label(
                                                slot.source == src,
                                                channel_pack_source_label(src),
                                            )
                                            .clicked()
                                        {
                                            slot.source = src;
                                            tpl_changed = true;
                                        }
                                    }
                                });
                            tpl_changed |= ui.checkbox(&mut slot.invert, "Invert").changed();
                        });
                    }
                }

                if tpl_changed {
                    state.sync_pack_template(options);
                    outcome.pack_template_changed = true;
                    outcome.options_changed = true;
                }
            });
        });

        ui.add_space(4.0);

        // Batch Folder Convert collapsible section
        vgui_panel_frame(pal, false).show(ui, |ui| {
            egui::CollapsingHeader::new(
                egui::RichText::new("Batch Folder Convert")
                    .strong()
                    .color(pal.accent),
            )
            .id_salt("export_batch_convert_header")
            .default_open(true)
            .show(ui, |ui| {
                if presets.is_empty() {
                    state.batch_preset_idx = 0;
                } else if state.batch_preset_idx >= presets.len() {
                    state.batch_preset_idx = 0;
                }

                ui.horizontal_wrapped(|ui| {
                    ui.label("Input Folder:");
                    let in_txt = state
                        .batch_input_dir
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "<not set>".to_string());
                    ui.label(egui::RichText::new(in_txt).small().color(pal.text_muted));
                    ui.push_id("batch_input_browse", |ui| {
                        ui.add_enabled_ui(!busy, |ui| {
                            if vgui_button(ui, "Browse...", false, pal).clicked() {
                                let req = DialogRequest {
                                    purpose: DialogPurpose::BatchConvertInput,
                                    title: "Select Batch Input Folder".to_string(),
                                    default_dir: state.batch_input_dir.clone(),
                                    default_name: None,
                                    filters: Vec::new(),
                                    pick_folder: true,
                                    save_dialog: false,
                                };
                                outcome.dialog_request = Some(req.clone());
                                runner.spawn(req, Some(ui.ctx()));
                            }
                        });
                    });
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Output Folder:");
                    let out_txt = state
                        .batch_output_dir
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "<not set>".to_string());
                    ui.label(egui::RichText::new(out_txt).small().color(pal.text_muted));
                    ui.push_id("batch_output_browse", |ui| {
                        ui.add_enabled_ui(!busy, |ui| {
                            if vgui_button(ui, "Browse...", false, pal).clicked() {
                                let req = DialogRequest {
                                    purpose: DialogPurpose::BatchConvertOutput,
                                    title: "Select Batch Output Folder".to_string(),
                                    default_dir: state.batch_output_dir.clone(),
                                    default_name: None,
                                    filters: Vec::new(),
                                    pick_folder: true,
                                    save_dialog: false,
                                };
                                outcome.dialog_request = Some(req.clone());
                                runner.spawn(req, Some(ui.ctx()));
                            }
                        });
                    });
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Batch Preset:");
                    let preset_name = presets
                        .get(state.batch_preset_idx)
                        .map(|p| p.name.as_str())
                        .unwrap_or("None");
                    egui::ComboBox::from_id_salt("export_batch_preset_combo")
                        .selected_text(preset_name)
                        .show_ui(ui, |ui| {
                            for (idx, preset) in presets.iter().enumerate() {
                                ui.selectable_value(
                                    &mut state.batch_preset_idx,
                                    idx,
                                    &preset.name,
                                );
                            }
                        });
                });

                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut state.batch_apply_retro_filters, "Apply Retro Filters");
                    ui.checkbox(&mut state.batch_export_godot_tres, "Export Godot .tres");
                });

                let can_run_batch =
                    state.batch_input_dir.is_some() && state.batch_output_dir.is_some() && !busy;
                ui.add_enabled_ui(can_run_batch, |ui| {
                    if vgui_button(ui, "Run Batch Convert", can_run_batch, pal).clicked() {
                        outcome.batch_convert_requested = true;
                    }
                });

                if let Some(ref rep) = state.batch_last_report {
                    ui.label(egui::RichText::new(rep).small().color(pal.ok));
                }
            });
        });

        if busy {
            ui.label(
                egui::RichText::new("Waiting for OS file/folder dialog...")
                    .small()
                    .color(pal.accent),
            );
        }

        if let Some(ref banner) = state.banner {
            ui.add_space(4.0);
            let color = match banner.kind {
                ExportBannerKind::Success => pal.ok,
                ExportBannerKind::Error => pal.danger,
                ExportBannerKind::Info => pal.accent,
            };
            vgui_panel_frame(pal, true).show(ui, |ui| {
                ui.label(egui::RichText::new(&banner.title).strong().color(color));
                for line in banner.details.iter().take(12) {
                    ui.label(
                        egui::RichText::new(line)
                            .monospace()
                            .small()
                            .color(pal.text_main),
                    );
                }
                if banner.details.len() > 12 {
                    ui.label(
                        egui::RichText::new(format!(
                            "...and {} more item(s)",
                            banner.details.len() - 12
                        ))
                        .small()
                        .color(pal.text_muted),
                    );
                }
            });
        }
    });

    outcome
}
