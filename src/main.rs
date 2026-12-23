#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui;
use pbrbuddy::app::PbrBuddyApp;

fn build_app_icon() -> egui::IconData {
    let size = 32usize;
    let mut rgba = vec![0u8; size * size * 4];

    let set_px = |buf: &mut [u8], x: usize, y: usize, c: [u8; 4]| {
        if x < size && y < size {
            let i = (y * size + x) * 4;
            buf[i..i + 4].copy_from_slice(&c);
        }
    };

    let bg = [0x4C, 0x58, 0x44, 255];
    let bevel_l = [0x88, 0x91, 0x80, 255];
    let bevel_d = [0x28, 0x2E, 0x22, 255];
    let well = [0x35, 0x3D, 0x2F, 255];
    let gold_top = [0xE2, 0xCE, 0x63, 255];
    let gold_left = [0xC4, 0xB5, 0x50, 255];
    let teal_right = [0x4D, 0x73, 0x8A, 255];

    for y in 0..size {
        for x in 0..size {
            let mut c = bg;
            if x >= 4 && x < size - 4 && y >= 4 && y < size - 4 {
                c = well;
            }
            if x == 0 || y == 0 || x == 1 || y == 1 {
                c = bevel_l;
            }
            if x == size - 1 || y == size - 1 || x == size - 2 || y == size - 2 {
                c = bevel_d;
            }
            set_px(&mut rgba, x, y, c);
        }
    }

    // Crisp retro isometric cube inside the beveled VGUI badge
    for y in 6i32..26 {
        for x in 6i32..26 {
            let dx = x as f32 - 15.5;
            let dy = y as f32 - 15.5;
            if dx.abs() <= 9.0 && (dy - dx.abs() * 0.5) >= -9.5 && (dy + dx.abs() * 0.5) <= 9.5 {
                let color = if dy < dx.abs() * 0.5 - 0.5 {
                    gold_top
                } else if dx < 0.0 {
                    gold_left
                } else {
                    teal_right
                };
                set_px(&mut rgba, x as usize, y as usize, color);
            }
        }
    }

    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}

fn main() -> eframe::Result<()> {
    let cli_args: Vec<String> = std::env::args().collect();
    if let Some(res) = pbrbuddy::export::try_run_cli_from_args(&cli_args) {
        match res {
            Ok(msg) => {
                if !msg.is_empty() {
                    println!("{msg}");
                }
                return Ok(());
            }
            Err(err) => {
                eprintln!("PBRBuddy CLI error: {err}");
                std::process::exit(1);
            }
        }
    }

    let startup_file = std::env::args_os().nth(1).map(PathBuf::from);

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_app_id("pbrbuddy")
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([520.0, 380.0])
            .with_icon(Arc::new(build_app_icon()))
            .with_title("PBRBuddy — Retro PBR Texture Generator & Painter"),
        depth_buffer: 24,
        ..Default::default()
    };

    eframe::run_native(
        "PBRBuddy — Retro PBR Texture Generator & Painter",
        native_options,
        Box::new(move |cc| Ok(Box::new(PbrBuddyApp::new_with_startup_file(cc, startup_file)))),
    )
}
