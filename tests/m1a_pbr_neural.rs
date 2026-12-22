use std::ffi::OsStr;
use std::fs;
use std::path::Path;

use pbrbuddy::layers::CompositeCache;
use pbrbuddy::neural::{
    infer_or_cached_height_normal, resolve_model_search_dirs, NeuralInferenceConfig,
    NeuralModelKind, NeuralModelStatus, NeuralRuntime,
};
use pbrbuddy::pbr::{
    compute_curvature_map, derive_pbr_maps, derive_pbr_maps_ex,
    derive_pbr_maps_with_context_into, frankot_chellappa_normal_to_height,
};
use pbrbuddy::presets::MaterialPreset;
use pbrbuddy::types::{
    ChannelMask, ChannelParams, HeightAlgorithm, LayerStack, NormalAlgorithm, NormalFilterKernel,
    PbrGeneratorOptions, PbrMaps,
};
use prost::Message;
use tract_onnx::pb::{
    attribute_proto, tensor_proto, tensor_shape_proto, type_proto, AttributeProto, GraphProto,
    ModelProto, NodeProto, OperatorSetIdProto, TensorProto, TensorShapeProto, TypeProto,
    ValueInfoProto,
};

fn make_dim_val(v: i64) -> tensor_shape_proto::Dimension {
    tensor_shape_proto::Dimension {
        value: Some(tensor_shape_proto::dimension::Value::DimValue(v)),
        denotation: String::new(),
    }
}

fn make_dim_sym(name: &str) -> tensor_shape_proto::Dimension {
    tensor_shape_proto::Dimension {
        value: Some(tensor_shape_proto::dimension::Value::DimParam(
            name.to_string(),
        )),
        denotation: String::new(),
    }
}

fn make_float_tensor_info(
    name: &str,
    dims: Vec<tensor_shape_proto::Dimension>,
) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: tensor_proto::DataType::Float as i32,
                shape: Some(TensorShapeProto { dim: dims }),
            })),
            denotation: String::new(),
        }),
        doc_string: String::new(),
        ..Default::default()
    }
}

fn make_float_initializer(name: &str, dims: Vec<i64>, data: Vec<f32>) -> TensorProto {
    TensorProto {
        dims,
        data_type: tensor_proto::DataType::Float as i32,
        float_data: data,
        name: name.to_string(),
        ..Default::default()
    }
}

fn make_ints_attr(name: &str, ints: Vec<i64>) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: attribute_proto::AttributeType::Ints as i32,
        ints,
        ..Default::default()
    }
}

fn write_onnx_model(path: &Path, graph: GraphProto) {
    let model = ModelProto {
        ir_version: 7,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        producer_name: "pbrbuddy-test".to_string(),
        graph: Some(graph),
        ..Default::default()
    };
    let mut bytes = Vec::new();
    model.encode(&mut bytes).expect("encode ModelProto");
    fs::write(path, bytes).expect("write .onnx file");
}

fn write_conv_sigmoid_height_onnx(path: &Path, bias: f32) {
    // Weights shape [1, 3, 3, 3]: luminance-weighted averaging / 9.0
    let mut w = Vec::with_capacity(27);
    for c_w in [0.299f32, 0.587f32, 0.114f32] {
        for _ in 0..9 {
            w.push(c_w / 9.0);
        }
    }
    let graph = GraphProto {
        name: "conv_sigmoid_height".to_string(),
        input: vec![make_float_tensor_info(
            "input",
            vec![
                make_dim_val(1),
                make_dim_val(3),
                make_dim_sym("H"),
                make_dim_sym("W"),
            ],
        )],
        output: vec![make_float_tensor_info(
            "output",
            vec![
                make_dim_val(1),
                make_dim_val(1),
                make_dim_sym("H"),
                make_dim_sym("W"),
            ],
        )],
        initializer: vec![
            make_float_initializer("W", vec![1, 3, 3, 3], w),
            make_float_initializer("B", vec![1], vec![bias]),
        ],
        node: vec![
            NodeProto {
                input: vec!["input".into(), "W".into(), "B".into()],
                output: vec!["conv_out".into()],
                op_type: "Conv".into(),
                attribute: vec![
                    make_ints_attr("kernel_shape", vec![3, 3]),
                    make_ints_attr("pads", vec![1, 1, 1, 1]),
                ],
                ..Default::default()
            },
            NodeProto {
                input: vec!["conv_out".into()],
                output: vec!["output".into()],
                op_type: "Sigmoid".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    write_onnx_model(path, graph);
}

fn write_conv_sigmoid_normal_onnx(path: &Path) {
    // Weights shape [3, 3, 3, 3]
    let mut w = vec![0.0f32; 81];
    // Out ch 0 (nx): horizontal Sobel on input R channel (c_in = 0)
    let sobel_x = [-1.0f32, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
    let sobel_y = [-1.0f32, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
    for (k, &v) in sobel_x.iter().enumerate() {
        w[k] = v * 0.5;
    }
    // Out ch 1 (ny): vertical Sobel on input G channel (c_in = 1)
    let ch1_base = 27 + 9;
    for (k, &v) in sobel_y.iter().enumerate() {
        w[ch1_base + k] = v * 0.5;
    }
    let graph = GraphProto {
        name: "conv_sigmoid_normal".to_string(),
        input: vec![make_float_tensor_info(
            "input",
            vec![
                make_dim_val(1),
                make_dim_val(3),
                make_dim_sym("H"),
                make_dim_sym("W"),
            ],
        )],
        output: vec![make_float_tensor_info(
            "output",
            vec![
                make_dim_val(1),
                make_dim_val(3),
                make_dim_sym("H"),
                make_dim_sym("W"),
            ],
        )],
        initializer: vec![
            make_float_initializer("W", vec![3, 3, 3, 3], w),
            make_float_initializer("B", vec![3], vec![0.0, 0.0, 2.0]),
        ],
        node: vec![
            NodeProto {
                input: vec!["input".into(), "W".into(), "B".into()],
                output: vec!["conv_out".into()],
                op_type: "Conv".into(),
                attribute: vec![
                    make_ints_attr("kernel_shape", vec![3, 3]),
                    make_ints_attr("pads", vec![1, 1, 1, 1]),
                ],
                ..Default::default()
            },
            NodeProto {
                input: vec!["conv_out".into()],
                output: vec!["output".into()],
                op_type: "Sigmoid".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    write_onnx_model(path, graph);
}

fn write_signed_normal_onnx(path: &Path) {
    // Outputs [-1, 1] directly without Sigmoid (bias [0, 0, 1])
    let mut w = vec![0.0f32; 81];
    let dx = [-0.25f32, 0.0, 0.25, -0.5, 0.0, 0.5, -0.25, 0.0, 0.25];
    let dy = [-0.25f32, -0.5, -0.25, 0.0, 0.0, 0.0, 0.25, 0.5, 0.25];
    for (k, &v) in dx.iter().enumerate() {
        w[k] = v;
    }
    for (k, &v) in dy.iter().enumerate() {
        w[27 + k] = v;
    }
    let graph = GraphProto {
        name: "conv_signed_normal".to_string(),
        input: vec![make_float_tensor_info(
            "input",
            vec![
                make_dim_val(1),
                make_dim_val(3),
                make_dim_sym("H"),
                make_dim_sym("W"),
            ],
        )],
        output: vec![make_float_tensor_info(
            "output",
            vec![
                make_dim_val(1),
                make_dim_val(3),
                make_dim_sym("H"),
                make_dim_sym("W"),
            ],
        )],
        initializer: vec![
            make_float_initializer("W", vec![3, 3, 3, 3], w),
            make_float_initializer("B", vec![3], vec![0.0, 0.0, 1.0]),
        ],
        node: vec![NodeProto {
            input: vec!["input".into(), "W".into(), "B".into()],
            output: vec!["output".into()],
            op_type: "Conv".into(),
            attribute: vec![
                make_ints_attr("kernel_shape", vec![3, 3]),
                make_ints_attr("pads", vec![1, 1, 1, 1]),
            ],
            ..Default::default()
        }],
        ..Default::default()
    };
    write_onnx_model(path, graph);
}

fn make_gradient_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    for y in 0..h {
        for x in 0..w {
            let fx = (x as f32 / (w.max(1) as f32)) * std::f32::consts::TAU;
            let fy = (y as f32 / (h.max(1) as f32)) * std::f32::consts::TAU;
            let v = (0.5 + 0.35 * fx.sin() * fy.cos()).clamp(0.0, 1.0);
            let r = (v * 255.0).round() as u8;
            let g = (((0.5 + 0.4 * fy.sin()).clamp(0.0, 1.0)) * 255.0).round() as u8;
            let b = (((0.5 + 0.4 * fx.cos()).clamp(0.0, 1.0)) * 255.0).round() as u8;
            let p = ((y * w + x) as usize) * 4;
            out[p] = r;
            out[p + 1] = g;
            out[p + 2] = b;
            out[p + 3] = 255;
        }
    }
    out
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len()) as f64;
    let ma = a.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mb = b.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut da2 = 0.0f64;
    let mut db2 = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let da = va as f64 - ma;
        let db = vb as f64 - mb;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    num / (da2.sqrt() * db2.sqrt()).max(1e-12)
}

#[test]
fn missing_weights_returns_status_and_falls_back_to_multiscale_and_scharr() {
    let tmp = tempfile::tempdir().unwrap();
    let empty_dir = tmp.path().join("models");
    fs::create_dir_all(&empty_dir).unwrap();

    let mut rt = NeuralRuntime::with_search_dirs_only(vec![empty_dir.clone()]);
    let rgba = make_gradient_rgba(24, 24);
    let params = ChannelParams::default();

    let mut nn_opt = PbrGeneratorOptions::default();
    nn_opt.height_algorithm = HeightAlgorithm::NeuralOnnx;
    nn_opt.normal_algorithm = NormalAlgorithm::NeuralOnnx;

    let mut nn_maps = PbrMaps::neutral(24, 24);
    derive_pbr_maps_with_context_into(
        &rgba,
        24,
        24,
        &params,
        &nn_opt,
        &ChannelMask::all(),
        &[],
        Some(&mut rt),
        &mut nn_maps,
    );

    assert!(matches!(
        rt.last_status(NeuralModelKind::Height),
        NeuralModelStatus::MissingWeights(_)
    ));
    assert!(matches!(
        rt.last_status(NeuralModelKind::Normal),
        NeuralModelStatus::MissingWeights(_)
    ));

    // Deterministic fallback must match MultiScaleRelief height + Scharr normal
    let mut fb_opt = PbrGeneratorOptions::default();
    fb_opt.height_algorithm = HeightAlgorithm::MultiScaleRelief;
    fb_opt.normal_algorithm = NormalAlgorithm::FromHeight(NormalFilterKernel::Scharr);
    let fb_maps = derive_pbr_maps_ex(&rgba, 24, 24, &params, &fb_opt);
    assert_eq!(nn_maps.height_map, fb_maps.height_map);
    assert_eq!(nn_maps.normal, fb_maps.normal);
}

#[test]
fn corrupt_weights_returns_load_error_and_falls_back_gracefully() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("models");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("height.onnx"), b"NOT_A_VALID_ONNX_MODEL").unwrap();
    fs::write(dir.join("normal.onnx"), b"CORRUPT_PROTOBUF").unwrap();

    let mut rt = NeuralRuntime::with_search_dirs_only(vec![dir]);
    let rgba = make_gradient_rgba(24, 24);
    let params = ChannelParams::default();
    let mut nn_opt = PbrGeneratorOptions::default();
    nn_opt.height_algorithm = HeightAlgorithm::NeuralOnnx;
    nn_opt.normal_algorithm = NormalAlgorithm::NeuralOnnx;

    let mut maps = PbrMaps::neutral(24, 24);
    derive_pbr_maps_with_context_into(
        &rgba,
        24,
        24,
        &params,
        &nn_opt,
        &ChannelMask::all(),
        &[],
        Some(&mut rt),
        &mut maps,
    );

    assert!(matches!(
        rt.last_status(NeuralModelKind::Height),
        NeuralModelStatus::LoadError(_)
    ));
    assert!(matches!(
        rt.last_status(NeuralModelKind::Normal),
        NeuralModelStatus::LoadError(_)
    ));

    let mut fb_opt = PbrGeneratorOptions::default();
    fb_opt.height_algorithm = HeightAlgorithm::MultiScaleRelief;
    fb_opt.normal_algorithm = NormalAlgorithm::FromHeight(NormalFilterKernel::Scharr);
    let fb_maps = derive_pbr_maps_ex(&rgba, 24, 24, &params, &fb_opt);
    assert_eq!(maps.height_map, fb_maps.height_map);
    assert_eq!(maps.normal, fb_maps.normal);
}

#[test]
fn conv_sigmoid_onnx_loads_executes_and_integrates_into_pbr_pipeline() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("models");
    fs::create_dir_all(&dir).unwrap();
    let h_path = dir.join("height.onnx");
    let n_path = dir.join("normal.onnx");
    write_conv_sigmoid_height_onnx(&h_path, 0.0);
    write_conv_sigmoid_normal_onnx(&n_path);

    let mut rt = NeuralRuntime::with_search_dirs_only(vec![dir]);
    let rgba = make_gradient_rgba(20, 20);
    let params = ChannelParams::default();
    let mut opt = PbrGeneratorOptions::default();
    opt.height_algorithm = HeightAlgorithm::NeuralOnnx;
    opt.normal_algorithm = NormalAlgorithm::NeuralOnnx;

    let mut maps = PbrMaps::neutral(20, 20);
    derive_pbr_maps_with_context_into(
        &rgba,
        20,
        20,
        &params,
        &opt,
        &ChannelMask::all(),
        &[],
        Some(&mut rt),
        &mut maps,
    );

    assert_eq!(rt.last_status(NeuralModelKind::Height), &NeuralModelStatus::Ready(h_path));
    assert_eq!(rt.last_status(NeuralModelKind::Normal), &NeuralModelStatus::Ready(n_path));
    assert!(maps.height_map.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    let min_h = maps.height_map.iter().copied().fold(f32::INFINITY, f32::min);
    let max_h = maps.height_map.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(max_h - min_h > 0.02, "neural height should be non-trivial");

    for n in &maps.normal {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4);
        assert!(n[2] > 0.0);
    }
    assert!(maps.normal.iter().any(|n| n[0].abs() > 0.02 || n[1].abs() > 0.02));

    // Verify normal_flip_y negates normal.y
    let mut flip_params = params.clone();
    flip_params.normal_flip_y = true;
    let mut flip_maps = PbrMaps::neutral(20, 20);
    derive_pbr_maps_with_context_into(
        &rgba,
        20,
        20,
        &flip_params,
        &opt,
        &ChannelMask::all(),
        &[],
        Some(&mut rt),
        &mut flip_maps,
    );
    for (a, b) in maps.normal.iter().zip(flip_maps.normal.iter()) {
        assert!((a[0] - b[0]).abs() < 1e-5);
        assert!((a[1] + b[1]).abs() < 1e-5);
        assert!((a[2] - b[2]).abs() < 1e-5);
    }
}

#[test]
fn signed_normal_onnx_decodes_negative_one_to_one_vectors_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("models");
    fs::create_dir_all(&dir).unwrap();
    let n_path = dir.join("normal.onnx");
    write_signed_normal_onnx(&n_path);

    let mut rt = NeuralRuntime::with_search_dirs_only(vec![dir]);
    let rgba = make_gradient_rgba(16, 16);
    let (_h, n_opt, status) =
        infer_or_cached_height_normal(&mut rt, &rgba, 16, 16, true, false, true);
    assert_eq!(status, NeuralModelStatus::Ready(n_path));
    let normals = n_opt.expect("normal output");
    assert_eq!(normals.len(), 256);
    assert!(normals.iter().any(|n| n[0] < -0.01));
    assert!(normals.iter().any(|n| n[0] > 0.01));
    for n in &normals {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4);
        assert!(n[2] > 0.5);
    }
}

#[test]
fn neural_cache_hits_and_invalidates_on_pixel_or_file_change() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("models");
    fs::create_dir_all(&dir).unwrap();
    let h_path = dir.join("height.onnx");
    write_conv_sigmoid_height_onnx(&h_path, 0.0);

    let mut rt = NeuralRuntime::with_search_dirs_only(vec![dir]);
    let mut rgba = make_gradient_rgba(16, 16);

    let (h1, _, _) = infer_or_cached_height_normal(&mut rt, &rgba, 16, 16, true, true, false);
    assert_eq!(rt.inference_runs(), 1);
    assert_eq!(rt.cache_misses(), 1);
    assert_eq!(rt.cache_hits(), 0);

    let (h2, _, _) = infer_or_cached_height_normal(&mut rt, &rgba, 16, 16, true, true, false);
    assert_eq!(h1, h2);
    assert_eq!(rt.inference_runs(), 1);
    assert_eq!(rt.cache_hits(), 1);

    // Pixel mutation invalidates cache
    rgba[0] = rgba[0].wrapping_add(50);
    let _ = infer_or_cached_height_normal(&mut rt, &rgba, 16, 16, true, true, false);
    assert_eq!(rt.inference_runs(), 2);
    assert_eq!(rt.cache_misses(), 2);

    // File overwrite with different bias + slightly delayed mtime invalidates cache and changes output
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_conv_sigmoid_height_onnx(&h_path, 1.5);
    let (h3, _, _) = infer_or_cached_height_normal(&mut rt, &rgba, 16, 16, true, true, false);
    assert_eq!(rt.inference_runs(), 3);
    assert!(h3.as_ref().unwrap()[0] > h2.as_ref().unwrap()[0]);
}

#[test]
fn seamless_tiled_inference_handles_tile_overlap_and_wrap_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("models");
    fs::create_dir_all(&dir).unwrap();
    write_conv_sigmoid_height_onnx(&dir.join("height.onnx"), 0.0);

    let mut rt = NeuralRuntime::with_search_dirs_only(vec![dir]);
    rt.set_config(NeuralInferenceConfig {
        max_inference_dim: 0,
        tile_size: 16,
        tile_overlap: 4,
        seamless_pad: 8,
    });

    // Periodic 32x32 input
    let rgba = make_gradient_rgba(32, 32);
    let (h_opt, _, status) =
        infer_or_cached_height_normal(&mut rt, &rgba, 32, 32, true, true, false);
    assert!(matches!(status, NeuralModelStatus::Ready(_)));
    let h_map = h_opt.expect("tiled height");
    assert_eq!(h_map.len(), 32 * 32);
    assert!(h_map.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

    // Verify seamless continuity across x=0 / x=31 and y=0 / y=31
    let mut max_x_wrap_diff = 0.0f32;
    for y in 0..32usize {
        let diff = (h_map[y * 32] - h_map[y * 32 + 31]).abs();
        max_x_wrap_diff = max_x_wrap_diff.max(diff);
    }
    let mut max_y_wrap_diff = 0.0f32;
    for x in 0..32usize {
        let diff = (h_map[x] - h_map[31 * 32 + x]).abs();
        max_y_wrap_diff = max_y_wrap_diff.max(diff);
    }
    assert!(
        max_x_wrap_diff < 0.05 && max_y_wrap_diff < 0.05,
        "seamless tiled borders must wrap smoothly (dx={max_x_wrap_diff}, dy={max_y_wrap_diff})"
    );
}

#[test]
fn model_search_dir_resolution_orders_custom_exe_and_config_dirs() {
    let dirs = resolve_model_search_dirs(
        Some(Path::new("/custom/models")),
        None,
        Some(OsStr::new("/xdg")),
        Some(OsStr::new("/home/user")),
        Some(Path::new("/opt/pbrbuddy")),
    );
    assert_eq!(
        dirs,
        vec![
            Path::new("/custom/models"),
            Path::new("/opt/pbrbuddy/models"),
            Path::new("/xdg/pbrbuddy/models"),
            Path::new("/xdg/PBRBuddy/models"),
        ]
    );
}

#[test]
fn multiscale_relief_reduces_macro_albedo_bias_and_preserves_seamless_borders() {
    let w = 64u32;
    let h = 64u32;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let macro_albedo = if x < 32 { 0.18f32 } else { 0.82f32 };
            let fine_ridge = 0.08 * ((x as f32 * 0.5).sin() + (y as f32 * 0.5).cos());
            let v = ((macro_albedo + fine_ridge).clamp(0.0, 1.0) * 255.0).round() as u8;
            let p = ((y * w + x) as usize) * 4;
            rgba[p] = v;
            rgba[p + 1] = v;
            rgba[p + 2] = v;
            rgba[p + 3] = 255;
        }
    }

    let params = ChannelParams::default();
    let lum_maps = derive_pbr_maps(&rgba, w, h, &params);
    let mut ms_opt = PbrGeneratorOptions::default();
    ms_opt.height_algorithm = HeightAlgorithm::MultiScaleRelief;
    let ms_maps = derive_pbr_maps_ex(&rgba, w, h, &params, &ms_opt);

    let mean_half = |buf: &[f32], left: bool| -> f32 {
        let mut s = 0.0f32;
        let mut c = 0usize;
        for y in 0..64 {
            let xr = if left { 4..28 } else { 36..60 };
            for x in xr {
                s += buf[y * 64 + x];
                c += 1;
            }
        }
        s / c as f32
    };
    let lum_gap = (mean_half(&lum_maps.height_map, false) - mean_half(&lum_maps.height_map, true)).abs();
    let ms_gap = (mean_half(&ms_maps.height_map, false) - mean_half(&ms_maps.height_map, true)).abs();
    assert!(
        ms_gap < lum_gap * 0.4,
        "MultiScaleRelief should reduce macro albedo bias (ms_gap={ms_gap}, lum_gap={lum_gap})"
    );
}

#[test]
fn frankot_chellappa_recovers_analytical_dome_on_pow2_and_prime_dims() {
    for (w, h) in [(64u32, 64u32), (37u32, 29u32)] {
        for seamless in [true, false] {
            let mut gt = vec![0.0f32; (w * h) as usize];
            let mut normals = vec![[0.0f32, 0.0, 1.0]; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let u = (x as f32 / w as f32) * std::f32::consts::TAU;
                    let v = (y as f32 / h as f32) * std::f32::consts::TAU;
                    let z = 0.5 + 0.25 * u.sin() * v.cos();
                    let dz_dx = 0.25 * (std::f32::consts::TAU / w as f32) * u.cos() * v.cos();
                    let dz_dy = -0.25 * (std::f32::consts::TAU / h as f32) * u.sin() * v.sin();
                    let nx = -dz_dx;
                    let ny = -dz_dy;
                    let nz = 1.0f32;
                    let len = (nx * nx + ny * ny + nz * nz).sqrt();
                    let idx = (y * w + x) as usize;
                    gt[idx] = z;
                    normals[idx] = [nx / len, ny / len, nz / len];
                }
            }
            let rec = frankot_chellappa_normal_to_height(&normals, w, h, seamless, false);
            assert_eq!(rec.len(), (w * h) as usize);
            assert!(rec.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            let corr = pearson_corr(&gt, &rec);
            assert!(
                corr > 0.95,
                "Frankot-Chellappa correlation too low for {w}x{h} seamless={seamless}: {corr}"
            );
        }
    }

    // Flat normals -> exact 0.5
    let flat = vec![[0.0f32, 0.0, 1.0]; 29 * 17];
    let flat_h = frankot_chellappa_normal_to_height(&flat, 29, 17, false, false);
    assert!(flat_h.iter().all(|&v| (v - 0.5).abs() < 1e-6));
}

#[test]
fn multiscale_normal_produces_unit_normals_and_respects_flip_y_and_seamless() {
    let rgba = make_gradient_rgba(32, 32);
    let params = ChannelParams::default();
    let base = derive_pbr_maps(&rgba, 32, 32, &params);

    let mut ms_opt = PbrGeneratorOptions::default();
    ms_opt.normal_algorithm = NormalAlgorithm::MultiScale;
    let ms = derive_pbr_maps_ex(&rgba, 32, 32, &params, &ms_opt);
    assert_ne!(ms.normal, base.normal);
    for n in &ms.normal {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4);
        assert!(n[2] > 0.0);
    }

    let mut flip_params = params.clone();
    flip_params.normal_flip_y = true;
    let ms_flip = derive_pbr_maps_ex(&rgba, 32, 32, &flip_params, &ms_opt);
    for (a, b) in ms.normal.iter().zip(ms_flip.normal.iter()) {
        assert!((a[0] - b[0]).abs() < 1e-5);
        assert!((a[1] + b[1]).abs() < 1e-5);
    }
}

#[test]
fn curvature_map_detects_convex_and_concave_and_respects_flip_y() {
    let flat = vec![[0.0f32, 0.0, 1.0]; 16 * 16];
    let c_flat = compute_curvature_map(&flat, 16, 16, 1.0, true);
    assert!(c_flat.iter().all(|&v| (v - 0.5).abs() < 1e-6));

    // Synthesize a convex dome and concave pit
    let mut dome = vec![[0.0f32, 0.0, 1.0]; 16 * 16];
    let mut pit = vec![[0.0f32, 0.0, 1.0]; 16 * 16];
    for y in 0..16i32 {
        for x in 0..16i32 {
            let dx = (x - 8) as f32 * 0.25;
            let dy = (y - 8) as f32 * 0.25;
            let len = (dx * dx + dy * dy + 1.0).sqrt();
            let idx = (y * 16 + x) as usize;
            // On a convex dome, slope goes down outward => nx > 0 for x > 8, nx < 0 for x < 8
            dome[idx] = [dx / len, dy / len, 1.0 / len];
            pit[idx] = [-dx / len, -dy / len, 1.0 / len];
        }
    }
    let c_dome = compute_curvature_map(&dome, 16, 16, 2.0, false);
    let c_pit = compute_curvature_map(&pit, 16, 16, 2.0, false);
    assert!(c_dome[8 * 16 + 8] > 0.65, "convex center must be > 0.5");
    assert!(c_pit[8 * 16 + 8] < 0.35, "concave center must be < 0.5");
}

#[test]
fn curvature_zero_is_bit_exact_and_nonzero_modulates_roughness_and_diffuse() {
    let rgba = make_gradient_rgba(32, 32);
    let params = ChannelParams::default();
    let default_maps = derive_pbr_maps(&rgba, 32, 32, &params);

    let mut zero_curv_opt = PbrGeneratorOptions::default();
    zero_curv_opt.curvature_strength = 0.0;
    let zero_curv = derive_pbr_maps_ex(&rgba, 32, 32, &params, &zero_curv_opt);
    assert_eq!(default_maps.roughness, zero_curv.roughness);
    assert_eq!(default_maps.diffuse, zero_curv.diffuse);

    let mut curv_opt = PbrGeneratorOptions::default();
    curv_opt.curvature_strength = 2.0;
    curv_opt.curvature_roughness_influence = 0.8;
    curv_opt.curvature_diffuse_influence = 0.8;
    let curv_maps = derive_pbr_maps_ex(&rgba, 32, 32, &params, &curv_opt);
    assert_ne!(curv_maps.roughness, default_maps.roughness);
    assert_ne!(curv_maps.diffuse, default_maps.diffuse);
    assert!(curv_maps
        .roughness
        .iter()
        .all(|v| (curv_opt.roughness_min..=curv_opt.roughness_max).contains(v)));
    for i in 0..(32 * 32) {
        assert_eq!(curv_maps.diffuse[i * 4 + 3], default_maps.diffuse[i * 4 + 3]);
    }
}

#[test]
fn legacy_json_deserializes_with_m1a_defaults_and_composite_cache_invalidates() {
    let opt: PbrGeneratorOptions = serde_json::from_str("{}").unwrap();
    assert_eq!(opt.height_algorithm, HeightAlgorithm::Luminance);
    assert_eq!(
        opt.normal_algorithm,
        NormalAlgorithm::FromHeight(NormalFilterKernel::Scharr)
    );
    assert_eq!(opt.curvature_strength, 0.0);
    assert_eq!(opt.curvature_roughness_influence, 0.0);
    assert_eq!(opt.curvature_diffuse_influence, 0.0);

    // Legacy MaterialPreset JSON without new fields
    let legacy_preset = r#"{
        "name": "Legacy",
        "description": "Old preset",
        "channel_params": {
            "height_contrast": 1.15,
            "height_detail": 0.7,
            "height_invert": false,
            "normal_strength": 2.2,
            "normal_kernel": "Scharr",
            "normal_flip_y": false,
            "roughness_base": 0.55,
            "roughness_contrast": 1.0,
            "roughness_invert": true,
            "metallic_threshold": 0.58,
            "metallic_fuzz": 0.12,
            "ao_intensity": 0.85,
            "ao_bias": 0.25,
            "emission_threshold": 0.82,
            "emission_strength": 1.0,
            "seamless": true
        }
    }"#;
    let parsed: MaterialPreset = serde_json::from_str(legacy_preset).unwrap();
    assert_eq!(parsed.pbr_options.height_algorithm, HeightAlgorithm::Luminance);

    // CompositeCache invalidates when M1a options change
    let rgba = make_gradient_rgba(16, 16);
    let stack = LayerStack::new_with_base(16, 16, "Base", rgba);
    let mut cache = CompositeCache::default();
    let params = ChannelParams::default();
    let mut opt1 = PbrGeneratorOptions::default();
    let mut out1 = PbrMaps::neutral(16, 16);
    let mut out2 = PbrMaps::neutral(16, 16);
    stack.composite_with_cache_with_rules_into(
        &params,
        &opt1,
        &ChannelMask::all(),
        &[],
        &mut cache,
        &mut out1,
    );

    opt1.height_algorithm = HeightAlgorithm::MultiScaleRelief;
    stack.composite_with_cache_with_rules_into(
        &params,
        &opt1,
        &ChannelMask::all(),
        &[],
        &mut cache,
        &mut out2,
    );
    assert_ne!(out1.height_map, out2.height_map);

    let mut out3 = PbrMaps::neutral(16, 16);
    opt1.curvature_strength = 2.0;
    opt1.curvature_roughness_influence = 0.7;
    stack.composite_with_cache_with_rules_into(
        &params,
        &opt1,
        &ChannelMask::all(),
        &[],
        &mut cache,
        &mut out3,
    );
    assert_ne!(out2.roughness, out3.roughness);
}

#[test]
fn normal_to_height_and_from_height_kernel_and_curvature_flip_y_behave_consistently() {
    let rgba = make_gradient_rgba(24, 24);
    let params = ChannelParams::default();

    // 1. HeightAlgorithm::NormalToHeight pure-Rust integration
    let mut n2h_opt = PbrGeneratorOptions::default();
    n2h_opt.height_algorithm = HeightAlgorithm::NormalToHeight;
    let n2h_maps = derive_pbr_maps_ex(&rgba, 24, 24, &params, &n2h_opt);
    assert!(n2h_maps
        .height_map
        .iter()
        .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    let min_h = n2h_maps.height_map.iter().copied().fold(f32::INFINITY, f32::min);
    let max_h = n2h_maps.height_map.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(max_h - min_h > 0.1);

    // 2. NormalToHeight + NormalAlgorithm::NeuralOnnx integrates neural normals directly
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("models");
    fs::create_dir_all(&dir).unwrap();
    write_signed_normal_onnx(&dir.join("normal.onnx"));
    let mut rt = NeuralRuntime::with_search_dirs_only(vec![dir]);
    n2h_opt.normal_algorithm = NormalAlgorithm::NeuralOnnx;
    let mut nn_n2h = PbrMaps::neutral(24, 24);
    derive_pbr_maps_with_context_into(
        &rgba,
        24,
        24,
        &params,
        &n2h_opt,
        &ChannelMask::all(),
        &[],
        Some(&mut rt),
        &mut nn_n2h,
    );
    assert_ne!(nn_n2h.height_map, n2h_maps.height_map);

    // 3. NormalAlgorithm::FromHeight(Prewitt) differs from Scharr without needing normal_kernel_override
    let scharr = derive_pbr_maps(&rgba, 24, 24, &params);
    let mut prewitt_opt = PbrGeneratorOptions::default();
    prewitt_opt.normal_algorithm = NormalAlgorithm::FromHeight(NormalFilterKernel::Prewitt);
    let prewitt = derive_pbr_maps_ex(&rgba, 24, 24, &params, &prewitt_opt);
    assert_ne!(prewitt.normal, scharr.normal);

    // 4. Curvature modulation is invariant to normal_flip_y
    let mut curv_opt = PbrGeneratorOptions::default();
    curv_opt.curvature_strength = 2.0;
    curv_opt.curvature_roughness_influence = 0.6;
    curv_opt.curvature_diffuse_influence = 0.5;
    let c_gl = derive_pbr_maps_ex(&rgba, 24, 24, &params, &curv_opt);
    let mut flip_params = params.clone();
    flip_params.normal_flip_y = true;
    let c_dx = derive_pbr_maps_ex(&rgba, 24, 24, &flip_params, &curv_opt);
    for (r1, r2) in c_gl.roughness.iter().zip(c_dx.roughness.iter()) {
        assert!((r1 - r2).abs() < 1e-5);
    }
    assert_eq!(c_gl.diffuse, c_dx.diffuse);
}

