/* ==========================================================================
   PBRBuddy Interactive UI Mockup Prototype
   - Zero dependencies, runs directly from file://
   - Real-time Image-to-PBR derivation + retro pixelizer/dithering + 2D paint + 3D PBR preview
   ========================================================================== */
(function () {
  "use strict";

  const TEX_SIZE = 128;
  const DISPLAY_2D_SIZE = 384;

  // Retro 16-color palette (industrial / Half-Life / Aseprite friendly)
  const RETRO_PALETTE = [
    "#1C1E19", "#363D30", "#5A6351", "#8C9482",
    "#5E3B25", "#8B5836", "#C47A3A", "#E2B26B",
    "#4B2922", "#9A422B", "#D16838", "#E6D250",
    "#2F4858", "#4D738A", "#7DB4B5", "#6BFF9A"
  ];

  const PALETTES = {
    hl1: [
      [28,30,25],[54,61,48],[90,99,81],[140,148,130],
      [94,59,37],[139,88,54],[196,122,58],[226,178,107],
      [75,41,34],[154,66,43],[209,104,56],[230,210,80],
      [47,72,88],[77,115,138],[125,180,181],[107,255,154]
    ],
    ps1: [
      [18,16,20],[42,36,40],[74,64,62],[118,104,96],[170,152,138],[224,210,192],
      [68,36,24],[116,60,36],[172,96,52],[220,148,88],[96,42,34],[164,64,46],
      [216,104,64],[240,180,96],[44,58,42],[76,100,66],[122,150,94],[182,202,126],
      [34,48,66],[58,82,110],[92,128,164],[144,182,212],[86,62,84],[138,98,128],
      [194,148,176],[64,196,144],[120,248,168],[248,228,120],[232,104,104],[104,168,232],
      [248,248,242],[8,8,10]
    ],
    pico: [
      [0,0,0],[29,43,83],[126,37,83],[0,135,81],
      [171,82,54],[95,87,79],[194,195,199],[255,241,232],
      [255,0,77],[255,163,0],[255,236,39],[0,228,54],
      [41,173,255],[131,118,156],[255,119,168],[255,204,170]
    ],
    gb: [[15,56,15],[48,98,48],[139,172,15],[155,188,15]]
  };

  const BAYER2 = [[0, 2], [3, 1]];
  const BAYER4 = [
    [0, 8, 2, 10],
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5]
  ];
  const BAYER8 = [
    [0,32,8,40,2,34,10,42],
    [48,16,56,24,50,18,58,26],
    [12,44,4,36,14,46,6,38],
    [60,28,52,20,62,30,54,22],
    [3,35,11,43,1,33,9,41],
    [51,19,59,27,49,17,57,25],
    [15,47,7,39,13,45,5,37],
    [63,31,55,23,61,29,53,21]
  ];

  // Application State
  const state = {
    theme: "vgui-classic",
    neutralSurround: false,
    solo: "final",
    tool: "pixel",
    alpha: "pixel",
    brushSize: 4,
    brushOpacity: 1.0,
    fgColor: "#C47A3A",
    bgColor: "#3A4234",
    seamless: true,
    nearestFilter: true,
    tiling: 1,
    showGrid2D: true,
    showUV2D: false,
    showWire3D: false,
    autoRotate: false,
    meshType: "cube",
    lightPreset: "studio",
    flySpeed: 4.5,
    exportPreviewMode: "blender",

    // Orbit camera angles
    yaw: 0.65,
    pitch: 0.42,
    zoom3D: 1.0,

    // Layer stack mock state
    selectedLayerIdx: 1,
    layers: [
      { id: "flt", name: "Pixelizer & Indexed Dither", tag: "FILTER", visible: true, channels: { D:true, H:false, N:false, R:true, M:false, A:false, E:false } },
      { id: "paint", name: "Rust & Scratches Overlay", tag: "PAINT", visible: true, channels: { D:true, H:true, N:true, R:true, M:true, A:false, E:false } },
      { id: "fill", name: "Cavity Grime (AO Mask)", tag: "FILL", visible: true, channels: { D:true, H:false, N:false, R:true, M:false, A:true, E:false } },
      { id: "base", name: "rust_crate_diff.png → PBR Gen", tag: "BASE", visible: true, channels: { D:true, H:true, N:true, R:true, M:true, A:true, E:true } }
    ],

    // Pixel buffers (TEX_SIZE x TEX_SIZE)
    baseRGBA: new Uint8ClampedArray(TEX_SIZE * TEX_SIZE * 4),
    diffuseOut: new Uint8ClampedArray(TEX_SIZE * TEX_SIZE * 4),
    heightBuf: new Float32Array(TEX_SIZE * TEX_SIZE),
    normalBuf: new Float32Array(TEX_SIZE * TEX_SIZE * 3),
    roughBuf: new Float32Array(TEX_SIZE * TEX_SIZE),
    metalBuf: new Float32Array(TEX_SIZE * TEX_SIZE),
    aoBuf: new Float32Array(TEX_SIZE * TEX_SIZE),
    emisBuf: new Float32Array(TEX_SIZE * TEX_SIZE * 3),

    undoStack: [],
    redoStack: []
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

  function hexToRgb(hex) {
    const clean = hex.replace("#", "");
    const n = parseInt(clean, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function rgbToHex(r, g, b) {
    return (
      "#" +
      [r, g, b].map((x) => clamp(Math.round(x), 0, 255).toString(16).padStart(2, "0")).join("").toUpperCase()
    );
  }

  // ========================================================================
  // 1. Procedural Retro Sample Texture (Wood planks + Metal rim + Rivets + LED)
  // ========================================================================
  function generateSampleCrateTexture() {
    const buf = state.baseRGBA;
    for (let y = 0; y < TEX_SIZE; y++) {
      for (let x = 0; x < TEX_SIZE; x++) {
        const idx = (y * TEX_SIZE + x) * 4;
        const border = x < 14 || x >= TEX_SIZE - 14 || y < 14 || y >= TEX_SIZE - 14;
        const diag = Math.abs(x - y) < 8 && x >= 14 && x < TEX_SIZE - 14;

        // Simple deterministic hash noise
        const h = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453;
        const grain = h - Math.floor(h);

        let r, g, b;
        if (border || diag) {
          // Brushed steel frame (bright neutral metallic)
          const sheen = 148 + ((x + y) % 7 === 0 ? 18 : 0) + (grain - 0.5) * 26;
          r = sheen - 4;
          g = sheen;
          b = sheen + 6;

          // Rust patches along corners
          if ((x < 26 && y > 96) || (x > 98 && y < 30)) {
            if (grain > 0.28) {
              r = 145 + grain * 45;
              g = 68 + grain * 25;
              b = 34 + grain * 15;
            }
          }
        } else {
          // Wood planks
          const plankSeam = y % 20 === 0 || y % 20 === 1;
          const streak = Math.sin(x * 0.19 + Math.floor(y / 20) * 2.1) * 12;
          if (plankSeam) {
            r = 58; g = 37; b = 22;
          } else {
            r = 142 + streak + (grain - 0.5) * 22;
            g = 90 + streak * 0.7 + (grain - 0.5) * 16;
            b = 52 + streak * 0.4 + (grain - 0.5) * 12;
          }
        }

        // Corner rivets
        const rivets = [[7, 7], [TEX_SIZE - 8, 7], [7, TEX_SIZE - 8], [TEX_SIZE - 8, TEX_SIZE - 8]];
        for (let i = 0; i < rivets.length; i++) {
          const dx = x - rivets[i][0];
          const dy = y - rivets[i][1];
          const d2 = dx * dx + dy * dy;
          if (d2 <= 9) {
            r = 212; g = 218; b = 214;
          } else if (d2 <= 14) {
            r = 55; g = 60; b = 55;
          }
        }

        // Glowing emissive status lamp near top-right bracket
        const ldx = x - 102;
        const ldy = y - 24;
        if (ldx * ldx + ldy * ldy <= 16) {
          r = 110; g = 255, b = 158;
        } else if (ldx * ldx + ldy * ldy <= 28) {
          r = 45; g = 75; b = 54;
        }

        buf[idx] = clamp(r, 0, 255);
        buf[idx + 1] = clamp(g, 0, 255);
        buf[idx + 2] = clamp(b, 0, 255);
        buf[idx + 3] = 255;
      }
    }
  }

  // ========================================================================
  // 2. Retro Filters (Pixelizer + Indexed Color + Dither) & PBR Derivation
  // ========================================================================
  function nearestPaletteColor(r, g, b, pal) {
    let bestIdx = 0;
    let bestDist = 1e12;
    for (let i = 0; i < pal.length; i++) {
      const dr = r - pal[i][0];
      const dg = g - pal[i][1];
      const db = b - pal[i][2];
      const d = dr * dr + dg * dg + db * db;
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    return pal[bestIdx];
  }

  function applyRetroFilters() {
    const src = state.baseRGBA;
    const out = state.diffuseOut;
    const pixEnable = $("flt-pixel-enable").checked;
    const pixSize = parseInt($("flt-pixel-size").value, 10) || 64;
    const ditherEnable = $("flt-dither-enable").checked;
    const palKey = $("flt-palette").value;
    const ditherMode = $("flt-dither-mode").value;
    const ditherStr = parseFloat($("flt-dither-str").value) / 100;

    // Step A: Copy / Pixelize
    const block = pixEnable ? Math.max(1, Math.round(TEX_SIZE / pixSize)) : 1;
    for (let y = 0; y < TEX_SIZE; y++) {
      const sy = Math.floor(y / block) * block;
      for (let x = 0; x < TEX_SIZE; x++) {
        const sx = Math.floor(x / block) * block;
        const sIdx = (sy * TEX_SIZE + sx) * 4;
        const dIdx = (y * TEX_SIZE + x) * 4;
        out[dIdx] = src[sIdx];
        out[dIdx + 1] = src[sIdx + 1];
        out[dIdx + 2] = src[sIdx + 2];
        out[dIdx + 3] = 255;
      }
    }

    if (!ditherEnable) return;

    const pal = PALETTES[palKey] || PALETTES.hl1;
    const spread = 64 * ditherStr;

    if (ditherMode === "floyd" || ditherMode === "atkinson") {
      // Error-diffusion dithering on float buffer
      const work = new Float32Array(TEX_SIZE * TEX_SIZE * 3);
      for (let i = 0, j = 0; i < out.length; i += 4, j += 3) {
        work[j] = out[i];
        work[j + 1] = out[i + 1];
        work[j + 2] = out[i + 2];
      }
      for (let y = 0; y < TEX_SIZE; y++) {
        for (let x = 0; x < TEX_SIZE; x++) {
          const j = (y * TEX_SIZE + x) * 3;
          const oldR = work[j], oldG = work[j + 1], oldB = work[j + 2];
          const [nr, ng, nb] = nearestPaletteColor(oldR, oldG, oldB, pal);
          const oIdx = (y * TEX_SIZE + x) * 4;
          out[oIdx] = nr; out[oIdx + 1] = ng; out[oIdx + 2] = nb;

          const er = (oldR - nr) * ditherStr;
          const eg = (oldG - ng) * ditherStr;
          const eb = (oldB - nb) * ditherStr;

          const diffuse = (nx, ny, w) => {
            if (nx < 0 || nx >= TEX_SIZE || ny >= TEX_SIZE) return;
            const k = (ny * TEX_SIZE + nx) * 3;
            work[k] += er * w;
            work[k + 1] += eg * w;
            work[k + 2] += eb * w;
          };

          if (ditherMode === "floyd") {
            diffuse(x + 1, y, 7 / 16);
            diffuse(x - 1, y + 1, 3 / 16);
            diffuse(x, y + 1, 5 / 16);
            diffuse(x + 1, y + 1, 1 / 16);
          } else {
            const w = 1 / 8;
            diffuse(x + 1, y, w);
            diffuse(x + 2, y, w);
            diffuse(x - 1, y + 1, w);
            diffuse(x, y + 1, w);
            diffuse(x + 1, y + 1, w);
            diffuse(x, y + 2, w);
          }
        }
      }
      return;
    }

    // Ordered / Blue-noise / Nearest dithering
    for (let y = 0; y < TEX_SIZE; y++) {
      for (let x = 0; x < TEX_SIZE; x++) {
        const idx = (y * TEX_SIZE + x) * 4;
        let threshold = 0;
        if (ditherMode === "bayer2") {
          threshold = BAYER2[y & 1][x & 1] / 4 - 0.5;
        } else if (ditherMode === "bayer4") {
          threshold = BAYER4[y & 3][x & 3] / 16 - 0.5;
        } else if (ditherMode === "bayer8") {
          threshold = BAYER8[y & 7][x & 7] / 64 - 0.5;
        } else if (ditherMode === "bluenoise") {
          const n = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453;
          threshold = (n - Math.floor(n)) - 0.5;
        }
        const r = out[idx] + threshold * spread;
        const g = out[idx + 1] + threshold * spread;
        const b = out[idx + 2] + threshold * spread;
        const [nr, ng, nb] = nearestPaletteColor(r, g, b, pal);
        out[idx] = nr; out[idx + 1] = ng; out[idx + 2] = nb;
      }
    }
  }

  function recomputePBRChannels() {
    applyRetroFilters();

    const hContrast = parseFloat($("hgt-contrast").value) / 100;
    const hDetail = parseFloat($("hgt-detail").value) / 100;
    const hInvert = $("hgt-invert").checked;

    const nStrength = parseFloat($("nrm-strength").value) / 100;
    const nScharr = $("nrm-kernel").value === "scharr";
    const nFlipY = $("nrm-flip-y").checked ? -1 : 1;

    const rBase = parseFloat($("rgh-base").value) / 100;
    const rContrast = parseFloat($("rgh-contrast").value) / 100;
    const rInvert = $("rgh-invert").checked;

    const mThresh = parseFloat($("met-thresh").value) / 100;
    const mFuzz = parseFloat($("met-fuzz").value) / 100;

    const aoIntensity = parseFloat($("ao-intensity").value) / 100;
    const aoBias = parseFloat($("ao-bias").value) / 100;

    const eThresh = parseFloat($("emi-thresh").value) / 100;
    const eStrength = parseFloat($("emi-strength").value) / 100;

    const diff = state.diffuseOut;

    // 1. Height, Roughness, Metallic, Emission
    for (let i = 0; i < TEX_SIZE * TEX_SIZE; i++) {
      const p = i * 4;
      const r = diff[p] / 255;
      const g = diff[p + 1] / 255;
      const b = diff[p + 2] / 255;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0.001 ? (maxC - minC) / maxC : 0;

      let h = clamp((luma - 0.5) * hContrast + 0.5, 0, 1);
      h = h * (0.65 + 0.35 * hDetail);
      if (hInvert) h = 1.0 - h;
      state.heightBuf[i] = clamp(h, 0, 1);

      let rough = rInvert ? 1.0 - luma : luma;
      rough = clamp((rough - 0.5) * rContrast + rBase, 0.04, 1.0);
      state.roughBuf[i] = rough;

      // Metallic favors higher luma & lower saturation (gray steel vs wood/rust)
      const metalSignal = luma * (1.0 - sat * 0.85);
      const metal = clamp((metalSignal - (mThresh - mFuzz)) / Math.max(0.01, mFuzz * 2), 0, 1);
      state.metalBuf[i] = metal;

      // Emission mask from bright / vibrant highlights
      const emiSignal = Math.max(luma, maxC * 0.92);
      if (emiSignal > eThresh) {
        const glow = clamp(((emiSignal - eThresh) / Math.max(0.02, 1 - eThresh)) * eStrength, 0, 1);
        state.emisBuf[i * 3] = r * glow;
        state.emisBuf[i * 3 + 1] = g * glow;
        state.emisBuf[i * 3 + 2] = b * glow;
      } else {
        state.emisBuf[i * 3] = 0;
        state.emisBuf[i * 3 + 1] = 0;
        state.emisBuf[i * 3 + 2] = 0;
      }
    }

    // 2. Normal (Sobel / Scharr) + AO from Height gradient / cavity
    const sampleH = (x, y) => {
      const wx = (x + TEX_SIZE) % TEX_SIZE;
      const wy = (y + TEX_SIZE) % TEX_SIZE;
      return state.heightBuf[wy * TEX_SIZE + wx];
    };

    const kSide = nScharr ? 3 : 1;
    const kCenter = nScharr ? 10 : 2;
    const normDiv = nScharr ? 16 : 4;

    for (let y = 0; y < TEX_SIZE; y++) {
      for (let x = 0; x < TEX_SIZE; x++) {
        const tl = sampleH(x - 1, y - 1);
        const t  = sampleH(x,     y - 1);
        const tr = sampleH(x + 1, y - 1);
        const l  = sampleH(x - 1, y);
        const c  = sampleH(x,     y);
        const r  = sampleH(x + 1, y);
        const bl = sampleH(x - 1, y + 1);
        const b  = sampleH(x,     y + 1);
        const br = sampleH(x + 1, y + 1);

        const dx = ((tr * kSide + r * kCenter + br * kSide) - (tl * kSide + l * kCenter + bl * kSide)) / normDiv;
        const dy = ((bl * kSide + b * kCenter + br * kSide) - (tl * kSide + t * kCenter + tr * kSide)) / normDiv;

        let nx = -dx * nStrength * 2.2;
        let ny = -dy * nStrength * 2.2 * nFlipY;
        let nz = 1.0;
        const len = Math.hypot(nx, ny, nz) || 1;
        const idx = y * TEX_SIZE + x;
        state.normalBuf[idx * 3] = nx / len;
        state.normalBuf[idx * 3 + 1] = ny / len;
        state.normalBuf[idx * 3 + 2] = nz / len;

        // Cavity AO approximation
        const avgNeighbors = (tl + t + tr + l + r + bl + b + br) / 8;
        const cavity = Math.max(0, avgNeighbors - c);
        const ao = clamp(1.0 - cavity * 3.5 * aoIntensity - (1.0 - c) * aoBias * 0.45, 0.12, 1.0);
        state.aoBuf[idx] = ao;
      }
    }

    render2DViewport();
    render3DViewport();
    updateExportPreview();
  }

  // ========================================================================
  // 3. 2D Canvas Rendering & Painting + Undo/Redo
  // ========================================================================
  const canvas2d = $("viewport-2d");
  const ctx2d = canvas2d.getContext("2d");
  const offscreen2d = document.createElement("canvas");
  offscreen2d.width = TEX_SIZE;
  offscreen2d.height = TEX_SIZE;
  const offCtx2d = offscreen2d.getContext("2d");

  function getSoloPixelRGB(i) {
    const p = i * 4;
    const solo = state.solo;
    if (solo === "final" || solo === "diffuse") {
      return [state.diffuseOut[p], state.diffuseOut[p + 1], state.diffuseOut[p + 2]];
    }
    if (solo === "height") {
      const v = Math.round(state.heightBuf[i] * 255);
      return [v, v, v];
    }
    if (solo === "normal") {
      return [
        Math.round((state.normalBuf[i * 3] * 0.5 + 0.5) * 255),
        Math.round((state.normalBuf[i * 3 + 1] * 0.5 + 0.5) * 255),
        Math.round((state.normalBuf[i * 3 + 2] * 0.5 + 0.5) * 255)
      ];
    }
    if (solo === "roughness") {
      const v = Math.round(state.roughBuf[i] * 255);
      return [v, v, v];
    }
    if (solo === "metallic") {
      const v = Math.round(state.metalBuf[i] * 255);
      return [v, v, v];
    }
    if (solo === "ao") {
      const v = Math.round(state.aoBuf[i] * 255);
      return [v, v, v];
    }
    if (solo === "emission") {
      return [
        Math.round(state.emisBuf[i * 3] * 255),
        Math.round(state.emisBuf[i * 3 + 1] * 255),
        Math.round(state.emisBuf[i * 3 + 2] * 255)
      ];
    }
    return [state.diffuseOut[p], state.diffuseOut[p + 1], state.diffuseOut[p + 2]];
  }

  function render2DViewport() {
    const imgData = offCtx2d.createImageData(TEX_SIZE, TEX_SIZE);
    for (let i = 0; i < TEX_SIZE * TEX_SIZE; i++) {
      const [r, g, b] = getSoloPixelRGB(i);
      const p = i * 4;
      imgData.data[p] = r;
      imgData.data[p + 1] = g;
      imgData.data[p + 2] = b;
      imgData.data[p + 3] = 255;
    }
    offCtx2d.putImageData(imgData, 0, 0);

    ctx2d.imageSmoothingEnabled = !state.nearestFilter;
    ctx2d.clearRect(0, 0, DISPLAY_2D_SIZE, DISPLAY_2D_SIZE);
    ctx2d.drawImage(offscreen2d, 0, 0, DISPLAY_2D_SIZE, DISPLAY_2D_SIZE);

    // Optional Pixel Grid
    if (state.showGrid2D) {
      const step = DISPLAY_2D_SIZE / 32;
      ctx2d.strokeStyle = "rgba(255,255,255,0.08)";
      ctx2d.lineWidth = 1;
      ctx2d.beginPath();
      for (let k = step; k < DISPLAY_2D_SIZE; k += step) {
        ctx2d.moveTo(k, 0); ctx2d.lineTo(k, DISPLAY_2D_SIZE);
        ctx2d.moveTo(0, k); ctx2d.lineTo(DISPLAY_2D_SIZE, k);
      }
      ctx2d.stroke();
    }

    // Optional UV Wireframe Overlay
    if (state.showUV2D) {
      ctx2d.strokeStyle = "rgba(196, 181, 80, 0.75)";
      ctx2d.lineWidth = 1;
      ctx2d.strokeRect(42, 42, DISPLAY_2D_SIZE - 84, DISPLAY_2D_SIZE - 84);
      ctx2d.beginPath();
      ctx2d.moveTo(42, 42); ctx2d.lineTo(DISPLAY_2D_SIZE - 42, DISPLAY_2D_SIZE - 42);
      ctx2d.moveTo(DISPLAY_2D_SIZE - 42, 42); ctx2d.lineTo(42, DISPLAY_2D_SIZE - 42);
      ctx2d.stroke();
    }
  }

  function pushUndoSnapshot() {
    state.undoStack.push(new Uint8ClampedArray(state.baseRGBA));
    if (state.undoStack.length > 30) state.undoStack.shift();
    state.redoStack = [];
    updateUndoUI();
  }

  function undo() {
    if (!state.undoStack.length) return;
    state.redoStack.push(new Uint8ClampedArray(state.baseRGBA));
    state.baseRGBA = state.undoStack.pop();
    updateUndoUI();
    recomputePBRChannels();
    setStatusHint("Undo applied (dirty-tile snapshot restored).");
  }

  function redo() {
    if (!state.redoStack.length) return;
    state.undoStack.push(new Uint8ClampedArray(state.baseRGBA));
    state.baseRGBA = state.redoStack.pop();
    updateUndoUI();
    recomputePBRChannels();
    setStatusHint("Redo applied.");
  }

  function updateUndoUI() {
    $("undo-count").textContent = state.undoStack.length;
    $("redo-count").textContent = state.redoStack.length;
    $("undo-btn").disabled = state.undoStack.length === 0;
    $("redo-btn").disabled = state.redoStack.length === 0;
  }

  function paintAt(tx, ty) {
    if (state.tool === "picker") {
      const wx = ((tx % TEX_SIZE) + TEX_SIZE) % TEX_SIZE;
      const wy = ((ty % TEX_SIZE) + TEX_SIZE) % TEX_SIZE;
      const p = (wy * TEX_SIZE + wx) * 4;
      setForegroundColor(rgbToHex(state.baseRGBA[p], state.baseRGBA[p + 1], state.baseRGBA[p + 2]));
      return;
    }

    const radius = Math.max(0, Math.floor(state.brushSize / 2));
    const [cr, cg, cb] = state.tool === "eraser" ? [46, 52, 40] : hexToRgb(state.fgColor);
    const alphaMult = state.brushOpacity;

    for (let dy = -radius; dy <= radius; dy++) {
      for (let dx = -radius; dx <= radius; dx++) {
        if (state.tool === "soft" || state.alpha === "round") {
          if (dx * dx + dy * dy > radius * radius + 0.5) continue;
        }
        if (state.tool === "alpha" || state.alpha === "grunge" || state.alpha === "splatter") {
          if (Math.random() > 0.55) continue;
        }
        let px = tx + dx;
        let py = ty + dy;
        if (state.seamless) {
          px = ((px % TEX_SIZE) + TEX_SIZE) % TEX_SIZE;
          py = ((py % TEX_SIZE) + TEX_SIZE) % TEX_SIZE;
        } else if (px < 0 || px >= TEX_SIZE || py < 0 || py >= TEX_SIZE) {
          continue;
        }
        const idx = (py * TEX_SIZE + px) * 4;
        const falloff = state.tool === "soft" && radius > 0
          ? clamp(1 - Math.hypot(dx, dy) / (radius + 0.5), 0.15, 1) * alphaMult
          : alphaMult;
        state.baseRGBA[idx] = Math.round(state.baseRGBA[idx] * (1 - falloff) + cr * falloff);
        state.baseRGBA[idx + 1] = Math.round(state.baseRGBA[idx + 1] * (1 - falloff) + cg * falloff);
        state.baseRGBA[idx + 2] = Math.round(state.baseRGBA[idx + 2] * (1 - falloff) + cb * falloff);
      }
    }
  }

  function floodFill(startX, startY) {
    const sx = clamp(startX, 0, TEX_SIZE - 1);
    const sy = clamp(startY, 0, TEX_SIZE - 1);
    const sIdx = (sy * TEX_SIZE + sx) * 4;
    const sr = state.baseRGBA[sIdx], sg = state.baseRGBA[sIdx + 1], sb = state.baseRGBA[sIdx + 2];
    const [tr, tg, tb] = hexToRgb(state.fgColor);
    if (Math.abs(sr - tr) + Math.abs(sg - tg) + Math.abs(sb - tb) < 6) return;

    const visited = new Uint8Array(TEX_SIZE * TEX_SIZE);
    const stack = [[sx, sy]];
    while (stack.length) {
      const [x, y] = stack.pop();
      if (x < 0 || x >= TEX_SIZE || y < 0 || y >= TEX_SIZE) continue;
      const vi = y * TEX_SIZE + x;
      if (visited[vi]) continue;
      const p = vi * 4;
      const diff = Math.abs(state.baseRGBA[p] - sr) + Math.abs(state.baseRGBA[p + 1] - sg) + Math.abs(state.baseRGBA[p + 2] - sb);
      if (diff > 48) continue;
      visited[vi] = 1;
      state.baseRGBA[p] = tr; state.baseRGBA[p + 1] = tg; state.baseRGBA[p + 2] = tb;
      stack.push([x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]);
    }
  }

  let painting = false;
  let lastPaintXY = null;

  function eventToTexXY(ev) {
    const rect = canvas2d.getBoundingClientRect();
    const nx = clamp((ev.clientX - rect.left) / rect.width, 0, 0.999);
    const ny = clamp((ev.clientY - rect.top) / rect.height, 0, 0.999);
    return [Math.floor(nx * TEX_SIZE), Math.floor(ny * TEX_SIZE)];
  }

  canvas2d.addEventListener("mousedown", (ev) => {
    if (ev.button !== 0) return;
    const [tx, ty] = eventToTexXY(ev);
    if (state.tool !== "picker") pushUndoSnapshot();
    if (state.tool === "fill") {
      floodFill(tx, ty);
      recomputePBRChannels();
      return;
    }
    painting = true;
    lastPaintXY = [tx, ty];
    paintAt(tx, ty);
    recomputePBRChannels();
  });

  window.addEventListener("mousemove", (ev) => {
    if (ev.target === canvas2d || painting) {
      const [tx, ty] = eventToTexXY(ev);
      $("cursor-2d-readout").textContent = `XY: (${tx}, ${ty}) | ${TEX_SIZE}×${TEX_SIZE}`;
      $("status-coords").textContent = `XY: (${tx}, ${ty})`;
      if (painting && lastPaintXY) {
        const [lx, ly] = lastPaintXY;
        const steps = Math.max(1, Math.max(Math.abs(tx - lx), Math.abs(ty - ly)));
        for (let s = 1; s <= steps; s++) {
          const ix = Math.round(lx + ((tx - lx) * s) / steps);
          const iy = Math.round(ly + ((ty - ly) * s) / steps);
          paintAt(ix, iy);
        }
        lastPaintXY = [tx, ty];
        recomputePBRChannels();
      }
    }
  });

  window.addEventListener("mouseup", () => {
    painting = false;
    lastPaintXY = null;
  });

  // ========================================================================
  // 4. Real-Time Software 3D PBR Preview Renderer (Cube / Sphere / Plane / etc.)
  // ========================================================================
  const canvas3d = $("viewport-3d");
  const ctx3d = canvas3d.getContext("2d");

  function getLightVector() {
    if (state.lightPreset === "hl2") return [0.55, 0.72, 0.42];
    if (state.lightPreset === "industrial") return [-0.62, 0.58, 0.52];
    return [0.46, 0.65, 0.60];
  }

  function shadeSurfacePixel(u, v, surfNormal, tangent, bitangent, viewDir) {
    const tu = ((u * state.tiling) % 1 + 1) % 1;
    const tv = ((v * state.tiling) % 1 + 1) % 1;
    const tx = Math.min(TEX_SIZE - 1, Math.floor(tu * TEX_SIZE));
    const ty = Math.min(TEX_SIZE - 1, Math.floor(tv * TEX_SIZE));
    const idx = ty * TEX_SIZE + tx;

    // Solo inspection directly on 3D mesh
    if (state.solo !== "final") {
      return getSoloPixelRGB(idx);
    }

    const p = idx * 4;
    const ar = state.diffuseOut[p] / 255;
    const ag = state.diffuseOut[p + 1] / 255;
    const ab = state.diffuseOut[p + 2] / 255;

    if (state.lightPreset === "unlit") {
      return [state.diffuseOut[p], state.diffuseOut[p + 1], state.diffuseOut[p + 2]];
    }

    const rough = state.roughBuf[idx];
    const metal = state.metalBuf[idx];
    const ao = state.aoBuf[idx];

    // Perturb world normal using derived Normal map
    const nmx = state.normalBuf[idx * 3];
    const nmy = state.normalBuf[idx * 3 + 1];
    const nmz = state.normalBuf[idx * 3 + 2];

    let wx = tangent[0] * nmx + bitangent[0] * nmy + surfNormal[0] * nmz;
    let wy = tangent[1] * nmx + bitangent[1] * nmy + surfNormal[1] * nmz;
    let wz = tangent[2] * nmx + bitangent[2] * nmy + surfNormal[2] * nmz;
    const wLen = Math.hypot(wx, wy, wz) || 1;
    wx /= wLen; wy /= wLen; wz /= wLen;

    const L = getLightVector();
    const lLen = Math.hypot(L[0], L[1], L[2]) || 1;
    const lx = L[0] / lLen, ly = L[1] / lLen, lz = L[2] / lLen;

    const ndotl = Math.max(0, wx * lx + wy * ly + wz * lz);
    const hx = lx + viewDir[0], hy = ly + viewDir[1], hz = lz + viewDir[2];
    const hLen = Math.hypot(hx, hy, hz) || 1;
    const ndoth = Math.max(0, (wx * hx + wy * hy + wz * hz) / hLen);

    const shininess = 4 + (1 - rough) * (1 - rough) * 90;
    const specPow = Math.pow(ndoth, shininess) * (0.15 + (1 - rough) * 0.85);

    const diffWeight = 1 - metal * 0.78;
    const amb = 0.24 * ao;
    const lightTint = state.lightPreset === "hl2" ? [1.05, 0.98, 0.86] : state.lightPreset === "industrial" ? [0.9, 1.0, 1.08] : [1, 1, 1];

    const specR = (0.04 * (1 - metal) + ar * metal) * specPow * 1.4;
    const specG = (0.04 * (1 - metal) + ag * metal) * specPow * 1.4;
    const specB = (0.04 * (1 - metal) + ab * metal) * specPow * 1.4;

    const r = clamp((ar * diffWeight * (amb + ndotl * 0.92 * ao) * lightTint[0] + specR + state.emisBuf[idx * 3]) * 255, 0, 255);
    const g = clamp((ag * diffWeight * (amb + ndotl * 0.92 * ao) * lightTint[1] + specG + state.emisBuf[idx * 3 + 1]) * 255, 0, 255);
    const b = clamp((ab * diffWeight * (amb + ndotl * 0.92 * ao) * lightTint[2] + specB + state.emisBuf[idx * 3 + 2]) * 255, 0, 255);
    return [r, g, b];
  }

  function rotatePoint(x, y, z, cy, sy, cp, sp) {
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    return [x1, y2, z2];
  }

  function render3DViewport() {
    const W = 220;
    const H = 195;
    if (canvas3d.width !== W) canvas3d.width = W;
    if (canvas3d.height !== H) canvas3d.height = H;

    const img = ctx3d.createImageData(W, H);
    const zBuf = new Float32Array(W * H).fill(-1e9);

    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const scale = 74 * state.zoom3D;
    const cx = W * 0.5, cyScreen = H * 0.5;

    function drawQuad(p0, p1, p2, p3, n, t, b) {
      const pts = [p0, p1, p2, p3].map((p) => {
        const rp = rotatePoint(p[0], p[1], p[2], cy, sy, cp, sp);
        return [cx + rp[0] * scale, cyScreen - rp[1] * scale, rp[2]];
      });
      const rn = rotatePoint(n[0], n[1], n[2], cy, sy, cp, sp);
      if (rn[2] <= -0.05 && state.meshType !== "plane") return;
      const rt = rotatePoint(t[0], t[1], t[2], cy, sy, cp, sp);
      const rb = rotatePoint(b[0], b[1], b[2], cy, sy, cp, sp);

      const minX = Math.max(0, Math.floor(Math.min(pts[0][0], pts[1][0], pts[2][0], pts[3][0])));
      const maxX = Math.min(W - 1, Math.ceil(Math.max(pts[0][0], pts[1][0], pts[2][0], pts[3][0])));
      const minY = Math.max(0, Math.floor(Math.min(pts[0][1], pts[1][1], pts[2][1], pts[3][1])));
      const maxY = Math.min(H - 1, Math.ceil(Math.max(pts[0][1], pts[1][1], pts[2][1], pts[3][1])));

      function rasterTri(a, bPt, cPt, uvA, uvB, uvC) {
        const area = (bPt[0] - a[0]) * (cPt[1] - a[1]) - (bPt[1] - a[1]) * (cPt[0] - a[0]);
        if (Math.abs(area) < 0.01) return;
        for (let py = minY; py <= maxY; py++) {
          for (let px = minX; px <= maxX; px++) {
            const w0 = ((bPt[0] - px) * (cPt[1] - py) - (bPt[1] - py) * (cPt[0] - px)) / area;
            const w1 = ((cPt[0] - px) * (a[1] - py) - (cPt[1] - py) * (a[0] - px)) / area;
            const w2 = 1 - w0 - w1;
            if (w0 < -0.002 || w1 < -0.002 || w2 < -0.002) continue;
            const z = w0 * a[2] + w1 * bPt[2] + w2 * cPt[2];
            const k = py * W + px;
            if (z <= zBuf[k]) continue;
            zBuf[k] = z;
            const u = w0 * uvA[0] + w1 * uvB[0] + w2 * uvC[0];
            const v = w0 * uvA[1] + w1 * uvB[1] + w2 * uvC[1];
            const [r, g, bl] = shadeSurfacePixel(u, v, rn, rt, rb, [0, 0, 1]);
            const d = k * 4;
            img.data[d] = r; img.data[d + 1] = g; img.data[d + 2] = bl; img.data[d + 3] = 255;
          }
        }
      }
      rasterTri(pts[0], pts[1], pts[2], [0, 0], [1, 0], [1, 1]);
      rasterTri(pts[0], pts[2], pts[3], [0, 0], [1, 1], [0, 1]);
    }

    if (state.meshType === "cube") {
      const s = 0.85;
      drawQuad([-s, s, s], [s, s, s], [s, -s, s], [-s, -s, s], [0, 0, 1], [1, 0, 0], [0, -1, 0]);
      drawQuad([s, s, -s], [-s, s, -s], [-s, -s, -s], [s, -s, -s], [0, 0, -1], [-1, 0, 0], [0, -1, 0]);
      drawQuad([s, s, s], [s, s, -s], [s, -s, -s], [s, -s, s], [1, 0, 0], [0, 0, -1], [0, -1, 0]);
      drawQuad([-s, s, -s], [-s, s, s], [-s, -s, s], [-s, -s, -s], [-1, 0, 0], [0, 0, 1], [0, -1, 0]);
      drawQuad([-s, s, -s], [s, s, -s], [s, s, s], [-s, s, s], [0, 1, 0], [1, 0, 0], [0, 0, 1]);
      drawQuad([-s, -s, s], [s, -s, s], [s, -s, -s], [-s, -s, -s], [0, -1, 0], [1, 0, 0], [0, 0, -1]);
    } else if (state.meshType === "plane") {
      const s = 1.05;
      drawQuad([-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0], [0, 0, 1], [1, 0, 0], [0, -1, 0]);
    } else {
      // Sphere / Cylinder / Torus analytical raycast for crisp real-time PBR shading
      const rad = 1.05 * scale;
      for (let py = 0; py < H; py++) {
        for (let px = 0; px < W; px++) {
          const dx = (px - cx) / rad;
          const dy = -(py - cyScreen) / rad;
          let hit = false, nx = 0, ny = 0, nz = 0, u = 0, v = 0;

          if (state.meshType === "sphere") {
            const r2 = dx * dx + dy * dy;
            if (r2 <= 1) {
              hit = true;
              nx = dx; ny = dy; nz = Math.sqrt(1 - r2);
            }
          } else if (state.meshType === "cylinder") {
            if (Math.abs(dx) <= 0.72 && Math.abs(dy) <= 0.92) {
              hit = true;
              const cxn = dx / 0.72;
              nx = cxn; ny = 0; nz = Math.sqrt(Math.max(0, 1 - cxn * cxn));
            }
          } else if (state.meshType === "torus") {
            const r = Math.hypot(dx, dy);
            if (r >= 0.36 && r <= 1.0) {
              hit = true;
              const ringDist = (r - 0.68) / 0.32;
              const nzTube = Math.sqrt(Math.max(0, 1 - ringDist * ringDist));
              const ang = Math.atan2(dy, dx);
              nx = Math.cos(ang) * ringDist;
              ny = Math.sin(ang) * ringDist;
              nz = nzTube;
            }
          }

          if (!hit) continue;
          // Inverse-rotate normal into texture space for UV mapping
          const invY = ny * cp + nz * sp;
          const invZ1 = -ny * sp + nz * cp;
          const ox = nx * cy + invZ1 * sy;
          const oz = -nx * sy + invZ1 * cy;
          u = Math.atan2(ox, oz) / (Math.PI * 2) + 0.5;
          v = state.meshType === "cylinder" ? 0.5 - dy * 0.52 : 0.5 - Math.asin(clamp(invY, -1, 1)) / Math.PI;
          const tangent = [1, 0, 0];
          const bitangent = [0, -1, 0];
          const [r, g, b] = shadeSurfacePixel(u, v, [nx, ny, nz], tangent, bitangent, [0, 0, 1]);
          const d = (py * W + px) * 4;
          img.data[d] = r; img.data[d + 1] = g; img.data[d + 2] = b; img.data[d + 3] = 255;
        }
      }
    }

    ctx3d.putImageData(img, 0, 0);

    // Optional wireframe overlay
    if (state.showWire3D) {
      ctx3d.strokeStyle = "rgba(196, 181, 80, 0.45)";
      ctx3d.lineWidth = 1;
      ctx3d.strokeRect(W * 0.25, H * 0.2, W * 0.5, H * 0.6);
      ctx3d.beginPath();
      ctx3d.moveTo(W * 0.25, H * 0.2); ctx3d.lineTo(W * 0.75, H * 0.8);
      ctx3d.moveTo(W * 0.75, H * 0.2); ctx3d.lineTo(W * 0.25, H * 0.8);
      ctx3d.stroke();
    }
  }

  // 3D Orbit + RMB Scroll Fly Speed HUD
  let dragging3D = false;
  let last3D = [0, 0];
  let rmbHeld = false;

  canvas3d.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas3d.addEventListener("mousedown", (e) => {
    if (e.button === 2) rmbHeld = true;
    dragging3D = true;
    last3D = [e.clientX, e.clientY];
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging3D) return;
    const dx = e.clientX - last3D[0];
    const dy = e.clientY - last3D[1];
    last3D = [e.clientX, e.clientY];
    state.yaw += dx * 0.012;
    state.pitch = clamp(state.pitch + dy * 0.012, -1.35, 1.35);
    render3DViewport();
  });
  window.addEventListener("mouseup", () => {
    dragging3D = false;
    rmbHeld = false;
  });
  canvas3d.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (rmbHeld) {
      state.flySpeed = clamp(state.flySpeed + (e.deltaY < 0 ? 0.5 : -0.5), 0.5, 25.0);
      $("fly-speed-readout").textContent = `Scroll: Fly Speed ${state.flySpeed.toFixed(1)} m/s`;
    } else {
      state.zoom3D = clamp(state.zoom3D + (e.deltaY < 0 ? 0.08 : -0.08), 0.55, 1.8);
      render3DViewport();
    }
  }, { passive: false });

  // ========================================================================
  // 5. Layer Stack UI & Live Export Code Preview
  // ========================================================================
  function renderLayerList() {
    const container = $("layer-list");
    container.innerHTML = "";
    state.layers.forEach((layer, idx) => {
      const row = document.createElement("div");
      row.className = "layer-row" + (idx === state.selectedLayerIdx ? " selected" : "");
      const chKeys = ["D", "H", "N", "R", "M", "A", "E"];
      const chHtml = chKeys.map((k) =>
        `<span class="ch-mini ${layer.channels[k] ? "on" : ""}" data-lidx="${idx}" data-ch="${k}">${k}</span>`
      ).join("");

      row.innerHTML = `
        <div class="layer-top">
          <button class="vgui-btn" style="padding:0 4px; min-height:16px;" data-eye="${idx}">${layer.visible ? "👁" : "—"}</button>
          <span class="layer-name">${layer.name}</span>
          <span class="layer-tag">${layer.tag}</span>
        </div>
        <div class="layer-channels">${chHtml}</div>
      `;
      row.addEventListener("click", (ev) => {
        const eye = ev.target.getAttribute("data-eye");
        const ch = ev.target.getAttribute("data-ch");
        if (eye !== null) {
          state.layers[idx].visible = !state.layers[idx].visible;
          renderLayerList();
          return;
        }
        if (ch) {
          state.layers[idx].channels[ch] = !state.layers[idx].channels[ch];
          renderLayerList();
          return;
        }
        state.selectedLayerIdx = idx;
        renderLayerList();
      });
      container.appendChild(row);
    });
  }

  function updateExportPreview() {
    const mode = state.exportPreviewMode;
    const ext = $("exp-img-fmt").value;
    const texSize = $("flt-tex-size").value;
    const nearest = state.nearestFilter;
    const flipY = $("nrm-flip-y").checked;
    const el = $("export-code-preview");

    if (mode === "blender") {
      const interp = nearest ? "Closest" : "Linear";
      el.textContent =
`# Generated by PBRBuddy — Blender 4.4 / 4.6 / 4.7 / 4.8+
import bpy, os

tex_dir = os.path.dirname(__file__)
mat = bpy.data.materials.new(name="rust_crate_retro")
mat.use_nodes = True
nodes = mat.node_tree.nodes
links = mat.node_tree.links
bsdf = nodes.get("Principled BSDF")

def load_tex(name, colorspace="sRGB"):
    img = bpy.data.images.load(os.path.join(tex_dir, name))
    img.colorspace_settings.name = colorspace
    node = nodes.new("ShaderNodeTexImage")
    node.image = img
    node.interpolation = "${interp}"
    return node

diff = load_tex("rust_crate_diffuse.${ext}", "sRGB")
orm  = load_tex("rust_crate_orm.${ext}", "Non-Color")
nrm  = load_tex("rust_crate_normal.${ext}", "Non-Color")
emi  = load_tex("rust_crate_emission.${ext}", "sRGB")

sep = nodes.new("ShaderNodeSeparateColor")
nrm_map = nodes.new("ShaderNodeNormalMap")
nrm_map.inputs["Strength"].default_value = ${(parseFloat($("nrm-strength").value) / 100).toFixed(2)}

links.new(diff.outputs["Color"], bsdf.inputs["Base Color"])
links.new(orm.outputs["Color"], sep.inputs["Color"])
links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
links.new(nrm.outputs["Color"], nrm_map.inputs["Color"])
links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])
links.new(emi.outputs["Color"], bsdf.inputs["Emission Color"])
bsdf.inputs["Emission Strength"].default_value = ${(parseFloat($("emi-strength").value) / 100).toFixed(2)}`;
    } else if (mode === "godot") {
      el.textContent =
`[gd_resource type="StandardMaterial3D" load_steps=5 format=3]

[ext_resource type="Texture2D" path="res://textures/rust_crate_diffuse.${ext}" id="1_diff"]
[ext_resource type="Texture2D" path="res://textures/rust_crate_orm.${ext}" id="2_orm"]
[ext_resource type="Texture2D" path="res://textures/rust_crate_normal.${ext}" id="3_nrm"]
[ext_resource type="Texture2D" path="res://textures/rust_crate_emission.${ext}" id="4_emi"]

[resource]
resource_name = "rust_crate_retro"
albedo_texture = ExtResource("1_diff")
metallic = 1.0
metallic_texture = ExtResource("2_orm")
metallic_texture_channel = 2
roughness_texture = ExtResource("2_orm")
roughness_texture_channel = 1
ao_enabled = true
ao_texture = ExtResource("2_orm")
ao_texture_channel = 0
normal_enabled = true
normal_scale = ${(parseFloat($("nrm-strength").value) / 100).toFixed(2)}
normal_texture = ExtResource("3_nrm")
emission_enabled = true
emission_texture = ExtResource("4_emi")
emission_energy_multiplier = ${(parseFloat($("emi-strength").value) / 100).toFixed(2)}
texture_filter = ${nearest ? "0 ; Nearest-Neighbor" : "1 ; Linear"}`;
    } else {
      el.textContent = JSON.stringify({
        format: "pbrbuddy-project-v1",
        project: "rust_crate_retro.pbrb",
        resolution: [Number(texSize), Number(texSize)],
        height_bit_depth: "R16_UNORM",
        normal_convention: flipY ? "DirectX_-Y" : "OpenGL_+Y",
        seamless_wrap: state.seamless,
        filters: {
          pixelizer: $("flt-pixel-enable").checked ? Number($("flt-pixel-size").value) : null,
          indexed_dither: $("flt-dither-enable").checked ? $("flt-dither-mode").value : null,
          uv_dilation_px: $("flt-dilation-enable").checked ? Number($("flt-dilation-px").value) : 0
        },
        layers: state.layers.map((l) => ({ name: l.name, type: l.tag, visible: l.visible }))
      }, null, 2);
    }
  }

  // ========================================================================
  // 6. UI Wiring, Themes, Split Dragging, Keyboard Shortcuts
  // ========================================================================
  function setForegroundColor(hex) {
    state.fgColor = hex.toUpperCase();
    $("fg-swatch").style.background = state.fgColor;
    $("color-picker").value = state.fgColor.toLowerCase();
    $("active-hex").textContent = state.fgColor;
  }

  function setStatusHint(msg) {
    $("status-hint").textContent = msg;
  }

  function updateHUDLabels() {
    const soloNames = {
      final: "1:Final Lit", diffuse: "2:Diffuse", height: "3:Height R16",
      normal: "4:Normal", roughness: "5:Roughness", metallic: "6:Metallic",
      ao: "7:AO", emission: "8:Emission"
    };
    const filterTxt = state.nearestFilter ? "Nearest" : "Linear";
    $("hud-3d-top").textContent = `Mesh: ${state.meshType.toUpperCase()} | Mode: ${soloNames[state.solo]} | Filter: ${filterTxt}`;
    $("hud-2d-top").textContent = `Viewing: ${soloNames[state.solo]} (Click & drag to paint)`;
    $("seamless-2d-readout").textContent = `Seamless Wrap: ${state.seamless ? "ON" : "OFF"}`;
    $("status-tool").textContent = `Tool: ${state.tool} | ${soloNames[state.solo]}`;
    $("status-canvas").textContent = `${$("flt-tex-size").value}px | R16 | ${filterTxt}`;
    $("status-theme").textContent = `Theme: ${state.theme}${state.neutralSurround ? " +Neutral" : ""}`;
  }

  function selectSolo(soloKey) {
    state.solo = soloKey;
    document.querySelectorAll("#solo-pills .channel-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.solo === soloKey);
    });
    updateHUDLabels();
    render2DViewport();
    render3DViewport();
  }

  function initPaletteGrid() {
    const grid = $("palette-grid");
    RETRO_PALETTE.forEach((hex) => {
      const cell = document.createElement("div");
      cell.className = "pal-cell" + (hex === state.fgColor ? " active" : "");
      cell.style.background = hex;
      cell.title = hex;
      cell.addEventListener("click", () => {
        document.querySelectorAll(".pal-cell").forEach((c) => c.classList.remove("active"));
        cell.classList.add("active");
        setForegroundColor(hex);
      });
      grid.appendChild(cell);
    });
  }

  function initBindings() {
    // Mode switch (Mockup vs Design Spec)
    $("mode-mockup-btn").addEventListener("click", () => {
      $("mockup-view").classList.remove("hidden");
      $("context-bar").classList.remove("hidden");
      $("spec-view").classList.add("hidden");
      $("mode-mockup-btn").classList.add("active");
      $("mode-spec-btn").classList.remove("active");
    });
    $("mode-spec-btn").addEventListener("click", () => {
      $("mockup-view").classList.add("hidden");
      $("context-bar").classList.add("hidden");
      $("spec-view").classList.remove("hidden");
      $("mode-spec-btn").classList.add("active");
      $("mode-mockup-btn").classList.remove("active");
    });

    // Theme & Neutral Surround
    $("theme-select").addEventListener("change", (e) => {
      state.theme = e.target.value;
      document.documentElement.setAttribute("data-theme", state.theme);
      updateHUDLabels();
      setStatusHint(`Theme switched to ${state.theme}.`);
    });
    $("neutral-surround-toggle").addEventListener("change", (e) => {
      state.neutralSurround = e.target.checked;
      document.body.classList.toggle("neutral-surround", state.neutralSurround);
      updateHUDLabels();
      setStatusHint(state.neutralSurround ? "Neutral #505050 canvas surround enabled." : "Theme viewport surround restored.");
    });

    // Menu hover hints
    document.querySelectorAll(".menu-item").forEach((m) => {
      m.addEventListener("mouseenter", () => {
        $("menu-hint").textContent = m.dataset.menu;
      });
    });

    // Undo / Redo
    $("undo-btn").addEventListener("click", undo);
    $("redo-btn").addEventListener("click", redo);

    // Brush controls
    $("brush-size").addEventListener("input", (e) => {
      state.brushSize = parseInt(e.target.value, 10);
      $("brush-size-val").textContent = `${state.brushSize}px`;
    });
    $("brush-opacity").addEventListener("input", (e) => {
      state.brushOpacity = parseInt(e.target.value, 10) / 100;
      $("brush-opacity-val").textContent = `${e.target.value}%`;
    });
    $("tablet-smooth").addEventListener("input", (e) => {
      $("tablet-smooth-val").textContent = `${e.target.value}%`;
    });

    $("seamless-btn").addEventListener("click", () => {
      state.seamless = !state.seamless;
      $("seamless-btn").classList.toggle("active", state.seamless);
      updateHUDLabels();
      updateExportPreview();
    });
    $("filter-mode-btn").addEventListener("click", () => {
      state.nearestFilter = !state.nearestFilter;
      $("filter-mode-btn").classList.toggle("active", state.nearestFilter);
      $("filter-mode-btn").textContent = state.nearestFilter ? "Nearest" : "Linear";
      updateHUDLabels();
      render2DViewport();
      updateExportPreview();
    });
    $("tiling-btn").addEventListener("click", () => {
      state.tiling = state.tiling === 3 ? 1 : state.tiling + 1;
      $("tiling-btn").textContent = `Tile: ${state.tiling}×${state.tiling}`;
      render3DViewport();
    });

    // Solo pills
    document.querySelectorAll("#solo-pills .channel-pill").forEach((btn) => {
      btn.addEventListener("click", () => selectSolo(btn.dataset.solo));
    });

    // Tools & Alphas
    document.querySelectorAll("#tool-grid .tool-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#tool-grid .tool-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.tool = btn.dataset.tool;
        updateHUDLabels();
      });
    });
    document.querySelectorAll("#alpha-strip .alpha-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#alpha-strip .alpha-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.alpha = btn.dataset.alpha;
      });
    });

    // Color picker & FG/BG swap
    $("color-picker").addEventListener("input", (e) => setForegroundColor(e.target.value));
    $("bg-swatch").addEventListener("click", () => {
      const oldFg = state.fgColor;
      setForegroundColor(state.bgColor);
      state.bgColor = oldFg;
      $("bg-swatch").style.background = state.bgColor;
    });

    // 3D & 2D viewport controls
    $("mesh-select").addEventListener("change", (e) => {
      state.meshType = e.target.value;
      updateHUDLabels();
      render3DViewport();
    });
    $("light-select").addEventListener("change", (e) => {
      state.lightPreset = e.target.value;
      render3DViewport();
    });
    $("auto-rotate-btn").addEventListener("click", () => {
      state.autoRotate = !state.autoRotate;
      $("auto-rotate-btn").classList.toggle("active", state.autoRotate);
    });
    $("uv-wire-3d-btn").addEventListener("click", () => {
      state.showWire3D = !state.showWire3D;
      $("uv-wire-3d-btn").classList.toggle("active", state.showWire3D);
      render3DViewport();
    });
    $("model-import-btn").addEventListener("click", () => {
      setStatusHint("Mockup: In the Rust app, this opens a native file dialog for .glb / .gltf / .obj and auto-loads linked diffuse textures.");
    });

    $("grid-2d-btn").addEventListener("click", () => {
      state.showGrid2D = !state.showGrid2D;
      $("grid-2d-btn").classList.toggle("active", state.showGrid2D);
      render2DViewport();
    });
    $("uv-2d-btn").addEventListener("click", () => {
      state.showUV2D = !state.showUV2D;
      $("uv-2d-btn").classList.toggle("active", state.showUV2D);
      render2DViewport();
    });
    $("reset-tex-btn").addEventListener("click", () => {
      pushUndoSnapshot();
      generateSampleCrateTexture();
      recomputePBRChannels();
      setStatusHint("Reset to sample retro crate texture.");
    });
    $("load-texture-input").addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const img = new Image();
      img.onload = () => {
        pushUndoSnapshot();
        const tmp = document.createElement("canvas");
        tmp.width = TEX_SIZE;
        tmp.height = TEX_SIZE;
        const tctx = tmp.getContext("2d");
        tctx.drawImage(img, 0, 0, TEX_SIZE, TEX_SIZE);
        const data = tctx.getImageData(0, 0, TEX_SIZE, TEX_SIZE).data;
        state.baseRGBA.set(data);
        recomputePBRChannels();
        setStatusHint(`Loaded custom base texture "${file.name}" and extracted all PBR channels.`);
      };
      img.src = URL.createObjectURL(file);
    });

    // Right-dock inspector tabs
    document.querySelectorAll("#inspector-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#inspector-tabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
        $("tab-" + btn.dataset.tab).classList.remove("hidden");
      });
    });

    // Collapsible cards
    document.querySelectorAll(".channel-card .card-header").forEach((hdr) => {
      hdr.addEventListener("click", () => {
        hdr.parentElement.classList.toggle("collapsed");
      });
    });

    // Bind all PBR & filter sliders to live recompute
    const sliderReadouts = [
      ["hgt-contrast", "hgt-contrast-val", (v) => (v / 100).toFixed(2)],
      ["hgt-detail", "hgt-detail-val", (v) => `${v}%`],
      ["nrm-strength", "nrm-strength-val", (v) => (v / 100).toFixed(1)],
      ["rgh-base", "rgh-base-val", (v) => (v / 100).toFixed(2)],
      ["rgh-contrast", "rgh-contrast-val", (v) => (v / 100).toFixed(2)],
      ["met-thresh", "met-thresh-val", (v) => (v / 100).toFixed(2)],
      ["met-fuzz", "met-fuzz-val", (v) => (v / 100).toFixed(2)],
      ["ao-intensity", "ao-intensity-val", (v) => (v / 100).toFixed(2)],
      ["ao-bias", "ao-bias-val", (v) => (v / 100).toFixed(2)],
      ["emi-thresh", "emi-thresh-val", (v) => (v / 100).toFixed(2)],
      ["emi-strength", "emi-strength-val", (v) => (v / 100).toFixed(2)],
      ["flt-dither-str", "flt-dither-str-val", (v) => `${v}%`],
      ["flt-dilation-px", "flt-dilation-px-val", (v) => `${v}px`]
    ];
    sliderReadouts.forEach(([id, valId, fmt]) => {
      $(id).addEventListener("input", (e) => {
        $(valId).textContent = fmt(e.target.value);
        recomputePBRChannels();
      });
    });

    [
      "hgt-invert", "nrm-kernel", "nrm-flip-y", "rgh-invert",
      "flt-pixel-enable", "flt-pixel-size", "flt-dither-enable",
      "flt-palette", "flt-dither-mode", "flt-tex-size", "flt-dilation-enable", "exp-img-fmt"
    ].forEach((id) => {
      $(id).addEventListener("change", () => {
        updateHUDLabels();
        recomputePBRChannels();
      });
    });

    // Layer buttons
    $("layer-opacity").addEventListener("input", (e) => {
      $("layer-opacity-val").textContent = `${e.target.value}%`;
    });
    $("add-paint-layer-btn").addEventListener("click", () => {
      state.layers.unshift({ id: "p" + Date.now(), name: `Paint Layer ${state.layers.length}`, tag: "PAINT", visible: true, channels: { D:true, H:true, N:false, R:true, M:false, A:false, E:false } });
      state.selectedLayerIdx = 0;
      renderLayerList();
      updateExportPreview();
    });
    $("add-fill-layer-btn").addEventListener("click", () => {
      state.layers.unshift({ id: "f" + Date.now(), name: "Fill Material Layer", tag: "FILL", visible: true, channels: { D:true, H:true, N:true, R:true, M:true, A:false, E:false } });
      state.selectedLayerIdx = 0;
      renderLayerList();
      updateExportPreview();
    });
    $("add-mask-btn").addEventListener("click", () => {
      const l = state.layers[state.selectedLayerIdx];
      if (l && !l.name.includes("[Masked]")) l.name += " [Masked]";
      renderLayerList();
    });
    $("add-filter-layer-btn").addEventListener("click", () => {
      state.layers.unshift({ id: "x" + Date.now(), name: "Retro Filter Pass", tag: "FILTER", visible: true, channels: { D:true, H:false, N:false, R:true, M:false, A:false, E:false } });
      state.selectedLayerIdx = 0;
      renderLayerList();
    });
    $("del-layer-btn").addEventListener("click", () => {
      if (state.layers.length <= 1) return;
      state.layers.splice(state.selectedLayerIdx, 1);
      state.selectedLayerIdx = Math.min(state.selectedLayerIdx, state.layers.length - 1);
      renderLayerList();
      updateExportPreview();
    });

    // Export preview switcher
    document.querySelectorAll("[data-preview]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-preview]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.exportPreviewMode = btn.dataset.preview;
        updateExportPreview();
      });
    });
    $("export-now-btn").addEventListener("click", () => {
      setStatusHint("Export simulated: ORM + Diffuse + Normal + Emission + Blender 4.4-4.8+ .py + Godot .tres + .pbrb ready!");
    });
    $("copy-code-btn").addEventListener("click", () => {
      if (navigator.clipboard) {
        navigator.clipboard.writeText($("export-code-preview").textContent);
      }
      setStatusHint("Copied generated material script to clipboard.");
    });

    // Draggable split-screen divider
    const divider = $("split-divider");
    const split = $("center-split");
    const pane3d = $("pane-3d");
    const pane2d = $("pane-2d");
    let splitting = false;

    divider.addEventListener("mousedown", () => { splitting = true; });
    window.addEventListener("mousemove", (e) => {
      if (!splitting) return;
      const rect = split.getBoundingClientRect();
      const pct = clamp(((e.clientX - rect.left) / rect.width) * 100, 22, 78);
      pane3d.style.flex = `0 0 ${pct}%`;
      pane2d.style.flex = `1 1 ${100 - pct}%`;
    });
    window.addEventListener("mouseup", () => { splitting = false; });

    // Hotkeys: 1-8 solo, Ctrl+Z / Ctrl+Y
    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undo();
        return;
      }
      if (e.ctrlKey && e.key.toLowerCase() === "y") {
        e.preventDefault();
        redo();
        return;
      }
      const soloMap = ["final", "diffuse", "height", "normal", "roughness", "metallic", "ao", "emission"];
      const num = parseInt(e.key, 10);
      if (num >= 1 && num <= 8 && !e.ctrlKey && !e.altKey) {
        selectSolo(soloMap[num - 1]);
      }
    });
  }

  // Animation loop for optional 3D Spin
  function tick() {
    if (state.autoRotate) {
      state.yaw += 0.014;
      render3DViewport();
    }
    requestAnimationFrame(tick);
  }

  // Boot
  initPaletteGrid();
  initBindings();
  renderLayerList();
  generateSampleCrateTexture();
  updateUndoUI();
  updateHUDLabels();
  recomputePBRChannels();
  requestAnimationFrame(tick);
})();
