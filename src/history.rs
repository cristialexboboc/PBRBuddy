use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::types::{
    BaseChannelOverrides, BlendMode, ChannelMask, ExtendedFilterOptions, Layer, LayerKind,
    LayerStack, PaintMaterial, RetroFilterSettings,
};

pub const DEFAULT_TILE_SIZE: u32 = 64;

const EPOCH_BUCKETS: usize = 1024;
static BUFFER_EPOCHS: [AtomicU64; EPOCH_BUCKETS] = [const { AtomicU64::new(1) }; EPOCH_BUCKETS];

#[inline]
fn bucket_for_ptr(ptr: usize) -> usize {
    (ptr >> 6) & (EPOCH_BUCKETS - 1)
}

#[inline]
pub fn notify_layer_buffer_mutated(rgba_ptr: usize, mask_ptr: Option<usize>) {
    if rgba_ptr != 0 {
        BUFFER_EPOCHS[bucket_for_ptr(rgba_ptr)].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(mp) = mask_ptr {
        if mp != 0 {
            BUFFER_EPOCHS[bucket_for_ptr(mp)].fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[inline]
pub fn notify_base_overrides_mutated(ov: &BaseChannelOverrides) {
    for buf in [&ov.height, &ov.normal, &ov.orm, &ov.emission] {
        if let Some(v) = buf {
            let ptr = v.as_ptr() as usize;
            if ptr != 0 {
                BUFFER_EPOCHS[bucket_for_ptr(ptr)].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

#[inline]
pub fn notify_layer_mutated(layer: &Layer) {
    notify_layer_buffer_mutated(
        layer.rgba.as_ptr() as usize,
        layer.mask.as_ref().map(|m| m.as_ptr() as usize),
    );
    if let Some(ov) = &layer.base_overrides {
        notify_base_overrides_mutated(ov);
    }
}

#[inline]
pub fn read_ptr_epoch(ptr: usize) -> u64 {
    if ptr != 0 {
        BUFFER_EPOCHS[bucket_for_ptr(ptr)].load(Ordering::Relaxed)
    } else {
        0
    }
}

#[inline]
pub fn read_buffer_epochs(rgba_ptr: usize, mask_ptr: Option<usize>) -> (u64, u64) {
    let re = read_ptr_epoch(rgba_ptr);
    let me = match mask_ptr {
        Some(mp) => read_ptr_epoch(mp),
        None => 0,
    };
    (re, me)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryLayerMeta {
    pub id: u64,
    pub name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchTarget {
    Rgba,
    Mask,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileDelta {
    pub tx: u32,
    pub ty: u32,
    pub w: u32,
    pub h: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HistoryPayload {
    TilePatch {
        layer_index: usize,
        layer_id: u64,
        width: u32,
        height: u32,
        tile_size: u32,
        target: PatchTarget,
        tiles: Vec<TileDelta>,
        prev_material: PaintMaterial,
    },
    SparseStack {
        width: u32,
        height: u32,
        selected_index: usize,
        next_id: u64,
        layers: Vec<Arc<Layer>>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct HistoryEntry {
    pub layers: Vec<HistoryLayerMeta>,
    pub payload: HistoryPayload,
}

#[derive(Debug, Clone, PartialEq)]
struct LayerMetaSig {
    name: String,
    kind: LayerKind,
    visible: bool,
    locked: bool,
    opacity: f32,
    blend_mode: BlendMode,
    channels: ChannelMask,
    material: PaintMaterial,
    filter: Option<RetroFilterSettings>,
    extended_filters: Option<ExtendedFilterOptions>,
    overrides_ptrs: Option<[(usize, usize, u64); 4]>,
}

fn override_ptrs(ov: &Option<BaseChannelOverrides>) -> Option<[(usize, usize, u64); 4]> {
    ov.as_ref().map(|o| {
        let entry = |v: &Option<Vec<u8>>| -> (usize, usize, u64) {
            v.as_ref()
                .map(|b| {
                    let ptr = b.as_ptr() as usize;
                    (ptr, b.len(), read_ptr_epoch(ptr))
                })
                .unwrap_or((0, 0, 0))
        };
        [
            entry(&o.height),
            entry(&o.normal),
            entry(&o.orm),
            entry(&o.emission),
        ]
    })
}

fn layer_meta_sig(layer: &Layer) -> LayerMetaSig {
    LayerMetaSig {
        name: layer.name.clone(),
        kind: layer.kind,
        visible: layer.visible,
        locked: layer.locked,
        opacity: layer.opacity,
        blend_mode: layer.blend_mode,
        channels: layer.channels,
        material: layer.material.clone(),
        filter: layer.filter.clone(),
        extended_filters: layer.extended_filters.clone(),
        overrides_ptrs: override_ptrs(&layer.base_overrides),
    }
}

#[derive(Debug, Clone)]
struct CachedLayerArc {
    rgba_ptr: usize,
    rgba_len: usize,
    mask_ptr: usize,
    mask_len: usize,
    rgba_epoch: u64,
    mask_epoch: u64,
    local_epoch: u64,
    meta: LayerMetaSig,
    arc: Arc<Layer>,
}

#[derive(Debug, Clone)]
struct PendingTilePatch {
    layer_meta: Vec<HistoryLayerMeta>,
    layer_index: usize,
    layer_id: u64,
    width: u32,
    height: u32,
    tile_size: u32,
    target: PatchTarget,
    prev_material: PaintMaterial,
    captured_tiles: HashSet<(u32, u32)>,
    tiles: Vec<TileDelta>,
}

#[derive(Debug, Clone)]
pub struct UndoHistory {
    pub undo_stack: Vec<HistoryEntry>,
    pub redo_stack: Vec<HistoryEntry>,
    pub max_steps: usize,
    local_epochs: HashMap<u64, u64>,
    cached_arcs: HashMap<u64, CachedLayerArc>,
    pending_patch: Option<PendingTilePatch>,
}

impl PartialEq for UndoHistory {
    fn eq(&self, other: &Self) -> bool {
        self.undo_stack == other.undo_stack
            && self.redo_stack == other.redo_stack
            && self.max_steps == other.max_steps
    }
}

impl Default for UndoHistory {
    fn default() -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_steps: 30,
            local_epochs: HashMap::new(),
            cached_arcs: HashMap::new(),
            pending_patch: None,
        }
    }
}

impl UndoHistory {
    pub fn new(max_steps: usize) -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_steps,
            local_epochs: HashMap::new(),
            cached_arcs: HashMap::new(),
            pending_patch: None,
        }
    }

    pub fn bump_layer_epoch(&mut self, layer_id: u64) {
        let e = self.local_epochs.entry(layer_id).or_insert(0);
        *e = e.wrapping_add(1);
        self.cached_arcs.remove(&layer_id);
    }

    fn get_or_insert_arc(&mut self, layer: &Layer) -> Arc<Layer> {
        let rgba_ptr = layer.rgba.as_ptr() as usize;
        let rgba_len = layer.rgba.len();
        let (mask_ptr, mask_len) = layer
            .mask
            .as_ref()
            .map(|m| (m.as_ptr() as usize, m.len()))
            .unwrap_or((0, 0));
        let (rgba_epoch, mask_epoch) =
            read_buffer_epochs(rgba_ptr, layer.mask.as_ref().map(|m| m.as_ptr() as usize));
        let local_epoch = self.local_epochs.get(&layer.id).copied().unwrap_or(0);
        let meta = layer_meta_sig(layer);

        if let Some(cached) = self.cached_arcs.get(&layer.id) {
            if cached.rgba_ptr == rgba_ptr
                && cached.rgba_len == rgba_len
                && cached.mask_ptr == mask_ptr
                && cached.mask_len == mask_len
                && cached.rgba_epoch == rgba_epoch
                && cached.mask_epoch == mask_epoch
                && cached.local_epoch == local_epoch
                && cached.meta == meta
            {
                return Arc::clone(&cached.arc);
            }
        }

        let arc = Arc::new(layer.clone());
        self.cached_arcs.insert(
            layer.id,
            CachedLayerArc {
                rgba_ptr,
                rgba_len,
                mask_ptr,
                mask_len,
                rgba_epoch,
                mask_epoch,
                local_epoch,
                meta,
                arc: Arc::clone(&arc),
            },
        );
        arc
    }

    fn make_sparse_entry(&mut self, stack: &LayerStack) -> HistoryEntry {
        self.cached_arcs
            .retain(|id, _| stack.layers.iter().any(|l| l.id == *id));
        let mut meta = Vec::with_capacity(stack.layers.len());
        let mut arcs = Vec::with_capacity(stack.layers.len());
        for layer in &stack.layers {
            meta.push(HistoryLayerMeta {
                id: layer.id,
                name: layer.name.clone(),
            });
            arcs.push(self.get_or_insert_arc(layer));
        }
        HistoryEntry {
            layers: meta,
            payload: HistoryPayload::SparseStack {
                width: stack.width,
                height: stack.height,
                selected_index: stack.selected_index,
                next_id: stack.next_id,
                layers: arcs,
            },
        }
    }

    fn trim_undo_to_max(&mut self) {
        if self.undo_stack.len() > self.max_steps {
            let overflow = self.undo_stack.len() - self.max_steps;
            self.undo_stack.drain(0..overflow);
        }
    }

    pub fn push_snapshot(&mut self, stack: &LayerStack) {
        self.pending_patch = None;
        self.redo_stack.clear();
        if self.max_steps == 0 {
            return;
        }
        let entry = self.make_sparse_entry(stack);
        self.undo_stack.push(entry);
        self.trim_undo_to_max();
    }

    pub fn begin_tile_patch(
        &mut self,
        stack: &LayerStack,
        layer_index: usize,
        target: PatchTarget,
    ) {
        let Some(layer) = stack.layers.get(layer_index) else {
            self.pending_patch = None;
            return;
        };
        let layer_meta = stack
            .layers
            .iter()
            .map(|l| HistoryLayerMeta {
                id: l.id,
                name: l.name.clone(),
            })
            .collect();
        self.pending_patch = Some(PendingTilePatch {
            layer_meta,
            layer_index,
            layer_id: layer.id,
            width: stack.width.max(1),
            height: stack.height.max(1),
            tile_size: DEFAULT_TILE_SIZE,
            target,
            prev_material: layer.material.clone(),
            captured_tiles: HashSet::new(),
            tiles: Vec::new(),
        });
    }

    /// Captures untouched 64x64 tiles overlapping inclusive pixel bounds `[x0..=x1, y0..=y1]`.
    /// Must be called immediately BEFORE mutating pixels in `layer`.
    pub fn capture_tile_region(&mut self, layer: &Layer, x0: u32, y0: u32, x1: u32, y1: u32) {
        let Some(pending) = self.pending_patch.as_mut() else {
            return;
        };
        if layer.id != pending.layer_id || pending.width == 0 || pending.height == 0 {
            return;
        }
        if x0 >= pending.width || y0 >= pending.height || x0 > x1 || y0 > y1 {
            return;
        }
        let cx0 = x0.min(pending.width - 1);
        let cy0 = y0.min(pending.height - 1);
        let cx1 = x1.min(pending.width - 1);
        let cy1 = y1.min(pending.height - 1);

        let ts = pending.tile_size.max(1);
        let tx0 = cx0 / ts;
        let ty0 = cy0 / ts;
        let tx1 = cx1 / ts;
        let ty1 = cy1 / ts;

        let stride_px = pending.width as usize;
        let bpp = match pending.target {
            PatchTarget::Rgba => 4usize,
            PatchTarget::Mask => 1usize,
        };
        let src_buf: &[u8] = match pending.target {
            PatchTarget::Rgba => &layer.rgba,
            PatchTarget::Mask => match layer.mask.as_deref() {
                Some(m) => m,
                None => return,
            },
        };

        for ty in ty0..=ty1 {
            let py0 = ty * ts;
            let th = (pending.height - py0).min(ts);
            for tx in tx0..=tx1 {
                if !pending.captured_tiles.insert((tx, ty)) {
                    continue;
                }
                let px0 = tx * ts;
                let tw = (pending.width - px0).min(ts);
                let row_bytes = (tw as usize) * bpp;
                let mut data = vec![0u8; row_bytes * (th as usize)];
                for row in 0..th {
                    let src_off = ((py0 + row) as usize * stride_px + px0 as usize) * bpp;
                    let dst_off = (row as usize) * row_bytes;
                    if src_off + row_bytes <= src_buf.len() {
                        data[dst_off..dst_off + row_bytes]
                            .copy_from_slice(&src_buf[src_off..src_off + row_bytes]);
                    } else if src_off < src_buf.len() {
                        let avail = src_buf.len() - src_off;
                        data[dst_off..dst_off + avail]
                            .copy_from_slice(&src_buf[src_off..src_off + avail]);
                    }
                }
                pending.tiles.push(TileDelta {
                    tx,
                    ty,
                    w: tw,
                    h: th,
                    data,
                });
            }
        }
    }

    /// Convenience wrapper accepting `[x, y, w, h]`.
    pub fn capture_tile_rect(&mut self, layer: &Layer, rect: [u32; 4]) {
        if rect[2] == 0 || rect[3] == 0 {
            return;
        }
        let x1 = rect[0].saturating_add(rect[2] - 1);
        let y1 = rect[1].saturating_add(rect[3] - 1);
        self.capture_tile_region(layer, rect[0], rect[1], x1, y1);
    }

    pub fn commit_tile_patch(&mut self) -> bool {
        let Some(pending) = self.pending_patch.take() else {
            return false;
        };
        if pending.tiles.is_empty() {
            return false;
        }
        self.redo_stack.clear();
        self.bump_layer_epoch(pending.layer_id);
        if self.max_steps == 0 {
            return false;
        }
        self.undo_stack.push(HistoryEntry {
            layers: pending.layer_meta,
            payload: HistoryPayload::TilePatch {
                layer_index: pending.layer_index,
                layer_id: pending.layer_id,
                width: pending.width,
                height: pending.height,
                tile_size: pending.tile_size,
                target: pending.target,
                tiles: pending.tiles,
                prev_material: pending.prev_material,
            },
        });
        self.trim_undo_to_max();
        true
    }

    pub fn discard_tile_patch(&mut self) {
        self.pending_patch = None;
    }

    fn apply_tile_patch_swap(
        &mut self,
        current: &mut LayerStack,
        mut entry: HistoryEntry,
    ) -> Option<HistoryEntry> {
        let HistoryPayload::TilePatch {
            layer_index,
            layer_id,
            width,
            height,
            tile_size,
            target,
            ref mut tiles,
            ref mut prev_material,
        } = entry.payload
        else {
            return None;
        };

        let target_idx = if current
            .layers
            .get(layer_index)
            .is_some_and(|l| l.id == layer_id)
        {
            layer_index
        } else {
            current.layers.iter().position(|l| l.id == layer_id)?
        };

        let w = width.max(1);
        let h = height.max(1);
        if current.width.max(1) != w || current.height.max(1) != h {
            return None;
        }
        let ts = tile_size.max(1);
        let stride_px = w as usize;
        let pixel_count = stride_px.saturating_mul(h as usize);

        let layer = &mut current.layers[target_idx];
        std::mem::swap(&mut layer.material, prev_material);

        match target {
            PatchTarget::Rgba => {
                if layer.rgba.len() < pixel_count * 4 {
                    layer.rgba.resize(pixel_count * 4, 0);
                }
                for tile in tiles.iter_mut() {
                    let px0 = tile.tx * ts;
                    let py0 = tile.ty * ts;
                    let row_bytes = (tile.w as usize) * 4;
                    for row in 0..tile.h {
                        let buf_off = ((py0 + row) as usize * stride_px + px0 as usize) * 4;
                        let tile_off = (row as usize) * row_bytes;
                        if buf_off + row_bytes <= layer.rgba.len()
                            && tile_off + row_bytes <= tile.data.len()
                        {
                            layer.rgba[buf_off..buf_off + row_bytes]
                                .swap_with_slice(&mut tile.data[tile_off..tile_off + row_bytes]);
                        }
                    }
                }
            }
            PatchTarget::Mask => {
                let mask = layer.mask.get_or_insert_with(|| vec![255u8; pixel_count]);
                if mask.len() < pixel_count {
                    mask.resize(pixel_count, 255);
                }
                for tile in tiles.iter_mut() {
                    let px0 = tile.tx * ts;
                    let py0 = tile.ty * ts;
                    let row_bytes = tile.w as usize;
                    for row in 0..tile.h {
                        let buf_off = (py0 + row) as usize * stride_px + px0 as usize;
                        let tile_off = (row as usize) * row_bytes;
                        if buf_off + row_bytes <= mask.len()
                            && tile_off + row_bytes <= tile.data.len()
                        {
                            mask[buf_off..buf_off + row_bytes]
                                .swap_with_slice(&mut tile.data[tile_off..tile_off + row_bytes]);
                        }
                    }
                }
            }
        }

        notify_layer_mutated(layer);
        self.bump_layer_epoch(layer_id);
        if !current.layers.is_empty() {
            current.selected_index = target_idx.min(current.layers.len() - 1);
        }
        Some(entry)
    }

    fn apply_sparse_restore(
        &mut self,
        current: &mut LayerStack,
        entry: HistoryEntry,
    ) -> Option<HistoryEntry> {
        let HistoryPayload::SparseStack {
            width,
            height,
            selected_index,
            next_id,
            layers,
        } = entry.payload
        else {
            return None;
        };

        let inverse = self.make_sparse_entry(current);
        current.width = width;
        current.height = height;
        current.selected_index = selected_index;
        current.next_id = next_id;
        current.layers = layers.iter().map(|arc| (**arc).clone()).collect();

        self.cached_arcs
            .retain(|id, _| current.layers.iter().any(|l| l.id == *id));
        for (layer, arc) in current.layers.iter().zip(layers.iter()) {
            let rgba_ptr = layer.rgba.as_ptr() as usize;
            let (mask_ptr, mask_len) = layer
                .mask
                .as_ref()
                .map(|m| (m.as_ptr() as usize, m.len()))
                .unwrap_or((0, 0));
            let (rgba_epoch, mask_epoch) =
                read_buffer_epochs(rgba_ptr, layer.mask.as_ref().map(|m| m.as_ptr() as usize));
            let local_epoch = self.local_epochs.get(&layer.id).copied().unwrap_or(0);
            self.cached_arcs.insert(
                layer.id,
                CachedLayerArc {
                    rgba_ptr,
                    rgba_len: layer.rgba.len(),
                    mask_ptr,
                    mask_len,
                    rgba_epoch,
                    mask_epoch,
                    local_epoch,
                    meta: layer_meta_sig(layer),
                    arc: Arc::clone(arc),
                },
            );
        }

        Some(inverse)
    }

    pub fn undo(&mut self, current: &mut LayerStack) -> bool {
        self.pending_patch = None;
        let Some(entry) = self.undo_stack.pop() else {
            return false;
        };
        let inverse = match entry.payload {
            HistoryPayload::TilePatch { .. } => self.apply_tile_patch_swap(current, entry),
            HistoryPayload::SparseStack { .. } => self.apply_sparse_restore(current, entry),
        };
        if let Some(inv) = inverse {
            self.redo_stack.push(inv);
            true
        } else {
            false
        }
    }

    pub fn redo(&mut self, current: &mut LayerStack) -> bool {
        self.pending_patch = None;
        let Some(entry) = self.redo_stack.pop() else {
            return false;
        };
        let inverse = match entry.payload {
            HistoryPayload::TilePatch { .. } => self.apply_tile_patch_swap(current, entry),
            HistoryPayload::SparseStack { .. } => self.apply_sparse_restore(current, entry),
        };
        if let Some(inv) = inverse {
            self.undo_stack.push(inv);
            true
        } else {
            false
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.cached_arcs.clear();
        self.pending_patch = None;
    }

    pub fn set_max_steps(&mut self, max_steps: usize) {
        self.max_steps = max_steps.max(1);
        self.trim_undo_to_max();
    }

    /// Computes approximate pixel/struct memory retained by this `UndoHistory` (counting shared
    /// `Arc<Layer>` buffers once).
    pub fn approx_memory_bytes(&self) -> usize {
        let mut seen_arcs = HashSet::<usize>::new();
        let mut total = 0usize;
        let mut arc_bytes = |arc: &Arc<Layer>| -> usize {
            let ptr = Arc::as_ptr(arc) as usize;
            if seen_arcs.insert(ptr) {
                std::mem::size_of::<Layer>()
                    + arc.rgba.len()
                    + arc.mask.as_ref().map_or(0, |m| m.len())
                    + arc.base_overrides.as_ref().map_or(0, |ov| {
                        ov.height.as_ref().map_or(0, |v| v.len())
                            + ov.normal.as_ref().map_or(0, |v| v.len())
                            + ov.orm.as_ref().map_or(0, |v| v.len())
                            + ov.emission.as_ref().map_or(0, |v| v.len())
                    })
            } else {
                0
            }
        };
        for entry in self.undo_stack.iter().chain(self.redo_stack.iter()) {
            match &entry.payload {
                HistoryPayload::TilePatch { tiles, .. } => {
                    for t in tiles {
                        total += t.data.len() + std::mem::size_of::<TileDelta>();
                    }
                }
                HistoryPayload::SparseStack { layers, .. } => {
                    for arc in layers {
                        total += arc_bytes(arc);
                    }
                }
            }
        }
        for cached in self.cached_arcs.values() {
            total += arc_bytes(&cached.arc);
        }
        if let Some(p) = &self.pending_patch {
            for t in &p.tiles {
                total += t.data.len() + std::mem::size_of::<TileDelta>();
            }
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_undo_redo_restores_exact_state() {
        let mut stack = LayerStack::new_with_base(4, 4, "Base", vec![100; 4 * 4 * 4]);
        let mut hist = UndoHistory::new(2);

        hist.push_snapshot(&stack);
        stack.layers[0].name = "Step 1".to_string();
        hist.push_snapshot(&stack);
        stack.layers[0].name = "Step 2".to_string();
        hist.push_snapshot(&stack);
        stack.layers[0].name = "Step 3".to_string();

        assert_eq!(hist.undo_stack.len(), 2);
        assert!(hist.can_undo());
        assert!(!hist.can_redo());

        assert!(hist.undo(&mut stack));
        assert_eq!(stack.layers[0].name, "Step 2");
        assert!(hist.can_redo());

        assert!(hist.undo(&mut stack));
        assert_eq!(stack.layers[0].name, "Step 1");
        assert!(!hist.undo(&mut stack));

        assert!(hist.redo(&mut stack));
        assert_eq!(stack.layers[0].name, "Step 2");

        hist.push_snapshot(&stack);
        assert!(!hist.can_redo());
        hist.clear();
        assert!(!hist.can_undo());
        assert!(!hist.can_redo());
    }

    #[test]
    fn set_max_steps_clamps_and_trims_oldest_undo_entries() {
        let mut stack = LayerStack::new_with_base(2, 2, "S0", vec![10; 2 * 2 * 4]);
        let mut hist = UndoHistory::new(10);

        for i in 1..=5 {
            hist.push_snapshot(&stack);
            stack.layers[0].name = format!("S{i}");
        }
        assert_eq!(hist.undo_stack.len(), 5);

        hist.set_max_steps(2);
        assert_eq!(hist.max_steps, 2);
        assert_eq!(hist.undo_stack.len(), 2);
        assert_eq!(hist.undo_stack[0].layers[0].name, "S3");
        assert_eq!(hist.undo_stack[1].layers[0].name, "S4");

        // Clamps 0 -> 1 and trims to 1
        hist.set_max_steps(0);
        assert_eq!(hist.max_steps, 1);
        assert_eq!(hist.undo_stack.len(), 1);
        assert_eq!(hist.undo_stack[0].layers[0].name, "S4");
    }

    #[test]
    fn cached_arcs_pruned_for_deleted_layers_after_trim() {
        use crate::types::ChannelMask;

        let mut stack = LayerStack::new_with_base(64, 64, "Base", vec![10; 64 * 64 * 4]);
        let temp_idx = stack.add_paint_layer("Temp", ChannelMask::all());
        let temp_id = stack.layers[temp_idx].id;

        let mut hist = UndoHistory::new(2);
        hist.push_snapshot(&stack);
        assert!(hist.cached_arcs.contains_key(&temp_id));

        let weak_temp = Arc::downgrade(&hist.cached_arcs[&temp_id].arc);
        assert_eq!(weak_temp.strong_count(), 2); // undo_stack[0] + cached_arcs

        assert!(stack.remove_layer(temp_idx));
        hist.push_snapshot(&stack);
        assert!(!hist.cached_arcs.contains_key(&temp_id));
        assert_eq!(weak_temp.strong_count(), 1); // only undo_stack[0] remains

        // Push one more snapshot to trim undo_stack[0] via trim_undo_to_max
        stack.layers[0].name = "Base2".to_string();
        hist.push_snapshot(&stack);
        assert_eq!(hist.undo_stack.len(), 2);
        assert!(!hist.cached_arcs.contains_key(&temp_id));
        assert_eq!(weak_temp.strong_count(), 0);

        // Also verify apply_sparse_restore prunes cached_arcs and approx_memory_bytes counts cached_arcs
        let mut hist_restore = UndoHistory::new(4);
        let mut s2 = LayerStack::new_with_base(16, 16, "Base", vec![5; 16 * 16 * 4]);
        hist_restore.push_snapshot(&s2);
        let extra_idx = s2.add_paint_layer("Extra", ChannelMask::all());
        let extra_id = s2.layers[extra_idx].id;
        hist_restore.push_snapshot(&s2);
        assert!(hist_restore.cached_arcs.contains_key(&extra_id));
        assert!(hist_restore.undo(&mut s2));
        assert!(hist_restore.undo(&mut s2));
        assert!(s2.layers.iter().all(|l| l.id != extra_id));
        assert!(!hist_restore.cached_arcs.contains_key(&extra_id));

        // Retained cached_arc not in undo_stack/redo_stack is counted by approx_memory_bytes
        let mut hist_cache_only = UndoHistory::new(1);
        let mut s3 = LayerStack::new_with_base(16, 16, "Base", vec![7; 16 * 16 * 4]);
        let s3_base_id = s3.layers[0].id;
        let paint_idx = s3.add_paint_layer("Paint", ChannelMask::all());
        hist_cache_only.push_snapshot(&s3);
        hist_cache_only.begin_tile_patch(&s3, paint_idx, PatchTarget::Rgba);
        hist_cache_only.capture_tile_region(&s3.layers[paint_idx], 0, 0, 1, 1);
        s3.layers[paint_idx].rgba[0] = 255;
        assert!(hist_cache_only.commit_tile_patch());
        // undo_stack now has only the TilePatch, while Base remains in cached_arcs
        assert!(hist_cache_only.cached_arcs.contains_key(&s3_base_id));
        assert!(hist_cache_only.approx_memory_bytes() >= 16 * 16 * 4);
    }
}
