// SPDX-License-Identifier: GPL-3.0-or-later
#![cfg_attr(target_os = "vita", no_std)]
#![feature(portable_simd, core_float_math)]

#[cfg(all(target_os = "vita", target_feature = "neon"))]
mod copy;
mod ahead;
mod geclip;
mod kept;
mod later;
mod prepared;
mod models;
mod room;
mod gelight;
mod gesimd;
mod mesh;
mod mesh_through;
mod vram;
mod texels;
mod list;
mod prof;
mod tally;

use core::{ffi::c_void, slice};
use vram::{Host, Vram, Buffers};
use texels::TextureCache;
use later::Later;
use list::{List, Walk, Walked};
use prof::{section, Section, Count};
use nativeres_core::{texture,patch,line,near_cut,ge_math,frame,transform::ClipVertex,vertex::VertexBytes};
use nativeres_core::{command::{op, Command},
                    ge_state::GeState, memory::{physical, PspMemory}, vertex::IndexFormat};

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(p: *mut c_void);
}

#[cfg(target_os = "vita")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    extern "C" { fn abort() -> !; }
    unsafe { abort() }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Vertex { x: f32, y: f32, z: f32, w: f32, u: f32, v: f32, rgba: u32, fog: f32, q: f32, specular: u32 }

/// A buffer the GE draws into, as `GeSurface` in the C interface.
#[repr(C)]
#[derive(Clone,Copy,Default,PartialEq)]
pub struct Surface { address: u32, stride: u32, format: u32, width: u32, height: u32, depth: u32, depth_stride: u32 }

#[repr(C)]
#[derive(Clone,Copy,PartialEq)]
pub struct Raster {
    clear: u32, depth_test: u32, depth_func: u32, depth_write: u32, color_write: u32, blend: u32,
    texture_width: u32, texture_height: u32, texture_wrap: u32, texture_levels: u32,
    texture: *const u8,
    stencil: [[f32;4];2], write: [f32;4], frame_read: u32, equation: u32,
    filter: u32, texture_func: u32, fog_color: u32, shader: u32,
    alpha: [f32;4], fixed_a: u32, fixed_b: u32,
    planes: [[f32;4];4], depth_fail: u32, texture_serial: u32, scissor: [u32;4],
    target: Surface, source: Surface, source_row: u32, source_column: u32, primitive: u32, texture_flush: u32,
    texture_kept: u32, palette: *const u32, pixel: [[f32;4];33], mesh: *const mesh::Mesh, apart: u32,
}

impl Raster {
    /// Takes back what is only the backend's until its callback returns.
    fn lent_no_more(&mut self) { (self.mesh, self.texture, self.palette) = (core::ptr::null(), core::ptr::null(), core::ptr::null()); }
    /// Has a textured draw take its coordinates from its vertices alone, for
    /// the quick mode: `whole` is how much of the texture there is. The largest
    /// of several levels stands for all, as a part of the texture they are in,
    /// where the backend has no other place for them; pixel[23][2] says how
    /// many there are, below 0, and pixel[2][3] `level` (gxm.c quick_levels).
    fn whole(&mut self, whole: [f32;4], levels: u32, level: f32, tw: u32, th: u32, projective: bool) {
        self.pixel[23] = if levels == 1 { whole } else {
            self.texture_levels = 1;
            (self.pixel[0][0],self.pixel[0][1]) = (tw as f32,th as f32);
            [tw as f32/self.texture_width as f32,th as f32/self.texture_height as f32,-(levels as f32),1.0]
        };
        self.pixel[1][3] = if projective { -1.0 } else { 0.0 };
        (self.pixel[2][3],self.pixel[5][3],self.pixel[6][3]) = (level,0.0,0.0);
        for i in [19,20,21,22,25,26,27,28] { self.pixel[i] = [0.0;4]; }
    }
}

impl Raster {
    /// Draws these texels over rows of a buffer as they are: every channel
    /// written, nothing tested or mixed.
    fn load(target: &Surface, texels: *const u8, width: u32, height: u32) -> Self {
        let mut pixel = [[0.0;4];33];
        pixel[0] = [width as f32, height as f32, 6.0, 0.0];
        pixel[1] = [3.0, 1.0, 1.0, 0.0];
        pixel[12] = [0.0, 0.5, -1.0, 0.0];
        pixel[13] = [-0.5, 255.5, 1.0, 255.0];
        pixel[14] = nativeres_core::blend::stencil_uniforms(None)[0];
        pixel[15] = [-1.0, 0.0, 0.0, 0.0];
        pixel[23] = [1.0, 1.0, 0.0, 0.0];
        pixel[24] = frame_bits(target.format);
        Self { clear: 0, depth_test: 0, depth_func: 1, depth_write: 0, color_write: 1, blend: 0,
            texture_width: width, texture_height: height, texture_wrap: 0x101, texture_levels: 1, texture: texels,
            stencil: nativeres_core::blend::stencil_uniforms(None), write: [1.0;4], frame_read: 1, equation: 0,
            filter: 0, texture_func: 0x103, fog_color: 0, shader: 3, alpha: pixel[13], fixed_a: 0, fixed_b: 0,
            planes: [[0.0;4];4], depth_fail: 0, texture_serial: 0,
            scissor: [0, 0, target.stride-1, target.height-1], target: *target, source: Surface::NONE,
            source_row: 0, source_column: 0, primitive: 0, texture_flush: 0, texture_kept: 0, palette: core::ptr::null(), pixel, mesh: core::ptr::null(), apart: 0 }
    }
    /// Draws pixels of another buffer that has the same bytes of video memory
    /// in a format or a stride of its own. The texture coordinates are the
    /// target's own pixels.
    fn recast(target: &Surface, source: &Surface) -> Self {
        Self { shader: 5, source: *source, frame_read: 0, ..Self::load(target, core::ptr::null(), target.stride, target.height) }
    }
    /// Draws 16-bit GE depth values packed in the low two bytes of each texel
    /// into the target's depth buffer without touching colour.
    fn load_depth(target: &Surface, texels: *const u8, width: u32, rows: u32) -> Self {
        Self { clear: 0, depth_test: 0, depth_func: 1, depth_write: 1, color_write: 0, blend: 0,
            texture_width: width, texture_height: rows, texture_wrap: 0x101, texture_levels: 1, texture: texels,
            stencil: nativeres_core::blend::stencil_uniforms(None), write: [0.0;4], frame_read: 0, equation: 0,
            filter: 0, texture_func: 0, fog_color: 0, shader: 4, alpha: [0.0;4], fixed_a: 0, fixed_b: 0,
            planes: [[0.0;4];4], depth_fail: 0, texture_serial: 0,
            scissor: [0, 0, target.stride-1, target.height-1], target: *target, source: Surface::NONE,
            source_row: 0, source_column: 0, primitive: 0, texture_flush: 0, texture_kept: 0, palette: core::ptr::null(), pixel: [[0.0;4];33], mesh: core::ptr::null(), apart: 0 }
    }
}
/// How many bits each channel of a buffer of this format keeps, for the
/// native-color shader.
fn frame_bits(format: u32) -> [f32;4] {
    match format { 0 => [0.0,5.0,6.0,5.0], 1 => [1.0,5.0,5.0,5.0], 2 => [2.0,4.0,4.0,4.0], _ => [3.0,0.0,0.0,0.0] }
}

type Read = extern "C" fn(*mut c_void, u32, u32) -> *const u8;
type Write = extern "C" fn(*mut c_void, u32, u32) -> *mut u8;
type Draw = extern "C" fn(*mut c_void, *const Vertex, u32, *const u16, u32, *const Raster) -> i32;

struct Textures {
    /// Counts primitives, for the backend.
    primitive: u32,
    /// Counts TEXFLUSH commands, so the backend knows when a cached
    /// self-sampled texture (<= 8 KiB) must be refreshed.
    flush: u32,
    palette: [u32; 512],
    /// The last load of it, where memory still holds the same, as the address,
    /// the blocks and `Kept::now`; and the digest of a part of it.
    loaded: Option<(u32,u32,u32)>,
    reached: core::cell::Cell<Option<(usize,usize,kept::Digest)>>,
    pixels: *mut u32,
    capacity: usize,
    raw: *mut u8,
    raw_capacity: usize,
    /// Counts decodes, so a backend can tell new texels at one address from
    /// the same ones it already holds.
    serial: u32,
    /// Whether every texel of the decode `serial` counts is opaque, once a
    /// draw has asked.
    opaque: Option<(u32,bool)>,
    /// The size the registers give what was decoded last. The GE reads only
    /// its first 512 texels each way.
    declared: (u32,u32),
    /// The size of each mip level decoded (`mip_levels`).
    sizes: [f32;4],
    /// What the last decode gave, for a draw that wants the same texels.
    last: Option<Decoded>,
    /// The bytes the decode under way has read: address and length of each
    /// level.
    sources: kept::Sources,
    /// The digest of those bytes, while they are what guest memory holds.
    bytes: Option<kept::Digest>,
    /// What the backend keeps, for a host that does.
    kept: kept::Kept,
    /// Whether the last decode is the backend's to keep, and whether it is
    /// the raw indices of a palette, which `colors` then holds.
    keeps: bool,
    indexed: bool,
    /// Which one of `kept` the last decode's is.
    at: Option<usize>,
    ranges: kept::Ranges,
    colors: [u32;256],
}
/// The most texels the backend is asked to keep of one texture
/// (GE_KEPT_BYTES in ge.h).
const KEPT_TEXELS: u32 = 512*1024;
/// Numbers decodes across every `Ge`, so a backend that outlives one never
/// takes another's texels for its own.
static SERIAL: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
/// A decoded texture and everything it was made from. It is good for as long
/// as one call runs the list, until the list flushes the texture cache, loads
/// a palette or copies a block.
#[derive(Clone,Copy)]
struct Decoded { primitive: u32, registers: [u32;30], declared: (u32,u32), sizes: [f32;4], result: (u32,u32,u32,*const u8), sources: kept::Sources }
impl Decoded {
    fn registers(ge: &GeState) -> [u32;30] {
        let mut out = [0;30];
        for i in 0..16 { out[i] = ge.used(0xa0+i as u8); }
        for i in 0..8 { out[16+i] = ge.used(0xb8+i as u8); }
        (out[24], out[25], out[26], out[27], out[28]) = (ge.used(0xc2), ge.used(0xc3), ge.used(0xc5), ge.used(0xc6), ge.used(0xc8));
        // Whether the texture function reads the texels' alpha: they are
        // decoded opaque when it does not.
        out[29] = ge.used(0xc9)&0x100;
        out
    }
}
impl Textures {
    const fn new() -> Self { Self { primitive: 0, flush: 1, palette: [0;512], loaded: None, reached: core::cell::Cell::new(None), pixels: core::ptr::null_mut(), capacity: 0,
        raw:core::ptr::null_mut(),raw_capacity:0,serial:0,opaque:None,declared:(1,1),sizes:[0.0;4],last:None,sources:([(0,0);8],0),
        bytes:None,kept:kept::Kept::new(),keeps:false,indexed:false,at:None,ranges:kept::Ranges::NONE,colors:[0;256] } }

    fn flush(&mut self) { self.last=None; self.flush=self.flush.wrapping_add(1).max(1); }
    /// Whether every texel of a texture, as decoded last, is opaque, with all
    /// of its levels.
    fn opaque(&mut self, texels: *const u8, count: usize) -> bool {
        if let Some((serial,opaque)) = self.opaque { if serial == self.serial { return opaque } }
        let opaque = if self.indexed {
            let clear = |color: &u32| color >> 24 != 255;
            let texels = unsafe { slice::from_raw_parts(texels, count) };
            !self.colors.iter().any(clear) || !texels.iter().any(|&texel| clear(&self.colors[texel as usize]))
        } else {
            let texels = unsafe { slice::from_raw_parts(texels.cast::<u32>(), count) };
            texels.chunks(64).all(|texels| texels.iter().fold(!0, |all, texel| all & texel) >> 24 == 255)
        };
        self.opaque = Some((self.serial,opaque));
        opaque
    }
    fn load(&mut self, ge: &GeState, d: u32, mem: &mut impl PspMemory) -> i32 {
        let blocks = if d & 127 == 64 { 64 } else { d & 63 };
        if blocks == 0 { return 0; }
        let address = ge.clut_address();
        let load = (physical(address) >= 0x0800_0000).then_some((address, blocks, self.kept.now));
        if load.is_some() && self.loaded == load { return 0 }
        self.last = None;
        self.reached.set(None);
        self.loaded = None;
        if mem.read_words(address, &mut self.palette[..blocks as usize * 8]).is_none() { return -3 }
        self.loaded = load;
        0
    }

    /// Reads the guest texture, with every mip level the GE could select, laid
    /// out as GXM wants them. Returns its size, the level count and the pixels.
    fn decode(&mut self, ge: &GeState, vram: &mut Vram, host: &Host, texture_dirty: bool) -> Result<(u32,u32,u32,*const u8),i32> {
        if !texture_dirty {
            if let Some(last) = &self.last {
                let (sources, count) = &last.sources;
                if last.primitive == self.primitive || !sources[..*count].iter().any(|&(at,len)| vram.newer(at,len)) {
                    (self.declared,self.sizes) = (last.declared,last.sizes);
                    return Ok(last.result);
                }
            }
        }
        let registers = Decoded::registers(ge);
        if let Some(last) = &self.last {
            let (sources, count) = &last.sources;
            // What a primitive has drawn itself does not reach the texels it
            // samples, in memory no more than in a buffer (gxm.c).
            if last.registers == registers && (last.primitive == self.primitive || !sources[..*count].iter().any(|&(at,len)| vram.newer(at,len))) {
                (self.declared,self.sizes) = (last.declared,last.sizes);
                return Ok(last.result);
            }
        }
        (self.last, self.sources.1) = (None, 0);
        let result = match host.buffers.and_then(|b| b.texture) {
            Some(held) => self.decode_kept(ge, registers, vram, host, held)?,
            None => { (self.keeps, self.indexed, self.at) = (false, false, None); self.decode_again(ge, vram, host)? }
        };
        self.last = Some(Decoded { primitive: self.primitive, registers, declared: self.declared, sizes: self.sizes, result, sources: self.sources });
        Ok(result)
    }
    /// The texture from the backend, or decoded for it to keep.
    fn decode_kept(&mut self, ge: &GeState, registers: [u32;30], vram: &mut Vram, host: &Host,
        held: extern "C" fn(*mut c_void, u32) -> i32) -> Result<(u32,u32,u32,*const u8),i32> {
        self.at = None;
        let key = kept::Key { registers, palette: self.palette_digest(ge) };
        let now = (self.kept.now, vram.written());
        let mut bytes = None;
        // The last one is most likely it; if its bytes have changed, all are
        // looked through.
        let mut last = self.kept.last(&key);
        let mut from = 0;
        loop {
            let i = match last.take() {
                Some(i) => i,
                None => { let Some(i) = self.kept.next(&key, from) else { break }; from = i+1; i }
            };
            let entry = self.kept.entry(i);
            let (sources, count) = (entry.sources.0, entry.sources.1);
            let sources = &sources[..count];
            let fresh = entry.seen.0 == now.0 && !changed(sources, entry.seen.1, vram);
            if !fresh {
                // Every entry with this key was read from the same places.
                if bytes.is_none() { bytes = Some(Self::digest_of(sources, &mut self.ranges, vram, host)); }
                let entry = self.kept.entry(i);
                if bytes != Some(Some(entry.bytes)) { continue }
                entry.seen = now;
            }
            let entry = *self.kept.entry(i);
            if held(host.user, entry.serial) == 0 { break }
            vram.texels.touch(&entry.sources.0[..entry.sources.1], host);
            self.take(i, &entry);
            // Nothing reads these texels: the backend has them. Only a null
            // pointer would say that there is no texture.
            return Ok((entry.size.0,entry.size.1,entry.size.2,self.colors.as_ptr().cast()));
        }
        (self.keeps, self.indexed, self.bytes) = (true, false, Some(kept::EMPTY));
        let (w,h,levels,texels) = self.decode_again(ge, vram, host)?;
        // Asked for now: later draws have the backend's texels only.
        let opaque = self.keeps && self.opaque(texels, (w*h) as usize);
        match self.bytes {
            // Reading them may have had the backend write them back first.
            Some(bytes) if self.keeps && self.sources.1 != 0 => self.at = self.kept.insert(kept::Entry { key, bytes, sources: self.sources,
                declared: self.declared, sizes: self.sizes, size: (w,h,levels), indexed: self.indexed, opaque, serial: self.serial,
                seen: (self.kept.now, vram.written()) }),
            // Indices need the backend's palette, whatever becomes of them.
            _ => self.keeps = self.keeps && self.indexed,
        }
        Ok((w,h,levels,texels))
    }
    fn take(&mut self, i: usize, entry: &kept::Entry) {
        (self.serial, self.declared, self.sizes, self.sources) = (entry.serial, entry.declared, entry.sizes, entry.sources);
        (self.keeps, self.indexed, self.at) = (true, entry.indexed, Some(i));
        self.opaque = Some((entry.serial, entry.opaque));
    }
    /// The kept texture `i` for a draw that had it before, if it is still this
    /// one and the backend's.
    fn again(&mut self, i: usize, serial: u32, vram: &mut Vram, host: &Host) -> bool {
        let Some(held) = host.buffers.and_then(|b| b.texture) else { return false };
        if !self.kept.is(i, serial) { return false }
        let now = (self.kept.now, vram.written());
        let entry = *self.kept.entry(i);
        let sources = &entry.sources.0[..entry.sources.1];
        if entry.seen.0 != now.0 || changed(sources, entry.seen.1, vram) {
            if Self::digest_of(sources, &mut self.ranges, vram, host) != Some(entry.bytes) { return false }
            self.kept.entry(i).seen = now;
        }
        if held(host.user, serial) == 0 { return false }
        vram.texels.touch(sources, host);
        self.last = None;
        self.take(i, &entry);
        true
    }
    /// The part of the palette the texture can reach.
    fn palette_digest(&self, ge: &GeState) -> kept::Digest {
        let (format, how) = (ge.used(0xc3), ge.used(0xc5));
        if !(4..=7).contains(&format) { return kept::EMPTY }
        let start = (how>>16&31)<<4;
        let half = u32::from(how&3 != 3);
        let entries = match format {
            _ if ge.used(0xc2)&0x100 != 0 || how>>2&31 != 0 => 0..1024,
            4 => start..start+16,
            5 if start == 0 => 0..256,
            _ => 0..1024,
        };
        let words = (entries.start>>half) as usize..((entries.end>>half) as usize).min(512);
        if let Some((from, to, digest)) = self.reached.get() { if (from, to) == (words.start, words.end) { return digest } }
        let digest = kept::digest_words(kept::EMPTY, &self.palette[words.clone()]);
        self.reached.set(Some((words.start, words.end, digest)));
        digest
    }
    fn digest_of(sources: &[(u32,u32)], ranges: &mut kept::Ranges, vram: &mut Vram, host: &Host) -> Option<kept::Digest> {
        // What the cache is behind with is as memory has it. Reading it can
        // only take away lines that are not.
        let plain = |vram: &Vram| sources.iter().all(|&(address,len)| vram.plain(address,len,host));
        if !plain(vram) {
            if vram.texels.owing == 0 { return None }
            vram.texels.settle(host);
            if !plain(vram) { return None }
        }
        let mut sums = kept::EMPTY;
        prof::count(Count::Looked, 1);
        for &(address,len) in sources {
            sums = kept::joined(sums, ranges.digest(TextureCache::place(address), len, Some(vram), || {
                prof::count(Count::LookedBytes, len);
                (host.read)(host.guest,TextureCache::place(address),len)
            })?);
        }
        Some(sums)
    }
    /// Whether to leave these levels as indices: the backend takes them, and
    /// they share one palette.
    fn index(&mut self, ge: &GeState, desc: &frame::TextureDescriptor, texels: u32) -> bool {
        self.keeps &= texels <= KEPT_TEXELS;
        self.indexed = self.keeps && texture::is_vita_palette_format(desc.format) && ge.used(0xc2)&0x100 == 0;
        if self.indexed { texture::palette_rgba(desc,&self.palette,&mut self.colors); }
        self.indexed
    }
    fn decode_again(&mut self, ge: &GeState, vram: &mut Vram, host: &Host) -> Result<(u32,u32,u32,*const u8),i32> {
        self.serial = SERIAL.fetch_add(1,core::sync::atomic::Ordering::Relaxed).wrapping_add(1).max(1);
        let size = ge.used(0xb8);
        self.declared = (1<<(size&15), 1<<(size>>8));
        // Past the last format every texel is zero, whatever is in memory
        // (ppsspp-ref Software/Sampler.cpp, ReadTexelT).
        if ge.used(0xc3) > 10 {
            static NOTHING: [u32;64] = [0;64];
            self.keeps = false;
            return Ok((8,8,1,NOTHING.as_ptr().cast()));
        }
        let mut desc = texture::describe_current_texture(ge);
        desc.buffer_width = texture_stride(ge.used(0xa8), desc.format);
        // nativeres_core keeps mip levels behind a menu option; here they are
        // always wanted, slope mode included, and without its native
        // resolution level bias (mode 2).
        use core::sync::atomic::Ordering::Relaxed;
        texture::MIP_MODE.store(2,Relaxed);
        texture::SLOPE_MIP.store(true,Relaxed);
        // Auto and slope level modes pick a level per pixel, so every level
        // travels; const mode keeps picking one below.
        if ge.used(0xc8)&3!=1 {
            if let Some((levels,count,sizes))=mip_levels(ge,&desc) {
                self.sizes=sizes;
                return self.decode_levels(ge,&desc,&levels,0,count,sizes[3] as u32,vram,host);
            }
        }
        let filter = ge.used(0xc6);
        let max = ge.used(0xc2) >> 16 & 7;
        let mut palette_offset=0;
        if filter&4!=0 && max!=0 && ge.used(0xc8)&3==1 {
            let lod=ge.used(0xc8);
            // Const mode's level is the bias alone, in 1/16 levels. Mip
            // filtering keeps the fraction and mixes the two levels it lies
            // between; without it the level rounds up at one half
            // (ppsspp-ref Rasterizer.cpp CalculateSamplingParams).
            let detail=((lod>>16) as u8 as i8 as i32).clamp(0,max as i32*16);
            if filter&2!=0 && detail&15!=0 {
                if let Some((levels,count,_))=mip_levels(ge,&desc) {
                    let level=(detail>>4) as usize;
                    if level+1 < count as usize {
                        let near = levels.log2_size[level];
                        let far = levels.log2_size[level+1];
                        let slot = (1u32 << (near>>4)).max(1u32 << (far>>4));
                        self.sizes = [(u32::from(near) | (u32::from(far)<<8)) as f32,0.0,0.0,slot as f32];
                        return self.decode_levels(ge,&desc,&levels,level as u32,2,slot,vram,host);
                    }
                }
            }
            let level=(((lod>>16) as i8 as i32+8)>>4).clamp(0,max as i32) as u8;
            let size=ge.used(0xb8+level);
            palette_offset=level_palette(ge,&desc,level as usize);
            let width=ge.used(0xa8+level);
            desc.address=(ge.used(0xa0+level)&0xfffff0)|(width&0xf0000)<<8;
            desc.buffer_width=texture_stride(width, desc.format);
            self.declared=(1<<(size&15),1<<(size>>8));
            desc.width=1<<(size&15).min(9);
            desc.height=1<<(size>>8).min(9);
        }
        let (w,h) = (desc.width as u32,desc.height as u32);
        let size = texture::data_size(&desc).ok_or(-28)?;
        let address = desc.address;
        let mut len = source_extent(&desc, size);
        if address >= 0x0800_0000 && address < 0x0c00_0000 {
            len = len.min(0x0c00_0000 - address).max(size);
        }
        if !matches!(address, 0x08000000..=0x0bffffff | 0x04000000..=0x047fffff) { return Err(-29); }
        let indexed = self.index(ge,&desc,w*h);
        let raw = self.guest_bytes(address,len,vram,host)?;
        if desc.format == 3 && desc.swizzled == 0 && desc.buffer_width == w { return Ok((w,h,1,self.raw)); }
        let count = (w*h) as usize;
        // An index takes a byte: a console may have no room for four.
        let words = if indexed { count.div_ceil(4) } else { count };
        if words > self.capacity { self.grow(words)?; }
        // The source is valid until the next guest callback; finish conversion here.
        let data = &raw[..];
        if indexed {
            let out = unsafe { slice::from_raw_parts_mut(self.pixels.cast::<u8>(),count) };
            texture::decode_palette_indices(data,&desc,out,w as usize).map_err(|_| -2)?;
            return Ok((w,h,1,self.pixels.cast()));
        }
        let out = unsafe { slice::from_raw_parts_mut(self.pixels,count) };
        texture::decode_texture(data,&desc,&self.palette[palette_offset..],out,w as usize).map_err(|_| -2)?;
        Ok((w,h,1,self.pixels.cast()))
    }

    /// Makes room for this many decoded texels.
    fn grow(&mut self, count: usize) -> Result<(),i32> {
        // The smaller one first: a console may not have room for both.
        unsafe { free(self.pixels.cast()); }
        (self.pixels, self.capacity) = (core::ptr::null_mut(), 0);
        self.pixels = unsafe { malloc(count*4) }.cast();
        if self.pixels.is_null() { return Err(-6) }
        unsafe { self.pixels.write_bytes(0, count); }
        self.capacity = count;
        Ok(())
    }

    /// The guest bytes of one mip level, through the texture cache.
    fn level_bytes(&mut self, desc:&frame::TextureDescriptor, vram:&mut Vram, host:&Host)
        -> Result<&'static [u8],i32> {
        let size = texture::data_size(desc).ok_or(-2)?;
        let mut len = source_extent(desc, size);
        if desc.address >= 0x0800_0000 && desc.address < 0x0c00_0000 {
            len = len.min(0x0c00_0000 - desc.address).max(size);
        }
        if !matches!(desc.address, 0x08000000..=0x0bffffff | 0x04000000..=0x047fffff) { return Err(-2); }
        self.guest_bytes(desc.address,len,vram,host)
    }

    /// Texture bytes from guest memory, through the texture cache. Video
    /// memory answers to four mirrors of the same 2 MiB, so what runs past
    /// the end of it goes on at its start.
    fn guest_bytes(&mut self, address:u32, len:u32, vram:&mut Vram, host:&Host) -> Result<&'static [u8],i32> {
        if len as usize>self.raw_capacity {
            // The smaller one first: a console may not have room for both.
            unsafe { free(self.raw.cast()); }
            (self.raw, self.raw_capacity) = (core::ptr::null_mut(), 0);
            self.raw = unsafe { malloc(len as usize) }.cast();
            if self.raw.is_null() { return Err(-6) }
            self.raw_capacity = len as usize;
        }
        let raw=unsafe{slice::from_raw_parts_mut(self.raw,len as usize)};
        vram.texels.settle(host);
        vram.clean(host,address,len)?;
        let (sources, count) = &mut self.sources;
        if let Some(source) = sources.get_mut(*count) { *source = (address,len); *count += 1; }
        let in_vram=address<0x0800_0000;
        let layout=vram.layout(address);
        if self.bytes.is_some() && !vram.plain(address,len,host) { self.bytes=None; }
        let mut done=0u32;
        while done<len {
            let at=if in_vram {0x0400_0000 | (address+done)&0x1f_ffff} else {address+done};
            let end=if in_vram {0x0420_0000} else {0x0c00_0000};
            let (at,part)=match layout {
                Some(_) => (vram.place(address & !0x1f_ffff | at & 0x1f_ffff),(len-done).min(32-at%32)),
                None => (at,(len-done).min(end-at)),
            };
            if part==0 { return Err(-3); }
            let src=(host.read)(host.guest,at,part);
            if src.is_null() { return Err(-3); }
            let original=unsafe{slice::from_raw_parts(src,part as usize)};
            vram.texels.read(at,original,&mut raw[done as usize..(done+part) as usize]);
            done+=part;
        }
        self.bytes=self.bytes.map(|sums| kept::joined(sums,kept::digest(kept::EMPTY,raw)));
        Ok(unsafe{slice::from_raw_parts(self.raw,len as usize)})
    }

    /// Every mip level decoded into one texture, the levels stacked: level 0
    /// on top, each level below the one before, or that many `slot`s of rows
    /// down where their sizes follow no rule. The fragment program addresses
    /// them itself, because the shader compiler ignores an explicit level on a
    /// texture fetch.
    fn decode_levels(&mut self, ge:&GeState, base:&frame::TextureDescriptor, levels:&frame::TextureLevels, first:u32, count:u32, slot:u32,
        vram:&mut Vram, host:&Host) -> Result<(u32,u32,u32,*const u8),i32> {
        let used=&levels.log2_size[first as usize..(first+count) as usize];
        let w=used.iter().map(|s| 1u32<<(s&15)).max().unwrap_or(1);
        let rows:u32=if slot!=0 { slot*count } else { used.iter().map(|s| 1u32<<(s>>4)).sum() };
        let total=(w*rows) as usize;
        // A level that is nowhere in memory has texels of 0.
        let nowhere=|address:u32| !matches!(address, 0x08000000..=0x0bffffff | 0x04000000..=0x047fffff);
        let indexed=self.index(ge,base,total as u32) && {
            self.indexed=!(first.max(1)..first+count).any(|level| nowhere(levels.address[level as usize]));
            self.indexed
        };
        let words=if indexed { total.div_ceil(4) } else { total };
        if words > self.capacity { self.grow(words)?; }
        let mut row=0u32;
        for level in first..first+count {
            if slot!=0 { row=slot*(level-first); }
            let desc=texture::level_descriptor(base,levels,level as usize);
            let palette_offset=level_palette(ge,&desc,level as usize);
            let offset=(row*w) as usize;
            let texels=(w*desc.height as u32) as usize;
            if offset+texels>total { return Err(-6); }
            if indexed {
                let data=self.level_bytes(&desc,vram,host)?;
                let out=unsafe{slice::from_raw_parts_mut(self.pixels.cast::<u8>().add(offset),texels)};
                texture::decode_palette_indices(data,&desc,out,w as usize).map_err(|_| -2)?;
                row+=desc.height as u32;
                continue;
            }
            let out=unsafe{slice::from_raw_parts_mut(self.pixels.add(offset),texels)};
            if level>0 && nowhere(desc.address) {
                out.fill(0);
                row+=desc.height as u32;
                continue;
            }
            let data=self.level_bytes(&desc,vram,host)?;
            texture::decode_texture(data,&desc,&self.palette[palette_offset..],out,w as usize).map_err(|_| -2)?;
            row+=desc.height as u32;
        }
        Ok((w,rows,count,self.pixels.cast()))
    }
}
impl Drop for Textures {
    fn drop(&mut self) { unsafe { free(self.pixels.cast()); free(self.raw.cast()); } }
}
const ZERO_VERTEX: Vertex = Vertex { x: 0.0, y: 0.0, z: 0.0, rgba: 0, u: 0.0, v: 0.0, w: 0.0, fog: 0.0, q: 0.0, specular: 0 };
const ZERO_CORNER: geclip::Corner = geclip::Corner {
    v: ClipVertex { x: 0.0, y: 0.0, z: 0.0, w: 0.0, u: 0.0, v: 0.0, color: 0, fog: 0.0 },
    q: 0.0,
    specular: 0,
};

/// A vertex as a primitive uses it: on the screen, before the viewport, the
/// GE's reciprocal of its w, the planes it is past (`Corner::outside`) and
/// whether it is in the GE's screen range.
#[derive(Clone, Copy)]
struct Node { v: Vertex, c: geclip::Corner, r: f32, outside: u32, in_range: bool }
impl Node { const ZERO: Self = Self { v: ZERO_VERTEX, c: ZERO_CORNER, r: 0.0, outside: 0, in_range: false }; }

/// The first words of a vertex.
#[inline(always)]
fn words<const N: usize>(s: &[u8]) -> Option<[u32; N]> {
    s.as_chunks::<4>().0.first_chunk::<N>().map(|words| words.map(u32::from_le_bytes))
}

/// Whether two vertices hold the same bytes.
#[inline(always)]
fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    let (a, a_rest) = a.as_chunks::<4>();
    let (b, b_rest) = b.as_chunks::<4>();
    a.iter().zip(b).all(|(a, b)| u32::from_ne_bytes(*a) == u32::from_ne_bytes(*b)) && a_rest.iter().eq(b_rest)
}

/// What a draw works out from its matrices and lights, kept for the next
/// ones: few draws change any of them. The state counts what changes; a list
/// that sets something and then sets it back is found by comparing.
/// `ge_reset` starts the counts again and forgets this.
struct Derived {
    /// The counts of matrix and lighting changes at the last look.
    matrix_count: Option<u32>,
    light_count: Option<(u32, u32, bool, bool)>,
    /// The world, view and projection matrices these are of.
    matrices: Option<([f32; 12], [f32; 12], [f32; 16])>,
    /// The view and the projection matrix taken apart, if they can be: a
    /// scene keeps them while each thing in it has a world matrix of its own.
    apart: [Option<gesimd::Matrix>; 2],
    combined: [f32; 16],
    unpacked: Option<gesimd::Matrix>,
    view_world: [f32; 16],
    /// The registers and matrices the lights are of, and what else
    /// `Lights::of` was told.
    lit: Option<([u32; LIT_WORDS], bool, bool)>,
    lights: Option<gelight::Lights>,
}
/// The registers `Lights::of` reads: LIGHTING_ENABLE and the LIGHT_ENABLEs,
/// REVERSE_NORMAL, the material's colours and every light's.
const LIT: [core::ops::RangeInclusive<u8>; 4] = [0x17..=0x1b, 0x51..=0x51, 0x53..=0x58, 0x5b..=0x9a];
const LIT_WORDS: usize = 5 + 1 + 6 + 64 + 12 + 3;
/// Whether two are the same, bit for bit.
#[inline(always)]
fn same<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b).fold(0, |all, (a, b)| all | (a.to_bits() ^ b.to_bits())) == 0
}
impl Derived {
    const NONE: Self = Self { matrix_count: None, light_count: None, matrices: None, apart: [None; 2], combined: [0.0; 16], unpacked: None, view_world: [0.0; 16], lit: None, lights: None };
    fn transform(&mut self, ge: &GeState) {
        let (m, count) = (&ge.matrices, Some(ge.matrix_generation()));
        if self.matrix_count == count { return }
        self.matrix_count = count;
        let (world, view, projection) = self.matrices.as_ref().map_or((true, true, true), |was|
            (!same(&was.0, &m.world), !same(&was.1, &m.view), !same(&was.2, &m.projection)));
        if !world && !view && !projection { return }
        if view { self.apart[0] = gesimd::Matrix::of(&affine(&m.view)); }
        if projection { self.apart[1] = gesimd::Matrix::of(&m.projection); }
        (self.combined, self.view_world) = transform_matrices(&m.world, &m.view, &m.projection, &self.apart);
        self.unpacked = gesimd::Matrix::of(&self.combined);
        self.matrices = Some((m.world, m.view, m.projection));
    }
    fn light(&mut self, ge: &GeState, has_color: bool, force: bool) {
        let count = Some((ge.lighting_changes(), ge.matrix_generation(), has_color, force));
        if self.light_count == count { return }
        self.light_count = count;
        let mut now = [0; LIT_WORDS];
        let mut n = 0;
        for range in LIT { for opcode in range { now[n] = ge.register(opcode); n += 1; } }
        let view = &ge.matrices.view;
        for v in ge.matrices.world.iter().chain([&view[2], &view[5], &view[8]]) { now[n] = v.to_bits(); n += 1; }
        if self.lit.as_ref().is_some_and(|(was, a, b)| (*a, *b) == (has_color, force) && *was == now) { return }
        self.lights = gelight::Lights::of(ge, has_color, force);
        self.lit = Some((now, has_color, force));
    }
}
struct Scratch {
    batch: [Vertex; 192],
    batch_r: [f32; 192],
    /// Of a mesh: the vertices of each triangle in `batch`, and which of the
    /// mesh's each one there is.
    order: [u16; 768],
    owners: [u16; 192],
    vcache_keys: [u32; 64],
    vcache_vals: [Node; 64],
    nodes: [Node; 6],
    vertices: Held,
    indices: Held,
    mesh: Held,
    /// PRIMs that wait to be drawn as one, and the last one's word.
    pieces: [mesh::Piece; mesh::Piece::MOST],
    waiting: usize,
    word: u32,
    parts: [mesh::Part; mesh::Part::MOST],
    packed: Held,
    packed_indices: Held,
    triangles: Held,
    uniforms: mesh::Uniforms,
    prepared: prepared::Store,
    models: models::Models,
    /// The state of the mesh being drawn, by which to keep what is prepared
    /// for it, if anything.
    state: Option<prepared::Key>,
}
/// A mesh's vertices, transformed four at a time before its triangles are put
/// together (`Mesh::of`). What a corner takes with it is worked out for the
/// ones that are drawn.
struct Mesh<'a> {
    vertices: &'a mut [Vertex], r: &'a mut [f32], flags: &'a mut [u8],
    /// Where in the batch each was put last, which its owner there confirms.
    places: &'a mut [u8],
    /// Its position and normal, moved by the bones; empty without any.
    skinned: &'a mut [[[f32;3];2]],
}
impl Mesh<'_> {
    /// The planes the vertex is past.
    const OUTSIDE: u8 = 63;
    /// It may need a cut, or arithmetic the lanes don't do.
    const CAREFUL: u8 = 64;
    /// It has its colour, texture coordinates and fog.
    const DONE: u8 = 128;
    /// More vertices than any mesh of a game's; larger ones go one by one.
    const MOST: usize = 8192;
}
/// Vertices of the batch that were put there one by one, in the order of a
/// mesh's: each is only its own triangle's.
fn put_in_order(order: &mut [u16], owners: &mut [u16], named: &mut usize, at: core::ops::Range<usize>) {
    for k in at {
        (order[*named], owners[k]) = (k as u16, u16::MAX);
        *named += 1;
    }
}
/// Triangles for the backend's GPU: the vertices as they were read, the
/// corners' places among them, and the pixels they are in.
struct Whole<'a> { vertices: &'a [u8], triangles: &'a [u16], at: [f32; 4],
    /// What the backend is to call them, or has them by already; then there
    /// are none here.
    model: Option<&'a models::Model>,
    /// Of a model the backend has: the first corner to draw, and how many.
    run: Option<(u32, u32)> }
impl Whole<'_> {
    /// Where the corners' names are, and how many.
    fn corners(&self) -> (*const u16, u32) {
        if self.triangles.is_empty() { (core::ptr::null(), self.run.map_or(self.model.map_or(0, |model| model.corners), |run| run.1)) }
        else { (self.triangles.as_ptr(), self.triangles.len() as u32) }
    }
    fn name(&self, mesh: &mut mesh::Mesh) {
        let Some(model) = self.model else { return };
        (mesh.serial, mesh.bytes) = (model.serial, model.size);
        if self.triangles.is_empty() { (mesh.vertices, mesh.first) = (core::ptr::null(), self.run.map_or(0, |run| run.0)); }
    }
    /// The part these can sample of a buffer that has `held` for a texture that
    /// goes on with its last texels past its edges, if they name texels.
    fn sampled(&self, ge: &GeState, held: vram::Rect) -> Option<vram::Rect> {
        let (f, layout) = (ge.vertex_format(), ge.vertex_layout());
        if self.model.is_some() || !f.is_through() || f.0 & 3 != 2 || f.morph_count() != 1 || ge.used(0xc7) & 0x101 != 0x101 { return None }
        let at = layout.texcoord_offset? as usize;
        let (low, high) = self.vertices.chunks_exact(layout.size as usize).fold(([u16::MAX; 2], [0; 2]), |(low, high), v| {
            let of = [0, 2].map(|k| u16::from_le_bytes([v[at + k], v[at + k + 1]]));
            ([low[0].min(of[0]), low[1].min(of[1])], [high[0].max(of[0]), high[1].max(of[1])])
        });
        let part = |k: usize| ((held[k] + u32::from(low[k]).saturating_sub(2)).min(held[k+2] - 1), (held[k] + u32::from(high[k]) + 3).min(held[k+2]));
        let ((left, right), (top, bottom)) = (part(0), part(1));
        Some([left, top, right, bottom])
    }
    fn opaque_colors(&self, ge: &GeState) -> bool {
        match self.model { Some(model) => model.opaque, None => mesh::Mesh::opaque_colors(ge.vertex_format(), ge.vertex_layout(), self.vertices) }
    }
}
/// For vertices that follow each other.
const NO_ORDER: (*const u16, u32) = (core::ptr::null(), 0);
/// How far the room for the parts of some PRIMs is used: the bytes of indices,
/// the triangles, the addresses of the vertices to read next, which place
/// among the vertices the first of those takes, which part it is for, and how
/// many they are. `sources`: all that has been read for them.
struct Packing { indices: u32, triangles: u32, start: u32, end: u32, at: u32, first: usize, noted: u32, sources: models::Sources }
impl Packing {
    const VERTICES: u32 = 128 << 10;
    const INDICES: u32 = 32 << 10;
    /// A vertex's position is read with what comes after it.
    const ROOM: usize = Self::VERTICES as usize + 64;
    const TRIANGLES: u32 = 16 << 10;
    fn bytes(&self, stride: u32) -> u32 { self.at*stride + self.end - self.start }
    fn full(&self, part: &mesh::Piece, triangles: u32, index_size: u32, stride: u32) -> bool {
        self.bytes(stride) + part.count*stride > Self::VERTICES || self.triangles + triangles > Self::TRIANGLES
            || self.indices + part.count*index_size + 4 > Self::INDICES
    }
}
fn index_bytes(f: nativeres_core::vertex::VertexFormat) -> u32 { match f.index_format() { IndexFormat::None => 0, IndexFormat::U8 => 1, IndexFormat::U16 => 2, IndexFormat::U32 => 4 } }
/// The vertex that place `i` of an index list names.
#[inline(always)]
fn named(indices: &[u8], size: u32, i: u32) -> u32 {
    let at = (i*size) as usize;
    match size {
        1 => u32::from(indices[at]),
        2 => u32::from(u16::from_le_bytes([indices[at], indices[at + 1]])),
        _ => u32::from_le_bytes([indices[at], indices[at + 1], indices[at + 2], indices[at + 3]]),
    }
}
/// A copy of what the host read.
struct Held { bytes: *mut u8, room: usize }
impl Held {
    /// The copy lasts until the next one. Its lifetime is the caller's to keep:
    /// a draw makes one, and holds the rest of `Scratch` meanwhile.
    fn copy<'a>(&mut self, from: *const u8, size: usize) -> Option<&'a [u8]> {
        if size > self.room {
            let room = size.next_power_of_two().max(4096);
            let bytes = unsafe { malloc(room) }.cast::<u8>();
            if bytes.is_null() { return None }
            unsafe { free(self.bytes.cast()); }
            (self.bytes, self.room) = (bytes, room);
        }
        unsafe {
            self.bytes.copy_from_nonoverlapping(from, size);
            Some(slice::from_raw_parts(self.bytes, size))
        }
    }
}
impl Held {
    /// This many bytes, which stay as they are from one call to the next.
    fn room<'a>(&mut self, size: usize) -> Option<&'a mut [u8]> {
        if self.room < size {
            let bytes = unsafe { malloc(size) }.cast::<u8>();
            if bytes.is_null() { return None }
            unsafe { bytes.write_bytes(0, size); free(self.bytes.cast()); }
            (self.bytes, self.room) = (bytes, size);
        }
        Some(unsafe { slice::from_raw_parts_mut(self.bytes, size) })
    }
    /// Room for a mesh of `n` vertices, whose contents are left over. As
    /// `copy`, until the next one.
    fn mesh<'a>(&mut self, n: usize, bones: bool) -> Option<Mesh<'a>> {
        let n = n.next_multiple_of(4);
        let skinned = if bones { n } else { 0 };
        let size = n*(core::mem::size_of::<Vertex>() + 4 + 1 + 1) + skinned*core::mem::size_of::<[[f32;3];2]>();
        if size > self.room {
            let room = size.next_power_of_two().max(4096);
            // Any bytes are a vertex, but they have to be some.
            let bytes = unsafe { malloc(room) }.cast::<u8>();
            if bytes.is_null() { return None }
            unsafe { bytes.write_bytes(0, room); free(self.bytes.cast()); }
            (self.bytes, self.room) = (bytes, room);
        }
        unsafe {
            let r = self.bytes.add(n*core::mem::size_of::<Vertex>());
            Some(Mesh { vertices: slice::from_raw_parts_mut(self.bytes.cast(), n),
                r: slice::from_raw_parts_mut(r.cast(), n), flags: slice::from_raw_parts_mut(r.add(4*n), n),
                places: slice::from_raw_parts_mut(r.add(5*n), n),
                skinned: slice::from_raw_parts_mut(r.add(6*n).cast(), skinned) })
        }
    }
}
impl Drop for Held { fn drop(&mut self) { unsafe { free(self.bytes.cast()); } } }
impl Scratch {
    /// Whether there is room to put the parts of PRIMs together. Without it
    /// each is drawn by itself, as without GE_MESHES.
    fn packs(&mut self) -> bool {
        self.packed.room(Packing::ROOM).is_some() && self.packed_indices.room(Packing::INDICES as usize).is_some()
            && self.triangles.room(6*Packing::TRIANGLES as usize).is_some()
    }
    const fn new() -> Self {
        Self {
            batch: [ZERO_VERTEX; 192],
            batch_r: [0.0; 192],
            order: [0; 768],
            owners: [0; 192],
            vcache_keys: [u32::MAX; 64],
            vcache_vals: [Node::ZERO; 64],
            nodes: [Node::ZERO; 6],
            vertices: Held { bytes: core::ptr::null_mut(), room: 0 },
            indices: Held { bytes: core::ptr::null_mut(), room: 0 },
            mesh: Held { bytes: core::ptr::null_mut(), room: 0 },
            pieces: [mesh::Piece::NONE; mesh::Piece::MOST],
            waiting: 0,
            word: 0,
            parts: [mesh::Part::NONE; mesh::Part::MOST],
            packed: Held { bytes: core::ptr::null_mut(), room: 0 },
            packed_indices: Held { bytes: core::ptr::null_mut(), room: 0 },
            triangles: Held { bytes: core::ptr::null_mut(), room: 0 },
            uniforms: [[0.0; 4]; mesh::VECTORS],
            prepared: prepared::Store::new(),
            models: models::Models::new(),
            state: None,
        }
    }
}

pub struct Ge { state: GeState, list: List, walk: Walk, active: bool, fault: u32, stage: u32, textures: Textures, kept: Kept, vram: Vram, carried: Carried,
    scratch: Scratch, derived: Derived,
    /// Whether the last bounding box was on the screen, which a jump asks.
    on_screen: bool,
    /// Whether draws may do without the GE's own planes (ge.h ge_quick), and
    /// whether the backend moves a mesh's vertices itself.
    quick: bool,
    meshes: bool,
    /// Whether the states of draws are stored, and meshes named for the
    /// backend to keep (GE_STORE_STATES and GE_NAME_MESHES).
    stores: bool,
    names: bool,
    /// States put aside (`ge_save_state`).
    saved: [GeState;SAVED] }

/// How many states can be put aside at once, as `GE_SAVED_STATES` in ge.h.
const SAVED: usize = 4;

#[no_mangle]
pub extern "C" fn ge_create() -> *mut Ge {
    unsafe {
        let p = malloc(core::mem::size_of::<Ge>()).cast::<Ge>();
        if !p.is_null() { Ge::write_new(p); }
        p
    }
}
/// Writes a new value to a place part by part, so that the stack holds one of
/// them at a time. Every field has to be there, those the caller writes too.
macro_rules! write_new {
    ($at:expr, $of:ident { $($field:ident: $value:expr),* $(; $own:ident)* }) => {{
        let at: *mut $of = $at;
        let _ = |$of { $($field: _,)* $($own: _),* }: &$of| ();
        $({
            #[inline(never)]
            unsafe fn part(at: *mut $of) { (&raw mut (*at).$field).write($value) }
            part(at);
        })*
    }};
}
pub(crate) use write_new;
impl Ge {
    /// # Safety
    /// `at` is room for one, and what is there is not dropped.
    unsafe fn write_new(at: *mut Self) {
        write_new!(at, Ge { state: GeState::new(), list: List::EMPTY, walk: Walk::NEW, active: false, fault: 0, stage: 0, textures: Textures::new(), kept: Kept::NONE, carried: Carried::NONE, scratch: Scratch::new(), derived: Derived::NONE, on_screen: false, quick: false, meshes: false, stores: false, names: false, saved: [const { GeState::new() };SAVED]; vram });
        Vram::write_new(&raw mut (*at).vram);
    }
    #[cfg(test)]
    fn new() -> Self {
        let mut ge = core::mem::MaybeUninit::uninit();
        unsafe { Self::write_new(ge.as_mut_ptr()); ge.assume_init() }
    }
}
#[no_mangle]
pub unsafe extern "C" fn ge_destroy(ge: *mut Ge) {
    if !ge.is_null() { free((*ge).textures.ranges.ahead.cast()); ge.drop_in_place(); free(ge.cast()); }
}

#[no_mangle]
pub unsafe extern "C" fn ge_reset(ge: *mut Ge) {
    if let Some(g) = ge.as_mut() {
        g.state = GeState::new(); g.derived = Derived::NONE; g.list = List::EMPTY; g.active = false; g.fault = 0; g.stage = 0;
        g.textures.palette.fill(0); g.textures.loaded = None; g.textures.reached.set(None); g.scratch.prepared.clear(); g.scratch.models.clear(); g.textures.ranges.changed(); g.textures.flush(); g.textures.kept.changed(); g.kept = Kept::NONE; Vram::write_new(&mut g.vram); g.carried = Carried::NONE;
    }
}

/// Puts the registers and matrices aside between lists, as sceGeSaveContext
/// and a list with a context of its own do. A reset leaves them.
#[no_mangle]
pub unsafe extern "C" fn ge_save_state(ge: *mut Ge, slot: u32) -> i32 {
    let Some(ge) = ge.as_mut() else { return -1 };
    if ge.active || slot as usize >= SAVED { return -1 }
    ge.saved[slot as usize].clone_from(&ge.state);
    0
}
/// And back.
#[no_mangle]
pub unsafe extern "C" fn ge_restore_state(ge: *mut Ge, slot: u32) -> i32 {
    let Some(ge) = ge.as_mut() else { return -1 };
    if ge.active || slot as usize >= SAVED { return -1 }
    ge.state.restore_context(&ge.saved[slot as usize]);
    0
}

/// Names what guest memory holds, for a caller whose memory only the lists
/// change from one call to the next.
#[no_mangle]
pub unsafe extern "C" fn ge_memory(ge: *mut Ge, name: u32) {
    let Some(ge) = ge.as_mut() else { return };
    let kept = &mut ge.textures.kept;
    if kept.memory != name { kept.changed(); ge.scratch.models.changed(); ge.textures.ranges.changed(); }
    kept.memory = name;
}
/// Says that guest memory has changed, but no texture in it.
#[no_mangle]
pub unsafe extern "C" fn ge_memory_changed(ge: *mut Ge) {
    if let Some(ge) = ge.as_mut() { ge.scratch.models.changed(); ge.textures.ranges.changed(); }
}

/// Starts the digests in advance (ahead.rs) for the frame that begins, and
/// gives what `ge_ahead_work` and `ge_ahead_end` take, or null (ge.h).
#[no_mangle]
pub unsafe extern "C" fn ge_ahead_begin(ge: *mut Ge, read: Option<Read>, user: *mut c_void) -> *mut ahead::Ahead {
    let (Some(ge), Some(read)) = (ge.as_mut(), read) else { return core::ptr::null_mut() };
    let ahead = &mut ge.textures.ranges.ahead;
    if ahead.is_null() { *ahead = ahead::Ahead::new(); }
    if !ahead.is_null() && ahead::Ahead::end(*ahead) { ahead::Ahead::begin(*ahead, read, user); }
    *ahead
}
#[no_mangle]
pub unsafe extern "C" fn ge_ahead_work(ahead: *mut ahead::Ahead) -> i32 { i32::from(!ahead.is_null() && ahead::Ahead::work(ahead)) }
#[no_mangle]
pub unsafe extern "C" fn ge_ahead_end(ahead: *mut ahead::Ahead) -> i32 { i32::from(!ahead.is_null() && !ahead::Ahead::end(ahead)) }
#[no_mangle]
pub unsafe extern "C" fn ge_ahead_counts(ahead: *const ahead::Ahead, out: *mut [u32; 2]) {
    *out = ahead.as_ref().map_or([0; 2], |ahead| [ahead.taken, ahead.missed]);
}

#[no_mangle]
pub unsafe extern "C" fn ge_start(ge: *mut Ge, pc: u32) -> i32 {
    let Some(ge) = ge.as_mut() else { return -1 };
    if ge.active || physical(pc) == 0 || pc & 3 != 0 { return -1; }
    ge.list = List::new(physical(pc));
    ge.on_screen = false;
    ge.kept = Kept::NONE;
    ge.active = true;
    ge.fault = 0;
    0
}

struct Memory { read: Read, user: *mut c_void }
impl Memory {
    fn bytes(&self, address: u32, len: usize) -> Option<&[u8]> {
        let address = physical(address);
        if address as usize + len > 0x1000_0000 { return None; }
        let p = (self.read)(self.user, address, len as u32);
        if p.is_null() { None } else { Some(unsafe { slice::from_raw_parts(p, len) }) }
    }
}
impl PspMemory for Memory {
    fn read_u32(&mut self, address: u32) -> Option<u32> {
        if address & 3 != 0 { return None; }
        Some(u32::from_le_bytes(self.bytes(address, 4)?.try_into().ok()?))
    }
    fn read_words(&mut self, address: u32, out: &mut [u32]) -> Option<()> {
        let bytes = self.bytes(address, out.len().checked_mul(4)?)?;
        // (Both sides are little endian.)
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), bytes.len()); }
        Some(())
    }
}

/// One end of a block transfer: where its rows start, how far apart they are,
/// and the memory they address, which for VRAM wraps at its 2 MiB mirrors.
/// `shown` is the address itself, whose mirror may shuffle what it shows.
struct Side { origin: u32, offset: u32, pitch: u32, span: u32, wrap: bool, shown: u32 }

/// The mip levels a draw may take, how many, and their sizes for the shader:
/// four bits each for the logarithms of a level's width and height, three
/// levels to a number, and last the rows from one level to the next, or 0
/// where each is half as tall as the one before and they follow each other.
/// The GE takes the size of each level from its own register, whatever the
/// others say (PPSSPP FuncId.cpp): games halve only the width, for one.
fn mip_levels(ge: &GeState, base: &nativeres_core::frame::TextureDescriptor)
    -> Option<(nativeres_core::frame::TextureLevels,u32,[f32;4])> {
    let max=ge.used(0xc2)>>16&7;
    if ge.used(0xc6)&4==0 || max==0 { return None }
    let mut levels=nativeres_core::frame::TextureLevels::default();
    let (mut packed,mut halves,mut slot)=([0u32;3],true,0);
    for level in 0..=max {
        let (address,width,size)=(ge.used(0xa0+level as u8),ge.used(0xa8+level as u8),ge.used(0xb8+level as u8));
        let i=level as usize;
        let (across,down)=if level==0 { (base.width.trailing_zeros(),base.height.trailing_zeros()) }
            else { ((size&15).min(9),(size>>8&15).min(9)) };
        if level>0 {
            let before=levels.log2_size[i-1] as u32;
            halves&=across==(before&15).saturating_sub(1) && down+1==before>>4;
        }
        levels.address[i]=if level==0 {base.address} else {physical((address&0xff_fff0)|(width&0xf_0000)<<8)};
        levels.buffer_width[i]=if level==0 {base.buffer_width as u16} else {texture_stride(width, base.format) as u16};
        levels.log2_size[i]=(across|down<<4) as u8;
        packed[i/3]|=(across|down<<4)<<(8*(i%3));
        slot=slot.max(1u32<<down);
    }
    let [a,b,c]=packed.map(|v| v as f32);
    Some((levels,max+1,[a,b,c,if halves {0.0} else {slot as f32}]))
}

/// Where a mip level's palette starts in the one that is loaded, in words.
/// With a palette for each level (TEXTURE_MODE bit 8) the level goes above the
/// index's own bits, as far as the palette reaches: past the sixteen of a
/// 4-bit index, and for an 8-bit one only into the second half of 512 16-bit
/// colours. Every other combination comes back to the start (PPSSPP
/// FuncId.cpp, from gpu/probe exp90).
fn level_palette(ge: &GeState, desc: &nativeres_core::frame::TextureDescriptor, level: usize) -> usize {
    if ge.used(0xc2)&0x100 == 0 { return 0 }
    match (desc.format, desc.clut_format&3) {
        (4, 3) => 16*level,
        (4, _) => 8*level,
        (5, 0..=2) => 128*(level&1),
        _ => 0,
    }
}

/// The GE's depths are the whole numbers below this; a vertex has its own
/// divided by it, which is exact, as it is in the shader.
const DEPTHS: f32 = 65536.0;
/// The least 1/w whose logarithm, the way the GE takes it, is at least this:
/// nearer than that its level is above 0 and the texture minified.
fn minified_below(base: i32) -> f32 {
    f32::from_bits(((base + 127*16).clamp(0, 255*16) as u32) << 19)
}

/// The drawn buffer a texture is, when its texels are that buffer's pixels as
/// they are: the buffer, the row and column the texture starts at, and its
/// size, clamped to what the buffer holds. The backend then samples the buffer
/// itself. Any other texture, one that reads the same bytes in another format
/// or at another stride included, is read from guest memory, which holds what
/// the GE drew by then (vram.rs).
fn frame_texture(ge: &GeState, vram: &Vram) -> Option<(usize,Surface,u32,u32,u32,u32)> {
    // Swizzled texels and smaller levels are read from memory.
    if ge.used(0xc2)&1 != 0 || ge.used(0xc2)>>16 != 0 && ge.used(0xc6)&4 != 0 { return None }
    let address = physical((ge.used(0xa0)&0xff_fff0) | (ge.used(0xa8)&0xf_0000)<<8);
    // Through a mirror that shuffles it, no row of a buffer is a texture's.
    if address & 0x3f80_0000 != 0x0400_0000 || vram.layout(address).is_some() { return None }
    let size = ge.used(0xb8);
    let (w,h) = (1u32<<(size&15), 1u32<<(size>>8));
    // The GE reads no texel past the 512th of a row or a column: a larger
    // texture is its first 512, which it repeats.
    let wrap = ge.used(0xc7);
    if w>512 && wrap&1==0 || h>512 && wrap&0x100==0 { return None }
    let (w,h) = (w.min(512),h.min(512));
    let (index,row,column) = vram.sampled(address, ge.used(0xa8)&0x7ff, ge.used(0xc3), w, h)?;
    let buffer = vram.surface(index);
    // A texture reaching past the buffer is drawn from what the buffer
    // holds.
    Some((index, buffer, row, column, w.min(buffer.stride-column), h.min(buffer.height-row)))
}

/// Whether a draw surely reads nothing but the buffer `frame_texture` found
/// for its texture, wherever its coordinates are, and changes none of it.
fn apart(ge: &GeState, found: &(usize,Surface,u32,u32,u32,u32)) -> bool {
    let &(_, _, _, _, w, h) = found;
    let size = ge.used(0xb8);
    (w,h) == (1<<(size&15).min(9), 1<<(size>>8).min(9)) && elsewhere(ge, found)
}
/// Whether a draw changes nothing of the part of a buffer `frame_texture`
/// found.
fn elsewhere(ge: &GeState, &(_, buffer, row, column, w, h): &(usize,Surface,u32,u32,u32,u32)) -> bool {
    let bytes = |format: u32| if format == 3 { 4 } else { 2 };
    let (bpp, pitch) = (bytes(buffer.format), buffer.stride*bytes(buffer.format));
    let first = (buffer.address & (vram::VRAM-1)) + row*pitch + column*bpp;
    let end = first + (h-1)*pitch + w*bpp;
    let rows = u32::from(ge.scissor().3) + 1;
    let (depth, depth_stride) = ge.depth_buffer();
    [(ge.framebuffer_address(), ge.framebuffer_stride()*bytes(ge.used(0xd2)&3)), (depth, depth_stride*2)].into_iter()
        .all(|(at, pitch)| { let at = at & (vram::VRAM-1); at >= end || at + rows*pitch <= first })
}

/// The format of a vertex that is only a place on the screen, in 16 bits.
const BARE: u32 = 0x80_0100;
/// An upright rectangle on the screen at one depth.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Block { left: u16, top: u16, right: u16, bottom: u16, z: u16 }
impl Block {
    /// What a strip covers whose vertices are the upper and the lower ends of
    /// upright lines, each further right than the one before.
    fn of(strip: &[[u8; 6]]) -> Option<Self> {
        let read = |v: &[u8; 6]| [0, 2, 4].map(|k| u16::from_le_bytes([v[k], v[k + 1]]));
        let ([left, top, z], [_, bottom, _]) = (read(strip.first()?), read(strip.get(1)?));
        let mut right = None;
        for line in strip.chunks(2) {
            let ([x, y, z0], [below, end, z1]) = (read(&line[0]), read(line.get(1)?));
            if x != below || (y, end, z0, z1) != (top, bottom, z, z) || right.is_some_and(|right| x <= right) { return None }
            right = Some(x);
        }
        // (Past 1024 the numbers are negative sooner or later.)
        let right = right.filter(|&right| right > left && right <= 1024 && top < bottom && bottom <= 1024)?;
        Some(Self { left, top, right, bottom, z })
    }
    /// Takes in one that lies right below.
    fn goes_on(&mut self, next: &Self) -> bool {
        let joins = (next.left, next.right, next.top, next.z) == (self.left, self.right, self.bottom, self.z);
        if joins { self.bottom = next.bottom; }
        joins
    }
    /// Its corners as the four vertices of a strip.
    fn strip(&self) -> [u32; 6] {
        let [left, top, right, bottom, z] = [self.left, self.top, self.right, self.bottom, self.z].map(u32::from);
        [left | top << 16, z | left << 16, bottom | z << 16, right | top << 16, z | right << 16, bottom | z << 16]
    }
}

/// Whether video memory may hold something else in these places than when
/// `Vram::written` was `then`.
fn changed(sources: &[(u32,u32)], then: u32, vram: &Vram) -> bool {
    sources.iter().any(|&(at,len)| at < 0x0800_0000 && (vram.written_since(at,len,then) || vram.newer(at,len)))
}

/// Whether these vertices sample past what a buffer `held` texels wide and
/// high has of a texture of this `size`.
fn past_buffer<'a>(v: impl Iterator<Item=&'a Vertex> + Clone, size: (u32,u32), held: (u32,u32), wrap: u32) -> bool {
    let past = |size: u32, held: u32, clamped: bool, of: fn(&Vertex)->f32| held < size && {
        let (low,high) = v.clone().map(of).fold((f32::MAX,f32::MIN),|(l,h),t| (l.min(t),h.max(t)));
        high*size as f32 > held as f32 || !clamped && low < 0.0
    };
    past(size.0,held.0,wrap&1!=0,|v| v.u/v.q) || past(size.1,held.1,wrap&0x100!=0,|v| v.v/v.q)
}

/// The part of a buffer these vertices can sample, of which a texture of this
/// `size`, which repeats or not by `wrap`, is what is `held`.
fn sampled_part<'a>(v: impl Iterator<Item=&'a Vertex> + Clone, size: (u32,u32), held: vram::Rect, wrap: u32) -> vram::Rect {
    if !v.clone().all(|v| v.q > 0.0) { return held }
    let part = |size: u32, from: u32, to: u32, clamped: bool, of: fn(&Vertex)->f32| {
        let (low,high) = v.clone().map(of).fold((f32::MAX,f32::MIN),|(l,h),t| (l.min(t),h.max(t)));
        let (mut low,mut high) = (low*size as f32 - 2.0, high*size as f32 + 2.0);
        if !(low <= high) { return (from, to) }
        // Past an edge it goes on with the texel there, or repeats.
        if clamped { (low, high) = (low.clamp(0.0, size as f32 - 1.0), high.clamp(0.0, size as f32)); }
        else if !(low >= 0.0 && high <= size as f32) { return (from, to) }
        ((from + low as u32).min(to), (from + high as u32 + 1).min(to))
    };
    let (left,right) = part(size.0, held[0], held[2], wrap&1!=0, |v| v.u/v.q);
    let (top,bottom) = part(size.1, held[1], held[3], wrap&0x100!=0, |v| v.v/v.q);
    [left, top, right, bottom]
}

/// Whether the texels these vertices sample, of a texture of this `size` that
/// is `held` of a buffer, all lie beside the part of it they `cover`.
fn beside<'a>(v: impl Iterator<Item=&'a Vertex> + Clone, size: (u32,u32), held: vram::Rect, wrap: u32, cover: &[i32;4]) -> bool {
    if !v.clone().all(|v| v.q > 0.0) { return false }
    let [left, top, right, bottom] = sampled_part(v, size, held, wrap).map(|v| v as i32);
    right <= cover[0] || left >= cover[2] || bottom <= cover[1] || top >= cover[3]
}

/// Whether the texture matrix divides the coordinates it generates by their
/// third component, which the GE does per pixel (PPSSPP's
/// `MatrixNeedsProjection`, nativeres `Texgen::projective`).
fn projective_texgen(ge: &GeState) -> bool {
    let m = &ge.matrices.texgen;
    m[2]!=0.0 || m[5]!=0.0 || (m[8]!=0.0 && (ge.used(0xc0)>>8)&3 != 1) || m[11]!=1.0
}

/// The GE's row pitch wraps at 2048 texels. Uncompressed formats address
/// complete 16-byte chunks and have a minimum pitch of one chunk (PPSSPP
/// TextureDecoder.cpp GetTextureBufw); zero does not mean the logical width.
fn texture_stride(word: u32, format: u8) -> u32 {
    let chunk = match format {
        0..=2 | 6 => 8, 3 | 7 => 4, 4 => 32, 5 => 16, 8 => 32, 9 | 10 => 16, _ => return 0,
    };
    let width = word & 0x7ff;
    if format <= 7 { (width & !(chunk-1)).max(chunk) } else if width == 0 { chunk } else { width }
}

/// How many bytes a texture's rows span when the GE reads `width` texels from
/// each row of a buffer `buffer_width` texels wide: narrower buffers make the
/// rows overlap, and the last one runs past the buffer's own end
/// (ppsspp-ref TextureCacheCommon.cpp SourceExtent).
fn source_extent(desc: &frame::TextureDescriptor, size: u32) -> u32 {
    let bits = match desc.format { 4 => 4, 5 => 8, 0|1|2|6 => 16, 3|7 => 32, _ => return size };
    let (w, h, bufw) = (desc.width as u32, desc.height as u32, desc.buffer_width);
    if bufw >= w || bufw == 0 || h == 0 { return size }
    if desc.swizzled != 0 {
        // Swizzled textures live in 16-byte x 8-row blocks (nativeres_core
        // texture::read_row). Horizontal pieces step by 128 bytes, so a row
        // wider than `buffer_width` reaches into later block rows.
        let blocks_per_row = (bufw * bits / 8).max(16) / 16;
        let last_y = h - 1;
        let block_row_start = (last_y / 8) * blocks_per_row * 128 + (last_y % 8) * 16;
        let out_bytes = (w * bits).div_ceil(8);
        let pieces = out_bytes.div_ceil(16);
        let tail = ((out_bytes - 1) % 16) + 1;
        return size.max(block_row_start + (pieces - 1) * 128 + tail);
    }
    size + ((w - bufw)*bits + 7)/8
}

impl Side {
    /// The address this many bytes into the transfer's own addressing.
    fn at(&self, delta: u32) -> u32 {
        self.origin + if self.wrap { (self.offset + delta) % self.span } else { self.offset + delta }
    }

    /// How many bytes from there stay contiguous.
    fn room(&self, delta: u32) -> u32 {
        if self.wrap { self.span - (self.offset + delta) % self.span } else { u32::MAX }
    }
}

const NO_TILE: [(*const u8, usize); 2] = [(core::ptr::null(), 0); 2];
/// These bytes of the vertices or the indices that are drawn from there
/// (`Visitor::tile`).
fn in_tile(tile: &[(*const u8, usize); 2], address: u32, bytes: u32) -> Option<*const u8> {
    tile.iter().zip([patch::VERTEX_BASE, patch::INDEX_BASE]).find_map(|(&(at, size), base)| {
        let from = address.checked_sub(base)? as usize;
        (from + bytes as usize <= size).then(|| unsafe { at.add(from) })
    })
}

struct Visitor<'a> { draw: Draw, read: Read, write: Option<Write>, user: *mut c_void, guest: *mut c_void, host: Host, vram: &'a mut Vram, fault: u32, error: i32, stage: core::cell::Cell<u32>, textures: &'a mut Textures,
    kept: &'a mut Kept, carried: &'a mut Carried,
    scratch: &'a mut Scratch, derived: &'a mut Derived,
    /// Whether the normals drawn now are a patch's own.
    generated_normals: bool,
    /// The vertices and the indices of the curve's tile being drawn, or of the
    /// PRIMs drawn as one, and how many bytes they are.
    tile: [(*const u8, usize); 2],
    on_screen: bool,
    /// The rightmost place a corner of the primitive under way was at.
    reach: f32,
    /// The buffer that has all of the one drawn into, and the column and row
    /// of it where that one starts.
    within: Option<(Surface,u32,u32)>,
    quick: bool,
    meshes: bool,
    stores: bool,
    /// (For the lookup of meshes, which is still to come.)
    #[allow(dead_code)]
    names: bool,
    /// Cached `view * projection` (invalidated on opcodes 0x3c..=0x3f).
    /// Whether any texture/CLUT/transfer register changed since last decode.
    texture_dirty: bool }

/// What one draw of a list leaves for a later one, which a stall or a spent
/// budget between them must not lose.
struct Kept {
    /// The kind of primitive the list drew last, for a draw that keeps it.
    previous_prim: u32,
    /// Vertices given as registers rather than read from memory, the kind of
    /// primitive they build and the state its first command asked for
    /// (ppsspp-ref GPUCommon.cpp Execute_ImmVertexAlphaPrim).
    immediate: ([Vertex;128], usize, u32, u32),
}
impl Kept {
    const NONE: Self = Self { previous_prim: 0,
        immediate: ([Vertex { x:0.0, y:0.0, z:0.0, rgba:0, u:0.0, v:0.0, w:0.0, fog:0.0, q:1.0, specular:0 };128],0,8,0) };
}

/// The bits of a register the GE has a use for (PPSSPP GPU/GPUState.h). Games
/// leave others set, and they change nothing.
const fn bits_in_use(opcode: u8) -> u32 {
    match opcode {
        0x17..=0x28 | 0x38 | 0x50 | 0x51 | 0x5e | 0x9b | 0xe7 | 0xea => 1,
        0x2a => 0x7f,
        0x3a | 0x3c | 0x3e | 0x40 | 0xc3 | 0xe6 => 0xf,
        0x36 => 0x7f7f,
        0x37 | 0xd2 | 0xd8 => 3,
        0x53 | 0xde => 7,
        0x58 | 0x5d | 0xe9 => 0xff,
        0x5f..=0x62 | 0xc0 | 0xc1 => 0x303,
        0x4c | 0x4d | 0xd6 | 0xd7 => 0xffff,
        0x15 | 0x16 | 0xd4 | 0xd5 | 0xeb | 0xec | 0xee => 0xf_ffff,
        0xa8..=0xaf => 0xff_07ff,
        0xb8..=0xbf => 0xf0f,
        0xc2 => 0x7_0101,
        0xc6 => 0x107,
        0xc7 => 0x101,
        0xc8 => 0xff_0003,
        0xc9 => 0x1_0107,
        0xd3 => 0x701,
        0xdb | 0xdc => 0xff_ff07,
        0xdd => 0x7_0707,
        0xdf => 0x7ff,
        _ => 0xff_ffff,
    }
}
static USED_BITS: [u32;256] = {
    let mut bits = [0;256];
    let mut opcode = 0;
    while opcode < 256 { bits[opcode] = bits_in_use(opcode as u8); opcode += 1; }
    bits
};
#[inline(always)]
fn used_bits(opcode: u8) -> u32 { USED_BITS[opcode as usize] }

/// A register as the GE reads it: the bits it has a use for.
pub(crate) trait UsedBits { fn used(&self, opcode: u8) -> u32; }
impl UsedBits for GeState {
    #[inline(always)]
    fn used(&self, opcode: u8) -> u32 {
        let v = self.register(opcode) & used_bits(opcode);
        // Values past the last the GE defines act as another (ppsspp-ref
        // Software/DrawPixel.cpp, Sampler.cpp, GPUState.h).
        match opcode {
            // A factor past the fixed colour is the fixed colour.
            0xdf => v & 0x700 | (v & 15).min(10) | (v >> 4 & 15).min(10) << 4,
            // A stencil operation past the last keeps.
            0xdd => [0,8,16].into_iter().fold(0, |out, at| out | if v >> at & 7 > 5 { 0 } else { v & 7 << at }),
            0xc8 if v & 3 == 3 => v & !2,
            0xc0 if v & 3 == 3 => v & !3,
            0x37 if v == 3 => 0,
            _ => v,
        }
    }
}

// Unsupported opcodes are faults even if their payload is zero. The only
// exception is known enable bits, for which disabling the feature is valid.
#[inline(always)]
fn check(c: Command) -> bool {
    c.0 & UNSUPPORTED[c.opcode() as usize] == 0 || c.opcode() == op::VERTEX_TYPE && supported(c.opcode(), c.data())
}
/// Of every command the bits none of which may be set: for an unsupported
/// command all of them, its own number's included. A vertex format's bits are
/// not judged one by one, so it is looked at whole.
static UNSUPPORTED: [u32;256] = {
    let mut out = [0;256];
    let mut i = 0;
    while i < 256 {
        if !supported(i as u8, 0) { out[i] = !0; }
        let mut bit = 0;
        while bit < 24 {
            if !supported(i as u8, 1 << bit) { out[i] |= 1 << bit; }
            bit += 1;
        }
        i += 1;
    }
    out
};
const fn supported(opcode: u8, data: u32) -> bool {
    let d = data & bits_in_use(opcode);
    match opcode {
        op::NOP | 0xff | op::BASE | op::OFFSET_ADDRESS | op::ORIGIN | op::VERTEX_ADDRESS |
        op::INDEX_ADDRESS | 0x07 | 0x09 | 0x0e | op::JUMP | op::CALL | op::RET | op::END | op::FINISH | op::PRIM => true,
        // A format without a position is valid: its draws show nothing.
        op::VERTEX_TYPE => d & !0x9d_dfff == 0 && !matches!((d >> 2) & 7, 1..=3),
        op::BEZIER | op::SPLINE => true,
        0x36 => d & !0x7f7f == 0,
        0x37 => true,
        0x38 | 0x51 | 0x17..=0x1b => d <= 1,
        // The number may lie past a matrix's end: what is written there is
        // ignored, and a saved context holds the number just past it.
        0x2a | 0x3a | 0x3c | 0x3e | 0x40 => true,
        0x2b..=0x33 | 0x5b | 0x63..=0x8e => true,
        0x53 => d <= 7,
        0x54 | 0x56 | 0x57 | 0x5c | 0x8f..=0x9a => true,
        0x5d => d <= 255,
        0x5e..=0x62 => true,
        // The region a list draws in starts at its buffer's own corner; the
        // GE's scissor, not the region, moves the part that is drawn.
        0x15 => d == 0,
        0x16 => (d & 1023) < 1024 && (d >> 10) < 1024,
        0xd4 | 0xd5 => true,
        0xd6 | 0xd7 => d <= 65535,
        0x1c => d<=1,
        0x25 => d<=1,
        0x20 | 0x28 => d<=1,
        // Patch culling shows no effect on a PSP: PPSSPP ignores it, and the
        // recorded frames that set it match a PSP's pixels without it. 0xfe
        // is a command the GE has no use for.
        0x26 | 0xfe => true,
        0xe6 => d <= 15,
        0x1f => d<=1,
        0xcd..=0xcf => true,
        0x1d | 0x9b | 0x22 | 0x27 => d <= 1,
        0xd8 => d<=3,
        0xd9 | 0xda => true,
        0xdb => d&0xf8==0,
        0x1e | 0x21 | 0x23 | 0x24 | 0xe7 => d <= 1,
        0x50 => d <= 1,
        0x3b | 0x3d | 0x3f | 0x41..=0x4b => true,
        0x4c | 0x4d => d <= 0xffff,
        0x55 => true,
        0x58 => d <= 255,
        // The draw and depth buffers are the caller's surfaces wherever a
        // list puts them, however many it moves between.
        0x9c | 0x9e => true,
        0x9d | 0x9f => true,
        0xd2 => d <= 3,
        0xd3 => true,
        0xdc => d & 0xf8 == 0,
        0xdd => true,
        0xde => d <= 7,
        0xdf => true,
        0xe0..=0xe5 => true,
        0xe8 => true,
        0xe9 => d <= 255,
        0xa0..=0xa7 | 0xb0 | 0xb1 | 0xc4 | 0xc5 => true,
        0xa8..=0xaf => d & !0xff07ff == 0,
        0xb8..=0xbf => true,
        // Texture coordinate generation: the modes the GE has, with the
        // source of mode 1 or the lights of mode 2.
        0xc0 => true,
        0xc1 => d & !0x303 == 0,
        0xc2 => d & !0x70101 == 0,
        0xc3 => true,
        0xc6 => d&7<=7,
        0xc8 | 0xd0 => true,
        // Vertices given as registers: screen coordinates, texture
        // coordinates, colour, fog and the draw itself.
        0xf0..=0xf2 | 0xf6 | 0xf7 | 0xf8 | 0xf9 => true,
        0xf3..=0xf5 => true,
        0xc7 => d & !0x101 == 0,
        0xc9 => d & !0x10107 == 0,
        0xca => true,
        0xcb | 0xcc => true,
        0xb2..=0xb5 => true,
        0xeb | 0xec | 0xee => d <= 0xfffff,
        op::TRANSFER_START => d <= 1,
        _ => false,
    }
}

impl Visitor<'_> {
    /// A vertex the list gave as registers, and the draw it completes
    /// (ppsspp-ref GPUCommon.cpp Execute_ImmVertexAlphaPrim and FlushImm).
    /// Screen coordinates in 1/16 of a pixel, the colour's alpha in the
    /// command itself, and a kind of primitive that is drawn as soon as it
    /// has the vertices it needs; the eighth kind continues the last.
    fn vertex_register(&mut self, word: u32, ge: &GeState, mem: &mut impl PspMemory) -> Result<(),i32> {
        let data = word & 0xff_ffff;
        let prim = (data >> 8) & 7;
        if prim != 7 { self.flush_immediate(ge, mem)?; }
        let through = ge.vertex_format().is_through();
        let (offset_x, offset_y) = if through { (0x8000, 0x8000) }
            else { (ge.used(0x4c) & 0xffff, ge.used(0x4d) & 0xffff) };
        let coordinate = |register: u8, offset: u32|
            ((ge.used(register) & 0xffff) as i32 - offset as i32) as f32 / 16.0;
        let float24 = nativeres_core::ge_state::float24;
        let vertex = Vertex {
            x: coordinate(0xf0, offset_x), y: coordinate(0xf1, offset_y),
            z: (ge.used(0xf2) & 0xffff) as f32 / DEPTHS,
            rgba: (ge.used(0xf6) & 0xff_ffff) | (data & 0xff) << 24,
            u: float24(ge.used(0xf3)), v: float24(ge.used(0xf4)),
            w: float24(ge.used(0xf5)),
            fog: (ge.used(0xf8) & 0xff) as f32 / 255.0,
            q: 1.0, specular: 0,
        };
        let (held, count, kind, flags) = &mut self.kept.immediate;
        if *count < held.len() { held[*count] = vertex; }
        *count += 1;
        if prim != 7 { (*kind, *flags) = (prim, word & 0x00ff_f800); }
        // Each kind is drawn as soon as it has the vertices for one; strips
        // and fans have no such count and wait for the kind to change.
        else if *kind < 8 {
            const WHEN: [usize;8] = [1,2,0,3,0,0,2,0];
            if *count == WHEN[*kind as usize] { self.flush_immediate(ge, mem)?; }
        }
        // The GE holds no more of a strip or fan than its next triangle needs.
        // Here as many as fit are drawn together, and the corners the next
        // one shares with them stay. (An even number goes, which keeps the
        // way a strip's triangles face.)
        if self.kept.immediate.1 == self.kept.immediate.0.len() {
            let (_, count, kind, flags) = self.kept.immediate;
            self.flush_immediate(ge, mem)?;
            let (held, left, ..) = &mut self.kept.immediate;
            match kind {
                2 => { held[0] = held[count-1]; *left = 1; }
                4 => { held.copy_within(count-2.., 0); *left = 2; }
                5 => { held[1] = held[count-1]; *left = 2; }
                _ => return Ok(()),
            }
            (self.kept.immediate.2, self.kept.immediate.3) = (kind, flags);
        }
        Ok(())
    }

    /// Draws the immediate vertices gathered so far, if they make a
    /// primitive, with the state its first command asked for (ppsspp-ref
    /// GPUCommon::FlushImm).
    fn flush_immediate(&mut self, ge: &GeState, mem: &mut impl PspMemory) -> Result<(),i32> {
        let (_, count, kind, flags) = self.kept.immediate;
        self.kept.immediate.1 = 0;
        self.kept.immediate.2 = 8;
        // Every primitive comes here, and nearly none has vertices waiting.
        if count == 0 || kind >= 8 { return Ok(()) }
        let held = self.kept.immediate.0;
        let needed = (flags & 0x0020_0000 != 0) == ge.is_texture_enabled()
            && (flags & 0x0004_0000 != 0) == (ge.used(0x50) != 0)
            && (flags & 0x0008_0000 != 0) == (ge.used(0x1d) != 0)
            && (flags & 0x0010_0000 != 0) == (ge.used(0x9b) != 0)
            && (flags & 0x0080_0000 != 0) == (ge.used(0x20) != 0)
            && (flags & 0x0800 != 0) == (ge.used(0x25) != 0)
            && (flags & 0x0040_0000 != 0) == (ge.used(0x1f) != 0);
        let mut own;
        let ge = if needed { ge } else {
            own = ge.clone();
            for (opcode,bit) in [(0x25,0x0800),(0x50,0x4_0000),(0x1d,0x8_0000),(0x1e,0x20_0000),(0x1f,0x40_0000),(0x20,0x80_0000)] {
                own.set_register(Command(opcode<<24 | (flags&bit!=0) as u32));
            }
            own.set_register(Command(0x9b00_0000 | (flags&0x10_0000!=0) as u32));
            &own
        };
        let vertices = &held[..count.min(held.len())];
        self.draw(kind << 16 | vertices.len() as u32, ge, mem, Some(vertices)).map(|_| ())
    }
}

impl Visitor<'_> {
    /// A command that only sets a register: whether it is one that can be
    /// drawn with.
    #[inline(always)]
    fn register(&mut self, c: Command) -> bool {
        if matches!(c.opcode(), 0xa0..=0xc9 | 0xea) { self.texture_dirty = true; }
        if check(c) { return true }
        self.stage.set(0);
        (self.error, self.fault) = (-2, c.0);
        false
    }
    /// What a command does beside setting its register.
    fn command(&mut self, c: Command, ge: &GeState, mem: &mut impl PspMemory) {
        self.stage.set(0);
        let opcode = c.opcode();
        if matches!(opcode, 0xa0..=0xc9 | 0xcb | 0xea) { self.texture_dirty = true; }
        self.error = if !check(c) { -2 } else if opcode == op::PRIM {
            self.primitive(c.data(), ge, mem).unwrap_or_else(|e| e)
        } else if matches!(opcode,op::BEZIER|op::SPLINE) {
            self.curve(c,ge,mem).err().unwrap_or(0)
        } else if opcode == 0xc4 {
            let blocks = if c.data()&127==64 {64} else {c.data()&63};
            self.vram.clean(&self.host,ge.clut_address(),blocks*32).err()
                .unwrap_or_else(|| self.textures.load(ge,c.data(),mem))
        } else if opcode==0xf7 {
            self.vertex_register(c.0, ge, mem).err().unwrap_or(0)
        } else if opcode==0xcb {
            self.textures.flush(); self.vram.texels.flush(); 0
        } else if opcode == op::TRANSFER_START {
            self.transfer(c.data(), ge).err().unwrap_or(0)
        } else if opcode == 0x07 {
            self.on_screen = self.bounding_box(c.data() & 0xffff, ge, mem);
            0
        } else if opcode == op::FINISH {
            self.flush_immediate(ge, mem).err().unwrap_or(0)
        } else { 0 };
        if self.error != 0 { self.fault = c.0; }
    }

    /// Whether a box whose corners these are may be on the screen: not when
    /// all of them are past one side of what is drawn (ppsspp-ref
    /// DrawEngineCommon::TestBoundingBox). Corners that cannot be read count
    /// as on it.
    fn bounding_box(&mut self, count: u32, ge: &GeState, mem: &mut impl PspMemory) -> bool {
        let f = ge.vertex_format();
        if count == 0 { return false }
        // Of more than 256 corners the GE looks at one run.
        let (first, count) = match count { 0..=0x100 => (0, count), 0x101..=0x200 => (0, count-0x100), _ => (count-0x200, 0x100) };
        let float24 = |r: u8| nativeres_core::ge_state::float24(ge.used(r));
        let corner = |x: u32, y: u32, d: f32| [(ge.used(0x4c)/16 + x) as f32 + d, (ge.used(0x4d)/16 + y) as f32 + d];
        let (left, top, right, bottom) = (ge.used(0xd4) & 1023, ge.used(0xd4) >> 10, ge.used(0xd5) & 1023, ge.used(0xd5) >> 10);
        let [left, top] = corner(left, top, -1.0);
        let [right, bottom] = corner(right.min(ge.used(0x16) & 1023), bottom.min(ge.used(0x16) >> 10), 1.0);
        // A box that leaves the GE's own coordinates always passes.
        if right >= 4096.0 || bottom >= 4096.0 || left < 1.0 || top < 1.0 { return true }
        let m = &ge.matrices;
        let rows = |a: &[f32;12]| core::array::from_fn(|r| core::array::from_fn(|c| a[c*3+r]));
        let projection = core::array::from_fn(|r| core::array::from_fn(|c| m.projection[c*4+r]));
        let combined = ge_math::combined(&rows(&m.world), &rows(&m.view), &projection);
        let weights = morph_weights(ge, f);
        let weight_count = if f.has_weights() { f.weight_count() as usize } else { 0 };
        let mut past = if ge.used(0x1c) != 0 { 63u32 } else { 15 };
        for i in first..first+count {
            let Ok(v) = fetch(ge, mem, f, i, &weights, weight_count, false) else { return true };
            let [x,y,z,w] = [0,1,2,3].map(|c| ge_math::clip_component(v.position, &combined, c));
            let (x, y) = (x*float24(0x42) + float24(0x45)*w, y*float24(0x43) + float24(0x46)*w);
            let inside = [x >= left*w, x <= right*w, y >= top*w, y <= bottom*w, z >= -w, z <= w];
            past &= inside.into_iter().enumerate().fold(0, |m, (i, inside)| m | (!inside as u32) << i);
        }
        past == 0
    }
}

/// What a draw leaves for one whose vertex format has no texture coordinates
/// or no normal: the ones its last vertex had.
#[derive(Clone,Copy)]
struct Carried { texcoord: [f32;2], normal: [f32;3],
    /// What each component of a zero normal is taken as. The last Bezier
    /// patch says which way it points (ppsspp-ref
    /// TransformUnit::NoteBezierPatch).
    zero_normal: f32 }
impl Carried {
    const NONE: Self = Self { texcoord: [0.0;2], normal: [0.0;3], zero_normal: 1.0 };
    fn for_mesh(&self, generated: bool) -> ([f32;2],[f32;3],f32) { (self.texcoord, self.normal, if generated { 0.0 } else { self.zero_normal }) }
}

/// A vertex or a control point as the rest of a draw takes it: scaled, morphed
/// and skinned.
/// What the lights, the texture matrix and the fog make of a vertex.
struct Shade { color: u32, specular: u32, uv: [f32;2], q: f32, fog: f32 }
/// A vertex as the list has it.
struct Fetched { position: [f32;3], normal: Option<[f32;3]>, color: Option<u32>, texcoord: [f32;2] }

/// The weights of a format's morph targets.
fn morph_weights(ge: &GeState, f: nativeres_core::vertex::VertexFormat) -> [f32;8] {
    let count = f.morph_count() as usize;
    core::array::from_fn(|i| if i<count { nativeres_core::ge_state::float24(ge.used(0x2c+i as u8)) } else { 0.0 })
}

/// Vertex `i` of a draw, through its index list if it has one (ppsspp-ref
/// VertexDecoderCommon.cpp).
fn fetch(ge: &GeState, mem: &mut impl PspMemory, f: nativeres_core::vertex::VertexFormat, i: u32,
    weights: &[f32;8], weight_count: usize, floats: bool) -> Result<Fetched, i32> {
    let idx = match f.index_format() {
        IndexFormat::None => i,
        IndexFormat::U8 => u32::from(PspMemory::read_u8(mem, ge.index_address + i).ok_or(-3)?),
        IndexFormat::U16 => u32::from(PspMemory::read_u16(mem, ge.index_address + 2*i).ok_or(-3)?),
        IndexFormat::U32 => {
            let at = ge.index_address + 4*i;
            u32::from(PspMemory::read_u16(mem, at).ok_or(-3)?) |
                u32::from(PspMemory::read_u16(mem, at+2).ok_or(-3)?) << 16
        }
    };
    let layout = ge.vertex_layout();
    let address = idx.checked_mul(layout.size).and_then(|n| ge.vertex_address.checked_add(n)).ok_or(-3)?;
    let through = f.is_through();
    let targets = f.morph_count();
    let mut target = |k: u32| {
        let at = address.checked_add(k*(layout.size/targets)).ok_or(-3)?;
        let skew = at&3;
        let mut words = [0;64];
        let words = words.get_mut(..((f.bytes_used(layout)+skew+3)/4) as usize).ok_or(-26)?;
        PspMemory::read_words(mem, at&!3, words).ok_or(-3)?;
        let bytes = VertexBytes::new(words, skew);
        Ok::<_,i32>((f.decode_3d(&bytes,layout).ok_or(-3)?, f.decode_normal(&bytes,layout),
            if through { f.decode(&bytes,layout).map(|v| v.z) } else { None }))
    };
    let (mut raw, mut normal, z) = target(0)?;
    if targets>1 {
        // The targets' values are summed by weight in the GE's adder (PPSSPP
        // GEMorphComponent, from gpu/probe exp67, exp107), the weights of the
        // bones too; a colour is cut to whole numbers. On the screen only the
        // colour has targets.
        let mut sum = [0.0f32;20];
        for k in 0..targets {
            let (v,n,_) = if k==0 { (raw,normal,None) } else { target(k)? };
            let n = n.unwrap_or([0.0;3]);
            let c = v.color.unwrap_or(0).to_le_bytes().map(f32::from);
            let values = v.position.into_iter().chain(n).chain(v.texcoord).chain(c).chain(v.weights);
            for (sum,v) in sum.iter_mut().zip(values) { *sum = gelight::add_product(*sum,v,weights[k as usize]); }
        }
        raw.color = raw.color.map(|_| u32::from_le_bytes([8,9,10,11].map(|i| sum[i] as u8)));
        if !through {
            raw.position = [sum[0],sum[1],sum[2]];
            normal = normal.map(|_| [sum[3],sum[4],sum[5]]);
            raw.texcoord = [sum[6],sum[7]];
            raw.weights.copy_from_slice(&sum[12..]);
        }
    }
    if through {
        // A depth is a whole number of 16 bits, and bytes hold no position.
        let z = z.unwrap_or(0.0);
        raw.position[2] = if z>0.0 { z.min(65535.0) } else { 0.0 };
        if f.0>>7 & 3 == 1 { raw.position = [0.0;3]; }
    } else {
        raw.position = raw.position.map(|v| v*f.position_scale());
        raw.texcoord = raw.texcoord.map(|v| v*f.texcoord_scale());
    }
    let fetched = Fetched { position: raw.position, normal, color: raw.color, texcoord: raw.texcoord };
    Ok(if through || weight_count==0 { fetched } else { skinned(ge,&raw.weights[..weight_count],fetched,floats) })
}

/// A vertex through the bones its weights name, `floats` as in `draw_rows`.
fn skinned(ge: &GeState, weights: &[f32], v: Fetched, floats: bool) -> Fetched {
    let quick = if floats { gesimd::quick_skin(&ge.matrices.bones,weights,v.position,v.normal) } else { None };
    if let Some((position,normal)) = quick { return Fetched { position, normal, ..v } }
    let (position,normal) = gesimd::skin(&ge.matrices.bones,weights,v.position,v.normal).unwrap_or_else(||
        (gelight::skin(ge,weights,v.position,true), v.normal.map(|n| gelight::skin(ge,weights,n,false))));
    Fetched { position, normal, ..v }
}

/// Control points past the ones a patch usually has.
struct Points(*mut patch::ControlPoint);
impl Points {
    fn allocate(&mut self, count: usize) -> Option<&mut [patch::ControlPoint]> {
        let p = unsafe { malloc(count*core::mem::size_of::<patch::ControlPoint>()) }.cast::<patch::ControlPoint>();
        if p.is_null() { return None }
        self.0 = p;
        for i in 0..count { unsafe { p.add(i).write(patch::ControlPoint::ZERO); } }
        Some(unsafe { slice::from_raw_parts_mut(p,count) })
    }
}
impl Drop for Points { fn drop(&mut self) { unsafe { free(self.0.cast()) } } }

impl Visitor<'_> {
    fn curve(&mut self, command: Command, ge: &GeState, mem: &mut impl PspMemory) -> Result<(),i32> {
        // Fewer than four points along either side draw nothing.
        let Some(surface) = patch::Surface::of(command.opcode()==op::SPLINE,command.data(),ge.used(0x36)) else { return Ok(()) };
        let count = patch::Surface::point_count(command.data()) as usize;
        let f = ge.vertex_format();
        if f.0 & 0x180 == 0 { return Ok(()) }
        let weights = morph_weights(ge, f);
        // A skinned patch is skinned at its control points, which the
        // tessellator then interpolates (ppsspp-ref the vertex decoder,
        // which skins before SubmitCurve sees a point).
        let weight_count = if f.has_weights() { f.weight_count() as usize } else { 0 };
        // A textured patch takes its texture coordinates from the control
        // points, which the tessellator interpolates like everything else.
        let textured = ge.is_texture_enabled() && f.has_texcoords();
        let sampled = patch::Sampled { normals:ge.used(0x17)!=0,colors:f.has_color(),texcoords:textured,facing:ge.used(0x38)!=0 };
        let mut few = [patch::ControlPoint::ZERO;patch::MAX_POINTS];
        let mut many = Points(core::ptr::null_mut());
        let points = if count<=few.len() { &mut few[..count] } else { many.allocate(count).ok_or(-6)? };
        for (i,p) in points.iter_mut().enumerate() {
            // A patch reads its control points like a draw its vertices:
            // through the index list, morphed and skinned (ppsspp-ref
            // DrawEngineCommon::SubmitCurve).
            let v = fetch(ge, mem, f, i as u32, &weights, weight_count, false)?;
            p.position = v.position;
            p.texcoord = v.texcoord;
            p.color = v.color.unwrap_or(ge.material_color()).to_le_bytes();
        }
        let mut vertices = [0;patch::TILE_VERTICES*patch::MAX_VERTEX_WORDS];
        let mut indices = [0;patch::TILE_INDICES/2];
        let mut state = ge.clone();
        // The vertices it makes are on the screen if its points were.
        let format = patch::curve_format(sampled).0 | f.0 & 0x80_0000;
        state.set_register(Command(0x12000000|format));
        state.vertex_address = patch::VERTEX_BASE;
        state.index_address = patch::INDEX_BASE;
        self.generated_normals = !f.has_normals();
        for tile in patch::tiles(&surface) {
            let (n,m) = patch::evaluate(&surface,points,sampled,&tile,&mut vertices,patch::halves(&mut indices));
            if n!=tile.vertex_count() || m!=tile.index_count() { return Err(-40); }
            let mut elements=m;
            if ge.used(0x37)==1 {
                // GE exp175/257: walk left edge down, diagonal up, then
                // right edge down only on the last column of a patch.
                let out=patch::halves(&mut indices);
                elements=0;
                let stride=(tile.u1-tile.u0+1) as u16;
                for row in 0..tile.v1-tile.v0 {
                    for col in tile.u0..tile.u1 {
                        let k=row as u16*stride+(col-tile.u0) as u16;
                        let pair=[k,k+stride,k+stride,k+1,k+1,k+stride+1];
                        let len=if (col+1)%surface.tess_u==0 {6} else {4};
                        out[elements..elements+len].copy_from_slice(&pair[..len]);
                        elements+=len;
                    }
                }
            }
            let mut view = patch::CurveMemory { inner:mem, vertices:&vertices,indices:&indices };
            if ge.used(0x37)==2 {
                state.set_register(Command(0x12000000|(format & !0x1800)));
                self.draw(n as u32,&state,&mut view,None)?;
            } else {
                let kind=if ge.used(0x37)==1 {1} else {3};
                let data=kind<<16|elements as u32;
                if self.waits(data,&state) {
                    // Drawn at once: these vertices are only there while they are.
                    let bytes=|words: &[u32]| (words.as_ptr().cast::<u8>(),4*words.len());
                    self.tile=[bytes(view.vertices),bytes(view.indices)];
                    let code=self.draw_waiting(&mut state,&mut view);
                    self.tile=NO_TILE;
                    if code!=0 { return Err(code) }
                } else { self.draw(data,&state,&mut view,None)?; }
            }
        }
        self.generated_normals = false;
        if command.opcode()==op::BEZIER {
            // Which way its last corner faces is the way zero normals point
            // from here on.
            let (across,down) = (surface.points_u as usize, surface.points_v as usize);
            let at = |u: usize, v: usize| points[v*across+u].position;
            let (corner, left, up) = (at(across-1,down-1), at(across-2,down-1), at(across-1,down-2));
            let z = (corner[0]-left[0])*(corner[1]-up[1]) - (corner[1]-left[1])*(corner[0]-up[0]);
            let z = if ge.used(0x38)!=0 { -z } else { z };
            self.carried.zero_normal = if z>0.0 { 1.0 } else if z<0.0 { -1.0 } else { 0.0 };
        }
        Ok(())
    }
    fn transfer(&mut self, mode: u32, ge: &GeState) -> Result<(), i32> {
        self.textures.last = None;
        // Only what it writes changes: video memory, or else anything.
        let in_vram = physical((ge.used(0xb4) & !15) | (ge.used(0xb5) & 0xff0000) << 8) < 0x0800_0000;
        if !in_vram { self.textures.kept.changed(); self.scratch.models.changed(); self.textures.ranges.changed(); }
        let bpp = 2 << (mode & 1);
        let size = ge.used(0xee);
        let cols = (size & 1023) + 1;
        let rows = (size >> 10) + 1;
        let width = cols * bpp;
        let side = |base, stride, pos| {
            let stride_reg = ge.used(stride);
            let stride = match stride_reg & 0x7f8 { n if n <= 1024 => n, _ => 0 };
            let base = physical((ge.used(base) & !15) | (stride_reg & 0xff0000) << 8);
            // VRAM answers to four 2 MiB mirrors, two of which show it in
            // another order (vram.rs): a transfer addressing
            // one of them reads or writes at that offset into it and carries
            // on from its start where it runs off the end (pspautotests
            // tests/gpu/transfer/mirrors.cpp, including its straddling cases,
            // and transfer/invalid.cpp, which shows a transfer reaching past
            // the last mirror wrapping the same way). Main RAM does not wrap
            // and stays bounded.
            let (origin, offset, span, wrap) = match base {
                0x0800_0000..=0x0bff_ffff => (base, 0, 0x0c00_0000 - base, false),
                0x0400_0000..=0x04ff_ffff => (0x0400_0000, base & 0x1f_ffff, 0x20_0000, true),
                _ => return Err(-2),
            };
            let pos = ge.used(pos);
            let (x, y) = (pos & 1023, pos >> 10);
            let pitch = stride*bpp;
            let side = Side { origin, offset: offset + (x + y*stride)*bpp, pitch, span, wrap, shown: base };
            if !wrap && side.offset + (rows - 1)*pitch + width > span { return Err(-3); }
            Ok(side)
        };
        let (src, dst) = (side(0xb2, 0xb3, 0xeb)?, side(0xb4, 0xb5, 0xec)?);
        let write = self.write.ok_or(-2)?;
        // (Rows that overlap their source are written in blocks of 16 bytes.)
        if in_vram { self.vram.note_written(dst.offset & !15, (rows-1)*dst.pitch + width + 32); }
        // One that starts in a plain mirror may run on into the next.
        let shuffled = |s: &Side| s.wrap && {
            let first = (s.shown & 0x60_0000) + s.offset;
            let last = first + (rows-1)*s.pitch + width-1;
            first & 0x20_0000 != 0 || first>>21 != last>>21
        };
        if shuffled(&src) || shuffled(&dst) {
            self.vram.texels.settle(&self.host);
            return self.shuffled_transfer(&src,&dst,width,rows);
        }
        // The texture cache reads what it is behind with before that changes.
        let (reach, room) = ((rows-1)*dst.pitch + width, dst.room(0));
        if room < reach || self.vram.texels.owes(dst.at(0), reach) { self.vram.texels.settle(&self.host); }
        // Rows that follow each other at both ends are one, moved in larger
        // pieces, but never in smaller ones than a row.
        let single = width;
        let (mut width, mut rows) = (width, rows);
        if rows > 1 && width == src.pitch && width == dst.pitch && src.room(0) >= reach && room >= reach {
            let (from, to) = (src.at(0), dst.at(0));
            if from >= to+reach || to >= from+reach { (width, rows) = (reach, 1); }
        }
        // What a drawn buffer holds of the source goes back to memory first,
        // and what the transfer writes is memory's from then on.
        self.vram.clean(&self.host, src.at(0), (rows-1)*src.pitch + width)?;
        if single != dst.pitch { self.vram.clean(&self.host, dst.at(0), reach)?; }
        if single == dst.pitch && room >= reach { self.vram.release(&self.host, dst.at(0), reach)?; }
        else { for row in 0..rows { self.vram.release(&self.host, dst.at(row*dst.pitch), width)?; } }
        // Once something reads it, if anything does.
        if rows == 1 && !src.wrap && room >= width && unsafe { &mut *self.guest.cast::<Later>() }.copy(src.at(0), dst.at(0), width) { return Ok(()) }
        let mut scratch = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
        for row in 0..rows {
            let (srow, drow) = (row*src.pitch, row*dst.pitch);
            if src.room(srow) >= width && dst.room(drow) >= width {
                let (from, to) = (src.at(srow), dst.at(drow));
                // A row whose source and destination overlap goes through the
                // GE's own block and buffer behaviour, as long as the whole
                // 16-byte blocks it touches are addressable; otherwise, and
                // for every row that does not overlap, this copies the row as
                // it is.
                if from < to+width && to < from+width {
                    let (sa, se) = (from & !15, (from+width+15) & !15);
                    let (da, de) = (to & !15, (to+width+15) & !15);
                    if !(self.read)(self.guest, sa, se-sa).is_null() && !write(self.guest, da, de-da).is_null() {
                        self.overlapping_row(from, to, width)?;
                        continue;
                    }
                }
            }
            // Otherwise whatever is contiguous at both ends, up to the wrap.
            let (mut done, mut most) = (0, scratch.len() as u32/single*single);
            while done < width {
                let n = (width - done).min(src.room(srow + done)).min(dst.room(drow + done)).min(most);
                let s = (self.read)(self.guest, src.at(srow + done), n);
                // The host may still have each row for itself.
                if s.is_null() && n > single { most = single; continue }
                if s.is_null() { return Err(-3); }
                unsafe { core::ptr::copy_nonoverlapping(s, scratch.as_mut_ptr().cast(), n as usize); }
                let d = write(self.guest, dst.at(drow + done), n);
                if d.is_null() && n > single { most = single; continue }
                if d.is_null() { return Err(-3); }
                unsafe { core::ptr::copy_nonoverlapping(scratch.as_ptr().cast(), d, n as usize); }
                done += n;
            }
        }
        Ok(())
    }

    /// A transfer with an end in a mirror that shuffles what it shows, 32
    /// aligned bytes at a time (ppsspp-ref SoftGpu.cpp CopyBlockTransfer).
    fn shuffled_transfer(&mut self, src: &Side, dst: &Side, width: u32, rows: u32) -> Result<(), i32> {
        let write = self.write.ok_or(-2)?;
        let mut line = [0u8; 4096];
        let run = |side: &Side, vram: &Vram, at: u32| {
            let at = side.offset + at;
            let place = if side.wrap { vram.place(0x0400_0000 | ((side.shown & 0x60_0000) + at) & 0x7f_ffff) } else { side.origin + at };
            (if side.wrap { 0x0400_0000 | place & 0x1f_ffff } else { place }, 32 - at%32)
        };
        for row in 0..rows {
            let mut done = 0;
            while done < width {
                let (at, room) = run(src, self.vram, row*src.pitch + done);
                let n = room.min(width-done);
                self.vram.clean(&self.host, at, n)?;
                let s = (self.read)(self.guest, at, n);
                if s.is_null() { return Err(-3); }
                unsafe { core::ptr::copy_nonoverlapping(s, line.as_mut_ptr().add(done as usize), n as usize); }
                done += n;
            }
            done = 0;
            while done < width {
                let (at, room) = run(dst, self.vram, row*dst.pitch + done);
                let n = room.min(width-done);
                self.vram.release(&self.host, at, n)?;
                let d = write(self.guest, at, n);
                if d.is_null() { return Err(-3); }
                unsafe { core::ptr::copy_nonoverlapping(line.as_ptr().add(done as usize), d, n as usize); }
                done += n;
            }
        }
        Ok(())
    }

    /// One row of a transfer whose source and destination overlap, as the GE
    /// copies it (ppsspp-ref `GPUCommon.cpp` `BlockTransferOverlappingRow`,
    /// from its GPU probe experiments 219 and 220, 562 of 570 cases exact).
    /// The source is read in whole aligned 16-byte blocks, four at a time from
    /// the row's first block, and each byte is placed at its destination
    /// address in a buffer of four 16-byte slots, indexed by destination
    /// address bits 4 and 5 and tagged by destination block; only the bytes
    /// inside the transfer are marked written. Placing into a slot tagged with
    /// another block writes that block's written bytes to memory and retags
    /// the slot, keeping its bytes, and reading a source block that its slot
    /// is tagged with takes the slot's bytes as they are, stale ones included.
    /// The slots are written out after the row.
    fn overlapping_row(&self, src: u32, dst: u32, bytes: u32) -> Result<(), i32> {
        let write = self.write.ok_or(-2)?;
        #[derive(Clone, Copy)]
        struct Slot { block: u32, used: bool, written: u16, data: [u8; 16] }
        let flush = |slot: &Slot| -> Result<(), i32> {
            if !slot.used || slot.written == 0 { return Ok(()); }
            let p = write(self.guest, slot.block<<4, 16);
            if p.is_null() { return Err(-3); }
            for k in 0..16 {
                if slot.written & (1<<k) != 0 { unsafe { p.add(k).write(slot.data[k]); } }
            }
            Ok(())
        };
        let mut slots = [Slot { block: 0, used: false, written: 0, data: [0; 16] }; 4];
        let (first, last) = (src>>4, (src+bytes-1)>>4);
        let delta = dst.wrapping_sub(src);
        let mut group = first;
        while group <= last {
            let count = 4.min(last-group+1);
            let mut held = [[0u8; 16]; 4];
            for i in 0..count {
                let block = group+i;
                let slot = &slots[(block & 3) as usize];
                if slot.used && slot.block == block && slot.written != 0 {
                    held[i as usize] = slot.data;
                } else {
                    let p = (self.read)(self.guest, block<<4, 16);
                    if p.is_null() { return Err(-3); }
                    unsafe { core::ptr::copy_nonoverlapping(p, held[i as usize].as_mut_ptr(), 16); }
                }
            }
            for i in 0..count {
                for k in 0..16u32 {
                    let addr = ((group+i)<<4) + k;
                    let at = addr.wrapping_add(delta);
                    let idx = ((at>>4) & 3) as usize;
                    if !slots[idx].used || slots[idx].block != at>>4 {
                        let old = slots[idx];
                        flush(&old)?;
                        slots[idx] = Slot { block: at>>4, used: true, written: 0, data: old.data };
                    }
                    slots[idx].data[(at & 15) as usize] = held[i as usize][k as usize];
                    if addr.wrapping_sub(src) < bytes { slots[idx].written |= 1<<(at & 15); }
                }
            }
            group += 4;
        }
        for slot in &slots { flush(slot)?; }
        Ok(())
    }

    fn primitive(&mut self, data: u32, ge: &GeState, mem: &mut impl PspMemory) -> Result<i32, i32> {
        prof::count(Count::Prims, 1);
        self.flush_immediate(ge, mem)?;
        if self.waits(data, ge) { return Ok(0) }
        let _why = prof::fallback(|| self.mesh_refusal(data, ge).unwrap_or(prof::Fallback::Unclassified));
        self.draw(data, ge, mem, None)
    }

    fn mesh_refusal(&self, data: u32, ge: &GeState) -> Option<prof::Fallback> {
        use prof::Fallback::*;
        let (prim, count, f) = (data >> 16 & 7, data & 65535, ge.vertex_format());
        if !self.meshes { return Some(MeshesOff) }
        if !matches!(prim, 3..=5) { return Some(if prim == 7 { Unclassified } else { Format }) }
        if count < 3 { return Some(TooFew) }
        if ge.is_clear_mode() { return if prim == 4 && f.0 == BARE { None } else { Some(Clear) } }
        if self.scratch.waiting != 0 { return None }
        // A flat triangle takes just its provoking vertex's colour.
        if f.0 & 0x180 == 0 { return Some(Format) }
        if f.morph_count() != 1 { return Some(Morph) }
        if !f.is_through() && ge.used(0x50) == 0 && (ge.used(0x17) != 0 || f.has_color()) { return Some(Flat) }
        if !check(Command((u32::from(op::VERTEX_TYPE) << 24) | f.0)) { return Some(Format) }
        if u32::from(ge.scissor().2).min(ge.used(0x16) & 1023) >= ge.framebuffer_stride() { return Some(RowSpill) }
        None
    }

    /// Whether a PRIM is one to draw as a mesh of the backend's, already lies
    /// on the screen or may clear a rectangle: it then waits for others that differ in nothing but
    /// their vertices.
    fn waits(&mut self, data: u32, ge: &GeState) -> bool {
        let (prim, count) = (data >> 16 & 7, data & 65535);
        if self.mesh_refusal(data, ge).is_some() { return false }
        let piece = mesh::Piece { prim, count, vertices: ge.vertex_address, indices: ge.index_address };
        self.scratch.pieces[self.scratch.waiting] = piece;
        self.scratch.waiting += 1;
        self.scratch.word = u32::from(op::PRIM) << 24 | data;
        self.kept.previous_prim = prim;
        true
    }

    /// Whether this PRIM could be added to those that wait.
    pub(crate) fn joins(&mut self, c: Command, ge: &GeState) -> bool {
        let (prim, count, at) = (c.data() >> 16 & 7, c.data() & 65535, self.scratch.waiting);
        if at == 0 || at == mesh::Piece::MOST || !matches!(prim, 3..=5) || count < 3 { return false }
        prof::count(Count::Prims, 1);
        self.scratch.pieces[at] = mesh::Piece { prim, count, vertices: ge.vertex_address, indices: ge.index_address };
        self.scratch.waiting += 1;
        self.scratch.word = c.0;
        self.kept.previous_prim = prim;
        true
    }

    /// Whether PRIMs wait that this command may not run before.
    fn holds_up(&self, c: Command, ge: &GeState) -> bool {
        self.scratch.waiting != 0 && match c.opcode() {
            op::NOP | op::VERTEX_ADDRESS | op::INDEX_ADDRESS | op::BASE | op::OFFSET_ADDRESS | op::ORIGIN
                | op::JUMP | op::CALL | op::RET => false,
            op::PRIM => self.scratch.waiting == mesh::Piece::MOST || !matches!(c.data() >> 16 & 7, 3..=5) || c.data() & 65535 < 3,
            // A load, a transfer or a matrix's next number does something
            // each time; any other register only if it changes.
            op::BEZIER | op::SPLINE | 0x07..=0x0f | 0x2a..=0x2b | 0x3a..=0x41 | 0xc4 | 0xcb | 0xea | 0xf0..=0xf9 => true,
            opcode => ge.register(opcode) != c.data(),
        }
    }

    /// Draws the PRIMs that wait.
    fn draw_waiting(&mut self, ge: &mut GeState, mem: &mut impl PspMemory) -> i32 {
        let (vertices, indices, prim) = (ge.vertex_address, ge.index_address, self.kept.previous_prim);
        let count = core::mem::take(&mut self.scratch.waiting);
        if count == 0 { return 0 }
        self.error = self.draw_pieces(count, ge, mem).err().unwrap_or(0);
        if self.error != 0 { self.fault = self.scratch.word; }
        (ge.vertex_address, ge.index_address, self.kept.previous_prim) = (vertices, indices, prim);
        self.error
    }
    /// One of them, or a part of it, the way every other draw goes.
    fn draw_piece(&mut self, piece: &mesh::Piece, ge: &mut GeState, mem: &mut impl PspMemory) -> Result<(), i32> {
        (ge.vertex_address, ge.index_address) = (piece.vertices, piece.indices);
        self.draw(piece.prim << 16 | piece.count, ge, mem, None).map(|_| ())
    }

    /// Clears with the PRIMs that wait. Games clear the screen in strips of
    /// narrow columns, one below the other: what those cover together is one
    /// rectangle, every pixel of it once.
    fn clear_pieces(&mut self, count: usize, ge: &mut GeState, mem: &mut impl PspMemory) -> Result<(), i32> {
        let _why = prof::fallback(|| prof::Fallback::Clear);
        let mut all: Option<Block> = None;
        for i in 0..=count {
            let piece = (i < count).then(|| self.scratch.pieces[i]);
            let block = piece.and_then(|piece| self.block(&piece, ge));
            if let (Some(before), Some(block)) = (&mut all, &block) { if before.goes_on(block) { continue } }
            if let Some(block) = all.take() {
                let corners = block.strip();
                let mut view = patch::CurveMemory { inner: mem, vertices: &corners, indices: &[] };
                let before = core::mem::replace(&mut self.tile, [(corners.as_ptr().cast(), size_of_val(&corners)), (core::ptr::null(), 0)]);
                let drawn = self.draw_piece(&mesh::Piece { prim: 4, count: 4, vertices: patch::VERTEX_BASE, indices: 0 }, ge, &mut view);
                self.tile = before;
                drawn?;
            }
            all = block;
            if let (Some(piece), None) = (piece, &all) { self.draw_piece(&piece, ge, mem)?; }
        }
        Ok(())
    }
    /// The rectangle a strip covers, if its vertices are `BARE` and it is one
    /// of columns side by side.
    fn block(&self, piece: &mesh::Piece, ge: &GeState) -> Option<Block> {
        let (at, size) = (physical(piece.vertices), ge.vertex_layout().size);
        // (What the list drew into video memory may not be there yet.)
        if piece.prim != 4 || piece.count < 4 || piece.count % 2 != 0 || size != 6 || at < 0x0800_0000 { return None }
        let p = self.look(at, 6*piece.count);
        if p.is_null() { return None }
        Block::of(unsafe { slice::from_raw_parts(p.cast::<[u8; 6]>(), piece.count as usize) })
    }

    fn draw_pieces(&mut self, count: usize, ge: &mut GeState, mem: &mut impl PspMemory) -> Result<(), i32> {
        let _in = section(Section::Join);
        prof::count(Count::Pieces, count as u32);
        if ge.is_clear_mode() { return self.clear_pieces(count, ge, mem) }
        let f = ge.vertex_format();
        let float24 = |r: u8| nativeres_core::ge_state::float24(ge.used(r));
        let (scale, centre) = ([0x42, 0x43, 0x44].map(float24), [0x45, 0x46, 0x47].map(float24));
        self.derived.transform(ge);
        self.within = self.window(ge);
        let (left, top, right, bottom) = ge.scissor();
        // A draw looks at its own coordinates if its texture reaches past the
        // end of a buffer the list drew into, and one that may change what
        // it samples waits for no other; and the programs take plain numbers
        // only.
        let sampled = ge.is_texture_enabled().then(|| frame_texture(ge, self.vram)).flatten();
        use prof::Fallback;
        let alone = if sampled.is_some_and(|found| !apart(ge, &found) && !(elsewhere(ge, &found) && self.stays_within(count, ge, (found.4, found.5)))) { Some(Fallback::FrameFeedback) }
            else if ge.used(0x1f) != 0 && !(float24(0xcd).is_finite() && float24(0xce).is_finite()) { Some(Fallback::NonfiniteFog) }
            else if self.within.is_some_and(|(_,column,_)| u32::from(right).min(ge.used(0x16) & 1023) + column >= ge.framebuffer_stride()) { Some(Fallback::RowSpill) }
            else if !f.is_through() && (self.derived.unpacked.is_none() || gesimd::Viewport::of(scale, centre).is_none()) { Some(Fallback::NonfiniteTransform) }
            else if !self.scratch.packs() { Some(Fallback::NoPacking) }
            else { None };
        if let Some(why) = alone {
            let _why = prof::fallback(|| why);
            for i in 0..count { let piece = self.scratch.pieces[i]; self.draw_piece(&piece, ge, mem)?; }
            return Ok(())
        }
        let clip = ge.used(0x1c) != 0;
        let tall = if ge.is_texture_enabled() || ge.used(0x1f) != 0 { f32::MAX } else { 2046.0 };
        let view = mesh::View::of(&self.derived.combined, scale, centre,
            [ge.used(0x4c) as f32/16.0, ge.used(0x4d) as f32/16.0], clip,
            mesh::depths(ge.used(0xd6).min(65535), ge.used(0xd7).min(65535), clip),
            [f32::from(left), f32::from(top), f32::from(right) + 1.0, f32::from(bottom) + 1.0], tall);
        let mut known = None;
        let (mut key, mut checking) = (None, false);
        if let Some(held) = self.host.buffers.and_then(|b| b.mesh_held).filter(|_| self.names && !f.is_through() && self.scratch.models.tally.trusted()) {
            let contents = self.contents(count, ge)?;
            let name = match contents { Some(contents) => models::Models::name(contents, count, f.0), None => models::Models::key(&self.scratch.pieces[..count], f.0) };
            let host = &self.host;
            let ranges = &mut self.textures.ranges;
            known = self.scratch.models.find(&name, |sources| Self::digest_of(sources, ranges, host));
            key = Some((name, contents.is_some()));
            checking = known.is_some() && self.scratch.models.tally.check();
            if let Some(model) = known.as_ref().filter(|_| !checking) {
                use mesh::Verdict::{Inside, Outside, Unsure};
                let bounds = match &model.weights { Some(weights) => model.bounds.skinned(&ge.matrices.bones, weights), None => Some(model.bounds) };
                let whole = match bounds.map_or(Unsure, |bounds| view.verdict(&bounds)) {
                    Outside => Some(None),
                    Unsure => match self.scratch.models.split(model.serial) {
                        Some(split) if held(self.user, model.serial) != 0 => {
                            self.draw_split(model, &split, count, &view, ge, mem)?;
                            Some(None)
                        }
                        _ => None,
                    },
                    Inside(at) if held(self.user, model.serial) != 0 => Some(Some(Whole { vertices: &[], triangles: &[], at, model: Some(model), run: None })),
                    _ => None,
                };
                if let Some(whole) = whole {
                    if let Some(whole) = whole { self.draw_whole(&whole, ge, mem)?; }
                    return self.carry(count, ge, mem)
                }
                let gone = &mut self.scratch.models.misses.gone;
                *gone = gone.wrapping_add(1);
            }
        }
        self.read_pieces((0, 0), (count, 0), &view, key, checking, known, ge, mem)?;
        self.carry(count, ge, mem)
    }
    /// A digest of the vertices of PRIMs in video memory, and of how they share
    /// them. Many games copy one model after another to the same place there
    /// and draw it, so the place says nothing.
    fn contents(&mut self, count: usize, ge: &GeState) -> Result<Option<kept::Digest>, i32> {
        let pieces = &self.scratch.pieces[..count];
        let (stride, first) = (ge.vertex_layout().size, physical(pieces[0].vertices));
        if index_bytes(ge.vertex_format()) != 0 || pieces.iter().any(|piece| !(0x0400_0000..0x0480_0000).contains(&physical(piece.vertices))) { return Ok(None) }
        let _in = section(Section::Gather);
        let (mut sums, mut at, mut end) = (kept::EMPTY, first, first);
        let mut bytes = |at: u32, end: u32, sums: kept::Digest| -> Result<Option<kept::Digest>, i32> {
            let bytes = end - at;
            self.vram.clean(&self.host, at, bytes)?;
            // Where it is still to be copied from, another thread may have
            // been through it.
            let from = later::source(self.guest, at, bytes);
            Ok(self.textures.ranges.digest(from.unwrap_or(at), bytes, None, || (self.read)(self.guest, at, bytes)).map(|one| kept::joined(sums, one)))
        };
        for some in pieces.chunks(16) {
            let mut how = [0; 32];
            for (how, piece) in how.as_chunks_mut::<2>().0.iter_mut().zip(some) {
                let from = physical(piece.vertices);
                *how = [piece.prim << 16 | piece.count, from.wrapping_sub(first)];
                if from != end {
                    let Some(more) = bytes(at, end, sums)? else { return Ok(None) };
                    (sums, at) = (more, from);
                }
                end = from + piece.count*stride;
            }
            sums = kept::digest_words(sums, &how[..2*some.len()]);
        }
        bytes(at, end, sums)
    }
    /// Whether PRIMs on the screen, their coordinates texels in 16 bits, sample
    /// nothing past the first `held` texels across and down that a buffer has
    /// of it: a texture is often declared larger than the buffer it is.
    fn stays_within(&self, count: usize, ge: &GeState, held: (u32, u32)) -> bool {
        let (f, layout) = (ge.vertex_format(), ge.vertex_layout());
        if !f.is_through() || f.0 & 3 != 2 || index_bytes(f) != 0 || f.morph_count() != 1 { return false }
        let Some(at) = layout.texcoord_offset else { return false };
        let (stride, at) = (layout.size as usize, at as usize);
        let size = ge.used(0xb8);
        // (Clamped or repeated, one that is whole in a direction has it all.)
        let most = |held: u32, size: u32| if held < 1 << (size & 15) { held } else { u32::MAX };
        let held = (most(held.0, size), most(held.1, size >> 8));
        self.scratch.pieces[..count].iter().all(|piece| {
            let p = self.look(physical(piece.vertices), piece.count*layout.size);
            if p.is_null() { return false }
            let vertices = unsafe { slice::from_raw_parts(p, piece.count as usize*stride) };
            let most = vertices.chunks_exact(stride).fold([0; 2], |most: [u16; 2], v| {
                let of = |k: usize| u16::from_le_bytes([v[at + k], v[at + k + 1]]);
                [most[0].max(of(0)), most[1].max(of(2))]
            });
            u32::from(most[0]) <= held.0 && u32::from(most[1]) <= held.1
        })
    }
    /// Reads the PRIMs from one triangle up to another and draws them. `known`
    /// is what they are all together, and `key` its name and whether that says
    /// what their bytes are.
    fn read_pieces(&mut self, start: (usize, u32), end: (usize, u32), view: &mesh::View, key: Option<([u32; 5], bool)>, checking: bool, mut known: Option<models::Model>,
        ge: &mut GeState, mem: &mut impl PspMemory) -> Result<(), i32> {
        let f = ge.vertex_format();
        let (stride, index_size) = (ge.vertex_layout().size, index_bytes(f));
        // Triangles already on the screen that sample a buffer drawn before.
        let sampled = f.is_through() && ge.is_texture_enabled() && frame_texture(ge, self.vram).is_some();
        // (The piece under way, and the triangle of it to go on from.)
        let (mut i, mut from) = start;
        while (i, from) < end {
            let (mut n, all) = (0, (i, from) == (0, 0));
            let mut packing = Packing { indices: 0, triangles: 0, start: 0, end: 0, at: 0, first: 0, noted: 0, sources: models::Sources::NONE };
            while (i, from) < end && n < self.scratch.parts.len() {
                let piece = self.scratch.pieces[i];
                let (part, triangles) = piece.part(from, index_size, stride);
                if n != 0 && packing.full(&part, triangles, index_size, stride) { break }
                self.scratch.parts[n] = self.gather(n, &part, triangles, index_size, stride, &mut packing)?;
                n += 1;
                from += triangles;
                if from >= piece.triangles() { (i, from) = (i + 1, 0); }
            }
            self.close(n, &mut packing, stride)?;
            let around = if f.is_through() {
                if sampled { mesh_through::judge(&mut self.scratch, n, ge)?; }
                None
            } else { self.judge(n, view, ge, stride as usize) };
            // Only one that is read in one go.
            if !(all && (i, from) == end) { known = None; }
            else if let (Some((key, named)), Some((bounds, weights))) = (key.filter(|_| checking || known.is_none()), around) {
                let triangles = if checking || self.scratch.models.stays(&key) { self.triangles(0..n, 0, index_size, |_| true)? } else { &[] };
                let vertices = &self.scratch.packed.room(Packing::ROOM).ok_or(-6)?[..(packing.at*stride) as usize];
                let opaque = mesh::Mesh::opaque_colors(f, ge.vertex_layout(), vertices);
                match &known {
                    Some(model) => if !self.scratch.models.check(model, bounds, weights, vertices, triangles, opaque) { known = None; },
                    None => {
                        let (host, ranges) = (&self.host, &mut self.textures.ranges);
                        self.scratch.models.keep(key, if named { models::Sources::NAMED } else { packing.sources }, |sources| Self::digest_of(sources, ranges, host), bounds, weights, vertices, triangles, 3*packing.triangles, opaque);
                    }
                }
            }
            if let Some(model) = &known { self.split(n, model, &packing, stride as usize, index_size)?; }
            self.emit(n, ge, mem, index_size, known.as_ref(), view)?;
        }
        Ok(())
    }
    /// Has the backend keep a model that is partly outside, and notes where its
    /// sections are for the next time.
    fn split(&mut self, n: usize, model: &models::Model, packing: &Packing, stride: usize, index_size: u32) -> Result<(), i32> {
        let Some(keep) = self.host.buffers.and_then(|b| b.mesh_keep) else { return Ok(()) };
        let parts = &self.scratch.parts[..n];
        // (Those of a model that was judged as one have no boxes of their own.)
        if n < 2 || parts.iter().any(|part| part.vertices == 0 || part.local == mesh::Bounds::EMPTY) { return Ok(()) }
        let vertices = &self.scratch.packed.room(Packing::ROOM).ok_or(-6)?[..packing.at as usize*stride];
        if self.scratch.models.split(model.serial).is_none() {
            let mut split = models::Split::new(model.serial);
            let full = model.corners.div_ceil(models::Split::MOST as u32);
            let (mut piece, mut triangle, mut first) = (0, 0, 0);
            for part in parts {
                let corners = 3*part.triangles;
                split.add(models::Section { bounds: part.local, bones: part.bones, piece: piece as u16, triangle: triangle as u16, first: first as u16, corners: corners as u16 }, full);
                (first, triangle) = (first + corners, triangle + part.triangles);
                if triangle >= self.scratch.pieces[piece].triangles() { (piece, triangle) = (piece + 1, 0); }
            }
            self.scratch.models.keep_split(split);
        }
        let triangles = self.triangles(0..n, 0, index_size, |_| true)?;
        keep(self.user, model.serial, vertices.as_ptr(), vertices.len() as u32, triangles.as_ptr(), triangles.len() as u32);
        Ok(())
    }
    /// Draws a model the backend has by its sections, of which only those that
    /// may be cut are read.
    fn draw_split(&mut self, model: &models::Model, split: &models::Split, count: usize, view: &mesh::View, ge: &mut GeState, mem: &mut impl PspMemory) -> Result<(), i32> {
        use mesh::Verdict::{self, Inside, Outside, Unsure};
        let sections = split.sections();
        let mut verdicts = [Unsure; models::Split::MOST];
        for (verdict, section) in verdicts.iter_mut().zip(sections) {
            let bounds = match model.weights { Some((most, sum)) => section.bounds.skinned(&ge.matrices.bones, &(core::array::from_fn(|i| if section.bones >> i & 1 != 0 { most[i] } else { 0.0 }), sum)), None => Some(section.bounds) };
            if let Some(bounds) = bounds { *verdict = view.verdict(&bounds); }
        }
        let mut from = 0;
        while from < sections.len() {
            let alike = |verdict: &Verdict| core::mem::discriminant(verdict) == core::mem::discriminant(&verdicts[from]);
            let to = from + verdicts[from..sections.len()].iter().take_while(|verdict| alike(verdict)).count();
            let start = &sections[from];
            match verdicts[from] {
                Outside => (),
                Unsure => {
                    let end = sections.get(to).map_or((count, 0), |next| (next.piece.into(), next.triangle.into()));
                    self.read_pieces((start.piece.into(), start.triangle.into()), end, view, None, false, None, ge, mem)?;
                }
                Inside(_) => {
                    let mut at = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                    for verdict in &verdicts[from..to] {
                        if let Inside(one) = verdict { at = [at[0].min(one[0]), at[1].min(one[1]), at[2].max(one[2]), at[3].max(one[3])]; }
                    }
                    let corners = sections[from..to].iter().map(|section| u32::from(section.corners)).sum();
                    self.draw_whole(&Whole { vertices: &[], triangles: &[], at, model: Some(model), run: Some((start.first.into(), corners)) }, ge, mem)?;
                }
            }
            from = to;
        }
        Ok(())
    }
    /// The digest of bytes in plain memory, `None` if some can't be read.
    fn digest_of(sources: &[(u32,u32)], ranges: &mut kept::Ranges, host: &Host) -> Option<kept::Digest> {
        sources.iter().try_fold(kept::EMPTY, |sums, &(at, bytes)| {
            let one = ranges.digest(at, bytes, None, || (host.read)(host.guest, at, bytes))?;
            Some(kept::joined(kept::digest_words(sums, &[at, bytes]), one))
        })
    }
    /// What the next draw carries is this one's last vertex's.
    fn carry(&mut self, count: usize, ge: &mut GeState, mem: &mut impl PspMemory) -> Result<(), i32> {
        let f = ge.vertex_format();
        if f.has_texcoords() || f.has_normals() {
            let piece = self.scratch.pieces[count - 1];
            (ge.vertex_address, ge.index_address) = (piece.vertices, piece.indices);
            let weights = if f.has_weights() { f.weight_count() as usize } else { 0 };
            // (A mesh nobody sees may lie where nothing can be read.)
            if let Ok(last) = fetch(ge, mem, f, piece.count - 1, &[0.0; 8], weights, true) {
                if f.has_texcoords() { self.carried.texcoord = last.texcoord; }
                if let Some(normal) = last.normal { self.carried.normal = normal; }
            }
        }
        Ok(())
    }

    /// Guest memory, or the tile of a curve that is being drawn.
    fn look(&self, address: u32, bytes: u32) -> *const u8 {
        in_tile(&self.tile, address, bytes).unwrap_or_else(|| (self.read)(self.guest, address, bytes))
    }

    /// Reads a part's indices and notes its vertices, which `close` reads with
    /// those of the parts that lie next to them.
    fn gather(&mut self, n: usize, piece: &mesh::Piece, triangles: u32, index_size: u32, stride: u32, packing: &mut Packing) -> Result<mesh::Part, i32> {
        let _in = section(Section::Gather);
        let mut part = mesh::Part { piece: *piece, triangles, ..mesh::Part::NONE };
        let (mut low, mut vertices) = (0, piece.count);
        if packing.full(piece, triangles, index_size, stride) { return Ok(part) }
        if index_size != 0 {
            let bytes = piece.count*index_size;
            self.vram.clean(&self.host, piece.indices, bytes)?;
            let p = self.look(physical(piece.indices), bytes);
            let Some(room) = self.scratch.packed_indices.room(Packing::INDICES as usize) else { return Err(-6) };
            if p.is_null() { return Ok(part) }
            packing.sources.add(physical(piece.indices), bytes);
            part.indices = packing.indices;
            let own = &mut room[packing.indices as usize..][..bytes as usize];
            unsafe { own.as_mut_ptr().copy_from_nonoverlapping(p, bytes as usize); }
            prof::read(Count::Indices, piece.indices, own);
            packing.indices += bytes.next_multiple_of(4);
            let (mut least, mut most) = (u32::MAX, 0);
            for i in 0..piece.count { let at = named(own, index_size, i); (least, most) = (least.min(at), most.max(at)); }
            // Not where most of what lies between them is another draw's.
            if most - least >= 2*piece.count + 64 { return Ok(part) }
            (low, vertices) = (least, most - least + 1);
        }
        if packing.bytes(stride) + vertices*stride > Packing::VERTICES { return Ok(part) }
        let size = vertices*stride;
        let Some(address) = low.checked_mul(stride).and_then(|at| piece.vertices.checked_add(at)) else { return Ok(part) };
        let address = physical(address);
        // (The console has no division: nearly all start where the last ended.)
        let after = if address == packing.end { packing.noted }
            else if address >= packing.start && address < packing.end && (address - packing.start) % stride == 0 { (address - packing.start)/stride }
            else {
                self.close(n, packing, stride)?;
                (packing.start, packing.end, packing.first, packing.noted) = (address, address, n, 0);
                0
            };
        part.first = packing.at + after;
        (part.low, part.vertices) = (low, vertices);
        packing.end = packing.end.max(address + size);
        packing.noted = packing.noted.max(after + vertices);
        packing.triangles += triangles;
        Ok(part)
    }
    /// Copies the vertices noted last, of all parts before `n` that have not
    /// been given any yet.
    fn close(&mut self, n: usize, packing: &mut Packing, stride: u32) -> Result<(), i32> {
        let size = packing.end - packing.start;
        if size == 0 { return Ok(()) }
        let _in = section(Section::Copy);
        self.vram.clean(&self.host, packing.start, size)?;
        let p = self.look(packing.start, size);
        if p.is_null() {
            // Each of them by itself then, the way that says which one it is.
            for part in &mut self.scratch.parts[packing.first..n] { part.vertices = 0; }
            (packing.start, packing.end, packing.noted) = (0, 0, 0);
            return Ok(())
        }
        packing.sources.add(packing.start, size);
        let Some(room) = self.scratch.packed.room(Packing::ROOM) else { return Err(-6) };
        let at = (packing.at*stride) as usize;
        unsafe { room[at..][..size as usize].as_mut_ptr().copy_from_nonoverlapping(p, size as usize); }
        prof::read(Count::Vertices, packing.start, &room[at..][..size as usize]);
        packing.at += packing.noted;
        (packing.start, packing.end, packing.noted) = (0, 0, 0);
        Ok(())
    }

    /// Says of each part whether the backend may draw it, and what is around
    /// all of them: a box, and the weights by which bones move it.
    fn judge(&mut self, n: usize, view: &mesh::View, ge: &GeState, stride: usize) -> Option<(mesh::Bounds, Option<([f32;8],[f32;2])>)> {
        let _in = section(Section::Judge);
        let (f, layout) = (ge.vertex_format(), ge.vertex_layout());
        let packed = self.scratch.packed.room(Packing::ROOM)?;
        let parts = &mut self.scratch.parts[..n];
        let around = |first: u32, n: u32| {
            let at = &packed[first as usize*stride..];
            let n = n as usize;
            let bounds = mesh::Bounds::of(f, at[layout.position_offset as usize..].as_ptr(), stride, n)?;
            Some((bounds, if f.has_weights() { Some(mesh::Bounds::weights(f, at.as_ptr(), stride, n)?) } else { None }))
        };
        let moved = |around: Option<(mesh::Bounds, Option<([f32;8],[f32;2])>)>| match around? {
            (bounds, None) => Some(bounds),
            (bounds, Some(weights)) => bounds.skinned(&ge.matrices.bones, &weights),
        };
        let mut both = None;
        // Mostly all of them are on the screen: then one look is enough.
        if parts.iter().all(|part| part.vertices != 0) {
            let (first, last) = parts.iter().fold((u32::MAX, 0), |(first, last), part| (first.min(part.first), last.max(part.first + part.vertices)));
            both = around(first, last - first);
            if let Some(bounds) = moved(both) {
                let all = view.verdict(&bounds);
                if all != mesh::Verdict::Unsure {
                    for part in parts { part.verdict = all; }
                    return both
                }
            }
        }
        for part in parts.iter_mut().filter(|part| part.vertices != 0) {
            let own = around(part.first, part.vertices);
            match (own, moved(own)) { (Some((local, weights)), Some(moved)) => {
                    (part.local, part.bounds) = (local, moved);
                    part.bones = weights.map_or(0, |(most, _)| most.iter().enumerate().fold(0, |bones, (i, &weight)| bones | u8::from(weight != 0.0) << i));
                }
                _ => part.vertices = 0 }
        }
        // Small ones that lie together are asked for at once.
        let mut from = 0;
        while from < n {
            let (mut to, mut vertices, mut bounds) = (from, 0, mesh::Bounds::EMPTY);
            while to < n && (to == from || vertices + parts[to].vertices <= 40) && parts[to].vertices != 0 {
                vertices += parts[to].vertices;
                bounds = bounds.join(&parts[to].bounds);
                to += 1;
            }
            if to == from { parts[from].verdict = mesh::Verdict::Unsure; from += 1; continue }
            let all = view.verdict(&bounds);
            for part in &mut parts[from..to] {
                part.verdict = if to - from > 1 && all == mesh::Verdict::Unsure { view.verdict(&part.bounds) } else { all };
            }
            from = to;
        }
        both
    }

    /// Names the corners of these parts' triangles, among the vertices packed
    /// from `first` on. They stay until the next ones.
    fn triangles<'a>(&mut self, parts: core::ops::Range<usize>, first: u32, index_size: u32, wanted: impl Fn(&mesh::Part) -> bool) -> Result<&'a [u16], i32> {
        let _in = section(Section::Triangles);
        let Some(room) = self.scratch.triangles.room(6*Packing::TRIANGLES as usize) else { return Err(-6) };
        let triangles = unsafe { slice::from_raw_parts_mut(room.as_mut_ptr().cast::<u16>(), 3*Packing::TRIANGLES as usize) };
        let indices: &[u8] = if index_size == 0 { &[] } else { self.scratch.packed_indices.room(Packing::INDICES as usize).ok_or(-6)? };
        let mut so_far = 0;
        for part in self.scratch.parts[parts].iter().filter(|part| wanted(part)) {
            let base = part.first - first;
            let out = &mut triangles[so_far..][..3*part.triangles as usize];
            if index_size == 0 {
                for (i, out) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    *out = mesh::Piece::corners(part.piece.prim, i as u32).map(|k| (base + k) as u16);
                }
            } else {
                let own = &indices[part.indices as usize..];
                for (i, out) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    *out = mesh::Piece::corners(part.piece.prim, i as u32).map(|k| (base + named(own, index_size, k) - part.low) as u16);
                }
            }
            so_far += out.len();
        }
        Ok(&triangles[..so_far])
    }

    /// Draws a packed triangle list the way every other draw goes, preserving
    /// carried vertex state for later draws in the same `emit`.
    fn draw_triangles(&mut self, triangles: &[u16], ge: &mut GeState, mem: &mut impl PspMemory) -> Result<(), i32> {
        let vertices = self.scratch.packed.room(Packing::ROOM).ok_or(-6)?;
        let words = |bytes: *const u8, n: usize| unsafe { slice::from_raw_parts(bytes.cast::<u32>(), n) };
        let mut view = patch::CurveMemory { inner: mem, vertices: words(vertices.as_ptr(), vertices.len()/4),
            indices: words(triangles.as_ptr().cast(), triangles.len().div_ceil(2)) };
        let f = ge.vertex_format().0;
        let carried = *self.carried;
        ge.set_register(Command(u32::from(op::VERTEX_TYPE) << 24 | f & !0x1800 | 0x1000));
        (ge.vertex_address, ge.index_address) = (patch::VERTEX_BASE, patch::INDEX_BASE);
        let before = core::mem::replace(&mut self.tile, [(vertices.as_ptr(), vertices.len()), (triangles.as_ptr().cast(), 2*triangles.len())]);
        let drawn = self.draw(3 << 16 | triangles.len() as u32, ge, &mut view, None);
        self.tile = before;
        ge.set_register(Command(u32::from(op::VERTEX_TYPE) << 24 | f));
        *self.carried = carried;
        drawn.map(|_| ())
    }

    /// Draws parts the backend can't draw as one list of triangles, the way
    /// every other draw goes.
    fn draw_joined(&mut self, parts: core::ops::Range<usize>, ge: &mut GeState, mem: &mut impl PspMemory, index_size: u32) -> Result<(), i32> {
        let triangles = self.triangles(parts, 0, index_size, |_| true)?;
        self.draw_triangles(triangles, ge, mem)
    }

    /// Splits transformed `Unsure` parts per triangle in exact
    /// order: frustum-culled triangles are dropped, safe triangles go to the
    /// GPU via `draw_whole`, and only remaining unsafe triangles stay on CPU.
    fn emit_unsure(&mut self, parts: core::ops::Range<usize>, ge: &mut GeState, mem: &mut impl PspMemory, index_size: u32, view: &mesh::View) -> Result<(), i32> {
        use mesh::CornerState;
        use prof::Fallback;
        let f = ge.vertex_format();
        let layout = ge.vertex_layout();
        let (stride, pos_off) = (layout.size as usize, layout.position_offset as usize);
        let scissor = view.scissor();
        let tall = view.tall();
        let packed = self.scratch.packed.room(Packing::ROOM).ok_or(-6)?;
        let indices: &[u8] = if index_size == 0 { &[] } else { self.scratch.packed_indices.room(Packing::INDICES as usize).ok_or(-6)? };
        let tri_room = self.scratch.triangles.room(6 * Packing::TRIANGLES as usize).ok_or(-6)?;
        let tri_buf = unsafe { slice::from_raw_parts_mut(tri_room.as_mut_ptr().cast::<u16>(), 3 * Packing::TRIANGLES as usize) };
        let skin = f.has_weights().then(|| mesh::Skin::of(f, &ge.matrices.bones, pos_off));
        let mut corners = [CornerState::NONE; 256];
        let mut tri_len = 0usize;
        let mut is_gpu = false;
        let (mut gpu_first, mut gpu_last) = (u32::MAX, 0u32);
        let mut gpu_at = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        let mut cpu_reason: Option<Fallback> = None;

        macro_rules! flush_run {
            (reset) => {
                if tri_len > 0 {
                    flush_run!();
                    gpu_first = u32::MAX;
                    gpu_last = 0;
                    gpu_at = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                    cpu_reason = None;
                    tri_len = 0;
                }
            };
            () => {
                if tri_len > 0 {
                    if is_gpu {
                        for k in &mut tri_buf[..tri_len] { *k -= gpu_first as u16; }
                        let vertices = &packed[gpu_first as usize * stride .. gpu_last as usize * stride];
                        self.draw_whole(&Whole { vertices, triangles: &tri_buf[..tri_len], at: gpu_at, model: None, run: None }, ge, mem)?;
                    } else {
                        let _why = prof::fallback(|| cpu_reason.unwrap_or(Fallback::Unclassified));
                        self.draw_triangles(&tri_buf[..tri_len], ge, mem)?;
                    }
                }
            };
        }

        for pi in parts {
            let part = self.scratch.parts[pi];
            if part.vertices as usize > corners.len() {
                flush_run!(reset);
                let _why = prof::fallback(|| view.checked(&part.bounds).err().unwrap_or(Fallback::Unclassified));
                self.draw_piece(&part.piece, ge, mem)?;
                continue;
            }
            let all_safe = {
                let _judge = section(Section::Judge);
                let (all_past, all_safe) = view.classify_vertices(
                    f,
                    unsafe { packed.as_ptr().add(part.first as usize * stride + pos_off) },
                    stride,
                    part.vertices as usize,
                    skin.as_ref(),
                    &mut corners,
                );
                if all_past != 0 { continue; }
                if all_safe {
                    let mut p_at = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                    for c in &corners[..part.vertices as usize] {
                        p_at = [p_at[0].min(c.box_xy[0]), p_at[1].min(c.box_xy[1]), p_at[2].max(c.box_xy[2]), p_at[3].max(c.box_xy[3])];
                    }
                    if p_at[0] >= scissor[2] || p_at[1] >= scissor[3] || p_at[2] <= scissor[0] || p_at[3] <= scissor[1] {
                        continue;
                    }
                }
                all_safe
            };
            let own = if index_size == 0 { &[] } else { &indices[part.indices as usize..] };
            for ti in 0..part.triangles {
                let c = mesh::Piece::corners(part.piece.prim, ti);
                let local = if index_size == 0 { c } else { c.map(|k| named(own, index_size, k) - part.low) };
                let [c0, c1, c2] = local.map(|li| corners[li as usize]);
                if (c0.flags & c1.flags & c2.flags & 0x3f) != 0
                    || ((c0.flags | c1.flags | c2.flags) & CornerState::W_NONPOS) != 0 {
                    continue;
                }
                let tri_safe = all_safe || (c0.flags & c1.flags & c2.flags & CornerState::SAFE) != 0;
                if tri_safe {
                    let t_at = [
                        c0.box_xy[0].min(c1.box_xy[0]).min(c2.box_xy[0]),
                        c0.box_xy[1].min(c1.box_xy[1]).min(c2.box_xy[1]),
                        c0.box_xy[2].max(c1.box_xy[2]).max(c2.box_xy[2]),
                        c0.box_xy[3].max(c1.box_xy[3]).max(c2.box_xy[3]),
                    ];
                    if t_at[0] >= scissor[2] || t_at[1] >= scissor[3] || t_at[2] <= scissor[0] || t_at[3] <= scissor[1] {
                        continue;
                    }
                    if t_at[3] - t_at[1] < tall {
                        if tri_len > 0 && !is_gpu { flush_run!(reset); }
                        is_gpu = true;
                        for li in local {
                            let v = part.first + li;
                            gpu_first = gpu_first.min(v);
                            gpu_last = gpu_last.max(v + 1);
                            tri_buf[tri_len] = v as u16;
                            tri_len += 1;
                        }
                        gpu_at = [gpu_at[0].min(t_at[0]), gpu_at[1].min(t_at[1]), gpu_at[2].max(t_at[2]), gpu_at[3].max(t_at[3])];
                        continue;
                    }
                }
                let r = if tri_safe {
                    Fallback::Tall
                } else if c0.flags & CornerState::SAFE == 0 {
                    c0.reason
                } else if c1.flags & CornerState::SAFE == 0 {
                    c1.reason
                } else {
                    c2.reason
                };
                if tri_len > 0 && is_gpu { flush_run!(reset); }
                is_gpu = false;
                cpu_reason = match cpu_reason {
                    None => Some(r),
                    Some(prev) if prev != r => Some(Fallback::Mixed),
                    same => same,
                };
                for li in local {
                    tri_buf[tri_len] = (part.first + li) as u16;
                    tri_len += 1;
                }
            }
        }
        flush_run!();
        Ok(())
    }

    /// Draws the parts in their order, those the backend may draw together.
    /// `model` is what they are together.
    fn emit(&mut self, n: usize, ge: &mut GeState, mem: &mut impl PspMemory, index_size: u32, model: Option<&models::Model>, view: &mesh::View) -> Result<(), i32> {
        use mesh::Verdict::{Inside, Outside, Unsure};
        let stride = ge.vertex_layout().size as usize;
        let mut from = 0;
        while from < n {
            let part = self.scratch.parts[from];
            match part.verdict {
                Outside => { from += 1; continue }
                Unsure => {
                    let run = self.scratch.parts[from..n].iter().take_while(|part| part.verdict == Unsure && part.vertices != 0).count();
                    if run > 0 && !ge.vertex_format().is_through() {
                        self.emit_unsure(from..from + run, ge, mem, index_size, view)?;
                        from += run;
                        continue
                    }
                    let _why = prof::fallback(|| {
                        use prof::Fallback;
                        let why = |p: &mesh::Part| if p.vertices == 0 { Fallback::Unpacked }
                            else { view.checked(&p.bounds).err().unwrap_or(Fallback::Unclassified) };
                        let reason = why(&part);
                        if self.scratch.parts[from+1..from+run.max(1)].iter().any(|p| why(p) != reason) { Fallback::Mixed } else { reason }
                    });
                    if run > 1 { self.draw_joined(from..from + run, ge, mem, index_size)?; } else { self.draw_piece(&part.piece, ge, mem)?; }
                    from += run.max(1);
                    continue
                }
                Inside(_) => (),
            }
            let rest = &self.scratch.parts[from..n];
            let run = rest.iter().take_while(|part| part.verdict != Unsure).count();
            let drawn = || rest[..run].iter().filter_map(|part| if let Inside(at) = part.verdict { Some((part, at)) } else { None });
            let (mut first, mut last, mut at) = (u32::MAX, 0, [f32::MAX, f32::MAX, f32::MIN, f32::MIN]);
            for (part, place) in drawn() {
                (first, last) = (first.min(part.first), last.max(part.first + part.vertices));
                at = [at[0].min(place[0]), at[1].min(place[1]), at[2].max(place[2]), at[3].max(place[3])];
            }
            let triangles = self.triangles(from..from + run, first, index_size, |part| matches!(part.verdict, Inside(_)))?;
            let vertices = &self.scratch.packed.room(Packing::ROOM).ok_or(-6)?[first as usize*stride..last as usize*stride];
            // (A part of them, or one with more between them, is another.)
            let model = model.filter(|model| (model.size as usize, model.corners as usize) == (vertices.len(), triangles.len()));
            self.draw_whole(&Whole { vertices, triangles, at, model, run: None }, ge, mem)?;
            from += run;
        }
        Ok(())
    }

    fn draw_whole(&mut self, whole: &Whole, ge: &GeState, mem: &mut impl PspMemory) -> Result<(), i32> {
        if ge.vertex_format().is_through() || !self.draw_prepared(ge, whole)? { self.draw_rows(3, ge, mem, None, 0, Some(whole))?; }
        Ok(())
    }

    /// Draws a mesh whose state is one prepared before (prepared.rs); false if
    /// it is not, or no longer good.
    fn draw_prepared(&mut self, ge: &GeState, whole: &Whole) -> Result<bool, i32> {
        let _in = section(Section::State);
        (self.scratch.state, self.scratch.prepared.checking) = (None, false);
        if !self.stores || !self.scratch.prepared.tally.trusted() || self.within.is_some() || ge.is_clear_mode() { return Ok(false) }
        let f = ge.vertex_format();
        let textured = ge.is_texture_enabled();
        // One of the list's own buffers is looked at each time.
        if textured && frame_texture(ge, self.vram).is_some() { return Ok(false) }
        let texgen = if textured { ge.used(0xc0) & 3 } else { 0 };
        let lit = ge.used(0x17) != 0 || texgen == 2;
        if lit { self.derived.light(ge, f.has_color(), texgen == 2); }
        let derived = &*self.derived;
        let lights = if lit { derived.lights.as_ref() } else { None };
        let palette = if textured { self.textures.palette_digest(ge) } else { kept::EMPTY };
        let others = u32::from(texgen == 1 && projective_texgen(ge)) | u32::from(lights.is_some_and(|l| l.separate_specular)) << 1;
        let key = prepared::Key::new(ge, palette, others);
        self.scratch.state = Some(key);
        let store = &mut self.scratch.prepared;
        store.tally.asked = store.tally.asked.wrapping_add(1);
        let Some(at) = store.find(&key, ge) else { return Ok(false) };
        let check = store.tally.check();
        let one = store.at(at);
        let into = self.vram.target(&self.host, &one.want, one.deep)?;
        let behind = self.vram.surface(into);
        if (one.raster.target.depth, one.raster.target.depth_stride) != (behind.depth, behind.depth_stride) { return Ok(false) }
        let [left, top, right, bottom] = one.raster.scissor;
        let [x0, y0, x1, y1] = whole.at;
        let past = |v: f32| (ge_math::floor(v) as i32).saturating_add(1);
        let reach = [(x0 as i32).max(left as i32), (y0 as i32).max(top as i32), past(x1).min(right as i32 + 1), past(y1).min(bottom as i32 + 1)];
        let seen = reach[0] < reach[2] && reach[1] < reach[3];
        if seen {
            self.stage.set(4);
            let _in = section(Section::Texture);
            if let Some(i) = one.texture { if !self.textures.again(i, one.raster.texture_serial, self.vram, &self.host) { return Ok(false) } }
            // Only now is it sure that this one would be drawn: a texture may
            // have been decoded anew since, under another number.
            if check { self.scratch.prepared.checking = true; return Ok(false) }
        }
        self.scratch.state = None;
        self.textures.primitive = self.textures.primitive.wrapping_add(1).max(1);
        prof::count(Count::Meshes, 1);
        prof::count(Count::MeshTriangles, whole.triangles.len() as u32/3);
        prof::count(Count::Prepared, 1);
        prof::registers(ge);
        if !seen { return Ok(true) }
        let describing = section(Section::Describe);
        let mut mesh = one.fixed.describe(ge, f, derived, [0.0; 2], lights, self.carried.for_mesh(self.generated_normals),
            whole.vertices, &mut self.scratch.uniforms);
        whole.name(&mut mesh);
        drop(describing);
        let raster = &mut one.raster;
        (raster.mesh, raster.primitive) = (&mesh, self.textures.primitive);
        if one.texture.is_some() {
            raster.texture = self.textures.colors.as_ptr().cast();
            raster.palette = if self.textures.indexed { self.textures.colors.as_ptr() } else { core::ptr::null() };
        }
        if let Some((mixes, texels, own)) = &one.mixes { mixes.settle(raster, *texels && (*own || mesh.opaque(|| whole.opaque_colors(ge)))); }
        let reach = reach.map(|v| v as u32);
        let claiming = section(Section::Memory);
        self.vram.claim(&self.host, into, reach, true)?;
        let tests = raster.depth_test != 0 && raster.depth_func != 0;
        let writes = raster.depth_write != 0 && tests;
        if tests && raster.depth_func != 1 || writes { self.vram.claim_depth(&self.host, &raster.target, reach, writes, false)?; }
        drop(claiming);
        self.stage.set(5);
        let corners = mesh::corners(whole.at);
        let (order, named) = whole.corners();
        let code = { let _in = section(Section::Backend); prof::count(Count::Backend, 1); (self.draw)(self.user, corners.as_ptr(), corners.len() as u32, order, named, raster) };
        raster.lent_no_more();
        if code != 0 { return Err(if code < 0 { code } else { -5 }) }
        Ok(true)
    }

    /// The buffer a draw without depth goes into, if it starts inside another
    /// one's rows (vram.rs).
    fn window(&self, ge: &GeState) -> Option<(Surface,u32,u32)> {
        if if ge.is_clear_mode() { ge.clear_writes_depth() } else { ge.used(0x23) != 0 } { return None }
        let want = Surface { address: ge.framebuffer_address() & !15, stride: ge.framebuffer_stride(), format: ge.framebuffer_pixel_format(), ..Surface::default() };
        self.vram.window(&want, u32::from(ge.scissor().3).min(ge.used(0x16) >> 10))
    }

    /// What a draw puts past the end of the buffer's rows lands on the rows
    /// below: the GE only works out an address. The region of one narrower
    /// than the screen is often left as wide as the screen.
    fn draw(&mut self, data: u32, ge: &GeState, mem: &mut impl PspMemory, given: Option<&[Vertex]>) -> Result<i32, i32> {
        let stride = ge.framebuffer_stride();
        let right = u32::from(ge.scissor().2).min(ge.used(0x16) & 1023);
        self.within = self.window(ge);
        let right = right + self.within.map_or(0, |(_,column,_)| column);
        // Clearing covers every row it reaches from one end to the other.
        let spills = right >= stride && (!ge.is_clear_mode() || self.within.is_some());
        self.reach = if spills { 0.0 } else { f32::MAX };
        let drawn = self.draw_rows(data, ge, mem, given, 0, None)?;
        // The depth it is tested with does not wrap where the depth buffer's
        // rows are longer, and a backend's depth is only that of the pixels
        // it has: a test that may fail leaves those pixels out.
        if spills && (ge.depth_buffer().1 == stride || ge.used(0x23) == 0 || ge.used(0xde) == 1) {
            for over in 1..=right/stride.max(1) {
                if self.reach + self.within.map_or(0, |(_,column,_)| column) as f32 <= (over*stride) as f32 { break }
                self.draw_rows(data, ge, mem, given, over, None)?;
            }
        }
        Ok(drawn)
    }

    /// Draws a primitive, moved `over` whole rows of the buffer to the left
    /// and as many pixels down. `whole` is a mesh for the backend's GPU, of
    /// which `data` then only says that it is one of triangles.
    fn draw_rows(&mut self, data: u32, ge: &GeState, mem: &mut impl PspMemory, given: Option<&[Vertex]>, over: u32, whole: Option<&Whole>) -> Result<i32, i32> {
        let _in = section(Section::State);
        if let Some(whole) = whole { prof::count(Count::Meshes, 1); prof::count(Count::MeshTriangles, whole.triangles.len() as u32/3); prof::registers(ge); }
            else { prof::count(Count::CpuDraws, 1); prof::count(Count::CpuVertices, data & 65535); }
        let stage=&self.stage;
        stage.set(1);
        let count = data & 65535;
        if count == 0 { return Ok(0); }
        // The GE reads three bits of the primitive field and ignores the
        // rest; the eighth value keeps the kind the list drew last, points
        // if it has drawn none (ppsspp-ref GPUCommon.cpp Execute_Prim,
        // DrawEngineCommon.cpp SubmitPrim).
        let prim = match (data >> 16) & 7 { _ if whole.is_some() => 3, 7 => self.kept.previous_prim, p => { self.kept.previous_prim = p; p } };
        let step = match prim { 0|2|4|5 => 1, 3 => 3, _ => 2 };
        let groups = if matches!(prim,4|5) { count.saturating_sub(2) } else { count/step };
        let f = ge.vertex_format();
        // Vertices the list gave as registers are screen coordinates with
        // their own colour: the vertex format does not describe them.
        let through = f.is_through() || given.is_some();
        // Every draw buffer format is drawn: the narrow ones keep their own
        // precision in the native-color shader.
        // Vertices with no position draw nothing: the GE ignores them
        // (ppsspp-ref VertexDecoderCommon.cpp, "vertices without position
        // found (and ignored)").
        if f.0 & 0x180 == 0 { return Ok(0) }
        if !check(Command((u32::from(op::VERTEX_TYPE) << 24) | f.0)) { return Err(-21) }
        // The buffer this draw draws into. Its region says how much of it is
        // drawn in; the GE's own buffers are at most a thousand pixels
        // across, and a backend has to hold every one a list draws into.
        let region = ge.used(0x16);
        // The GE ignores the low four bits of a buffer's address (PPSSPP
        // GPUState.h getFrameBufRawAddress, getDepthBufRawAddress).
        let target = Surface { address: ge.framebuffer_address() & !15, stride: ge.framebuffer_stride(),
            format: ge.framebuffer_pixel_format(),
            width: ge.framebuffer_stride().min((region & 1023) + 1),
            height: (region >> 10) + 1, depth: ge.depth_buffer().0 & !15, depth_stride: ge.depth_buffer().1 };
        if target.stride == 0 { return Err(-45) }
        // Rows past the end of video memory are not followed around to its start.
        let mut target = target;
        let pitch = target.stride*if target.format==3 {4} else {2};
        target.height = target.height.min((vram::VRAM-(target.address&(vram::VRAM-1)))/pitch).max(1);
        let (left, top, right, bottom) = ge.scissor();
        let right = right.min(region as u16 & 1023);
        let (column, row) = self.within.map_or((0, 0), |(all, column, row)| { target = Surface { width: all.stride, ..all }; (column, row) });
        let (left, top, right, bottom) = (left+column as u16, top+row as u16, right+column as u16, bottom+row as u16);
        let spills = u32::from(right) >= target.stride;
        let (over_x, over_y) = (over*target.stride, over);
        let (left, right) = (u32::from(left).saturating_sub(over_x) as u16, u32::from(right).saturating_sub(over_x) as u16);
        let (top, bottom) = (top+over_y as u16, bottom+over_y as u16);
        // A list may leave the region at its largest and cut with the
        // scissor alone. No pixel is drawn past that, and 1024 rows at twice
        // the size are more than a backend has room for. Down to a screen's
        // rows the region decides, so that a moving scissor keeps the buffer.
        if self.within.is_none() { target.height = target.height.min((u32::from(bottom)+1).max(272)); }
        // A backend holds no pixels past the buffer's own edge.
        let (right, bottom) = (right.min(target.width as u16 - 1), bottom.min(target.height as u16 - 1));
        let hidden = left > right || top > bottom;
        if hidden && (whole.is_some() || !(f.has_texcoords() || f.has_normals())) { return Ok(0); }
        // Pixels past the end of a row have the depth of the same rows only in
        // a depth buffer with rows of the same length.
        let depth_wraps = over == 0 || target.depth_stride == target.stride;
        let clear = ge.is_clear_mode();
        // The GE compares and keeps whole depths, rounded down from a plane of
        // its own: only that program's depth is the GE's on a slope. Without
        // the test it does not write depth either.
        let deep = ge.used(0x23)!=0 && depth_wraps;
        let uses_depth = if clear { ge.clear_writes_depth() } else { deep };
        let shift = [over_x as f32 - column as f32, (over_y + row) as f32];
        let textured = !clear && ge.is_texture_enabled();
        let morph_weights = morph_weights(ge, f);
        // An equation past the last leaves the source as it is.
        let blend = !clear && ge.is_blend_enabled() && ge.used(0xdf)>>8 < 6;
        let alpha_test = !clear && ge.used(0x22)!=0;
        let tests = !clear && ((!textured && alpha_test) || ge.used(0x27)!=0);
        use nativeres_core::blend::{stencil,stencil_uniforms,Stencil};
        let stencil_ops=ge.used(0xdd);
        let alpha_mask=ge.used(0xe9);
        // The native-color shader reads and modifies alpha on a fragment it
        // keeps; a fragment the depth test rejects never reaches it, so the
        // depth-fail operation goes to the backend as its own pass.
        let shader_stencil=if !clear && ge.used(0x24)!=0 && alpha_mask!=255 {
            let test=ge.used(0xdc);
            let function=test&7;
            let depth_can_fail=ge.used(0x23)!=0 && ge.used(0xde)!=1;
            let pass=stencil_ops>>16;
            let fail=if function==1 {0} else {stencil_ops&255};
            let zfail=if depth_can_fail {stencil_ops>>8&255} else {0};
            (fail!=0 || zfail!=0 || pass>=3 || pass!=0 && alpha_mask!=0)
                .then_some((function,(test>>8) as u8,(test>>16) as u8,pass,fail,zfail))
        } else {None};
        let state = if let Some((function,reference,mask,..))=shader_stencil {
            Some(nativeres_core::blend::StencilState::new((function!=1).then_some((function,reference&mask,mask)),None))
        } else { match stencil(ge) {
            Stencil::Approximated => return Err(-23),
            Stencil::Exact(s) => Some(nativeres_core::blend::StencilState::new(
                s.test().map(|(op,r,m)| (op,r&m,m)),s.write())), Stencil::Off => None,
        }};
        let mask = if clear && !ge.clear_writes_color() { 0xffffff } else { ge.used(0xe8) };
        let partial_clear=clear && ge.clear_writes_stencil() && alpha_mask!=0 && alpha_mask!=255;
        let write_alpha = ge.clear_writes_stencil() && clear || state.and_then(|s| s.write()).is_some() || shader_stencil.is_some();
        let read = blend || state.is_some() || write_alpha || !matches!(mask,0|0xffffff) || textured && alpha_test;
        let fog=!clear && !through && ge.used(0x1f)!=0;
        let shader=fog || textured;
        let blend_mode=ge.used(0xdf);
        let general_blend=blend && (blend_mode>>8==5 ||
            [(blend_mode&15,ge.used(0xe0)),(blend_mode>>4&15,ge.used(0xe1))].into_iter().any(|(factor,fixed)|
                (6..=9).contains(&factor) || factor==10 && !matches!(fixed,0|0xffffff)));
        let bit_mask=mask.to_le_bytes()[..3].iter().any(|&v| v!=0 && v!=255);
        // A draw buffer narrower than 8888 keeps only part of each channel,
        // which the native-color shader reproduces; nothing else can.
        let frame_format = ge.used(0xd2) & 3;
        // An alpha or colour test goes through the native-color shader,
        // which applies it to each fragment's own colour: dropping whole
        // primitives instead only matches the GE when every corner has the
        // same colour.
        // Texture coordinate generation: the GE forms the coordinates from
        // the vertex rather than reading them. Mode 1 puts a source vector
        // through the texture matrix, mode 2 takes one coordinate from each
        // of two lights (ppsspp-ref TransformUnit.cpp GETexGen and
        // Lighting::GenerateLightST). Only a transformed draw generates.
        let texgen = if !through && textured { ge.used(0xc0)&3 } else { 0 };
        // A projective texgen divides the generated coordinates by their
        // third component, which the GE does per pixel.
        let projective = texgen==1 && projective_texgen(ge);
        let generic = ge.used(0x20)!=0 || ge.used(0x28)!=0 || shader_stencil.is_some() || partial_clear ||
            general_blend || bit_mask || textured || frame_format != 3 || tests || fog && read || projective;
        let mut alpha=[-0.5,255.5,1.0,255.0];
        if alpha_test {
            let reg=ge.used(0xdb);
            let mask=(reg>>16) as u8;
            let op=[0,1,2,3,6,7,4,5][(reg&7) as usize];
            let test=nativeres_core::blend::StencilState::new(Some((op,(reg>>8) as u8 & mask,mask)),None);
            alpha=stencil_uniforms(Some(test))[0];
        }
        let channel = |shift: u32| if (mask >> shift) & 255 == 0 { 1.0 } else { 0.0 };
        if !through {
            self.derived.transform(ge);
            if ge.used(0x17)!=0 || texgen==2 { self.derived.light(ge, f.has_color(), texgen==2); }
        }
        let derived = &*self.derived;
        let lighting = if !through && (ge.used(0x17)!=0 || texgen==2) { derived.lights.as_ref() } else { None };
        let transformed = !through;
        // A second colour of LIGHTMODE 1, which the native-color shader adds
        // once the texture has been applied. A clear has none.
        let second = !clear && ge.used(0x17)!=0 && lighting.is_some_and(|l| l.separate_specular);
        // A backend's own scissor works by tiles of 32 pixels, and only the
        // native-color shader cuts a triangle at any other edge. Everything
        // else is cut before it is submitted.
        let off_tile = |edge: u32, end: u32| edge < end && edge%32 != 0;
        let cut = (3..=5).contains(&prim) && (left%32 != 0 || top%32 != 0 ||
            off_tile(u32::from(right)+1, target.width) || off_tile(u32::from(bottom)+1, target.height));
        let minz = ge.used(0xd6).min(65535);
        let maxz = ge.used(0xd7).min(65535);
        let depth_range = !through && (minz > 0 || maxz < 65535);
        // The quick programs shade every pixel's own colour and fog too, and
        // clear without a look at what is there.
        let quick = self.quick;
        // Bones, lights, fog and texture coordinates are worked out in the
        // console's own floats, or the GE's way for numbers that are none.
        // Not where a vertex is: games put surfaces exactly on the planes of
        // the view and on one another, and a hair beside it they are gone.
        let floats = self.quick;
        let generic = generic || second || cut || quick || (3..=5).contains(&prim) && ((!clear && deep) || depth_range);
        let weight_count = if f.has_weights() { f.weight_count() as usize } else { 0 };
        let matrix = if transformed {
            Some((&derived.combined, &derived.unpacked))
        } else { None };
        let vp_scale = [0u8, 1, 2].map(|a| nativeres_core::ge_state::float24(ge.used(0x42 + a)));
        let vp_center = [0u8, 1, 2].map(|a| nativeres_core::ge_state::float24(ge.used(0x45 + a)));
        let vp_off = [ge.used(0x4c) as f32 + shift[0]*16.0, ge.used(0x4d) as f32 - shift[1]*16.0];
        let vp_lanes = gesimd::Viewport::of(vp_scale, vp_center);
        // What is cut and what is left out goes by the GE's arithmetic in the
        // quick mode as well; what is left whole is put where the GPU puts it.
        let place = gesimd::Place::of(&derived.combined, vp_scale, vp_center, vp_off);
        let depth_clip_off = ge.used(0x1c) == 0;
        let uv_scale = [0u8, 1].map(|a| nativeres_core::ge_state::float24(ge.used(0x48 + a)));
        let uv_off = [0u8, 1].map(|a| nativeres_core::ge_state::float24(ge.used(0x4a + a)));
        let uv_identity = uv_scale[0] == 1.0 && uv_scale[1] == 1.0 && uv_off[0] == 0.0 && uv_off[1] == 0.0;
        let lit_enabled = ge.used(0x17) != 0;
        let clip_enabled = ge.used(0x1c) != 0;
        let cull_enabled = !clear && ge.used(0x1d) != 0;
        let cull_ccw = ge.used(0x9b) != 0;
        let shade_smooth = ge.used(0x50) != 0;
        let mat_color = ge.material_color();
        let fog_end = if fog { nativeres_core::ge_state::float24(ge.used(0xcd)) } else { 0.0 };
        let fog_slope = if fog { nativeres_core::ge_state::float24(ge.used(0xce)) } else { 0.0 };
        let texgen_src = (ge.used(0xc0) >> 8) & 3;
        // The texture matrix's rows, which add up in the GE's 24-bit
        // arithmetic like any other's (PPSSPP TransformUnit.cpp GETexGen).
        let texgen_rows = (texgen == 1).then(|| {
            let m = &ge.matrices.texgen;
            let rows: [f32;16] = core::array::from_fn(|i| if i%4 == 3 { 0.0 } else { m[i/4*3 + i%4] });
            (rows, gesimd::Matrix::of(&rows))
        });
        let texgen_which = ge.used(0xc1);
        let tex_filter_mip = (ge.used(0xc6) & 2 != 0) as u32 as f32;
        let tex_wrap_reg = ge.used(0xc7);
        let dither_enabled = ge.used(0x20) != 0;
        let screen_r = |c: &ClipVertex| -> (Vertex, f32) {
            let w24 = ge_math::truncate24(c.w);
            if !w24.is_finite() || w24.abs() < f32::MIN_POSITIVE || ((w24.to_bits() >> 23) & 0xff) >= 253 {
                return (Vertex { z: -1.0, ..Vertex::default() }, 0.0);
            }
            let r = recip_fast(w24);
            let component = |coord: f32, axis: usize| {
                if !coord.is_finite() { return None; }
                let ndc = product_to_f24_fast(ge_math::truncate24(coord), r);
                let v = ge_math::add(product_to_f24_fast(ndc, vp_scale[axis]), vp_center[axis]);
                v.is_finite().then_some(v)
            };
            let lanes = vp_lanes.as_ref().and_then(|viewport| viewport.screen([c.x, c.y, c.z], r));
            let [vx, vy, vz] = if let Some(at) = lanes { at } else {
                let (Some(vx), Some(vy), Some(vz)) = (component(c.x, 0), component(c.y, 1), component(c.z, 2)) else {
                    return (Vertex { z: -1.0, ..Vertex::default() }, 0.0);
                };
                [vx, vy, vz]
            };
            let x = (ge_math::floor(vx * 16.0) - vp_off[0]) / 16.0;
            let y = (ge_math::floor(vy * 16.0) - vp_off[1]) / 16.0;
            let z = if depth_clip_off && !(0.0..65536.0).contains(&vz) { -1.0 } else { vz.clamp(0.0, 65535.0) as u32 as f32 / DEPTHS };
            (Vertex { x, y, z, rgba: c.color, u: c.u, v: c.v, w: c.w, fog: c.fog, q: 1.0, specular: 0 }, r)
        };
        let screen = |c: &ClipVertex| -> Vertex { screen_r(c).0 };
        // The buffer this draw samples, if it samples one the list has drawn
        // into; its size is what the buffer holds rather than what the
        // texture declares, so the coordinates below are normalized by it.
        // Many draws, those of a blur or an overlay, use no depth: a buffer
        // that has only such draws needs no depth buffer behind it.
        let want = target;
        let into = self.vram.target(&self.host, &target, uses_depth)?;
        let behind = self.vram.surface(into);
        (target.depth, target.depth_stride) = (behind.depth, behind.depth_stride);
        // Vertices and indices a list keeps in video memory.
        if given.is_none() && whole.is_none() {
            let size = ge.vertex_layout().size;
            if f.index_format() == IndexFormat::None { self.vram.clean(&self.host, ge.vertex_address, count*size)?; }
            else {
                self.vram.clean(&self.host, ge.index_address, count*4)?;
                // Only the vertices it names: cleaning more would write
                // back every buffer the list is drawing into, each time.
                if ge.vertex_address & 0x3f80_0000 == 0x0400_0000 {
                    let mut last = 0;
                    for i in 0..count {
                        last = last.max(match f.index_format() {
                            IndexFormat::U8 => u32::from(PspMemory::read_u8(mem, ge.index_address + i).ok_or(-3)?),
                            IndexFormat::U16 => u32::from(PspMemory::read_u16(mem, ge.index_address + 2*i).ok_or(-3)?),
                            _ => u32::from(PspMemory::read_u16(mem, ge.index_address + 4*i).ok_or(-3)?)
                                | u32::from(PspMemory::read_u16(mem, ge.index_address + 4*i+2).ok_or(-3)?) << 16,
                        });
                    }
                    self.vram.clean(&self.host, ge.vertex_address, last.saturating_add(1).saturating_mul(size).min(vram::VRAM))?;
                }
            }
        }
        let frame_source = if textured { frame_texture(ge, self.vram) } else { None };
        // Memory's bytes come into a buffer that is sampled only as far as the
        // vertices reach, once they are known: a texture often declares far
        // more, and games keep other things there. Not where the draw itself
        // may change the rest before it is read.
        let mut piecemeal = false;
        if let Some((source,surface,row,column,w,h)) = frame_source {
            // A small part of the target may be copied aside and stay there
            // for the next draws, so all of it has to be right.
            let bpp = if surface.format == 3 { 4 } else { 2 };
            let large = w*h*bpp > 8192;
            piecemeal = whole.is_none() && large && (source == into || !surface.shares(&target));
            if !piecemeal {
                let _in = section(Section::Memory);
                let all = [column, row, column+w, row+h];
                let part = whole.filter(|_| large).and_then(|whole| whole.sampled(ge, all)).unwrap_or(all);
                self.vram.claim(&self.host, source, part, false)?;
            }
            self.vram.touch(source);
        }
        let own = frame_source.is_some_and(|(source,..)| source == into);
        let source = frame_source.map_or(0, |(source,..)| source);
        let frame_source = frame_source.map(|(_,buffer,row,column,w,h)| (buffer,row,column,w,h));
        let declared = {
            let size = ge.used(0xb8);
            (1u32 << (size & 15), 1u32 << (size >> 8))
        };
        let (tw, th) = match (textured, frame_source) {
            (true, _) => declared,
            (false, _) => (0, 0),
        };
        if over == 0 { self.textures.primitive = self.textures.primitive.wrapping_add(1).max(1); }
        let mut raster = Raster { clear: clear as u32, depth_test: (!clear && deep) as u32,
            depth_func: ge.used(0xde), depth_write: if clear { ge.clear_writes_depth() } else {
                deep && ge.used(0xe7) == 0
            } as u32, color_write: (if clear { ge.clear_writes_color() } else { ge.used(0xe8) == 0 }) as u32,
            blend: blend as u32,
            texture_width: tw, texture_height: th, texture_wrap: ge.used(0xc7), texture: core::ptr::null(),
            texture_levels: 1,
            stencil: stencil_uniforms(state), write: [channel(0),channel(8),channel(16),if write_alpha {1.0} else {0.0}],
            frame_read: read as u32, equation: ge.used(0xdf),filter:ge.used(0xc6),
            texture_func:if textured {ge.used(0xc9)} else {0},fog_color:ge.used(0xcf),shader:if generic {3} else {shader as u32},
            alpha, fixed_a:ge.used(0xe0), fixed_b:ge.used(0xe1), planes:[[0.0;4];4], depth_fail:0, texture_serial:0,
            scissor:[left as u32,top as u32,right as u32,bottom as u32], target,
            source:Surface::default(), source_row:0, source_column:0, primitive:self.textures.primitive, texture_flush:0,
            texture_kept:0, palette:core::ptr::null(), pixel:[[0.0;4];33], mesh:core::ptr::null(), apart:0 };
        if generic {
            let packed = |v:u32| [(v&255) as f32,((v>>8)&255) as f32,((v>>16)&255) as f32,0.0];
            raster.pixel[0] = [tw as f32,th as f32,
                (((raster.filter>>8)&1) | (ge.used(0xc7)&1)<<1 | (ge.used(0xc7)>>8&1)<<2) as f32,
                (raster.filter&1) as f32];
            raster.pixel[1] = [if textured {(ge.used(0xc9)&7) as f32} else {-1.0}, if ge.used(0xc9)&256!=0 {1.0} else {0.0}, if textured && ge.used(0xc9)&65536!=0 {2.0} else {1.0},0.0];
            raster.pixel[2] = packed(ge.used(0xca));
            raster.pixel[3] = packed(ge.used(0xcf)); raster.pixel[3][3] = fog as u32 as f32;
            raster.pixel[4] = [(blend_mode&15) as f32,(blend_mode>>4&15) as f32,(blend_mode>>8) as f32,blend as u32 as f32];
            raster.pixel[5] = packed(ge.used(0xe0));
            raster.pixel[6] = packed(ge.used(0xe1));
            raster.pixel[5][3] = if depth_range && (3..=5).contains(&prim) { minz as f32 } else { 0.0 };
            raster.pixel[6][3] = if depth_range && (3..=5).contains(&prim) { (65535 - maxz) as f32 } else { 0.0 };
            raster.pixel[7] = packed(mask);
            raster.pixel[7][3]=if write_alpha {0.0} else {255.0};
            if shader_stencil.is_some() || partial_clear { raster.pixel[7][3]=alpha_mask as f32; }
            if dither_enabled {
                for down in 0..4 {
                    let v=ge.used(0xe2+(down as u32).wrapping_sub(over_y + row) as u8%4);
                    raster.pixel[8+down] = core::array::from_fn(|i| ((((v>>(4*((i as u32).wrapping_sub(column)%4)))&15) as i32 ^ 8)-8) as f32);
                }
            }
            let logic=if !clear && ge.used(0x28)!=0 {ge.used(0xe6) as i32} else {-1};
            raster.pixel[12] = [(ge.used(0x20)!=0) as u32 as f32,0.5,logic as f32,
                if logic<0 {0.0} else {(logic as u8).reverse_bits() as f32/16.0}];
            raster.pixel[13] = alpha;
            raster.pixel[14] = raster.stencil[0];
            let stencil_write=state.and_then(|s| s.write());
            raster.pixel[15] = if clear && write_alpha {[-1.0,0.0,0.0,0.0]} else {
                match stencil_write { Some(0)=>[1.0,0.0,0.0,0.0],Some(v)=>[2.0,v as f32,0.0,0.0],None=>[0.0;4] }
            };
            // One count is the smallest step the format can hold: of 8 bits,
            // of 4, or of the single one in 5551. 565 counts nothing.
            let count=[0.0,255.0,17.0,1.0][frame_format as usize];
            if let Some((_,reference,_,op,..))=shader_stencil { raster.pixel[15]=[op as f32,reference as f32,count,0.0]; }
            raster.pixel[16] = packed(ge.used(0xd9)&ge.used(0xda));
            raster.pixel[16][3]=if !clear && ge.used(0x27)!=0 {(ge.used(0xd8)+1) as f32} else {0.0};
            raster.pixel[17] = packed(ge.used(0xda));
            raster.pixel[24]=frame_bits(frame_format);
            raster.pixel[18]=shader_stencil.map_or([0.0;4],|(_,reference,_,_,fail,_)|[fail as f32,reference as f32,alpha_mask as f32,count]);
            raster.depth_fail=shader_stencil.map_or(0,|(..,zfail)| zfail);
        }
        // The per draw part of the GE's mip level: slope mode takes it from
        // TEXLODSLOPE, automatic mode from the primitive's own texture
        // coordinate gradient, both less the pixel's own log2 1/w, which the
        // fragment program subtracts (ppsspp-ref Rasterizer.cpp
        // CalculateSamplingParams).
        let level_mode=ge.used(0xc8)&3;
        let slope_base=if level_mode==2 { texture::slope_base(ge.used(0xd0),ge.used(0xc8)) } else { 0 };
        let level_offset=((ge.used(0xc8)>>16) & 0xff) as u8 as i8 as i32;
        // Precompute VRAM self-aliasing info for linear single-level sprites
        // before `submit` borrows `self.vram` and `self.textures`.
        let point_filter = ge.used(0xc6) & 0x101 == 0;
        let vram_overlap = if prim == 6 && through && textured && point_filter && frame_source.is_none()
            && ge.used(0xc2) & 0x0007_0000 == 0
        {
            let tex_addr = physical((ge.used(0xa0) & 0xff_fff0) | (ge.used(0xa8) & 0xf_0000) << 8);
            let tex_fmt = ge.used(0xc3) as u8;
            let tex_swizzled = ge.used(0xc2) & 1 != 0;
            let bpp_bits = match tex_fmt { 4 => 4u32, 5 => 8, 0..=2 | 6 => 16, 3 | 7 => 32, _ => 0 };
            if !tex_swizzled && bpp_bits != 0 && matches!(tex_addr, 0x0400_0000..=0x047f_ffff) {
                let tex_bufw = texture_stride(ge.used(0xa8), tex_fmt);
                let row_bytes = tex_bufw * bpp_bits / 8;
                let span_bytes = tw.max(tex_bufw) * bpp_bits / 8;
                let th_lim = th.min(512);
                let target_base = target.address & (vram::VRAM - 1);
                let target_pitch = target.stride * if target.format == 3 { 4 } else { 2 };
                let target_lo = target_base + (top as u32) * target_pitch;
                let target_hi = (target_base + (bottom as u32 + 1) * target_pitch).min(vram::VRAM);
                let total_bytes = row_bytes.saturating_mul(th_lim.saturating_sub(1)).saturating_add(span_bytes);
                let layout = self.vram.layout(tex_addr);
                if Vram::overlaps_physical_with(layout, tex_addr, total_bytes, target_lo, target_hi) {
                    Some((tex_addr, row_bytes, span_bytes, th_lim, ge.used(0xc7) & 0x100 != 0, target_lo, target_hi, layout))
                } else { None }
            } else { None }
        } else { None };
        // The source's alpha, and what it leaves, of what is there.
        let normal_blend = blend && blend_mode == 0x32;
        let mut mesh;
        let fixed = prepared::Fixed {
            fog: fog.then_some((fog_end, fog_slope)), lit: lit_enabled, texgen, source: texgen_src, projective,
            which: [texgen_which & 3, texgen_which >> 8 & 3], cull: if cull_enabled { 1 + cull_ccw as u32 } else { 0 } };
        if let Some(whole) = whole {
            let _in = section(Section::Describe);
            mesh = if through {
                mesh_through::describe(ge, whole.vertices, [tw, th], shift, &mut self.scratch.uniforms)
            } else {
                fixed.describe(ge, f, derived, shift, lighting, self.carried.for_mesh(self.generated_normals),
                    whole.vertices, &mut self.scratch.uniforms)
            };
            whole.name(&mut mesh);
            raster.mesh = &mesh;
        }
        let texture_dirty = core::cell::Cell::new(self.texture_dirty);
        let invalidate_next = core::cell::Cell::new(None::<(u32, u32)>);
        let (vram, host, textures) = (&mut *self.vram, self.host, &mut *self.textures);
        let state = whole.and_then(|_| self.scratch.state.take());
        let store = &mut self.scratch.prepared;
        // In the quick mode a depth range matters only where it cuts.
        let inside = |v: &Vertex| v.z*DEPTHS >= minz as f32 && v.z*DEPTHS < maxz as f32 + 1.0;
        let in_range = |v: &[Vertex]| !depth_range || v.iter().all(inside);
        let in_range_each = |v: &[&Vertex; 3]| v.iter().all(|v| inside(v));
        // `order` names the vertices of each triangle, or none where they
        // follow each other. Only a mesh of the quick mode has one, and only for
        // triangles that need nothing of their own.
        let mut submit = |v: &[Vertex], rs: &[f32], (order, named): (*const u16, u32), sprite: Option<([[f32;4];6],f32)>| -> Result<(), i32> {
            if let Some((lo, hi)) = invalidate_next.take() {
                vram.texels.settle(&host);
                vram.texels.invalidate_range(lo, hi);
                textures.last = None;
                texture_dirty.set(true);
            }
            let reach = gesimd::reach(v.iter().map(|v| [v.x,v.y]));
            // Past the last column and row it touches. Where it ends at a
            // pixel's edge, the next one isn't its own; the backend places a
            // mesh itself, which may round to there.
            let past = |low: f32, high: f32| {
                let high = if raster.mesh.is_null() { -ge_math::floor(-high) } else { ge_math::floor(high) + 1.0 };
                high.max(ge_math::floor(low) + 1.0) as i32
            };
            let reach = [(reach[0] as i32).max(left as i32),(reach[1] as i32).max(top as i32),
                past(reach[0],reach[2]).min(right as i32+1),past(reach[1],reach[3]).min(bottom as i32+1)];
            if reach[0]>=reach[2] || reach[1]>=reach[3] { return Ok(()) }
            // Past the buffer's last row or column the texture goes on with
            // whatever memory holds there, another buffer included.
            let frame_source = frame_source.filter(|&(_,_,_,w,h)| !past_buffer(v.iter(), (tw,th), (w,h), tex_wrap_reg));
            if textured {
                stage.set(4);
                match frame_source {
                    Some((buffer,row,column,w,h)) => {
                        // The pixels this samples are the ones the backend
                        // has drawn, not anything guest memory holds.
                        (raster.source,raster.source_row,raster.source_column)=(buffer,row,column);
                        (raster.texture_width,raster.texture_height,raster.texture_levels,raster.texture)=
                            (w,h,1,core::ptr::null());
                        raster.texture_serial=0;
                        (raster.texture_kept,raster.palette)=(0,core::ptr::null());
                        if piecemeal {
                            let _in = section(Section::Memory);
                            vram.claim(&host, source, sampled_part(v.iter(), (tw,th), [column,row,column+w,row+h], tex_wrap_reg), false)?;
                        }
                        raster.apart = own as u32;
                        if own && !beside(v.iter(), (tw,th), [column,row,column+w,row+h], tex_wrap_reg, &reach) {
                            raster.apart = 0;
                            let _in = section(Section::Aside);
                            vram.reserve_aside(&host, into)?;
                        }
                        let bpp = if buffer.format == 3 { 4u32 } else { 2 };
                        let fits = tw.saturating_mul(th).saturating_mul(bpp) <= 8192;
                        raster.texture_flush = if fits && buffer.address == target.address
                            && buffer.stride == target.stride && buffer.format == target.format { textures.flush } else { 0 };
                        (raster.pixel[0][0],raster.pixel[0][1])=(tw as f32,th as f32);
                    }
                    None => {
                        let levels;
                        raster.source=Surface::default();
                        raster.apart=0;
                        raster.texture_flush=0;
                        (raster.texture_width,raster.texture_height,levels,raster.texture) =
                            { let _in = section(Section::Texture); textures.decode(ge,vram,&host,texture_dirty.get())? };
                        texture_dirty.set(false);
                        raster.texture_levels=levels;
                        raster.texture_serial=textures.serial;
                        raster.texture_kept=textures.keeps as u32;
                        raster.palette=if textures.indexed {textures.colors.as_ptr()} else {core::ptr::null()};
                        raster.pixel[29]=textures.sizes;
                        if levels==1 {
                            raster.pixel[0][0]=textures.declared.0 as f32;
                            raster.pixel[0][1]=textures.declared.1 as f32;
                        }
                    }
                }
            }
            // Where all is opaque, neither the alpha test nor the blending may
            // have anything to do.
            let mut mixed = None;
            if quick && !clear && (alpha_test || normal_blend) {
                let mixes = prepared::Mixes { test: alpha, blend, normal: normal_blend };
                let own = raster.pixel[1][0] == 3.0 && raster.pixel[1][1] > 0.0;
                let texels = !textured || raster.pixel[1][1] <= 0.0 || frame_source.is_none()
                    && textures.opaque(raster.texture, (raster.texture_width*raster.texture_height) as usize);
                let opaque = texels && (own || if raster.mesh.is_null() { v.iter().all(|v| v.rgba >> 24 == 255) } else { unsafe { (*raster.mesh).opaque(|| whole.is_some_and(|whole| whole.opaque_colors(ge))) } });
                mixes.settle(&mut raster, opaque);
                mixed = Some((mixes, texels, own));
            }
            // What the state alone decided is kept as it goes to the backend.
            let mut keep = |raster: &Raster, textures: &Textures| if let Some(key) = state.filter(|_| frame_source.is_none() && (!textured || textures.at.is_some())) {
                store.keep(prepared::Prepared::new(key, ge, want, uses_depth, fixed, if textured { textures.at } else { None }, mixed, raster));
            };
            // The part of the buffer these can reach takes memory's newest
            // bytes first and is the buffer's own from then on. Only once the
            // texture has been read: one that overlaps the buffer writes it
            // back, and memory would pass for newer than what is drawn next.
            { let _in = section(Section::Memory); vram.claim(&host,into,reach.map(|v| v as u32),true)?; }
            let reads_depth = raster.depth_test != 0 && raster.depth_func != 0 && raster.depth_func != 1;
            let writes_depth = raster.depth_write != 0
                && (raster.clear != 0 || (raster.depth_test != 0 && raster.depth_func != 0));
            if reads_depth || writes_depth {
                let overwrite = raster.clear != 0 && raster.depth_write != 0 && prim == 6 && !v.is_empty() && v.len() % 6 == 0 && {
                    let mut cursor = reach[0] as f32;
                    let (y0, y1) = (reach[1] as f32, reach[3] as f32);
                    v.chunks_exact(6).all(|q| {
                        let ok = q[0].y == y0 && q[4].y == y1 && q[0].x == cursor && q[4].x > q[0].x
                            && q[1].x == q[4].x && q[1].y == y0 && q[2].x == q[0].x && q[2].y == y1;
                        cursor = q[4].x;
                        ok
                    }) && cursor == reach[2] as f32
                };
                let _in = section(Section::Memory);
                vram.claim_depth(&host, &raster.target, reach.map(|v| v as u32), writes_depth, overwrite)?;
            }
            if textured {
                // The GE reads texture coordinates off a fixed-point plane
                // per primitive, so each one carries its own uniforms.
                // texMode.w says whether the planes are usable, and whether q
                // is the constant 1 that through mode always gives.
                // A projective draw's q is another: 3 with planes, -1
                // without.
                let flag=|parts:&[[f32;4];6]| match (parts[4][3]!=0.0, projective) {
                    (true,false) => if through {2.0} else {1.0}, (true,true) => 3.0,
                    (false,false) => 0.0, (false,true) => -1.0,
                };
                let levels=raster.texture_levels;
                // One level: how much of the texture there is, and whether
                // the shader has to repeat it.
                let whole=match frame_source {
                    Some((_,_,_,w,h)) => [tw as f32/w as f32,th as f32/h as f32,0.0,1.0],
                    None if levels==1 => [textures.declared.0 as f32/raster.texture_width as f32,
                        textures.declared.1 as f32/raster.texture_height as f32,0.0,0.0],
                    None => [1.0,1.0,0.0,0.0],
                };
                // With it goes the 1/w below which the texture is minified: a
                // texture of one level has no other use for the GE's level.
                let lod=|parts:&[[f32;4];6],gradient:f32,scale:i32| {
                    if level_mode==1 && levels==2 {
                        return ([(level_offset&15) as f32,-1.0,16.0,1.0],0.0);
                    }
                    // No usable planes leaves automatic mode without a
                    // gradient, and the level at 0.
                    let base=match level_mode {
                        2 => slope_base.saturating_sub(scale),
                        0 if gradient>0.0 => texture::ge_log16(gradient)+level_offset-scale,
                        0 => return (whole,0.0),
                        _ => return (whole,if level_offset>0 {f32::MAX} else {0.0}),
                    };
                    if levels<=1 || parts[4][3]==0.0 { return (whole,minified_below(base)); }
                    ([base as f32,th as f32,((levels-1)*16) as f32,tex_filter_mip],0.0)
                };
                // A fixed level, plus 1, or what is added to the one that the
                // sampler finds, less 100. The sampler's stands for the level
                // the GE takes from a distance too.
                let quick_level = match level_mode {
                    0 => level_offset as f32/16.0 - 100.0,
                    // No slope: always the largest level, whatever the distance.
                    2 if slope_base < -1000 => 1.0,
                    2 => -100.0,
                    _ => (level_offset as f32/16.0).max(0.0) + 1.0,
                };
                raster.pixel[30..33].copy_from_slice(&NO_EDGES);
                // Between texels a filter has nothing to choose.
                let shift=match sprite {
                    Some((parts,_)) if quick => if raster.filter>>8&1 == 0 { to_texel_centers(&v[..v.len().min(6)],&parts,through,tw,th) } else { Some([0.0;2]) },
                    _ => None,
                };
                if let (Some(shift),Some((parts,_)))=(shift,sprite) {
                    raster.whole(whole,levels,quick_level,tw,th,projective);
                    for v in v.chunks(6) {
                        let mut corners=[ZERO_VERTEX;6];
                        for (to,from) in corners.iter_mut().zip(v) { *to=on_planes(from,&parts,through,shift); }
                        let code={ let _in = section(Section::Backend); prof::count(Count::Backend, 1); (self.draw)(self.user, corners.as_ptr(), v.len() as u32, core::ptr::null(), 0, &raster) };
                        if code!=0 { return Err(if code<0 {code} else {-5}); }
                    }
                    return Ok(());
                }
                if let Some((parts,gradient))=sprite {
                    let (parts,scale)=over_q(parts,through);
                    raster.pixel[1][3]=flag(&parts);
                    raster.pixel[19..23].copy_from_slice(&parts[..4]);
                    raster.pixel[27..29].copy_from_slice(&parts[4..]);
                    (raster.pixel[23],raster.pixel[2][3])=lod(&parts,gradient,scale);
                    [raster.pixel[25],raster.pixel[26]]=depth_plane(&v[..3]);
                    let code={ let _in = section(Section::Backend); prof::count(Count::Backend, 1); (self.draw)(self.user, v.as_ptr(), v.len() as u32, core::ptr::null(), 0, &raster) };
                    return if code==0 { Ok(()) } else { Err(if code<0 {code} else {-5}) };
                }
                stage.set(5);
                if named != 0 {
                    let kept = (raster.texture_levels,raster.pixel[0],raster.pixel[2][3],raster.pixel[5][3],raster.pixel[6][3]);
                    raster.whole(whole,levels,quick_level,tw,th,projective);
                    keep(&raster,textures);
                    let code={ let _in = section(Section::Backend); prof::count(Count::Backend, 1); (self.draw)(self.user,v.as_ptr(),v.len() as u32,order,named,&raster) };
                    (raster.texture_levels,raster.pixel[0],raster.pixel[2][3],raster.pixel[5][3],raster.pixel[6][3]) = kept;
                    return if code==0 { Ok(()) } else { Err(if code<0 {code} else {-5}) };
                }
                let skip_edges = through || (raster.texture_levels <= 1 && (raster.filter & 1) == ((raster.filter >> 8) & 1));
                let need_lod = !(raster.texture_levels <= 1 && (raster.filter & 1) == ((raster.filter >> 8) & 1));
                let need_gradient = need_lod && level_mode == 0;
                let write_edges = !skip_edges && level_mode != 1 && level_mode != 3;
                // A draw whose depth test passes everything takes the depth
                // the GE gives a slope only if it drops no fragment (gxm.c
                // slopes), and a later pass over the same triangles compares
                // with it. An alpha test for more than some value drops none
                // where the texture is opaque and the vertices are above it.
                let test = alpha;
                let passes = !quick && raster.depth_func == 1 && raster.depth_write != 0 && raster.shader == 3
                    && test[0] > 0.0 && test[1] >= 255.0 && test[2] >= 0.0 && test[3] == 255.0
                    && frame_source.is_none() && levels == 1
                    && textures.opaque(raster.texture, (raster.texture_width*raster.texture_height) as usize);
                let mut next = 0;
                while next < v.len()/3 {
                    let ti = next;
                    let tri = &v[ti*3..ti*3+3];
                    // Nothing of a triangle's own, for as many as can do so.
                    let n = if quick { v[ti*3..].chunks_exact(3).take_while(|t| in_range(t)).count() } else { 0 };
                    if n > 0 {
                        let kept = (raster.texture_levels,raster.pixel[0],raster.pixel[2][3],raster.pixel[5][3],raster.pixel[6][3]);
                        raster.whole(whole,levels,quick_level,tw,th,projective);
                        let code={ let _in = section(Section::Backend); prof::count(Count::Backend, 1); (self.draw)(self.user, tri.as_ptr(), n as u32*3, core::ptr::null(), 0, &raster) };
                        if code!=0 { return Err(if code<0 {code} else {-5}); }
                        (raster.texture_levels,raster.pixel[0],raster.pixel[2][3],raster.pixel[5][3],raster.pixel[6][3]) = kept;
                        next += n;
                        continue;
                    }
                    next += 1;
                    let setup = TriSetup::of(tri);
                    let tri_r = if rs.len() >= (ti + 1) * 3 { Some([rs[ti * 3], rs[ti * 3 + 1], rs[ti * 3 + 2]]) } else { None };
                    let (mut parts,gradient)=tri_uv_planes_with_r(&setup,tri,tri_r,tw,th,through,need_gradient).unwrap_or(([[0.0;4];6],0.0));
                    if skip_edges { parts[5][3] = 0.0; }
                    let (parts, lod_val, min_below) = if !need_lod {
                        let mut p = parts;
                        if !through && p[4][3] != 0.0 {
                            for k in [0,2] { p[k][3] = over_one_q(p[k][3], p[4][3]); }
                        }
                        (p, whole, 0.0)
                    } else {
                        let (p, scale) = over_q(parts, through);
                        let (lv, mb) = lod(&p, gradient, scale);
                        (p, lv, mb)
                    };
                    raster.pixel[1][3]=flag(&parts);
                    raster.pixel[19..23].copy_from_slice(&parts[..4]);
                    raster.pixel[27..29].copy_from_slice(&parts[4..]);
                    (raster.pixel[23],raster.pixel[2][3])=(lod_val,min_below);
                    [raster.pixel[25],raster.pixel[26]]=depth_plane_with(&setup,tri);
                    if passes {
                        raster.pixel[13]=if tri.iter().all(|v| (v.rgba>>24) as f32>test[0]+1.0) {[-0.5,255.5,1.0,255.0]} else {test};
                    }
                    // Only a level that follows q asks which pixel it is of.
                    if write_edges {
                        raster.pixel[30..33].copy_from_slice(&edge_functions(tri));
                    }
                    let code={ let _in = section(Section::Backend); prof::count(Count::Backend, 1); (self.draw)(self.user, tri.as_ptr(), 3, core::ptr::null(), 0, &raster) };
                    if code!=0 { return Err(if code<0 {code} else {-5}); }
                }
                return Ok(());
            }
            if !generic && !textured && !read && prim>=3 && prim<=5 && (fog || shade_smooth) {
                // Those of one colour go together, any other has planes of its own.
                let even = |t: &[Vertex]| !fog && t[0].rgba==t[1].rgba && t[0].rgba==t[2].rgba;
                let mut rest = v;
                while rest.len() >= 3 {
                    let n = 3*rest.chunks_exact(3).take_while(|t| even(t)).count().max(1);
                    let (these, others) = rest.split_at(n);
                    rest = others;
                    if even(these) {
                        raster.shader=0;
                    } else {
                        let Some(p)=color_planes([these[0],these[1],these[2]],fog) else { continue };
                        raster.planes=p;
                        raster.shader=2;
                    }
                    let code={ let _in = section(Section::Backend); prof::count(Count::Backend, 1); (self.draw)(self.user, these.as_ptr(), n as u32, core::ptr::null(), 0, &raster) };
                    if code!=0 { return Err(if code<0 {code} else {-5}); }
                }
                return Ok(());
            }
            stage.set(5);
            if named != 0 {
                let range = (raster.pixel[5][3],raster.pixel[6][3]);
                (raster.pixel[5][3],raster.pixel[6][3]) = (0.0,0.0);
                [raster.pixel[25],raster.pixel[26]] = [[0.0;4];2];
                keep(&raster, textures);
                let code = { let _in = section(Section::Backend); prof::count(Count::Backend, 1); (self.draw)(self.user, v.as_ptr(), v.len() as u32, order, named, &raster) };
                (raster.pixel[5][3],raster.pixel[6][3]) = range;
                return if code == 0 { Ok(()) } else { Err(if code < 0 { code } else { -5 }) };
            }
            // Triangles at one depth go together; a sloping one has a plane.
            let mut rest = v;
            while !rest.is_empty() {
                let mut n = rest.len();
                let whole = if quick { rest.chunks_exact(3).take_while(|t| in_range(t)).count() } else { 0 };
                let range = (raster.pixel[5][3],raster.pixel[6][3]);
                if whole > 0 {
                    n = 3*whole;
                    (raster.pixel[5][3],raster.pixel[6][3]) = (0.0,0.0);
                    [raster.pixel[25],raster.pixel[26]] = [[0.0;4];2];
                } else if generic && ((raster.depth_test|raster.depth_write) != 0 || depth_range) {
                    let level = |t: &[Vertex]| t.iter().all(|v| v.z == rest[0].z);
                    n = 3*rest.chunks_exact(3).take_while(|t| level(t)).count().max(1);
                    [raster.pixel[25],raster.pixel[26]] = depth_plane(&rest[..3]);
                }
                let code = { let _in = section(Section::Backend); prof::count(Count::Backend, 1); (self.draw)(self.user, rest.as_ptr(), n as u32, core::ptr::null(), 0, &raster) };
                if code != 0 { return Err(if code < 0 { code } else { -5 }) }
                (raster.pixel[5][3],raster.pixel[6][3]) = range;
                rest = &rest[n..];
            }
            Ok(())
        };
        if let Some(whole) = whole {
            let [x0, y0, x1, y1] = whole.at;
            submit(&mesh::corners([x0-shift[0], y0+shift[1], x1-shift[0], y1+shift[1]]), &[], whole.corners(), None)?;
            drop(submit);
            self.texture_dirty = texture_dirty.get();
            return Ok(0)
        }
        let _in = section(Section::Vertices);
        stage.set(2);
        // The indices and the vertices read at once where that is possible,
        // instead of asking the host for each one. The host may put what it
        // reads next, a texture, in the same place.
        let v_layout = ge.vertex_layout();
        let v_stride = v_layout.size as usize;
        let (read, user, tile) = (self.read, self.guest, self.tile);
        let bulk = |held: &mut Held, address: u32, total: usize| -> Result<Option<&[u8]>, i32> {
            let phys = physical(address);
            if total == 0 || (phys as usize).checked_add(total).is_none_or(|e| e > 0x1000_0000) { return Ok(None) }
            // (What is drawn from there stays where it is.)
            if let Some(p) = in_tile(&tile, phys, total as u32) { return Ok(Some(unsafe { slice::from_raw_parts(p, total) })) }
            let p = read(user, phys, total as u32);
            if p.is_null() { Ok(None) } else { held.copy(p, total).ok_or(-6).map(Some) }
        };
        let index_size = match f.index_format() { IndexFormat::None => 0, IndexFormat::U8 => 1, IndexFormat::U16 => 2, IndexFormat::U32 => 4 };
        let bulk_indices = if given.is_none() { bulk(&mut self.scratch.indices, ge.index_address, count as usize*index_size)? } else { None };
        let held_index = |indices: &[u8], i: u32| {
            let at = i as usize*index_size;
            indices.get(at..at+index_size).map(|b| b.iter().rev().fold(0, |all, &b| all<<8 | u32::from(b)))
        };
        // The first vertex the draw names and how many there are from it on.
        let named = match bulk_indices {
            _ if index_size == 0 => Some((0, count)),
            Some(indices) => {
                let (low, high) = (0..count).filter_map(|i| held_index(indices, i)).fold((u32::MAX, 0), |(l,h), i| (l.min(i), h.max(i)));
                // Not where most of what lies between them is another draw's.
                high.checked_sub(low).filter(|&n| n < 2*count).map(|n| (low, n+1))
            }
            None => None,
        };
        let bulk_vbuf = match named {
            Some((first, n)) if given.is_none() && f.morph_count() == 1 && v_stride > 0 && ge.vertex_address & 3 == 0 =>
                match (first as usize).checked_mul(v_stride).and_then(|at| ge.vertex_address.checked_add(u32::try_from(at).ok()?)) {
                    Some(address) => bulk(&mut self.scratch.vertices, address, (n as usize).checked_mul(v_stride).unwrap_or(0))?.map(|b| (first, b)),
                    None => None,
                },
            _ => None,
        };
        // Bits 0 to 11 are the vertex format's low ones, 12 to 14 the primitive.
        let _kind = prof::kind(|| f.0 & 0xfff | prim << 12 | u32::from(through) << 15 | u32::from(clear) << 16
            | u32::from(textured) << 17 | u32::from(frame_source.is_some()) << 18 | u32::from(bulk_vbuf.is_some()) << 19
            | u32::from(given.is_some()) << 20 | u32::from(lit_enabled) << 21 | u32::from(shade_smooth) << 22
            | u32::from(hidden) << 23 | u32::from(ge.used(0xc6) & 0x101 != 0) << 24 | u32::from(vram_overlap.is_some()) << 25
            | u32::from(f.morph_count() != 1) << 26 | u32::from(ge.vertex_address & 3 != 0) << 27, count);
        let fast_vtype = if given.is_none() && f.morph_count() == 1 && !f.has_weights() { f.0 & 0x00ff_e7ff } else { u32::MAX };
        let v_pos_scale = f.position_scale();
        let v_uv_scale = f.texcoord_scale();
        let has_tc = f.has_texcoords();
        let has_col = f.has_color();
        let has_nor = f.has_normals();
        let carried = *self.carried;
        // A format without texture coordinates or a normal takes the last
        // ones any draw read (ppsspp-ref TransformUnit::ReadVertex).
        let carries = |raw: &Fetched| Carried { texcoord: if has_tc { raw.texcoord } else { carried.texcoord },
            normal: raw.normal.unwrap_or(carried.normal), ..carried };
        let generated_normals = self.generated_normals;
        let viewport = near_cut::Viewport {
            centre: [vp_center[0], vp_center[1]],
            scale: [vp_scale[0], vp_scale[1]],
        };
        let reach = core::cell::Cell::from_mut(&mut self.reach);
        let read_vertex = |mem: &mut _, i: u32| -> Result<Fetched, i32> {
            let place = |first: u32| match bulk_indices { Some(indices) => held_index(indices, i)?.checked_sub(first), None => Some(i) };
            Ok(if let Some((first, buf)) = bulk_vbuf {
                let off = (place(first).ok_or(-3)? as usize) * v_stride;
                let s = buf.get(off..off + v_stride).ok_or(-3)?;
                match fast_vtype {
                    // TEX_32F | COL_8888 | POS_32F (3D, 24 bytes) — used by cubes & many 3D meshes.
                    0x0000_019f => {
                        let [u, v, color, x, y, z] = words(s).ok_or(-3)?;
                        Fetched { texcoord: [u, v].map(f32::from_bits), color: Some(color),
                            position: [x, y, z].map(f32::from_bits), normal: None }
                    }
                    // TEX_32F | COL_8888 | NOR_32F | POS_32F (3D, 36 bytes).
                    0x0000_01ff => {
                        let [u, v, color, nx, ny, nz, x, y, z] = words(s).ok_or(-3)?;
                        Fetched { texcoord: [u, v].map(f32::from_bits), color: Some(color),
                            normal: Some([nx, ny, nz].map(f32::from_bits)), position: [x, y, z].map(f32::from_bits) }
                    }
                    // COL_8888 | POS_32F (3D, 16 bytes).
                    0x0000_019c => {
                        let [color, x, y, z] = words(s).ok_or(-3)?;
                        Fetched { color: Some(color), position: [x, y, z].map(f32::from_bits), texcoord: [0.0; 2], normal: None }
                    }
                    // TEX_32F | POS_32F (3D, 20 bytes).
                    0x0000_0183 => {
                        let [u, v, x, y, z] = words(s).ok_or(-3)?;
                        Fetched { texcoord: [u, v].map(f32::from_bits), position: [x, y, z].map(f32::from_bits), color: None, normal: None }
                    }
                    _ => match fetch_from_bytes(f, &v_layout, s, v_pos_scale, v_uv_scale, through) {
                        Some(fetched) if weight_count == 0 => fetched,
                        Some(fetched) => match weights_from_bytes(f, s, weight_count) {
                            Some(weights) => skinned(ge, &weights[..weight_count], fetched, floats),
                            None => fetch(ge, mem, f, i, &morph_weights, weight_count, floats)?,
                        },
                        None => fetch(ge, mem, f, i, &morph_weights, weight_count, floats)?,
                    },
                }
            } else {
                fetch(ge, mem, f, i, &morph_weights, weight_count, floats)?
            })
        };
        // The GE scales and offsets coordinates in its own 24-bit
        // arithmetic, and only the ones it reads.
        let scaled_uv = |uv: [f32;2]| -> [f32;2] {
            if !textured || texgen != 0 { return uv }
            if uv_identity { return uv.map(|v| { let t = ge_math::truncate24(v); if t == 0.0 { 0.0 } else { t } }) }
            let quick = [0,1].map(|a| uv[a]*uv_scale[a]+uv_off[a]);
            if floats && quick.iter().all(|v| v.is_finite()) { return quick }
            [0,1].map(|a| ge_math::truncate24(ge_math::add(product_to_f24_fast(ge_math::truncate24(uv[a]), uv_scale[a]), uv_off[a])))
        };
        let view_z = fog.then_some(&derived.view_world);
        let fog_of = |model: [f32;3]| view_z.map_or(1.0, |view_z| {
            let quick = (view_z[2]*model[0] + view_z[6]*model[1] + view_z[10]*model[2] + view_z[14] + fog_end)*fog_slope;
            if floats && quick.is_finite() { nativeres_core::transform::ge_fog_factor(quick) }
                else { fog_factor(clip_component_fast(model, view_z, 2), fog_end, fog_slope) }
        });
        // What a transformed vertex takes with it beside its place.
        let shade = |raw: &Fetched| -> Result<Shade, i32> {
            let model = raw.position;
            let texcoord = if has_tc { raw.texcoord } else { carried.texcoord };
            // A zero normal is no direction: the GE lights it as one
            // along all three axes. Those a patch generates stay zero.
            let normal = if !lit_enabled && texgen == 0 { [0.0;3] } else {
                let normal = raw.normal.unwrap_or(carried.normal);
                if normal==[0.0;3] && !generated_normals { [carried.zero_normal;3] } else { normal }
            };
            let (color, specular) = if lit_enabled {
                let light = lighting.ok_or(-2)?;
                let own = if has_col { raw.color } else { None };
                if floats { light.color::<gelight::Quick>(own, model, normal) } else { light.color::<gelight::Exact>(own, model, normal) }
            } else { (raw.color.unwrap_or(mat_color), 0) };
            let mut texgen_q = 1.0;
            let mut uv = scaled_uv(texcoord);
            if texgen != 0 {
                // The generated coordinates replace the ones the format
                // carries, and the texture scale and offset do not apply
                // to them.
                let generated = if let Some((rows, unpacked)) = &texgen_rows {
                    let source = match texgen_src {
                        0 => model,
                        1 => [texcoord[0], texcoord[1], 0.0],
                        2 => gelight::normalized(normal),
                        _ => normal,
                    };
                    let [s, t, q, _] = match unpacked.as_ref().and_then(|m| m.clip(source)) {
                        Some(sums) => sums,
                        None => core::array::from_fn(|c| clip_component_fast(source, rows, c)),
                    };
                    // The third row is the q the raster divides by.
                    texgen_q = if projective { q } else { 1.0 };
                    [s, t]
                } else {
                    lighting.ok_or(-2)?.shade_map::<gelight::Exact>([texgen_which & 3, (texgen_which >> 8) & 3], model, normal)
                };
                uv = generated;
            }
            Ok(Shade { color, specular, uv, q: texgen_q, fog: fog_of(model) })
        };
        let get_into = |mem: &mut _, i: u32, out: &mut Node| -> Result<(), i32> {
            if let Some(vertices) = given {
                let v = *vertices.get(i as usize).ok_or(-3)?;
                if spills { reach.set(reach.get().max(v.x)); }
                *out = Node { v: Vertex { x: v.x-shift[0], y: v.y+shift[1],
                    u: if textured { v.u/tw as f32 } else { v.u },
                    v: if textured { v.v/th as f32 } else { v.v }, q:1.0, ..v }, r: 1.0, ..Node::ZERO };
                return Ok(());
            }
            let raw = read_vertex(mem, i)?;
            let color = raw.color.unwrap_or(mat_color);
            let texcoord = carries(&raw).texcoord;
            let mut clip = ClipVertex::default();
            if let Some((matrix, unpacked_matrix)) = &matrix {
                let model = raw.position;
                let Shade { color, specular, uv, q, fog } = shade(&raw)?;
                (clip.color, [clip.u, clip.v], clip.fog) = (color, uv, fog);
                [clip.x, clip.y, clip.z, clip.w] = match unpacked_matrix.as_ref().and_then(|m| m.clip(model)) {
                    Some(clip) => clip,
                    None => core::array::from_fn(|c| clip_component_fast(model, matrix, c)),
                };
                out.c = geclip::Corner { v: clip, q, specular };
                out.outside = out.c.outside();
                out.in_range = viewport.in_range(&clip);
                if clip.w > 0.0 {
                    (out.v, out.r) = screen_r(&clip);
                    if quick && out.v.z >= 0.0 && clip.visible() {
                        if let Some(at) = place.at(model) {
                            // (No vertex program draws lines or sprites, and
                            // their edges lie on the centres of pixels.)
                            if (3..=5).contains(&prim) { [out.v.x, out.v.y] = [at[0], at[1]]; }
                            out.v.z = at[2];
                        }
                    }
                    out.v.q = q;
                    out.v.specular = specular;
                    if spills { reach.set(reach.get().max(out.v.x+shift[0])); }
                } else {
                    if spills { reach.set(f32::MAX); }
                    (out.v, out.r) = (Vertex { rgba: color, ..Vertex::default() }, 0.0);
                }
                return Ok(());
            }
            let [x, y, z] = raw.position;
            // A position that is no number is on no screen, and a depth below
            // zero says so.
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                *out = Node { v: Vertex { z: -1.0, ..Vertex::default() }, r: 1.0, ..Node::ZERO };
                return Ok(());
            }
            let [u, v] = texcoord.map(|a| if a.is_finite() { a } else { 0.0 });
            // Through mode: the GE keeps 1/16 of a pixel, truncated toward
            // zero (PPSSPP TransformUnit::ReadVertex without a transform).
            let subpixel = |value: f32| ((value * 16.0) as i32) as f32 / 16.0;
            // A through-mode depth is the low sixteen bits of the number
            // the vertex holds, which is what the GE keeps of it
            // (ppsspp-ref TransformUnit::ReadVertex, (u16)pos[2]).
            if spills { reach.set(reach.get().max(x)); }
            *out = Node { v: Vertex { x: subpixel(x)-shift[0], y: subpixel(y)+shift[1],
                z: ((z as i64 as u32) & 0xffff) as f32 / DEPTHS,
                rgba: color, w: 1.0, fog: 1.0, q: 1.0, specular: 0,
                u: if textured { u / tw as f32 } else { u },
                v: if textured { v / th as f32 } else { v } }, r: 1.0, ..Node::ZERO };
            Ok(())
        };
        let get = |mem: &mut _, i: u32| -> Result<(Vertex, geclip::Corner), i32> {
            let mut node = Node::ZERO;
            get_into(mem, i, &mut node)?;
            Ok((node.v, node.c))
        };
        // What the next draw carries is this one's last vertex's.
        if given.is_none() && (has_tc || has_nor) {
            *self.carried = carries(&read_vertex(mem, count - 1)?);
            // Where a hidden draw ends says whether it goes on a row below.
            if hidden && spills { get_into(mem, count - 1, &mut self.scratch.nodes[0])?; }
        }
        if hidden { return Ok(0); }
        // Reusable 64-entry direct-mapped vertex transform cache for indexed draws.
        let idx_fmt = f.index_format();
        let use_vcache = given.is_none() && idx_fmt != IndexFormat::None && (3..=5).contains(&prim);
        let batch = &mut self.scratch.batch;
        let batch_r = &mut self.scratch.batch_r;
        let (order, owners) = (&mut self.scratch.order, &mut self.scratch.owners);
        let vcache_keys = &mut self.scratch.vcache_keys;
        let vcache_vals = &mut self.scratch.vcache_vals;
        if use_vcache {
            vcache_keys.fill(u32::MAX);
        }
        let fetched_in_mesh = |buf: &[u8], j: usize| fetch_from_bytes(f, &v_layout, &buf[j*v_stride..][..v_stride], v_pos_scale, v_uv_scale, false);
        let in_mesh = |buf: &[u8], j: usize| {
            let fetched = fetched_in_mesh(buf, j)?;
            if weight_count == 0 { return Some(fetched) }
            Some(skinned(ge, &weights_from_bytes(f, &buf[j*v_stride..][..v_stride], weight_count)?[..weight_count], fetched, floats))
        };
        // In the quick mode a mesh's vertices are all transformed first, four
        // at a time. Its triangles then only pick theirs, and one that has to
        // be cut at the near plane, or reaches past the GE's screen, takes
        // the way below by itself.
        let mut mesh = match (bulk_vbuf, named, &matrix, &vp_lanes) {
            (Some((first, buf)), Some((_, n)), Some((_, Some(unpacked))), Some(viewport))
                if quick && !spills && (3..=5).contains(&prim) && n as usize <= Mesh::MOST && in_mesh(buf, 0).is_some() =>
                self.scratch.mesh.mesh(n as usize, weight_count != 0).map(|mesh| (mesh, first, buf, gesimd::Four::of(unpacked, viewport, vp_off))),
            _ => None,
        };
        let position = |buf: &[u8], j: usize| -> Option<[f32;3]> {
            if weight_count == 0 && f.0 >> 7 & 3 > 1 {
                let s = &buf[j*v_stride + v_layout.position_offset as usize..];
                if f.0 >> 7 & 3 == 3 { return Some(words::<3>(s)?.map(f32::from_bits)) }
                let s = s.first_chunk::<6>()?;
                let at = |k: usize| f32::from(i16::from_le_bytes([s[k], s[k+1]]))*v_pos_scale;
                return Some([at(0), at(2), at(4)])
            }
            in_mesh(buf, j).map(|v| v.position)
        };
        // One with bones is only moved once, for its place.
        let placed = |mesh: &mut Mesh, buf: &[u8], j: usize| -> Option<[f32;3]> {
            if mesh.skinned.is_empty() { return position(buf, j) }
            let v = in_mesh(buf, j)?;
            mesh.skinned[j] = [v.position, v.normal.unwrap_or([0.0;3])];
            Some(v.position)
        };
        // Neither lights nor bones nor a generated coordinate: the most common
        // vertex by far needs its colour and coordinates alone.
        let plain = weight_count == 0 && !lit_enabled && texgen == 0;
        let shade_in_mesh = |mesh: &Mesh, buf: &[u8], j: usize| -> Result<Shade, i32> {
            if !plain {
                let mut raw = fetched_in_mesh(buf, j).ok_or(-3)?;
                if let Some(&[position, normal]) = mesh.skinned.get(j) { (raw.position, raw.normal) = (position, raw.normal.map(|_| normal)); }
                return shade(&raw)
            }
            let s = &buf[j*v_stride..][..v_stride];
            let short = |at: usize| s.get(at..).and_then(|s| s.first_chunk::<2>()).map(|&b| u16::from_le_bytes(b)).ok_or(-3);
            let word = |at: usize| s.get(at..).and_then(|s| s.first_chunk::<4>()).map(|&b| u32::from_le_bytes(b)).ok_or(-3);
            let texcoord = match v_layout.texcoord_offset {
                None => carried.texcoord,
                Some(at) => {
                    let at = at as usize;
                    match f.0 & 3 {
                        1 => { let v = short(at)?; [f32::from(v as u8)*v_uv_scale, f32::from((v >> 8) as u8)*v_uv_scale] }
                        2 => { let v = word(at)?; [f32::from(v as u16)*v_uv_scale, f32::from((v >> 16) as u16)*v_uv_scale] }
                        _ => [f32::from_bits(word(at)?), f32::from_bits(word(at + 4)?)].map(|v| v*v_uv_scale),
                    }
                }
            };
            let color = match v_layout.color_offset {
                None => mat_color,
                Some(at) if (f.0 >> 2) & 7 == 7 => word(at as usize)?,
                Some(at) => narrow_color(f, short(at as usize)?),
            };
            let fog = if fog { fog_of(position(buf, j).ok_or(-3)?) } else { 1.0 };
            Ok(Shade { color, specular: 0, uv: scaled_uv(texcoord), q: 1.0, fog })
        };
        if let Some((mesh, _, buf, four)) = &mut mesh {
            let n = buf.len()/v_stride;
            for from in (0..n).step_by(4) {
                let mut at = [[0.0f32; 4]; 3];
                let mut read = [true; 4];
                for i in 0..4.min(n - from) {
                    match placed(mesh, buf, from + i) { Some(p) => for k in 0..3 { at[k][i] = p[k]; }, None => read[i] = false }
                }
                let mut placed = four.place(at, depth_clip_off);
                place.move_all(at, &mut placed);
                let (vertices, r, flags) = (&mut mesh.vertices[from..from+4], &mut mesh.r[from..from+4], &mut mesh.flags[from..from+4]);
                r.copy_from_slice(&placed.r);
                for i in 0..4 {
                    let v = &mut vertices[i];
                    (v.x, v.y, v.z, v.w) = (placed.x[i], placed.y[i], placed.z[i], placed.w[i]);
                    let careful = if placed.plain[i] != 0 && read[i] { 0 } else { Mesh::CAREFUL };
                    flags[i] = careful | if read[i] { placed.outside[i] as u8 } else { 0 };
                }
            }
        }
        // The exceptional edges of very tall triangles are only looked for in
        // draws that may have them (`TallEdges`).
        let tall = !textured && !fog && !second;
        let in_order = mesh.is_some();
        // How a triangle of a mesh reads the buffer it samples: past its end,
        // which only memory has, and past the texture's edge, which the quick
        // programs cannot repeat. A draw is only of those that do the same, or
        // one of them would decide for all.
        let reads = |v: [&Vertex; 3]| frame_source.map_or(0, |(_,_,_,w,h)| {
            let edge = |t: f32| !(0.0..=1.0).contains(&t);
            u8::from(past_buffer(v.into_iter(), (tw,th), (w,h), tex_wrap_reg))
                | u8::from(tex_wrap_reg & 0x101 != 0x101 && v.iter().any(|v| edge(v.u/v.q) || edge(v.v/v.q))) << 1
        });
        let mut reading = 0;
        let nodes = &mut self.scratch.nodes;
        // Which vertex each node is: its index, or its place in a list that
        // has none.
        let mut keys = [0u32; 6];
        let mut get_cached = |mem: &mut _, i: u32, idx: u32, out: &mut Node| -> Result<(), i32> {
            if !use_vcache { return get_into(mem, i, out); }
            let slot = (idx as usize) & 63;
            if vcache_keys[slot] != idx {
                vcache_keys[slot] = u32::MAX;
                get_into(mem, i, &mut vcache_vals[slot])?;
                vcache_keys[slot] = idx;
            }
            *out = vcache_vals[slot];
            Ok(())
        };
        let index = |mem: &mut _, i: u32| -> Result<u32, i32> {
            if !use_vcache { return Ok(i); }
            if let Some(indices) = bulk_indices { return held_index(indices, i).ok_or(-3) }
            Ok(match idx_fmt {
                IndexFormat::U8 => u32::from(PspMemory::read_u8(mem, ge.index_address + i).ok_or(-3)?),
                IndexFormat::U16 => u32::from(PspMemory::read_u16(mem, ge.index_address + 2 * i).ok_or(-3)?),
                _ => u32::from(PspMemory::read_u16(mem, ge.index_address + 4 * i).ok_or(-3)?)
                    | u32::from(PspMemory::read_u16(mem, ge.index_address + 4 * i + 2).ok_or(-3)?) << 16,
            })
        };
        let (mut n, mut named) = (0, 0);
        let z_range = |z: f32| {
            let depth = (z * DEPTHS) as u32;
            through || (minz..=maxz).contains(&depth)
        };
        if prim < 3 {
            let sc = (left as i32, top as i32, right as i32, bottom as i32);
            let mut result = Ok(());
            let mut quad = |x: i32, y: i32, r: i32, b: i32, v: Vertex| {
                if result.is_err() || !z_range(v.z) { return; }
                let at = |x: i32, y: i32| Vertex { x: x as f32, y: y as f32, ..v };
                batch[n..n+6].copy_from_slice(&[at(x,y), at(r,y), at(x,b), at(r,y), at(r,b), at(x,b)]);
                n += 6;
                if n == batch.len() { result = submit(&batch[..], &[], NO_ORDER, None); n = 0; }
            };
            let clip = transformed && clip_enabled;
            let drawn = |v: &Vertex, c: &geclip::Corner| v.z >= 0.0 &&
                (!transformed || c.v.w > 0.0 && viewport.in_range(&c.v));
            for i in 0..if prim == 2 { count - 1 } else { groups } {
                let (a, ca) = get(mem, i * step)?;
                if prim == 0 {
                    if transformed && ca.outside() != 0 || !drawn(&a, &ca) { continue; }
                    let (x, y) = (line::subpixel(a.x), line::subpixel(a.y));
                    let (px, py) = line::point_pixel(x, y);
                    if px >= sc.0 && px <= sc.2 && py >= sc.1 && py <= sc.3 { quad(px, py, px+1, py+1, a); }
                } else {
                    let (b, cb) = get(mem, i * step + 1)?;
                    if transformed && ca.outside() & cb.outside() != 0 { continue; }
                    // With depth clip on, the part past the near plane is cut
                    // off before anything else is asked of the ends.
                    let (a, b) = if clip && !(ca.v.visible() && cb.v.visible()) {
                        let Some((p, q)) = geclip::cut_line(&ca, &cb) else { continue };
                        let end = |c: &geclip::Corner| Vertex { q: c.q, specular: c.specular, ..screen(&c.v) };
                        let ends = (end(&p), end(&q));
                        if !drawn(&ends.0, &p) || !drawn(&ends.1, &q) { continue; }
                        ends
                    } else {
                        if !drawn(&a, &ca) || !drawn(&b, &cb) { continue; }
                        (a, b)
                    };
                    let (x, y) = (line::subpixel(a.x), line::subpixel(a.y));
                    let (u, v) = (line::subpixel(b.x), line::subpixel(b.y));
                    let smooth = shade_smooth && a.rgba != b.rgba;
                    let aa = ge.used(0x25) != 0;
                    let walks = textured && (a.u != b.u || a.v != b.v);
                    if !smooth && a.z == b.z && !aa && !walks {
                        line::line_runs(x, y, u, v, sc, &mut |run| {
                            let (l, t, r, d) = run.rect(); quad(l, t, r, d, b);
                        });
                    } else {
                        // PPSSPP Rasterizer.cpp LineFixedAt and GEMath.cpp
                        // GELineCoverageAlpha: shared 14-bit fixed gradient.
                        let xm = (u - x).abs() > (v - y).abs();
                        let (start, end, minor, delta) = if xm { (x, u, y, v - y) } else { (y, v, x, u - x) };
                        if start == end { continue; }
                        let (q, e) = ge_math::setup_recip((end - start).unsigned_abs());
                        let slope = |d: i64| (d * q) >> (e + 2);
                        // Transformed, s, t and q walk the line over w, as
                        // integers like a triangle's, and are divided at every
                        // pixel (PPSSPP Rasterizer.cpp ComputeLineUV).
                        let over_w = if walks && !through { line_stq(&a, &b) } else { None };
                        line::line_pixels(x, y, u, v, sc, &mut |px, py, _| {
                            let (major, cross) = if xm { (px, py) } else { (py, px) };
                            let walk = (major as i64 * 16 + 8 - start) * (end - start).signum();
                            let mix = |a: i64, b: i64| a + ((slope(b - a) * walk) >> 14);
                            let mut rgba = if smooth { u32::from_le_bytes(core::array::from_fn(|j| mix(a.rgba.to_le_bytes()[j] as i64, b.rgba.to_le_bytes()[j] as i64).clamp(0, 255) as u8)) } else { b.rgba };
                            let distance = 16 * (cross as i64 * 16 + 8 - minor) + ((slope(-16 * delta) * walk) >> 14);
                            if aa {
                                rgba = (rgba & 0xffffff) | (((128 - distance.abs()).max(0) as u32) << 24);
                            }
                            let z = mix((a.z * DEPTHS) as i64, (b.z * DEPTHS) as i64).clamp(0, 65535) as f32 / DEPTHS;
                            // A texture coordinate walks the line with the
                            // same gradient the colour and the depth do: the
                            // fraction of the way along, as that gradient
                            // quantizes it.
                            let fraction = ((slope(1 << 14) * walk) >> 14) as f32 / 16384.0;
                            let lerp = |p: f32, q: f32| p + (q - p) * fraction;
                            let (u, v, q) = if aa && textured {
                                let step = if distance < 0 { 1.0 } else { -1.0 };
                                let (sx, sy) = if xm { (px as f32 + 0.5, py as f32 + 0.5 + step) } else { (px as f32 + 0.5 + step, py as f32 + 0.5) };
                                let (col, row) = frame_source.map_or((0.0, 0.0), |(_, r, c, _, _)| (c as f32, r as f32));
                                ((sx - col) / tw as f32, (sy - row) / th as f32, 1.0)
                            } else {
                                if let Some(ends) = over_w {
                                    let (u, v) = divided(ends.map(|(from, to, scale)| mix(from, to) as f64 * scale));
                                    quad(px, py, px+1, py+1, Vertex { rgba, z, u, v, q: 1.0, ..b });
                                    return;
                                }
                                let (u, v) = if walks { (lerp(a.u, b.u), lerp(a.v, b.v)) } else { (b.u, b.v) };
                                (u, v, b.q)
                            };
                            quad(px, py, px+1, py+1, Vertex { rgba, z, u, v, q, ..b });
                        });
                    }
                }
            }
            result?;
            if n != 0 { submit(&batch[..n], &[], NO_ORDER, None)?; }
            drop(submit);
            self.texture_dirty = texture_dirty.get();
            return Ok(0);
        }
        let mut wrote_target = false;
        let linear = ge.used(0xc6) >> 8 & 1 != 0;
        let together = quick && textured && !clear && frame_source.is_none() && vram_overlap.is_none();
        let flat = !shade_smooth || clear;
        let clip = transformed && clip_enabled;
        // The nodes the last triangle's corners are in. A strip and a fan go on
        // from two of them; a list that repeats a corner of the triangle before,
        // as one of quads does, finds it there.
        let mut at = [0usize, 1, 2];
        let mut follow = [0usize, 1];
        for i in 0..groups {
            if prim == 6 {
                let (a, ca) = get(mem, i * step)?;
                let (b, cb) = get(mem, i * step + 1)?;
                if !z_range(b.z) { continue; }
                if a.z<0.0 || b.z<0.0 || transformed && (ca.v.w<=0.0 || cb.v.w<=0.0 ||
                    ca.outside()&cb.outside()!=0 ||
                    !viewport.in_range(&ca.v) || !viewport.in_range(&cb.v)) { continue; }
                // Where its corners differ in fog a sprite is two halves,
                // and each has the fog of the corner farther from it
                // (ppsspp-ref Clipper.cpp ProcessRect).
                let split = transformed && (a.fog-b.fog).abs()>0.5/255.0;
                let halves = if split {
                    let (from,to)=(line::subpixel(a.x),line::subpixel(b.x));
                    let x=(from+(to-from)/2) as f32/16.0;
                    let u=a.u+(b.u-a.u)/2.0;
                    [(a,Vertex{x,u,..b}),(Vertex{x,y:a.y,u,v:a.v,..b},Vertex{fog:a.fog,..b})]
                } else { [(a,b);2] };
                for (a,b) in &halves[..1+split as usize] {
                let (a,b)=(*a,*b);
                if projective {
                    // Drawn as triangles, whose q belongs to the corners: the
                    // one a corner shares its x with, and the other way round
                    // when the sprite is turned (AddTriangleRect).
                    let turned=(a.x<b.x)!=(a.y<b.y);
                    let (p,q)=if turned { (b,a) } else { (a,b) };
                    let p=Vertex{x:a.x,y:a.y,u:p.u,v:p.v,q:p.q,..b};
                    let q=Vertex{x:b.x,y:b.y,u:q.u,v:q.v,q:q.q,..b};
                    let low=Vertex{x:a.x,y:b.y,u:a.u,v:b.v,q:a.q,..b};
                    let high=Vertex{x:b.x,y:a.y,u:b.u,v:a.v,q:b.q,..b};
                    submit(&[p,high,low,high,q,low],&[], NO_ORDER, None)?;
                    continue;
                }
                let x0 = a.x.min(b.x).max(f32::from(left));
                let x1 = a.x.max(b.x).min(f32::from(right) + 1.0);
                let y0 = a.y.min(b.y).max(f32::from(top));
                let y1 = a.y.max(b.y).min(f32::from(bottom) + 1.0);
                if x0 >= x1 || y0 >= y1 { continue; }
                let uv=|x,y| if textured { (a.u+(b.u-a.u)*((x-a.x)/(b.x-a.x)),a.v+(b.v-a.v)*((y-a.y)/(b.y-a.y))) } else { (0.,0.) };
                let (u0,v0)=uv(x0,y0);
                let (u1,v1)=uv(x1,y1);
                // A sprite's first column is the one a pixel's center or a
                // sixteenth more into it, where a triangle's is up to the
                // center (PPSSPP RasterizerRectangle.cpp, gpu/probe exp30).
                let x0 = if line::subpixel(x0)&15 == 9 { x0-0.125 } else { x0 };
                let tl = Vertex { x: x0, y: y0, u:u0, v:v0, ..b };
                let tr = Vertex { x: x1, y: y0, u:u1, v:v0, ..b };
                let bl = Vertex { x: x0, y: y1, u:u0, v:v1, ..b };
                let br = Vertex { x: x1, y: y1, u:u1, v:v1, ..b };
                if textured {
                    // Where the sampler mixes texels, one on the screen has its
                    // coordinates as they are: the GE's own rounding is far
                    // less than what the mixing changes. (One that is turned
                    // has them the other way round.)
                    if together && linear && !through && (a.x < b.x) == (a.y < b.y) && in_range(&[tl, br]) {
                        let (u0, _) = uv(x0, y0);
                        let (tl, bl) = (Vertex { u: u0, ..tl }, Vertex { u: u0, ..bl });
                        batch[n..n+6].copy_from_slice(&[tl, tr, bl, tr, br, bl]);
                        n += 6;
                        wrote_target = true;
                        if n == batch.len() { submit(&batch[..], &[], NO_ORDER, None)?; n = 0; }
                        continue;
                    }
                    let parts = sprite_uv_planes(&a, &b, through, tw, th);
                    // The quick programs need nothing of a sprite's own: all
                    // that read the same texels from memory are one draw.
                    if together && in_range(&[tl, br]) {
                        let corners = [tl, tr, bl, tr, br, bl];
                        let planes = parts.map_or([[0.0; 4]; 6], |parts| parts.0);
                        if let Some(shift) = if linear { Some([0.0; 2]) } else { to_texel_centers(&corners, &planes, through, tw, th) } {
                            for (to, from) in batch[n..n+6].iter_mut().zip(&corners) { *to = on_planes(from, &planes, through, shift); }
                            n += 6;
                            wrote_target = true;
                            if n == batch.len() { submit(&batch[..], &[], NO_ORDER, None)?; n = 0; }
                            continue;
                        }
                    }
                    let sprite_planes = Some(parts.unwrap_or(([[0.0; 4]; 6], 0.0)));
                    if n != 0 { submit(&batch[..n], &batch_r[..n], NO_ORDER, None)?; n = 0; }
                    // Case A: Direct cache-sized (<= 8 KiB) self-sampled
                    // sprite. On real PSP hardware, each 8-row texture cache
                    // band fills lazily on first read, so a top-to-bottom draw
                    // shifting downward sees rows already written into earlier
                    // bands once it crosses an 8-row texel boundary.
                    if let Some((buf, src_row, _, _, _)) = frame_source {
                        let bpp = if buf.format == 3 { 4u32 } else { 2 };
                        let cache_sized = tw.saturating_mul(th).saturating_mul(bpp) <= 8192;
                        let same_buf = buf.address == target.address && buf.stride == target.stride && buf.format == target.format;
                        if through && point_filter && cache_sized && same_buf && y1 > y0 && v1 > v0 {
                            let (tv0, tv1) = (v0 * th as f32, v1 * th as f32);
                            let mut cuts: [(f32, f32); 64] = [(0.0, 0.0); 64];
                            let mut ncuts = 0usize;
                            let k_start = ge_math::floor(tv0.max(0.0) / 8.0) as u32 + 1;
                            // Beyond the declared texture there are no new bands.
                            // Limit the scan even for extreme through-mode UVs.
                            let k_end = (-ge_math::floor(-tv1.min(th as f32) / 8.0)) as u32;
                            for k in k_start..k_end {
                                let band_v = (k * 8) as f32;
                                if band_v <= tv0 || band_v >= tv1 { continue }
                                let mut y_at = y0 + (y1 - y0) * ((band_v - tv0) / (tv1 - tv0));
                                let y_round = ge_math::floor(y_at + 0.5);
                                if (y_at - y_round).abs() < 1e-3 { y_at = y_round; }
                                let src_y = src_row as f32 + band_v;
                                if y_at > src_y && y0 <= src_y && y_at > y0 + 1e-4 && y_at < y1 - 1e-4 {
                                    if ncuts < cuts.len() {
                                        cuts[ncuts] = (y_at, band_v / th as f32);
                                        ncuts += 1;
                                    }
                                }
                            }
                            if ncuts > 0 {
                                let (mut py, mut pv) = (y0, v0);
                                for &(cy, cv) in &cuts[..ncuts] {
                                    let p0 = Vertex { x: x0, y: py, u: u0, v: pv, ..b };
                                    let p1 = Vertex { x: x1, y: py, u: u1, v: pv, ..b };
                                    let p2 = Vertex { x: x0, y: cy, u: u0, v: cv, ..b };
                                    let p3 = Vertex { x: x1, y: cy, u: u1, v: cv, ..b };
                                    submit(&[p0, p1, p2, p1, p3, p2], &[], NO_ORDER, sprite_planes)?;
                                    (py, pv) = (cy, cv);
                                }
                                let p0 = Vertex { x: x0, y: py, u: u0, v: pv, ..b };
                                let p1 = Vertex { x: x1, y: py, u: u1, v: pv, ..b };
                                let p2 = Vertex { x: x0, y: y1, u: u0, v: v1, ..b };
                                let p3 = Vertex { x: x1, y: y1, u: u1, v: v1, ..b };
                                submit(&[p0, p1, p2, p1, p3, p2], &[], NO_ORDER, sprite_planes)?;
                                wrote_target = true;
                                continue;
                            }
                        }
                    }
                    // Case B: Memory-decoded linear VRAM texture (including
                    // mirrored depth views) overlapping the render target.
                    // Split into contiguous non-overlapping / overlapping row
                    // runs and re-decode when an overlapping run executes
                    // after earlier writes in the same primitive.
                    if let Some((tex_addr, row_bytes, span_bytes, th_lim, clamp_v, target_lo, target_hi, layout)) = vram_overlap {
                        let y_start = (ge_math::floor(y0) as i32).max(top as i32);
                        let y_end = ((-ge_math::floor(-y1)) as i32).min(bottom as i32 + 1);
                        if y_end > y_start && y1 > y0 {
                            let sample_row = |y: i32| -> u32 {
                                let tv = (v0 + (v1 - v0) * ((y as f32 + 0.5 - y0) / (y1 - y0))) * th as f32;
                                let r = if clamp_v {
                                    (ge_math::floor(tv) as i32).clamp(0, th_lim as i32 - 1) as u32
                                } else {
                                    (ge_math::floor(tv) as i32).rem_euclid(th_lim as i32) as u32
                                };
                                r
                            };
                            let row_overlaps = |row: u32| -> bool {
                                let row_addr = (tex_addr & !0x1f_ffff) | (tex_addr.wrapping_add(row.saturating_mul(row_bytes)) & 0x1f_ffff);
                                Vram::overlaps_physical_with(layout, row_addr, span_bytes, target_lo, target_hi)
                            };
                            let mut cur_overlap = row_overlaps(sample_row(y_start));
                            let mut has_split = false;
                            let mut run_y0 = y0;
                            for y in (y_start + 1)..y_end {
                                let ov = row_overlaps(sample_row(y));
                                if ov != cur_overlap {
                                    has_split = true;
                                    let ry1 = (y as f32).clamp(y0, y1);
                                    if ry1 > run_y0 {
                                        if cur_overlap && wrote_target {
                                            invalidate_next.set(Some((target_lo, target_hi)));
                                        }
                                        let rv0 = v0 + (v1 - v0) * ((run_y0 - y0) / (y1 - y0));
                                        let rv1 = v0 + (v1 - v0) * ((ry1 - y0) / (y1 - y0));
                                        let p0 = Vertex { x: x0, y: run_y0, u: u0, v: rv0, ..b };
                                        let p1 = Vertex { x: x1, y: run_y0, u: u1, v: rv0, ..b };
                                        let p2 = Vertex { x: x0, y: ry1, u: u0, v: rv1, ..b };
                                        let p3 = Vertex { x: x1, y: ry1, u: u1, v: rv1, ..b };
                                        submit(&[p0, p1, p2, p1, p3, p2], &[], NO_ORDER, sprite_planes)?;
                                        wrote_target = true;
                                        run_y0 = ry1;
                                    }
                                    cur_overlap = ov;
                                }
                            }
                            if has_split || (cur_overlap && wrote_target) {
                                if y1 > run_y0 {
                                    if cur_overlap && wrote_target {
                                        invalidate_next.set(Some((target_lo, target_hi)));
                                    }
                                    let rv0 = v0 + (v1 - v0) * ((run_y0 - y0) / (y1 - y0));
                                    let p0 = Vertex { x: x0, y: run_y0, u: u0, v: rv0, ..b };
                                    let p1 = Vertex { x: x1, y: run_y0, u: u1, v: rv0, ..b };
                                    let p2 = Vertex { x: x0, y: y1, u: u0, v: v1, ..b };
                                    let p3 = Vertex { x: x1, y: y1, u: u1, v: v1, ..b };
                                    submit(&[p0, p1, p2, p1, p3, p2], &[], NO_ORDER, sprite_planes)?;
                                    wrote_target = true;
                                }
                                continue;
                            }
                        }
                    }
                    submit(&[tl, tr, bl, tr, br, bl], &[], NO_ORDER, sprite_planes)?;
                    wrote_target = true;
                    continue;
                }
                batch[n..n+6].copy_from_slice(&[tl, tr, bl, tr, br, bl]);
                n += 6;
                if n == batch.len() { submit(&batch[..], &batch_r[..], NO_ORDER, None)?; n = 0; }
                }
            } else {
                if let Some((mesh, first, buf, _)) = &mut mesh {
                    let corners = match prim { 3 => [3*i, 3*i+1, 3*i+2], 5 => [0, i+1, i+2], _ => [i + (i&1), i+1 - (i&1), i+2] };
                    let slots = match bulk_indices {
                        None => corners.map(|k| k as usize),
                        Some(indices) => corners.map(|k| held_index(indices, k).map_or(0, |at| (at - *first) as usize)),
                    };
                    let flags = slots.map(|k| mesh.flags[k]);
                    if flags[0] & flags[1] & flags[2] & Mesh::OUTSIDE != 0 { continue }
                    let ([a, b, c], careful) = (slots.map(|k| &mesh.vertices[k]), (flags[0] | flags[1] | flags[2]) & Mesh::CAREFUL != 0);
                    if !careful && !(tall && a.y.max(b.y).max(c.y) - a.y.min(b.y).min(c.y) >= 2047.0) {
                        if depth_range {
                            let (low, high) = ((a.z.min(b.z).min(c.z)*DEPTHS) as u32, (a.z.max(b.z).max(c.z)*DEPTHS) as u32);
                            if minz > maxz || high + 1 < minz || low > maxz + 1 || low == high && !(minz..=maxz).contains(&low) { continue }
                        }
                        if cull_enabled {
                            let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                            if area == 0.0 || (area > 0.0) != cull_ccw { continue }
                        }
                        // One the depth range may cut has uniforms of its own.
                        let alone = depth_range && !in_range_each(&[a, b, c]);
                        for (k, slot) in slots.into_iter().enumerate() {
                            if flags[k] & Mesh::DONE == 0 && mesh.flags[slot] & Mesh::DONE == 0 {
                                let Shade { color, specular, uv, q, fog } = shade_in_mesh(mesh, buf, slot)?;
                                let v = &mut mesh.vertices[slot];
                                (v.rgba, v.specular, v.u, v.v, v.q, v.fog) = (color, specular, uv[0], uv[1], q, fog);
                                mesh.flags[slot] |= Mesh::DONE;
                            }
                        }
                        let before = reading;
                        if frame_source.is_some() { reading = reads(slots.map(|k| &mesh.vertices[k])); }
                        if (alone || before != reading) && n != 0 || n + 3 > batch.len() || named + 3 > order.len() {
                            submit(&batch[..n], &[], (order.as_ptr(), named as u32), None)?;
                            (n, named) = (0, 0);
                        }
                        for slot in slots {
                            // A flat triangle's vertices have its colour, and
                            // are nobody else's.
                            let place = usize::from(mesh.places[slot]);
                            let place = if !flat && !alone && place < n && usize::from(owners[place]) == slot { place } else {
                                batch[n] = mesh.vertices[slot];
                                (owners[n], mesh.places[slot]) = (slot as u16, n as u8);
                                n += 1;
                                n - 1
                            };
                            order[named] = place as u16;
                            named += 1;
                        }
                        if flat {
                            let (rgba, specular) = (batch[n - 1].rgba, batch[n - 1].specular);
                            for v in &mut batch[n - 3..n - 1] { (v.rgba, v.specular) = (rgba, specular); }
                        }
                        if alone {
                            submit(&batch[..3], &slots.map(|k| mesh.r[k]), NO_ORDER, None)?;
                            (n, named) = (0, 0);
                        }
                        continue
                    }
                    for (k, corner) in corners.into_iter().enumerate() { get_into(mem, corner, &mut nodes[k])?; }
                    at = [0, 1, 2];
                } else if prim != 3 && i > 0 {
                    let new = (!(1u32 << follow[0] | 1 << follow[1])).trailing_zeros() as usize;
                    let idx = index(mem, i + 2)?;
                    get_cached(mem, i + 2, idx, &mut nodes[new])?;
                    at = if prim == 4 && i & 1 == 1 { [follow[1], follow[0], new] } else { [follow[0], follow[1], new] };
                    follow = if prim == 4 { [follow[1], new] } else { [follow[0], new] };
                } else {
                    let before = at;
                    let mut taken = if i > 0 { 1u32 << at[0] | 1 << at[1] | 1 << at[2] } else { 0 };
                    for k in 0..3 {
                        let vertex = i * step + k as u32;
                        let idx = index(mem, vertex)?;
                        let same = |&&slot: &&usize| if let (0, Some((_, buf))) = (index_size, bulk_vbuf) {
                            let bytes = |i: u32| &buf[i as usize * v_stride..][..v_stride];
                            same_bytes(bytes(keys[slot]), bytes(vertex))
                        } else { use_vcache && keys[slot] == idx };
                        at[k] = match if i > 0 { before.iter().find(same) } else { None } {
                            Some(&slot) => slot,
                            None => {
                                let slot = (!taken).trailing_zeros() as usize;
                                get_cached(mem, vertex, idx, &mut nodes[slot])?;
                                keys[slot] = idx;
                                slot
                            }
                        };
                        taken |= 1 << at[k];
                    }
                    follow = if prim == 4 { [at[1], at[2]] } else { [at[0], at[2]] };
                }
                let [a, b, c] = at.map(|slot| &nodes[slot]);
                let mut emit_tri = |tri: [&Vertex; 3], tr: [f32; 3]| -> Result<(), i32> {
                    if tri[0].z < 0.0 || tri[1].z < 0.0 || tri[2].z < 0.0 { return Ok(()); }
                    // MINZ/MAXZ are tested per fragment against the GE's fixed-point
                    // depth plane in pixel_f.cg; only cull triangles wholly outside
                    // the range here so perspective UVs and subpixel edges stay intact.
                    if depth_range {
                        if minz > maxz { return Ok(()); }
                        let zs = [(tri[0].z * DEPTHS) as u32, (tri[1].z * DEPTHS) as u32, (tri[2].z * DEPTHS) as u32];
                        let (z_lo, z_hi) = (zs[0].min(zs[1]).min(zs[2]), zs[0].max(zs[1]).max(zs[2]));
                        if z_hi.saturating_add(1) < minz || z_lo > maxz.saturating_add(1) { return Ok(()); }
                        if z_lo == z_hi && (z_lo < minz || z_lo > maxz) { return Ok(()); }
                    }
                    let [a, b, last] = tri;
                    if cull_enabled {
                        let area = (b.x - a.x) * (last.y - a.y) - (b.y - a.y) * (last.x - a.x);
                        if area == 0.0 || (area > 0.0) != cull_ccw { return Ok(()); }
                    }
                    // Very tall, flat triangles use one or two integer runs per
                    // visible row. This is the exceptional GE edge rule, not a
                    // general CPU rasterizer; ordinary triangles still go to GXM.
                    if !textured && !fog && !second && a.z == b.z && a.z == last.z &&
                        (flat || a.rgba == b.rgba && a.rgba == last.rgba) {
                        if let Some(tall) = TallEdges::of([*a, *b, *last]) {
                            for y in top..=bottom {
                                for (x0, x1) in tall.runs(y.into(), left.into(), right.into()) {
                                    if x0 >= x1 { continue; }
                                    let at = |x: i64, y: u16| Vertex { x: x as f32, y: y as f32, rgba: if flat { c.v.rgba } else { a.rgba }, ..*a };
                                    let (p, q, r, s) = (at(x0, y), at(x1, y), at(x0, y+1), at(x1, y+1));
                                    if n + 6 > batch.len() || in_order && named + 6 > order.len() {
                                        submit(&batch[..n], &batch_r[..n], (order.as_ptr(), named as u32), None)?;
                                        (n, named) = (0, 0);
                                    }
                                    batch[n..n+6].copy_from_slice(&[p, q, r, q, s, r]);
                                    if in_order { put_in_order(order, owners, &mut named, n..n + 6); }
                                    n += 6;
                                }
                            }
                            return Ok(());
                        }
                    }
                    let alone = in_order && depth_range && !in_range_each(&tri);
                    let before = reading;
                    if in_order && frame_source.is_some() { reading = reads(tri); }
                    if n + 3 > batch.len() || in_order && named + 3 > order.len() || (alone || before != reading) && n != 0 {
                        submit(&batch[..n], &batch_r[..n], (order.as_ptr(), named as u32), None)?;
                        (n, named) = (0, 0);
                    }
                    for k in 0..3 {
                        batch[n + k] = *tri[k];
                        batch_r[n + k] = tr[k];
                        if flat { (batch[n + k].rgba, batch[n + k].specular) = (c.v.rgba, c.v.specular); }
                    }
                    if alone { return submit(&batch[..3], &batch_r[..3], NO_ORDER, None); }
                    if in_order { put_in_order(order, owners, &mut named, n..n + 3); }
                    n += 3;
                    Ok(())
                };
                // (One past the near plane may be cut off below.)
                if [a, b, c].iter().any(|n| n.v.z < 0.0 && !(clip && !n.c.v.visible())) { continue; }
                let whole = ([&a.v, &b.v, &c.v], [a.r, b.r, c.r]);
                if !transformed {
                    emit_tri(whole.0, whole.1)?;
                } else {
                    if a.outside & b.outside & c.outside != 0 { continue; }
                    let all_in_range = a.in_range && b.in_range && c.in_range;
                    if clip {
                        if all_in_range && [a, b, c].iter().all(|n| n.c.v.visible()) {
                            emit_tri(whole.0, whole.1)?;
                        } else {
                            let corners = [a.c, b.c, c.c];
                            let mut cut = [a.c; 6];
                            let used = geclip::cut(&corners, &viewport, &mut cut);
                            let mut pieces = [a.v; 6];
                            let mut piece_r = [0.0f32; 6];
                            for k in 0..used {
                                let (mut vx, rk) = screen_r(&cut[k].v);
                                // One that the cut left as it was.
                                let at = |v: &ClipVertex| [v.x, v.y, v.z, v.w].map(f32::to_bits);
                                if let Some(was) = [a, b, c].iter().find(|n| at(&n.c.v) == at(&cut[k].v)) { [vx.x, vx.y, vx.z] = [was.v.x, was.v.y, was.v.z]; }
                                pieces[k] = Vertex { q: cut[k].q, specular: cut[k].specular, ..vx };
                                piece_r[k] = rk;
                            }
                            for ti in (0..used).step_by(3) {
                                emit_tri([&pieces[ti], &pieces[ti + 1], &pieces[ti + 2]], [piece_r[ti], piece_r[ti + 1], piece_r[ti + 2]])?;
                            }
                        }
                    } else if all_in_range && [a, b, c].iter().all(|n| n.c.v.w > 0.0) {
                        emit_tri(whole.0, whole.1)?;
                    }
                }
            }
        }
        if n != 0 {
            submit(&batch[..n], &batch_r[..n], (order.as_ptr(), named as u32), None)?;
        }
        drop(submit);
        self.texture_dirty = texture_dirty.get();
        Ok(0)
    }
}

/// PPSSPP Software/Rasterizer.cpp: exp131–135, the PSP's long edge
/// evaluates the outside pixel of each four-wide span at the other end.
struct TallEdges { eq: [(i64,i64,i64);3], snap: Option<usize> }
impl TallEdges {
    fn of(v: [Vertex;3]) -> Option<Self> {
        let mut p=v.map(|v| (line::subpixel(v.x),line::subpixel(v.y)));
        let min=(0..3).min_by_key(|&i| p[i].1).unwrap();
        let max=(0..3).max_by_key(|&i| (p[i].1,-p[i].0)).unwrap();
        let height=p[max].1-p[min].1;
        // GXM's long-edge stepping loses precision on physical Vita even
        // before the PSP's four-pixel rule activates. Keep its usual fast
        // triangle path for the rest, including all ordinary screen draws.
        if height<=2048*16 { return None }
        let area=(p[1].0-p[0].0)*(p[2].1-p[0].1)-(p[1].1-p[0].1)*(p[2].0-p[0].0);
        if area==0 { return None }
        let third=3-min-max;
        if area<0 { p.swap(1,2); }
        let long=if area<0 && third!=0 {3-third} else {third};
        let eq=core::array::from_fn(|i| {
            let (a,b)=(p[(i+1)%3],p[(i+2)%3]);
            let (dx,dy)=(b.0-a.0,b.1-a.1);
            let bias=if dy<0 || dy==0 && dx>0 {0} else {1};
            (-16*dy,16*dx,dx*(8-a.1)-dy*(8-a.0)-bias)
        });
        Some(Self {eq,snap:(3*height>1<<17).then_some(long)})
    }

    fn runs(&self, y:i64, left:i64, right:i64) -> [(i64,i64);2] {
        let interval=|a:i64,b:i64,c:i64| {
            let v=b*y+c;
            if a>0 { (-(v.div_euclid(a)),i64::MAX) }
            else if a<0 { (i64::MIN,v.div_euclid(-a)) }
            else if v<0 { (1,0) }
            else { (i64::MIN,i64::MAX) }
        };
        let (mut lo,mut hi)=(left,right);
        for (i,(a,b,c)) in self.eq.into_iter().enumerate() {
            if self.snap==Some(i) { continue }
            let (l,h)=interval(a,b,c);
            lo=lo.max(l); hi=hi.min(h);
        }
        if lo>hi { return [(0,0);2] }
        let Some(long)=self.snap else { return [(lo,hi+1),(0,0)] };
        let (a,b,c)=self.eq[long];
        let (l,h)=interval(a,b,c);
        let x=if a>0 {l&!3} else {h|3};
        let extra=if a!=0 && x>=lo && x<=hi && !(l..=h).contains(&x) { (x,x+1) } else {(0,0)};
        [(lo.max(l),hi.min(h)+1),extra]
    }
}

/// How much of a vertex's own colour its fog leaves, from its depth in view
/// space. The registers may hold infinity or NaN. The GE has neither and takes
/// them for very large numbers, so then the signs decide (PPSSPP
/// GPU/Software/TransformUnit.cpp; a PSP draws Ghost in the Shell's briefing
/// model solid black this way).
fn fog_factor(z:f32,end:f32,slope:f32) -> f32 {
    let f=if !end.is_finite() {
        if slope==0.0 || end.is_sign_negative()!=slope.is_sign_negative() {0.0} else {1.0}
    } else {
        let slope=if slope.is_finite() {slope}
            else if slope.is_sign_negative() {-262144.0} else {262144.0};
        let sum=ge_math::truncate24(ge_math::add(z,end));
        ge_math::product_to_f24(sum as f64*slope as f64)
    };
    nativeres_core::transform::ge_fog_factor(f)
}

// Translated from PPSSPP GPU/Software/Rasterizer.cpp ComputePlane, FixedPlane
// and SharedShift. One component of a texture coordinate plane, split so a
// float32 shader reproduces floor((base + kx*x + ky*y) / 2^14) exactly:
// the whole pixel steps separately from the remainders, which stay below
// 2^24 over a 480x272 frame. It starts at the triangle's first pixel
// (`first_pixel`), since one seen from its edge is far too steep for numbers
// that fit the whole frame. `post` is an extra power-of-two scale.
/// `f * 2^e` using exponent bit manipulation on normal floats.
#[inline(always)]
fn scale_pow2_f32(f: f32, e: i32) -> f32 {
    let bits = f.to_bits();
    let field = ((bits >> 23) & 0xff) as i32;
    if field == 0 || field == 255 || field + e < 1 || field + e > 254 {
        return (f as f64 * ge_math::pow2(e.clamp(-1022, 1023))) as f32;
    }
    f32::from_bits(bits.wrapping_add((e as u32) << 23))
}

/// Bit-exact `ge_math::recip` without `f64` math on normal inputs.
#[inline(always)]
fn recip_fast(w: f32) -> f32 {
    let bits = w.to_bits();
    let i = (bits >> 8) & 0x7fff;
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let (b, m) = ge_math::RECIP[(i >> 8) as usize];
    let q = (64 * b + 63 + m * (i & 255) as i32) >> 7;
    let r = scale_pow2_f32(q as f32, -16 - e);
    if bits & 0x8000_0000 != 0 { -r } else { r }
}

/// Bit-exact `ge_math::product_to_f24(f64::from(a) * f64::from(b))` without `f64`
/// on normal inputs.
#[inline(always)]
fn product_to_f24_fast(a: f32, b: f32) -> f32 {
    let (ba, bb) = (a.to_bits(), b.to_bits());
    let (ea, eb) = (((ba >> 23) & 0xff) as i32, ((bb >> 23) & 0xff) as i32);
    if ea == 0 || eb == 0 || ea == 255 || eb == 255 {
        return ge_math::product_to_f24(f64::from(a) * f64::from(b));
    }
    let ma = u64::from((ba & 0x007f_ffff) | 0x0080_0000);
    let mb = u64::from((bb & 0x007f_ffff) | 0x0080_0000);
    let prod = ma * mb;
    let shift = (prod >> 47) as i32;
    let exp = ea + eb - 127 + shift;
    if exp <= 0 || exp >= 255 {
        return ge_math::product_to_f24(f64::from(a) * f64::from(b));
    }
    let m15 = ((prod >> (31 + shift)) as u32) & 0x7fff;
    f32::from_bits(((ba ^ bb) & 0x8000_0000) | ((exp as u32) << 23) | (m15 << 8))
}

/// Bit-exact `line::subpixel` using `i32` arithmetic (avoids `__aeabi_f2lz` on 32-bit ARM).
#[inline(always)]
fn subpixel_i32(pixels: f32) -> i32 {
    floor_16(pixels.clamp(-1_048_576.0, 1_048_576.0))
}
/// The same for coordinates that are not far off the screen.
#[inline(always)]
fn floor_16(pixels: f32) -> i32 {
    let scaled = pixels * 16.0;
    let truncated = scaled as i32;
    if (truncated as f32) > scaled { truncated.saturating_sub(1) } else { truncated }
}

fn affine(a: &[f32; 12]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for c in 0..3 { for k in 0..4 { out[k * 4 + c] = a[k * 3 + c]; } }
    out[15] = 1.0;
    out
}

/// `apart`: the view and the projection as `gesimd::Matrix::of` has them.
fn transform_matrices(world: &[f32; 12], view: &[f32; 12], projection: &[f32; 16], apart: &[Option<gesimd::Matrix>; 2]) -> ([f32; 16], [f32; 16]) {
    // GE multiplication truncates at every matrix product. A cached
    // view × projection changes results by regrouping the operands.
    let world_view = apart[0].as_ref().and_then(|m| m.combined(&affine(world)))
        .unwrap_or_else(|| combine_affine_fast(world, &affine(view)));
    let combined = apart[1].as_ref().and_then(|m| m.combined(&world_view))
        .unwrap_or_else(|| ge_math::combine(&world_view, projection));
    (combined, world_view)
}

/// Bit-exact `ge_math::combine(&affine(a), b)` using 32-bit integer row sums
/// on float24 inputs (falls back to `ge_math::combine` on non-f24/extreme values).
#[inline]
fn combine_affine_fast(a: &[f32; 12], b: &[f32; 16]) -> [f32; 16] {
    #[inline(always)]
    fn row_sum_f24(t: &[(i32, i32)], count: usize) -> Option<f32> {
        let mut top = i32::MIN;
        for &(mant, lsb) in &t[..count] {
            if lsb == i32::MAX { return None; }
            if mant != 0 { top = top.max(lsb); }
        }
        if top == i32::MIN { return Some(0.0); }
        let mut sum = 0i32;
        for &(mant, lsb) in &t[..count] {
            if mant == 0 { continue; }
            let shift = top - lsb;
            if shift < 32 {
                sum += if mant < 0 { -((-mant) >> shift) } else { mant >> shift };
            }
        }
        if sum == 0 { return Some(0.0); }
        let mag = sum.unsigned_abs();
        let len = (32 - mag.leading_zeros() as i32).clamp(1, 24);
        let exp = top + len - 1 + 127;
        if exp <= 0 || exp >= 255 { return None; }
        let m16 = if len > 16 { mag >> (len - 16) } else { mag << (16 - len) };
        let sign = if sum < 0 { 0x8000_0000u32 } else { 0 };
        Some(f32::from_bits(sign | ((exp as u32) << 23) | ((m16 & 0x7fff) << 8)))
    }
    #[inline(always)]
    fn prod_f24(x: f32, y: f32) -> (i32, i32) {
        let (bx, by) = (x.to_bits(), y.to_bits());
        if ((bx | by) & 0xff) != 0 { return (0, i32::MAX); }
        let (ex, ey) = (((bx >> 23) & 0xff) as i32, ((by >> 23) & 0xff) as i32);
        if ex == 0 || ey == 0 { return (0, i32::MIN); }
        if ex == 255 || ey == 255 { return (0, i32::MAX); }
        let (fx, fy) = (((bx >> 8) & 0x7fff) as i32, ((by >> 8) & 0x7fff) as i32);
        let mant = 32768 + fx + fy + ((fx * fy) >> 15);
        (if ((bx ^ by) & 0x8000_0000) != 0 { -mant } else { mant }, ex + ey - 269)
    }
    let mut out = [0.0f32; 16];
    let mut ok = true;
    for r in 0..3 {
        let (a0, a1, a2) = (a[r * 3], a[r * 3 + 1], a[r * 3 + 2]);
        for c in 0..4 {
            let t = [
                prod_f24(a0, b[c]),
                prod_f24(a1, b[4 + c]),
                prod_f24(a2, b[8 + c]),
            ];
            match row_sum_f24(&t, 3) {
                Some(v) => out[r * 4 + c] = v,
                None => { ok = false; break; }
            }
        }
        if !ok { break; }
    }
    if ok {
        let (a0, a1, a2) = (a[9], a[10], a[11]);
        for c in 0..4 {
            let t = [
                prod_f24(a0, b[c]),
                prod_f24(a1, b[4 + c]),
                prod_f24(a2, b[8 + c]),
                prod_f24(1.0, b[12 + c]),
            ];
            match row_sum_f24(&t, 4) {
                Some(v) => out[12 + c] = v,
                None => { ok = false; break; }
            }
        }
    }
    if ok {
        out
    } else {
        ge_math::combine(&affine(a), b)
    }
}

/// Bit-exact `ge_math::clip_component(v, m, c)` using 32-bit integer row sums
/// (matching `ge_math::integer`'s algorithm, zero `f64` math).
#[inline(always)]
fn clip_component_fast(v: [f32; 3], m: &[f32; 16], c: usize) -> f32 {
    #[inline(always)]
    fn prod_term(a: f32, b: f32) -> (i32, i32) {
        let (ba, bb) = (a.to_bits() as i32, b.to_bits() as i32);
        let (ea, eb) = ((ba >> 23) & 255, (bb >> 23) & 255);
        if ea == 0 || eb == 0 {
            return (0, i32::MIN);
        }
        if ea == 255 || eb == 255 {
            return (0, i32::MAX);
        }
        let (fa, fb) = ((ba >> 8) & 32767, (bb >> 8) & 32767);
        let mant = 32768 + fa + fb + ((fa * fb) >> 15);
        (if (ba ^ bb) < 0 { -mant } else { mant }, ea + eb - 269)
    }
    let t = [
        prod_term(ge_math::truncate24(v[0]), m[c]),
        prod_term(ge_math::truncate24(v[1]), m[4 + c]),
        prod_term(ge_math::truncate24(v[2]), m[8 + c]),
        prod_term(1.0, m[12 + c]),
    ];
    let top = t[0].1.max(t[1].1).max(t[2].1.max(t[3].1));
    if top == i32::MIN {
        return 0.0;
    }
    if top == i32::MAX {
        return ge_math::clip_component(v, m, c);
    }
    let mut sum = 0i32;
    for &(mant, lsb) in &t {
        if mant == 0 { continue; }
        let shift = top - lsb;
        if shift < 32 {
            sum += if mant < 0 { -((-mant) >> shift) } else { mant >> shift };
        }
    }
    if sum == 0 {
        return 0.0;
    }
    let a = sum.unsigned_abs();
    let length = (32 - a.leading_zeros() as i32).clamp(1, 24);
    let exp = top + length - 1 + 127;
    if exp <= 0 || exp >= 255 {
        return ge_math::clip_component(v, m, c);
    }
    let m16 = if length > 16 { a >> (length - 16) } else { a << (16 - length) };
    let sign = if sum < 0 { 0x8000_0000u32 } else { 0 };
    f32::from_bits(sign | ((exp as u32) << 23) | ((m16 & 0x7fff) << 8))
}

/// A vertex's bone weights from its bytes, scaled.
#[inline]
fn weights_from_bytes(f: nativeres_core::vertex::VertexFormat, s: &[u8], count: usize) -> Option<[f32;8]> {
    let (mut out, scale) = ([0.0;8], f.weight_scale());
    let size = [0, 1, 2, 4][(f.0 >> 9 & 3) as usize];
    for (out, b) in out.get_mut(..count)?.iter_mut().zip(s.get(..count*size)?.chunks_exact(size.max(1))) {
        *out = match *b { [a] => f32::from(a)*scale, [a,b] => f32::from(u16::from_le_bytes([a,b]))*scale,
            [a,b,c,d] => f32::from_le_bytes([a,b,c,d]), _ => return None };
    }
    Some(out)
}

/// Fast direct byte-slice decoder for unmorphed vertices: scaled, but not
/// moved by bones.
/// A vertex colour of 16 bits as one of 32.
#[inline(always)]
fn narrow_color(f: nativeres_core::vertex::VertexFormat, v: u16) -> u32 {
    match (f.0 >> 2) & 7 {
        4 => {
            let r = ((v & 31) << 3) | ((v & 31) >> 2);
            let g = (((v >> 5) & 63) << 2) | (((v >> 5) & 63) >> 4);
            let b = (((v >> 11) & 31) << 3) | (((v >> 11) & 31) >> 2);
            0xff00_0000 | u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16)
        }
        5 => {
            let r = ((v & 31) << 3) | ((v & 31) >> 2);
            let g = (((v >> 5) & 31) << 3) | (((v >> 5) & 31) >> 2);
            let b = (((v >> 10) & 31) << 3) | (((v >> 10) & 31) >> 2);
            let a = if v & 0x8000 != 0 { 0xff00_0000 } else { 0 };
            a | u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16)
        }
        _ => {
            let (r, g, b, a) = ((v & 15) * 17, ((v >> 4) & 15) * 17, ((v >> 8) & 15) * 17, ((v >> 12) & 15) * 17);
            u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16) | (u32::from(a) << 24)
        }
    }
}
#[inline]
fn fetch_from_bytes(
    f: nativeres_core::vertex::VertexFormat,
    layout: &nativeres_core::vertex::VertexLayout,
    s: &[u8],
    pos_scale: f32,
    uv_scale: f32,
    through: bool,
) -> Option<Fetched> {
    // One check for all of the vertex, whose layout ends each part within it.
    let end = layout.size as usize;
    let within = |o: Option<u32>, bytes: usize| o.is_none_or(|o| o as usize + bytes <= end);
    if s.len() < end || !within(Some(layout.position_offset), [3, 3, 6, 12][(f.0 >> 7) as usize & 3])
        || !within(layout.texcoord_offset, [0, 2, 4, 8][f.0 as usize & 3])
        || !within(layout.color_offset, if (f.0 >> 2) & 7 == 7 { 4 } else { 2 })
        || !within(layout.normal_offset, [0, 3, 6, 12][(f.0 >> 5) as usize & 3]) { return None }
    let rd_u8 = |o: usize| unsafe { *s.as_ptr().add(o) };
    let rd_u16 = |o: usize| u16::from_le(unsafe { s.as_ptr().add(o).cast::<u16>().read_unaligned() });
    let rd_u32 = |o: usize| u32::from_le(unsafe { s.as_ptr().add(o).cast::<u32>().read_unaligned() });
    let p = layout.position_offset as usize;
    let mut position = match (f.0 >> 7) & 3 {
        0 | 1 => [
            rd_u8(p) as i8 as f32,
            rd_u8(p + 1) as i8 as f32,
            if through { rd_u8(p + 2) as f32 } else { rd_u8(p + 2) as i8 as f32 },
        ],
        2 => [
            rd_u16(p) as i16 as f32,
            rd_u16(p + 2) as i16 as f32,
            if through { rd_u16(p + 4) as f32 } else { rd_u16(p + 4) as i16 as f32 },
        ],
        _ => {
            if p & 3 != 0 { return None; }
            [f32::from_bits(rd_u32(p)), f32::from_bits(rd_u32(p + 4)), f32::from_bits(rd_u32(p + 8))]
        }
    };
    let mut texcoord = match layout.texcoord_offset {
        None => [0.0; 2],
        Some(o) => {
            let o = o as usize;
            match f.0 & 3 {
                1 => [rd_u8(o) as f32, rd_u8(o + 1) as f32],
                2 => [rd_u16(o) as f32, rd_u16(o + 2) as f32],
                _ => {
                    if o & 3 != 0 { return None; }
                    [f32::from_bits(rd_u32(o)), f32::from_bits(rd_u32(o + 4))]
                }
            }
        }
    };
    let color = match layout.color_offset {
        None => None,
        Some(o) => {
            let o = o as usize;
            Some(if (f.0 >> 2) & 7 < 7 { narrow_color(f, rd_u16(o)) } else {
                if o & 3 != 0 { return None; }
                rd_u32(o)
            })
        }
    };
    let normal = match layout.normal_offset {
        None => None,
        Some(o) => {
            let o = o as usize;
            let ns = f.normal_scale();
            Some(match (f.0 >> 5) & 3 {
                1 => [rd_u8(o) as i8 as f32 * ns, rd_u8(o + 1) as i8 as f32 * ns, rd_u8(o + 2) as i8 as f32 * ns],
                2 => [rd_u16(o) as i16 as f32 * ns, rd_u16(o + 2) as i16 as f32 * ns, rd_u16(o + 4) as i16 as f32 * ns],
                _ => {
                    if o & 3 != 0 { return None; }
                    [f32::from_bits(rd_u32(o)), f32::from_bits(rd_u32(o + 4)), f32::from_bits(rd_u32(o + 8))]
                }
            })
        }
    };
    if through {
        position[2] = if position[2] > 0.0 { position[2].min(65535.0) } else { 0.0 };
        if (f.0 >> 7) & 3 == 1 { position = [0.0; 3]; }
    } else {
        position = [position[0] * pos_scale, position[1] * pos_scale, position[2] * pos_scale];
        texcoord = [texcoord[0] * uv_scale, texcoord[1] * uv_scale];
    }
    Some(Fetched { position, normal, color, texcoord })
}

struct TriSetup {
    x: [i32; 3],
    y: [i32; 3],
    dx1: i32,
    dx2: i32,
    dy1: i32,
    dy2: i32,
    det: i64,
    sign: i64,
    q: i64,
    e: i32,
    anchor: usize,
    column: i32,
    row: i32,
    ox: i32,
    oy: i32,
    reach_x: u32,
    reach_y: u32,
    right: bool,
    fit_i64: bool,
}
impl TriSetup {
    #[inline]
    fn of(tri: &[Vertex]) -> Self {
        let x: [i32; 3] = [floor_16(tri[0].x), floor_16(tri[1].x), floor_16(tri[2].x)];
        let y: [i32; 3] = [floor_16(tri[0].y), floor_16(tri[1].y), floor_16(tri[2].y)];
        if let Some(near) = Self::near(x, y) { return near }
        Self::from_xy_i32([0, 1, 2].map(|i| subpixel_i32(tri[i].x)), [0, 1, 2].map(|i| subpixel_i32(tri[i].y)))
    }
    /// `from_xy_i32` for corners within 1024 pixels, in shorter numbers.
    #[inline]
    fn near(x: [i32; 3], y: [i32; 3]) -> Option<Self> {
        let within = |v: i32| (v.wrapping_add(0x3fff) as u32) < 0x7fff;
        if !(within(x[0]) & within(x[1]) & within(x[2]) & within(y[0]) & within(y[1]) & within(y[2])) { return None }
        let (dx1, dx2, dy1, dy2) = (x[1] - x[0], x[2] - x[0], y[1] - y[0], y[2] - y[0]);
        // Twice the triangle's area, which its box of at most 2^15 a side holds.
        let det = dx1 * dy2 - dx2 * dy1;
        if det == 0 { return None }
        let (q, e) = ge_math::setup_recip(u64::from(det.unsigned_abs()));
        // Topmost first, then leftmost: both in one number.
        let down = |i: usize| (y[i] << 16) + x[i];
        let (mut t, mut m, mut b) = (0usize, 1usize, 2usize);
        if down(m) < down(t) { core::mem::swap(&mut t, &mut m); }
        if down(b) < down(m) { core::mem::swap(&mut m, &mut b); }
        if down(m) < down(t) { core::mem::swap(&mut t, &mut m); }
        let right = y[t] != y[m] && y[m] != y[b] && (x[b] - x[t]) * (y[m] - y[t]) > (y[b] - y[t]) * (x[m] - x[t]);
        let across = |i: usize| ((if right { -x[i] } else { x[i] }) << 16) + y[i];
        let mut anchor = t;
        for i in [m, b] { if across(i) < across(anchor) { anchor = i; } }
        let column = (x[0].min(x[1]).min(x[2]) >> 4).max(0);
        let row = (y[t] >> 4).max(0);
        Some(Self { x, y, dx1, dx2, dy1, dy2, det: i64::from(det), sign: if det < 0 { -1 } else { 1 }, q, e, anchor, column, row,
            ox: 16 * column + 8 - x[anchor], oy: 16 * row + 8 - y[anchor],
            reach_x: ((x[0].max(x[1]).max(x[2]) >> 4).min(1023) - column + 4).max(0) as u32,
            reach_y: ((y[b] >> 4).min(1023) - row + 4).max(0) as u32,
            right, fit_i64: true })
    }
    /// How a plane through these heights steps, in 1/16384 for each 1/16
    /// pixel, and where it is at the first pixel, if the steps are short
    /// numbers. The corners must be ones that `fit_i64` allows.
    #[inline(always)]
    fn plane(&self, z: [i32; 3]) -> Option<(i32, i32, i64)> {
        let (dz1, dz2) = (z[1] - z[0], z[2] - z[0]);
        // `by` is 2 or more; only an enormous triangle's is past 31.
        let by = (self.e + 2) as u32;
        if by > 31 { return None }
        let step = |a: i32, b: i32, c: i32, d: i32| -> Option<i32> {
            let n = i64::from(a) * i64::from(b) - i64::from(c) * i64::from(d);
            let n = (if self.sign < 0 { -n } else { n }) * self.q;
            // `n >> by`, a word at a time, if it is one word.
            let high = (n >> 32) as i32;
            let low = ((n as u32) >> by | (high as u32) << (32 - by)) as i32;
            (high >> by == low >> 31).then_some(low)
        };
        let (kx, ky) = (step(dz1, self.dy2, dz2, self.dy1)?, step(dz2, self.dx1, dz1, self.dx2)?);
        let base = (i64::from(z[self.anchor]) << 14) + i64::from(kx) * i64::from(self.ox) + i64::from(ky) * i64::from(self.oy);
        Some((kx, ky, base))
    }
    #[inline]
    fn from_xy_i32(x: [i32; 3], y: [i32; 3]) -> Self {
        let dx1 = x[1] - x[0];
        let dx2 = x[2] - x[0];
        let dy1 = y[1] - y[0];
        let dy2 = y[2] - y[0];
        let det = i64::from(dx1) * i64::from(dy2) - i64::from(dx2) * i64::from(dy1);
        let (q, e, sign) = if det != 0 {
            let (q, e) = ge_math::setup_recip(det.unsigned_abs());
            (q, e, if det < 0 { -1i64 } else { 1i64 })
        } else {
            (0, 0, 1)
        };
        // Explicit 3-element sorting network (avoids generic slice sort overhead).
        let (mut t, mut m, mut b) = (0usize, 1usize, 2usize);
        if (y[m], x[m]) < (y[t], x[t]) { core::mem::swap(&mut t, &mut m); }
        if (y[b], x[b]) < (y[m], x[m]) { core::mem::swap(&mut m, &mut b); }
        if (y[m], x[m]) < (y[t], x[t]) { core::mem::swap(&mut t, &mut m); }
        let right = y[t] != y[m] && y[m] != y[b]
            && i64::from(x[b] - x[t]) * i64::from(y[m] - y[t]) > i64::from(y[b] - y[t]) * i64::from(x[m] - x[t]);
        let mut anchor = t;
        if det != 0 {
            for i in [m, b] {
                if (if right { -x[i] } else { x[i] }, y[i]) < (if right { -x[anchor] } else { x[anchor] }, y[anchor]) {
                    anchor = i;
                }
            }
        }
        let column = (x[0].min(x[1]).min(x[2]) >> 4).max(0);
        let row = (y[0].min(y[1]).min(y[2]) >> 4).max(0);
        let ox = 16 * column + 8 - x[anchor];
        let oy = 16 * row + 8 - y[anchor];
        let reach_x = ((x[0].max(x[1]).max(x[2]) >> 4).min(1023) - column + 4).max(0) as u32;
        let reach_y = ((y[0].max(y[1]).max(y[2]) >> 4).min(1023) - row + 4).max(0) as u32;
        let fit_i64 = q.unsigned_abs() < (1u64 << 20)
            && dx1.unsigned_abs() <= (1u32 << 15)
            && dx2.unsigned_abs() <= (1u32 << 15)
            && dy1.unsigned_abs() <= (1u32 << 15)
            && dy2.unsigned_abs() <= (1u32 << 15)
            && x[anchor].unsigned_abs() < (1u32 << 16)
            && y[anchor].unsigned_abs() < (1u32 << 16)
            && (16 * column + 8).unsigned_abs() < (1u32 << 16)
            && (16 * row + 8).unsigned_abs() < (1u32 << 16);
        Self { x, y, dx1, dx2, dy1, dy2, det, sign, q, e, anchor, column, row, ox, oy, reach_x, reach_y, right, fit_i64 }
    }
}

/// Bit-exact `fixed_plane_with` specialized for `f32` inputs using `i32`/`i64`
/// arithmetic (zero `f64`, zero `i128` on the common path). Falls back to
/// `fixed_plane_with` for extreme exponents, non-finite values, or wide coords.
#[inline]
fn fixed_plane_f32_fast(setup: &TriSetup, value: &[f32; 3], post: f32, through: bool, need_gradient: bool) -> Option<([[f32; 4]; 2], f64)> {
    if !setup.fit_i64 {
        return fixed_plane_with(setup, &[f64::from(value[0]), f64::from(value[1]), f64::from(value[2])], f64::from(post), through, true);
    }
    if !through && post == 1.0 && setup.det != 0 {
        // Values with an ordinary exponent, or zero.
        let bits = value.map(f32::to_bits);
        let field = |b: u32| (b >> 23 & 255) as i32;
        let top = field(bits[0]).max(field(bits[1])).max(field(bits[2]));
        let whole = |b: u32| {
            let e = field(b);
            if e == 0 { return if b << 1 == 0 { Some(0) } else { None } }
            let z = ((b & 0x7f_ffff | 0x80_0000) >> (9 + top - e).min(31)) as i32;
            Some(if b >> 31 != 0 { -z } else { z })
        };
        if (16..=250).contains(&top) {
            if let (Some(z0), Some(z1), Some(z2)) = (whole(bits[0]), whole(bits[1]), whole(bits[2])) {
                if let Some((kx, ky, base)) = setup.plane([z0, z1, z2]) {
                    // A step is 16 times k over 16384.
                    let (step_x, step_y, at) = (kx >> 10, ky >> 10, base >> 14);
                    let reach = u64::from(setup.reach_x) * u64::from(step_x.unsigned_abs())
                        + u64::from(setup.reach_y) * u64::from(step_y.unsigned_abs());
                    if at.unsigned_abs() + reach >= 1 << 24 { return None; }
                    let down = f32::from_bits((top as u32 - 14) << 23);
                    let gradient = if need_gradient { f64::from(kx.unsigned_abs().max(ky.unsigned_abs())) * (16.0 / 16384.0) * f64::from(down) } else { 0.0 };
                    return Some(([[at as i32 as f32, step_x as f32, step_y as f32, down],
                        [(base as i32 & 16383) as f32, ((kx & 1023) << 4) as f32, ((ky & 1023) << 4) as f32, 0.0]], gradient));
                }
            }
        }
    }
    let mut top = i32::MIN;
    let b0 = value[0].to_bits();
    let b1 = value[1].to_bits();
    let b2 = value[2].to_bits();
    let e0 = ((b0 >> 23) & 0xff) as i32;
    let e1 = ((b1 >> 23) & 0xff) as i32;
    let e2 = ((b2 >> 23) & 0xff) as i32;
    if e0 == 255 || e1 == 255 || e2 == 255 || (e0 == 0 && (b0 & 0x7fff_ffff) != 0)
        || (e1 == 0 && (b1 & 0x7fff_ffff) != 0) || (e2 == 0 && (b2 & 0x7fff_ffff) != 0) {
        return fixed_plane_with(setup, &[f64::from(value[0]), f64::from(value[1]), f64::from(value[2])], f64::from(post), through, true);
    }
    if e0 != 0 { top = top.max(e0 - 127); }
    if e1 != 0 { top = top.max(e1 - 127); }
    if e2 != 0 { top = top.max(e2 - 127); }
    let shift = if top == i32::MIN { 0 } else { 14 - top };
    if !(-126..=126).contains(&shift) || !(-126..=126).contains(&-shift) {
        return fixed_plane_with(setup, &[f64::from(value[0]), f64::from(value[1]), f64::from(value[2])], f64::from(post), through, true);
    }
    let scale_i32 = |bits: u32, e: i32| -> i32 {
        if e == 0 { return 0; }
        let mant = ((bits & 0x007f_ffff) | 0x0080_0000) as i32;
        let bit_shift = e - 127 + shift - 23;
        let mag = if bit_shift >= 0 { mant << bit_shift } else if bit_shift > -32 { mant >> (-bit_shift) } else { 0 };
        if (bits & 0x8000_0000) != 0 { -mag } else { mag }
    };
    let z = [scale_i32(b0, e0), scale_i32(b1, e1), scale_i32(b2, e2)];
    let anchor = if setup.det != 0 { setup.anchor } else { 0 };
    let (kx, ky) = if setup.det != 0 {
        let dz1 = z[1] - z[0];
        let dz2 = z[2] - z[0];
        let nx = i64::from(dz1) * i64::from(setup.dy2) - i64::from(dz2) * i64::from(setup.dy1);
        let ny = i64::from(dz2) * i64::from(setup.dx1) - i64::from(dz1) * i64::from(setup.dx2);
        ((setup.sign * nx * setup.q) >> (setup.e + 2), (setup.sign * ny * setup.q) >> (setup.e + 2))
    } else {
        (0i64, 0i64)
    };
    if kx == 0 && ky == 0 && through {
        let flat = value[anchor] * post;
        if !flat.is_finite() { return None; }
        return Some(([[flat, 0.0, 0.0, 1.0], [0.0; 4]], 0.0));
    }
    if kx.unsigned_abs() >= (1u64 << 44) || ky.unsigned_abs() >= (1u64 << 44) {
        return fixed_plane_with(setup, &[f64::from(value[0]), f64::from(value[1]), f64::from(value[2])], f64::from(post), through, true);
    }
    let base = (i64::from(z[anchor]) << 14) + kx * i64::from(setup.ox) + ky * i64::from(setup.oy);
    let whole = base >> 14;
    let part = (base - (whole << 14)) as i32;
    let kx16 = kx * 16;
    let ky16 = ky * 16;
    let step_x = kx16 >> 14;
    let rest_x = (kx16 - (step_x << 14)) as i32;
    let step_y = ky16 >> 14;
    let rest_y = (ky16 - (step_y << 14)) as i32;
    if whole.unsigned_abs() + u64::from(setup.reach_x) * step_x.unsigned_abs() + u64::from(setup.reach_y) * step_y.unsigned_abs() >= 1 << 24 {
        return None;
    }
    let down = f32::from_bits(((-shift + 127) as u32) << 23);
    let scale_out = if post == 1.0 { down } else { (f64::from(down) * f64::from(post)) as f32 };
    let gradient = if need_gradient { (kx.abs().max(ky.abs()) as f64) * (16.0 / 16384.0) * f64::from(down) } else { 0.0 };
    Some(([[(whole as i32) as f32, (step_x as i32) as f32, (step_y as i32) as f32, scale_out],
        [part as f32, rest_x as f32, rest_y as f32, 0.0]], gradient))
}

fn fixed_plane_with(setup: &TriSetup, value: &[f64; 3], post: f64, through: bool, allow_i64: bool) -> Option<([[f32; 4]; 2], f64)> {
    let pow2 = |n: i32| if (-1022..=1023).contains(&n) { Some(f64::from_bits(((n + 1023) as u64) << 52)) } else { None };
    let mut top = i32::MIN;
    for &v in value {
        if !v.is_finite() { return None; }
        if v != 0.0 { top = top.max(((v.to_bits() >> 52) & 0x7ff) as i32 - 1023); }
    }
    let shift = if top == i32::MIN { 0 } else { 14 - top };
    let (up, down) = (pow2(shift)?, pow2(-shift)?);
    let mut z = [0i64; 3];
    for i in 0..3 {
        let scaled = value[i] * up;
        if !(-9.0e18..9.0e18).contains(&scaled) { return None; }
        z[i] = scaled as i64;
    }
    let (x, y, det) = (setup.x.map(i64::from), setup.y.map(i64::from), setup.det);
    let (mut kx, mut ky) = (0i128, 0i128);
    let anchor = if det != 0 { setup.anchor } else { 0usize };
    if det != 0 {
        let dx1 = x[1] - x[0];
        let dx2 = x[2] - x[0];
        let dy1 = y[1] - y[0];
        let dy2 = y[2] - y[0];
        let dz1 = z[1] - z[0];
        let dz2 = z[2] - z[0];
        let sign = if det < 0 { -1i64 } else { 1i64 };
        let use_i64 = allow_i64
            && setup.q.unsigned_abs() < (1u64 << 20)
            && z[0].unsigned_abs() <= (1u64 << 18)
            && z[1].unsigned_abs() <= (1u64 << 18)
            && z[2].unsigned_abs() <= (1u64 << 18)
            && dx1.unsigned_abs() <= (1u64 << 15)
            && dx2.unsigned_abs() <= (1u64 << 15)
            && dy1.unsigned_abs() <= (1u64 << 15)
            && dy2.unsigned_abs() <= (1u64 << 15);
        if use_i64 {
            let nx = dz1 * dy2 - dz2 * dy1;
            let ny = dz2 * dx1 - dz1 * dx2;
            kx = i128::from((sign * nx * setup.q) >> (setup.e + 2));
            ky = i128::from((sign * ny * setup.q) >> (setup.e + 2));
        } else {
            let nx = i128::from(dz1) * i128::from(dy2) - i128::from(dz2) * i128::from(dy1);
            let ny = i128::from(dz2) * i128::from(dx1) - i128::from(dz1) * i128::from(dx2);
            kx = (i128::from(sign) * nx * i128::from(setup.q)) >> (setup.e + 2);
            ky = (i128::from(sign) * ny * i128::from(setup.q)) >> (setup.e + 2);
        }
    }
    if kx == 0 && ky == 0 && through {
        let flat = value[anchor] * post;
        if !flat.is_finite() { return None; }
        return Some(([[flat as f32, 0.0, 0.0, 1.0], [0.0; 4]], 0.0));
    }
    let (column, row) = (i64::from(setup.column), i64::from(setup.row));
    let base = if allow_i64
        && z[anchor].unsigned_abs() <= (1u64 << 18)
        && kx.unsigned_abs() < (1u128 << 44)
        && ky.unsigned_abs() < (1u128 << 44)
        && x[anchor].unsigned_abs() < (1u64 << 16)
        && y[anchor].unsigned_abs() < (1u64 << 16)
        && (16 * column + 8).unsigned_abs() < (1u64 << 16)
        && (16 * row + 8).unsigned_abs() < (1u64 << 16)
    {
        let (kx64, ky64) = (kx as i64, ky as i64);
        i128::from((z[anchor] << 14) + kx64 * (16 * column + 8 - x[anchor]) + ky64 * (16 * row + 8 - y[anchor]))
    } else {
        ((i128::from(z[anchor]) << 14) - kx * i128::from(x[anchor]) - ky * i128::from(y[anchor]))
            + i128::from(16 * column + 8) * kx
            + i128::from(16 * row + 8) * ky
    };
    let split = |v: i128| (v >> 14, v - ((v >> 14) << 14));
    let (whole, part) = split(base);
    let (step_x, rest_x) = split(16 * kx);
    let (step_y, rest_y) = split(16 * ky);
    let reach = |c: &[i64; 3], from: i64| ((c[0].max(c[1]).max(c[2]) >> 4).min(1023) - from + 4).max(0) as u128;
    if whole.unsigned_abs() + reach(&x, column) * step_x.unsigned_abs() + reach(&y, row) * step_y.unsigned_abs() >= 1 << 24 { return None; }
    let gradient = (kx.abs().max(ky.abs()) as f64) * (16.0 / 16384.0) * down;
    Some(([[whole as f32, step_x as f32, step_y as f32, (down * post) as f32],
        [part as f32, rest_x as f32, rest_y as f32, 0.0]], gradient))
}

fn fixed_plane(x: &[i64; 3], y: &[i64; 3], value: &[f64; 3], post: f64, through: bool) -> Option<([[f32; 4]; 2], f64)> {
    let setup = TriSetup::from_xy_i32([x[0] as i32, x[1] as i32, x[2] as i32], [y[0] as i32, y[1] as i32, y[2] as i32]);
    fixed_plane_with(&setup, value, post, through, true)
}

/// The column and row a triangle begins at, as far as it is on the screen.
fn first_pixel(x:&[i64;3],y:&[i64;3])->(i64,i64) {
    let near=|c:&[i64;3]| (c[0].min(c[1]).min(c[2])>>4).max(0);
    (near(x),near(y))
}

// The s, t and q a vertex contributes (PPSSPP ComputeUVPlanes).
/// A vertex's coordinates over its w, and the q the GE divides them by.
fn vertex_stq(v:&Vertex,through:bool,scale:(f32,f32))->Option<(f64,f64,f64)> {
    let r=if through {1.0f64} else {
        let w=ge_math::truncate24(v.w);
        if !(w>0.0) || !w.is_finite() { return None; }
        f64::from(ge_math::recip(w))
    };
    let of=|c:f32,by:f32| f64::from(ge_math::product_to_f24(f64::from(ge_math::truncate24(c*by))*r));
    Some((of(v.u,scale.0),of(v.v,scale.1),if v.q==1.0 {r} else {of(v.q,1.0)}))
}

/// The s, t and q of a line's two ends as integers, and what one of each is
/// worth: fifteen bits at the exponent of the larger end.
fn line_stq(a: &Vertex, b: &Vertex) -> Option<[(i64,i64,f64);3]> {
    let (from, to) = (vertex_stq(a, false, (1.0,1.0))?, vertex_stq(b, false, (1.0,1.0))?);
    let fixed = |from: f64, to: f64| {
        let exponent = |v: f64| if v == 0.0 { i32::MIN } else { (v.to_bits() >> 52 & 0x7ff) as i32 - 1023 };
        let top = exponent(from).max(exponent(to));
        let shift = if top == i32::MIN { 0 } else { 14 - top };
        let power = |n: i32| f64::from_bits(((n + 1023) as u64) << 52);
        ((from * power(shift)) as i64, (to * power(shift)) as i64, power(-shift))
    };
    Some([fixed(from.0, to.0), fixed(from.1, to.1), fixed(from.2, to.2)])
}
/// s and t over q. The GE samples the last texel where q is not positive.
fn divided(stq: [f64;3]) -> (f32, f32) {
    let [s, t, q] = stq.map(|c| ge_math::truncate24(c as f32));
    if !(q > 0.0) { return (0.999984741, 0.999984741); }
    let r = f64::from(ge_math::recip(q));
    ((f64::from(s) * r) as f32, (f64::from(t) * r) as f32)
}

/// Edges that have every pixel inside.
const NO_EDGES: [[f32;4];3] = [[0.0;4],[0.0;4],[1.0,1.0,1.0,0.0]];
/// The triangle's three edges as functions of a pixel, each 0 or more where
/// the GE draws that pixel: what they grow by to the right, downwards, and
/// what they are at the first pixel. A pixel right on an edge belongs to the
/// triangle unless that is a right one or a flat bottom (PPSSPP
/// IsRightSideOrFlatBottomLine).
fn edge_functions(tri:&[Vertex])->[[f32;4];3] {
    let at:[(i64,i64);3]=core::array::from_fn(|i| (line::subpixel(tri[i].x),line::subpixel(tri[i].y)));
    let turn=((at[1].0-at[0].0)*(at[2].1-at[0].1)-(at[2].0-at[0].0)*(at[1].1-at[0].1)).signum();
    if turn==0 { return NO_EDGES }
    let mut edges=NO_EDGES;
    for i in 0..3 {
        let ((ax,ay),(bx,by))=(at[i],at[(i+1)%3]);
        let (across,down)=(turn*(ay-by),turn*(bx-ax));
        let outside=across<0 || across==0 && down<0;
        edges[0][i]=(16*across) as f32;
        edges[1][i]=(16*down) as f32;
        edges[2][i]=(across*(8-ax)+down*(8-ay)-outside as i64) as f32;
    }
    edges
}

// A triangle's planes. Through mode keeps texel coordinates in the plane and
// divides afterwards, which sets the plane's own quantum; the decoder has
// already normalized the coordinates, so they go back to texels first.
fn tri_uv_planes_with_r(setup: &TriSetup, tri: &[Vertex], pre_r: Option<[f32; 3]>, tw: u32, th: u32, through: bool, need_gradient: bool) -> Option<([[f32; 4]; 6], f32)> {
    let size = if through { (tw.max(1) as f32, th.max(1) as f32) } else { (1.0, 1.0) };
    let (mut s, mut t, mut q) = ([0.0f32; 3], [0.0f32; 3], [0.0f32; 3]);
    for i in 0..3 {
        let v = &tri[i];
        let r = if through {
            1.0f32
        } else if let Some(rs) = pre_r {
            if rs[i] == 0.0 { return None; }
            rs[i]
        } else {
            let w = ge_math::truncate24(v.w);
            if !(w > 0.0) || !w.is_finite() { return None; }
            recip_fast(w)
        };
        s[i] = product_to_f24_fast(ge_math::truncate24(v.u * size.0), r);
        t[i] = product_to_f24_fast(ge_math::truncate24(v.v * size.1), r);
        q[i] = if v.q == 1.0 { r } else { product_to_f24_fast(ge_math::truncate24(v.q), r) };
    }
    let after = |n: u32| if through { 1.0 / (n.max(1) as f32) } else { 1.0 };
    let (mut ps, gs) = fixed_plane_f32_fast(setup, &s, after(tw), through, need_gradient)?;
    let (mut pt, gt) = fixed_plane_f32_fast(setup, &t, after(th), through, need_gradient)?;
    (ps[1][3], pt[1][3]) = (setup.column as f32, setup.row as f32);
    let (mut pq, _) = fixed_plane_f32_fast(setup, &q, 1.0, through, false)?;
    // Which of four pixels in a row gives them all their mip level.
    pq[1][3] = if setup.right { 2.0 } else { 1.0 };
    let gradient = if need_gradient {
        let (fs, ft) = if through { (1.0, 1.0) } else { (f64::from(tw.max(1)), f64::from(th.max(1))) };
        (gs * fs).max(gt * ft) as f32
    } else {
        0.0
    };
    Some(([ps[0], ps[1], pt[0], pt[1], pq[0], pq[1]], gradient))
}
#[cfg(test)]
fn tri_uv_planes_with(setup: &TriSetup, tri: &[Vertex], tw: u32, th: u32, through: bool) -> Option<([[f32; 4]; 6], f32)> {
    tri_uv_planes_with_r(setup, tri, None, tw, th, through, true)
}
#[cfg(test)]
fn tri_uv_planes(tri: &[Vertex], tw: u32, th: u32, through: bool) -> Option<([[f32; 4]; 6], f32)> {
    let setup = TriSetup::of(tri);
    tri_uv_planes_with(&setup, tri, tw, th, through)
}

/// The largest that a step of s or t is taken for. A coordinate past the end
/// of what a float holds would be no number to the shader; so far out, all of
/// them are on the same edge.
const FAR_STEP: f32 = 1.0e18;
fn over_one_q(step: f32, q: f32) -> f32 { (step/q).min(FAR_STEP) }
/// The shader divides the whole numbers on the planes, so the powers of two
/// that go with them are put together here: those of s and t over q's, and
/// q's logarithm in 1/16, which belongs to the mip level. Through mode never
/// divides.
fn over_q(mut parts:[[f32;4];6],through:bool)->([[f32;4];6],i32) {
    let q=parts[4][3];
    if through || q==0.0 { return (parts,0) }
    for k in [0,2] { parts[k][3]=over_one_q(parts[k][3], q); }
    (parts,texture::ge_log16(q))
}
/// What the GE's reciprocal makes of each 1.m, its mantissa's 15 bits: the
/// number in 1/131072, less 65536. The backend gives it to the shader as a
/// texture, so that a coordinate on the edge of a texel falls where the GE's
/// does.
#[no_mangle]
pub unsafe extern "C" fn ge_reciprocals(table:*mut u32) {
    for i in 0..32768u32 {
        table.add(i as usize).write((ge_math::recip(f32::from_bits(0x3f80_0000|i<<8))*131072.0) as u32-65536);
    }
}

// A sprite's planes (PPSSPP DrawRectangle): three corners whose s, t and q
// come component by component from the two vertices, s from the one that
// supplies the corner's x and t from the one that supplies its y, swapped
// when the sprite is drawn bottom left to top right. Through mode scales the
// coordinates first, so the plane is already normalized, which the decoder
// has done for us.
fn sprite_uv_planes(a:&Vertex,b:&Vertex,through:bool,tw:u32,th:u32)->Option<([[f32;4];6],f32)> {
    let ends=[a,b].map(|v|(line::subpixel(v.x),line::subpixel(v.y)));
    let mut stq=[(0.0,0.0,0.0);2];
    for k in 0..2 { stq[k]=vertex_stq(if k==0 {a} else {b},through,(1.0,1.0))?; }
    let (right,down)=(ends[0].0<ends[1].0,ends[0].1<ends[1].1);
    let swap=right!=down;
    let (left,top)=(ends[0].0.min(ends[1].0),ends[0].1.min(ends[1].1));
    let (far,low)=(ends[0].0.max(ends[1].0),ends[0].1.max(ends[1].1));
    let first=right && !down;
    let cx=[left,far,if first {far} else {left}];
    let cy=[if first {low} else {top},top,low];
    let (mut s,mut t,mut q)=([0.0;3],[0.0;3],[0.0;3]);
    for k in 0..3 {
        let (xs,ys)=((cx[k]!=ends[0].0) as usize,(cy[k]!=ends[0].1) as usize);
        s[k]=stq[if swap {ys} else {xs}].0;
        t[k]=stq[if swap {xs} else {ys}].1;
        q[k]=stq[xs].2;
    }
    let (mut ps,gs)=fixed_plane(&cx,&cy,&s,1.0,through)?;
    let (mut pt,gt)=fixed_plane(&cx,&cy,&t,1.0,through)?;
    let (column,row)=first_pixel(&cx,&cy);
    (ps[1][3],pt[1][3])=(column as f32,row as f32);
    let (mut pq,_)=fixed_plane(&cx,&cy,&q,1.0,through)?;
    // Every pixel of a sprite has a level of its own.
    pq[1][3]=0.0;
    Some(([ps[0],ps[1],pt[0],pt[1],pq[0],pq[1]],
        (gs*f64::from(tw.max(1))).max(gt*f64::from(th.max(1))) as f32))
}

/// A sprite's corner with the coordinates its planes (`sprite_uv_planes`) have
/// there, so that what lies between the corners has them too. They are of the
/// centers of pixels.
fn on_planes(v:&Vertex,parts:&[[f32;4];6],through:bool,shift:[f32;2])->Vertex {
    if parts[4][3]==0.0 { return *v; }
    let (x,y)=(v.x-0.5-parts[1][3],v.y-0.5-parts[3][3]);
    let at=|k:usize| { let (a,b)=(&parts[k],&parts[k+1]);
        (a[0]+b[0]/16384.0+(a[1]+b[1]/16384.0)*x+(a[2]+b[2]/16384.0)*y)*a[3] };
    let q=if through {1.0} else {at(4)};
    if !(q>0.0) { return *v; }
    Vertex{u:(at(0)/q+shift[0])*v.q,v:(at(2)/q+shift[1])*v.q,..*v}
}
/// How far to move a sprite's coordinates so that no pixel's center is on the
/// edge of a texel, where the sampler may take either: a console's took both
/// in turn. Only where they go up in whole texels, or in halves, thirds or
/// quarters of one: then every pixel is as far past an edge as any other, and
/// moves to the middle of its part of the texel that the GE reads.
///
/// None where they go up in two whole texels or more: games take channels
/// apart like that, and what lies between is nothing the GE would draw.
fn to_texel_centers(v:&[Vertex],parts:&[[f32;4];6],through:bool,tw:u32,th:u32)->Option<[f32;2]> {
    let floor=|x:f64| { let whole=x as i64 as f64; if whole>x {whole-1.0} else {whole} };
    if parts[4][3]==0.0 || !through && [parts[4][1],parts[4][2],parts[5][1],parts[5][2]]!=[0.0;4] { return Some([0.0;2]); }
    let q=if through {1.0} else {f64::from(parts[4][0]+ge_math::floor(parts[5][0]/16384.0))*f64::from(parts[4][3])};
    if !(q>0.0) { return Some([0.0;2]); }
    let span=|of:fn(&Vertex)->f32,first:f32| {
        let (low,high)=v.iter().map(of).fold((f32::MAX,f32::MIN),|(a,b),c| (a.min(c),b.max(c)));
        (ge_math::floor((low+high)*0.5)-first,high-low)
    };
    let (column,width)=span(|v| v.x,parts[1][3]);
    let (row,height)=span(|v| v.y,parts[3][3]);
    let one=|k:usize,size:u32| {
        let (a,b)=(parts[k],parts[k+1]);
        let scale=f64::from(size)*f64::from(a[3])/q;
        let step=|i:usize| (f64::from(a[i])+f64::from(b[i])/16384.0)*scale;
        let (across,down)=(step(1),step(2));
        let (step,length)=if down==0.0 {(across,width)} else if across==0.0 {(down,height)} else {return Some(0.0)};
        for n in 1..=4 {
            let part=1.0/f64::from(n);
            let whole=floor(step*f64::from(n)+0.5);
            // Off by less than a quarter of a part over all of the sprite.
            if whole==0.0 || (step-whole*part).abs()*f64::from(length)>part*0.25 { continue; }
            if n==1 && !(-1.0..=1.0).contains(&whole) { return None; }
            let at=(f64::from(a[0]+a[1]*column+a[2]*row)
                +f64::from(ge_math::floor((b[0]+b[1]*column+b[2]*row)/16384.0)))*scale;
            // The GE cuts to a sixteenth towards 0 first (pixel_f.cg).
            let read=if at<0.0 {-floor(at* -16.0)/16.0} else {at};
            let to=(floor(read/part)+0.5)*part;
            return Some(if (to-at).abs()<part*0.125 {0.0} else {((to-at)/f64::from(size)) as f32});
        }
        Some(0.0)
    };
    Some([one(0,tw)?,one(2,th)?])
}

// Translated from PPSSPP GPU/Software/Rasterizer.cpp ComputePlane. The GE
// walks from the right only when the long edge is on that side. A different
// anchor changes low bits even with identical setup gradients.
/// A triangle's depth as the GE steps it: whole numbers, rounded down from a
/// plane with 14 bits of fraction through one vertex (PPSSPP ComputePlane, from
/// gpu/probe exp36-41). Whole steps per pixel from a pixel near the triangle,
/// and what is left of them in 1/16384, so that both are exact in the shader;
/// that pixel's column and row come last in each.
fn depth_plane_with_mode(setup: &TriSetup, v: &[Vertex], allow_i64: bool) -> [[f32; 4]; 2] {
    if allow_i64 && setup.fit_i64
        && (0.0..=1.0).contains(&v[0].z)
        && (0.0..=1.0).contains(&v[1].z)
        && (0.0..=1.0).contains(&v[2].z)
    {
        let z = [(v[0].z * DEPTHS) as i32, (v[1].z * DEPTHS) as i32, (v[2].z * DEPTHS) as i32];
        if (z[0] == z[1] && z[0] == z[2]) || setup.det == 0 {
            return [[z[0] as f32, 0.0, 0.0, 0.0], [0.0; 4]];
        }
        if let Some((kx, ky, base)) = setup.plane(z) {
            if let Ok(at) = i32::try_from(base >> 14) {
                return [[at as f32, (kx >> 10) as f32, (ky >> 10) as f32, setup.column as f32],
                    [(base as i32 & 16383) as f32, ((kx & 1023) << 4) as f32, ((ky & 1023) << 4) as f32, setup.row as f32]];
            }
        }
        let dz1 = z[1] - z[0];
        let dz2 = z[2] - z[0];
        let nx = (i64::from(dz1) * i64::from(setup.dy2) - i64::from(dz2) * i64::from(setup.dy1)) * setup.sign;
        let ny = (i64::from(dz2) * i64::from(setup.dx1) - i64::from(dz1) * i64::from(setup.dx2)) * setup.sign;
        let kx = (nx * setup.q) >> (setup.e + 2);
        let ky = (ny * setup.q) >> (setup.e + 2);
        if kx.unsigned_abs() < (1u64 << 40) && ky.unsigned_abs() < (1u64 << 40) {
            let k = setup.anchor;
            let base = (i64::from(z[k]) << 14) + kx * i64::from(setup.ox) + ky * i64::from(setup.oy);
            if base.unsigned_abs() < (1u64 << 45) {
                let kx16 = kx * 16;
                let ky16 = ky * 16;
                let whole = |val: i64| ((val >> 14) as i32) as f32;
                let part = |val: i64| ((val & 16383) as i32) as f32;
                return [
                    [whole(base), whole(kx16), whole(ky16), setup.column as f32],
                    [part(base), part(kx16), part(ky16), setup.row as f32],
                ];
            }
        }
        let k = setup.anchor;
        let base = (i64::from(z[k]) << 14) + kx * i64::from(setup.ox) + ky * i64::from(setup.oy);
        let whole = |val: i64| (val >> 14) as f32;
        let part = |val: i64| ((val & 16383) as i32) as f32;
        return [
            [whole(base), whole(kx * 16), whole(ky * 16), setup.column as f32],
            [part(base), part(kx * 16), part(ky * 16), setup.row as f32],
        ];
    }
    let z = [(v[0].z * DEPTHS) as i64, (v[1].z * DEPTHS) as i64, (v[2].z * DEPTHS) as i64];
    let flat = [[z[0] as f32, 0.0, 0.0, 0.0], [0.0; 4]];
    if z[0] == z[1] && z[0] == z[2] || setup.det == 0 { return flat; }
    let dz1 = z[1] - z[0];
    let dz2 = z[2] - z[0];
    let gradient = |n: i64| (i128::from(n * setup.sign) * i128::from(setup.q) >> (setup.e + 2)) as i64;
    let (kx, ky) = (
        gradient(dz1 * i64::from(setup.dy2) - dz2 * i64::from(setup.dy1)),
        gradient(dz2 * i64::from(setup.dx1) - dz1 * i64::from(setup.dx2)),
    );
    let k = setup.anchor;
    let base = (z[k] << 14) + kx * i64::from(setup.ox) + ky * i64::from(setup.oy);
    let whole = |val: i64| (val >> 14) as f32;
    let part = |val: i64| (val & 16383) as f32;
    [[whole(base), whole(kx * 16), whole(ky * 16), setup.column as f32], [part(base), part(kx * 16), part(ky * 16), setup.row as f32]]
}
fn depth_plane_with(setup: &TriSetup, v: &[Vertex]) -> [[f32; 4]; 2] {
    depth_plane_with_mode(setup, v, true)
}
fn depth_plane(v: &[Vertex]) -> [[f32; 4]; 2] {
    let setup = TriSetup::of(v);
    depth_plane_with(&setup, v)
}
fn color_planes(v:[Vertex;3],fog:bool)->Option<[[f32;4];4]> {
    let x=v.map(|v|line::subpixel(v.x));
    let y=v.map(|v|line::subpixel(v.y));
    let det=(x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]);
    if det==0 { return None; }
    let (q,e)=ge_math::setup_recip(det.unsigned_abs());
    let gradient=|d:i64| ((d*q*det.signum())>>(e+2)) as f32;
    let mut order=[0usize,1,2];
    order.sort_unstable_by_key(|&i|(y[i],x[i]));
    let [t,m,b]=order;
    let right=y[t]!=y[m] && y[m]!=y[b] && (x[b]-x[t])*(y[m]-y[t])>(y[b]-y[t])*(x[m]-x[t]);
    let k=order.into_iter().min_by_key(|&i|(if right {-x[i]} else {x[i]},y[i]))?;
    let mut p=[[0.;4];4];
    for j in 0..4 {
        let c=v.map(|v| if j==3 && fog { (v.fog*256.) as i64 } else {v.rgba.to_le_bytes()[j] as i64});
        p[0][j]=c[k] as f32;
        p[1][j]=gradient((c[1]-c[0])*(y[2]-y[0])-(c[2]-c[0])*(y[1]-y[0]));
        p[2][j]=gradient((c[2]-c[0])*(x[1]-x[0])-(c[1]-c[0])*(x[2]-x[0]));
    }
    p[3]=[x[k] as f32,y[k] as f32,16.,if fog {1.} else {0.}];
    Some(p)
}

#[no_mangle]
pub unsafe extern "C" fn ge_run(ge: *mut Ge, stall: u32, budget: u32, read: Option<Read>, draw: Option<Draw>, user: *mut c_void) -> i32 {
    ge_run_memory(ge, stall, budget, read, None, draw, user)
}

#[no_mangle]
pub unsafe extern "C" fn ge_run_memory(ge: *mut Ge, stall: u32, budget: u32, read: Option<Read>, write: Option<Write>, draw: Option<Draw>, user: *mut c_void) -> i32 {
    ge_run_buffers(ge, stall, budget, read, write, core::ptr::null(), draw, user)
}

/// What sceGeEdramSetAddrTranslation sets.
#[no_mangle]
pub unsafe extern "C" fn ge_address_translation(ge: *mut Ge, translation: u32) -> i32 {
    ge.as_mut().map_or(-1, |ge| ge.vram.translate(translation).err().unwrap_or(0))
}

#[no_mangle]
pub unsafe extern "C" fn ge_quick(ge: *mut Ge, quick: i32) {
    let Some(ge) = ge.as_mut() else { return };
    (ge.quick, ge.meshes) = (quick != 0, quick & 2 != 0);
    (ge.stores, ge.names) = (quick & 4 != 0, quick & 8 != 0);
    // Early, as the game takes more and more of the memory.
    if ge.meshes { ge.scratch.packs(); }
}

/// How often the stores of ge_quick had what was looked for, and whether it was
/// right (ge.h).
#[no_mangle]
pub unsafe extern "C" fn ge_stores(ge: *const Ge, out: *mut [tally::Tally; 2]) {
    if let Some(ge) = ge.as_ref() { *out = [ge.scratch.prepared.tally, ge.scratch.models.tally]; }
}

/// Why meshes were not found or not kept (ge.h).
#[no_mangle]
pub unsafe extern "C" fn ge_store_misses(ge: *const Ge, out: *mut models::Misses) {
    if let Some(ge) = ge.as_ref() { *out = ge.scratch.models.misses; }
}

/// Copy a CPU view of synchronized VRAM through one of its mirrors.
#[no_mangle]
pub unsafe extern "C" fn ge_vram_read(ge: *const Ge, address: u32, dest: *mut u8, bytes: u32, read: Option<Read>, user: *mut c_void) -> i32 {
    let (Some(ge), Some(read)) = (ge.as_ref(), read) else { return -1 };
    let address = physical(address);
    if address & 0x3f80_0000 != 0x0400_0000 || bytes > vram::VRAM || dest.is_null() { return -1 }
    let mirrored = ge.vram.layout(address).is_some();
    let mut done = 0;
    while done < bytes {
        let offset = (address+done) & (vram::VRAM-1);
        let (at, span) = if mirrored {
            (ge.vram.place(address & !(vram::VRAM-1) | offset), 32-offset%32)
        } else {
            (0x0400_0000 | offset, vram::VRAM-offset)
        };
        let size = span.min(bytes-done);
        let ptr = read(user, at, size);
        if ptr.is_null() { return -3 }
        core::ptr::copy_nonoverlapping(ptr, dest.add(done as usize), size as usize);
        done += size;
    }
    0
}

/// Makes a buffer hold the newest pixels of what a display shows from this
/// address on, wherever they are now: a transfer or the CPU may have written
/// them, or another buffer may have needed the room.
#[no_mangle]
pub unsafe extern "C" fn ge_show(ge: *mut Ge, address: u32, stride: u32, format: u32, read: Option<Read>, write: Option<Write>, buffers: *const Buffers, draw: Option<Draw>, user: *mut c_void) -> i32 {
    let (Some(ge), Some(read), Some(draw)) = (ge.as_mut(), read, draw) else { return -1 };
    let address = physical(address);
    if address & 0x3f80_0000 != 0x0400_0000 || !(1..=1024).contains(&stride) || format > 3 { return -1 }
    let host = Host { read, write, draw: Some(draw), buffers: buffers.as_ref().copied(), user, guest: user };
    ge.vram.show(&host, 0x0400_0000 | address & (vram::VRAM-1), stride, format).err().unwrap_or(0)
}

/// Makes guest memory ready for something other than the list to read these
/// bytes, or, with `writing`, to write them.
#[no_mangle]
pub unsafe extern "C" fn ge_sync(ge: *mut Ge, address: u32, bytes: u32, writing: i32, read: Option<Read>, write: Option<Write>, buffers: *const Buffers, user: *mut c_void) -> i32 {
    let (Some(ge), Some(read)) = (ge.as_mut(), read) else { return -1 };
    let host = Host { read, write, draw: None, buffers: buffers.as_ref().copied(), user, guest: user };
    let address = physical(address);
    let done = if writing != 0 { ge.vram.release(&host, address, bytes) } else { ge.vram.clean(&host, address, bytes) };
    done.err().unwrap_or(0)
}

/// As ge_run_memory, with the backend's side of keeping video memory whole.
#[no_mangle]
pub unsafe extern "C" fn ge_run_buffers(ge: *mut Ge, stall: u32, budget: u32, read: Option<Read>, write: Option<Write>, buffers: *const Buffers, draw: Option<Draw>, user: *mut c_void) -> i32 {
    let (Some(ge), Some(read), Some(draw)) = (ge.as_mut(), read, draw) else { return -1 };
    if !ge.active || budget == 0 || stall & 3 != 0 { return -1; }
    // The caller may have written anything since the last call.
    ge.textures.last = None;
    if ge.textures.kept.memory == 0 { ge.textures.kept.changed(); ge.scratch.models.changed(); ge.textures.ranges.changed(); }
    let mut later = Later::new(read, write, user);
    let guest = later.user();
    let (read, write): (Read, Option<Write>) = (later::read, write.is_some().then_some(later::write));
    let mut memory = Memory { read, user: guest };
    let host = Host { read, write, draw: Some(draw), buffers: buffers.as_ref().copied(), user, guest };
    let mut visitor = Visitor { draw, read, write, user, guest, host, vram: &mut ge.vram, fault: 0, error: 0, stage: core::cell::Cell::new(0), textures: &mut ge.textures, kept: &mut ge.kept, carried: &mut ge.carried, scratch: &mut ge.scratch, derived: &mut ge.derived, generated_normals: false, tile: NO_TILE, on_screen: ge.on_screen, quick: ge.quick, meshes: ge.quick && ge.meshes, stores: ge.stores, names: ge.names, reach: f32::MAX, within: None, texture_dirty: true };
    let walking = section(Section::Walk);
    let result = ge.list.walk(&mut ge.walk, &mut ge.state, &mut memory, &mut visitor, stall, budget);
    drop(walking);
    // Once this returns, the game may change its memory.
    visitor.vram.texels.settle(&visitor.host);
    if !unsafe { &mut *guest.cast::<Later>() }.finish() && visitor.error == 0 { visitor.error = -3; }
    ge.on_screen = visitor.on_screen;
    if visitor.error != 0 { ge.active = false; ge.fault = visitor.fault; ge.stage=visitor.stage.get(); return visitor.error; }
    match result {
        Walked::Finished => { ge.active = false; 0 },
        Walked::Stalled => 1,
        Walked::Budget => 2,
        Walked::Paused => 3,
        Walked::BadAddress(a) => { ge.active = false; ge.fault = a; -3 },
        Walked::Failed => { ge.active = false; -4 },
    }
}

/// `GE_LAYOUT` of ge.h, for the backend to compare.
#[no_mangle]
pub unsafe extern "C" fn ge_layout(out: *mut [u32; 7]) {
    use core::mem::{offset_of, size_of};
    *out = [size_of::<Vertex>(), size_of::<Raster>(), offset_of!(Raster, mesh), size_of::<mesh::Mesh>(), offset_of!(mesh::Mesh, first),
        size_of::<Buffers>(), offset_of!(Buffers, mesh_keep)].map(|n| n as u32);
}

#[no_mangle]
pub unsafe extern "C" fn ge_fault(ge: *const Ge) -> u32 { ge.as_ref().map_or(0, |ge| ge.fault) }

/// Whether submission accepts this command word, for a caller replaying a
/// recorded list that may hold commands outside the documented paths.
#[no_mangle]
pub extern "C" fn ge_accepts(command: u32) -> i32 { check(Command(command)) as i32 }
#[no_mangle]
pub unsafe extern "C" fn ge_stage(ge: *const Ge) -> u32 { ge.as_ref().map_or(0, |ge| ge.stage) }

#[cfg(test)]
mod tests {
    use super::*;
    const BASE: u32 = 0x0800_0000;
    struct Rig { ram: Vec<u8>, draws: Vec<Vertex>, base: u32 }
    impl Rig {
        fn new() -> Self { Self { ram: vec![0; 8192], draws: Vec::new(), base: BASE } }
        /// A rig whose memory is the Vita3K-free equivalent of PSP VRAM, for
        /// the recorded transfers that address it through its mirrors.
        fn vram(len: usize) -> Self { Self { ram: vec![0; len], draws: Vec::new(), base: 0x0400_0000 } }
        fn words(&mut self, offset: usize, words: &[u32]) {
            for (i, word) in words.iter().enumerate() {
                self.ram[offset + 4*i..offset + 4*i+4].copy_from_slice(&word.to_le_bytes());
            }
        }
        fn run(&mut self, ge: &mut Ge, stall: u32, budget: u32) -> i32 {
            unsafe { ge_run_memory(ge, stall, budget, Some(read), Some(write), Some(draw), (self as *mut Self).cast()) }
        }
    }
    extern "C" fn read(p: *mut c_void, addr: u32, n: u32) -> *const u8 { write(p, addr, n) }
    extern "C" fn write(p: *mut c_void, addr: u32, n: u32) -> *mut u8 {
        let r = unsafe { &mut *p.cast::<Rig>() };
        let Some(start) = addr.checked_sub(r.base).map(|a| a as usize) else { return core::ptr::null_mut() };
        r.ram.get_mut(start..start + n as usize).map_or(core::ptr::null_mut(), |s| s.as_mut_ptr())
    }
    extern "C" fn draw(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, _: *const Raster) -> i32 {
        unsafe { (&mut *p.cast::<Rig>()).draws.extend_from_slice(slice::from_raw_parts(v, n as usize)); }
        0
    }

    /// What each draw samples as colours, from a host that keeps textures or
    /// one that does not, and how many it was given.
    struct Sampler { ram: Vec<u8>, vram: Vec<u8>, kept: std::collections::HashMap<u32,Vec<u32>>, held: usize, drawn: Vec<(u32,u32,Vec<u32>)>, given: usize, order: Vec<u32> }
    impl Sampler {
        extern "C" fn read(p: *mut c_void, at: u32, n: u32) -> *const u8 { Self::write(p, at, n) }
        extern "C" fn write(p: *mut c_void, at: u32, n: u32) -> *mut u8 {
            let host = unsafe { &mut *p.cast::<Self>() };
            let (memory, from) = if at < BASE { (&mut host.vram, at - 0x0400_0000) } else { (&mut host.ram, at - BASE) };
            memory.get_mut(from as usize..(from+n) as usize).map_or(core::ptr::null_mut(), |s| s.as_mut_ptr())
        }
        extern "C" fn reserve(_: *mut c_void, _: *const Surface) -> i32 { 0 }
        extern "C" fn forget(_: *mut c_void, _: *const Surface) {}
        extern "C" fn store(_: *mut c_void, _: *const Surface, _: u32, _: u32, p: *mut *const u32, n: *mut u32) -> i32 {
            static BLANK: [u32;512*512] = [0;512*512];
            unsafe { (*p, *n) = (BLANK.as_ptr(), 512); }
            0
        }
        extern "C" fn held(p: *mut c_void, serial: u32) -> i32 { unsafe { (*p.cast::<Self>()).kept.contains_key(&serial) as i32 } }
        extern "C" fn draw(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let (host, r) = unsafe { (&mut *p.cast::<Self>(), &*r) };
            if r.primitive == 0 || r.texture.is_null() { return 0 }
            let count = (r.texture_width*r.texture_height) as usize;
            let texels = || if r.palette.is_null() { unsafe { slice::from_raw_parts(r.texture.cast::<u32>(), count) }.to_vec() }
                else { unsafe { slice::from_raw_parts(r.texture, count).iter().map(|&i| r.palette.add(i as usize).read()).collect() } };
            let colors = if r.texture_kept != 0 {
                assert!(host.held > 0);
                if !host.kept.contains_key(&r.texture_serial) {
                    host.given += 1;
                    if host.order.len() == host.held { let oldest = host.order.remove(0); host.kept.remove(&oldest); }
                    host.order.push(r.texture_serial);
                    host.kept.insert(r.texture_serial, texels());
                }
                host.kept[&r.texture_serial].clone()
            } else { assert!(r.palette.is_null()); texels() };
            // What lies beside a narrower level is never sampled.
            let mut colors = colors;
            if r.texture_levels > 1 {
                let (sizes, width) = (r.pixel[29], r.texture_width as usize);
                let mut row = 0;
                for level in 0..r.texture_levels as usize {
                    let size = sizes[level/3] as u32 >> (8*(level%3));
                    let (across, down) = (1usize << (size&15), 1usize << (size>>4&15));
                    if sizes[3] != 0.0 { row = level*sizes[3] as usize; }
                    let end = if sizes[3] != 0.0 { row + sizes[3] as usize } else { row + down };
                    for y in row+down..end { colors[y*width..(y+1)*width].fill(0); }
                    for y in row..row+down { colors[y*width+across..(y+1)*width].fill(0); }
                    row += down;
                }
            }
            host.drawn.push((r.texture_width, r.texture_height, colors));
            0
        }
        fn new(held: usize) -> Self { Self { ram: vec![0;0x4_0000], vram: vec![0;vram::VRAM as usize], kept: Default::default(), held, drawn: vec![], given: 0, order: vec![] } }
        fn run(&mut self, ge: &mut Ge, words: &[u32]) {
            for (i, word) in words.iter().enumerate() { self.ram[4*i..4*i+4].copy_from_slice(&word.to_le_bytes()); }
            let buffers = Buffers { reserve: Self::reserve, store: Self::store, forget: Self::forget, depth: None,
                texture: if self.held > 0 { Some(Self::held) } else { None }, aside: None, forget_depth: None, recasts: 0, mesh_held: None, mesh_keep: None };
            assert_eq!(unsafe { ge_start(ge, BASE) }, 0);
            assert_eq!(unsafe { ge_run_buffers(ge, 0, 1<<20, Some(Self::read), Some(Self::write), &buffers, Some(Self::draw), (self as *mut Self).cast()) }, 0,
                "fault {:08x}", ge.fault);
        }
    }

    /// What a read gave is only there until the next one: a host may put
    /// everything it reads together in one place.
    #[test]
    fn commands_are_checked_as_they_are_listed() {
        let mut random = 0x9e37_79b9_7f4a_7c15_u64;
        for opcode in 0..=255u8 {
            let look = |data: u32| assert_eq!(check(Command(u32::from(opcode) << 24 | data)), supported(opcode, data), "{opcode:02x} {data:06x}");
            for data in [0, 0xff_ffff] { look(data); }
            for a in 0..24 { for b in 0..=a { look(1 << a | 1 << b); look((1 << a) - (1 << b)); } }
            for _ in 0..4096 {
                random ^= random << 13; random ^= random >> 7; random ^= random << 17;
                look(random as u32 >> 8 & (random >> 32) as u32 >> 8);
            }
        }
    }

    #[test]
    fn vertices_outlive_the_texture_read_between_them() {
        struct Host { ram: Vec<u8>, given: Vec<u8>, passing: bool, corners: Vec<[u32;5]> }
        extern "C" fn read_p(p: *mut c_void, at: u32, n: u32) -> *const u8 {
            let host = unsafe { &mut *p.cast::<Host>() };
            let from = (at - BASE) as usize;
            if !host.passing { return host.ram[from..].as_ptr() }
            host.given.fill(0xee);
            host.given[..n as usize].copy_from_slice(&host.ram[from..from+n as usize]);
            host.given.as_ptr()
        }
        extern "C" fn draw_p(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let host = unsafe { &mut *p.cast::<Host>() };
            assert_ne!(unsafe { (*r).texture_width }, 0);
            for v in unsafe { slice::from_raw_parts(v, n as usize) } { host.corners.push([v.x, v.y, v.z, v.u, v.v].map(f32::to_bits)); }
            0
        }
        // A line of 40 letters, sprites from one 128 by 64 texture.
        let draw = |passing| {
            let mut host = Host { ram: vec![0x55;0x1_0000], given: vec![0;0x1_0000], passing, corners: vec![] };
            for i in 0..40u16 {
                let corner = |k: u16| [8*(i%16)+8*k, 8*k, 10*i+8*k, 100+8*k, 5];
                for (k, v) in corner(0).into_iter().chain(corner(1)).enumerate() {
                    let at = 0x1000 + i as usize*20 + 2*k;
                    host.ram[at..at+2].copy_from_slice(&v.to_le_bytes());
                }
            }
            let words = [0x1008_0000u32,0x9c00_0000,0x9d04_0200,0xd200_0003,0xd400_0000,0xd500_0000|271<<10|479,0x1600_0000|271<<10|479,
                0x1e00_0001,0x1280_0102|0x80_0000,0x0100_1000,0xa000_4000,0xa808_0080,0xb800_0607,0xc300_0003,0xc700_0101,0xc900_0103,0xcb00_0000,
                0x0406_0000|80,0x0f00_0000,0x0c00_0000];
            for (i, w) in words.iter().enumerate() { host.ram[4*i..4*i+4].copy_from_slice(&w.to_le_bytes()); }
            let mut ge = Ge::new();
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            assert_eq!(unsafe { ge_run(&mut ge, 0, 1000, Some(read_p), Some(draw_p), (&mut host as *mut Host).cast()) }, 0, "{:08x}", ge.fault);
            host.corners
        };
        let steady = draw(false);
        assert_eq!(steady.len(), 240);
        assert!(draw(true) == steady);
    }

    /// Kept textures look as decoded ones do, whatever changes between draws
    /// and between runs, and however few the backend has room for.
    #[test]
    fn kept_textures_are_what_would_be_decoded() {
        for (seed, held) in [(1u32,1),(2,3),(3,40),(4,400)] {
            let mut state = seed;
            let mut next = |n: u32| { state = state.wrapping_mul(1664525).wrapping_add(1013904223); (state>>8) % n };
            let (mut plain, mut keeping) = (Sampler::new(0), Sampler::new(held));
            let (mut a, mut b) = (Box::new(Ge::new()), Box::new(Ge::new()));
            for i in 0x8000..0x4_0000 { let v = next(256) as u8; plain.ram[i] = v; keeping.ram[i] = v; }
            for i in 0x10_0000..0x12_0000 { let v = next(256) as u8; plain.vram[i] = v; keeping.vram[i] = v; }
            let corners: Vec<u8> = [0u32,!0,0,0, 8|8<<16,!0,8|8<<16,0].iter().flat_map(|w| w.to_le_bytes()).collect();
            plain.ram[0x7000..0x7020].copy_from_slice(&corners);
            keeping.ram[0x7000..0x7020].copy_from_slice(&corners);
            let mut name = 1;
            for run in 0..60 {
                let mut words = vec![0x1008_0000,0x9c00_0000,0x9d04_0200,0xd200_0003,0xd400_0000,0xd500_0000|271<<10|479,0x1600_0000|271<<10|479,
                    0xd300_0000,0x1e00_0001,0x1280_011e,0xc700_0101,0xc900_0103];
                // Without TEXFLUSH the GE's own cache still has older bytes.
                if next(4) != 0 { words.push(0xcb00_0000); }
                for _ in 0..30 {
                    // One of a few textures, in ordinary or video memory.
                    {
                    let which = next(8);
                    // From one of three setups each where many should be kept.
                    let mut setup = if held < 40 { next(1<<24) } else { which*77 + next(3)*1999 + 1 };
                    let mut next = |n: u32| { setup = setup.wrapping_mul(1664525).wrapping_add(1013904223); (setup>>8) % n };
                    let (bank, at) = if which < 6 { (0x0008_0000, 0x8000 + which*0x4000) } else { (0x0004_0000, 0x10_0000 + (which-6)*0x8000) };
                    let format = [3,4,5,5,4,1,6,7][which as usize];
                    let max = next(3)*next(2);
                    let shared = next(4) != 0;
                    words.extend([0xb000_0000|(0x3_0000 + next(3)*0x400), 0xb108_0000, 0xc500_0000|[0xff03,0xff00,0xff01,0x1_ff03,0x0f0b][next(5) as usize], 0xc400_0020]);
                    words.extend([0xc300_0000|format, 0xc200_0000|max<<16|(!shared as u32)<<8|next(2), 0xc600_0000|if max>0 {4} else {0}, 0xc800_0000|next(3)]);
                    for level in 0..=max {
                        words.extend([(0xa0+level)<<24|(at+level*0x1000), (0xa8+level)<<24|bank<<0|(64>>level).max(16), (0xb8+level)<<24|(6-level)<<8|(6-level)]);
                    }
                    }
                    if next(6) == 0 { words.push(0xcb00_0000); }
                    words.extend([0x0108_0000&0xff00_0000|0x7000, 0x0406_0002]);
                    if next(8) == 0 {
                        // A transfer into one of the textures, mostly then TEXFLUSH.
                        let video = next(2);
                        words.extend([0xb200_0000|0x3_2000, 0xb308_0040, 0xb400_0000|if video==1 {0x10_0000} else {0x8000+next(4)*0x4000}, 0xb500_0040|if video==1 {0x4_0000} else {0x8_0000},
                            0xeb00_0000|next(8)<<10, 0xec00_0000|next(16)<<10, 0xee00_0000|3<<10|15, 0xea00_0001]);
                        if next(3) != 0 { words.push(0xcb00_0000); }
                    }
                }
                words.extend([0x0f00_0000,0x0c00_0000]);
                if run%3 == 0 {
                    name += 1;
                    let (at, v) = (0x8000 + next(0x3_8000) as usize, next(256) as u8);
                    plain.ram[at] = v; keeping.ram[at] = v;
                    let at = 0x10_0000 + next(0x1_0000) as usize;
                    plain.vram[at] = v; keeping.vram[at] = v;
                }
                unsafe { ge_memory(&mut *b, if seed == 2 { 0 } else { name }); }
                plain.run(&mut a, &words);
                keeping.run(&mut b, &words);
                assert_eq!(plain.drawn.len(), keeping.drawn.len());
                for (i, (x, y)) in plain.drawn.iter().zip(&keeping.drawn).enumerate() { assert!(x == y, "seed {seed} run {run} draw {i}"); }
                assert_eq!(plain.ram[0x8000..], keeping.ram[0x8000..]);
                plain.drawn.clear(); keeping.drawn.clear();
            }
            if held == 400 { assert!(keeping.given < 900, "{} of 1800 decoded", keeping.given); }
        }
    }

    /// The suite's case "texture cache flush", with every texture kept.
    #[test]
    fn a_kept_texture_stays_in_the_texture_cache_until_it_is_flushed() {
        let mut host = Sampler::new(100);
        let mut ge = Box::new(Ge::new());
        host.ram[0x8000..0x8100].fill(0x11);
        host.ram[0x9000..0x9100].fill(0x77);
        host.ram[0x7018..0x701c].copy_from_slice(&(8u32|8<<16).to_le_bytes());
        let copy = |from: u32, words: &mut Vec<u32>| words.extend([0xb200_0000|from, 0xb308_0010, 0xb400_8000, 0xb508_0010,
            0xeb00_0000, 0xec00_0000, 0xee00_0000|3<<10|15, 0xea00_0001]);
        let mut words = vec![0x1008_0000,0x9c00_0000,0x9d04_0200,0xd200_0003,0xd400_0000,0xd500_0000|271<<10|479,0x1600_0000|271<<10|479,
            0xd300_0000,0x1e00_0001,0x1280_011e,0xc700_0101,0xc900_0103,0xc300_0003,0xc200_0000,0xb800_0202,0xc600_0000,0xa000_8000,0xa808_0010,0xcb00_0000];
        let draw = [0x0100_7000,0x0406_0002];
        words.extend(draw);
        copy(0x9000, &mut words);
        words.extend(draw);
        words.push(0xcb00_0000);
        words.extend(draw);
        copy(0xa000, &mut words);
        words.extend([0x0f00_0000,0x0c00_0000]);
        for run in 0..3 {
            host.ram[0xa000..0xa100].fill(0x11);
            host.run(&mut ge, &words);
            let texels: Vec<u32> = host.drawn.drain(..).map(|(_,_,t)| t[0]).collect();
            assert_eq!(texels, [0x1111_1111,0x1111_1111,0x7777_7777], "run {run}");
        }
    }

    /// Reads put off until later leave the texture cache as they would have at
    /// once, however many and long they are. (Where two share a line it may
    /// lose what it held of the one not read again.)
    #[test]
    fn a_late_read_leaves_the_texture_cache_as_it_would_have() {
        let mut state = 7u32;
        let mut next = |n: u32| { state = state.wrapping_mul(1664525).wrapping_add(1013904223); (state>>8) % n };
        let mut memory = Sampler::new(0);
        for byte in &mut memory.ram { *byte = next(256) as u8; }
        let user = (&raw mut memory).cast();
        let host = Host { read: Sampler::read, write: None, draw: None, buffers: None, user, guest: user };
        // Textures side by side, none over another.
        let mut places = vec![];
        let mut at = BASE;
        while at < BASE + 0x3_8000 {
            let len: u32 = [16,64,200,512,2048,8192,8320,9000,20000][next(9) as usize];
            places.push((at,len));
            at += len.next_multiple_of(128);
        }
        let held = |textures: &TextureCache| {
            let mut lines: Vec<_> = (0..64).filter(|&i| textures.lines[i] != texels::NO_LINE).map(|i| (textures.used[i], textures.lines[i], textures.cache[i])).collect();
            lines.sort_by_key(|line| line.0);
            lines.iter().map(|&(_, at, line)| (at, line.valid, (0..128).map(|i| if line.valid>>i&1 != 0 { line.bytes[i] } else { 0 }).collect::<Vec<_>>())).collect::<Vec<_>>()
        };
        let (mut late, mut early) = (Box::new(TextureCache::new()), Box::new(TextureCache::new()));
        for round in 0..2000 {
            if next(10) == 0 { late.flush(); early.flush(); }
            let few = 1 + next(places.len() as u32) as usize;
            for _ in 0..next(90) {
                let (address,len) = places[next(few as u32) as usize];
                late.touch(&[(address,len)], &host);
                let mut out = vec![0;len as usize];
                early.read(address, unsafe { slice::from_raw_parts(Sampler::read(user,address,len),len as usize) }, &mut out);
            }
            late.settle(&host);
            assert!(held(&late) == held(&early), "round {round}");
        }
    }

    #[test]
    fn a_texture_is_decoded_once() {
        let mut host = Sampler::new(100);
        let mut ge = Box::new(Ge::new());
        for (i, byte) in host.ram[0x8000..].iter_mut().enumerate() { *byte = (i*7 >> 3) as u8; }
        let mut words = vec![0x1008_0000,0x9c00_0000,0x9d04_0200,0xd200_0003,0xd400_0000,0xd500_0000|271<<10|479,0x1600_0000|271<<10|479,
            0xd300_0000,0x1e00_0001,0x1280_011e,0xc700_0101,0xc900_0103,0xc300_0004,0xc200_0001,0xc500_ff03,0xb003_0000,0xb108_0000,0xb800_0606,0xc600_0000];
        for i in 0..40 { words.extend([0xcb00_0000,0xc400_0002,0xa000_8000|(i&3)<<11,0xa808_0040,0x0100_7000,0x0406_0002]); }
        words.extend([0x0f00_0000,0x0c00_0000]);
        host.ram[0x7018..0x701c].copy_from_slice(&(8u32|8<<16).to_le_bytes());
        for _ in 0..3 { host.run(&mut ge, &words); }
        assert_eq!((host.drawn.len(), host.given), (120,4));
        host.ram[0x8000] ^= 1;
        host.run(&mut ge, &words);
        assert_eq!(host.given, 5, "one byte of one texture");
    }

    /// The heights a backend is asked to hold for one draw in this region,
    /// cut by a scissor that ends at `bottom`.
    fn reserved_heights(region: u32, bottom: u32) -> Vec<u32> {
        struct Host { rig: Rig, vram: Rig, heights: Vec<u32>, blank: Vec<u32> }
        extern "C" fn read_h(p: *mut c_void, addr: u32, n: u32) -> *const u8 { write_h(p, addr, n) }
        extern "C" fn write_h(p: *mut c_void, addr: u32, n: u32) -> *mut u8 {
            let host = unsafe { &mut *p.cast::<Host>() };
            let rig = if addr < BASE { &mut host.vram } else { &mut host.rig };
            write((rig as *mut Rig).cast(), addr, n)
        }
        extern "C" fn draw_h(_: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, _: *const Raster) -> i32 { 0 }
        extern "C" fn reserve(p: *mut c_void, s: *const Surface) -> i32 {
            unsafe { (*p.cast::<Host>()).heights.push((*s).height) };
            0
        }
        extern "C" fn store(p: *mut c_void, _: *const Surface, _: u32, _: u32, pixels: *mut *const u32, across: *mut u32) -> i32 {
            unsafe { *pixels = (*p.cast::<Host>()).blank.as_ptr(); *across = 1024; }
            0
        }
        extern "C" fn forget(_: *mut c_void, _: *const Surface) {}
        let mut host = Host { rig: Rig::new(), vram: Rig::vram(vram::VRAM as usize), heights: Vec::new(), blank: vec![0; 1024*1024] };
        host.rig.words(0, &[0x1008_0000, 0x0100_1000, 0x1280_011c, 0x9c00_0000, 0x9d00_0200, 0xd200_0003,
            0x1600_0000 | region << 10 | 1023, 0xd500_0000 | bottom << 10 | 479, 0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
        let mut ge = Ge::new();
        let buffers = Buffers { reserve, store, forget, depth: None, texture: None, aside: None, forget_depth: None, recasts: 0, mesh_held: None, mesh_keep: None };
        unsafe {
            assert_eq!(ge_start(&mut ge, BASE), 0);
            assert_eq!(ge_run_buffers(&mut ge, 0, 1024, Some(read_h), Some(write_h), &buffers, Some(draw_h), (&mut host as *mut Host).cast()), 0);
        }
        host.heights
    }

    #[test]
    fn a_buffer_is_no_taller_than_what_can_be_drawn() {
        assert_eq!(reserved_heights(271, 271), [272]);
        assert_eq!(reserved_heights(1023, 271), [272], "the region left at its largest");
        assert_eq!(reserved_heights(1023, 511), [512]);
        assert_eq!(reserved_heights(271, 1023), [272]);
        assert_eq!(reserved_heights(271, 63), [272], "a small scissor keeps the buffer");
        assert_eq!(reserved_heights(63, 1023), [64]);
    }

    #[test]
    fn stall_call_and_budget_preserve_list_position() {
        let mut r = Rig::new();
        let mut ge = Ge::new();
        r.words(0, &[0x1008_0000, 0x0a00_0020, 0x0f00_0000, 0x0c00_0000]);
        r.words(32, &[0x55ab_cdef, 0x0b00_0000]);
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(r.run(&mut ge, BASE+32, 1), 2);
        assert_eq!(r.run(&mut ge, BASE+32, 100), 1);
        assert_eq!(ge.state.register(0x55), 0);
        assert_eq!(r.run(&mut ge, 0, 100), 0);
        assert_eq!(ge.state.register(0x55), 0xabcdef);
    }

    /// The identity matrices, a viewport of 256 a side and the register words
    /// before them, for a list that draws transformed vertices.
    fn transformed(list: &mut Vec<u32>) {
        let one = |list: &mut Vec<u32>, start: u32, number: u32, columns: usize, rows: usize| {
            list.push(number<<24);
            for r in 0..rows { for c in 0..columns {
                list.push(start<<24 | if r==c { 0x3f8000 } else { 0 });
            } }
        };
        one(list,0x3b,0x3a,3,4); one(list,0x3d,0x3c,3,4); one(list,0x3f,0x3e,4,4);
        for (register,value) in [(0x42,256.0f32),(0x43,256.0),(0x44,1.0),(0x45,0.0),(0x46,0.0),(0x47,0.0)] {
            list.push(register<<24 | value.to_bits()>>8);
        }
        list.extend([0x1600_0000 | (271<<10) | 479, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0xe900_00ff,
            0xd400_0000, 0xd500_0000 | (271<<10) | 479, 0xd600_0000, 0xd700_ffff]);
    }
    fn play(r: &mut Rig, list: &[u32]) -> Ge {
        let mut ge = Ge::new();
        r.words(0, list);
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(r.run(&mut ge, 0, 10000), 0, "fault {:08x}", ge.fault);
        ge
    }

    #[test]
    fn separate_specular_lighting_gives_a_second_colour() {
        let mut r = Rig::new();
        let mut list = vec![0x1008_0000];
        transformed(&mut list);
        list.extend([0x0100_1000, 0x1200_01fc, 0x1700_0001, 0x1800_0001, 0x5e00_0001, 0x5f00_0001,
            0x653f_8000, 0x91ff_ffff, 0x5700_ff00, 0x5b3f_8000, 0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
        for (i,(x,y)) in [(0.1f32,0.1f32),(0.5,0.1),(0.1,0.5)].into_iter().enumerate() {
            r.words(4096+28*i, &[!0, 0, 0, 1.0f32.to_bits(), x.to_bits(), y.to_bits(), 0]);
        }
        play(&mut r, &list);
        assert_eq!(r.draws.iter().map(|v| (v.rgba & 0xff_ffff, v.specular)).collect::<Vec<_>>(), [(0,0xff00);3]);
    }

    /// A line with an end past the near plane loses that part of it, and a
    /// point there is not drawn.
    #[test]
    fn a_line_is_cut_at_the_near_plane() {
        let mut r = Rig::new();
        let mut list = vec![0x1008_0000];
        transformed(&mut list);
        list.extend([0x1c00_0001, 0x0100_1000, 0x1200_0180, 0x0401_0002, 0x0100_1000, 0x0400_0002,
            0x0f00_0000, 0x0c00_0000]);
        // From z -3 to 1 with w 1: the plane is half of the way.
        r.words(4096, &[0.0f32.to_bits(), 0.25f32.to_bits(), (-3.0f32).to_bits(),
            0.5f32.to_bits(), 0.25f32.to_bits(), 1.0f32.to_bits()]);
        play(&mut r, &list);
        let xs: Vec<_> = r.draws.iter().map(|v| v.x).collect();
        let (left,right) = (xs.iter().cloned().fold(f32::MAX,f32::min), xs.iter().cloned().fold(0.0,f32::max));
        assert_eq!((left,right), (64.0,129.0));
    }

    #[test]
    fn antialiased_lines_replace_vertex_alpha_with_pixel_coverage() {
        for (y, expected_alpha) in [(12.5f32, 128), (12.25f32, 64)] {
            let mut r = Rig::new();
            let words = [0x1008_0000, 0x0100_1000, 0x1280_019c, 0x2500_0001,
                0x1604_3ddf, 0x9d00_0200, 0xd200_0003, 0xd504_3ddf,
                0x0401_0002, 0x0f00_0000, 0x0c00_0000];
            r.words(4096, &[0x2512_3456, 8.0f32.to_bits(), y.to_bits(), 0,
                0x2512_3456, 16.0f32.to_bits(), y.to_bits(), 0]);
            play(&mut r, &words);
            assert_eq!(r.draws.len(), 8*6);
            assert!(r.draws.iter().all(|v| v.rgba == (expected_alpha<<24)|0x123456));
        }
    }

    #[test]
    fn antialiased_textured_lines_sample_cross_neighbor() {
        // Horizontal (x-major) AA textured line with 16x16 texture:
        // y=12.75 lies below pixel centre 12.5 (distance < 0 -> y+1 = 13.5),
        // y=12.25 lies above pixel centre 12.5 (distance > 0 -> y-1 = 11.5).
        for (aa, y, expected_v) in [(1u32, 12.75f32, 13.5/16.0), (1, 12.25, 11.5/16.0), (0, 12.25, 0.0)] {
            let mut r = Rig::new();
            let words = [0x1008_0000, 0x0100_1000, 0x1280_019f, 0x1e00_0001, 0x2500_0000 | aa,
                0xa000_0800, 0xa808_0010, 0xb800_0404, 0xc300_0003, 0xc700_0101, 0xc900_0103,
                0x1604_3ddf, 0x9d00_0200, 0xd200_0003, 0xd504_3ddf,
                0x0401_0002, 0x0f00_0000, 0x0c00_0000];
            r.words(4096, &[0, 0, 0xffff_ffff, 8.0f32.to_bits(), y.to_bits(), 0,
                0, 0, 0xffff_ffff, 16.0f32.to_bits(), y.to_bits(), 0]);
            play(&mut r, &words);
            assert_eq!(r.draws.len(), if aa == 1 { 8*6 } else { 6 });
            assert!(r.draws.iter().all(|v| (v.v - expected_v).abs() < 1e-6 && v.q == 1.0),
                "aa={aa} y={y} got v={} expected={expected_v}", r.draws[0].v);
        }
    }

    #[test]
    fn fog_registers_past_the_finite_numbers_count_by_their_signs() {
        let float24=|bits:u32| nativeres_core::ge_state::float24(bits);
        let (inf,minus_nan)=(float24(0x7f8000),float24(0xffc000));
        let none=fog_factor(0.0,0.0,0.0);
        let full=fog_factor(-1.0,0.0,1.0);
        let most=fog_factor(1.0,1.0,1.0);
        assert_eq!(none,0.0);
        assert_eq!(full,0.0);
        assert_eq!(fog_factor(-5.0,inf,minus_nan),0.0);
        assert_eq!(fog_factor(-5.0,inf,inf),most);
        assert_eq!(fog_factor(-5.0,inf,0.0),0.0);
        assert_eq!(fog_factor(-5.0,10.0,inf),most);
        assert_eq!(fog_factor(-5.0,10.0,minus_nan),0.0);
    }

    #[test]
    fn tall_flat_edge_adds_only_the_outer_pixel_of_the_span() {
        let p=|x,y| Vertex{x,y,..Vertex::default()};
        let tall=TallEdges::of([p(2.0,-1600.0),p(12.0,12.0),p(2.0,1600.0)]).unwrap();
        assert_eq!(tall.runs(12,0,20),[(2,12),(0,1)]);
        assert_eq!(tall.runs(12,1,20),[(2,12),(0,0)]);
        let right=TallEdges::of([p(9.0,-1600.0),p(0.0,12.0),p(9.0,1600.0)]).unwrap();
        assert_eq!(right.runs(12,0,20),[(0,9),(11,12)]);
        let regular=TallEdges::of([p(2.0,-1200.0),p(12.0,12.0),p(2.0,1200.0)]).unwrap();
        assert_eq!(regular.runs(12,0,20),[(2,12),(0,0)]);
        assert!(TallEdges::of([p(2.0,0.0),p(12.0,12.0),p(2.0,272.0)]).is_none());
    }

    /// In the quick mode a mesh's vertices go to the backend once each, however
    /// many triangles they are of, and the triangles are the same.
    #[test]
    fn a_quick_mesh_names_its_vertices() {
        type Seen = (Rig, Vec<[[f32;2];3]>, usize);
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 {
            write(unsafe { &raw mut (*p.cast::<Seen>()).0 }.cast(), address, n)
        }
        extern "C" fn triangles(p: *mut c_void, v: *const Vertex, n: u32, order: *const u16, count: u32, _: *const Raster) -> i32 {
            let seen = unsafe { &mut *p.cast::<Seen>() };
            let v = unsafe { slice::from_raw_parts(v, n as usize) };
            let order = if order.is_null() { (0..n as u16).collect() } else { unsafe { slice::from_raw_parts(order, count as usize) }.to_vec() };
            seen.1.extend(order.chunks(3).map(|t| [0, 1, 2].map(|k| [v[t[k] as usize].x, v[t[k] as usize].y])));
            seen.2 += v.len();
            0
        }
        // A strip of 8 by 1 squares, and one that is longer than a batch.
        for squares in [8u32, 200] {
            let run = |quick: i32| {
                let mut seen: Seen = (Rig::new(), Vec::new(), 0);
                let mut list = vec![0x9c00_0000, 0x9d04_0200, 0xd400_0000, 0xd500_0000 | 271<<10 | 479, 0x1500_0000, 0x1600_0000 | 271<<10 | 479,
                    0xd600_0000, 0xd700_ffff, 0x4243_7000, 0x43c3_0800, 0x4446_fffe, 0x4545_0000, 0x4645_0000, 0x4746_fffe,
                    0x4c00_0000 | (2048-240)*16, 0x4d00_0000 | (2048-136)*16, 0x5000_0001];
                for (at, rows, columns) in [(0x3a, 4, 3), (0x3c, 4, 3), (0x3e, 4, 4)] {
                    list.push(at << 24);
                    for i in 0..rows*columns { list.push((at+1) << 24 | if i/columns == i%columns { 0x3f_8000 } else { 0 }); }
                }
                list.extend([0x1200_0000 | 3<<7 | 7<<2, 0x1000_0000 | (BASE+0x400)>>8 & 0xf_0000, 0x0100_0000 | (BASE+0x400) & 0xff_ffff,
                    0x0400_0000 | 4<<16 | 2*(squares+1), 0x0f00_0000, 0x0c00_0000]);
                seen.0.words(0, &list);
                let corners: Vec<u32> = (0..2*(squares+1)).flat_map(|i| [0xff00_ff00, ((i/2) as f32/squares as f32 - 0.5).to_bits(),
                    ((i%2) as f32*0.5 - 0.25).to_bits(), 0]).collect();
                seen.0.words(0x400, &corners);
                let mut ge = Ge::new();
                unsafe { ge_quick(&mut ge, quick); }
                assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
                assert_eq!(unsafe { ge_run(&mut ge, 0, 1000, Some(memory), Some(triangles), (&raw mut seen).cast()) }, 0);
                (seen.1, seen.2)
            };
            let ((one, each), (named, once)) = (run(0), run(1));
            assert_eq!((one.len(), each), (2*squares as usize, 6*squares as usize));
            // A sixteenth is what the plain floats may differ from the GE's by.
            assert_eq!(one.len(), named.len());
            for (a, b) in one.iter().flatten().flatten().zip(named.iter().flatten().flatten()) { assert!((a - b).abs() <= 1.0/16.0, "{a} {b}"); }
            // A batch takes 192, and the next starts with two of them again.
            assert!(once <= 2*(squares as usize+1) + 2*(squares as usize/95 + 1), "{once}");
        }
    }
    /// Strips of columns that clear one rectangle between them are drawn as
    /// that, and any others as they are.
    #[test]
    fn strips_that_clear_a_rectangle_are_one() {
        let run = |strips: &[&[[u32; 3]]], quick: i32| {
            let mut rig = Rig::new();
            let mut list = vec![0x9c00_0000, 0x9d04_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479, 0xd500_0000 | 271<<10 | 479, 0xd300_0501,
                0x1200_0000 | BARE, 0x1008_0000];
            for (i, strip) in strips.iter().enumerate() {
                let at = 0x400 + 0x200*i;
                list.extend([0x0100_0000 | at as u32, 0x0404_0000 | strip.len() as u32]);
                let mut halves = strip.concat(); halves.resize(halves.len().next_multiple_of(2), 0);
                rig.words(at, &halves.chunks(2).map(|c| c[0] | c[1] << 16).collect::<Vec<_>>());
            }
            list.extend([0x0f00_0000, 0x0c00_0000]);
            rig.words(0, &list);
            let mut ge = Ge::new();
            unsafe { ge_quick(&mut ge, quick); }
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            assert_eq!(rig.run(&mut ge, 0, 1000), 0);
            // (How many vertices, and how often each pixel is covered.)
            let mut covered = vec![0u8; 480*272];
            for t in rig.draws.chunks(3) {
                let (low, high) = (|k: fn(&Vertex) -> f32| t.iter().map(k).fold(f32::MAX, f32::min), |k: fn(&Vertex) -> f32| t.iter().map(k).fold(f32::MIN, f32::max));
                let side = |a: &Vertex, b: &Vertex, x: f32, y: f32| (b.x-a.x)*(y-a.y) - (b.y-a.y)*(x-a.x);
                for y in low(|v| v.y).max(0.0) as usize..(high(|v| v.y) as usize).min(272) { for x in low(|v| v.x).max(0.0) as usize..(high(|v| v.x) as usize).min(480) {
                    // (Off the diagonals.)
                    let (px, py) = (x as f32 + 0.501, y as f32 + 0.4987);
                    let s = [side(&t[0], &t[1], px, py), side(&t[1], &t[2], px, py), side(&t[2], &t[0], px, py)];
                    if s.iter().all(|&s| s >= 0.0) || s.iter().all(|&s| s <= 0.0) { covered[480*y + x] += 1; }
                } }
            }
            (rig.draws.len(), covered)
        };
        let ladder = |top: u32, bottom: u32, z: u32| (0..=30).flat_map(|i| [[16*i, top, z], [16*i, bottom, z]]).collect::<Vec<_>>();
        let (a, b, c) = (ladder(0, 32, 9), ladder(32, 64, 9), ladder(64, 100, 9));
        let (one, pixels) = run(&[&a, &b, &c], 3);
        assert_eq!((one, &pixels), (6, &run(&[&a, &b, &c], 0).1));
        assert!(pixels[..480*100].iter().all(|&n| n == 1) && pixels[480*100..].iter().all(|&n| n == 0));
        // Not at another depth, nor with a gap, nor a crooked or a short one.
        assert_eq!(run(&[&a, &ladder(32, 64, 8)], 3).0, 12);
        assert_eq!(run(&[&a, &c], 3).0, 12);
        let mut crooked = b.clone(); crooked[9][1] = 60;
        assert_eq!(run(&[&a, &crooked, &c], 3).0, 6 + run(&[&crooked], 0).0 + 6);
        assert_eq!(run(&[&b[..61]], 3).0, run(&[&b[..61]], 0).0);
    }
    /// A texture declared larger than the drawn buffer it is: triangles on the
    /// screen go to the backend as they are if they sample only what the
    /// buffer holds.
    #[test]
    fn a_mesh_samples_a_buffer_smaller_than_its_texture() {
        type Seen = (Rig, Vec<(u32, bool)>);
        extern "C" fn capture(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let r = unsafe { &*r };
            if r.clear == 0 { unsafe { (*p.cast::<Seen>()).1.push((r.source.address, !r.mesh.is_null())); } }
            0
        }
        extern "C" fn reserve(_: *mut c_void, _: *const Surface) -> i32 { 0 }
        extern "C" fn store(_: *mut c_void, _: *const Surface, _: u32, _: u32, _: *mut *const u32, _: *mut u32) -> i32 { 0 }
        extern "C" fn forget(_: *mut c_void, _: *const Surface) {}
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 {
            if (0x0400_0000..0x0420_0000).contains(&address) {
                static ZERO: [u8; 65536] = [0; 65536];
                return if n as usize <= ZERO.len() { ZERO.as_ptr() } else { core::ptr::null() };
            }
            write(unsafe { &raw mut (*p.cast::<Seen>()).0 }.cast(), address, n)
        }
        const BUFFERS: Buffers = Buffers { reserve, store, forget, depth: None, texture: None, aside: None, forget_depth: None, recasts: 0, mesh_held: None, mesh_keep: None };
        // The buffer has 32 rows, its texture 64. The last reads one more.
        for (u, v, mesh) in [(64u32, 32u32, true), (64, 33, false), (65, 32, true), (0x8000, 32, true)] {
            let mut rig = Rig::new();
            rig.words(0, &[
                0x1008_0000, 0x1200_0000 | 0x80_0100, 0xd300_0101,
                0x9c00_0000, 0x9d00_0040, 0xd200_0003, 0x1600_0000 | 31<<10 | 63, 0xd500_0000 | 31<<10 | 63,
                0x0100_1000, 0x0406_0002, 0xd300_0000,
                0x9c08_0000, 0x9d00_0040, 0x1600_0000 | 63<<10 | 63, 0xd500_0000 | 63<<10 | 63,
                0x1200_0000 | 0x80_0102, 0x1e00_0001, 0xa000_0000, 0xa804_0040, 0xb800_0606, 0xc300_0003,
                0xc600_0101, 0xc700_0101, 0xc900_0003, 0x5500_0000 | 0xff_ffff, 0x5800_00ff,
                0x0100_1020, 0x0403_0003, 0x0f00_0000, 0x0c00_0000,
            ]);
            rig.words(0x1000, &[0, 64<<16, 32]);
            // (Five halves each: u, v, x, y, z.)
            let corners = [[0, 0, 0, 0, 0], [u, 0, 64, 0, 0], [0, v, 0, 64, 0]].concat();
            rig.words(0x1020, &corners.chunks(2).map(|c| c[0] | c.get(1).unwrap_or(&0) << 16).collect::<Vec<u32>>());
            let mut seen: Seen = (rig, Vec::new());
            let mut ge = Ge::new();
            unsafe { ge_quick(&mut ge, 3); }
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            assert_eq!(unsafe { ge_run_buffers(&mut ge, 0, 1000, Some(memory), None, &BUFFERS, Some(capture), (&raw mut seen).cast()) }, 0);
            let sampled: Vec<bool> = seen.1.iter().filter(|&&(source, mesh)| source == 0x0400_0000 || mesh).map(|&(_, mesh)| mesh).collect();
            assert_eq!(sampled, if mesh { vec![true] } else { vec![] }, "{u} {v} {:x?}", seen.1);
        }
    }
    /// Models that a game copies one after another to the same place in video
    /// memory are found again by what they are, whatever lies between their
    /// strips, and never taken for each other.
    #[test]
    fn models_are_kept_that_take_turns_in_video_memory() {
        #[derive(Default)]
        struct Host { ram: Vec<u8>, vram: Vec<u8>, kept: std::collections::HashMap<u32,(Vec<u8>,Vec<u16>)>, drawn: Vec<Vec<Vec<u8>>>, given: usize }
        impl Host {
            extern "C" fn read(p: *mut c_void, at: u32, n: u32) -> *const u8 { Self::write(p, at, n) }
            extern "C" fn write(p: *mut c_void, at: u32, n: u32) -> *mut u8 {
                let host = unsafe { &mut *p.cast::<Self>() };
                let (memory, from) = if at < BASE { (&mut host.vram, at - 0x0400_0000) } else { (&mut host.ram, at - BASE) };
                memory.get_mut(from as usize..(from+n) as usize).map_or(core::ptr::null_mut(), |s| s.as_mut_ptr())
            }
            extern "C" fn held(p: *mut c_void, serial: u32) -> i32 { unsafe { (*p.cast::<Self>()).kept.contains_key(&serial) as i32 } }
            extern "C" fn draw(p: *mut c_void, _: *const Vertex, _: u32, order: *const u16, count: u32, r: *const Raster) -> i32 {
                let host = unsafe { &mut *p.cast::<Self>() };
                // (What the buffer holds already is drawn first.)
                let Some(mesh) = (unsafe { (*r).mesh.as_ref() }) else { return 0 };
                let (vertices, order) = if let Some(kept) = host.kept.get(&mesh.serial) { kept.clone() } else {
                    host.given += 1;
                    unsafe { (slice::from_raw_parts(mesh.vertices, mesh.bytes as usize).to_vec(), slice::from_raw_parts(order, count as usize).to_vec()) }
                };
                if mesh.serial != 0 { host.kept.insert(mesh.serial, (vertices.clone(), order.clone())); }
                let stride = mesh.stride as usize;
                host.drawn.push(order[..count as usize].iter().map(|&i| vertices[i as usize*stride..][..stride].to_vec()).collect());
                0
            }
        }
        let run = |quick: i32| {
            let mut host = Host { ram: vec![0;0x2_0000], vram: vec![0;vram::VRAM as usize], ..Default::default() };
            let mut ge = Ge::new();
            unsafe { ge_quick(&mut ge, quick); }
            for frame in 0..12u32 {
                let mut list = vec![0x9c00_0000, 0x9d04_0200, 0xd400_0000, 0xd500_0000 | 271<<10 | 479, 0x1500_0000, 0x1600_0000 | 271<<10 | 479,
                    0xd600_0000, 0xd700_ffff, 0x4243_7000, 0x43c3_0800, 0x4446_fffe, 0x4545_0000, 0x4645_0000, 0x4746_fffe,
                    0x4c00_0000 | (2048-240)*16, 0x4d00_0000 | (2048-136)*16, 0x5000_0001, 0x1200_0000 | 3<<7 | 7<<2];
                for (at, rows, columns) in [(0x3a, 4, 3), (0x3c, 4, 3), (0x3e, 4, 4)] {
                    list.push(at << 24);
                    for i in 0..rows*columns { list.push((at+1) << 24 | if i/columns == i%columns { 0x3f_8000 } else { 0 }); }
                }
                for model in 0..8u32 {
                    // Two strips of eight, sixteen bytes a vertex: beside each
                    // other, or with a block between that changes every time.
                    // Models 6 and 7 change, in every frame and in every fourth.
                    let gap = model & 1;
                    let version = [0, 0, 0, 0, 0, 0, frame, frame/4][model as usize];
                    let from = 0x1000 + model*0x400;
                    for strip in 0..2u32 { for i in 0..8u32 {
                        let vertex = [0xff00_0000 | model << 8 | version, ((i/2) as f32/8.0 - 0.25).to_bits(), ((i%2 + strip) as f32/8.0 - 0.25).to_bits(), 0];
                        let at = (from + strip*(128 + 16*gap) + 16*i) as usize;
                        for (k, word) in vertex.iter().enumerate() { host.ram[at+4*k..at+4*k+4].copy_from_slice(&word.to_le_bytes()); }
                    } }
                    if gap != 0 { for k in 0..16 { host.ram[(from + 128) as usize + k] = (frame*31 + model) as u8; } }
                    let from = from + BASE;
                    list.extend([0xb200_0000 | from & 0xff_ffff, 0xb300_0000 | from >> 8 & 0xff_0000 | 512, 0xb410_0000, 0xb504_0000 | 512,
                        0xeb00_0000, 0xec00_0000, 0xee00_0000 | 255, 0xea00_0000]);
                    for strip in 0..2 { list.extend([0x1004_0000, 0x0110_0000 | strip*(128 + 16*gap), 0x0404_0008]); }
                }
                list.extend([0x0f00_0000, 0x0c00_0000]);
                for (i, word) in list.iter().enumerate() { host.ram[4*i..4*i+4].copy_from_slice(&word.to_le_bytes()); }
                let buffers = Buffers { reserve: Sampler::reserve, store: Sampler::store, forget: Sampler::forget, depth: None, texture: None, aside: None,
                    forget_depth: None, recasts: 0, mesh_held: Some(Host::held), mesh_keep: None };
                assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
                assert_eq!(unsafe { ge_run_buffers(&mut ge, 0, 1<<20, Some(Host::read), Some(Host::write), &buffers, Some(Host::draw), (&raw mut host).cast()) }, 0,
                    "fault {:08x}", ge.fault);
            }
            (host.drawn, host.given, ge.scratch.models.tally)
        };
        let ((plain, all, _), (kept, given, tally)) = (run(3), run(11));
        assert_eq!((plain.len(), all), (96, 96));
        assert!(plain == kept);
        // Each comes three times first: new, noted, and given to be kept.
        assert_eq!((given, tally.wrong), (6*3 + 12 + 3*3, 0));
    }
    /// The GE draws a sprite whose corners differ in fog as two halves, each
    /// with the other corner's.
    #[test]
    fn a_quick_sprites_corners_are_on_its_planes() {
        let at=|x:f32,y:f32,u:f32,v:f32| Vertex{x,y,u,v,q:1.0,w:1.0,..ZERO_VERTEX};
        let near=|v:Vertex,u:f32,t:f32| assert!((v.u-u).abs()<1e-3 && (v.v-t).abs()<1e-3,"{} {} for {u} {t}",v.u,v.v);
        for through in [true,false] {
            // Top left to bottom right: each corner has the ones it is at.
            let (a,b)=(at(10.0,20.0,0.0,0.25),at(74.0,52.0,0.5,1.0));
            let (parts,_)=sprite_uv_planes(&a,&b,through,64,64).unwrap();
            for (x,y,u,v) in [(10.0,20.0,0.0,0.25),(74.0,20.0,0.5,0.25),(10.0,52.0,0.0,1.0),(74.0,52.0,0.5,1.0)] {
                near(on_planes(&at(x,y,9.0,9.0),&parts,through,[0.0;2]),u,v);
            }
            // Bottom left to top right: s goes down the screen, t across it.
            let (a,b)=(at(10.0,52.0,0.0,0.25),at(74.0,20.0,0.5,1.0));
            let (parts,_)=sprite_uv_planes(&a,&b,through,64,64).unwrap();
            for (x,y,u,v) in [(10.0,52.0,0.0,0.25),(74.0,52.0,0.0,1.0),(10.0,20.0,0.5,0.25),(74.0,20.0,0.5,1.0)] {
                near(on_planes(&at(x,y,9.0,9.0),&parts,through,[0.0;2]),u,v);
            }
        }
    }
    /// Every pixel of a quick sprite reads the GE's texel, a quarter of one or
    /// more from its edges at the PSP's size and at twice that.
    #[test]
    fn a_quick_sprites_pixels_are_off_the_edges_of_texels() {
        let at=|x:f32,y:f32,u:f32,v:f32| Vertex{x,y,u,v,q:1.0,w:1.0,..ZERO_VERTEX};
        for through in [true,false] { for off in [-0.5,-0.25,0.0,0.25,0.5f32] { for step in [0.25,0.5,1.0f32] { for turn in [false,true] {
            let (u0,u1)=((8.0+off)/64.0,(8.0+off+16.0*step)/64.0);
            let (a,b)=if turn { (at(10.0,36.0,u0,u0),at(26.0,20.0,u1,u1)) } else { (at(10.0,20.0,u0,u0),at(26.0,36.0,u1,u1)) };
            let (parts,_)=sprite_uv_planes(&a,&b,through,64,64).unwrap();
            let v=[a,b];
            let shift=to_texel_centers(&v,&parts,through,64,64).unwrap();
            for x in 10..26 { for y in 20..36 {
                let (dx,dy)=(x as f32-parts[1][3],y as f32-parts[3][3]);
                for (k,s) in [(0,0),(2,1)] {
                    let (p,r)=(parts[k],parts[k+1]);
                    let ge=((p[0]+p[1]*dx+p[2]*dy+((r[0]+r[1]*dx+r[2]*dy)/16384.0).floor())*p[3]*64.0).floor();
                    for near in [0.0,0.25,0.75f32] {
                        let c=if near==0.0 {0.5} else {near};
                        let to=on_planes(&at(x as f32+c,y as f32+c,0.0,0.0),&parts,through,shift);
                        let texel=[to.u,to.v][s]*64.0;
                        let edge=(texel-texel.round()).abs();
                        assert!(texel.floor()==ge && edge>step*0.1,
                            "{through} {off} {step} {turn}: {texel} for {ge}");
                    }
                }
            } }
        } } } }
    }
    #[test]
    fn a_quick_sprite_that_skips_texels_is_the_ges() {
        let at=|x:f32,y:f32,u:f32,v:f32| Vertex{x,y,u,v,q:1.0,w:1.0,..ZERO_VERTEX};
        let shift=|u:f32| {
            let v=[at(0.0,0.0,1.0/1024.0,0.0),at(64.0,272.0,(1.0+u)/1024.0,272.0/512.0)];
            let (parts,_)=sprite_uv_planes(&v[0],&v[1],true,1024,512).unwrap();
            to_texel_centers(&v,&parts,true,1024,512)
        };
        assert_eq!(shift(128.0),None);
        assert!(shift(96.0).is_some());
        // What is in the middle of its texels stays as it is.
        assert_eq!(shift(64.0),Some([0.0;2]));
    }
    #[test]
    fn a_fogged_sprite_is_two_halves() {
        let mut r = Rig::new();
        let mut list = vec![0x1008_0000];
        transformed(&mut list);
        list.extend([0x1f00_0001, 0xcd00_0000, 0xce3f_8000, 0x0100_1000, 0x1200_0180, 0x0406_0002,
            0x0f00_0000, 0x0c00_0000]);
        r.words(4096, &[0.0f32,0.0,0.25,0.5,0.5,0.75].map(f32::to_bits));
        play(&mut r, &list);
        let half = |v: &[Vertex]| (v[0].x, v[1].x, v[0].fog);
        assert_eq!((half(&r.draws[..6]), half(&r.draws[6..])), ((0.0,64.0,0.75),(64.0,128.0,0.25)));
    }

    /// A jump on a bounding box is taken when the box is off the screen.
    #[test]
    fn a_box_off_the_screen_is_jumped_past() {
        for (x, colour) in [(0.0f32, 0x11), (3.0, 0x22)] {
            let mut r = Rig::new();
            let mut list = vec![0x1008_0000];
            transformed(&mut list);
            // The GE's own coordinates start at 1800: a box that leaves them passes.
            list.extend([0x4c00_7000, 0x4d00_7000, 0x4500_0000 | (1792.0f32).to_bits()>>8, 0x4600_0000 | (1792.0f32).to_bits()>>8,
                0x0100_1000, 0x1200_0180, 0x0700_0002, 0x0900_0800, 0x5500_0011, 0x0f00_0000, 0x0c00_0000]);
            r.words(0x800, &[0x5500_0022, 0x0f00_0000, 0x0c00_0000]);
            r.words(0x1000, &[x, 0.1, 0.5, x+0.5, 0.5, 0.5].map(f32::to_bits));
            assert_eq!(play(&mut r, &list).state.register(0x55), colour);
        }
    }

    /// Plain calls go two deep; a signal jumps, calls and returns.
    #[test]
    fn calls_and_signals_go_where_the_ge_takes_them() {
        let mut r = Rig::new();
        r.words(0x400, &[0x0a00_0440, 0x5600_0001, 0x0b00_0000]);
        r.words(0x440, &[0x0a00_0480, 0x5700_0002, 0x0b00_0000]);
        // Three deep, never reached.
        r.words(0x480, &[0x5800_0003, 0x0b00_0000]);
        r.words(0x4c0, &[0x5400_0004, 0x0e12_0000, 0x0c00_0000]);
        r.words(0x500, &[0x5c00_0005, 0x0f00_0000, 0x0c00_0000]);
        let ge = play(&mut r, &[0x1008_0000, 0x0a00_0400, 0x0e11_0800, 0x0c00_04c0, 0x0e10_0800, 0x0c00_0500]);
        assert_eq!([0x54,0x56,0x57,0x58,0x5c].map(|o| ge.state.register(o)), [4,1,2,0,5]);
    }

    /// A pause signal holds the list at the next FINISH; the next call goes on.
    #[test]
    fn a_pause_signal_holds_the_list_at_its_finish() {
        let mut r = Rig::new();
        r.words(0, &[0x0e03_0000, 0x0c00_0000, 0x5500_0001, 0x0f00_0000, 0x0c00_0000, 0x5500_0002, 0x0f00_0000, 0x0c00_0000]);
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        let mut run = || (r.run(&mut ge, 0, 100), ge.state.register(0x55));
        assert_eq!((run(), run()), ((3,1), (0,2)));
    }

    /// A triangle under a scissor that ends inside a 32-pixel tile goes to
    /// the shader that cuts it there; one on tiles, or reaching the buffer's
    /// own edge, needs none.
    #[test]
    fn a_scissor_inside_a_tile_takes_the_shader_that_cuts() {
        extern "C" fn shaders(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            unsafe { (*p.cast::<(Rig,Vec<u32>)>()).1.push((*r).shader); }
            0
        }
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 {
            write(unsafe { &raw mut (*p.cast::<(Rig,Vec<u32>)>()).0 }.cast(), address, n)
        }
        let mut seen = (Rig::new(), Vec::<u32>::new());
        let mut list = vec![0x1008_0000, 0x0100_1000, 0x1280_011c, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479];
        for (from, to) in [(0, 271<<10 | 479), (32<<10 | 64, 63<<10 | 95), (32<<10 | 65, 63<<10 | 95), (0, 63<<10 | 99)] {
            list.extend([0x0100_1000, 0xd400_0000 | from, 0xd500_0000 | to, 0x0403_0003]);
        }
        list.extend([0x0f00_0000, 0x0c00_0000]);
        seen.0.words(0, &list);
        for (i,(x,y)) in [(0u32,0u32),(400,0),(0,200)].into_iter().enumerate() { seen.0.words(0x1000+i*12, &[0xff00ff00, y<<16 | x, 100]); }
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(unsafe { ge_run(&mut ge, 0, 1000, Some(memory), Some(shaders), (&raw mut seen).cast()) }, 0);
        assert_eq!(seen.1, [0,0,3,3]);
    }

    /// Strips and fans of vertices given as registers go on for as long as
    /// the list does, however few are held at a time.
    #[test]
    fn a_long_immediate_strip_is_drawn_whole() {
        for kind in [2u32, 4, 5] {
            let mut r = Rig::new();
            let mut list = vec![0x1008_0000, 0x1280_011c, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479, 0xd500_0000 | 271<<10 | 479];
            for i in 0..100u32 {
                let (x, y) = if kind == 5 && i == 0 { (0, 200) } else { (i*4, if kind == 5 { 0 } else { (i&1)*8 }) };
                list.extend([0xf000_8000 + x*16, 0xf100_8000 + y*16, 0xf200_0064, 0xf600_ffff, 0xf700_00ff | if i == 0 { kind } else { 7 } << 8]);
            }
            list.extend([0x0f00_0000, 0x0c00_0000]);
            play(&mut r, &list);
            if kind == 2 {
                // Every pixel column the line crosses, from its first end to its last.
                for x in 0..396 { assert!(r.draws.iter().any(|v| v.x as i32 == x), "column {x}"); }
                continue;
            }
            assert_eq!(r.draws.len(), 98*3, "kind {kind}");
            for (i, t) in r.draws.chunks_exact(3).enumerate() {
                let area = (t[1].x-t[0].x)*(t[2].y-t[0].y)-(t[1].y-t[0].y)*(t[2].x-t[0].x);
                assert!(area != 0.0 && (area > 0.0) == (r.draws[..3].iter().map(|v| v.y).sum::<f32>() > 0.0 && {
                    let t = &r.draws[..3];
                    (t[1].x-t[0].x)*(t[2].y-t[0].y)-(t[1].y-t[0].y)*(t[2].x-t[0].x) > 0.0 }), "kind {kind} triangle {i}");
            }
        }
    }

    /// A texture format past the last the GE has samples as nothing at all.
    #[test]
    fn a_texture_format_past_the_last_is_empty() {
        let mut seen = 0u32;
        extern "C" fn texels(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let (seen, r) = unsafe { (&mut (*p.cast::<(Rig,&mut u32)>()).1, &*r) };
            let texels = unsafe { slice::from_raw_parts(r.texture.cast::<u32>(), (r.texture_width*r.texture_height) as usize) };
            assert!(texels.iter().all(|&t| t == 0));
            **seen += 1;
            0
        }
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 {
            write(unsafe { &raw mut (*p.cast::<(Rig,&mut u32)>()).0 }.cast(), address, n)
        }
        let mut rig = Rig::new();
        rig.ram[0x800..0xc00].fill(0xff);
        rig.words(0, &[0x1008_0000, 0x0100_1000, 0x1280_011e, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479,
            0xd500_0000 | 271<<10 | 479, 0xa000_0800, 0xa808_0008, 0xb800_0303, 0xc300_01ff, 0xc900_0103, 0x1e00_0001, 0x0406_0002, 0x0f00_0000, 0x0c00_0000]);
        rig.words(0x1000, &[0, 0xffff_ffff, 10<<16 | 10, 100, 8<<16 | 8, 0xffff_ffff, 50<<16 | 50, 100]);
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        let mut state = (rig, &mut seen);
        assert_eq!(unsafe { ge_run(&mut ge, 0, 1000, Some(memory), Some(texels), (&raw mut state).cast()) }, 0);
        assert_eq!(seen, 1);
    }

    /// Two draws of one texture that differ only in whether the texture
    /// function reads its alpha: the texels of the first have none, and those
    /// of the second their own.
    #[test]
    fn a_texture_is_decoded_again_when_its_alpha_starts_to_count() {
        extern "C" fn texels(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            unsafe { (*p.cast::<(Rig,Vec<u32>)>()).1.push((*r).texture.cast::<u32>().read()) };
            0
        }
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 {
            write(unsafe { &raw mut (*p.cast::<(Rig,Vec<u32>)>()).0 }.cast(), address, n)
        }
        let mut seen = (Rig::new(), Vec::<u32>::new());
        seen.0.words(0, &[0x1008_0000, 0x0100_1000, 0x1280_011e, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479,
            0xd500_0000 | 271<<10 | 479, 0xa000_0800, 0xa808_0008, 0xb800_0303, 0xc300_0002, 0x1e00_0001,
            0xc900_0003, 0x0406_0002, 0x0100_1000, 0xc900_0103, 0x0406_0002, 0x0100_1000, 0xc900_0003, 0x0406_0002, 0x0f00_0000, 0x0c00_0000]);
        seen.0.words(0x800, &[0x7fff_7fff; 32]);
        seen.0.words(0x1000, &[0, 0xffff_ffff, 10<<16 | 10, 100, 8<<16 | 8, 0xffff_ffff, 50<<16 | 50, 100]);
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(unsafe { ge_run(&mut ge, 0, 1000, Some(memory), Some(texels), (&raw mut seen).cast()) }, 0);
        assert_eq!(seen.1, [0xffff_ffff, 0x77ff_ffff, 0xffff_ffff]);
    }

    /// The low four bits of the color and depth buffer's addresses do nothing.
    #[test]
    fn a_buffer_starts_at_a_whole_sixteen_bytes() {
        extern "C" fn targets(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            unsafe { let to = (*r).target; (*p.cast::<(Rig,Vec<(u32,u32)>)>()).1.push((to.address, to.depth)); }
            0
        }
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 {
            write(unsafe { &raw mut (*p.cast::<(Rig,Vec<(u32,u32)>)>()).0 }.cast(), address, n)
        }
        let mut seen = (Rig::new(), Vec::<(u32,u32)>::new());
        seen.0.words(0, &[0x1008_0000, 0x0100_1000, 0x1280_011c, 0x9c19_daaa, 0x9d00_0200, 0x9e08_800f, 0x9f00_0200, 0xd200_0001, 0x2300_0001, 0xde00_0001,
            0x1600_0000 | 271<<10 | 479, 0xd500_0000 | 271<<10 | 479, 0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
        for (i,(x,y)) in [(0u32,0u32),(400,0),(0,200)].into_iter().enumerate() { seen.0.words(0x1000+i*12, &[0xff00ff00, y<<16 | x, 100]); }
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(unsafe { ge_run(&mut ge, 0, 1000, Some(memory), Some(targets), (&raw mut seen).cast()) }, 0);
        assert_eq!(seen.1, [(0x0419_daa0, 0x0408_8000)]);
    }

    /// Runs a list and keeps each draw's vertices and a copy of its raster.
    fn rasters(rig: Rig, list: &[u32]) -> Vec<(Vec<Vertex>,Raster)> {
        type Kept = (Rig,Vec<(Vec<Vertex>,Raster)>);
        extern "C" fn keep(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            unsafe { (*p.cast::<Kept>()).1.push((slice::from_raw_parts(v, n as usize).to_vec(), core::ptr::read(r))); }
            0
        }
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 {
            write(unsafe { &raw mut (*p.cast::<Kept>()).0 }.cast(), address, n)
        }
        let mut kept: Kept = (rig, Vec::new());
        kept.0.words(0, list);
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(unsafe { ge_run(&mut ge, 0, 1000, Some(memory), Some(keep), (&raw mut kept).cast()) }, 0);
        kept.1
    }

    /// What is drawn past the end of a buffer's rows is on the rows below. A
    /// draw that ends before it is drawn once, and so is one tested with a
    /// depth buffer whose rows are longer.
    #[test]
    fn a_draw_past_the_buffers_rows_goes_on_below_them() {
        for (region, right, depth, times) in [(479u32, 300u32, None, 2), (479, 256, None, 1), (479, 300, Some(1u32), 2), (479, 300, Some(7), 1), (255, 300, None, 1)] {
            let mut rig = Rig::new();
            rig.words(0x1000, &[0xff00_ff00, 10<<16 | 200, 100, 0xff00_ff00, 20<<16 | right, 100]);
            let mut list = vec![0x1008_0000, 0x0100_1000, 0x1280_011c, 0x9c00_0000, 0x9d00_0100, 0x9e11_0000, 0x9f00_0200, 0xd200_0003,
                0x1600_0000 | 271<<10 | region, 0xd500_0000 | 271<<10 | 479];
            if let Some(function) = depth { list.extend([0x2300_0001, 0xde00_0000 | function]); }
            list.extend([0x0406_0002, 0x0f00_0000, 0x0c00_0000]);
            let drawn = rasters(rig, &list);
            assert_eq!(drawn.len(), times, "{region} {right} {depth:?}");
            let bounds = |v: &[Vertex]| v.iter().fold([f32::MAX,f32::MAX,0.0,0.0f32], |b, v| [b[0].min(v.x), b[1].min(v.y), b[2].max(v.x), b[3].max(v.y)]);
            assert_eq!(bounds(&drawn[0].0), [200.0, 10.0, 256.0, 20.0]);
            if times == 2 {
                assert_eq!(bounds(&drawn[1].0), [0.0, 11.0, 44.0, 21.0]);
                assert_eq!((drawn[1].1.depth_test, drawn[1].1.depth_write), (0, 0));
                assert_eq!(drawn[1].1.primitive, drawn[0].1.primitive);
            }
        }
    }

    /// An alpha test that no fragment can fail is none: a slope drawn with a
    /// depth test that always passes keeps the GE's whole depths then. One
    /// clear texel or corner and the test stays.
    #[test]
    fn an_alpha_test_nothing_can_fail_is_dropped() {
        for (texel, alpha, dropped) in [(!0u32, 255u32, true), (!0, 0, false), (0x00ff_ffff, 255, false)] {
            let mut rig = Rig::new();
            rig.words(0x800, &[[!0; 63].as_slice(), &[texel]].concat());
            let corner = |x: u32, y: u32, z: u32, a: u32| [0, a<<24 | 0xff_ffff, y<<16 | x, z];
            rig.words(0x1000, &[corner(0,0,100,255), corner(100,0,900,alpha), corner(0,100,300,255)].concat());
            let drawn = rasters(rig, &[0x1008_0000, 0x0100_1000, 0x1280_011e, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479,
                0xd500_0000 | 271<<10 | 479, 0xa000_0800, 0xa808_0008, 0xb800_0303, 0xc300_0003, 0x1e00_0001, 0xc900_0100,
                0x5000_0001, 0x2200_0001, 0xdbff_0006, 0x2300_0001, 0xde00_0001, 0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
            assert_eq!(drawn.len(), 1);
            assert_eq!(drawn[0].1.pixel[13][0] < 0.0, dropped, "{texel:08x} {alpha}");
        }
    }

    /// A sprite's first column is one its left edge is up to nine sixteenths
    /// into; a pixel's center is at eight.
    #[test]
    fn a_sprite_starts_a_sixteenth_past_a_pixels_center() {
        for (sixteenths, column) in [(8u32, 10.5f32), (9, 10.4375), (10, 10.625)] {
            let mut rig = Rig::new();
            let x = (10.0 + sixteenths as f32/16.0).to_bits();
            rig.words(0x1000, &[0xff00_ff00, x, 10f32.to_bits(), 0, 0xff00_ff00, 40f32.to_bits(), 20f32.to_bits(), 0]);
            let drawn = rasters(rig, &[0x1008_0000, 0x0100_1000, 0x1280_019c, 0x9c00_0000, 0x9d00_0200, 0xd200_0003,
                0x1600_0000 | 271<<10 | 479, 0xd500_0000 | 271<<10 | 479, 0x0406_0002, 0x0f00_0000, 0x0c00_0000]);
            assert_eq!(drawn[0].0.iter().fold(f32::MAX, |x, v| x.min(v.x)), column, "{sixteenths}");
        }
    }

    /// A line's coordinates are divided at every pixel, and stay on the line's
    /// own ends where both are as far away.
    #[test]
    fn a_lines_coordinates_follow_its_depth() {
        let end = |u: f32, w: f32| Vertex { u, v: 0.5, w, q: 1.0, ..Vertex::default() };
        let at = |a: &Vertex, b: &Vertex, part: f64| {
            divided(line_stq(a, b).unwrap().map(|(from, to, scale)| (from as f64 + (to-from) as f64*part)*scale))
        };
        let (near, far) = (end(0.0, 1.0), end(1.0, 3.0));
        // Halfway on the screen is a quarter of the way there.
        let (u, v) = at(&near, &far, 0.5);
        assert!((u-0.25).abs() < 1e-3 && (v-0.5).abs() < 1e-3, "{u} {v}");
        let (u, _) = at(&near, &end(1.0, 1.0), 0.5);
        assert!((u-0.5).abs() < 1e-3, "{u}");
        assert!(line_stq(&near, &end(1.0, 0.0)).is_none());
        assert_eq!(divided([1.0, 1.0, 0.0]), (0.999984741, 0.999984741));
    }

    /// A step no float could hold once it is counted in texels is cut to one
    /// that is as far out.
    #[test]
    fn a_coordinate_far_out_stays_a_number() {
        assert_eq!(over_one_q(8.0, 0.5), 16.0);
        let step = over_one_q(5.0e36, 1.0e-7);
        assert!((step*16.0*512.0*65536.0).is_finite());
    }

    /// Generated coordinates add up in the GE's 24 bits: what a term has below
    /// the last bit of the largest one is lost.
    #[test]
    fn generated_coordinates_add_up_in_24_bits() {
        let mut rig = Rig::new();
        rig.words(0x800, &[!0; 64]);
        let corner = |x: f32, y: f32| [0xffff_ffff, x.to_bits(), y.to_bits(), 0];
        rig.words(0x1000, &[corner(1.0,0.0), corner(0.0,0.0), corner(0.0,1.0)].concat());
        let mut list = vec![0x1008_0000, 0x0100_1000];
        transformed(&mut list);
        // s is 65536 + x/2 - 65536 for the first corner.
        list.push(0x4000_0000);
        for value in [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 65536.0, 0.0, 1.0] { list.push(float(0x41, value)); }
        list.extend([0x1200_019c, 0xa000_0800, 0xa808_0008, 0xb800_0303, 0xc300_0003, 0x1e00_0001, 0xc900_0003, 0xc000_0001,
            0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
        let drawn = rasters(rig, &list);
        assert!(!drawn.is_empty());
        assert!(drawn.iter().flat_map(|d| &d.0).all(|v| v.u == 65536.0), "{:?}", drawn[0].0.iter().map(|v| v.u).collect::<Vec<_>>());
    }

    /// What each draw was given: the vertices, and the raster's first texel.
    struct Seen { rig: Rig, texel: u32 }
    fn watch(rig: Rig, list: &[u32]) -> Seen {
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 { write(unsafe { &raw mut (*p.cast::<Seen>()).rig }.cast(), address, n) }
        extern "C" fn drawn(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let (seen, r) = unsafe { (&mut *p.cast::<Seen>(), &*r) };
            if !r.texture.is_null() { seen.texel = unsafe { r.texture.cast::<u32>().read_unaligned() }; }
            draw((&raw mut seen.rig).cast(), v, n, core::ptr::null(), 0, r)
        }
        let mut seen = Seen { rig, texel: 0 };
        seen.rig.words(0, list);
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(unsafe { ge_run(&mut ge, 0, 10000, Some(memory), Some(drawn), (&raw mut seen).cast()) }, 0, "fault {:08x}", ge.fault);
        seen
    }
    fn float(register: u32, value: f32) -> u32 { register<<24 | value.to_bits()>>8 }

    /// Each of the four lights on its own: directional, a point light that
    /// fades with distance in each of its three ways, and a spotlight facing
    /// its vertex or not.
    #[test]
    fn every_light_lights_alike() {
        // Kind, direction's z, fade, the normal turned around, brightness.
        let cases: [(u32,f32,[f32;3],u32,i32);8] = [
            (0, 0.0, [1.0,0.0,0.0], 0, 255), (0, 0.0, [1.0,0.0,0.0], 1, 0),
            (1, 0.0, [1.0,0.0,0.0], 0, 255), (1, 0.0, [0.0,1.0,0.0], 0, 127), (1, 0.0, [0.0,0.0,1.0], 0, 63), (1, 0.0, [1.0,0.5,0.5], 0, 63),
            (2, 1.0, [1.0,0.0,0.0], 0, 255), (2, -1.0, [1.0,0.0,0.0], 0, 0)];
        for light in 0..4u32 { for (kind, facing, fade, turned, expected) in cases {
            let mut rig = Rig::new();
            let mut list = vec![0x1008_0000];
            transformed(&mut list);
            list.extend([0x0100_1000, 0x1200_01e0, 0x1700_0001, (0x18+light)<<24 | 1, 0x5100_0000 | turned, (0x5f+light)<<24 | kind<<8,
                float(0x63+3*light, 0.125), float(0x64+3*light, 0.125), float(0x65+3*light, 2.0),
                float(0x6f+3*light, 0.0), float(0x70+3*light, 0.0), float(0x71+3*light, facing),
                float(0x7b+3*light, fade[0]), float(0x7c+3*light, fade[1]), float(0x7d+3*light, fade[2]),
                float(0x87+light, 1.0), float(0x8b+light, 0.5), (0x90+3*light)<<24 | 0xff_ffff, 0x56ff_ffff,
                0x0400_0001, 0x0f00_0000, 0x0c00_0000]);
            rig.words(4096, &[0.0, 0.0, 1.0, 0.125, 0.125, 0.0f32].map(f32::to_bits));
            play(&mut rig, &list);
            let got = (rig.draws[0].rgba & 255) as i32;
            assert!((got-expected).abs() <= if kind == 0 { 4 } else { 2 }, "light {light} kind {kind} fade {fade:?}: {got}, not {expected}");
        } }
    }

    /// Texture coordinates of a transformed vertex are scaled and moved.
    #[test]
    fn texture_coordinates_are_scaled_and_moved() {
        let mut rig = Rig::new();
        let mut list = vec![0x1008_0000];
        transformed(&mut list);
        list.extend([0x0100_1000, 0x1200_0183, 0xa000_0800, 0xa808_0008, 0xb800_0303, 0xc300_0003, 0xc900_0103, 0x1e00_0001,
            float(0x48, 2.0), float(0x49, 0.5), float(0x4a, 0.25), float(0x4b, -0.125), 0x0400_0001, 0x0f00_0000, 0x0c00_0000]);
        rig.words(4096, &[0.25, 0.75, 0.125, 0.125, 0.0f32].map(f32::to_bits));
        play(&mut rig, &list);
        assert_eq!((rig.draws[0].u, rig.draws[0].v), (0.75, 0.25));
    }

    /// A constant level picks any of the eight images a texture has, each by
    /// its own address, width and size registers.
    #[test]
    fn every_mip_level_has_its_own_registers() {
        for level in 0..8u32 {
            let mut rig = Rig { ram: vec![0; 0x2_0000], ..Rig::new() };
            let mut list = vec![0x1008_0000, 0x0100_1000, 0x1280_011e, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479,
                0xd500_0000 | 271<<10 | 479, 0xc300_0003, 0xc900_0103, 0xc207_0000, 0xc600_0004, 0xc800_0001 | level<<20, 0x1e00_0001];
            for i in 0..8u32 {
                // 64 pixels across for the first, then half as many each time.
                let (size, at) = (6-i.min(6), 0x4000 + i*0x4000/4);
                let at = if i == 0 { 0x8000 } else { at };
                list.extend([(0xa0+i)<<24 | at, (0xa8+i)<<24 | 0x8_0000 | (1<<size).max(4), (0xb8+i)<<24 | size<<8 | size]);
                let texels = if i == 0 { 64*64 } else { (1usize << (2*size)).max(4) };
                if i == 0 || i == level { rig.words(at as usize, &vec![0xff00_0000 | (i+1)*0x10101; texels]); }
            }
            list.extend([0x0406_0002, 0x0f00_0000, 0x0c00_0000]);
            rig.words(0x1000, &[0, !0, 10<<16 | 10, 100, 64<<16 | 64, !0, 50<<16 | 50, 100]);
            assert_eq!(watch(rig, &list).texel, 0xff00_0000 | (level+1)*0x10101, "level {level}");
        }
    }

    /// The texture cache, a line at a time, against one that looks every byte
    /// up: the same bytes, stale ones included, whatever is read in turn.
    #[test]
    fn the_texture_cache_gives_what_a_bytewise_one_does() {
        struct Line { address: u32, stamp: u32, held: [Option<u8>;128] }
        let mut lines: Vec<Line> = Vec::new();
        let (mut memory, mut tick, mut seed) = (vec![0u8; 0x8000], 0, 1u32);
        let mut next = |n: u32| { seed ^= seed<<13; seed ^= seed>>17; seed ^= seed<<5; seed%n };
        let mut textures = TextureCache::new();
        let mut stale = 0;
        for round in 0..4000 {
            if round%500 == 499 { textures.flush(); lines.clear(); }
            for _ in 0..40 { let at = next(0x8000); memory[at as usize] = next(256) as u8; }
            let from = next(0x7800);
            let n = 1 + if round%7 == 0 { next(0x8000-from) } else { next(600) };
            let bytes = &memory[from as usize..(from+n) as usize];
            let mut out = vec![0; n as usize];
            textures.read(0x0800_0000+from, bytes, &mut out);
            for (i, &byte) in bytes.iter().enumerate() {
                let a = 0x0800_0000 + from + i as u32;
                let slot = lines.iter().position(|l| l.address == a&!127).unwrap_or_else(|| {
                    if lines.len() == 64 { let old = (0..64).min_by_key(|&i| lines[i].stamp).unwrap(); lines.remove(old); }
                    lines.push(Line { address: a&!127, stamp: 0, held: [None;128] });
                    lines.len()-1
                });
                tick += 1;
                lines[slot].stamp = tick;
                let want = *lines[slot].held[(a&127) as usize].get_or_insert(byte);
                stale += (want != byte) as u32;
                assert_eq!(out[i], want, "round {round}, byte {i}");
            }
        }
        assert!(stale > 1000, "{stale}");
    }

    /// Every triangle of a strip says it belongs to one primitive, and the
    /// next strip's say another.
    #[test]
    fn triangles_say_which_primitive_they_are_of() {
        extern "C" fn counts(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            unsafe { (*p.cast::<(Rig,Vec<u32>)>()).1.push((*r).primitive); }
            0
        }
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 {
            write(unsafe { &raw mut (*p.cast::<(Rig,Vec<u32>)>()).0 }.cast(), address, n)
        }
        let mut rig = Rig::new();
        rig.words(0, &[0x1008_0000, 0x0100_1000, 0x1280_011e, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479,
            0xd500_0000 | 271<<10 | 479, 0xa000_0800, 0xa808_0008, 0xb800_0303, 0xc300_0003, 0xc900_0103, 0x1e00_0001,
            0x0404_0005, 0x0100_1000, 0x0404_0004, 0x0f00_0000, 0x0c00_0000]);
        for i in 0..5usize { rig.words(0x1000+i*16, &[0, !0, (10 + (i as u32&1)*50)<<16 | 10+(i as u32)*30, 100]); }
        let mut seen = (rig, Vec::<u32>::new());
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(unsafe { ge_run(&mut ge, 0, 1000, Some(memory), Some(counts), (&raw mut seen).cast()) }, 0);
        let seen = seen.1;
        assert_eq!(seen.len(), 5, "{seen:?}");
        assert!(seen[0] != 0 && seen[..3].iter().all(|&p| p == seen[0]) && seen[3] == seen[4] && seen[3] != seen[0], "{seen:?}");
    }

    /// A self-sampled source buffer that fits in the GE's 8 KiB texture cache
    /// carries a nonzero TEXFLUSH generation that stays constant until TEXFLUSH
    /// (0xcb); a larger buffer carries zero.
    #[test]
    fn self_sampled_texture_flush_tracks_cache_size() {
        type Seen = (Rig, Vec<(u32,u32)>);
        extern "C" fn capture(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let r = unsafe { &*r };
            if r.primitive != 0 && (r.source.address != 0 || !r.texture.is_null()) {
                unsafe { (*p.cast::<Seen>()).1.push((r.source.address, r.texture_flush)); }
            }
            0
        }
        extern "C" fn reserve(_: *mut c_void, _: *const Surface) -> i32 { 0 }
        extern "C" fn store(_: *mut c_void, _: *const Surface, _: u32, _: u32, _: *mut *const u32, _: *mut u32) -> i32 { 0 }
        extern "C" fn forget(_: *mut c_void, _: *const Surface) {}
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 {
            if (0x0400_0000..0x0420_0000).contains(&address) {
                static ZERO: [u8; 65536] = [0; 65536];
                return if n as usize <= ZERO.len() { ZERO.as_ptr() } else { core::ptr::null() };
            }
            write(unsafe { &raw mut (*p.cast::<Seen>()).0 }.cast(), address, n)
        }
        const BUFFERS: Buffers = Buffers { reserve, store, forget, depth: None, texture: None, aside: None, forget_depth: None, recasts: 0, mesh_held: None, mesh_keep: None };
        let mut rig = Rig::new();
        // 64x64 ABGR5551 = 8192 B (fits): draw, draw, TEXFLUSH, draw.
        // Then 128x64 ABGR5551 = 16384 B (exceeds 8 KiB): draw -> 0.
        rig.words(0, &[
            0x1008_0000, 0x1280_011e,
            0x9c00_0000, 0x9d00_0040, 0xd200_0001,
            0x1600_0000 | 63<<10 | 63, 0xd500_0000 | 63<<10 | 63,
            0x1e00_0000, 0x0100_1000, 0x0406_0002,
            0xa000_0000, 0xa804_0040, 0xb800_0606, 0xc300_0001, 0xc700_0101, 0xc900_0103,
            0x1e00_0001,
            0x0100_1000, 0x0406_0002,
            0x0100_1000, 0x0406_0002,
            0xcb00_0000,
            0x0100_1000, 0x0406_0002,
            0x9c01_0000, 0x9d00_0080, 0x1600_0000 | 63<<10 | 127, 0xd500_0000 | 63<<10 | 127,
            0x1e00_0000, 0x0100_1020, 0x0406_0002,
            0x1e00_0001, 0xa001_0000, 0xa804_0080, 0xb800_0607,
            0x0100_1000, 0x0406_0002,
            0x0f00_0000, 0x0c00_0000,
        ]);
        rig.words(0x1000, &[0, !0, 0, 100, 64<<16 | 64, !0, 64<<16 | 64, 100]);
        rig.words(0x1020, &[0, !0, 0, 100, 64<<16 | 128, !0, 64<<16 | 128, 100]);
        let mut seen: Seen = (rig, Vec::new());
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(unsafe { ge_run_buffers(&mut ge, 0, 1000, Some(memory), None, &BUFFERS, Some(capture), (&raw mut seen).cast()) }, 0);
        assert_eq!(seen.1.iter().map(|&(at,_)| at).collect::<Vec<_>>(), [0x0400_0000,0x0400_0000,0x0400_0000,0x0401_0000]);
        let f: Vec<_> = seen.1.into_iter().map(|(_,flush)| flush).collect();
        assert!(f[0] != 0 && f[1] == f[0] && f[2] != 0 && f[2] != f[0] && f[3] == 0, "{f:?}");
    }

    /// The shader's division, in floats of 24 bits as it has them, is the
    /// GE's: its reciprocal, times the coordinate, cut to 24 bits. From a q
    /// of 16 up: a triangle's largest is at least 16384, and what is a
    /// thousandth of that repeats a texture more often than 24 bits can say.
    #[test]
    fn coordinates_are_divided_like_the_ge_s() {
        let mut table = vec![0u32; 32768];
        unsafe { ge_reciprocals(table.as_mut_ptr()) }
        assert!(table.iter().all(|&r| r <= 65536));
        let mut seed = 9u32;
        let mut next = |n: u32| { seed ^= seed<<13; seed ^= seed>>17; seed ^= seed<<5; seed%n };
        for _ in 0..200_000 {
            let (s, q) = (next(32768) as f32, 16.0 + next(32752) as f32);
            // pixel_f.cg's, step by step.
            let k = (15.0 - q.log2().floor()).exp2();
            let x = q*k;
            let (hi, lo) = ((x/256.0).floor(), x-(x/256.0).floor()*256.0);
            let r = table[((hi-128.0)*256.0+lo) as usize];
            let (rh, rl) = (256.0 + (r>>8) as f32, (r&255) as f32);
            let shader = (s*rh + (s*rl/256.0).floor())*(1.0/16_777_216.0)*k;
            let ge = f64::from(s)*f64::from(ge_math::recip(q));
            for texels in [8.0, 64.0, 512.0] {
                assert_eq!((shader*texels*16.0).floor(), (f64::from(ge_math::uv_product(ge))*f64::from(texels)*16.0).floor() as f32, "{s}/{q}");
            }
        }
    }

    /// The coordinates on a triangle's planes are the GE's integers at every
    /// pixel it draws, also where it is seen from its edge and they go from one
    /// end of the texture to the other in a pixel.
    #[test]
    fn texture_planes_are_the_ge_s() {
        let mut seed = 11u32;
        let mut next = |n: u32| { seed ^= seed<<13; seed ^= seed>>17; seed ^= seed<<5; seed%n };
        let (mut thin, mut all, mut lost) = (0, 0, 0);
        for turn in 0..3000 {
            // Up to 480 wide and as little as 1 tall.
            let tall = [1, 2, 6, 270][turn%4];
            let (left, top) = (next(200) as i64, next(272-tall) as i64);
            let x = [0;3].map(|_| left*16+next(280*16) as i64);
            let y = [0;3].map(|_| top*16+next(tall*16) as i64);
            let det = (x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]);
            if det.abs() < 4096 { continue }
            let value = [0;3].map(|_| f64::from(next(32768))/32768.0);
            let Some((p,_)) = fixed_plane(&x,&y,&value,1.0,false) else { lost += 1; continue };
            all += 1;
            let (column,row) = first_pixel(&x,&y);
            thin += (tall <= 2 && p[0][1].abs()+p[0][2].abs() >= 16384.0) as u32;
            for (px,py) in (column..=x.iter().max().unwrap()>>4).step_by(7).flat_map(|px| (row..=y.iter().max().unwrap()>>4).map(move |py| (px,py))) {
                let side = |i: usize| ((x[(i+1)%3]-x[i])*(16*py+8-y[i])-(y[(i+1)%3]-y[i])*(16*px+8-x[i]))*det.signum();
                if (0..3).any(|i| side(i) < 0) { continue }
                let (dx,dy) = ((px-column) as f32,(py-row) as f32);
                let shader = (p[0][0]+p[0][1]*dx+p[0][2]*dy+((p[1][0]+p[1][1]*dx+p[1][2]*dy)/16384.0).floor())*p[0][3];
                let exact = value[0]+(((value[1]-value[0])*(y[2]-y[0]) as f64-(value[2]-value[0])*(y[1]-y[0]) as f64)*(16*px+8-x[0]) as f64
                    +((value[2]-value[0])*(x[1]-x[0]) as f64-(value[1]-value[0])*(x[2]-x[0]) as f64)*(16*py+8-y[0]) as f64)/det as f64;
                // The GE's reciprocal of the triangle's area is good to about 17 bits.
                let off = 4.0/32768.0+(p[0][1].abs()*dx+p[0][2].abs()*dy) as f64*f64::from(p[0][3])/32768.0;
                assert!((f64::from(shader)-exact).abs() <= off, "{x:?} {y:?} {value:?} at {px},{py}: {shader} for {exact}");
            }
        }
        // Only slivers that lie across both directions are beyond a float.
        assert!(thin > 100 && lost*50 < all, "{thin} thin, {lost} lost of {all}");
    }

    /// The depth the shader makes of a plane is the one the GE's integers give
    /// at every pixel, whichever way the triangle lies.
    #[test]
    fn depth_planes_are_the_ge_s() {
        let mut seed = 7u32;
        let mut next = |n: u32| { seed ^= seed<<13; seed ^= seed>>17; seed ^= seed<<5; seed%n };
        for _ in 0..3000 {
            let v = [0;3].map(|_| Vertex { x: next(480*16) as f32/16.0, y: next(272*16) as f32/16.0, z: next(65536) as f32/DEPTHS, ..Vertex::default() });
            let [x,y,z] = [v.map(|v| (v.x*16.0) as i128), v.map(|v| (v.y*16.0) as i128), v.map(|v| (v.z*65536.0) as i128)];
            let det = (x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]);
            // The slivers between two pixels are steeper than a float holds.
            if det.abs() < 4096 { continue }
            let [p0,p1] = depth_plane(&v);
            for _ in 0..8 {
                // A pixel inside it.
                let (a,b) = (next(1000) as f32/1000.0, next(1000) as f32/1000.0);
                let (a,b) = if a+b > 1.0 { (1.0-a,1.0-b) } else { (a,b) };
                let px = (v[0].x+(v[1].x-v[0].x)*a+(v[2].x-v[0].x)*b).floor();
                let py = (v[0].y+(v[1].y-v[0].y)*a+(v[2].y-v[0].y)*b).floor();
                let (dx,dy) = (px-p0[3], py-p1[3]);
                let shader = p0[0]+p0[1]*dx+p0[2]*dy+((p1[0]+p1[1]*dx+p1[2]*dy)/16384.0).floor();
                let (sx,sy) = (px as i128*16+8, py as i128*16+8);
                let exact = z[0] as f64 + (((z[1]-z[0])*(y[2]-y[0])-(z[2]-z[0])*(y[1]-y[0]))*(sx-x[0])
                    + ((z[2]-z[0])*(x[1]-x[0])-(z[1]-z[0])*(x[2]-x[0]))*(sy-y[0])) as f64/det as f64;
                // The GE's reciprocal has 17 bits.
                assert!((shader as f64-exact).abs() < 4.0, "{v:?} {px},{py}: {shader} for {exact}");
            }
        }
        // Along whole steps it is exact: 64 depths over 256 pixels.
        let v = [(0.0,0.0,1000.0),(256.0,0.0,1064.0),(0.0,64.0,1000.0)].map(|(x,y,z)| Vertex { x, y, z: z/DEPTHS, ..Vertex::default() });
        assert_eq!(depth_plane(&v), [[1000.0,0.0,0.0,0.0],[2048.0,4096.0,0.0,0.0]]);
    }

    /// The i64 plane fast path matches the i128 reference path bit-for-bit.
    #[test]
    fn fixed_plane_i64_matches_i128() {
        let mut seed = 0x1234_5678u32;
        let mut next = |n: u32| { seed ^= seed<<13; seed ^= seed>>17; seed ^= seed<<5; seed%n };
        for _ in 0..4000 {
            let tri = [0; 3].map(|_| Vertex {
                x: next(480 * 16) as f32 / 16.0,
                y: next(272 * 16) as f32 / 16.0,
                z: next(65536) as f32 / DEPTHS,
                u: (next(1024) as f32 - 512.0) / 64.0,
                v: (next(1024) as f32 - 512.0) / 64.0,
                w: (next(200) as f32 + 1.0) / 10.0,
                q: 1.0,
                ..Vertex::default()
            });
            let setup = TriSetup::of(&tri);
            let dp_fast = depth_plane_with_mode(&setup, &tri, true);
            let dp_ref = depth_plane_with_mode(&setup, &tri, false);
            for r in 0..2 {
                for c in 0..4 {
                    assert_eq!(dp_fast[r][c].to_bits(), dp_ref[r][c].to_bits());
                }
            }
            let value = [tri[0].u as f64, tri[1].u as f64, tri[2].u as f64];
            for through in [false, true] {
                let fast = fixed_plane_with(&setup, &value, 1.0, through, true);
                let ref128 = fixed_plane_with(&setup, &value, 1.0, through, false);
                assert_eq!(fast.is_some(), ref128.is_some());
                if let (Some((fp, fg)), Some((rp, rg))) = (fast, ref128) {
                    for r in 0..2 {
                        for c in 0..4 {
                            assert_eq!(fp[r][c].to_bits(), rp[r][c].to_bits());
                        }
                    }
                    assert_eq!(fg.to_bits(), rg.to_bits());
                }
            }
        }
    }

    /// The shader compares 1/w with one number where the GE subtracts two
    /// logarithms: they agree for any 1/w, next to each step included.
    #[test]
    fn one_number_tells_a_minified_texture() {
        for base in -600..600 {
            let below = minified_below(base);
            for at in base-2..=base+2 {
                let step = minified_below(at).to_bits();
                for bits in [step-1, step, step+1, step+0x3_ffff] {
                    let q = f32::from_bits(bits);
                    assert_eq!(q < below, base - texture::ge_log16(q) > 0, "{base} {q}");
                }
            }
        }
        assert_eq!(minified_below(i32::MIN/2), 0.0);
    }

    /// Which part of the palette each level of an indexed texture takes when
    /// every level has its own.
    #[test]
    fn mip_levels_have_the_palettes_a_psp_gives_them() {
        // Index 3 everywhere; each 16-bit colour of the palette says where it is.
        for (format, colors, level) in (4..8u32).flat_map(|f| [1u32,3].map(move |c| (f,c))).flat_map(|(f,c)| (0..4u32).map(move |l| (f,c,l))) {
            let mut rig = Rig { ram: vec![0; 0x2_0000], ..Rig::new() };
            let index = [0x3333_3333, 0x0303_0303, 0x0003_0003, 3][format as usize-4];
            rig.words(0x4000, &[index; 0x400]);
            rig.words(0x8000, &(0..512u32).map(|i| if colors == 3 { 0xff00_0000 | i } else { (2*i+1)<<16 | 2*i }).collect::<Vec<_>>());
            let mut list = vec![0x1008_0000, 0x0100_1000, 0x1280_011e, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479,
                0xd500_0000 | 271<<10 | 479, 0xb000_8000, 0xb108_0000, 0xc500_ff00 | colors, 0xc400_0040, 0xc300_0000 | format, 0xc900_0103,
                0xc203_0100, 0xc600_0004, 0xc800_0001 | level<<20, 0x1e00_0001];
            for i in 0..4u32 { list.extend([(0xa0+i)<<24 | 0x4000, (0xa8+i)<<24 | 0x8_0010, (0xb8+i)<<24 | 0x303]); }
            list.extend([0x0406_0002, 0x0f00_0000, 0x0c00_0000]);
            rig.words(0x1000, &[0, !0, 10<<16 | 10, 100, 8<<16 | 8, !0, 50<<16 | 50, 100]);
            let entry = 3 + match (format, colors) { (4, _) => 16*level, (5, 1) => 256*(level&1), _ => 0 };
            let five = |v: u32| (v&31)<<3 | (v&31)>>2;
            let want = if colors == 3 { 0xff00_0000 | entry } else { five(entry) | five(entry>>5)<<8 | five(entry>>10)<<16 | (entry>>15)*0xff00_0000 };
            assert_eq!(watch(rig, &list).texel, want, "format {format}, colours {colors}, level {level}");
        }
    }

    /// The three edges have exactly the pixels inside that the GE draws: two
    /// triangles that share an edge share no pixel and leave none out.
    #[test]
    fn edges_hold_the_pixels_the_ge_draws() {
        let vertex=|x:i32,y:i32| Vertex { x: x as f32/16.0, y: y as f32/16.0, ..Vertex::default() };
        let inside=|e:&[[f32;4];3],x:i32,y:i32| (0..3).all(|i| e[0][i]*x as f32+e[1][i]*y as f32+e[2][i] > -0.5);
        // Corners in sixteenths; 8 is a pixel's centre.
        for q in [[(0,0),(320,0),(320,160),(0,160)],[(8,8),(328,24),(296,168),(40,136)],[(24,8),(168,8),(168,152),(24,152)],[(130,3),(250,120),(120,250),(5,121)]] {
            for (a,b) in [([0,1,2],[0,2,3]),([2,1,0],[3,0,2])] {
                let [one,two]=[a,b].map(|t| edge_functions(&t.map(|i:usize| vertex(q[i].0,q[i].1))));
                let whole=|x:i64,y:i64| (0..4).all(|i| {
                    let ((ax,ay),(bx,by))=(q[i],q[(i+1)%4]);
                    let (across,down)=((ay-by) as i64,(bx-ax) as i64);
                    let e=across*(16*x+8-ax as i64)+down*(16*y+8-ay as i64);
                    e>0 || e==0 && (across>0 || across==0 && down>0)
                });
                for (x,y) in (0..24).flat_map(|x| (0..18).map(move |y| (x,y))) {
                    let n=inside(&one,x,y) as u32+inside(&two,x,y) as u32;
                    assert_eq!(n,whole(x as i64,y as i64) as u32,"{q:?} {a:?} at {x},{y}");
                }
            }
        }
    }

    /// Each mip level has the size its own register gives it, not half of the
    /// last one's.
    #[test]
    fn mip_levels_have_sizes_of_their_own() {
        struct Levels { rig: Rig, seen: Option<(u32,u32,u32,[f32;4],Vec<u32>)> }
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 { write(unsafe { &raw mut (*p.cast::<Levels>()).rig }.cast(), address, n) }
        extern "C" fn drawn(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let (p, r) = unsafe { (&mut *p.cast::<Levels>(), &*r) };
            if r.texture_levels > 1 {
                let texels = unsafe { slice::from_raw_parts(r.texture.cast::<u32>(), (r.texture_width*r.texture_height) as usize) };
                p.seen = Some((r.texture_width,r.texture_height,r.texture_levels,r.pixel[29],texels.to_vec()));
            }
            0
        }
        // Sizes of the levels as registers; what the shader gets; the row each begins at.
        for (sizes, want, rows, at) in [
            ([0x203u32,0x102,0x001], [(0x23|0x12<<8|0x01<<16) as f32,0.0,0.0,0.0], 4+2+1, [0usize,4,6]),
            ([0x203,0x202,0x101], [(0x23|0x22<<8|0x11<<16) as f32,0.0,0.0,4.0], 12, [0,4,8]),
            ([0x102,0x203,0x001], [(0x12|0x23<<8|0x01<<16) as f32,0.0,0.0,4.0], 12, [0,4,8]),
            ([0x103,0x002,0x001], [(0x13|0x02<<8|0x01<<16) as f32,0.0,0.0,2.0], 6, [0,2,4]),
        ] {
            let mut rig = Rig::new();
            for i in 0..3 { rig.words(0x1000+i*0x100, &[0xff00_0001+i as u32; 32]); }
            rig.words(0x800, &[0, !0, 10<<16 | 10, 100, 4<<16 | 8, !0, 50<<16 | 50, 100]);
            let mut list = vec![0x1008_0000, 0x0100_0800, 0x1280_011e, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479,
                0xd500_0000 | 271<<10 | 479, 0xc300_0003, 0xc900_0103, 0xc202_0000, 0xc600_0004, 0xc800_0002, 0x1e00_0001];
            for i in 0..3u32 { list.extend([(0xa0+i)<<24 | (0x1000+i*0x100), (0xa8+i)<<24 | 0x8_0008, (0xb8+i)<<24 | sizes[i as usize]]); }
            list.extend([0x0406_0002, 0x0f00_0000, 0x0c00_0000]);
            rig.words(0, &list);
            let mut p = Levels { rig, seen: None };
            let mut ge = Ge::new();
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            assert_eq!(unsafe { ge_run(&mut ge, 0, 1000, Some(memory), Some(drawn), (&raw mut p).cast()) }, 0, "fault {:08x}", ge.fault);
            let (w, h, levels, packed, texels) = p.seen.expect("levels");
            assert_eq!((w, h, levels, packed), (8, rows, 3, want));
            for (i, at) in at.into_iter().enumerate() {
                let last = (at + (1<<(sizes[i]>>8)) - 1)*8 + (1<<(sizes[i]&15)) - 1;
                assert_eq!((texels[at*8], texels[last]), (0xff00_0001+i as u32, 0xff00_0001+i as u32), "{sizes:x?} level {i}");
            }
        }
    }

    /// Vertices given as registers carry texture coordinates too.
    #[test]
    fn immediate_vertices_are_textured() {
        let mut list = vec![0x1008_0000, 0x1280_011e, 0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0x1600_0000 | 271<<10 | 479,
            0xd500_0000 | 271<<10 | 479, 0xa000_0800, 0xa808_0008, 0xb800_0303, 0xc300_0003, 0xc900_0103, 0x1e00_0001];
        for (i, (x, u)) in [(16u32, 0.0f32), (48, 8.0)].into_iter().enumerate() {
            list.extend([0xf000_8000 + x*16, 0xf100_8000 + x*16, 0xf200_0064, float(0xf3, u), float(0xf4, u/2.0), float(0xf5, 1.0), 0xf6ff_ffff,
                0xf720_00ff | if i == 0 { 6 } else { 7 } << 8]);
        }
        list.extend([0x0f00_0000, 0x0c00_0000]);
        let mut rig = Rig::new();
        rig.words(0x800, &[0xff12_3456; 64]);
        let seen = watch(rig, &list);
        assert_eq!(seen.texel, 0xff12_3456);
        let corner = |x: f32| seen.rig.draws.iter().find(|v| v.x == x && v.y == x).map(|v| (v.u, v.v));
        assert_eq!((corner(16.0), corner(48.0)), (Some((0.0,0.0)), Some((1.0,0.5))));
    }

    #[test]
    fn the_stencil_counts_in_the_steps_its_format_holds() {
        extern "C" fn counts(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            unsafe { (*p.cast::<(Rig,Vec<(f32,f32)>)>()).1.push(((*r).pixel[15][2], (*r).pixel[18][3])); }
            0
        }
        extern "C" fn memory(p: *mut c_void, address: u32, n: u32) -> *const u8 {
            write(unsafe { &raw mut (*p.cast::<(Rig,Vec<(f32,f32)>)>()).0 }.cast(), address, n)
        }
        for (format, count) in [0.0, 255.0, 17.0, 1.0].into_iter().enumerate() { for ops in [0x04_0000, 0x05_0000, 0x00_0004, 0x00_0005] {
            let mut seen = (Rig::new(), Vec::<(f32,f32)>::new());
            seen.0.words(0, &[0x1008_0000, 0x0100_1000, 0x1280_011c, 0x9c00_0000, 0x9d00_0200, 0xd200_0000 | format as u32, 0x1600_0000 | 271<<10 | 479,
                0xd500_0000 | 271<<10 | 479, 0x2400_0001, 0xdcff_2006, 0xdd00_0000 | ops, 0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
            for (i,(x,y)) in [(0u32,0u32),(400,0),(0,200)].into_iter().enumerate() { seen.0.words(0x1000+i*12, &[0xff00ff00, y<<16 | x, 100]); }
            let mut ge = Ge::new();
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            assert_eq!(unsafe { ge_run(&mut ge, 0, 1000, Some(memory), Some(counts), (&raw mut seen).cast()) }, 0);
            assert_eq!(seen.1, [(count, count)], "format {format} ops {ops:x}");
        } }
    }
    /// No stencil state is refused: what GXM's own cannot do goes to the
    /// shader that can.
    #[test]
    fn every_stencil_state_is_drawn() {
        let mut r = Rig::new();
        for mask in [0, 0x0f, 0xff] { for format in 0..4 { for depth in 0..2 { for test in 0..8 {
            for ops in 0..6*6*6u32 {
                let ops = ops%6 | (ops/6%6) << 8 | (ops/36) << 16;
                r.draws.clear();
                play(&mut r, &[0x1008_0000, 0x0100_1000, 0x1280_011c, 0x9c00_0000, 0x9d00_0200, 0xd200_0000 | format, 0x1600_0000 | 271<<10 | 479,
                    0xd500_0000 | 271<<10 | 479, 0x2400_0001, 0x2300_0000 | depth, 0xde00_0004, 0xdcff_2000 | test, 0xdd00_0000 | ops, 0xe900_0000 | mask,
                    0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
            }
        } } } }
    }

    /// A morphed vertex is skinned after its targets have been summed.
    #[test]
    fn a_morphed_vertex_is_skinned() {
        let mut r = Rig::new();
        let mut list = vec![0x1008_0000];
        transformed(&mut list);
        // Two targets of half each and one bone that moves by a quarter.
        list.extend([0x0100_1000, 0x1204_0780, 0x2c3f_0000, 0x2d3f_0000, 0x2a00_0000]);
        for i in 0..12 { list.push(0x2b00_0000 | match i { 0|4|8 => 0x3f8000, 9 => 0x3e8000, _ => 0 }); }
        list.extend([0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
        for (i,(x,y)) in [(0.0f32,0.25f32),(0.5,0.25),(0.0,0.5)].into_iter().enumerate() {
            for target in 0..2 {
                let x = x + if target==0 { 0.0 } else { 0.25 };
                r.words(4096+32*i+16*target, &[1.0f32.to_bits(), x.to_bits(), y.to_bits(), 0]);
            }
        }
        play(&mut r, &list);
        assert_eq!(r.draws.iter().map(|v| (v.x,v.y)).collect::<Vec<_>>(), [(96.0,64.0),(224.0,64.0),(96.0,128.0)]);
    }

    /// Bones and morph targets go through the GE's adder, which drops what is
    /// below the last bit of the larger number each time, and the targets of a
    /// bone's weight are summed like any other value.
    #[test]
    fn bones_and_targets_are_added_like_the_ge_s() {
        // 1 and then three times less than the last of its 15 bits.
        let small = 1.5f32/65536.0;
        assert_eq!((0..3).fold(1.0, |sum,_| gelight::add_product(sum,small,1.0)), 1.0);
        assert_eq!(gelight::add_product(1.0,small,2.0), 1.0+1.0/32768.0);
        let mut ge = GeState::new();
        // One bone: a third, whose product with a weight of a third the GE
        // cuts to 15 bits below the first (steps of 2^-19), and a
        // translation, beside which only steps of 2^-17 are left of it.
        let third = f32::from_bits(0x3eaa_aa00);
        for (i,v) in [(0,third),(4,1.0),(8,1.0),(9,1.0)] { ge.matrices.bones[i] = v; }
        let entry = (f64::from(third)*f64::from(third)*524288.0).floor()/524288.0;
        assert_eq!(gelight::skin(&ge,&[third],[1.0,0.0,0.0],false)[0] as f64, entry);
        let moved = gelight::skin(&ge,&[third],[1.0,0.0,0.0],true)[0] as f64;
        assert_eq!(moved, f64::from(third)+(entry*131072.0).floor()/131072.0);

        // A weight of 1 in one target and 0 in the other, half of each, moves
        // the vertex by half of what its bone does.
        let mut r = Rig::new();
        let mut list = vec![0x1008_0000];
        transformed(&mut list);
        list.extend([0x0100_1000, 0x1204_0780, 0x2c3f_0000, 0x2d3f_0000, 0x2a00_0000]);
        for i in 0..12 { list.push(0x2b00_0000 | match i { 0|4|8 => 0x40_0000, _ => 0 }); }
        list.extend([0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
        for (i,(x,y)) in [(0.25f32,0.25f32),(0.5,0.25),(0.25,0.5)].into_iter().enumerate() {
            for target in 0..2 {
                r.words(4096+32*i+16*target, &[if target==0 { 1.0f32 } else { 0.0 }.to_bits(), x.to_bits(), y.to_bits(), 0]);
            }
        }
        play(&mut r, &list);
        let mut plain = Rig::new();
        let mut list = vec![0x1008_0000];
        transformed(&mut list);
        list.extend([0x0100_1000, 0x1200_0180, 0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
        for (i,(x,y)) in [(0.25f32,0.25f32),(0.5,0.25),(0.25,0.5)].into_iter().enumerate() { plain.words(4096+12*i, &[x.to_bits(), y.to_bits(), 0]); }
        play(&mut plain, &list);
        assert_eq!(r.draws.iter().map(|v| (v.x,v.y)).collect::<Vec<_>>(), plain.draws.iter().map(|v| (v.x,v.y)).collect::<Vec<_>>());
    }

    /// A stall splits a list anywhere, so what one run leaves for the next
    /// draw has to survive it: the buffers drawn so far, which a texture may
    /// name, and the kind of primitive a later draw can continue.
    #[test]
    fn a_stall_keeps_the_drawn_buffers_and_the_last_primitive() {
        extern "C" fn record(p: *mut c_void, _: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            unsafe { (&mut *p.cast::<(Rig,Vec<(u32,u32)>)>()).1.push((n,(*r).source.address)); }
            0
        }
        extern "C" fn read_pair(p: *mut c_void, addr: u32, n: u32) -> *const u8 {
            read(unsafe { core::ptr::addr_of_mut!((*p.cast::<(Rig,Vec<(u32,u32)>)>()).0) }.cast(), addr, n)
        }
        let list = [0x1008_0000, 0x0100_0400, 0x1280_011e, 0x1600_0000 | (271<<10) | 479,
            0x9c00_0000, 0x9d00_0200, 0xd200_0003, 0xe900_00ff, 0xd400_0000, 0xd500_0000 | (271<<10) | 479,
            0x0406_0002,
            // Another buffer, textured with the first, through the kept kind.
            0x9c08_8000, 0xa000_0000, 0xa804_0200, 0xb800_0808, 0xc300_0003, 0x1e00_0001,
            0x0100_0400, 0x0407_0002, 0x0f00_0000, 0x0c00_0000];
        let outcome = |stalls: &[u32]| {
            let mut pair = (Rig::new(), Vec::new());
            let mut ge = Ge::new();
            pair.0.words(0, &list);
            // Texture coordinates, colour and position, sixteen bits each.
            pair.0.words(1024, &[0, 0xffff_ffff, 0, 0, 0x0040_0040, 0xffff_ffff, 0x0040_0040, 0]);
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            let user = (&mut pair as *mut (Rig,Vec<(u32,u32)>)).cast();
            for &stall in stalls {
                assert_eq!(unsafe { ge_run(&mut ge, BASE + 4*stall, 100, Some(read_pair), Some(record), user) }, 1);
            }
            assert_eq!(unsafe { ge_run(&mut ge, 0, 100, Some(read_pair), Some(record), user) }, 0);
            pair.1
        };
        let whole = outcome(&[]);
        assert_eq!(whole, [(6u32, 0u32), (6, 0x0400_0000)]);
        assert_eq!(outcome(&[11]), whole);
    }

    /// Games draw their displays in through mode at the depth that is
    /// nearest, with the range their 3D scene left behind still set.
    #[test]
    fn the_depth_range_does_not_cut_through_mode_triangles() {
        let mut r = Rig::new();
        let mut ge = Ge::new();
        r.words(0, &[0x1008_0000, 0x0100_0400, 0x1280_011c, 0x1600_0000 | (271<<10) | 479,
            0x9d00_0200, 0xd200_0003, 0xe900_00ff, 0xd500_0000 | (271<<10) | 479,
            0xd600_0000, 0xd700_7fff, 0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
        // Colour and position, the depth the farthest from the range.
        r.words(1024, &[0xffff_ffff, 0, 0xffff, 0xffff_ffff, 16, 0xffff, 0xffff_ffff, 16<<16, 0xffff]);
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(r.run(&mut ge, 0, 100), 0);
        assert_eq!(r.draws.len(), 3);
        assert!(r.draws.iter().all(|v| v.z == 65535.0/DEPTHS));
    }

    /// The GE keeps only the bits of a register it has a use for, and games
    /// leave others set: here clear mode is left with its masks still there,
    /// and the scissor reaches past the screen.
    #[test]
    fn bits_the_ge_does_not_use_change_nothing() {
        extern "C" fn record(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let seen = unsafe { &mut (*p.cast::<(Rig,Vec<(u32,u32,[u32;4],f32)>)>()).1 };
            unsafe { seen.push(((*r).clear, (*r).depth_write, (*r).scissor, (*v.add(n as usize-1)).x)); }
            0
        }
        extern "C" fn read_pair(p: *mut c_void, addr: u32, n: u32) -> *const u8 {
            read(unsafe { core::ptr::addr_of_mut!((*p.cast::<(Rig,Vec<(u32,u32,[u32;4],f32)>)>()).0) }.cast(), addr, n)
        }
        let outcome = |clear: u32, enable: u32, mask: u32, corner: u32| {
            let mut pair = (Rig::new(), Vec::new());
            let mut ge = Ge::new();
            pair.0.words(0, &[0x1008_0000, 0x0100_0400, 0x1280_011c, 0x1600_0000 | (271<<10) | 479,
                0x9d00_0200, 0xd200_0003, 0xe900_00ff, 0xd300_0701, 0xd300_0000 | clear,
                0x2300_0000 | enable, 0xde00_0001, 0xe700_0000 | mask, 0xd500_0000 | corner,
                0x0403_0003, 0x0f00_0000, 0x0c00_0000]);
            pair.0.words(1024, &[0xffff_ffff, 0, 0, 0xffff_ffff, 16, 0, 0xffff_ffff, 16<<16, 0]);
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            let user = (&mut pair as *mut (Rig,Vec<(u32,u32,[u32;4],f32)>)).cast();
            assert_eq!(unsafe { ge_run(&mut ge, 0, 100, Some(read_pair), Some(record), user) }, 0);
            pair.1
        };
        let plain = outcome(0, 1, 1, (271<<10) | 479);
        assert_eq!(plain, [(0u32, 0u32, [0u32,0,479,271], 0.0f32)]);
        assert_eq!(outcome(0x700, 0xff01, 0xffff, (272<<10) | 480), plain);
    }

    /// A texture is as large as its size says, and one that starts near the
    /// end of video memory reads on into the next mirror of it.
    #[test]
    fn a_texture_past_the_end_of_video_memory_reads_its_mirror() {
        extern "C" fn record(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let (_, texels) = unsafe { &mut *p.cast::<(Vec<u8>,Vec<u32>)>() };
            let r = unsafe { &*r };
            texels.extend_from_slice(unsafe { slice::from_raw_parts(r.texture.cast::<u32>(), (r.texture_width*r.texture_height) as usize) });
            0
        }
        extern "C" fn read_vram(p: *mut c_void, addr: u32, n: u32) -> *const u8 {
            let (vram, _) = unsafe { &*p.cast::<(Vec<u8>,Vec<u32>)>() };
            let start = (addr & 0x1f_ffff) as usize;
            vram.get(start..start + n as usize).map_or(core::ptr::null(), |s| s.as_ptr())
        }
        let mut pair = (vec![0u8; 0x20_0000], Vec::new());
        let mut put = |at: usize, words: &[u32]| for (i, w) in words.iter().enumerate() {
            pair.0[at + 4*i..at + 4*i+4].copy_from_slice(&w.to_le_bytes());
        };
        // Eight rows of eight texels, the first two of them before the end.
        for i in 0..64usize { put((0x1f_ffc0 + 4*i) & 0x1f_ffff, &[0xff00_0000 | i as u32]); }
        put(0x1000, &[0x1004_0000, 0x0100_2000, 0x1280_011e, 0x1600_0000 | (271<<10) | 479, 0x9c10_0000,
            0x9d04_0200, 0xd200_0003, 0xe900_00ff, 0xd500_0000 | (271<<10) | 479, 0xa01f_ffc0, 0xa804_0008,
            0xb800_0303, 0xc300_0003, 0x1e00_0001, 0x0406_0002, 0x0f00_0000, 0x0c00_0000]);
        put(0x2000, &[0, 0xffff_ffff, 0, 0, 0x0008_0008, 0xffff_ffff, 0x0008_0008, 0]);
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, 0x0400_1000) }, 0);
        let user = (&mut pair as *mut (Vec<u8>,Vec<u32>)).cast();
        assert_eq!(unsafe { ge_run(&mut ge, 0, 100, Some(read_vram), Some(record), user) }, 0);
        assert_eq!(pair.1, (0..64).map(|i| 0xff00_0000 | i).collect::<Vec<u32>>());
    }

    #[test]
    fn wrapped_texture_pitch_uses_a_sixteen_byte_row() {
        // An 8×4 ABGR texture with a zero encoded pitch advances four
        // texels per row, regardless of its eight-texel logical width.
        let mut rig = Rig::new();
        let address = BASE + 0x400;
        for i in 0..20 { rig.words(0x400 + 4*i, &[0xff00_0000 | i as u32]); }
        let mut state = GeState::new();
        for word in [0xa000_0400, 0xa808_0800, 0xb800_0203, 0xc300_0003, 0xc900_0100] {
            state.set_register(Command(word));
        }
        assert_eq!(state.texture_address(), address);
        let mut textures = Textures::new();
        let mut vram = Vram::new();
        let host = Host { read, write: None, draw: None, buffers: None, user: (&mut rig as *mut Rig).cast(), guest: (&mut rig as *mut Rig).cast() };
        let (w,h,_,p) = textures.decode(&state, &mut vram, &host, true).unwrap();
        assert_eq!((w,h), (8,4));
        let image = unsafe { slice::from_raw_parts(p.cast::<u32>(), 32) };
        assert_eq!(&image[8..16], &[0xff000004,0xff000005,0xff000006,0xff000007,0xff000008,0xff000009,0xff00000a,0xff00000b]);
        assert_eq!(image[31], 0xff000013);
    }

    #[test]
    fn indexed_rectangle_uses_second_vertex_attributes_and_inclusive_scissor() {
        let mut r = Rig::new();
        let mut ge = Ge::new();
        r.words(0, &[0x1008_0000, 0x0100_0400, 0x0200_0500, 0x1280_091c,
            0x1600_0000 | (271<<10) | 479, 0x9d00_0200, 0xd200_0003,
            0xe900_00ff, 0xd400_0000 | (11<<10) | 14, 0xd500_0000 | (20<<10) | 30,
            0x0406_0002, 0x0f00_0000, 0x0c00_0000]);
        r.words(1024, &[0xffdd_0000, (200<<16)|200, 21, 0xff00_ff00, (80<<16)|100, 31,
            0xffff_0000, 0, 12]);
        r.ram[1280..1282].copy_from_slice(&[2, 1]);
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(r.run(&mut ge, 0, 100), 0);
        assert_eq!(r.draws.len(), 6);
        assert_eq!((r.draws[0].x, r.draws[0].y), (14.0, 11.0));
        assert_eq!((r.draws[4].x, r.draws[4].y), (31.0, 21.0));
        assert!(r.draws.iter().all(|v| v.rgba == 0xff00_ff00 && v.z == 31.0/DEPTHS));
    }

    #[test]
    fn strided_halfword_transfer_leaves_padding_untouched() {
        let mut r = Rig::new();
        let mut ge = Ge::new();
        r.words(0, &[0xb200_0400, 0xb308_0008, 0xb400_0600, 0xb508_0010,
            0xeb00_0001, 0xec00_0403, 0xee00_0402, 0xea00_0000, 0x0f00_0000, 0x0c00_0000]);
        for i in 0..32 { r.ram[1024+i] = i as u8; }
        r.ram[1536..1536+96].fill(0x5a);
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(r.run(&mut ge, 0, 100), 0);
        let mut expected = [0x5a; 96];
        expected[38..44].copy_from_slice(&[2,3,4,5,6,7]);
        expected[70..76].copy_from_slice(&[18,19,20,21,22,23]);
        assert_eq!(&r.ram[1536..1536+96], &expected);
    }

    /// `tests/gpu/transfer/overlap.cpp` from `pspautotests`, whose recorded
    /// PSP results are in `overlap.expected`: sixteen 1024-byte rows copied
    /// between VRAM addresses, where the destination either sits in another
    /// mirror (the alignment group, which shows the GE dropping the low four
    /// bits of both addresses) or overlaps the source (the overlap group,
    /// where the GE's four 16-byte buffer slots leave stale bytes behind
    /// whenever source and destination are less than those four blocks
    /// apart). The test fills 0x4000 bytes from the start of VRAM with
    /// `i & 0xff`, fills the destination with 0xff, runs the transfer, and
    /// reports `memcmp(mem1, mem2, 1024)` and one pair of bytes from each.
    fn recorded_transfer(from: u32, to: u32, bpp: u32, at: usize) -> (i32, [u8; 4]) {
        const LIST: u32 = 0x0410_6000;
        let mut r = Rig::vram(0x10_8000);
        let mut ge = Ge::new();
        let (mem1, mem2) = (0x0400_0000 + from, 0x0400_0000 + to);
        let (stride, cols) = if bpp == 32 { (256, 255) } else { (512, 511) };
        let word = |cmd: u32, addr: u32| (cmd<<24) | (addr & 0x00ff_ffff);
        let wide = |cmd: u32, addr: u32| (cmd<<24) | ((addr & 0xff00_0000)>>8) | stride;
        r.words((LIST - 0x0400_0000) as usize, &[word(0xb2, mem1), wide(0xb3, mem1), 0xeb00_0000,
            word(0xb4, mem2), wide(0xb5, mem2), 0xec00_0000,
            0xee00_0000 | (15<<10) | cols, 0xea00_0000 | (bpp == 32) as u32,
            0x0f00_0000, 0x0c00_0000]);
        for i in 0..0x4000usize { r.ram[i] = i as u8; }
        let (one, two) = ((mem1 - 0x0400_0000) as usize, (mem2 - 0x0400_0000) as usize);
        r.ram[two..two+0x4000].fill(0xff);
        assert_eq!(unsafe { ge_start(&mut ge, LIST) }, 0);
        assert_eq!(r.run(&mut ge, 0, 100), 0);
        let diff = (0..1024).find(|&i| r.ram[one+i] != r.ram[two+i])
            .map_or(0, |i| r.ram[one+i] as i32 - r.ram[two+i] as i32);
        (diff, [r.ram[one+at], r.ram[one+at+1], r.ram[two+at], r.ram[two+at+1]])
    }

    #[test]
    fn transfer_addresses_drop_their_low_bits_like_recorded_psp_vram() {
        for (name, from, to, want) in [
            ("source offset 0", 0x00, 0x10_0000, (0, [0, 1, 0, 1])),
            ("source offset 4", 0x04, 0x10_0000, (4, [4, 5, 0, 1])),
            ("source offset 8", 0x08, 0x10_0000, (8, [8, 9, 0, 1])),
            ("source offset 15", 0x0f, 0x10_0000, (15, [15, 16, 0, 1])),
            ("source offset 16", 0x10, 0x10_0000, (0, [16, 17, 16, 17])),
            ("dest offset 4", 0x00, 0x10_0004, (-4, [0, 1, 4, 5])),
            ("dest offset 8", 0x00, 0x10_0008, (-8, [0, 1, 8, 9])),
            ("dest offset 15", 0x00, 0x10_000f, (-15, [0, 1, 15, 16])),
            ("dest offset 16", 0x00, 0x10_0010, (0, [0, 1, 0, 1])),
        ] {
            assert_eq!(recorded_transfer(from, to, 16, 0), want, "{name}");
        }
    }

    #[test]
    fn overlapping_transfer_rows_match_recorded_psp_results() {
        for (delta, at, want) in [
            (0x50u32, 0x4f, (0, [79, 0, 79, 0])),
            (0x40, 0x3f, (0, [63, 0, 63, 0])),
            (0x30, 0x2f, (-255, [47, 0, 47, 255])),
            (0x20, 0x1f, (-255, [31, 0, 31, 255])),
            (0x10, 0x0f, (-255, [15, 0, 15, 255])),
            (0x01, 0x00, (-255, [0, 255, 255, 255])),
        ] {
            for bpp in [16, 32] {
                assert_eq!(recorded_transfer(0, delta, bpp, at), want, "overlap {delta:#x}, {bpp}-bit");
            }
        }
    }

    /// `tests/gpu/transfer/mirrors.cpp` from `pspautotests`, whose recorded
    /// PSP results are in `mirrors.expected`: with the GE's address
    /// translation off, a transfer addressing any of VRAM's four 2 MiB
    /// mirrors reaches what the CPU sees at those addresses, and one that
    /// starts near a mirror's end carries on into the next. Two of them show
    /// memory 0x600 bytes out of order even then (edramswizzle.expected). The recorded run reports only that the destination
    /// matched the source read that way; this fills VRAM so a misplaced wrap
    /// cannot pass, and checks the whole 16 KiB the GE copied.
    #[test]
    fn transfers_through_vram_mirrors_wrap_like_recorded_psp_results() {
        const LIST: u32 = 0x041f_8000;
        for (name, from, to) in [
            ("primary -> primary", 0x00_0000u32, 0x10_0000u32),
            ("primary -> simple", 0x00_0000, 0x30_0000),
            ("primary -> identical", 0x00_0000, 0x50_0000),
            ("primary -> complex", 0x00_0000, 0x70_0000),
            ("straddle simple/identical, 0x200 each side", 0x3f_fe00, 0x10_0000),
            ("straddle simple/identical, 0x10 early", 0x3f_fff0, 0x10_0000),
            ("straddle identical/complex, 0x200 each side", 0x5f_fe00, 0x10_0000),
            ("straddle identical/complex, 0x10 early", 0x5f_fff0, 0x10_0000),
            // transfer/invalid.cpp: past the last mirror, the same wrap.
            ("read 1/16 lines before the window end", 0x7f_fc00, 0x10_0000),
            ("read 16 bytes before the window end", 0x7f_fff0, 0x10_0000),
            ("read from the window end", 0x80_0000, 0x10_0000),
            ("write 1/16 lines before the window end", 0x10_0000, 0x7f_fc00),
            ("write 16 bytes before the window end", 0x10_0000, 0x7f_fff0),
            ("write to the window end", 0x10_0000, 0x80_0000),
        ] {
            let mut r = Rig::vram(0x20_0000);
            let mut ge = Ge::new();
            assert_eq!(unsafe { ge_address_translation(&mut ge, 0) }, 0);
            // Where the byte the CPU reads at an offset into the mirrors is.
            let seen = |at: u32| (match at>>21 & 3 {
                1 => at ^ 0x600,
                3 => (at & !0x600 | (at & 0x200)<<1 | (at & 0x400)>>1) ^ 0x600,
                _ => at,
            } & 0x1f_ffff) as usize;
            let (mem1, mem2) = (0x0400_0000 + from, 0x0400_0000 + to);
            let word = |cmd: u32, addr: u32| (cmd<<24) | (addr & 0x00ff_ffff);
            let wide = |cmd: u32, addr: u32| (cmd<<24) | ((addr & 0xff00_0000)>>8) | 512;
            for i in 0..0x20_0000usize { r.ram[i] = (i ^ (i>>8) ^ (i>>16)) as u8; }
            r.words((LIST - 0x0400_0000) as usize, &[word(0xb2, mem1), wide(0xb3, mem1), 0xeb00_0000,
                word(0xb4, mem2), wide(0xb5, mem2), 0xec00_0000,
                0xee00_0000 | (15<<10) | 511, 0xea00_0000, 0x0f00_0000, 0x0c00_0000]);
            for i in 0..0x4000 { r.ram[seen(to + i)] = 0xff; }
            let want: Vec<u8> = (0..0x4000).map(|i| r.ram[seen(from + i)]).collect();
            assert_eq!(unsafe { ge_start(&mut ge, LIST) }, 0);
            assert_eq!(r.run(&mut ge, 0, 100), 0, "{name}");
            let got: Vec<u8> = (0..0x4000).map(|i| r.ram[seen(to + i)]).collect();
            assert_eq!(got, want, "{name}");
        }
    }

    #[test]
    fn transfer_masks_unused_mode_bits() {
        let mut r = Rig::new();
        let mut ge = Ge::new();
        for (mode, expected_bytes) in [(2u32, 4usize), (3u32, 8usize)] {
            r.ram[1024..1056].copy_from_slice(&(0u8..32).collect::<Vec<_>>());
            r.ram[1536..1568].fill(0x5a);
            r.words(0, &[0xb200_0400, 0xb308_0008, 0xb400_0600, 0xb508_0008,
                0xeb00_0000, 0xec00_0000, 0xee00_0001, 0xea00_0000 | mode,
                0x0f00_0000, 0x0c00_0000]);
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            assert_eq!(r.run(&mut ge, 0, 100), 0);
            assert_eq!(&r.ram[1536..1536+expected_bytes], &r.ram[1024..1024+expected_bytes]);
            assert!(r.ram[1536+expected_bytes..1568].iter().all(|&b| b == 0x5a));
        }
    }

    #[test]
    fn unsupported_zero_opcode_has_fault_and_prevents_later_transfer() {
        let mut r = Rig::new();
        let mut ge = Ge::new();
        r.words(0, &[0x0300_0000, 0xb200_0400, 0xb308_0008, 0xb400_0600, 0xb508_0008,
            0xea00_0001, 0x0f00_0000, 0x0c00_0000]);
        r.ram[1024] = 123;
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(r.run(&mut ge, 0, 100), -2);
        assert_eq!(unsafe { ge_fault(&ge) }, 0x0300_0000);
        assert_eq!(r.ram[1536], 0);
    }

    #[test]
    fn psp_transfer_oracle() {
        let mut r = Rig::new();
        let mut ge = Ge::new();
        let mut observations = Vec::new();
        r.ram.resize(0x200000, 0xbb);
        r.ram[4096..0x100000].fill(0xaa);
        let mut probe = |stride: u32, w: u32, h: u32, mode: u32| {
            r.ram[0x100000..].fill(0xbb);
            r.words(0, &[0xb2001000,0xb3080000|stride,0xeb000000,0xb4100000,0xb5080000|stride,
                0xec000000,0xee000000|(w-1u32)|((h-1u32)<<10),0xea000000|mode,0x0f000000,0x0c000000]);
            assert_eq!(unsafe { ge_start(&mut ge, BASE) },0);
            assert_eq!(r.run(&mut ge,0,100),0);
            observations.push(r.ram[0x100000..].iter().take_while(|&&v| v==0xaa).count());
        };
        for mode in 0..=1 {
            for stride in [0,256,1016,1024,1031,1032,2047,0xfc00] { probe(stride,1024,4,mode); }
        }
        for h in [512,256,128,64,4,1] { probe(512,1024,h,0); }
        probe(512,1,1,0);
        // What a PSP did with the same transfers, as pspautotests recorded it
        // (tests/gpu/commands/blocktransfer.expected, at the revision
        // docs/coverage.md names): bytes reached per stride with 16-bit and
        // then 32-bit elements, and per size.
        let expected = [
            2048,3584,8144,8192,8192,2048,2048,8192,
            4096,7168,16288,16384,16384,4096,4096,16384,
            525312,263168,132096,66560,5120,2048,2,
        ];
        assert_eq!(observations, expected);
    }

    // Host probe harness: load a .gep snapshot (tools/geprobe.py --export) and
    // report the draws our front end produces. Set GEP to the file, e.g.
    // GEP=build/jobs/lighting-0.gep cargo test probe_dump -- --nocapture
    struct Probe { memory: Vec<u8>, vram: Vec<u8>, draws: Vec<(Vec<Vertex>, u32, u32, [[f32;4];4], [f32;4], [f32;4], u32, u32, [f32;4], u32)> }
    extern "C" fn probe_read(p: *mut c_void, addr: u32, n: u32) -> *const u8 {
        let r = unsafe { &mut *p.cast::<Probe>() };
        if !r.vram.is_empty() && addr >> 24 == 4 {
            let start = (addr & 0x1f_ffff) as usize;
            return r.vram.get(start..start + n as usize).map_or(core::ptr::null(), |s| s.as_ptr());
        }
        let Some(start) = addr.checked_sub(BASE).map(|a| a as usize) else { return core::ptr::null() };
        r.memory.get(start..start + n as usize).map_or_else(|| {
            if std::env::var("GEPTRACE").is_ok() { println!("read miss {addr:08x} +{n}"); }
            core::ptr::null()
        }, |s| s.as_ptr())
    }
    /// The same memory, for a transfer that writes into it.
    extern "C" fn probe_write(p: *mut c_void, addr: u32, n: u32) -> *mut u8 {
        probe_read(p, addr, n) as *mut u8
    }
    extern "C" fn probe_draw(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
        let probe = unsafe { &mut *p.cast::<Probe>() };
        let raster = unsafe { &*r };
        probe.draws.push((unsafe { slice::from_raw_parts(v, n as usize) }.to_vec(), raster.shader, raster.clear,
            raster.pixel[19..23].try_into().unwrap(),raster.pixel[1],raster.pixel[0],raster.texture_width,raster.texture_height,raster.pixel[23],raster.texture_levels));
        0
    }
    // GEP_DIR=build/jobs ORACLE_DIR=<oracle> cargo test probe_sweep -- --nocapture
    #[test]
    fn probe_sweep() {
        let (Ok(jobs), Ok(oracle)) = (std::env::var("GEP_DIR"), std::env::var("ORACLE_DIR")) else { return };
        let mut names: Vec<_> = std::fs::read_dir(&jobs).unwrap().filter_map(|e| {
            let p = e.unwrap().path();
            (p.extension()? == "gep").then(|| p.file_stem().unwrap().to_string_lossy().into_owned())
        }).collect();
        names.sort();
        for name in names {
            let bytes = std::fs::read(format!("{jobs}/{name}.gep")).unwrap();
            let size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
            let rows = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
            let mut probe = Probe { memory: bytes[16..16 + size].to_vec(), vram: Vec::new(), draws: Vec::new() };
            let mut ge = Ge::new();
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            let rc = unsafe { ge_run(&mut ge, 0, 2_000_000, Some(probe_read), Some(probe_draw), (&mut probe as *mut Probe).cast()) };
            let Ok(image) = std::fs::read(format!("{oracle}/{name}.bin")) else {
                println!("{name}: no oracle (rc={rc})");
                continue;
            };
            let at = |x: usize, y: usize| u32::from_le_bytes(image[16 + (y * 512 + x) * 4..20 + (y * 512 + x) * 4].try_into().unwrap()) & 0xffffff;
            let (mut same, mut differ, mut first) = (0u32, 0u32, String::new());
            for (v, _, clear, ..) in probe.draws.iter() {
                if *clear != 0 { continue; }
                for quad in v.chunks_exact(6) {
                    let xs: Vec<i32> = quad.iter().map(|p| p.x as i32).collect();
                    let ys: Vec<i32> = quad.iter().map(|p| p.y as i32).collect();
                    let (x0, x1) = (*xs.iter().min().unwrap(), *xs.iter().max().unwrap());
                    let (y0, y1) = (*ys.iter().min().unwrap(), *ys.iter().max().unwrap());
                    if x1 - x0 != 1 || y1 - y0 != 1 || x0 < 0 || y0 < 0 || x0 >= 480 || y0 as u32 >= rows { continue; }
                    let (want, got) = (at(x0 as usize, y0 as usize), quad[0].rgba & 0xffffff);
                    if want == got { same += 1; } else {
                        differ += 1;
                        if first.is_empty() { first = format!(" first {x0},{y0} got {got:06x} want {want:06x}"); }
                    }
                }
            }
            println!("{name}: rc={rc} draws={} points same={same} differ={differ}{first}", probe.draws.len());
        }
    }

    #[test]
    fn probe_dump() {
        let Ok(path) = std::env::var("GEP") else { return };
        let bytes = std::fs::read(&path).expect("probe file");
        let dump = &bytes[..4] == b"GEPD";
        assert!(dump || &bytes[..4] == b"GEP1");
        let size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let crc = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let head = if dump { 20 } else { 16 };
        let mut probe = Probe { memory: bytes[head..head + size].to_vec(),
            vram: std::vec![0u8; 2*1024*1024], draws: Vec::new() };
        // A recorded job carries the pixels a buffer in video memory had,
        // each lot at its own address, after the list and the data it reads.
        if dump {
            let mut at = head + size;
            let end = at + u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
            while at + 8 <= end {
                let address = u32::from_le_bytes(bytes[at..at+4].try_into().unwrap()) as usize;
                let length = u32::from_le_bytes(bytes[at+4..at+8].try_into().unwrap()) as usize;
                // Video memory answers to four mirrors of the same 2 MiB.
                let offset = address & 0x1f_ffff;
                let room = probe.vram.len() - offset;
                probe.vram[offset..offset+length.min(room)]
                    .copy_from_slice(&bytes[at+8..at+8+length.min(room)]);
                at += 8 + (length + 3)/4*4;
            }
        }
        // A recorded list (tools/ppplay.py) holds whatever the game set,
        // commands outside the documented paths included: drop those, as the
        // replay in the conformance application does, and say how many.
        if dump {
            let mut dropped = 0;
            for i in 0..crc as usize {
                let word = u32::from_le_bytes(probe.memory[4*i..4*i+4].try_into().unwrap());
                if !check(Command(word)) { probe.memory[4*i..4*i+4].fill(0); dropped += 1; }
            }
            println!("dump {path} words={crc} dropped={dropped}");
        }
        let mut ge = Ge::new();
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        let rc = unsafe { ge_run_memory(&mut ge, 0, 2_000_000, Some(probe_read), Some(probe_write), Some(probe_draw), (&mut probe as *mut Probe).cast()) };
        println!("probe {path} rows={rows} crc={crc:08x} rc={rc} fault={:08x} stage={} draws={}",
            unsafe { ge_fault(&ge) }, unsafe { ge_stage(&ge) }, probe.draws.len());
        // With ORACLE set to a PPSSPP software-renderer readback of the
        // same job (512-pixel rows after a 16-byte header), compare the
        // colour of every single-pixel quad this list draws.
        if let Ok(oracle) = std::env::var("ORACLE") {
            let image = std::fs::read(&oracle).expect("oracle file");
            let at = |x: usize, y: usize| u32::from_le_bytes(image[16 + (y * 512 + x) * 4..20 + (y * 512 + x) * 4].try_into().unwrap()) & 0xffffff;
            let (mut same, mut differ) = (0u32, 0u32);
            for (v, _, clear, ..) in probe.draws.iter() {
                if *clear != 0 { continue; }
                for quad in v.chunks_exact(6) {
                    let xs = quad.iter().map(|p| p.x as i32).collect::<Vec<_>>();
                    let ys = quad.iter().map(|p| p.y as i32).collect::<Vec<_>>();
                    let (x0, x1) = (*xs.iter().min().unwrap(), *xs.iter().max().unwrap());
                    let (y0, y1) = (*ys.iter().min().unwrap(), *ys.iter().max().unwrap());
                    if x1 - x0 != 1 || y1 - y0 != 1 || x0 < 0 || y0 < 0 || x0 >= 480 || y0 as u32 >= rows { continue; }
                    let expected = at(x0 as usize, y0 as usize);
                    let got = quad[0].rgba & 0xffffff;
                    if expected == got { same += 1; } else {
                        differ += 1;
                        if differ <= 8 { println!("  point {x0},{y0} got {got:06x} want {expected:06x}"); }
                    }
                }
            }
            println!(" points same={same} differ={differ}");
            return;
        }
        for (i, (v, shader, clear, uv, mode, size, tw, th, lod, levels)) in probe.draws.iter().enumerate() {
            println!(" draw {i} shader={shader} clear={clear} n={} texMode={mode:?} sizeInfo={size:?} tex={tw}x{th} levels={levels} lod={lod:?} uv={uv:?}", v.len());
            for (j, p) in v.iter().enumerate().take(24) {
                println!("  v{j} ({:.4},{:.4},{:.6}) rgba={:08x} uv=({:.5},{:.5}) w={:.5} fog={:.5}", p.x, p.y, p.z, p.rgba, p.u, p.v, p.w, p.fog);
            }
        }
    }

    #[test]
    fn cpu_reads_depth_bytes_through_the_mirror_even_across_vram_wrap() {
        extern "C" fn read(p: *mut c_void, addr: u32, n: u32) -> *const u8 {
            let data = unsafe { &*p.cast::<Vec<u8>>() };
            let at = (addr - 0x0400_0000) as usize;
            data.get(at..at+n as usize).map_or(core::ptr::null(), |s| s.as_ptr())
        }
        let ge = ge_create();
        assert!(!ge.is_null());
        let mut vram = vec![0u8; 2 << 20];
        vram[0x1fdfbe..0x1fdfc0].copy_from_slice(&0x1234u16.to_le_bytes());
        vram[0x2040..0x2042].copy_from_slice(&0x5678u16.to_le_bytes());
        let mut bytes = [0; 4];
        assert_eq!(unsafe { ge_vram_read(ge, 0x047f_fffe, bytes.as_mut_ptr(), 4, Some(read), (&mut vram as *mut Vec<u8>).cast()) }, 0);
        assert_eq!(bytes, [0x34, 0x12, 0x78, 0x56]);
        unsafe { ge_destroy(ge) };
    }

    /// Runs recorded jobs (tools/framedumps.py pack) through the front end
    /// alone and says what each gave, so a refusal shows without a console.
    // DUMPS=probes.bin cargo test replay_dumps -- --nocapture
    #[test]
    fn replay_dumps() {
        use std::io::{Read as _, Seek as _, SeekFrom};
        struct Replay { memory: Vec<u8>, vram: Vec<u8>, draws: u32, trace: (u32,u32), at: Option<(f32,f32)>, calls: [u32;4], blank: Vec<u32> }
        extern "C" fn read(p: *mut c_void, address: u32, n: u32) -> *const u8 { write(p, address, n) }
        extern "C" fn write(p: *mut c_void, address: u32, n: u32) -> *mut u8 {
            let r = unsafe { &mut *p.cast::<Replay>() };
            let bytes = if address >= BASE {
                let at = address - BASE;
                at.checked_add(n).and_then(|end| r.memory.get_mut(at as usize..end as usize))
            } else if address & 0x3f80_0000 == 0x0400_0000 {
                let at = address & 0x1f_ffff;
                at.checked_add(n).and_then(|end| r.vram.get_mut(at as usize..end as usize))
            } else {
                None
            };
            bytes.map_or_else(|| {
                eprintln!("UNMAPPED {address:08x}+{n:#x} after {} draws", r.draws);
                core::ptr::null_mut()
            }, |s| s.as_mut_ptr())
        }
        // TRACE=first-last prints those draws.
        extern "C" fn draw(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let (replay, r) = unsafe { (&mut *p.cast::<Replay>(), &*r) };
            replay.draws += 1;
            if replay.trace.0 <= replay.draws && replay.draws <= replay.trace.1 {
                let v = unsafe { slice::from_raw_parts(v, n as usize) };
                // AT=x,y keeps the draws with a triangle over that point.
                let covers = |(x, y): (f32, f32)| v.chunks_exact(3).any(|t| {
                    let side = |a: &Vertex, b: &Vertex| (b.x-a.x)*(y-a.y) - (b.y-a.y)*(x-a.x);
                    let s = [side(&t[0],&t[1]), side(&t[1],&t[2]), side(&t[2],&t[0])];
                    s.iter().all(|s| *s >= 0.0) || s.iter().all(|s| *s <= 0.0)
                });
                if replay.at.is_some_and(|at| !covers(at)) { return 0 }
                println!("DRAW {} n={n} prim={} shader={} to={:x}/{}f{} from={:x}+{},{} {}x{} blend={}:{:x} write={} clear={} read={} scissor={:?} depth={}{}{} func={:x} alpha={:?} stencil={:?} uv={:?} lod={:?} mode={:?} q={:?} size={:?} env={:?} levels={} mips={:?} v={:?}", replay.draws, r.primitive, r.shader,
                    r.target.address, r.target.stride, r.target.format, r.source.address, r.source_column, r.source_row, r.texture_width, r.texture_height,
                    r.blend, r.equation, r.color_write, r.clear, r.frame_read, r.scissor, r.depth_test, r.depth_func, r.depth_write, r.texture_func, r.alpha, r.stencil, &r.pixel[19..23], r.pixel[23], r.pixel[1], &r.pixel[27..29], r.pixel[0], r.pixel[2], r.texture_levels, r.pixel[29],
                    v.iter().take(6).map(|v| (v.x, v.y, v.z, v.u, v.v, v.rgba)).collect::<Vec<_>>());
            }
            0
        }
        // A backend whose buffers are blank, to count what is asked of it.
        extern "C" fn reserve(p: *mut c_void, _: *const Surface) -> i32 { unsafe { (*p.cast::<Replay>()).calls[0] += 1; } 0 }
        extern "C" fn store(p: *mut c_void, _: *const Surface, _: u32, _: u32, pixels: *mut *const u32, across: *mut u32) -> i32 {
            unsafe { let r = &mut *p.cast::<Replay>(); r.calls[1] += 1; *pixels = r.blank.as_ptr(); *across = 1024; }
            0
        }
        extern "C" fn forget(p: *mut c_void, _: *const Surface) { unsafe { (*p.cast::<Replay>()).calls[2] += 1; } }
        extern "C" fn depth(p: *mut c_void, _: *const Surface, rows: u32, values: *mut *const u32, across: *mut u32) -> i32 {
            unsafe { let r = &mut *p.cast::<Replay>(); r.calls[3] += 1; *values = r.blank.as_ptr(); *across = 1024; }
            rows as i32
        }
        const BUFFERS: Buffers = Buffers { reserve, store, forget, depth: Some(depth), texture: None, aside: None, forget_depth: None, recasts: 0, mesh_held: None, mesh_keep: None };
        let trace = std::env::var("TRACE").ok().and_then(|t| t.split_once('-').map(|(a,b)| (a.parse().unwrap(), b.parse().unwrap()))).unwrap_or((1,0));
        let at = std::env::var("AT").ok().and_then(|t| t.split_once(',').map(|(a,b)| (a.parse().unwrap(), b.parse().unwrap())));
        let Ok(path) = std::env::var("DUMPS") else { return };
        let mut file = std::fs::File::open(&path).expect("jobs");
        let mut number = 0;
        loop {
            let mut head = [0u8;32];
            if file.read_exact(&mut head).is_err() { break }
            assert_eq!(&head[..4], b"GEPF");
            let field = |i: usize| u32::from_le_bytes(head[4*i..4*i+4].try_into().unwrap());
            let (memory, words, writes, blobs) = (field(1), field(3), field(4), field(5));
            let mut r = Replay { memory: vec![0; memory as usize], vram: vec![0; 2<<20], draws: 0, trace, at, calls: [0;4], blank: vec![0; 1024*1024] };
            file.read_exact(&mut r.memory).unwrap();
            let mut table = vec![0u8; writes as usize*24];
            file.read_exact(&mut table).unwrap();
            let blob = file.stream_position().unwrap();
            let user: *mut c_void = (&mut r as *mut Replay).cast();
            let mut dropped = std::collections::BTreeSet::new();
            for i in 0..words as usize {
                let word = u32::from_le_bytes(r.memory[4*i..4*i+4].try_into().unwrap());
                if !check(Command(word)) { r.memory[4*i..4*i+4].fill(0); dropped.insert(word); }
            }
            let mut ge = Ge::new();
            let mut rc = unsafe { ge_start(&mut ge, BASE) };
            for entry in table.chunks_exact(24).map(Some).chain([None]) {
                let w = |i: usize| entry.map_or(0, |e| u32::from_le_bytes(e[4*i..4*i+4].try_into().unwrap()));
                if rc < 0 { break }
                let stall = if entry.is_some() { BASE+w(0) } else { 0 };
                loop {
                    rc = unsafe { ge_run_buffers(&mut ge, stall, 2_000_000, Some(read), Some(write), &BUFFERS, Some(draw), user) };
                    if rc != 2 { break }
                }
                if entry.is_none() || rc != 1 { break }
                let (to, size, pitch, rows, from) = (w(1), w(2), w(3), w(4), w(5));
                if size == 0 && from == 0xffff_fe00 {
                    assert_eq!(unsafe { ge_address_translation(&mut ge, to) }, 0);
                    continue;
                }
                if rows > 1 && pitch != size {
                    assert_eq!(unsafe { ge_sync(&mut ge, 0x0400_0000 + to, (rows-1)*pitch+size, 0,
                        Some(read), Some(write), &BUFFERS, user) }, 0);
                }
                for row in 0..rows {
                    let at = 0x0400_0000 + to + row*pitch;
                    assert_eq!(unsafe { ge_sync(&mut ge, at, size, 1, Some(read), Some(write), &BUFFERS, user) }, 0);
                    let out = write(user, at, size);
                    assert!(!out.is_null());
                    let out = unsafe { slice::from_raw_parts_mut(out, size as usize) };
                    // One byte, all over.
                    if from >= 0xffff_ff00 { out.fill(from as u8); continue }
                    file.seek(SeekFrom::Start(blob+u64::from(from+row*pitch))).unwrap();
                    file.read_exact(out).unwrap();
                }
            }
            println!("DUMP {number} rc={rc} fault={:08x} stage={} draws={} reserved={} stored={} forgotten={} depths={} dropped={dropped:08x?}", ge.fault, ge.stage, r.draws, r.calls[0], r.calls[1], r.calls[2], r.calls[3]);
            file.seek(SeekFrom::Start(blob+u64::from(blobs))).unwrap();
            number += 1;
        }
    }

    /// The cache against one that is written as plainly as can be.
    #[test]
    fn the_texture_cache_gives_up_the_line_unused_for_longest() {
        let mut state = 5u32;
        let mut next = |n: u32| { state ^= state<<13; state ^= state>>17; state ^= state<<5; state%n };
        let mut cache = Box::new(TextureCache::new());
        // Each line's address and the bytes it holds, the one used last last.
        let mut plain: Vec<(u32,[Option<u8>;128])> = vec![];
        for round in 0..20000u32 {
            match next(40) {
                0 => { cache.flush(); plain.clear(); }
                1 | 2 => {
                    let (lo, len) = (next(0x6000), 1+next(0x800));
                    cache.invalidate_range(lo, lo+len);
                    plain.retain(|&(line,_)| line >= 0x0800_0000 || line&0x1f_ffff >= lo+len || (line&0x1f_ffff)+128 <= lo);
                }
                _ => {
                    let len = [16,32,32,64,200,1024,4096,8319,8321,12000][next(10) as usize];
                    let address = [0x0400_0000,0x0880_0000][next(2) as usize] + next(0x600)*16;
                    let bytes: Vec<u8> = (0..len).map(|i| (i*31+round) as u8).collect();
                    let mut out = vec![0;len as usize];
                    cache.read(address, &bytes, &mut out);
                    for (i, &byte) in bytes.iter().enumerate() {
                        let at = address+i as u32;
                        if i == 0 || at%128 == 0 {
                            let line = plain.iter().position(|l| l.0 == at&!127).map(|i| plain.remove(i)).unwrap_or_else(|| {
                                if plain.len() == 64 { plain.remove(0); }
                                (at&!127, [None;128])
                            });
                            plain.push(line);
                        }
                        let held = plain.last_mut().unwrap().1[(at%128) as usize].get_or_insert(byte);
                        assert_eq!(out[i], *held, "round {round}, byte {i} of {len} at {address:x}");
                    }
                }
            }
        }
    }

    #[test]
    fn texture_cache_keeps_read_blocks_until_texflush() {
        let mut cache=TextureCache::new();
        let first=[1u8;256]; let second=[2u8;256]; let mut out=[0u8;256];
        cache.read(0x0400_1000,&first,&mut out);
        assert_eq!(out,first);
        cache.read(0x0400_1000,&second,&mut out);
        assert_eq!(out,first);
        cache.flush();
        cache.read(0x0400_1000,&second,&mut out);
        assert_eq!(out,second);
        cache.read(0x0400_1080,&first,&mut out);
        assert_eq!(&out[..128],&second[128..]);
        assert_eq!(&out[128..],&first[128..]);
    }

    #[test]
    fn swizzled_narrow_pitch_texture_reads_full_extent() {
        let mut ge = GeState::new();
        // 512x256 swizzled CLUT8 with buffer_width=16 (data_size=4096).
        // Row 255, piece 31 reads offset 31*128 + 7*16 + 31*128 + 15 = 8063 (extent 8064).
        let addr = 0x0800_1000u32;
        ge.set_register(Command((0xa0 << 24) | (addr & 0x00ff_fff0)));
        ge.set_register(Command((0xa8 << 24) | ((addr >> 8) & 0x000f_0000) | 16));
        ge.set_register(Command((0xb8 << 24) | (8 << 8) | 9)); // 512x256
        ge.set_register(Command((0xc2 << 24) | 1)); // swizzled
        ge.set_register(Command((0xc3 << 24) | 5)); // CLUT8
        ge.set_register(Command((0xc5 << 24) | 0xff03)); // CLUT 32-bit, mask 0xff
        let desc = texture::describe_current_texture(&ge);
        let size = texture::data_size(&desc).unwrap();
        assert_eq!(size, 4096);
        assert_eq!(source_extent(&desc, size), 8064);

        let mut ram = vec![0u8; 0x4000];
        ram[0x1000 + 8063] = 7;
        extern "C" fn read_ram(p: *mut c_void, at: u32, n: u32) -> *const u8 {
            let ram = unsafe { &*p.cast::<Vec<u8>>() };
            let off = (at - 0x0800_0000) as usize;
            ram.get(off..off + n as usize).map_or(core::ptr::null(), |b| b.as_ptr())
        }
        let mut textures = Textures::new();
        textures.palette[0] = 0xff00_00ff;
        textures.palette[7] = 0xff12_3456;
        let mut vram = Vram::new();
        let host = Host { read: read_ram, write: None, draw: None, buffers: None, user: (&mut ram as *mut Vec<u8>).cast(), guest: (&mut ram as *mut Vec<u8>).cast() };
        let (w, h, levels, ptr) = textures.decode(&ge, &mut vram, &host, true).expect("decode");
        assert_eq!((w, h, levels), (512, 256, 1));
        let last = unsafe { ptr.cast::<u32>().add(255 * 512 + 511).read() };
        assert_eq!(last, 0xff12_3456);
    }

    #[test]
    fn depth_range_keeps_original_triangle_geometry_and_sets_bounds() {
        struct Capture { rig: Rig, rasters: Vec<(u32, [[f32;4];33], Vec<Vertex>)> }
        extern "C" fn read_cap(p: *mut c_void, addr: u32, n: u32) -> *const u8 {
            read(unsafe { &mut (*p.cast::<Capture>()).rig as *mut Rig }.cast(), addr, n)
        }
        extern "C" fn draw_cap(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let cap = unsafe { &mut *p.cast::<Capture>() };
            let r = unsafe { &*r };
            cap.rasters.push((r.shader, r.pixel, unsafe { slice::from_raw_parts(v, n as usize).to_vec() }));
            0
        }
        let run_case = |through: bool, minz: u32, maxz: u32, z0: f32, z1: f32, z2: f32| {
            let mut cap = Capture { rig: Rig::new(), rasters: Vec::new() };
            let mut ge = Ge::new();
            let tex = BASE + 2048;
            cap.rig.words(2048, &[0xffff_ffff; 16]);
            let mut cmds = vec![
                0x1008_0000, 0x0100_0400, 0x1600_0000 | (271<<10) | 479,
                0x9d00_0200, 0xd200_0003, 0xe900_00ff, 0xd500_0000 | (271<<10) | 479,
                0x1e00_0001, 0xa000_0000 | (tex & 0x00ff_fff0), 0xa800_0000 | ((tex >> 8) & 0x000f_0000) | 4,
                0xb800_0202, 0xc300_0003, 0xc700_0101, 0xc900_0103, 0xcb00_0000,
                0xd600_0000 | minz, 0xd700_0000 | maxz,
            ];
            let f24 = |v: f32| v.to_bits() >> 8;
            if through {
                cmds.push(0x1280_0183);
                cmds.push(0x0403_0003);
                cmds.push(0x0f00_0000);
                cmds.push(0x0c00_0000);
                let mut vwords = Vec::new();
                for (u, vv, x, y, z) in [(0.0f32, 0.0f32, 0.0f32, 0.0f32, z0), (4.0, 0.0, 64.0, 0.0, z1), (0.0, 4.0, 0.0, 64.0, z2)] {
                    vwords.extend([u.to_bits(), vv.to_bits(), x.to_bits(), y.to_bits(), z.to_bits()]);
                }
                cap.rig.words(1024, &vwords);
            } else {
                cmds.push(0x1c00_0000); // depth clip off
                cmds.push(0x3a00_0000);
                for &m in &[1.0f32,0.,0., 0.,1.,0., 0.,0.,1., 0.,0.,0.] { cmds.push(0x3b00_0000 | f24(m)); }
                cmds.push(0x3c00_0000);
                for &m in &[1.0f32,0.,0., 0.,1.,0., 0.,0.,1., 0.,0.,0.] { cmds.push(0x3d00_0000 | f24(m)); }
                cmds.push(0x3e00_0000);
                for &m in &[1.0f32,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.] { cmds.push(0x3f00_0000 | f24(m)); }
                cmds.push(0x4200_0000 | f24(128.0));
                cmds.push(0x4300_0000 | f24(128.0));
                cmds.push(0x4400_0000 | f24(65280.0));
                cmds.push(0x4500_0000 | f24(128.0));
                cmds.push(0x4600_0000 | f24(128.0));
                cmds.push(0x4700_0000 | f24(0.0));
                cmds.push(0x4c00_0000); cmds.push(0x4d00_0000);
                cmds.push(0x1200_0183);
                cmds.push(0x0403_0003);
                cmds.push(0x0f00_0000);
                cmds.push(0x0c00_0000);
                let mut vwords = Vec::new();
                for (u, vv, x, y, z) in [(0.0f32, 0.0f32, 0.0f32, 0.0f32, z0), (1.0, 0.0, 1.0, 0.0, z1), (0.0, 1.0, 0.0, 1.0, z2)] {
                    vwords.extend([u.to_bits(), vv.to_bits(), x.to_bits(), y.to_bits(), z.to_bits()]);
                }
                cap.rig.words(1024, &vwords);
            }
            cap.rig.words(0, &cmds);
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            let user = (&mut cap as *mut Capture).cast();
            assert_eq!(unsafe { ge_run(&mut ge, 0, 100, Some(read_cap), Some(draw_cap), user) }, 0);
            cap.rasters
        };

        // Crossing MAXZ keeps original 3 uncut vertices and sets shader depth range bounds.
        let hit = run_case(false, 4096, 49151, 0.25, 0.875, 0.25);
        assert_eq!(hit.len(), 1);
        let (shader, pixel, verts) = &hit[0];
        assert_eq!(verts.len(), 3);
        assert_eq!(*shader, 3);
        assert_eq!(pixel[5][3], 4096.0);
        assert_eq!(pixel[6][3], (65535 - 49151) as f32);
        assert!(pixel[25][1] != 0.0 || pixel[26][1] != 0.0);
        assert_eq!((verts[0].x, verts[1].x, verts[2].x), (128.0, 256.0, 128.0));
        assert_eq!(verts[1].z, (0.875f32 * 65280.0) as u32 as f32 / DEPTHS);

        // Wholly outside [minz, maxz] and inverted range emit nothing.
        assert!(run_case(false, 0, 8192, 0.5, 0.6, 0.5).is_empty());
        assert!(run_case(false, 40000, 10000, 0.25, 0.75, 0.25).is_empty());

        // Through mode ignores depth range.
        let thr = run_case(true, 1000, 2000, 5000.0, 6000.0, 5000.0);
        assert_eq!(thr.len(), 1);
        assert_eq!(thr[0].1[5][3], 0.0);
        assert_eq!(thr[0].1[6][3], 0.0);
    }

    #[test]
    fn mirrored_vram_sprite_self_overlap_redecodes_after_writing() {
        struct MirrorRig {
            ram: Vec<u8>,
            vram: Vec<u8>,
            draws: Vec<(f32, f32, u32)>, // (y0, y1, texel at (22, 274) or 0)
            target: Surface,
            fb_pixels: Vec<u32>,
        }
        extern "C" fn read_m(p: *mut c_void, addr: u32, n: u32) -> *const u8 {
            let m = unsafe { &*p.cast::<MirrorRig>() };
            let (mem, base) = if addr & 0x3f80_0000 == 0x0400_0000 { (&m.vram, addr & (vram::VRAM - 1)) }
                else if (BASE..BASE + m.ram.len() as u32).contains(&addr) { (&m.ram, addr - BASE) }
                else { return core::ptr::null() };
            mem.get(base as usize..base as usize + n as usize).map_or(core::ptr::null(), |s| s.as_ptr())
        }
        extern "C" fn write_m(p: *mut c_void, addr: u32, n: u32) -> *mut u8 {
            let m = unsafe { &mut *p.cast::<MirrorRig>() };
            if addr & 0x3f80_0000 != 0x0400_0000 { return core::ptr::null_mut() }
            let base = (addr & (vram::VRAM - 1)) as usize;
            m.vram.get_mut(base..base + n as usize).map_or(core::ptr::null_mut(), |s| s.as_mut_ptr())
        }
        extern "C" fn reserve_m(p: *mut c_void, s: *const Surface) -> i32 {
            let m = unsafe { &mut *p.cast::<MirrorRig>() };
            m.target = unsafe { *s };
            m.fb_pixels = vec![0; (m.target.stride * m.target.height) as usize];
            0
        }
        extern "C" fn store_m(p: *mut c_void, _s: *const Surface, row: u32, rows: u32, out: *mut *const u32, pitch: *mut u32) -> i32 {
            let m = unsafe { &*p.cast::<MirrorRig>() };
            let stride = m.target.stride;
            let start = (row * stride) as usize;
            let _ = rows;
            unsafe { *out = m.fb_pixels.as_ptr().add(start); *pitch = stride; }
            0
        }
        extern "C" fn forget_m(_p: *mut c_void, _s: *const Surface) {}
        extern "C" fn draw_m(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let m = unsafe { &mut *p.cast::<MirrorRig>() };
            let (vs, r) = (unsafe { slice::from_raw_parts(v, n as usize) }, unsafe { &*r });
            let (mut y0, mut y1) = (f32::MAX, f32::MIN);
            for vx in vs { y0 = y0.min(vx.y); y1 = y1.max(vx.y); }
            let texel = if r.primitive != 0 && !r.texture.is_null() && r.texture_width == 512 && r.texture_height == 512 {
                unsafe { r.texture.cast::<u32>().add(274 * 512 + 22).read() }
            } else { 0 };
            if r.primitive != 0 { m.draws.push((y0, y1, texel)); }
            // Simulate writing 0x07e0 (RGB565 green -> 0xff00_ff00) into target rows covered by this draw.
            for y in (y0 as u32)..(y1 as u32).min(m.target.height) {
                for x in 0..40u32 { m.fb_pixels[(y * m.target.stride + x) as usize] = 0xff00_ff00; }
            }
            0
        }
        let run = |v1_px: i16, y1_px: i16| {
            let mut m = MirrorRig {
                ram: vec![0; 4096],
                vram: vec![0; vram::VRAM as usize],
                draws: Vec::new(),
                target: Surface::NONE,
                fb_pixels: Vec::new(),
            };
            // Put green (0x07e0) in rows 0..271 of 0x04110000; leave 0x04154000+ zero.
            for i in 0..(0x44000 / 2) {
                m.vram[0x110000 + i * 2] = 0xe0;
                m.vram[0x110000 + i * 2 + 1] = 0x07;
            }
            let verts: [i16; 10] = [0, 0, 0, 0, 0, 120, v1_px, 40, y1_px, 0];
            for (k, &w) in verts.iter().enumerate() {
                m.ram[1024 + k * 2..1024 + k * 2 + 2].copy_from_slice(&w.to_le_bytes());
            }
            let cmds: &[u32] = &[
                0x1008_0000, 0x0100_0400,
                0x9c15_4000, 0x9d00_0100, 0xd200_0000, // fb=0x04154000, stride=256, RGB565
                0x1600_0000 | ((y1_px as u32 - 1) << 10) | 39,
                0xd500_0000 | ((y1_px as u32 - 1) << 10) | 39,
                0xa071_0000, 0xa804_0200, 0xb800_0909, // tex=0x04710000, w=512, 512x512
                0xc300_0000, 0xc600_0000, 0xc700_0101, 0xc900_0103, 0xcb00_0000, 0x1e00_0001,
                0x1280_0102, 0x0406_0002,
                0x0f00_0000, 0x0c00_0000,
            ];
            for (k, &w) in cmds.iter().enumerate() {
                m.ram[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            let mut ge = Ge::new();
            let buffers = Buffers { reserve: reserve_m, store: store_m, forget: forget_m, depth: None, texture: None, aside: None, forget_depth: None, recasts: 0, mesh_held: None, mesh_keep: None };
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            let user = (&mut m as *mut MirrorRig).cast();
            assert_eq!(unsafe { ge_run_buffers(&mut ge, 0, 100, Some(read_m), Some(write_m), &buffers, Some(draw_m), user) }, 0);
            m.draws
        };
        // Overlapping mirrored sprite (v up to 276, y up to 92) splits into [0,91) and [91,92),
        // and row 91 re-decodes after [0,91) writes so texel (22,274) sees green (0xff00_ff00).
        let split = run(276, 92);
        assert_eq!(split.len(), 2);
        assert_eq!((split[0].0, split[0].1, split[0].2), (0.0, 91.0, 0xff00_0000));
        assert_eq!((split[1].0, split[1].1, split[1].2), (91.0, 92.0, 0xff00_ff00));
        // Non-overlapping mirrored sprite (v up to 270, y up to 90) stays one draw.
        let single = run(270, 90);
        assert_eq!(single.len(), 1);
    }

    #[test]
    fn self_sampled_cached_sprite_splits_on_8_row_bands() {
        struct Cap {
            ram: Vec<u8>,
            vram: Vec<u8>,
            bands: Vec<(f32, f32, u32)>,
        }
        extern "C" fn read_c(p: *mut c_void, addr: u32, n: u32) -> *const u8 {
            let c = unsafe { &*p.cast::<Cap>() };
            let (mem, base) = if addr & 0x3f80_0000 == 0x0400_0000 { (&c.vram, addr & (vram::VRAM - 1)) }
                else if (BASE..BASE + c.ram.len() as u32).contains(&addr) { (&c.ram, addr - BASE) }
                else { return core::ptr::null() };
            mem.get(base as usize..base as usize + n as usize).map_or(core::ptr::null(), |s| s.as_ptr())
        }
        extern "C" fn reserve_c(_p: *mut c_void, _s: *const Surface) -> i32 { 0 }
        extern "C" fn store_c(_p: *mut c_void, _s: *const Surface, _r: u32, _n: u32, _out: *mut *const u32, _pitch: *mut u32) -> i32 { 0 }
        extern "C" fn forget_c(_p: *mut c_void, _s: *const Surface) {}
        extern "C" fn draw_c(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let c = unsafe { &mut *p.cast::<Cap>() };
            let (vs, r) = (unsafe { slice::from_raw_parts(v, n as usize) }, unsafe { &*r });
            if r.primitive == 0 || r.texture_flush == 0 { return 0 }
            let (mut y0, mut y1) = (f32::MAX, f32::MIN);
            for vx in vs { y0 = y0.min(vx.y); y1 = y1.max(vx.y); }
            c.bands.push((y0, y1, r.texture_flush));
            0
        }
        let run = |v0: i16, y0: i16, v1: i16, y1: i16| {
            let mut c = Cap { ram: vec![0; 4096], vram: vec![0; vram::VRAM as usize], bands: Vec::new() };
            // First fill the 64x64 surface untextured so vram tracks it as live.
            let fill: [u32; 6] = [0xff42_4242, 0x0000_0000, 0, 0xff42_4242, 0x0040_0040, 0];
            for (k, &w) in fill.iter().enumerate() {
                c.ram[1056 + k * 4..1056 + k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            let verts: [i16; 10] = [0, v0, 0, y0, 0, 64, v1, 64, y1, 0];
            for (k, &w) in verts.iter().enumerate() {
                c.ram[1024 + k * 2..1024 + k * 2 + 2].copy_from_slice(&w.to_le_bytes());
            }
            let cmds: &[u32] = &[
                0x1008_0000,
                0x9c16_0000, 0x9d00_0040, 0xd200_0001, // fb=0x04160000, stride=64, ABGR5551 (8 KiB)
                0x1600_0000 | (63 << 10) | 63, 0xd500_0000 | (63 << 10) | 63,
                0x0100_0420, 0x1280_011c, 0x0406_0002, // untextured fill -> surface held
                0x0100_0400,
                0xa016_0000, 0xa804_0040, 0xb800_0606, // tex=0x04160000, 64x64 ABGR5551
                0xc300_0001, 0xc600_0000, 0xc700_0101, 0xc900_0103, 0xcb00_0000, 0x1e00_0001,
                0x1280_0102, 0x0406_0002,
                0x0f00_0000, 0x0c00_0000,
            ];
            for (k, &w) in cmds.iter().enumerate() {
                c.ram[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            let mut ge = Ge::new();
            let buffers = Buffers { reserve: reserve_c, store: store_c, forget: forget_c, depth: None, texture: None, aside: None, forget_depth: None, recasts: 0, mesh_held: None, mesh_keep: None };
            assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
            let user = (&mut c as *mut Cap).cast();
            assert_eq!(unsafe { ge_run_buffers(&mut ge, 0, 100, Some(read_c), None, &buffers, Some(draw_c), user) }, 0);
            c.bands
        };
        // Shifting downward (+1y) crosses 8-row cache bands at y=9, 17, 25, 33.
        let down = run(0, 1, 33, 34);
        let got: Vec<(f32, f32)> = down.iter().map(|&(a, b, _)| (a, b)).collect();
        assert_eq!(got, vec![(1.0, 9.0), (9.0, 17.0), (17.0, 25.0), (25.0, 33.0), (33.0, 34.0)]);
        assert!(down.iter().all(|&(_, _, f)| f != 0));
        // Shifting upward (-1y) never writes ahead of reading, so it stays one draw.
        let up = run(1, 0, 34, 33);
        assert_eq!(up.len(), 1);
    }

    #[test]
    fn combined_transform_preserves_ge_product_order() {
        let world = [1., 0., 0., 0., 1., 0., 0., 0., 1., 65536., 0., 0.];
        let mut view = world;
        view[9] = -65536.;
        let mut projection = affine(&world);
        projection[12] = 1.;
        let apart = [gesimd::Matrix::of(&affine(&view)), gesimd::Matrix::of(&projection)];
        let (combined, world_view) = transform_matrices(&world, &view, &projection, &apart);
        assert_eq!(world_view[12], 0.);
        assert_eq!(combined[12], 1.);
        assert_ne!(combine_affine_fast(&world, &combine_affine_fast(&view, &projection))[12], combined[12]);
    }

    #[test]
    fn fast_math_helpers_are_bit_exact() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        fn next_u32(seed: &mut u64) -> u32 {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed as u32
        }
        fn rand_f24(seed: &mut u64) -> f32 {
            let r = next_u32(seed);
            if r & 63 == 0 { return if r & 64 != 0 { -0.0 } else { 0.0 }; }
            let sign = r & 0x8000_0000;
            let exp = ((r >> 23) & 0x7f) + 64;
            let mant = r & 0x007f_ff00;
            f32::from_bits(sign | (exp << 23) | mant)
        }

        // 1. subpixel_i32 vs line::subpixel on edge cases + 100k random values.
        let edges = [
            0.0f32, -0.0, 0.0625, -0.0625, 0.5, -0.5, 479.9999, -479.9999,
            1_048_576.0, -1_048_576.0, 1_048_577.0, -1_048_577.0, 1e30, -1e30,
            f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(1),
            f32::from_bits(0x8000_0001), f32::MIN_POSITIVE, -f32::MIN_POSITIVE,
        ];
        for &x in &edges {
            assert_eq!(i64::from(subpixel_i32(x)), line::subpixel(x), "edge subpixel {x:?}");
        }
        for _ in 0..100_000 {
            let x = f32::from_bits(next_u32(&mut seed));
            assert_eq!(i64::from(subpixel_i32(x)), line::subpixel(x), "rand subpixel {x:?}");
        }

        // 2. recip_fast vs ge_math::recip on normal float24s (including wide exp).
        for _ in 0..100_000 {
            let w = rand_f24(&mut seed);
            if w == 0.0 || ((w.to_bits() >> 23) & 0xff) >= 253 { continue; }
            assert_eq!(recip_fast(w).to_bits(), ge_math::recip(w).to_bits(), "recip {w:?}");
        }

        // 3. product_to_f24_fast vs ge_math::product_to_f24.
        for &a in &[0.0f32, -0.0, 1.0, -1.0, f32::MIN_POSITIVE, f32::MAX, f32::INFINITY, f32::NAN] {
            for &b in &[0.0f32, -0.0, 2.5, -0.3333, f32::MIN_POSITIVE, f32::MAX, f32::INFINITY, f32::NAN] {
                assert_eq!(
                    product_to_f24_fast(a, b).to_bits(),
                    ge_math::product_to_f24(f64::from(a) * f64::from(b)).to_bits(),
                    "product edge {a:?} * {b:?}"
                );
            }
        }
        for _ in 0..100_000 {
            let (a, b) = (rand_f24(&mut seed), rand_f24(&mut seed));
            assert_eq!(
                product_to_f24_fast(a, b).to_bits(),
                ge_math::product_to_f24(f64::from(a) * f64::from(b)).to_bits(),
                "product rand {a:?} * {b:?}"
            );
        }

        // 4. combine_affine_fast vs ge_math::combine & clip_component_fast vs ge_math::clip_component.
        for _ in 0..2_000 {
            let a: [f32; 12] = core::array::from_fn(|_| rand_f24(&mut seed));
            let b: [f32; 16] = core::array::from_fn(|_| rand_f24(&mut seed));
            let mut aff = [0.0f32; 16];
            for c in 0..3 { for k in 0..4 { aff[k * 4 + c] = a[k * 3 + c]; } }
            aff[15] = 1.0;
            let got_m = combine_affine_fast(&a, &b);
            let want_m = ge_math::combine(&aff, &b);
            for i in 0..16 {
                assert_eq!(got_m[i].to_bits(), want_m[i].to_bits(), "combine[{i}]");
            }
            for _ in 0..50 {
                let v = [f32::from_bits(next_u32(&mut seed) & 0xbf7f_ffff), rand_f24(&mut seed), rand_f24(&mut seed)];
                for c in 0..4 {
                    let want = ge_math::clip_component(v, &got_m, c);
                    assert_eq!(clip_component_fast(v, &got_m, c).to_bits(), want.to_bits(), "clip_c[{c}]");
                }
            }
        }

        // 5. fixed_plane_f32_fast vs fixed_plane_with(..., false) & depth_plane_with_mode.
        for through in [false, true] {
            for _ in 0..5_000 {
                let mkv = |x: f32, y: f32, z: f32| Vertex { x, y, z, rgba: 0, u: 0.0, v: 0.0, w: 1.0, fog: 1.0, q: 1.0, specular: 0 };
                let tri = [
                    mkv((next_u32(&mut seed) % 480) as f32 + (next_u32(&mut seed) % 16) as f32 / 16.0,
                        (next_u32(&mut seed) % 272) as f32 + (next_u32(&mut seed) % 16) as f32 / 16.0,
                        (next_u32(&mut seed) % 65536) as f32 / DEPTHS),
                    mkv((next_u32(&mut seed) % 480) as f32 + (next_u32(&mut seed) % 16) as f32 / 16.0,
                        (next_u32(&mut seed) % 272) as f32 + (next_u32(&mut seed) % 16) as f32 / 16.0,
                        (next_u32(&mut seed) % 65536) as f32 / DEPTHS),
                    mkv((next_u32(&mut seed) % 480) as f32 + (next_u32(&mut seed) % 16) as f32 / 16.0,
                        (next_u32(&mut seed) % 272) as f32 + (next_u32(&mut seed) % 16) as f32 / 16.0,
                        (next_u32(&mut seed) % 65536) as f32 / DEPTHS),
                ];
                let setup = TriSetup::of(&tri);
                assert_eq!(depth_plane_with_mode(&setup, &tri, true), depth_plane_with_mode(&setup, &tri, false));
                let vals = [rand_f24(&mut seed), rand_f24(&mut seed), rand_f24(&mut seed)];
                let vals_f64 = [f64::from(vals[0]), f64::from(vals[1]), f64::from(vals[2])];
                let post = if through { 1.0 / 64.0 } else { 1.0 };
                let fast = fixed_plane_f32_fast(&setup, &vals, post, through, true);
                let slow = fixed_plane_with(&setup, &vals_f64, f64::from(post), through, false);
                assert_eq!(fast.is_some(), slow.is_some());
                if let (Some((pf, gf)), Some((ps, gs))) = (fast, slow) {
                    assert_eq!(pf[0].map(f32::to_bits), ps[0].map(f32::to_bits));
                    assert_eq!(pf[1].map(f32::to_bits), ps[1].map(f32::to_bits));
                    assert_eq!(gf.to_bits(), gs.to_bits());
                }
            }
        }
    }

    #[test]
    fn fast_vertex_decoders_match_reference() {
        struct SliceMem<'a>(&'a [u8]);
        impl PspMemory for SliceMem<'_> {
            fn read_u8(&mut self, addr: u32) -> Option<u8> { self.0.get((addr - 0x0800_4000) as usize).copied() }
            fn read_u16(&mut self, addr: u32) -> Option<u16> {
                let o = (addr - 0x0800_4000) as usize;
                Some(u16::from_le_bytes(self.0.get(o..o + 2)?.try_into().ok()?))
            }
            fn read_u32(&mut self, addr: u32) -> Option<u32> {
                let o = (addr - 0x0800_4000) as usize;
                Some(u32::from_le_bytes(self.0.get(o..o + 4)?.try_into().ok()?))
            }
            fn read_words(&mut self, addr: u32, out: &mut [u32]) -> Option<()> {
                let o = (addr - 0x0800_4000) as usize;
                let s = self.0.get(o..o + out.len() * 4)?;
                for (i, w) in out.iter_mut().enumerate() {
                    *w = u32::from_le_bytes(s[i * 4..i * 4 + 4].try_into().unwrap());
                }
                Some(())
            }
        }
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (seed >> 32) as u32 };
        let fmts = [
            0x0000_019fu32, // TEX_32F | COL_8888 | POS_32F (24B)
            0x0000_01ffu32, // TEX_32F | COL_8888 | NOR_32F | POS_32F (36B)
            0x0000_019cu32, // COL_8888 | POS_32F (16B)
            0x0000_0183u32, // TEX_32F | POS_32F (20B)
            0x0000_0111u32, // TEX_8 | COL_5650 | POS_16
            0x0000_015au32, // TEX_16 | COL_4444 | NOR_8 | POS_16
            0x0000_0135u32, // TEX_8 | COL_5551 | NOR_16 | POS_8
            0x0080_019fu32, // through-mode TEX_32F | COL_8888 | POS_32F
            0x0080_0112u32, // through-mode TEX_16 | COL_5650 | POS_16
        ];
        for raw_fmt in fmts {
            let mut ge = GeState::new();
            ge.set_register(Command((u32::from(op::VERTEX_TYPE) << 24) | raw_fmt));
            let f = ge.vertex_format();
            let layout = ge.vertex_layout();
            let stride = layout.size as usize;
            let mut bytes = vec![0u8; stride + 8];
            for b in &mut bytes[..stride] { *b = next() as u8; }
            let got = fetch_from_bytes(f, &layout, &bytes[..stride], f.position_scale(), f.texcoord_scale(), f.is_through()).expect("decode");
            ge.vertex_address = 0x0800_4000;
            let mut mem = SliceMem(&bytes);
            let want = fetch(&ge, &mut mem, f, 0, &[1.0; 8], 0, false).expect("ref fetch");
            assert_eq!(got.color, want.color, "fmt={raw_fmt:#x} color");
            for k in 0..3 {
                assert_eq!(got.position[k].to_bits(), want.position[k].to_bits(), "fmt={raw_fmt:#x} pos[{k}]");
            }
            for k in 0..2 {
                assert_eq!(got.texcoord[k].to_bits(), want.texcoord[k].to_bits(), "fmt={raw_fmt:#x} uv[{k}]");
            }
            match (got.normal, want.normal) {
                (Some(a), Some(b)) => for k in 0..3 { assert_eq!(a[k].to_bits(), b[k].to_bits(), "fmt={raw_fmt:#x} nor[{k}]"); },
                (None, None) => {}
                _ => panic!("fmt={raw_fmt:#x} normal presence mismatch"),
            }
        }
    }

    #[test]
    fn strip_fan_and_indexed_vertex_reuse_match_expanded_triangles() {
        let mut rig = Rig { ram: vec![0; 0x8000], ..Rig::new() };
        let verts: [[f32; 6]; 4] = [
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        ];
        let mut vwords = Vec::new();
        let colors = [0xffff_0000u32, 0xff00_ff00, 0xff00_00ff, 0xffff_ff00];
        for (i, v) in verts.iter().enumerate() {
            vwords.push(v[4].to_bits());
            vwords.push(v[5].to_bits());
            vwords.push(colors[i]);
            vwords.push((v[0] * 100.0 + 10.0).to_bits());
            vwords.push((v[1] * 100.0 + 10.0).to_bits());
            vwords.push(100.0f32.to_bits());
        }
        rig.words(0x4000, &vwords);
        let run_case = |rig: &mut Rig, prim: u32, count: u32, vtype: u32, idx_addr: Option<u32>| -> Vec<[u32; 6]> {
            let mut list = vec![
                0x9c00_0000, 0x9d00_0000 | 512, 0xd200_0003,
                0x1600_0000 | (271 << 10) | 479,
                0xd400_0000, 0xd500_0000 | (271 << 10) | 479,
                0x1200_0000 | vtype,
                0x0100_4000,
                0x1000_0000,
            ];
            if let Some(ia) = idx_addr {
                list.push(0x0200_0000 | ia);
            }
            list.push(0x0400_0000 | (prim << 16) | count);
            list.push(0x0f00_0000);
            list.push(0x0c00_0000);
            rig.words(0x1000, &list);
            let mut drawn: Vec<[u32; 6]> = Vec::new();
            struct Ctx<'a> { rig: &'a Rig, drawn: &'a mut Vec<[u32; 6]> }
            extern "C" fn rd2(u: *mut c_void, a: u32, n: u32) -> *const u8 {
                let c = unsafe { &*(u as *const Ctx) };
                let off = (a & 0x00ff_ffff) as usize;
                if off + n as usize <= c.rig.ram.len() { unsafe { c.rig.ram.as_ptr().add(off) } } else { core::ptr::null() }
            }
            extern "C" fn dr2(u: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, _: *const Raster) -> i32 {
                let c = unsafe { &mut *(u as *mut Ctx) };
                for tri in unsafe { core::slice::from_raw_parts(v, n as usize) }.chunks_exact(3) {
                    c.drawn.push([
                        tri[0].x.to_bits(), tri[0].y.to_bits(), tri[0].rgba,
                        tri[1].x.to_bits(), tri[2].x.to_bits(), tri[2].rgba,
                    ]);
                }
                0
            }
            let mut ge = Ge::new();
            assert_eq!(unsafe { ge_start(&mut ge, 0x0800_1000) }, 0);
            let mut ctx = Ctx { rig, drawn: &mut drawn };
            let rc = unsafe { ge_run(&mut ge, 0, 1000, Some(rd2), Some(dr2), (&mut ctx as *mut Ctx).cast()) };
            assert_eq!(rc, 0);
            drawn
        };
        let strip_idx_u16: [u16; 4] = [0, 1, 2, 3];
        let tri_idx_u16: [u16; 6] = [0, 1, 2, 2, 1, 3];
        let fan_tri_idx_u16: [u16; 6] = [0, 1, 2, 0, 2, 3];
        rig.ram[0x6000..0x6008].copy_from_slice(unsafe { slice::from_raw_parts(strip_idx_u16.as_ptr().cast(), 8) });
        rig.ram[0x6100..0x610c].copy_from_slice(unsafe { slice::from_raw_parts(tri_idx_u16.as_ptr().cast(), 12) });
        rig.ram[0x6200..0x620c].copy_from_slice(unsafe { slice::from_raw_parts(fan_tri_idx_u16.as_ptr().cast(), 12) });
        let vtype_base = 0x0080_019fu32;
        let strip_non_idx = run_case(&mut rig, 4, 4, vtype_base, None);
        let strip_idx = run_case(&mut rig, 4, 4, vtype_base | (2 << 11), Some(0x6000));
        let tri_idx = run_case(&mut rig, 3, 6, vtype_base | (2 << 11), Some(0x6100));
        assert_eq!(strip_non_idx, tri_idx);
        assert_eq!(strip_idx, tri_idx);
        let fan_non_idx = run_case(&mut rig, 5, 4, vtype_base, None);
        let fan_idx = run_case(&mut rig, 5, 4, vtype_base | (2 << 11), Some(0x6000));
        let fan_ref = run_case(&mut rig, 3, 6, vtype_base | (2 << 11), Some(0x6200));
        assert_eq!(fan_non_idx, fan_ref);
        assert_eq!(fan_idx, fan_ref);
    }

    #[test]
    fn unsure_part_splits_gpu_cpu_gpu_and_culls() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Call { mesh: bool, tris: u32 }
        struct Ctx { rig: Rig, calls: Vec<Call> }
        extern "C" fn rd2(u: *mut c_void, a: u32, n: u32) -> *const u8 {
            let c = unsafe { &*(u as *const Ctx) };
            let off = (a & 0x00ff_ffff) as usize;
            if a >> 24 == 8 && off + n as usize <= c.rig.ram.len() { unsafe { c.rig.ram.as_ptr().add(off) } } else { core::ptr::null() }
        }
        extern "C" fn dr2(u: *mut c_void, _v: *const Vertex, n: u32, ix: *const u16, ix_n: u32, r: *const Raster) -> i32 {
            let c = unsafe { &mut *(u as *mut Ctx) };
            let r = unsafe { &*r };
            let tris = (if ix.is_null() { n } else { ix_n }) / 3;
            c.calls.push(Call { mesh: !r.mesh.is_null(), tris });
            0
        }
        let run = |clip: u32, prim: u32, verts: &[[f32; 6]]| -> Vec<Call> {
            let mut ctx = Ctx { rig: Rig::new(), calls: Vec::new() };
            ctx.rig.ram.resize(0x8000, 0);
            let mut ge = Ge::new();
            unsafe { ge_quick(&mut ge, 3); }
            let f24 = |v: f32| v.to_bits() >> 8;
            let tex = 0x5000u32;
            ctx.rig.ram[tex as usize..tex as usize + 64].fill(0xff);
            let vaddr = 0x4000u32;
            for (i, v) in verts.iter().enumerate() {
                let off = vaddr as usize + i * 24;
                let bytes: [u8; 24] = unsafe { core::mem::transmute(*v) };
                ctx.rig.ram[off..off + 24].copy_from_slice(&bytes);
            }
            let mut list: Vec<u32> = vec![
                0x9c00_0000, 0x9d08_0000 | 512, 0xd200_0003,
                0xd400_0000, 0xd500_0000 | (271 << 10) | 479,
                0x1500_0000, 0x1600_0000 | (271 << 10) | 479,
                0x1c00_0000 | clip,
                0x5000_0001,
                0x1e00_0001, 0xa000_0000 | tex, 0xa800_0000 | ((BASE >> 8) & 0xf_0000) | 4,
                0xb800_0202, 0xc300_0003, 0xc700_0101, 0xc900_0103, 0xcb00_0000,
                0x4200_0000 | f24(240.0), 0x4300_0000 | f24(-136.0), 0x4400_0000 | f24(-32767.5),
                0x4500_0000 | f24(2048.0), 0x4600_0000 | f24(2048.0), 0x4700_0000 | f24(32767.5),
                0x4c00_0000 | (1808 * 16), 0x4d00_0000 | (1912 * 16),
                0xd600_0000, 0xd700_ffff,
                0x3a00_0000, // world = identity
            ];
            for &v in &[1.0f32,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0, 0.0,0.0,0.0] { list.push(0x3b00_0000 | f24(v)); }
            list.push(0x3c00_0000); // view = identity
            for &v in &[1.0f32,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0, 0.0,0.0,0.0] { list.push(0x3d00_0000 | f24(v)); }
            list.push(0x3e00_0000); // proj: w = -z, z_clip = -z - 2
            for &v in &[1.0f32,0.0,0.0,0.0, 0.0,1.0,0.0,0.0, 0.0,0.0,-1.0,-1.0, 0.0,0.0,-2.0,0.0] { list.push(0x3f00_0000 | f24(v)); }
            list.push(0x1200_0000 | 0x0000_019f); // transformed TEX_32F | COL_8888 | POS_32F (24B)
            list.push(0x1000_0000 | ((BASE >> 8) & 0xf_0000));
            list.push(0x0100_0000 | vaddr);
            list.push(0x0400_0000 | (prim << 16) | verts.len() as u32);
            list.push(0x0f00_0000);
            list.push(0x0c00_0000);
            ctx.rig.words(0x1000, &list);
            assert_eq!(unsafe { ge_start(&mut ge, BASE + 0x1000) }, 0);
            let rc = unsafe { ge_run(&mut ge, 0, 10000, Some(rd2), Some(dr2), (&mut ctx as *mut Ctx).cast()) };
            assert_eq!(rc, 0);
            ctx.calls
        };
        let v = |x: f32, y: f32, z: f32| [0.5f32, 0.5, f32::from_bits(0xffff_ffff), x, y, z];
        // Triangle list (12 verts = 4 tris): safe, near-cut, safe, frustum-culled (x > w).
        let list_verts = [
            v(-1.0, -1.0, -10.0), v(1.0, -1.0, -10.0), v(0.0, 1.0, -10.0),   // safe -> GPU
            v(-0.2, -0.2, -10.0), v(0.2, -0.2, -10.0), v(0.0, 0.2, -1.0),    // near-cut -> CPU
            v(-2.0, -1.0, -10.0), v(0.0, -1.0, -10.0), v(-1.0, 1.0, -10.0),  // safe -> GPU
            v(50.0, 0.0, -10.0), v(60.0, 0.0, -10.0), v(55.0, 10.0, -10.0),  // frustum-culled
        ];
        let calls = run(1, 3, &list_verts);
        assert_eq!(calls, vec![Call { mesh: true, tris: 1 }, Call { mesh: false, tris: 1 }, Call { mesh: true, tris: 1 }]);

        // Strip with clip=0 and last vertex behind camera (w = -5): tri 0 safe -> GPU, tri 1 culled by W_NONPOS.
        let strip_verts = [v(-1.0, -1.0, -10.0), v(1.0, -1.0, -10.0), v(0.0, 1.0, -10.0), v(0.0, 0.0, 5.0)];
        let calls_nc = run(0, 4, &strip_verts);
        assert_eq!(calls_nc, vec![Call { mesh: true, tris: 1 }]);
    }
}

#[cfg(test)]
mod plane_tests {
    use super::*;
    fn at(parts:&[[f32;4];2],px:f32,py:f32)->f32 {
        (parts[0][0]+parts[0][1]*px+parts[0][2]*py
            +((parts[1][0]+parts[1][1]*px+parts[1][2]*py)*(1.0/16384.0)).floor())*parts[0][3]
    }
    #[test]
    fn a_through_mode_triangle_plane_follows_its_corners() {
        let v=|x:f32,y:f32,u:f32,vv:f32| Vertex{x,y,z:0.0,rgba:0,u,v:vv,w:1.0,fog:1.0,q:1.0,specular:0};
        let tri=[v(0.0,0.0,0.0,0.0),v(480.0,0.0,480.0,0.0),v(0.0,272.0,0.0,272.0)];
        let (parts,_)=tri_uv_planes(&tri,512,512,true).expect("planes");
        for (px,py) in [(0.0,0.0),(10.0,0.0),(100.0,50.0),(479.0,0.0)] {
            let s=at(&[parts[0],parts[1]],px,py);
            let t=at(&[parts[2],parts[3]],px,py);
            let q=at(&[parts[4],parts[5]],px,py);
            println!("{px},{py}: s={s} t={t} q={q} want u={} v={}",(px+0.5)/512.0,(py+0.5)/512.0);
        }
        println!("{parts:?}");
    }
}
