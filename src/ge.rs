// SPDX-License-Identifier: GPL-3.0-or-later
#![cfg_attr(target_os = "vita", no_std)]

use core::{ffi::c_void, slice};
use nativeres_core::{command::{op, Command}, display_list::{walk, CommandVisitor, DisplayList, WalkResult},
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
pub struct Vertex { x: f32, y: f32, z: f32, rgba: u32, u: f32, v: f32 }

#[repr(C)]
pub struct Raster {
    clear: u32, depth_test: u32, depth_func: u32, depth_write: u32, color_write: u32, blend: u32,
    texture_width: u32, texture_height: u32, texture_wrap: u32, texture: *const u8,
}

type Read = extern "C" fn(*mut c_void, u32, u32) -> *const u8;
type Write = extern "C" fn(*mut c_void, u32, u32) -> *mut u8;
type Draw = extern "C" fn(*mut c_void, *const Vertex, u32, *const Raster) -> i32;

pub struct Ge { state: GeState, list: DisplayList, active: bool, fault: u32 }

#[no_mangle]
pub extern "C" fn ge_create() -> *mut Ge {
    unsafe {
        let p = malloc(core::mem::size_of::<Ge>()).cast::<Ge>();
        if !p.is_null() { p.write(Ge::new()); }
        p
    }
}
impl Ge {
    const fn new() -> Self {
        Self { state: GeState::new(), list: DisplayList::EMPTY, active: false, fault: 0 }
    }
}
#[no_mangle]
pub unsafe extern "C" fn ge_destroy(ge: *mut Ge) { free(ge.cast()); }

#[no_mangle]
pub unsafe extern "C" fn ge_reset(ge: *mut Ge) { if !ge.is_null() { ge.write(Ge::new()); } }

#[no_mangle]
pub unsafe extern "C" fn ge_start(ge: *mut Ge, pc: u32) -> i32 {
    let Some(ge) = ge.as_mut() else { return -1 };
    if ge.active || physical(pc) == 0 || pc & 3 != 0 { return -1; }
    ge.list = DisplayList::new(0, pc, 0);
    ge.active = true;
    ge.fault = 0;
    0
}

struct Memory<'a> { read: Read, user: *mut c_void, stopped: &'a core::cell::Cell<bool> }
impl Memory<'_> {
    fn bytes(&self, address: u32, len: usize) -> Option<&[u8]> {
        let address = physical(address);
        if address as usize + len > 0x1000_0000 { return None; }
        let p = (self.read)(self.user, address, len as u32);
        if p.is_null() { None } else { Some(unsafe { slice::from_raw_parts(p, len) }) }
    }
}
impl PspMemory for Memory<'_> {
    fn read_u32(&mut self, address: u32) -> Option<u32> {
        if address & 3 != 0 { return None; }
        Some(u32::from_le_bytes(self.bytes(address, 4)?.try_into().ok()?))
    }
    fn read_words(&mut self, address: u32, out: &mut [u32]) -> Option<()> {
        let bytes = self.bytes(address, out.len().checked_mul(4)?)?;
        for (v, src) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *v = u32::from_le_bytes(src.try_into().ok()?);
        }
        Some(())
    }
    fn walk_should_stop(&mut self) -> bool { self.stopped.get() }
}

struct Visitor<'a> { draw: Draw, read: Read, write: Option<Write>, user: *mut c_void, stopped: &'a core::cell::Cell<bool>, fault: u32, error: i32 }

// Unsupported opcodes are faults even if their payload is zero. The only
// exception is known enable bits, for which disabling the feature is valid.
fn check(c: Command) -> bool {
    let d = c.data();
    match c.opcode() {
        op::NOP | 0xff | op::BASE | op::OFFSET_ADDRESS | op::ORIGIN | op::VERTEX_ADDRESS |
        op::INDEX_ADDRESS | op::JUMP | op::CALL | op::RET | op::END | op::FINISH | op::PRIM => true,
        op::VERTEX_TYPE => d & !0x80_19ff == 0 && d & 0x180 != 0 &&
            !matches!((d >> 2) & 7, 1..=3),
        0x15 => d == 0,
        0x16 => d == (271 << 10 | 479),
        0xd4 | 0xd5 => d & !0xfffff == 0 && (d & 1023) < 480 && (d >> 10) < 272,
        0xd6 => d == 0,
        0xd7 => d == 65535,
        0x17..=0x1d | 0x1f..=0x20 | 0x22 | 0x24..=0x28 => d == 0,
        0x1e | 0x21 | 0x23 | 0xe7 => d <= 1,
        0x50 => d <= 1,
        0x3a | 0x3c | 0x40 => d < 12,
        0x3e => d < 16,
        0x3b | 0x3d | 0x3f | 0x41..=0x47 => nativeres_core::ge_state::float24(d).is_finite(),
        0x4c | 0x4d => d <= 0xffff,
        0x55 => true,
        0x58 => d <= 255,
        0x9c | 0x9e => d == 0,
        0x9d | 0x9f => d == 512,
        0xd2 => d == 3,
        0xd3 => matches!(d, 0 | 0x101 | 0x401 | 0x501),
        0xde => d <= 7,
        0xdf => d == 0x32,
        0xe8 => matches!(d, 0 | 0xffffff),
        0xe9 => d <= 255,
        0xa0 => d & 15 == 0,
        0xa8 => d & !0xff07ff == 0,
        0xb8 => d & !0x0f0f == 0,
        0xc0 | 0xc2 | 0xc6 | 0xc8 => d == 0,
        0xc3 => d == 3,
        0xc7 => d & !0x101 == 0,
        0xc9 => matches!(d, 3 | 0x103),
        0xcb | 0xcc => true,
        0xb2 | 0xb4 => d & 15 == 0,
        0xb3 | 0xb5 => d & !0xff07f8 == 0,
        0xeb | 0xec | 0xee => d <= 0xfffff,
        op::TRANSFER_START => d <= 1,
        _ => false,
    }
}

impl CommandVisitor for Visitor<'_> {
    fn visit<M: PspMemory>(&mut self, c: Command, ge: &GeState, mem: &mut M) {
        if self.error != 0 { return; }
        self.error = if !check(c) { -2 } else if c.opcode() == op::PRIM {
            self.primitive(c.data(), ge, mem).unwrap_or_else(|e| e)
        } else if c.opcode() == op::TRANSFER_START {
            // The upstream walker discards its own copy: this memory's
            // begin_write and redirect_write deliberately return false.
            self.transfer(c.data(), ge).err().unwrap_or(0)
        } else { 0 };
        if self.error != 0 { self.fault = c.0; self.stopped.set(true); }
    }
}

impl Visitor<'_> {
    fn transfer(&self, mode: u32, ge: &GeState) -> Result<(), i32> {
        let bpp = 2 << mode;
        let size = ge.register(0xee);
        let cols = (size & 1023) + 1;
        let rows = (size >> 10) + 1;
        let width = cols * bpp;
        let side = |base, stride, pos| {
            let stride_reg = ge.register(stride);
            let stride = stride_reg & 0x7f8;
            let base = ge.register(base) | (stride_reg & 0xff0000) << 8;
            let pos = ge.register(pos);
            let (x, y) = (pos & 1023, pos >> 10);
            if stride > 1024 || x + cols > stride || !(0x0800_0000..0x0c00_0000).contains(&base) { return Err(-2); }
            let start = base + (x + y*stride)*bpp;
            let pitch = stride*bpp;
            let len = (rows - 1)*pitch + width;
            if start + len > 0x0c00_0000 { return Err(-3); }
            Ok((start, pitch, len))
        };
        let (src, spitch, slen) = side(0xb2, 0xb3, 0xeb)?;
        let (dst, dpitch, dlen) = side(0xb4, 0xb5, 0xec)?;
        if src < dst+dlen && dst < src+slen { return Err(-2); }
        let write = self.write.ok_or(-2)?;
        if (self.read)(self.user, src, slen).is_null() || write(self.user, dst, dlen).is_null() { return Err(-3); }
        let mut scratch = [0u8; 4096];
        let scratch = &mut scratch[..width as usize];
        for row in 0..rows {
            let s = (self.read)(self.user, src+row*spitch, width);
            if s.is_null() { return Err(-3); }
            unsafe { core::ptr::copy_nonoverlapping(s, scratch.as_mut_ptr(), scratch.len()); }
            let d = write(self.user, dst+row*dpitch, width);
            if d.is_null() { return Err(-3); }
            unsafe { core::ptr::copy_nonoverlapping(scratch.as_ptr(), d, scratch.len()); }
        }
        Ok(())
    }

    fn primitive(&self, data: u32, ge: &GeState, mem: &mut impl PspMemory) -> Result<i32, i32> {
        let count = data & 65535;
        if count == 0 { return Ok(0); }
        let prim = data >> 16;
        let (step, per) = match prim { 3 => (3, 3), 6 => (2, 6), _ => return Err(-2) };
        let f = ge.vertex_format();
        if !check(Command((u32::from(op::VERTEX_TYPE) << 24) | f.0)) || ge.framebuffer_pixel_format() != 3 ||
            ge.framebuffer_stride() != 512 || ge.register(0xe9) != 255 || ge.register(0x16) != (271 << 10 | 479) {
            return Err(-2);
        }
        let (left, top, right, bottom) = ge.scissor();
        if prim != 6 && (left, top, right, bottom) != (0, 0, 479, 271) { return Err(-2); }
        let clear = ge.is_clear_mode();
        let textured = !clear && ge.is_texture_enabled();
        let blend = !clear && ge.is_blend_enabled();
        if blend && (ge.register(0xdf) != 0x32 || textured) { return Err(-2); }
        let transform = if f.is_through() { None } else {
            if prim != 3 || clear || textured { return Err(-2); }
            Some(nativeres_core::transform::Transform::new(ge, f))
        };
        let (tw, th, texture_address) = if textured {
            let size = ge.register(0xb8);
            let w = 1 << (size & 15);
            let h = 1 << (size >> 8);
            let addr = ge.texture_address();
            if prim != 6 || !f.has_texcoords() || !(8..=128).contains(&w) || h > 128 ||
                ge.register(0xa8) & 0x7ff != w || ge.texture_format() != 3 ||
                !matches!(ge.register(0xc9), 3 | 0x103) || !(0x0800_0000..0x0c00_0000).contains(&addr) ||
                addr + w*h*4 > 0x0c00_0000 || (left, top, right, bottom) != (0, 0, 479, 271) {
                return Err(-2);
            }
            (w, h, addr)
        } else { (0, 0, 0) };
        let mut raster = Raster { clear: clear as u32, depth_test: (!clear && ge.register(0x23) != 0) as u32,
            depth_func: ge.register(0xde), depth_write: if clear { ge.clear_writes_depth() } else {
                ge.register(0x23) != 0 && ge.register(0xe7) == 0
            } as u32, color_write: (if clear { ge.clear_writes_color() } else { ge.register(0xe8) == 0 }) as u32,
            blend: blend as u32,
            texture_width: tw, texture_height: th, texture_wrap: ge.register(0xc7), texture: core::ptr::null() };
        let mut submit = |v: &[Vertex]| -> Result<(), i32> {
            if textured {
                raster.texture = (self.read)(self.user, texture_address, tw*th*4);
                if raster.texture.is_null() { return Err(-3); }
            }
            let code = (self.draw)(self.user, v.as_ptr(), v.len() as u32, &raster);
            if code == 0 { Ok(()) } else { Err(if code < 0 { code } else { -5 }) }
        };
        let layout = ge.vertex_layout();
        let get = |mem: &mut _, i: u32| -> Result<Vertex, i32> {
            let idx = match f.index_format() {
                IndexFormat::None => i,
                IndexFormat::U8 => u32::from(PspMemory::read_u8(mem, ge.index_address + i).ok_or(-3)?),
                IndexFormat::U16 => u32::from(PspMemory::read_u16(mem, ge.index_address + 2*i).ok_or(-3)?),
                _ => return Err(-2),
            };
            let address = idx.checked_mul(layout.size).and_then(|n| ge.vertex_address.checked_add(n)).ok_or(-3)?;
            let mut v = f.read(mem, address, layout).ok_or(-3)?;
            if let Some(t) = &transform {
                let color = v.color.unwrap_or(ge.material_color());
                v = t.apply(&v, color).filter(|v| t.in_screen_range(v)).ok_or(-2)?;
                if v.x < 0.0 || v.y < 0.0 || v.x > 480.0 || v.y > 272.0 { return Err(-2); }
            }
            if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() || v.z < 0.0 || v.z > 65535.0 {
                return Err(-2);
            }
            if textured && (!v.u.is_finite() || !v.v.is_finite()) { return Err(-2); }
            Ok(Vertex { x: v.x, y: v.y, z: (v.z as u32) as f32 / 65535.0,
                        rgba: v.color.unwrap_or(ge.material_color()),
                        u: if textured { v.u/tw as f32 } else { 0.0 }, v: if textured { v.v/th as f32 } else { 0.0 } })
        };
        let mut batch = [Vertex::default(); 192];
        let mut n = 0;
        for i in 0..count / step {
            let a = get(mem, i*step)?;
            let b = get(mem, i*step+1)?;
            if prim == 6 {
                let x0 = a.x.min(b.x).max(f32::from(left));
                let x1 = a.x.max(b.x).min(f32::from(right) + 1.0);
                let y0 = a.y.min(b.y).max(f32::from(top));
                let y1 = a.y.max(b.y).min(f32::from(bottom) + 1.0);
                if x0 >= x1 || y0 >= y1 { continue; }
                if textured && (x0 != a.x || y0 != a.y || x1 != b.x || y1 != b.y) { return Err(-2); }
                let tl = Vertex { x: x0, y: y0, u: a.u, v: a.v, ..b };
                let tr = Vertex { x: x1, y: y0, v: a.v, ..b };
                let bl = Vertex { x: x0, y: y1, u: a.u, ..b };
                let br = Vertex { x: x1, y: y1, ..b };
                batch[n..n+6].copy_from_slice(&[tl, tr, bl, tr, br, bl]);
            } else {
                let c = get(mem, i*step+2)?;
                let flat = ge.register(0x50) == 0 || clear;
                batch[n..n+3].copy_from_slice(&[Vertex { rgba: if flat { c.rgba } else { a.rgba }, ..a },
                    Vertex { rgba: if flat { c.rgba } else { b.rgba }, ..b }, c]);
            }
            n += per;
            if n == batch.len() {
                submit(&batch[..n])?;
                n = 0;
            }
        }
        if n != 0 {
            submit(&batch[..n])?;
        }
        Ok(0)
    }
}

#[no_mangle]
pub unsafe extern "C" fn ge_run(ge: *mut Ge, stall: u32, budget: u32, read: Option<Read>, draw: Option<Draw>, user: *mut c_void) -> i32 {
    ge_run_memory(ge, stall, budget, read, None, draw, user)
}

#[no_mangle]
pub unsafe extern "C" fn ge_run_memory(ge: *mut Ge, stall: u32, budget: u32, read: Option<Read>, write: Option<Write>, draw: Option<Draw>, user: *mut c_void) -> i32 {
    let (Some(ge), Some(read), Some(draw)) = (ge.as_mut(), read, draw) else { return -1 };
    if !ge.active || budget == 0 || stall & 3 != 0 { return -1; }
    let stopped = core::cell::Cell::new(false);
    let mut memory = Memory { read, user, stopped: &stopped };
    let mut visitor = Visitor { draw, read, write, user, stopped: &stopped, fault: 0, error: 0 };
    ge.list.set_stall(stall);
    let result = walk(&mut ge.list, &mut ge.state, &mut memory, &mut visitor, budget, &mut 0);
    if visitor.error != 0 { ge.active = false; ge.fault = visitor.fault; return visitor.error; }
    match result {
        WalkResult::Finished => { ge.active = false; 0 },
        WalkResult::Stalled => 1,
        WalkResult::TooManyCommands => 2,
        WalkResult::BadAddress(a) => { ge.active = false; ge.fault = a; -3 },
        _ => { ge.active = false; -4 },
    }
}

#[no_mangle]
pub unsafe extern "C" fn ge_fault(ge: *const Ge) -> u32 { ge.as_ref().map_or(0, |ge| ge.fault) }

#[cfg(test)]
mod tests {
    use super::*;
    const BASE: u32 = 0x0800_0000;
    struct Rig { ram: [u8; 8192], draws: Vec<Vertex> }
    impl Rig {
        fn new() -> Self { Self { ram: [0; 8192], draws: Vec::new() } }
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
        let Some(start) = addr.checked_sub(BASE).map(|a| a as usize) else { return core::ptr::null_mut() };
        r.ram.get_mut(start..start + n as usize).map_or(core::ptr::null_mut(), |s| s.as_mut_ptr())
    }
    extern "C" fn draw(p: *mut c_void, v: *const Vertex, n: u32, _: *const Raster) -> i32 {
        unsafe { (&mut *p.cast::<Rig>()).draws.extend_from_slice(slice::from_raw_parts(v, n as usize)); }
        0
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
        assert!(r.draws.iter().all(|v| v.rgba == 0xff00_ff00 && v.z == 31.0/65535.0));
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

    #[test]
    fn unsupported_zero_opcode_has_fault_and_prevents_later_transfer() {
        let mut r = Rig::new();
        let mut ge = Ge::new();
        r.words(0, &[0xc400_0000, 0xb200_0400, 0xb308_0008, 0xb400_0600, 0xb508_0008,
            0xea00_0001, 0x0f00_0000, 0x0c00_0000]);
        r.ram[1024] = 123;
        assert_eq!(unsafe { ge_start(&mut ge, BASE) }, 0);
        assert_eq!(r.run(&mut ge, 0, 100), -2);
        assert_eq!(unsafe { ge_fault(&ge) }, 0xc400_0000);
        assert_eq!(r.ram[1536], 0);
    }
}
