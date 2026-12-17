// SPDX-License-Identifier: GPL-3.0-or-later
#![cfg_attr(target_os = "vita", no_std)]

use core::{ffi::c_void, slice};
use nativeres_core::{texture,patch,line,near_cut,ge_math,transform::ClipVertex,vertex::VertexBytes};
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
pub struct Vertex { x: f32, y: f32, z: f32, rgba: u32, u: f32, v: f32, w: f32, fog: f32 }

#[repr(C)]
pub struct Raster {
    clear: u32, depth_test: u32, depth_func: u32, depth_write: u32, color_write: u32, blend: u32,
    texture_width: u32, texture_height: u32, texture_wrap: u32, texture: *const u8,
    stencil: [[f32;4];2], write: [f32;4], frame_read: u32, equation: u32,
    filter: u32, texture_func: u32, fog_color: u32, shader: u32,
    alpha: [f32;4], fixed_a: u32, fixed_b: u32,
    planes: [[f32;4];4], pixel: [[f32;4];18],
}

type Read = extern "C" fn(*mut c_void, u32, u32) -> *const u8;
type Write = extern "C" fn(*mut c_void, u32, u32) -> *mut u8;
type Draw = extern "C" fn(*mut c_void, *const Vertex, u32, *const Raster) -> i32;

struct Textures {
    palette: [u32; 512],
    pixels: *mut u32,
    capacity: usize,
}
impl Textures {
    const fn new() -> Self { Self { palette: [0;512], pixels: core::ptr::null_mut(), capacity: 0 } }

    fn load(&mut self, ge: &GeState, d: u32, mem: &mut impl PspMemory) -> i32 {
        let blocks = if d & 127 == 64 { 64 } else { d & 63 };
        if blocks == 0 { return 0; }
        if mem.read_words(ge.clut_address(), &mut self.palette[..blocks as usize * 8]).is_none() { -3 } else { 0 }
    }

    fn decode(&mut self, ge: &GeState, read: Read, user: *mut c_void) -> Result<(u32,u32,*const u8),i32> {
        let mut desc = texture::describe_current_texture(ge);
        let filter = ge.register(0xc6);
        let max = ge.register(0xc2) >> 16 & 7;
        let mut palette_offset=0;
        if filter&4!=0 && max!=0 {
            let lod=ge.register(0xc8);
            if lod&3!=1 || filter&2!=0 { return Err(-2); }
            let level=(((lod>>16) as i8 as i32+8)>>4).clamp(0,max as i32) as u8;
            let size=ge.register(0xb8+level);
            palette_offset=if level!=0 && texture::is_palette_format(desc.format) && ge.register(0xc2)&0x100!=0 {
                let entries=if desc.format==4 {16*level as usize} else {256*(level as usize&1)};
                if desc.clut_format&3==3 {entries} else {entries/2}
            } else {0};
            let width=ge.register(0xa8+level);
            desc.address=(ge.register(0xa0+level)&0xfffff0)|(width&0xf0000)<<8;
            desc.buffer_width=width&0x7ff;
            desc.width=1<<(size&15);
            desc.height=1<<(size>>8);
        }
        let (w,h) = (desc.width as u32,desc.height as u32);
        if desc.buffer_width < w || w < 8 { return Err(-12); }
        let len = texture::data_size(&desc).ok_or(-2)?;
        let address = desc.address;
        let end = match address {
            0x08000000..=0x0bffffff => 0x0c000000,
            0x04000000..=0x041fffff => 0x04200000,
            _ => return Err(-2),
        };
        if len > end-address { return Err(-3); }
        let src = read(user,address,len);
        if src.is_null() { return Err(-3); }
        if desc.format == 3 && desc.swizzled == 0 && desc.buffer_width == w { return Ok((w,h,src)); }
        let count = (w*h) as usize;
        if count > self.capacity {
            let p = unsafe { malloc(count*4).cast::<u32>() };
            if p.is_null() { return Err(-6); }
            unsafe { free(self.pixels.cast()); p.write_bytes(0,count); }
            self.pixels = p;
            self.capacity = count;
        }
        // The source is valid until the next guest callback; finish conversion here.
        let data = unsafe { slice::from_raw_parts(src,len as usize) };
        let out = unsafe { slice::from_raw_parts_mut(self.pixels,count) };
        texture::decode_texture(data,&desc,&self.palette[palette_offset..],out,w as usize).map_err(|_| -2)?;
        Ok((w,h,self.pixels.cast()))
    }
}
impl Drop for Textures {
    fn drop(&mut self) { unsafe { free(self.pixels.cast()); } }
}
pub struct Ge { state: GeState, list: DisplayList, active: bool, fault: u32, stage: u32, textures: Textures }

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
        Self { state: GeState::new(), list: DisplayList::EMPTY, active: false, fault: 0, stage: 0, textures: Textures::new() }
    }
}
#[no_mangle]
pub unsafe extern "C" fn ge_destroy(ge: *mut Ge) {
    if !ge.is_null() { ge.drop_in_place(); free(ge.cast()); }
}

#[no_mangle]
pub unsafe extern "C" fn ge_reset(ge: *mut Ge) {
    if let Some(g) = ge.as_mut() {
        g.state = GeState::new(); g.list = DisplayList::EMPTY; g.active = false; g.fault = 0; g.stage = 0;
        g.textures.palette.fill(0);
    }
}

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

struct Visitor<'a> { draw: Draw, read: Read, write: Option<Write>, user: *mut c_void, stopped: &'a core::cell::Cell<bool>, fault: u32, error: i32, stage: core::cell::Cell<u32>, textures: &'a mut Textures }

// Unsupported opcodes are faults even if their payload is zero. The only
// exception is known enable bits, for which disabling the feature is valid.
fn check(c: Command) -> bool {
    let d = c.data();
    match c.opcode() {
        op::NOP | 0xff | op::BASE | op::OFFSET_ADDRESS | op::ORIGIN | op::VERTEX_ADDRESS |
        op::INDEX_ADDRESS | op::JUMP | op::CALL | op::RET | op::END | op::FINISH | op::PRIM => true,
        op::VERTEX_TYPE => d & !0x9d_dfff == 0 && d & 0x180 != 0 &&
            !matches!((d >> 2) & 7, 1..=3),
        op::BEZIER | op::SPLINE => true,
        0x36 => d & !0x7f7f == 0,
        0x37 => d<=2,
        0x38 | 0x51 | 0x17..=0x1b => d <= 1,
        0x2a => d < 96,
        0x2c..=0x33 => nativeres_core::ge_state::float24(d).is_finite(),
        0x2b | 0x5b | 0x63..=0x8e => nativeres_core::ge_state::float24(d).is_finite(),
        0x53 => d <= 7,
        0x54 | 0x56 | 0x57 | 0x5c | 0x8f..=0x9a => true,
        0x5d => d <= 255,
        0x5e => d == 0,
        0x5f..=0x62 => d & !0x303 == 0 && d>>8 <= 2 && d&3 <= 2,
        0x15 => d == 0,
        0x16 => d == (271 << 10 | 479),
        0xd4 | 0xd5 => d & !0xfffff == 0 && (d & 1023) < 480 && (d >> 10) < 272,
        0xd6 | 0xd7 => d <= 65535,
        0x1c => d<=1,
        0x25 => d<=1,
        0x20 | 0x28 => d<=1,
        0x26 => d == 0,
        0xe6 => d <= 15,
        0x1f => d<=1,
        0xcd..=0xcf => true,
        0x1d | 0x9b | 0x22 | 0x27 => d <= 1,
        0xd8 => d<=3,
        0xd9 | 0xda => true,
        0xdb => d&0xf8==0,
        0x1e | 0x21 | 0x23 | 0x24 | 0xe7 => d <= 1,
        0x50 => d <= 1,
        0x3a | 0x3c | 0x40 => d < 12,
        0x3e => d < 16,
        0x3b | 0x3d | 0x3f | 0x41..=0x4b => nativeres_core::ge_state::float24(d).is_finite(),
        0x4c | 0x4d => d <= 0xffff,
        0x55 => true,
        0x58 => d <= 255,
        0x9c | 0x9e => d == 0,
        0x9d | 0x9f => d == 512,
        0xd2 => d == 3,
        0xd3 => d == 0 || d & !0x700 == 1,
        0xdc => d & 0xf8 == 0,
        0xdd => (0..3).all(|i| (d >> (8*i)) & 255 <= 5),
        0xde => d <= 7,
        0xdf => d & 15 <= 10 && (d>>4)&15 <= 10 && d>>8 <= 5,
        0xe0..=0xe5 => true,
        0xe8 => true,
        0xe9 => d <= 255,
        0xa0..=0xa7 | 0xb0 | 0xb1 | 0xc4 | 0xc5 => true,
        0xa8..=0xaf => d & !0xff07ff == 0,
        0xb8..=0xbf => d & !0x0f0f == 0 && d & 15 <= 9 && d >> 8 <= 9,
        0xc0 => d == 0,
        0xc2 => d & !0x70101 == 0,
        0xc3 => d <= 10,
        0xc6 => matches!(d&7,0|1|4|5),
        0xc8 => d & 0xffff <= 2,
        0xd0 => nativeres_core::ge_state::float24(d).is_finite(),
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

impl CommandVisitor for Visitor<'_> {
    fn visit<M: PspMemory>(&mut self, c: Command, ge: &GeState, mem: &mut M) {
        if self.error != 0 { return; }
        self.stage.set(0);
        self.error = if !check(c) { -2 } else if c.opcode() == op::PRIM {
            self.primitive(c.data(), ge, mem).unwrap_or_else(|e| e)
        } else if matches!(c.opcode(),op::BEZIER|op::SPLINE) {
            self.curve(c,ge,mem).err().unwrap_or(0)
        } else if c.opcode() == 0xc4 {
            self.textures.load(ge,c.data(),mem)
        } else if c.opcode() == op::TRANSFER_START {
            // The upstream walker discards its own copy: this memory's
            // begin_write and redirect_write deliberately return false.
            self.transfer(c.data(), ge).err().unwrap_or(0)
        } else { 0 };
        if self.error != 0 { self.fault = c.0; self.stopped.set(true); }
    }
}

impl Visitor<'_> {
    fn passes(ge:&GeState, rgba:u32)->bool {
        let compare = |a:u32,b:u32,op:u32| match op&7 {
            0=>false,1=>true,2=>a==b,3=>a!=b,4=>a<b,5=>a<=b,6=>a>b,_=>a>=b,
        };
        let alpha = ge.register(0xdb);
        let mask = alpha>>16;
        let rgb = ge.register(0xda);
        (ge.register(0x22)==0 || compare(rgba>>24 & mask,alpha>>8 & mask,alpha)) &&
            (ge.register(0x27)==0 || compare(rgba & rgb,ge.register(0xd9)&rgb,ge.register(0xd8)))
    }
    fn curve(&mut self, command: Command, ge: &GeState, mem: &mut impl PspMemory) -> Result<(),i32> {
        let surface = patch::Surface::of(command.opcode()==op::SPLINE,command.data(),ge.register(0x36)).ok_or(-2)?;
        let count = patch::Surface::point_count(command.data()) as usize;
        let f = ge.vertex_format();
        if count>patch::MAX_POINTS || f.is_through() || f.has_weights() || f.morph_count()!=1 || f.index_format()!=IndexFormat::None || ge.is_texture_enabled() { return Err(-2); }
        let sampled = patch::Sampled { normals:ge.register(0x17)!=0,colors:f.has_color(),texcoords:false,facing:ge.register(0x38)!=0 };
        let mut points = [patch::ControlPoint::ZERO;patch::MAX_POINTS];
        for (i,p) in points[..count].iter_mut().enumerate() {
            let addr = ge.vertex_address.checked_add(i as u32*ge.vertex_layout().size).ok_or(-3)?;
            let v = f.read(mem,addr,ge.vertex_layout()).ok_or(-3)?;
            p.position = [v.x,v.y,v.z].map(|a| a*f.position_scale());
            if !p.position.iter().all(|a| a.is_finite()) { return Err(-2); }
            p.color = v.color.unwrap_or(ge.material_color()).to_le_bytes();
        }
        let mut vertices = [0;patch::TILE_VERTICES*patch::MAX_VERTEX_WORDS];
        let mut indices = [0;patch::TILE_INDICES/2];
        let mut state = ge.clone();
        state.set_register(Command(0x12000000|patch::curve_format(sampled).0));
        state.vertex_address = patch::VERTEX_BASE;
        state.index_address = patch::INDEX_BASE;
        for tile in patch::tiles(&surface) {
            let (n,m) = patch::evaluate(&surface,&points[..count],sampled,&tile,&mut vertices,patch::halves(&mut indices));
            if n!=tile.vertex_count() || m!=tile.index_count() { return Err(-2); }
            let mut elements=m;
            if ge.register(0x37)==1 {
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
            if ge.register(0x37)==2 {
                state.set_register(Command(0x12000000|(patch::curve_format(sampled).0 & !0x1800)));
                self.primitive(n as u32,&state,&mut view)?;
            } else {
                let kind=if ge.register(0x37)==1 {1} else {3};
                self.primitive(kind<<16|elements as u32,&state,&mut view)?;
            }
        }
        Ok(())
    }
    fn transfer(&self, mode: u32, ge: &GeState) -> Result<(), i32> {
        let bpp = 2 << mode;
        let size = ge.register(0xee);
        let cols = (size & 1023) + 1;
        let rows = (size >> 10) + 1;
        let width = cols * bpp;
        let side = |base, stride, pos| {
            let stride_reg = ge.register(stride);
            let stride = match stride_reg & 0x7f8 { n if n <= 1024 => n, _ => 0 };
            let base = physical((ge.register(base) & !15) | (stride_reg & 0xff0000) << 8);
            let (base, end) = match base {
                0x0800_0000..=0x0bff_ffff => (base, 0x0c00_0000),
                0x0400_0000..=0x04ff_ffff if base & 0x200000 == 0 => (base & !0xc00000, 0x0420_0000),
                _ => return Err(-2),
            };
            let pos = ge.register(pos);
            let (x, y) = (pos & 1023, pos >> 10);
            let start = base + (x + y*stride)*bpp;
            let pitch = stride*bpp;
            let len = (rows - 1)*pitch + width;
            if start + len > end { return Err(-3); }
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

    fn primitive(&mut self, data: u32, ge: &GeState, mem: &mut impl PspMemory) -> Result<i32, i32> {
        let stage=&self.stage;
        stage.set(1);
        let count = data & 65535;
        if count == 0 { return Ok(0); }
        let prim = data >> 16;
        let (step, per) = match prim { 0|2 => (1,6), 1 => (2,6), 3 => (3, 3), 4|5 => (1,3), 6 => (2, 6), _ => return Err(-2) };
        let groups = if matches!(prim,4|5) { count.saturating_sub(2) } else { count/step };
        let f = ge.vertex_format();
        if !check(Command((u32::from(op::VERTEX_TYPE) << 24) | f.0)) || ge.framebuffer_pixel_format() != 3 ||
            ge.framebuffer_stride() != 512 || ge.register(0x16) != (271 << 10 | 479) {
            return Err(-21);
        }
        let (left, top, right, bottom) = ge.scissor();
        if (3..=5).contains(&prim) && (left, top, right, bottom) != (0, 0, 479, 271) { return Err(-2); }
        let clear = ge.is_clear_mode();
        let textured = !clear && ge.is_texture_enabled();
        let morph_count=f.morph_count();
        if morph_count>1 && (f.is_through() || f.has_weights() || textured || !matches!((f.0>>2)&7,0|7)) { return Err(-2); }
        let morph_weights: [f32;8]=core::array::from_fn(|i| nativeres_core::ge_state::float24(ge.register(0x2c+i as u8)));
        let blend = !clear && ge.is_blend_enabled();
        let alpha_test = !clear && ge.register(0x22)!=0;
        let tests = !clear && ((!textured && alpha_test) || ge.register(0x27)!=0);
        if (tests || prim<3) && textured { return Err(-22); }
        use nativeres_core::blend::{stencil,stencil_uniforms,Stencil};
        let stencil_ops=ge.register(0xdd);
        let alpha_mask=ge.register(0xe9);
        // The native-color shader can read and modify alpha on a passing
        // fragment. Reject reachable fail writes until those passes exist.
        let shader_stencil=if !clear && ge.register(0x24)!=0 && alpha_mask!=255 {
            let test=ge.register(0xdc);
            let function=test&7;
            let depth_can_fail=ge.register(0x23)!=0 && ge.register(0xde)!=1;
            if (function!=1 && stencil_ops&255!=0) || (depth_can_fail && stencil_ops>>8&255!=0) {
                return Err(-23);
            }
            let pass=stencil_ops>>16;
            (pass>=3 || pass!=0 && alpha_mask!=0).then_some((function,(test>>8) as u8,(test>>16) as u8,pass))
        } else {None};
        let state = if let Some((function,reference,mask,_))=shader_stencil {
            Some(nativeres_core::blend::StencilState::new((function!=1).then_some((function,reference&mask,mask)),None))
        } else { match stencil(ge) {
            Stencil::Approximated => return Err(-23),
            Stencil::Exact(s) => Some(nativeres_core::blend::StencilState::new(
                s.test().map(|(op,r,m)| (op,r&m,m)),s.write())), Stencil::Off => None,
        }};
        let mask = if clear && !ge.clear_writes_color() { 0xffffff } else { ge.register(0xe8) };
        let partial_clear=clear && ge.clear_writes_stencil() && alpha_mask!=0 && alpha_mask!=255;
        let write_alpha = ge.clear_writes_stencil() && clear || state.and_then(|s| s.write()).is_some() || shader_stencil.is_some();
        let read = blend || state.is_some() || write_alpha || !matches!(mask,0|0xffffff) || textured && alpha_test;
        let fog=!clear && !f.is_through() && ge.register(0x1f)!=0;
        let shader=fog || textured && (read || ge.register(0xc6)&1!=0 || ge.register(0xc9)&0x10007!=3 || !f.is_through());
        let blend_mode=ge.register(0xdf);
        let general_blend=blend && (blend_mode>>8==5 ||
            [(blend_mode&15,ge.register(0xe0)),(blend_mode>>4&15,ge.register(0xe1))].into_iter().any(|(factor,fixed)|
                (6..=9).contains(&factor) || factor==10 && !matches!(fixed,0|0xffffff)));
        let bit_mask=mask.to_le_bytes()[..3].iter().any(|&v| v!=0 && v!=255);
        let generic = ge.register(0x20)!=0 || ge.register(0x28)!=0 || shader_stencil.is_some() || partial_clear ||
            general_blend || bit_mask || textured && (fog || tests || blend || !matches!(ge.register(0xc9)&7,0|3)) || fog && (read || tests);
        let mut alpha=[-0.5,255.5,1.0,255.0];
        if textured && alpha_test {
            let reg=ge.register(0xdb);
            let mask=(reg>>16) as u8;
            let op=[0,1,2,3,6,7,4,5][(reg&7) as usize];
            let test=nativeres_core::blend::StencilState::new(Some((op,(reg>>8) as u8 & mask,mask)),None);
            alpha=stencil_uniforms(Some(test))[0];
        }
        let channel = |shift: u32| if (mask >> shift) & 255 == 0 { 1.0 } else { 0.0 };
        let transform = if f.is_through() { None } else {
            if clear { return Err(-2); }
            Some(nativeres_core::transform::Transform::new(ge, f))
        };
        let lighting = transform.as_ref().and_then(|t| t.vertex_lighting());
        let matrix=transform.as_ref().map(|_| {
            let m=&ge.matrices;
            let rows=|a:&[f32;12]| core::array::from_fn(|r| core::array::from_fn(|c|a[c*3+r]));
            let projection=core::array::from_fn(|r|core::array::from_fn(|c|m.projection[c*4+r]));
            let combined=ge_math::combined(&rows(&m.world),&rows(&m.view),&projection);
            let view_z=if fog {
                let identity=core::array::from_fn(|r| core::array::from_fn(|c| if r==c {1.0} else {0.0}));
                Some(ge_math::combined(&rows(&m.world),&rows(&m.view),&identity))
            } else {None};
            (combined,view_z)
        });
        let screen=|c:&ClipVertex| -> Result<Vertex,i32> {
            let component=|coord,axis:u8| ge_math::viewport(coord,c.w,
                nativeres_core::ge_state::float24(ge.register(0x42+axis)),
                nativeres_core::ge_state::float24(ge.register(0x45+axis))).ok_or(-2);
            let xy=|coord,axis| -> Result<f32,i32> {
                Ok((ge_math::floor(component(coord,axis)?*16.0)-ge.register(0x4c+axis) as f32)/16.0)
            };
            let z=component(c.z,2)?;
            Ok(Vertex {x:xy(c.x,0)?,y:xy(c.y,1)?,z:if ge.register(0x1c)==0 && !(0.0..65536.0).contains(&z) {-1.0} else {z.clamp(0.0,65535.0) as u32 as f32/65535.0},
                rgba:c.color,u:c.u,v:c.v,w:c.w,fog:c.fog})
        };
        let (tw, th) = if textured {
            let size = ge.register(0xb8);
            let w = 1 << (size & 15);
            let h = 1 << (size >> 8);
            if !f.has_texcoords() ||
                (left, top, right, bottom) != (0, 0, 479, 271) {
                return Err(-24);
            }
            (w, h)
        } else { (0, 0) };
        let mut raster = Raster { clear: clear as u32, depth_test: (!clear && ge.register(0x23) != 0) as u32,
            depth_func: ge.register(0xde), depth_write: if clear { ge.clear_writes_depth() } else {
                ge.register(0x23) != 0 && ge.register(0xe7) == 0
            } as u32, color_write: (if clear { ge.clear_writes_color() } else { ge.register(0xe8) == 0 }) as u32,
            blend: blend as u32,
            texture_width: tw, texture_height: th, texture_wrap: ge.register(0xc7), texture: core::ptr::null(),
            stencil: stencil_uniforms(state), write: [channel(0),channel(8),channel(16),if write_alpha {1.0} else {0.0}],
            frame_read: read as u32, equation: ge.register(0xdf),filter:ge.register(0xc6),
            texture_func:if textured {ge.register(0xc9)} else {0},fog_color:ge.register(0xcf),shader:if generic {3} else {shader as u32},
            alpha, fixed_a:ge.register(0xe0), fixed_b:ge.register(0xe1), planes:[[0.0;4];4], pixel:[[0.0;4];18] };
        if generic {
            let packed = |v:u32| [(v&255) as f32,((v>>8)&255) as f32,((v>>16)&255) as f32,0.0];
            raster.pixel[0] = [tw as f32,th as f32,if raster.filter&1!=0 {8.0} else {0.0},(raster.filter&1) as f32];
            raster.pixel[1] = [if textured {(ge.register(0xc9)&7) as f32} else {-1.0}, if ge.register(0xc9)&256!=0 {1.0} else {0.0}, if ge.register(0xc9)&65536!=0 {2.0} else {1.0},0.0];
            raster.pixel[2] = packed(ge.register(0xca));
            raster.pixel[3] = packed(ge.register(0xcf)); raster.pixel[3][3] = fog as u32 as f32;
            raster.pixel[4] = [(blend_mode&15) as f32,(blend_mode>>4&15) as f32,(blend_mode>>8) as f32,blend as u32 as f32];
            raster.pixel[5] = packed(ge.register(0xe0));
            raster.pixel[6] = packed(ge.register(0xe1));
            raster.pixel[7] = packed(mask);
            raster.pixel[7][3]=if write_alpha {0.0} else {255.0};
            if shader_stencil.is_some() || partial_clear { raster.pixel[7][3]=alpha_mask as f32; }
            for row in 0..4 {
                let v=ge.register(0xe2+row as u8);
                raster.pixel[8+row] = core::array::from_fn(|i| ((((v>>(4*i))&15) as i32 ^ 8)-8) as f32);
            }
            let logic=if !clear && ge.register(0x28)!=0 {ge.register(0xe6) as i32} else {-1};
            raster.pixel[12] = [(ge.register(0x20)!=0) as u32 as f32,0.5,logic as f32,
                if logic<0 {0.0} else {(logic as u8).reverse_bits() as f32/16.0}];
            raster.pixel[13] = alpha;
            raster.pixel[14] = raster.stencil[0];
            let stencil_write=state.and_then(|s| s.write());
            raster.pixel[15] = if clear && write_alpha {[-1.0,0.0,0.0,0.0]} else {
                match stencil_write { Some(0)=>[1.0,0.0,0.0,0.0],Some(v)=>[2.0,v as f32,0.0,0.0],None=>[0.0;4] }
            };
            if let Some((_,reference,_,op))=shader_stencil { raster.pixel[15]=[op as f32,reference as f32,0.0,0.0]; }
            raster.pixel[16] = packed(ge.register(0xd9)&ge.register(0xda));
            raster.pixel[16][3]=if !clear && ge.register(0x27)!=0 {ge.register(0xd8) as f32} else {1.0};
            raster.pixel[17] = packed(ge.register(0xda));
        }
        let mut submit = |v: &[Vertex]| -> Result<(), i32> {
            if textured {
                stage.set(4);
                (raster.texture_width,raster.texture_height,raster.texture) = self.textures.decode(ge,self.read,self.user)?;
            }
            if !generic && !textured && !read && prim>=3 && prim<=5 && (fog || ge.register(0x50)==1) {
                for tri in v.chunks_exact(3) {
                    if !fog && tri[0].rgba==tri[1].rgba && tri[0].rgba==tri[2].rgba {
                        raster.shader=0;
                    } else {
                        let Some(p)=color_planes([tri[0],tri[1],tri[2]],fog) else { continue };
                        raster.planes=p;
                        raster.shader=2;
                    }
                    let code=(self.draw)(self.user,tri.as_ptr(),3,&raster);
                    if code!=0 { return Err(if code<0 {code} else {-5}); }
                }
                return Ok(());
            }
            stage.set(5);
            let code = (self.draw)(self.user, v.as_ptr(), v.len() as u32, &raster);
            if code == 0 { Ok(()) } else { Err(if code < 0 { code } else { -5 }) }
        };
        let layout = ge.vertex_layout();
        stage.set(2);
        let get = |mem: &mut _, i: u32| -> Result<(Vertex,ClipVertex), i32> {
            let idx = match f.index_format() {
                IndexFormat::None => i,
                IndexFormat::U8 => u32::from(PspMemory::read_u8(mem, ge.index_address + i).ok_or(-3)?),
                IndexFormat::U16 => u32::from(PspMemory::read_u16(mem, ge.index_address + 2*i).ok_or(-3)?),
                _ => return Err(-2),
            };
            let address = idx.checked_mul(layout.size).and_then(|n| ge.vertex_address.checked_add(n)).ok_or(-3)?;
            let skew = address&3;
            let n = ((f.bytes_used(layout)+skew+3)/4) as usize;
            let mut words = [0;20];
            let raw = words.get_mut(..n).ok_or(-2)?;
            PspMemory::read_words(mem,address&!3,raw).ok_or(-3)?;
            let bytes = VertexBytes::new(raw,skew);
             let mut v = f.decode(&bytes,layout).ok_or(-3)?;
            let mut clip = ClipVertex::default();
            if let (Some(t),Some((matrix,view_z))) = (&transform,&matrix) {
                let mut raw=f.decode_3d(&bytes,layout).ok_or(-3)?;
                let mut normal=f.decode_normal(&bytes,layout);
                if morph_count>1 {
                    // PPSSPP VertexDecoderCommon position/color morph kernels:
                    // accumulate target attributes, then truncate/saturate color.
                    let mut pos=[0.0;3];
                    let mut norm=[0.0;3];
                    let mut color=[0.0;4];
                    for target in 0..morph_count {
                        let at=address.checked_add(target*(layout.size/morph_count)).ok_or(-3)?;
                        let skew=at&3;
                        let n=((f.bytes_used(layout)+skew+3)/4) as usize;
                        let mut words=[0;20];
                        let words=words.get_mut(..n).ok_or(-2)?;
                        PspMemory::read_words(mem,at&!3,words).ok_or(-3)?;
                        let bytes=VertexBytes::new(words,skew);
                        let vertex=f.decode_3d(&bytes,layout).ok_or(-3)?;
                        let weight=morph_weights[target as usize];
                        for i in 0..3 { pos[i]+=vertex.position[i]*weight; }
                        if let Some(n)=f.decode_normal(&bytes,layout) {
                            for i in 0..3 { norm[i]+=n[i]*weight; }
                        }
                        if let Some(c)=vertex.color {
                            for (acc,chan) in color.iter_mut().zip(c.to_le_bytes()) { *acc+=chan as f32*weight; }
                        }
                    }
                    if !pos.iter().chain(norm.iter()).chain(color.iter()).all(|v| v.is_finite()) { return Err(-2); }
                    raw.position=pos;
                    raw.color=raw.color.map(|_| u32::from_le_bytes(color.map(|c| c as u8)));
                    normal=normal.map(|_|norm);
                    [v.x,v.y,v.z]=pos;
                    v.color=raw.color;
                }
                let color = if let Some(light) = &lighting {
                    light.color(&raw,normal)
                } else { v.color.unwrap_or(ge.material_color()) };
                clip = t.to_clip(&v,color);
                let model=t.model_position(&raw);
                [clip.x,clip.y,clip.z,clip.w]=[0,1,2,3].map(|i| ge_math::clip_component(model,matrix,i));
                if let Some(view_z)=view_z {
                    let end=nativeres_core::ge_state::float24(ge.register(0xcd));
                    let slope=nativeres_core::ge_state::float24(ge.register(0xce));
                    let z=ge_math::clip_component(model,view_z,2);
                    let sum=ge_math::truncate24(ge_math::add(z,end));
                    clip.fog=nativeres_core::transform::ge_fog_factor(ge_math::product_to_f24(sum as f64*slope as f64));
                }
                if clip.w>0.0 { return Ok((screen(&clip)?,clip)); }
                return Ok((Vertex{rgba:color,..Vertex::default()},clip));
            }
            if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() || v.z < 0.0 || v.z > 65535.0 {
                return Err(-2);
            }
            if textured && (!v.u.is_finite() || !v.v.is_finite()) { return Err(-2); }
            Ok((Vertex { x: v.x, y: v.y, z: (v.z as u32) as f32 / 65535.0,
                        rgba: v.color.unwrap_or(ge.material_color()), w:1.0,fog:1.0,
                        u: if textured && f.is_through() { v.u/tw as f32 } else { v.u },
                        v: if textured && f.is_through() { v.v/th as f32 } else { v.v } },clip))
        };
        let mut batch = [Vertex::default(); 192];
        let mut n = 0;
        let z_range=|z:f32| {
            let depth=(z*65535.0+0.5) as u32;
            f.is_through() || (ge.register(0xd6)..=ge.register(0xd7)).contains(&depth)
        };
        let viewport = near_cut::Viewport {
            centre:[0x45,0x46].map(|op| nativeres_core::ge_state::float24(ge.register(op))),
            scale:[0x42,0x43].map(|op| nativeres_core::ge_state::float24(ge.register(op))),
        };
        if prim<3 {
            let sc=(left as i32,top as i32,right as i32,bottom as i32);
            let mut result=Ok(());
            let mut quad=|x:i32,y:i32,r:i32,b:i32,v:Vertex| {
                if result.is_err() || !z_range(v.z) || tests && !Self::passes(ge,v.rgba) { return; }
                let at=|x:i32,y:i32| Vertex{x:x as f32,y:y as f32,..v};
                batch[n..n+6].copy_from_slice(&[at(x,y),at(r,y),at(x,b),at(r,y),at(r,b),at(x,b)]);
                n+=6;
                if n==batch.len() { result=submit(&batch); n=0; }
            };
            let visible=|c:&ClipVertex| transform.is_none() || (c.w>0.0 && c.visible() && c.z<=c.w && viewport.in_range(c));
            for i in 0..if prim==2 { count-1 } else { groups } {
                let (a,ca)=get(mem,i*step)?;
                if !visible(&ca) || a.z<0.0 { continue; }
                let (x,y)=(line::subpixel(a.x),line::subpixel(a.y));
                if prim==0 {
                    let (px,py)=line::point_pixel(x,y);
                    if px>=sc.0 && px<=sc.2 && py>=sc.1 && py<=sc.3 { quad(px,py,px+1,py+1,a); }
                } else {
                    let (b,cb)=get(mem,i*step+1)?;
                    if !visible(&cb) || b.z<0.0 { continue; }
                    let (u,v)=(line::subpixel(b.x),line::subpixel(b.y));
                    let smooth=ge.register(0x50)!=0 && a.rgba!=b.rgba;
                    let aa=ge.register(0x25)!=0;
                    if !smooth && a.z==b.z && !aa {
                        line::line_runs(x,y,u,v,sc,&mut |run| {
                            let (l,t,r,d)=run.rect(); quad(l,t,r,d,b);
                        });
                    } else {
                        // PPSSPP Rasterizer.cpp LineFixedAt and GEMath.cpp
                        // GELineCoverageAlpha: shared 14-bit fixed gradient.
                        let xm=(u-x).abs()>(v-y).abs();
                        let (start,end,minor,delta)=if xm {(x,u,y,v-y)} else {(y,v,x,u-x)};
                        if start==end { continue; }
                        let (q,e)=ge_math::setup_recip((end-start).unsigned_abs());
                        let slope=|d:i64| (d*q)>>(e+2);
                        line::line_pixels(x,y,u,v,sc,&mut |px,py,_| {
                            let (major,cross)=if xm {(px,py)} else {(py,px)};
                            let walk=(major as i64*16+8-start)*(end-start).signum();
                            let mix=|a:i64,b:i64| a+((slope(b-a)*walk)>>14);
                            let mut rgba=if smooth { u32::from_le_bytes(core::array::from_fn(|j| mix(a.rgba.to_le_bytes()[j] as i64,b.rgba.to_le_bytes()[j] as i64).clamp(0,255) as u8)) } else { b.rgba };
                            if aa {
                                let distance=16*(cross as i64*16+8-minor)+((slope(-16*delta)*walk)>>14);
                                rgba=(rgba&0xffffff)|(((128-distance.abs()).max(0) as u32)<<24);
                            }
                            let z=mix((a.z*65535.0+0.5) as i64,(b.z*65535.0+0.5) as i64).clamp(0,65535) as f32/65535.0;
                            quad(px,py,px+1,py+1,Vertex{rgba,z,..b});
                        });
                    }
                }
            }
            result?;
            if n!=0 { submit(&batch[..n])?; }
            return Ok(0);
        }
        for i in 0..groups {
            let odd = prim==4 && i%2==1;
            let (a,ca) = get(mem, if prim==5 {0} else {i*step+odd as u32})?;
            let (b,cb) = get(mem, i*step+(!odd) as u32)?;
            if prim == 6 {
                if !z_range(b.z) || tests && !Self::passes(ge,b.rgba) { continue; }
                let x0 = a.x.min(b.x).max(f32::from(left));
                let x1 = a.x.max(b.x).min(f32::from(right) + 1.0);
                let y0 = a.y.min(b.y).max(f32::from(top));
                let y1 = a.y.max(b.y).min(f32::from(bottom) + 1.0);
                if x0 >= x1 || y0 >= y1 { continue; }
                if transform.is_some() && (ca.w<=0.0 || cb.w<=0.0 || a.z<0.0 || b.z<0.0 || !viewport.in_range(&ca) || !viewport.in_range(&cb)) { continue; }
                let uv=|x,y| if textured { (a.u+(b.u-a.u)*((x-a.x)/(b.x-a.x)),a.v+(b.v-a.v)*((y-a.y)/(b.y-a.y))) } else { (0.,0.) };
                let (u0,v0)=uv(x0,y0);
                let (u1,v1)=uv(x1,y1);
                let tl = Vertex { x: x0, y: y0, u:u0, v:v0, ..b };
                let tr = Vertex { x: x1, y: y0, u:u1, v:v0, ..b };
                let bl = Vertex { x: x0, y: y1, u:u0, v:v1, ..b };
                let br = Vertex { x: x1, y: y1, u:u1, v:v1, ..b };
                batch[n..n+6].copy_from_slice(&[tl, tr, bl, tr, br, bl]);
            } else {
                let (c,cc) = get(mem, i*step+2)?;
                let flat = ge.register(0x50) == 0 || clear;
                let mut pieces=[a,b,c,a,b,c];
                let mut used=3;
                if transform.is_some() {
                    if a.z<0.0 || b.z<0.0 || c.z<0.0 { continue; }
                    let corners=[ca,cb,cc];
                    if corners.iter().all(|v|v.z>v.w) || corners.iter().all(|v|v.z < -v.w) { continue; }
                    if ge.register(0x1c)!=0 {
                        let mut cut=[ca;6];
                        used=near_cut::cut(&corners,&viewport,&mut cut);
                        for k in 0..used {
                            pieces[k]=screen(&cut[k])?;
                        }
                    } else if corners.iter().any(|v|v.w<=0.0 || !viewport.in_range(v)) { continue; }
                }
                for tri in pieces[..used].chunks_exact(3) {
                let (a,b,last)=(tri[0],tri[1],tri[2]);
                if !f.is_through() && (!z_range(a.z) || !z_range(b.z) || !z_range(last.z)) {
                    if a.z==b.z && a.z==last.z { continue; }
                    return Err(-2);
                }
                if !clear && ge.register(0x1d)!=0 {
                    let area = (b.x-a.x)*(last.y-a.y)-(b.y-a.y)*(last.x-a.x);
                    if area==0.0 || (area>0.0)!=(ge.register(0x9b)!=0) { continue; }
                }
                if tests {
                    if !flat && (a.rgba!=b.rgba || a.rgba!=c.rgba) { return Err(-2); }
                    if !Self::passes(ge,c.rgba) { continue; }
                }
                batch[n..n+3].copy_from_slice(&[Vertex { rgba: if flat { c.rgba } else { a.rgba }, ..a },
                    Vertex { rgba: if flat { c.rgba } else { b.rgba }, ..b }, Vertex {rgba:if flat {c.rgba} else {last.rgba},..last}]);
                n+=3;
                if n==batch.len() { submit(&batch)?; n=0; }
                }
                continue;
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

// Translated from PPSSPP GPU/Software/Rasterizer.cpp ComputePlane. The GE
// walks from the right only when the long edge is on that side. A different
// anchor changes low bits even with identical setup gradients.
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
    let (Some(ge), Some(read), Some(draw)) = (ge.as_mut(), read, draw) else { return -1 };
    if !ge.active || budget == 0 || stall & 3 != 0 { return -1; }
    let stopped = core::cell::Cell::new(false);
    let mut memory = Memory { read, user, stopped: &stopped };
    let mut visitor = Visitor { draw, read, write, user, stopped: &stopped, fault: 0, error: 0, stage: core::cell::Cell::new(0), textures: &mut ge.textures };
    ge.list.set_stall(stall);
    let result = walk(&mut ge.list, &mut ge.state, &mut memory, &mut visitor, budget, &mut 0);
    if visitor.error != 0 { ge.active = false; ge.fault = visitor.fault; ge.stage=visitor.stage.get(); return visitor.error; }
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
#[no_mangle]
pub unsafe extern "C" fn ge_stage(ge: *const Ge) -> u32 { ge.as_ref().map_or(0, |ge| ge.stage) }

#[cfg(test)]
mod tests {
    use super::*;
    const BASE: u32 = 0x0800_0000;
    struct Rig { ram: Vec<u8>, draws: Vec<Vertex> }
    impl Rig {
        fn new() -> Self { Self { ram: vec![0; 8192], draws: Vec::new() } }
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
        let path = std::env::var("PSP_TRANSFER_EXPECTED").unwrap_or_else(|_| "../_reference/pspautotests/tests/gpu/commands/blocktransfer.expected".into());
        let reference = std::fs::read_to_string(path).expect("set PSP_TRANSFER_EXPECTED to pspautotests blocktransfer.expected");
        let expected: Vec<usize> = reference.lines().filter_map(|s| s.rsplit_once(": ").map(|(_,n)| n.parse().unwrap())).collect();
        assert_eq!(observations, expected);
    }
}
