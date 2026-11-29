//! The console's per-quad sample mask (the 64 bits at register 0x470: 16
//! per pixel of a 2x2 quad, one bit per sample) as pixel shader code. The
//! host has no such register: a pixel program that is drawn with a partial
//! mask is translated again with a `discard` of the pixels of the quad the
//! mask leaves out ([`super::TranslateOptions`]), and a pipeline without a
//! pixel program of its own gets [`quad_mask_ps`].
//!
//! shortcut: only the first sample's bit of each pixel counts (bit 16 * n,
//! n = x & 1 | (y & 1) << 1): a single-sample target has no other. The
//! order of the groups (x0y0, x1y0, x0y1, x1y1, as RDNA lays them out) is
//! not measured; the pairs the title uses (0x0000ffffffff0000, its
//! complement) give the same pattern if the two middle ones are swapped.

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::container::SigElement;
use super::shader::Shader;
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};

/// A sample mask to apply, and where the pixel program receives its
/// position (the register of SV_Position in the vertex or mesh program's
/// outputs: [`position_row`]), for a program that does not declare one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuadMask {
    pub bits: u64,
    pub position_row: Option<u32>,
}

/// Which pixels of a quad the 64 mask bits keep: bit `i` is bit `16 * i`
/// of `bits`, `i = (x & 1) | (y & 1) << 1`.
pub fn quad_pattern(bits: u64) -> u8 {
    (0..4).fold(0, |p, i| p | (((bits >> (16 * i)) & 1) as u8) << i)
}

/// The mask of a pattern ([`quad_pattern`]): 16 bits for every pixel kept.
pub fn quad_bits(pattern: u8) -> u64 {
    (0..4).fold(0, |m, i| m | (u64::from(pattern >> i & 1) * 0xffff) << (16 * i))
}

/// The register of SV_Position in the outputs (`outputs`) or the inputs of
/// a translated DXIL container.
pub fn position_row(dxil: &[u8], outputs: bool) -> Option<u32> {
    let c = Container::parse(dxil).ok()?;
    let part = c.part(if outputs { FourCC::OSG1 } else { FourCC::ISG1 })?;
    super::signature(part.data)
        .ok()?
        .iter()
        .find(|e| e.kind == 3)
        .and_then(|e| e.row)
}

/// A pixel program that reads SV_Position (register `position_row`) and
/// discards the pixels `bits` leaves out; it writes nothing.
pub fn quad_mask_ps(bits: u64, position_row: u32) -> Result<Vec<u8>, ShaderError> {
    let mut s = Shader::new(true);
    s.inputs = vec![SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 4,
        row: Some(position_row),
        col: 0,
        cols: 4,
        usage: 0b11,
        half: false,
    }];
    let b = s.entry;
    let [x, y] = [0u8, 1].map(|col| {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
        s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args)
    });
    discard_outside(&mut s, b, x, y, quad_pattern(bits));
    s.m.terminate(b, Term::Ret);
    Ok(s.finish())
}

/// Discards the pixel at (`x`, `y`) (floats, SV_Position's) unless its
/// place in the quad is one `pattern` keeps.
pub(super) fn discard_outside(s: &mut Shader, block: usize, x: V, y: V, pattern: u8) {
    let xu = s.m.cast(block, Cast::FpToUi, x, s.t.i32);
    let yu = s.m.cast(block, Cast::FpToUi, y, s.t.i32);
    let one = s.m.i32(1);
    let xb = s.m.bin(block, Bin::And, xu, one);
    let yb = s.m.bin(block, Bin::And, yu, one);
    let yb = s.m.bin(block, Bin::Shl, yb, one);
    let place = s.m.bin(block, Bin::Or, xb, yb);
    let all = s.m.i32(u32::from(pattern));
    let shifted = s.m.bin(block, Bin::LShr, all, place);
    let kept = s.m.bin(block, Bin::And, shifted, one);
    let zero = s.m.i32(0);
    let kill = s.m.cmp(block, pred::EQ, kept, zero);
    s.op(block, "discard", Attr::NoUnwind, s.t.void, 82, &[kill]);
}

/// Makes sure the pixel program's inputs have an SV_Position whose first
/// two channels can be read: the one the container declares, or one in
/// register `row` (where the stage before writes it).
pub(super) fn give_position(
    inputs: &mut Vec<SigElement>,
    row: Option<u32>,
) -> Result<(), ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if let Some(e) = inputs.iter().find(|e| e.kind == 3 && e.row.is_some()) {
        return if e.col == 0 && e.cols >= 2 {
            Ok(())
        } else {
            Err(unsupported(
                "a sample mask for a position without its first two components",
            ))
        };
    }
    let Some(row) = row else {
        return Err(unsupported(
            "a sample mask for a pixel program without a position, and no register for one",
        ));
    };
    if inputs.iter().any(|e| e.kind != 3 && e.row == Some(row)) {
        return Err(unsupported(
            "a sample mask for a pixel program whose position's register is taken",
        ));
    }
    inputs.retain(|e| e.kind != 3);
    inputs.push(SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pattern_is_the_first_bit_of_each_group() {
        for (bits, pattern) in [
            (0x0000_ffff_ffff_0000u64, 0b0110),
            (0xffff_0000_0000_ffff, 0b1001),
            (0x0001_0001_0001_0001, 0xF),
            (0xfffe_fffe_fffe_fffe, 0),
            (u64::MAX, 0xF),
            (0, 0),
        ] {
            assert_eq!(quad_pattern(bits), pattern, "{bits:#x}");
        }
    }

    #[test]
    fn complements_have_complementary_patterns() {
        let mut m = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200 {
            m = m.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            assert_eq!(quad_pattern(!m), !quad_pattern(m) & 0xF, "{m:#x}");
        }
    }

    #[test]
    fn a_pattern_makes_its_mask_and_back() {
        for p in 0..16u8 {
            assert_eq!(quad_pattern(quad_bits(p)), p);
        }
        assert_eq!(quad_bits(0b0110), 0x0000_ffff_ffff_0000);
        assert_eq!(quad_bits(0xF), u64::MAX);
    }

    fn element(name: &str, kind: u8, row: u32, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols,
            usage: 0,
            half: false,
        }
    }

    /// The register of the position in the output or the input signature.
    #[test]
    fn the_position_register_is_read_from_the_signature() {
        let osg1 = super::super::container::signature(
            &[element("TEXCOORD", 0, 0, 4), element("SV_Position", 3, 2, 4)],
            false,
        );
        let isg1 = super::super::container::signature(&[element("SV_Position", 3, 5, 4)], true);
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        assert_eq!(position_row(&bytes, true), Some(2));
        assert_eq!(position_row(&bytes, false), Some(5));
        let only_inputs = crate::dxbc::build(&[(FourCC::ISG1, &isg1)]);
        assert_eq!(position_row(&only_inputs, true), None);
        assert_eq!(position_row(&[1, 2, 3], true), None);
    }

    /// The stand-alone pixel program reads a position in the register it
    /// was given and writes nothing; the validator, where there is one,
    /// accepts it.
    #[test]
    fn the_mask_program_reads_the_position_and_writes_nothing() {
        let ps = quad_mask_ps(0x0000_ffff_ffff_0000, 0).unwrap();
        let c = Container::parse(&ps).unwrap();
        let ins = super::super::signature(c.part(FourCC::ISG1).unwrap().data).unwrap();
        assert_eq!(ins.len(), 1);
        assert_eq!((ins[0].kind, ins[0].row), (3, Some(0)));
        let outs = c
            .part(FourCC::OSG1)
            .map_or(0, |p| super::super::signature(p.data).unwrap().len());
        assert_eq!(outs, 0);
        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(
            super::super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut ps.clone()).unwrap();
        }
    }

    /// A position is found, made in a free register, or refused.
    #[test]
    fn a_position_is_given_or_refused() {
        let mut found = vec![element("SV_Position", 3, 4, 4)];
        assert!(give_position(&mut found, None).is_ok());
        assert_eq!(found.len(), 1);
        let mut narrow = vec![element("SV_Position", 3, 4, 1)];
        assert!(give_position(&mut narrow, Some(0)).is_err());
        let mut free = vec![element("TEXCOORD", 0, 1, 4)];
        assert!(give_position(&mut free, None).is_err());
        assert!(give_position(&mut free, Some(1)).is_err());
        assert!(give_position(&mut free, Some(0)).is_ok());
        let made = free.iter().find(|e| e.kind == 3).unwrap();
        assert_eq!((made.row, made.cols), (Some(0), 4));
    }
}
