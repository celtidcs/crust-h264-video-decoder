//! Intra prediction + shared block reconstruction for I_16x16 macroblocks.
//!
//! These routines are used identically by the encoder (to reconstruct each
//! macroblock so the next one can predict from it) and the decoder. Keeping
//! them in one place guarantees the two stay bit-for-bit in agreement, which is
//! what intra prediction requires.

use crate::muestra::Muestra;
use crate::transform::inverse_core;

/// 4×4 luma block scan order → (block-x, block-y) within a macroblock, in units
/// of 4 samples. This is the order luma residual blocks are coded and the order
/// neighbor `nnz` values are indexed by.
pub const LUMA_4X4_SCAN_XY: [(usize, usize); 16] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (3, 0),
    (2, 1),
    (3, 1),
    (0, 2),
    (1, 2),
    (0, 3),
    (1, 3),
    (2, 2),
    (3, 2),
    (2, 3),
    (3, 3),
];

/// Chroma 4×4 block scan order → (block-x, block-y) within the 8×8, in units of
/// 4 samples (simple raster for 4:2:0).
pub const CHROMA_4X4_SCAN_XY: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

/// Primer `qPI` que la tabla 8-15 transforma; por debajo, `QPC` = `qPI`.
const QPI_PRIMERO_DE_TABLA: i32 = 30;

/// `QPC` de un `qPI` de la tabla 8-15 (UIT-T H.264 08/2024, cláusula 8.5.8), también negativo: con más de
/// 8 bits `qPI` va de `-QpBdOffsetC` a 51 y por debajo de 30 `QPC` = `qPI`.
#[inline]
#[must_use]
pub fn qp_croma_de_qpi(qpi: i32) -> i32 {
    if qpi < QPI_PRIMERO_DE_TABLA {
        qpi
    } else {
        // qpi está entre 30 y 51 en todo uso: lo fijan los Clip3 de quien llama.
        i32::from(chroma_qp(u8::try_from(qpi).unwrap_or(u8::MAX)))
    }
}

/// Maps a luma QP to its chroma QP (with `chroma_qp_index_offset == 0`).
pub fn chroma_qp(qp: u8) -> u8 {
    const QPC: [u8; 22] = [
        29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
    ];
    if qp < 30 {
        qp
    } else {
        // QP is 0..=51 by construction on both codec sides (encoder clamps,
        // decoder wraps `rem_euclid(52)`), so `qp - 30 <= 21` always — but the
        // TYPE admits 255 and LLVM cannot see the construction, so this
        // per-macroblock helper carried a panic path. `.min(21)` retires it
        // exactly (the clamp is inert for every reachable input) — the same
        // move as the quantizer's `.max(1)` in the panic round.
        QPC[((qp - 30) as usize).min(21)]
    }
}

/// CAVLC `nC` context from the left (`a`) and top (`b`) neighbor block `nnz`
/// counts (`None` = neighbor unavailable).
pub fn nc_from_neighbors(a: Option<u8>, b: Option<u8>) -> i32 {
    match (a, b) {
        (Some(na), Some(nb)) => (na as i32 + nb as i32 + 1) >> 1,
        (Some(na), None) => na as i32,
        (None, Some(nb)) => nb as i32,
        (None, None) => 0,
    }
}

fn sum<M: Muestra>(s: &[M]) -> i32 {
    s.iter().map(|&x| x.a_i32()).sum()
}

/// Intra_16x16 DC luma prediction: a single value used for all 256 samples.
pub fn luma16x16_dc<M: Muestra>(
    avail_top: bool,
    avail_left: bool,
    top: &[M; 16],
    left: &[M; 16],
    bits: M::Bits,
) -> M {
    let v = if avail_top && avail_left {
        (sum(top) + sum(left) + 16) >> 5
    } else if avail_top {
        (sum(top) + 8) >> 4
    } else if avail_left {
        (sum(left) + 8) >> 4
    } else {
        return M::neutro(bits);
    };
    M::de_i32(v)
}

/// The four `Intra_16x16` prediction modes (spec clause 8.3.3). The discriminant is
/// the `intra16x16_pred_mode` value carried in `mb_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum I16Mode {
    Vertical = 0,
    Horizontal = 1,
    Dc = 2,
    Plane = 3,
}

impl I16Mode {
    /// Parses a mode number (0..=3).
    pub fn from_id(v: u32) -> Self {
        match v & 3 {
            0 => I16Mode::Vertical,
            1 => I16Mode::Horizontal,
            2 => I16Mode::Dc,
            _ => I16Mode::Plane,
        }
    }

    /// Whether this mode is usable given neighbor availability.
    pub fn available(self, avail_top: bool, avail_left: bool) -> bool {
        match self {
            I16Mode::Vertical => avail_top,
            I16Mode::Horizontal => avail_left,
            I16Mode::Dc => true,
            I16Mode::Plane => avail_top && avail_left,
        }
    }
}

/// Computes the 16×16 luma prediction for an `Intra_16x16` macroblock, returning
/// 256 raster samples. `corner` is the above-left neighbor (used by Plane).
pub fn luma16x16_pred<M: Muestra>(
    mode: I16Mode,
    avail_top: bool,
    avail_left: bool,
    top: &[M; 16],
    left: &[M; 16],
    corner: M,
    bits: M::Bits,
) -> [M; 256] {
    // REFUTED, do not retry: rewriting the per-pixel stores in these predictors
    // as `chunks_exact_mut` + `copy_from_slice`/`fill` measured NET ZERO across
    // the five predictors (intra4x4 -3, intra8x8 -8, luma16x16 0, chroma8x8_dc 0,
    // and chroma8x8_pred +11 = +4.5% WORSE). LLVM already recognises
    // `out[y * W + x] = top[x]` as a row copy and `= left[y]` as a fill, and
    // emits the same memcpy/memset either way. Same class as `sqrt`/`min`/`max`
    // in the fast-transcendentals targeting rule: do not hand-write what the
    // compiler already does.
    let mut out = [M::default(); 256];
    match mode {
        // Row copy / row fill (the shape the accel twin uses). NOTE: the accel
        // `i16x16_luma_pred` is plane-addressed and reads the top row from the
        // reconstruction plane; this decoder feeds the top row from `bak_y` (the
        // UNFILTERED copy) once the row above has been deblocked, so that kernel
        // cannot be wired here -- this function is the decoder's vector form.
        I16Mode::Vertical => {
            for row in out.chunks_exact_mut(16) {
                row.copy_from_slice(top);
            }
        }
        I16Mode::Horizontal => {
            for (row, &l) in out.chunks_exact_mut(16).zip(left.iter()) {
                row.fill(l);
            }
        }
        I16Mode::Dc => {
            let v = luma16x16_dc(avail_top, avail_left, top, left, bits);
            out.fill(v);
        }
        I16Mode::Plane => {
            // p[x,-1] = top[x] (x 0..15), p[-1,y] = left[y], p[-1,-1] = corner.
            let tp = |i: isize| -> i32 {
                if i < 0 {
                    corner.a_i32()
                } else {
                    top[i as usize].a_i32()
                }
            };
            let lf = |i: isize| -> i32 {
                if i < 0 {
                    corner.a_i32()
                } else {
                    left[i as usize].a_i32()
                }
            };
            let mut h = 0i32;
            let mut v = 0i32;
            for xp in 0..8i32 {
                h += (xp + 1) * (tp(8 + xp as isize) - tp(6 - xp as isize));
            }
            for yp in 0..8i32 {
                v += (yp + 1) * (lf(8 + yp as isize) - lf(6 - yp as isize));
            }
            let a = 16 * (left[15].a_i32() + top[15].a_i32());
            let b = (5 * h + 32) >> 6;
            let c = (5 * v + 32) >> 6;
            for y in 0..16i32 {
                for x in 0..16i32 {
                    let val = (a + b * (x - 7) + c * (y - 7) + 16) >> 5;
                    out[(y * 16 + x) as usize] = M::recortar(val, bits);
                }
            }
        }
    }
    out
}

/// Intra 4×4 luma prediction (spec clause 8.3.1.2), all 9 modes. Returns 16 raster
/// samples. Neighbors: `top[0..4]` above, `top[4..8]` above-right (the caller
/// substitutes `top[3]` when the above-right block is unavailable), `left[0..4]`
/// to the left, `corner` above-left. `avail_top`/`avail_left` gate DC only;
/// callers must not select a mode whose neighbors are unavailable.
pub fn intra4x4_pred<M: Muestra>(
    mode: u8,
    avail_top: bool,
    avail_left: bool,
    top: &[M; 8],
    left: &[M; 4],
    corner: M,
    bits: M::Bits,
) -> [M; 16] {
    // ONE EDGE ARRAY, TWO FILTERED ARRAYS, SIXTEEN PICKS (SIMD census
    // 2026-09-05, finding #7). The six directional modes are all `(a + b + 1) >> 1`
    // or `(a + 2b + c + 2) >> 2` over the neighbour run
    //   e = [l3, l2, l1, l0, corner, t0, t1, ..., t7]
    // so the whole mode is: filter the run ONCE (straight-line, 12/11 lanes,
    // vectorisable) and gather 16 values by a fixed index. The per-pixel form it
    // replaces recomputed the filter at every sample behind a data-dependent
    // branch, in i32, then clipped -- and the clip was a no-op (averages of u8
    // stay in 0..=255). Every formula below is the spec (8.3.1.2) one rewritten
    // in `e`-indices; the corpus gate is the oracle for the rewrite.
    let mut e = [0i32; 13];
    for k in 0..4 {
        e[3 - k] = left[k].a_i32();
    }
    e[4] = corner.a_i32();
    for k in 0..8 {
        e[5 + k] = top[k].a_i32();
    }
    // f2[i] = avg(e[i], e[i+1]);  f3[i] = (e[i] + 2 e[i+1] + e[i+2] + 2) >> 2
    let mut f2 = [0i32; 16];
    let mut f3 = [0i32; 16];
    for i in 0..12 {
        f2[i] = (e[i] + e[i + 1] + 1) >> 1;
    }
    for i in 0..11 {
        f3[i] = (e[i] + 2 * e[i + 1] + e[i + 2] + 2) >> 2;
    }
    let mut out = [M::default(); 16];
    match mode {
        0 => {
            for row in out.chunks_exact_mut(4) {
                row.copy_from_slice(&top[..4]);
            }
        }
        1 => {
            for (row, &l) in out.chunks_exact_mut(4).zip(left.iter()) {
                row.fill(l);
            }
        }
        2 => {
            let (ts, ls) = (e[5] + e[6] + e[7] + e[8], e[0] + e[1] + e[2] + e[3]);
            let v = if avail_top && avail_left {
                (ts + ls + 4) >> 3
            } else if avail_top {
                (ts + 2) >> 2
            } else if avail_left {
                (ls + 2) >> 2
            } else {
                M::neutro(bits).a_i32()
            };
            out.fill(M::de_i32(v));
        }
        3 => {
            // Diagonal down-left: f3 over the top run at k = x + y; (3,3) is
            // (t6 + 3 t7 + 2) >> 2.
            for y in 0..4 {
                for x in 0..4 {
                    out[y * 4 + x] = M::de_i32(if x == 3 && y == 3 {
                        (e[11] + 3 * e[12] + 2) >> 2
                    } else {
                        f3[(5 + x + y) & 15]
                    });
                }
            }
        }
        4 => {
            // Diagonal down-right: f3 centred on the corner, index 3 + x - y.
            for y in 0..4 {
                for x in 0..4 {
                    out[y * 4 + x] = M::de_i32(f3[(3 + x + 16 - y) & 15]);
                }
            }
        }
        5 => {
            // Vertical-right.
            for y in 0..4i32 {
                for x in 0..4i32 {
                    let zvr = 2 * x - y;
                    let k = x - (y >> 1);
                    let v = if zvr >= 0 && zvr % 2 == 0 {
                        f2[(4 + k) as usize & 15]
                    } else if zvr >= 0 {
                        f3[(3 + k) as usize & 15]
                    } else if zvr == -1 {
                        f3[3]
                    } else {
                        f3[(4 - y) as usize & 15]
                    };
                    out[(y * 4 + x) as usize] = M::de_i32(v);
                }
            }
        }
        6 => {
            // Horizontal-down.
            for y in 0..4i32 {
                for x in 0..4i32 {
                    let zhd = 2 * y - x;
                    let k = y - (x >> 1);
                    let v = if zhd >= 0 && zhd % 2 == 0 {
                        f2[(3 - k) as usize & 15]
                    } else if zhd >= 0 {
                        f3[(3 - k) as usize & 15]
                    } else if zhd == -1 {
                        f3[3]
                    } else {
                        f3[(2 + x) as usize & 15]
                    };
                    out[(y * 4 + x) as usize] = M::de_i32(v);
                }
            }
        }
        7 => {
            // Vertical-left.
            for y in 0..4 {
                for x in 0..4 {
                    let k = x + (y >> 1);
                    out[y * 4 + x] = M::de_i32(if y % 2 == 0 {
                        f2[(5 + k) & 15]
                    } else {
                        f3[(5 + k) & 15]
                    });
                }
            }
        }
        _ => {
            // Horizontal-up.
            for y in 0..4 {
                for x in 0..4 {
                    let zhu = x + 2 * y;
                    let k = y + (x >> 1);
                    let v = if zhu <= 4 && zhu % 2 == 0 {
                        f2[(2 + 16 - k) & 15]
                    } else if zhu < 5 {
                        f3[(1 + 16 - k) & 15]
                    } else if zhu == 5 {
                        (e[1] + 3 * e[0] + 2) >> 2
                    } else {
                        e[0]
                    };
                    out[y * 4 + x] = M::de_i32(v);
                }
            }
        }
    }
    out
}

/// Altura de croma de un macrobloque 4:2:2 (`MbHeightC`, tabla 6-1): 16 filas de 8 muestras.
pub const ALTO_CROMA_422: usize = 16;
/// Altura de croma de un macrobloque 4:2:0 (`MbHeightC`, tabla 6-1).
pub const ALTO_CROMA_420: usize = 8;
/// Ancho de croma de un macrobloque 4:2:0 y 4:2:2 (`MbWidthC`, tabla 6-1).
const ANCHO_CROMA: usize = 8;

/// Valor DC de un bloque 4×4 de croma en `(x0, y0)` (UIT-T H.264 08/2024, cláusula 8.3.4.1, ecs. 8-132 a
/// 8-141): `(0, 0)` y los bloques con `xO` e `yO` mayores que 0 usan los dos bordes; los de la fila
/// de arriba (`yO` 0) prefieren el de arriba y los de la columna izquierda (`xO` 0), el izquierdo.
#[inline(always)]
fn dc_croma_4x4<M: Muestra>(
    (x0, y0): (usize, usize),
    (avail_top, avail_left): (bool, bool),
    top4: &[M],
    left4: &[M],
    neutro: i32,
) -> i32 {
    let arriba = (sum(top4) + 2) >> 2;
    let izquierda = (sum(left4) + 2) >> 2;
    if x0 > 0 && y0 == 0 {
        match (avail_top, avail_left) {
            (true, _) => arriba,
            (false, true) => izquierda,
            (false, false) => neutro,
        }
    } else if x0 == 0 && y0 > 0 {
        match (avail_left, avail_top) {
            (true, _) => izquierda,
            (false, true) => arriba,
            (false, false) => neutro,
        }
    } else {
        match (avail_top, avail_left) {
            (true, true) => (sum(top4) + sum(left4) + 4) >> 3,
            (true, false) => arriba,
            (false, true) => izquierda,
            (false, false) => neutro,
        }
    }
}

/// Predicción intra de croma de un macrobloque 4:2:0 u 4:2:2 (cláusula 8.3.4), los cuatro modos, en `out`
/// (orden de filas, 8 de ancho y `left.len()` de alto: 8 en 4:2:0 y 16 en 4:2:2). `mode`: 0 = DC,
/// 1 = horizontal, 2 = vertical, 3 = plano. `corner` es `p[-1, -1]` (solo el plano).
///
/// Plano (ecs. 8-144 a 8-149): `xCF` 0; `yCF` 4 y `c = (5·V + 32) >> 6` en 4:2:2, `yCF` 0 y
/// `c = (34·V + 32) >> 6` en 4:2:0; `b = (34·H + 32) >> 6` en los dos.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn croma_pred_en<M: Muestra>(
    mode: u8,
    avail_top: bool,
    avail_left: bool,
    top: &[M; ANCHO_CROMA],
    left: &[M],
    corner: M,
    bits: M::Bits,
    out: &mut [M],
) {
    let alto = left.len();
    debug_assert!(alto == ALTO_CROMA_420 || alto == ALTO_CROMA_422);
    debug_assert_eq!(out.len(), ANCHO_CROMA * alto);
    match mode {
        1 => {
            for (fila, &l) in out.chunks_exact_mut(ANCHO_CROMA).zip(left) {
                fila.fill(l);
            }
        }
        2 => {
            for fila in out.chunks_exact_mut(ANCHO_CROMA) {
                fila.copy_from_slice(top);
            }
        }
        3 => {
            let tt = |k: i32| {
                if k < 0 {
                    corner.a_i32()
                } else {
                    top[k as usize].a_i32()
                }
            };
            let ll = |k: i32| {
                if k < 0 {
                    corner.a_i32()
                } else {
                    left[k as usize].a_i32()
                }
            };
            let ycf: i32 = if alto == ALTO_CROMA_422 { 4 } else { 0 };
            let mut h = 0i32;
            let mut v = 0i32;
            for xp in 0..4i32 {
                h += (xp + 1) * (top[(4 + xp) as usize].a_i32() - tt(2 - xp));
            }
            for yp in 0..=3 + ycf {
                v += (yp + 1) * (left[(4 + ycf + yp) as usize].a_i32() - ll(2 + ycf - yp));
            }
            let a = 16 * (left[alto - 1].a_i32() + top[ANCHO_CROMA - 1].a_i32());
            let b = (34 * h + 32) >> 6;
            let c = if alto == ALTO_CROMA_422 {
                (5 * v + 32) >> 6
            } else {
                (34 * v + 32) >> 6
            };
            for (y, fila) in out.chunks_exact_mut(ANCHO_CROMA).enumerate() {
                for (x, o) in fila.iter_mut().enumerate() {
                    *o = M::recortar(
                        (a + b * (x as i32 - 3) + c * (y as i32 - 3 - ycf) + 16) >> 5,
                        bits,
                    );
                }
            }
        }
        _ => {
            let neutro = M::neutro(bits).a_i32();
            for y0 in (0..alto).step_by(4) {
                for x0 in (0..ANCHO_CROMA).step_by(4) {
                    let dc = dc_croma_4x4(
                        (x0, y0),
                        (avail_top, avail_left),
                        &top[x0..x0 + 4],
                        &left[y0..y0 + 4],
                        neutro,
                    );
                    for fila in
                        out[y0 * ANCHO_CROMA..(y0 + 4) * ANCHO_CROMA].chunks_exact_mut(ANCHO_CROMA)
                    {
                        fila[x0..x0 + 4].fill(M::de_i32(dc));
                    }
                }
            }
        }
    }
}

/// Intra chroma 8×8 DC prediction (spec clause 8.3.4.1): the 8×8 is split into four 4×4
/// regions, each predicted from its available neighbor run. Returns the 64
/// predicted samples in raster order. `top`/`left` are the 8 neighbor samples.
pub fn chroma8x8_dc<M: Muestra>(
    avail_top: bool,
    avail_left: bool,
    top: &[M; 8],
    left: &[M; 8],
    bits: M::Bits,
) -> [M; 64] {
    chroma8x8_pred(0, avail_top, avail_left, top, left, M::default(), bits)
}

/// Intra chroma 8×8 prediction (spec clause 8.3.4), all four modes. `mode`:
/// 0 = DC, 1 = Horizontal, 2 = Vertical, 3 = Plane. `top`/`left` are the 8
/// neighbor samples; `corner` is the above-left (Plane only).
pub fn chroma8x8_pred<M: Muestra>(
    mode: u8,
    avail_top: bool,
    avail_left: bool,
    top: &[M; 8],
    left: &[M; 8],
    corner: M,
    bits: M::Bits,
) -> [M; 64] {
    let mut out = [M::default(); 64];
    croma_pred_en(
        mode, avail_top, avail_left, top, left, corner, bits, &mut out,
    );
    out
}

/// Predicción intra de croma 8×16 (4:2:2, cláusula 8.3.4), los cuatro modos, como [`chroma8x8_pred`] con
/// 16 muestras a la izquierda. Devuelve las 128 muestras en orden de filas.
pub fn chroma8x16_pred<M: Muestra>(
    mode: u8,
    avail_top: bool,
    avail_left: bool,
    top: &[M; 8],
    left: &[M; ALTO_CROMA_422],
    corner: M,
    bits: M::Bits,
) -> [M; ANCHO_CROMA * ALTO_CROMA_422] {
    let mut out = [M::default(); ANCHO_CROMA * ALTO_CROMA_422];
    croma_pred_en(
        mode, avail_top, avail_left, top, left, corner, bits, &mut out,
    );
    out
}

/// Whether a chroma prediction mode is usable given neighbor availability.
pub fn chroma_mode_available(mode: u8, avail_top: bool, avail_left: bool) -> bool {
    match mode {
        0 => true,                    // DC
        1 => avail_left,              // Horizontal
        2 => avail_top,               // Vertical
        _ => avail_top && avail_left, // Plane
    }
}

/// Clips a value to the 8-bit pixel range.
#[inline]
pub fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Reconstructs a 4×4 block: inverse-transform the dequantized coefficients and
/// add the prediction, clipping to 8-bit. `dequant` and `pred` are raster 4×4.
pub fn reconstruct_4x4<M: Muestra>(
    dequant: &[i32; 16],
    pred: &[i32; 16],
    bits: M::Bits,
) -> [M; 16] {
    add_residual_4x4(&inverse_core(dequant), pred, bits)
}

/// Reconstructs a 4×4 block DIRECTLY into the frame plane: IDCT + add + clip +
/// store in one pass, with the prediction read strided from its buffer. Kills
/// the per-block `predb` i32 gather, the `[u8; 16]` result array, and the
/// separate `store` call — the resid-add boundary the WHYS Part 8/9 descent
/// priced. Honors the same ablation knob as `reconstruct_4x4`.
#[allow(clippy::too_many_arguments)]
#[allow(unreachable_code)]
#[inline]
pub fn reconstruct_4x4_into<M: Muestra>(
    deq: &[i32; 16],
    pred: &[M],
    p_off: usize,
    p_stride: usize,
    rec: &mut [M],
    r_off: usize,
    r_stride: usize,
    bits: M::Bits,
) {
    // SIMD twin (SIMD census 2026-09-05, kernel round): in-register 4x4 IDCT + add,
    // exact on i32 input; the scalar body below is the oracle and the non-accel arm.
    // Solo con muestras de 8 bits.
    #[cfg(accel)]
    if let (Some(pred), Some(rec)) = (M::como_u8(pred), M::como_u8_mut(rec)) {
        rusty_h264_accel::idct4x4_add(deq, pred, p_off, p_stride, rec, r_off, r_stride);
        return;
    }
    let res = crate::transform::inverse_core(deq);
    // ROW SLICES, as in `reconstruct_4x4_dc_into` — and the residual row too, so
    // `res[r * 4 + c]` stops being a computed index into a 16-entry array.
    for r in 0..4 {
        let src = &pred[p_off + r * p_stride..][..4];
        let dst = &mut rec[r_off + r * r_stride..][..4];
        let row = &res[r * 4..][..4];
        for c in 0..4 {
            dst[c] = M::recortar(src[c].a_i32() + row[c], bits);
        }
    }
}

/// FUSED scan-order reconstruct (dense-over-scatter round, 2026-09-05):
/// `rec = clip(pred + idct(dequant(unscan(scan))))` in ONE kernel call. `q` is the
/// per-qp dequant constant (`DQ_FLAT[qp]` or `DequantQp::weighted`); `AC` = the
/// 15-coefficient AC form whose position 0 is the caller's already-dequantised
/// `dc` (I16 luma AC, chroma AC). Retires the per-block `un_scan_4x4_*` and
/// `dequantize` passes. The scalar body below is the oracle and the non-accel arm.
#[allow(clippy::too_many_arguments)]
#[allow(unreachable_code)]
#[inline]
pub fn reconstruct_4x4_scan_into<M: Muestra, const AC: bool>(
    scan: &[i32; 16],
    q: &crate::transform::DequantQp,
    dc: i32,
    pred: &[M],
    p_off: usize,
    p_stride: usize,
    rec: &mut [M],
    r_off: usize,
    r_stride: usize,
    bits: M::Bits,
) {
    #[cfg(accel)]
    if let (Some(pred), Some(rec)) = (M::como_u8(pred), M::como_u8_mut(rec)) {
        rusty_h264_accel::idct4x4_deq_add::<AC>(
            scan, &q.ls, q.add, q.sr, dc, pred, p_off, p_stride, rec, r_off, r_stride,
        );
        return;
    }
    let raster = if AC {
        let mut d = [0i32; 16];
        crate::cavlc::un_scan_4x4_ac_into(&scan[..15], &mut d);
        d
    } else {
        crate::cavlc::un_scan_4x4_dcac(scan)
    };
    let mut deq = q.apply(&raster);
    if AC {
        deq[0] = dc;
    }
    reconstruct_4x4_into(&deq, pred, p_off, p_stride, rec, r_off, r_stride, bits);
}

/// Flat-residual twin of [`reconstruct_4x4_into`] (the DC-only fast path).
#[allow(clippy::too_many_arguments)]
#[allow(unreachable_code)]
#[inline]
pub fn reconstruct_4x4_dc_into<M: Muestra>(
    rval: i32,
    pred: &[M],
    p_off: usize,
    p_stride: usize,
    rec: &mut [M],
    r_off: usize,
    r_stride: usize,
    bits: M::Bits,
) {
    #[cfg(accel)]
    if let (Some(pred), Some(rec)) = (M::como_u8(pred), M::como_u8_mut(rec)) {
        rusty_h264_accel::flat_add_4x4(rval, pred, p_off, p_stride, rec, r_off, r_stride);
        return;
    }
    // ROW SLICES. Sixteen reads and sixteen writes, each separately bounds
    // checked against a whole plane, for a 4x4 block whose rows are contiguous:
    // four slice pairs make every `[c]` provable from `c < 4`.
    for r in 0..4 {
        let src = &pred[p_off + r * p_stride..][..4];
        let dst = &mut rec[r_off + r * r_stride..][..4];
        for c in 0..4 {
            dst[c] = M::recortar(src[c].a_i32() + rval, bits);
        }
    }
}

/// Suma un bloque de residuo transformado inversamente a su predicción y recorta (Clip1).
/// Utilizado por [`reconstruct_4x4`].
#[inline]
pub fn add_residual_4x4<M: Muestra>(res: &[i32; 16], pred: &[i32; 16], bits: M::Bits) -> [M; 16] {
    let mut out = [M::default(); 16];
    for i in 0..16 {
        out[i] = M::recortar(pred[i] + res[i], bits);
    }
    out
}

/// Intra_8x8 luma prediction (spec clause 8.3.2.2), all nine modes. Reference samples
/// are first low-pass filtered (clause 8.3.2.2.1) then the per-mode formulas — which
/// mirror the 4×4 ones over the 8-wide block — are applied. `top` holds the 16
/// samples p[0..15,-1] (8..15 substituted by the caller when no top-right),
/// `left` the 8 samples p[-1,0..7], `corner` is p[-1,-1]; `avail_corner` is the
/// above-left neighbor's availability. Returns 64 predicted samples (raster).
#[allow(clippy::needless_range_loop)] // filter loops read neighbors p[k-1..k+1]
#[allow(clippy::too_many_arguments)]
pub fn intra8x8_pred<M: Muestra>(
    mode: u8,
    avail_top: bool,
    avail_left: bool,
    avail_corner: bool,
    top: &[M; 16],
    left: &[M; 8],
    corner: M,
    bits: M::Bits,
) -> [M; 64] {
    // ---- reference sample filtering (cláusula 8.3.2.2.1) ----
    let t = |k: usize| top[k].a_i32();
    let l = |k: usize| left[k].a_i32();
    let cc = corner.a_i32();
    let mut ft = [0i32; 16];
    ft[0] = if avail_corner {
        (cc + 2 * t(0) + t(1) + 2) >> 2
    } else {
        (3 * t(0) + t(1) + 2) >> 2
    };
    for k in 1..15 {
        ft[k] = (t(k - 1) + 2 * t(k) + t(k + 1) + 2) >> 2;
    }
    ft[15] = (t(14) + 3 * t(15) + 2) >> 2;
    let mut fl = [0i32; 8];
    fl[0] = if avail_corner {
        (cc + 2 * l(0) + l(1) + 2) >> 2
    } else {
        (3 * l(0) + l(1) + 2) >> 2
    };
    for k in 1..7 {
        fl[k] = (l(k - 1) + 2 * l(k) + l(k + 1) + 2) >> 2;
    }
    fl[7] = (l(6) + 3 * l(7) + 2) >> 2;
    let fc = if avail_corner {
        if avail_top && avail_left {
            (t(0) + 2 * cc + l(0) + 2) >> 2
        } else if avail_top {
            (3 * cc + t(0) + 2) >> 2
        } else if avail_left {
            (3 * cc + l(0) + 2) >> 2
        } else {
            cc
        }
    } else {
        cc
    };
    // Indexers with -1 → filtered corner (for the diagonal modes).
    let ttf = |k: i32| -> i32 {
        if k < 0 {
            fc
        } else {
            ft[k as usize]
        }
    };
    let llf = |k: i32| -> i32 {
        if k < 0 {
            fc
        } else {
            fl[k as usize]
        }
    };

    let mut p = [0i32; 64];
    match mode {
        0 => {
            for y in 0..8 {
                for x in 0..8 {
                    p[y * 8 + x] = ft[x];
                }
            }
        }
        1 => {
            for y in 0..8 {
                for x in 0..8 {
                    p[y * 8 + x] = fl[y];
                }
            }
        }
        2 => {
            let st: i32 = ft[0..8].iter().sum();
            let sl: i32 = fl[0..8].iter().sum();
            let v = if avail_top && avail_left {
                (st + sl + 8) >> 4
            } else if avail_top {
                (st + 4) >> 3
            } else if avail_left {
                (sl + 4) >> 3
            } else {
                M::neutro(bits).a_i32()
            };
            p.fill(v);
        }
        3 => {
            for y in 0..8 {
                for x in 0..8 {
                    p[y * 8 + x] = if x == 7 && y == 7 {
                        (ft[14] + 3 * ft[15] + 2) >> 2
                    } else {
                        (ft[x + y] + 2 * ft[x + y + 1] + ft[x + y + 2] + 2) >> 2
                    };
                }
            }
        }
        4 => {
            for y in 0..8i32 {
                for x in 0..8i32 {
                    p[(y * 8 + x) as usize] = if x > y {
                        (ttf(x - y - 2) + 2 * ttf(x - y - 1) + ttf(x - y) + 2) >> 2
                    } else if x < y {
                        (llf(y - x - 2) + 2 * llf(y - x - 1) + llf(y - x) + 2) >> 2
                    } else {
                        (ft[0] + 2 * fc + fl[0] + 2) >> 2
                    };
                }
            }
        }
        5 => {
            for y in 0..8i32 {
                for x in 0..8i32 {
                    let zvr = 2 * x - y;
                    let k = x - (y >> 1);
                    p[(y * 8 + x) as usize] = if zvr >= 0 && zvr % 2 == 0 {
                        (ttf(k - 1) + ttf(k) + 1) >> 1
                    } else if zvr >= 0 {
                        (ttf(k - 2) + 2 * ttf(k - 1) + ttf(k) + 2) >> 2
                    } else if zvr == -1 {
                        (fl[0] + 2 * fc + ft[0] + 2) >> 2
                    } else {
                        let j = y - 2 * x;
                        (llf(j - 1) + 2 * llf(j - 2) + llf(j - 3) + 2) >> 2
                    };
                }
            }
        }
        6 => {
            for y in 0..8i32 {
                for x in 0..8i32 {
                    let zhd = 2 * y - x;
                    let k = y - (x >> 1);
                    p[(y * 8 + x) as usize] = if zhd >= 0 && zhd % 2 == 0 {
                        (llf(k - 1) + llf(k) + 1) >> 1
                    } else if zhd >= 0 {
                        (llf(k - 2) + 2 * llf(k - 1) + llf(k) + 2) >> 2
                    } else if zhd == -1 {
                        (fl[0] + 2 * fc + ft[0] + 2) >> 2
                    } else {
                        let j = x - 2 * y;
                        (ttf(j - 1) + 2 * ttf(j - 2) + ttf(j - 3) + 2) >> 2
                    };
                }
            }
        }
        7 => {
            for y in 0..8 {
                for x in 0..8 {
                    let k = x + (y >> 1);
                    p[y * 8 + x] = if y % 2 == 0 {
                        (ft[k] + ft[k + 1] + 1) >> 1
                    } else {
                        (ft[k] + 2 * ft[k + 1] + ft[k + 2] + 2) >> 2
                    };
                }
            }
        }
        _ => {
            // Horizontal-up (mode 8) — 8×8 thresholds (zHU up to 13 special).
            for y in 0..8 {
                for x in 0..8 {
                    let zhu = x + 2 * y;
                    let k = y + (x >> 1);
                    p[y * 8 + x] = if zhu < 13 && zhu % 2 == 0 {
                        (fl[k] + fl[k + 1] + 1) >> 1
                    } else if zhu < 13 {
                        (fl[k] + 2 * fl[k + 1] + fl[k + 2] + 2) >> 2
                    } else if zhu == 13 {
                        (fl[6] + 3 * fl[7] + 2) >> 2
                    } else {
                        fl[7]
                    };
                }
            }
        }
    }
    let mut out = [M::default(); 64];
    for i in 0..64 {
        out[i] = M::recortar(p[i], bits);
    }
    out
}

/// Reconstructs an 8×8 block: inverse-transform the dequantized coefficients,
/// add the prediction, clip. (The 8×8 inverse transform lives in `transform`.)
pub fn add_residual_8x8<M: Muestra>(res: &[i32; 64], pred: &[i32; 64], bits: M::Bits) -> [M; 64] {
    let mut out = [M::default(); 64];
    for i in 0..64 {
        out[i] = M::recortar(pred[i] + res[i], bits);
    }
    out
}

/// Conteos de coeficientes de un macrobloque (16 luma + 8 Cb + 8 Cr) de orden z a raster.
#[inline]
#[must_use]
pub fn nnz_raster_from_z(n: &[u8; 32]) -> [u8; 32] {
    // Luma de orden z a raster; la croma (Cb en 16..24, Cr en 24..32) ya va en raster:
    // `chroma4x4BlkIdx = 2 · (y / 4) + x / 4` (cláusula 6.4.7) en 4:2:0 y en 4:2:2.
    let mut out = *n;
    for (o, &z) in out[..16].iter_mut().zip(&LUMA_RASTER_A_Z) {
        *o = n[z];
    }
    out
}

/// Bloque luma en raster → su índice en orden z (inversa de cláusula 6.4.3).
const LUMA_RASTER_A_Z: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muestra::Bits8;

    #[test]
    fn intra8x8_dc_no_neighbors_is_128() {
        let p = intra8x8_pred(2, false, false, false, &[0u8; 16], &[0; 8], 0, Bits8);
        assert!(p.iter().all(|&v| v == 128));
    }

    #[test]
    fn intra8x8_vertical_copies_filtered_top() {
        // Flat top → filtered top is the same flat value → every column equals it.
        let p = intra8x8_pred(0, true, false, false, &[90u8; 16], &[0; 8], 0, Bits8);
        assert!(p.iter().all(|&v| v == 90));
    }

    #[test]
    fn intra8x8_horizontal_is_constant_per_row() {
        let mut left = [0u8; 8];
        for (i, v) in left.iter_mut().enumerate() {
            *v = (10 * i + 20) as u8;
        }
        let p = intra8x8_pred(1, false, true, false, &[0; 16], &left, 0, Bits8);
        // Each row constant; filtering blurs values but row 0..7 stay monotone-ish.
        for y in 0..8 {
            for x in 1..8 {
                assert_eq!(p[y * 8 + x], p[y * 8], "row {y} not constant");
            }
        }
    }

    #[test]
    fn luma_dc_no_neighbors_is_128() {
        assert_eq!(luma16x16_dc(false, false, &[0u8; 16], &[0; 16], Bits8), 128);
    }

    #[test]
    fn luma_dc_averages_neighbors() {
        let top = [100u8; 16];
        let left = [200u8; 16];
        // (1600 + 3200 + 16) >> 5 = 150
        assert_eq!(luma16x16_dc(true, true, &top, &left, Bits8), 150);
        assert_eq!(luma16x16_dc(true, false, &top, &left, Bits8), 100);
        assert_eq!(luma16x16_dc(false, true, &top, &left, Bits8), 200);
    }

    #[test]
    fn chroma_dc_unavailable_is_128() {
        let p = chroma8x8_dc(false, false, &[0u8; 8], &[0; 8], Bits8);
        assert!(p.iter().all(|&x| x == 128));
    }

    /// Plano 8×16 (4:2:2) contra las ecs. 8-144 a 8-149 escritas con `p[x, y]`, con un borde
    /// izquierdo no lineal para que un `yCF` o un factor de `c` equivocados cambien el resultado.
    #[test]
    fn croma_8x16_plano_sigue_8_144() {
        let top: [u8; 8] = [40, 47, 59, 61, 80, 85, 99, 120];
        let left: [u8; 16] = [
            30, 31, 35, 44, 50, 70, 71, 72, 90, 140, 141, 150, 152, 200, 201, 230,
        ];
        let esquina = 33u8;
        let p = |x: i32, y: i32| -> i32 {
            if x < 0 && y < 0 {
                i32::from(esquina)
            } else if y < 0 {
                i32::from(top[x as usize])
            } else {
                i32::from(left[y as usize])
            }
        };
        let h: i32 = (0..4)
            .map(|x| (x + 1) * (p(4 + x, -1) - p(2 - x, -1)))
            .sum();
        let v: i32 = (0..8)
            .map(|y| (y + 1) * (p(-1, 8 + y) - p(-1, 6 - y)))
            .sum();
        let a = 16 * (p(-1, 15) + p(7, -1));
        let b = (34 * h + 32) >> 6;
        let c = (5 * v + 32) >> 6;
        let pred = chroma8x16_pred(3, true, true, &top, &left, esquina, Bits8);
        for y in 0..16i32 {
            for x in 0..8i32 {
                let e = ((a + b * (x - 3) + c * (y - 7) + 16) >> 5).clamp(0, 255);
                assert_eq!(i32::from(pred[(y * 8 + x) as usize]), e, "x={x} y={y}");
            }
        }
    }

    /// DC 8×16 (cláusula 8.3.4.1): con los dos bordes, `(0, 0)` y los bloques con `xO` e `yO` > 0 promedian
    /// ambos; `(4, 0)` usa arriba y `(0, 4..12)` la izquierda. Sin izquierda, todos usan arriba.
    #[test]
    fn croma_8x16_dc_por_bloques() {
        let top: [u8; 8] = [10, 10, 10, 10, 50, 50, 50, 50];
        let mut left = [0u8; 16];
        for (y, l) in left.iter_mut().enumerate() {
            *l = 100 + 20 * (y / 4) as u8;
        }
        let pred = chroma8x16_pred(0, true, true, &top, &left, 0, Bits8);
        let bloque = |x0: usize, y0: usize| pred[y0 * 8 + x0];
        assert_eq!(u32::from(bloque(0, 0)), (40 + 400 + 4) >> 3);
        assert_eq!(bloque(4, 0), 50);
        for (y0, l) in [(4, 120u8), (8, 140), (12, 160)] {
            assert_eq!(bloque(0, y0), l, "y0={y0}");
            let ambos = ((200 + 4 * u32::from(l) + 4) >> 3) as u8;
            assert_eq!(bloque(4, y0), ambos, "y0={y0}");
        }
        let solo_arriba = chroma8x16_pred(0, true, false, &top, &left, 0, Bits8);
        for y0 in [0, 4, 8, 12] {
            assert_eq!(solo_arriba[y0 * 8], 10);
            assert_eq!(solo_arriba[y0 * 8 + 4], 50);
        }
        let ninguno = chroma8x16_pred(0, false, false, &top, &left, 0, Bits8);
        assert!(ninguno.iter().all(|&m| m == 128));
    }

    /// Horizontal y vertical 8×16: 16 filas.
    #[test]
    fn croma_8x16_horizontal_y_vertical() {
        let top: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let left: [u8; 16] = core::array::from_fn(|y| 20 + y as u8);
        let hor = chroma8x16_pred(1, true, true, &top, &left, 0, Bits8);
        let ver = chroma8x16_pred(2, true, true, &top, &left, 0, Bits8);
        for y in 0..16 {
            for x in 0..8 {
                assert_eq!(hor[y * 8 + x], left[y]);
                assert_eq!(ver[y * 8 + x], top[x]);
            }
        }
    }

    #[test]
    fn chroma_qp_mapping() {
        assert_eq!(chroma_qp(20), 20);
        assert_eq!(chroma_qp(30), 29);
        assert_eq!(chroma_qp(51), 39);
    }

    #[test]
    fn nc_derivation() {
        assert_eq!(nc_from_neighbors(Some(3), Some(4)), 4);
        assert_eq!(nc_from_neighbors(Some(5), None), 5);
        assert_eq!(nc_from_neighbors(None, None), 0);
    }

    #[test]
    fn intra4x4_vertical_copies_top() {
        let top = [10u8, 20, 30, 40, 0, 0, 0, 0];
        let p = intra4x4_pred(0, true, false, &top, &[0; 4], 0, Bits8);
        for y in 0..4 {
            assert_eq!(&p[y * 4..y * 4 + 4], &[10, 20, 30, 40]);
        }
    }

    #[test]
    fn intra4x4_horizontal_copies_left() {
        let left = [11u8, 22, 33, 44];
        let p = intra4x4_pred(1, false, true, &[0; 8], &left, 0, Bits8);
        for y in 0..4 {
            assert!(p[y * 4..y * 4 + 4].iter().all(|&v| v == left[y]));
        }
    }

    #[test]
    fn intra4x4_dc_averages() {
        let top = [10u8, 10, 10, 10, 0, 0, 0, 0];
        let left = [30u8, 30, 30, 30];
        // (40 + 120 + 4) >> 3 = 20
        let p = intra4x4_pred(2, true, true, &top, &left, 0, Bits8);
        assert!(p.iter().all(|&v| v == 20));
        // top only: (40 + 2) >> 2 = 10
        let p2 = intra4x4_pred(2, true, false, &top, &left, 0, Bits8);
        assert!(p2.iter().all(|&v| v == 10));
        // neither: 128
        let p3 = intra4x4_pred(2, false, false, &top, &left, 0, Bits8);
        assert!(p3.iter().all(|&v| v == 128));
    }
}
