//! Primitivas de codificación entrópica 4:2:2 (CAVLC y CABAC) para las barreras de 4:2:2.
//!
//! Implementa únicamente las piezas literales de UIT-T H.264 (V15, 08/2024) necesarias para
//! generar flujos sintéticos 4:2:2 (`ChromaArrayType = 2`) conformes y contrastables con JM 19.0:
//! - CAVLC Chroma DC 2×4 (`nC = -2`, tabla 9-5 contrastada con JM `vlc.c:840-843, 859-862`;
//!   `total_zeros` tabla 9-9b contrastada con JM `vlc.c:1102-1108, 1134-1140`; tabla 9-10).
//! - CABAC `ctxBlockCat = 3` con `maxNumCoeff = 8`, `ctxIdxInc = Min(levelListIdx / 2, 2)`
//!   (ec. 9-22), último coeficiente implícito en `idx = 7` y tope `c2 <= 3`
//!   (ec. 9-24), reutilizando [`super::cabac::Codificador`] sin modificarlo.
//! - Seguimiento de vecinos Chroma AC en rejilla `8×16` (cláusula 6.4.11.5 y cláusula 6.4.13.2 ec. 6-39).

use super::cabac::Codificador;
use crust_h264_common::cabac_tables::{LAST8X8, SIG8X8};
use crust_h264_common::cavlc;
use crust_h264_common::BitWriter;

/// Contextos CABAC (`ctxIdx`, tablas 9-34, 9-39, 9-40, 9-42 y 9-43 de la norma).
pub mod ctx {
    /// `mb_type` de corte I, primer bin (ctxIdxOffset 3).
    pub const MB_TYPE_I: usize = 3;
    /// `mb_type` `I_16x16` en corte I: `cbp_luma != 0`, `cbp_chroma != 0`, `== 2`, `pred_hi`, `lo`.
    pub const I16_LUMA: usize = 6;
    /// Véase [`I16_LUMA`].
    pub const I16_CROMA_NZ: usize = 7;
    /// Véase [`I16_LUMA`].
    pub const I16_CROMA_2: usize = 8;
    /// Véase [`I16_LUMA`].
    pub const I16_PRED_HI: usize = 9;
    /// Véase [`I16_LUMA`].
    pub const I16_PRED_LO: usize = 10;
    /// `mb_skip_flag` de corte P (ctxIdxOffset 11).
    pub const SKIP_P: usize = 11;
    /// `mb_type` de corte P (`S = 11`: `+3 = 14`, `+4 = 15`, `+5 = 16`, `+6 = 17`).
    pub const MB_TYPE_P_0: usize = 14;
    /// Véase [`MB_TYPE_P_0`].
    pub const MB_TYPE_P_1: usize = 15;
    /// Véase [`MB_TYPE_P_0`].
    pub const MB_TYPE_P_2: usize = 16;
    /// Véase [`MB_TYPE_P_0`].
    pub const MB_TYPE_P_INTRA: usize = 17;
    /// `mb_skip_flag` de corte B (ctxIdxOffset 24).
    pub const SKIP_B: usize = 24;
    /// `mb_type` de corte B (ctxIdxOffset 27; bins adicionales en `+3, +4, +5`).
    pub const MB_TYPE_B: usize = 27;
    /// `mvd_l*[][][0]` base (ctxIdxOffset 40).
    pub const MVD_X: usize = 40;
    /// `mvd_l*[][][1]` base (ctxIdxOffset 47).
    pub const MVD_Y: usize = 47;
    /// `mb_qp_delta` base (ctxIdxOffset 60; bin 1 en 62, bin >= 2 en 63).
    pub const QP_DELTA: usize = 60;
    /// `intra_chroma_pred_mode` base (ctxIdxOffset 64; bins 1..2 en 67).
    pub const CHROMA_PRED: usize = 64;
    /// `prev_intra4x4_pred_mode_flag` / `prev_intra8x8_pred_mode_flag` (ctxIdx 68).
    pub const PREV_INTRA_MODE: usize = 68;
    /// `coded_block_pattern` prefijo de luma (73) y sufijo de croma (77 y 81).
    pub const CBP_LUMA: usize = 73;
    /// Véase [`CBP_LUMA`].
    pub const CBP_CROMA_0: usize = 77;
    /// Véase [`CBP_LUMA`].
    pub const CBP_CROMA_1: usize = 81;
    /// `transform_size_8x8_flag` base (ctxIdxOffset 399, tabla 9-34).
    pub const TRANSFORM_8X8: usize = 399;
    /// `coded_block_flag` base de `ChromaDC` (`ctxBlockCat = 3`, 85 + 12 = 97).
    pub const CBF_CROMA_DC: usize = 97;
    /// `significant_coeff_flag` base de `ChromaDC` (105 + 44 = 149).
    pub const SIG_CROMA_DC: usize = 149;
    /// `last_significant_coeff_flag` base de `ChromaDC` (166 + 44 = 210).
    pub const LAST_CROMA_DC: usize = 210;
    /// `coeff_abs_level_minus1` bases `one` y `abs` de `ChromaDC` (227 + 30 = 257; +5 = 262).
    pub const ONE_CROMA_DC: usize = 257;
    /// Véase [`ONE_CROMA_DC`].
    pub const ABS_CROMA_DC: usize = 262;
    /// Bases de `Luma8x8` (`ctxBlockCat = 5`, tabla 9-34).
    pub const SIG_LUMA_8X8: usize = 402;
    /// Véase [`SIG_LUMA_8X8`].
    pub const LAST_LUMA_8X8: usize = 417;
    /// Véase [`SIG_LUMA_8X8`].
    pub const ONE_LUMA_8X8: usize = 426;
    /// Véase [`SIG_LUMA_8X8`].
    pub const ABS_LUMA_8X8: usize = 431;
}

/// Configuración de contextos CABAC para un bloque residual de 15 o 16 coeficientes.
#[derive(Clone, Copy)]
pub struct CtxBloque4x4 {
    /// Último índice del bloque (`15` para bloques de 16, `14` para AC de 15).
    pub max_pos: usize,
    /// `ctxIdxOffset` de `coded_block_flag`.
    pub cbf: usize,
    /// `ctxIdxOffset` de `significant_coeff_flag`.
    pub sig: usize,
    /// `ctxIdxOffset` de `last_significant_coeff_flag`.
    pub last: usize,
    /// `ctxIdxOffset` de `coeff_abs_level_minus1` (bin 0).
    pub one: usize,
    /// `ctxIdxOffset` de `coeff_abs_level_minus1` (bins > 0).
    pub abs: usize,
    /// Tope de `c2` (4 en `ctxBlockCat` 0, 1, 2 y 4; ec. 9-24).
    pub max_c2: usize,
}

/// Contextos de `Intra16x16DC` (`ctxBlockCat = 0`, tablas 9-34 y 9-40).
pub const CTX_I16_DC: CtxBloque4x4 = CtxBloque4x4 {
    max_pos: 15,
    cbf: 85,
    sig: 105,
    last: 166,
    one: 227,
    abs: 232,
    max_c2: 4,
};

/// Contextos de `Luma4x4` no-I16 (`ctxBlockCat = 2`, tablas 9-34 y 9-40).
pub const CTX_LUMA_4X4: CtxBloque4x4 = CtxBloque4x4 {
    max_pos: 15,
    cbf: 93,
    sig: 134,
    last: 195,
    one: 247,
    abs: 252,
    max_c2: 4,
};

/// Contextos de `ChromaAC` (`ctxBlockCat = 4`, tablas 9-34 y 9-40).
pub const CTX_CROMA_AC: CtxBloque4x4 = CtxBloque4x4 {
    max_pos: 14,
    cbf: 101,
    sig: 152,
    last: 213,
    one: 266,
    abs: 271,
    max_c2: 4,
};

/// Tope `numDecodAbsLevelGt1` en `ctxBlockCat = 3` (`Min(4 - 1, ...)`, ec. 9-24).
const MAX_C2_CROMA_DC: usize = 3;

// ============================================================================
// Tablas CAVLC para Chroma DC 4:2:2 (nC = -2, tablas 9-5, 9-9b y 9-10)
// ============================================================================

/// Longitudes de `coeff_token` para `nC = -2` (4:2:2 Chroma DC, indexado `[trailing_ones][tc]`).
/// Tabla 9-5, contrastada contra JM 19.0 `ldecod/src/vlc.c:840-843`.
#[rustfmt::skip]
const COEFF_TOKEN_422_LEN: [[u8; 9]; 4] = [
    [1, 7, 7, 9, 9, 10, 11, 12, 13],
    [0, 2, 7, 7, 9, 10, 11, 12, 12],
    [0, 0, 3, 7, 7,  9, 10, 11, 12],
    [0, 0, 0, 5, 6,  7,  7, 10, 11],
];

/// Códigos de `coeff_token` para `nC = -2` (indexado `[trailing_ones][tc]`).
/// Contrastados contra JM 19.0 `ldecod/src/vlc.c:859-862` (corrige errata).
#[rustfmt::skip]
const COEFF_TOKEN_422_BITS: [[u8; 9]; 4] = [
    [1, 15, 14,  7,  6, 7, 7, 7, 7],
    [0,  1, 13, 12,  5, 6, 6, 6, 5],
    [0,  0,  1, 11, 10, 4, 5, 5, 4],
    [0,  0,  0,  1,  1, 9, 8, 4, 4],
];

/// Longitudes de `total_zeros` para 4:2:2 Chroma DC (`maxNumCoeff = 8`, indexado `[tc - 1][tz]`).
/// Tabla 9-9(b), contrastada contra JM 19.0 `ldecod/src/vlc.c:1102-1108`.
#[rustfmt::skip]
const TOTAL_ZEROS_422_LEN: [[u8; 8]; 7] = [
    [1, 3, 3, 4, 4, 4, 5, 5],
    [3, 2, 3, 3, 3, 3, 3, 0],
    [3, 3, 2, 2, 3, 3, 0, 0],
    [3, 2, 2, 2, 3, 0, 0, 0],
    [2, 2, 2, 2, 0, 0, 0, 0],
    [2, 2, 1, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0],
];

/// Códigos de `total_zeros` para 4:2:2 Chroma DC (indexado `[tc - 1][tz]`).
/// Contrastados contra JM 19.0 `ldecod/src/vlc.c:1134-1140`.
#[rustfmt::skip]
const TOTAL_ZEROS_422_BITS: [[u8; 8]; 7] = [
    [1, 2, 3, 2, 3, 1, 1, 0],
    [0, 1, 1, 4, 5, 6, 7, 0],
    [0, 1, 1, 2, 6, 7, 0, 0],
    [6, 0, 1, 2, 7, 0, 0, 0],
    [0, 1, 2, 3, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
];

/// Longitudes de `run_before` para `zerosLeft = 1..=7` y `run = 0..=7` (tabla 9-10,
/// ). En bloques de 8 coeficientes `total_zeros <= 7`.
#[rustfmt::skip]
const RUN_BEFORE_LEN: [[u8; 8]; 7] = [
    [1, 1, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 0, 0, 0, 0, 0],
    [2, 2, 2, 2, 0, 0, 0, 0],
    [2, 2, 2, 3, 3, 0, 0, 0],
    [2, 2, 3, 3, 3, 3, 0, 0],
    [2, 3, 3, 3, 3, 3, 3, 0],
    [3, 3, 3, 3, 3, 3, 3, 4],
];

/// Códigos de `run_before` (tabla 9-10).
#[rustfmt::skip]
const RUN_BEFORE_BITS: [[u8; 8]; 7] = [
    [1, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0],
    [3, 2, 1, 0, 0, 0, 0, 0],
    [3, 2, 1, 1, 0, 0, 0, 0],
    [3, 2, 3, 2, 1, 0, 0, 0],
    [3, 0, 1, 3, 2, 5, 4, 0],
    [7, 6, 5, 4, 3, 2, 1, 1],
];

/// `coeff_token` de longitud fija (6 bits, tabla 9-5 col `8 <= nC`) para `tc=0`.
pub const COEFF_TOKEN_NC_GE_8_CERO: u32 = 0b000_011;
/// Anchura en bits de `coeff_token` cuando `nC >= 8` (tabla 9-5).
pub const BITS_COEFF_TOKEN_NC_GE_8: u32 = 6;

// ============================================================================
// Funciones auxiliares CAVLC (cláusula 9.2)
// ============================================================================

/// Codifica un nivel CAVLC (`level_prefix` + `level_suffix`, cláusula 9.2.2).
fn escribir_nivel_cavlc(w: &mut BitWriter, code: u32, suffix_length: u32) {
    if suffix_length == 0 {
        if code < 14 {
            w.write_bits(1, code + 1);
            return;
        }
        if code < 30 {
            w.write_bits((1u32 << 4) | (code - 14), 19);
            return;
        }
    } else {
        let prefix = code >> suffix_length;
        if prefix < 15 {
            let suffix = code & ((1u32 << suffix_length) - 1);
            w.write_bits((1u32 << suffix_length) | suffix, prefix + 1 + suffix_length);
            return;
        }
    }
    let base = if suffix_length == 0 {
        30
    } else {
        15u32 << suffix_length
    };
    let rem = code - base;
    if rem < 4_096 {
        w.write_bits(1, 16);
        w.write_bits(rem, 12);
        return;
    }
    let mut p = 16u32;
    while rem > (1u32 << (p - 2)) - 4_097 {
        p += 1;
    }
    w.write_bits(1, p + 1);
    w.write_bits(rem - ((1u32 << (p - 3)) - 4_096), p - 3);
}

/// Codifica un bloque `ChromaDC` 2×4 (8 coeficientes en orden de escaneo ec. 8-305) en CAVLC
/// (`nC = -2`, cláusula 7.3.5.3.2 y cláusula 9.2). Devuelve `TotalCoeff`.
pub fn escribir_croma_dc_422_cavlc(w: &mut BitWriter, coeffs: &[i32; 8]) -> usize {
    let mut levels_hi_lo = [0i32; 8];
    let mut run_val = [0usize; 8];
    let mut total_coeff = 0usize;
    let mut total_zeros = 0usize;

    let mut idx: isize = 7;
    while idx >= 0 && coeffs[idx as usize] == 0 {
        idx -= 1;
    }
    while idx >= 0 {
        levels_hi_lo[total_coeff] = coeffs[idx as usize];
        idx -= 1;
        let mut zeros = 0usize;
        while idx >= 0 && coeffs[idx as usize] == 0 {
            zeros += 1;
            idx -= 1;
        }
        total_zeros += zeros;
        run_val[total_coeff] = zeros;
        total_coeff += 1;
    }

    let mut trailing_ones = 0usize;
    for &lv in &levels_hi_lo[..total_coeff] {
        if lv.unsigned_abs() == 1 && trailing_ones < 3 {
            trailing_ones += 1;
        } else {
            break;
        }
    }

    let ct_len = COEFF_TOKEN_422_LEN[trailing_ones][total_coeff];
    let ct_bits = COEFF_TOKEN_422_BITS[trailing_ones][total_coeff];
    debug_assert!(ct_len > 0, "entrada coeff_token nC=-2 inexistente");
    w.write_bits(u32::from(ct_bits), u32::from(ct_len));
    if total_coeff == 0 {
        return 0;
    }

    for &lv in &levels_hi_lo[..trailing_ones] {
        w.write_bit(lv < 0);
    }

    let mut suffix_length = 0u32; // total_coeff <= 8 <= 10
    for (k, &lv) in levels_hi_lo[..total_coeff]
        .iter()
        .enumerate()
        .skip(trailing_ones)
    {
        let mut code = if lv > 0 {
            u32::try_from((i64::from(lv) << 1) - 2).expect("lv > 0")
        } else {
            u32::try_from((-i64::from(lv) << 1) - 1).expect("lv < 0")
        };
        if k == trailing_ones && trailing_ones < 3 {
            code -= 2;
        }
        escribir_nivel_cavlc(w, code, suffix_length);
        if suffix_length == 0 {
            suffix_length = 1;
        }
        if lv.unsigned_abs() > (3u32 << (suffix_length - 1)) && suffix_length < 6 {
            suffix_length += 1;
        }
    }

    if total_coeff < 8 {
        let tz_len = TOTAL_ZEROS_422_LEN[total_coeff - 1][total_zeros];
        let tz_bits = TOTAL_ZEROS_422_BITS[total_coeff - 1][total_zeros];
        debug_assert!(tz_len > 0, "entrada total_zeros 4:2:2 inexistente");
        w.write_bits(u32::from(tz_bits), u32::from(tz_len));
    }

    let mut zeros_left = total_zeros;
    for &run in &run_val[..total_coeff - 1] {
        if zeros_left == 0 {
            break;
        }
        let fila = zeros_left.min(7) - 1;
        let rl = RUN_BEFORE_LEN[fila][run];
        let rb = RUN_BEFORE_BITS[fila][run];
        debug_assert!(rl > 0, "entrada run_before inexistente");
        w.write_bits(u32::from(rb), u32::from(rl));
        zeros_left -= run;
    }
    total_coeff
}

/// Codifica un bloque luma 8×8 en CAVLC como cuatro subbloques intercalados de 16 coeficientes
/// (`blk[k] = scan8[4 * k + sub]`, cláusula 7.3.5.3.2).
pub fn escribir_luma_8x8_cavlc(w: &mut BitWriter, scan8: &[i32; 64], nc_sub: [i32; 4]) {
    for (sub, &nc) in nc_sub.iter().enumerate() {
        let mut blk = [0i32; 16];
        for (k, slot) in blk.iter_mut().enumerate() {
            *slot = scan8[4 * k + sub];
        }
        cavlc::encode_residual_block(w, &blk, 16, nc);
    }
}

/// Escribe las muestras de un `I_PCM` 4:2:2 empaquetadas a `bits_luma` y `bits_croma` bits por
/// muestra (cláusula 7.3.5; ec. 7-7).
pub fn escribir_muestras_pcm(
    w: &mut BitWriter,
    bits_luma: u8,
    bits_croma: u8,
    y: &[u16],
    u: &[u16],
    v: &[u16],
) {
    debug_assert_eq!(y.len(), 256);
    debug_assert_eq!(u.len(), 128);
    debug_assert_eq!(v.len(), 128);
    w.align_zero();
    for &m in y {
        w.write_bits(u32::from(m), u32::from(bits_luma));
    }
    for &m in u {
        w.write_bits(u32::from(m), u32::from(bits_croma));
    }
    for &m in v {
        w.write_bits(u32::from(m), u32::from(bits_croma));
    }
}

/// Empaqueta un `I_PCM` 4:2:2 en un vector de octetos alineado a byte para CABAC (cláusula 9.3.1.2,
/// ). Con 4:2:2 `RawMbBits = 256*BitDepthY + 256*BitDepthC`, siempre
/// múltiplo de 8.
pub fn empaquetar_pcm_bytes(
    bits_luma: u8,
    bits_croma: u8,
    y: &[u16],
    u: &[u16],
    v: &[u16],
) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_muestras_pcm(&mut w, bits_luma, bits_croma, y, u, v);
    assert!(
        w.is_byte_aligned(),
        "RawMbBits 4:2:2 siempre es múltiplo de 8"
    );
    w.into_bytes()
}

// ============================================================================
// Funciones auxiliares CABAC (cláusula 9.3)
// ============================================================================

/// `mb_type` `I_16x16` en un corte I (tablas 9-36 y 9-39).
/// `inc = condTermFlagA + condTermFlagB` (cada uno `1` si ese vecino es `I_16x16` o `I_PCM`).
pub fn cabac_mb_type_i16(
    c: &mut Codificador,
    inc: usize,
    cbp_luma_15: bool,
    cbp_chroma: u32,
    modo_pred: u32,
) {
    c.decision(ctx::MB_TYPE_I + inc, 1);
    c.terminacion_0();
    c.decision(ctx::I16_LUMA, u8::from(cbp_luma_15));
    match cbp_chroma {
        0 => c.decision(ctx::I16_CROMA_NZ, 0),
        1 => {
            c.decision(ctx::I16_CROMA_NZ, 1);
            c.decision(ctx::I16_CROMA_2, 0);
        }
        2 => {
            c.decision(ctx::I16_CROMA_NZ, 1);
            c.decision(ctx::I16_CROMA_2, 1);
        }
        _ => unreachable!("cbp_chroma solo toma valores 0, 1 o 2"),
    }
    c.decision(ctx::I16_PRED_HI, ((modo_pred >> 1) & 1) as u8);
    c.decision(ctx::I16_PRED_LO, (modo_pred & 1) as u8);
}

/// `mb_type` `I_NxN` (`I_4x4` o `I_8x8`) en un corte I (`bin 0 = 0`, tabla 9-36).
pub fn cabac_mb_type_i_nxn(c: &mut Codificador, inc: usize) {
    c.decision(ctx::MB_TYPE_I + inc, 0);
}

/// `mb_type` `P_L0_16x16` en un corte P (`0 0 0` en ctx `14, 15, 16`, tabla 9-36).
pub fn cabac_mb_type_p_l0_16x16(c: &mut Codificador) {
    c.decision(ctx::MB_TYPE_P_0, 0);
    c.decision(ctx::MB_TYPE_P_1, 0);
    c.decision(ctx::MB_TYPE_P_2, 0);
}

/// Prefijo `mb_type` de `I_PCM` en un corte P (`1` en ctx 14, `1` en ctx 17; el llamador cierra
/// con `terminar()`, tabla 9-36).
pub fn cabac_mb_type_p_ipcm_prefijo(c: &mut Codificador) {
    c.decision(ctx::MB_TYPE_P_0, 1);
    c.decision(ctx::MB_TYPE_P_INTRA, 1);
}

/// `mb_type` `B_Bi_16x16` (`mb_type = 3`, tabla 9-36) en un corte B sin vecinos.
pub fn cabac_mb_type_b_bi_16x16(c: &mut Codificador, inc: usize) {
    c.decision(ctx::MB_TYPE_B + inc, 1);
    c.decision(ctx::MB_TYPE_B + 3, 1);
    c.decision(ctx::MB_TYPE_B + 4, 0);
    for _ in 0..3 {
        c.decision(ctx::MB_TYPE_B + 5, 0);
    }
}

/// `transform_size_8x8_flag` en CABAC (`ctxIdx = 399 + a + b`, tabla 9-34).
pub fn cabac_transform_size_8x8(c: &mut Codificador, inc: usize, valor: bool) {
    c.decision(ctx::TRANSFORM_8X8 + inc, u8::from(valor));
}

/// `prev_intra4x4/8x8_pred_mode_flag = 1` (usa el modo predicho, `ctxIdx = 68`).
pub fn cabac_intra_pred_mode_prev(c: &mut Codificador) {
    c.decision(ctx::PREV_INTRA_MODE, 1);
}

/// `intra_chroma_pred_mode` en CABAC (cláusula 9.3.2.2, `ctxIdxOffset = 64`).
pub fn cabac_intra_chroma_pred_mode(c: &mut Codificador, inc: usize, modo: u32) {
    match modo {
        0 => c.decision(ctx::CHROMA_PRED + inc, 0),
        1 => {
            c.decision(ctx::CHROMA_PRED + inc, 1);
            c.decision(ctx::CHROMA_PRED + 3, 0);
        }
        2 => {
            c.decision(ctx::CHROMA_PRED + inc, 1);
            c.decision(ctx::CHROMA_PRED + 3, 1);
            c.decision(ctx::CHROMA_PRED + 3, 0);
        }
        3 => {
            c.decision(ctx::CHROMA_PRED + inc, 1);
            c.decision(ctx::CHROMA_PRED + 3, 1);
            c.decision(ctx::CHROMA_PRED + 3, 1);
        }
        _ => unreachable!("intra_chroma_pred_mode solo toma valores 0..=3"),
    }
}

/// `mb_qp_delta` en CABAC (cláusula 9.3.2.7, tabla 9-3).
pub fn cabac_mb_qp_delta(c: &mut Codificador, delta: i32, previo_no_cero: bool) {
    let inc = usize::from(previo_no_cero);
    let mapped = if delta == 0 {
        0u32
    } else if delta > 0 {
        u32::try_from(2 * delta - 1).expect("delta > 0")
    } else {
        u32::try_from(-2 * delta).expect("delta < 0")
    };
    if mapped == 0 {
        c.decision(ctx::QP_DELTA + inc, 0);
        return;
    }
    c.decision(ctx::QP_DELTA + inc, 1);
    if mapped == 1 {
        c.decision(ctx::QP_DELTA + 2, 0);
        return;
    }
    c.decision(ctx::QP_DELTA + 2, 1);
    for _ in 0..(mapped - 2) {
        c.decision(ctx::QP_DELTA + 3, 1);
    }
    c.decision(ctx::QP_DELTA + 3, 0);
}

/// `coded_block_pattern` completo en CABAC para 4:2:2 (luma + croma, cláusula 9.3.2.6 y cláusula 9.3.3.1.1.4).
pub fn cabac_cbp_422(c: &mut Codificador, top: Option<u8>, left: Option<u8>, cbp: u32) {
    let tz = top.map_or(0u32, |v| !u32::from(v) & 0xF);
    let lz = left.map_or(0u32, |v| !u32::from(v) & 0xF);
    let tc = top.map_or(0u32, |v| u32::from(v >> 4));
    let lc = left.map_or(0u32, |v| u32::from(v >> 4));

    let b0 = cbp & 1;
    let b1 = (cbp >> 1) & 1;
    let b2 = (cbp >> 2) & 1;
    let b3 = (cbp >> 3) & 1;

    c.decision(
        ctx::CBP_LUMA + (((lz >> 1) & 1) + (((tz >> 2) & 1) << 1)) as usize,
        b0 as u8,
    );
    c.decision(
        ctx::CBP_LUMA + ((b0 ^ 1) + (((tz >> 3) & 1) << 1)) as usize,
        b1 as u8,
    );
    c.decision(
        ctx::CBP_LUMA + (((lz >> 3) & 1) + ((b0 ^ 1) << 1)) as usize,
        b2 as u8,
    );
    c.decision(
        ctx::CBP_LUMA + ((b2 ^ 1) + ((b1 ^ 1) << 1)) as usize,
        b3 as u8,
    );

    let cbp_croma = cbp >> 4;
    let inc0 = usize::from(lc != 0) + 2 * usize::from(tc != 0);
    if cbp_croma == 0 {
        c.decision(ctx::CBP_CROMA_0 + inc0, 0);
    } else {
        c.decision(ctx::CBP_CROMA_0 + inc0, 1);
        let inc1 = usize::from(lc == 2) + 2 * usize::from(tc == 2);
        c.decision(ctx::CBP_CROMA_1 + inc1, u8::from(cbp_croma == 2));
    }
}

/// Sufijo Exp-Golomb de orden `k` en modo bypass (cláusula 9.3.2.3).
fn cabac_eg_bypass(c: &mut Codificador, mut rem: u32, mut k: u32) {
    while rem >= (1u32 << k) {
        c.bypass(1);
        rem -= 1u32 << k;
        k += 1;
    }
    c.bypass(0);
    for bit_idx in (0..k).rev() {
        c.bypass(((rem >> bit_idx) & 1) as u8);
    }
}

/// Una componente `mvd_l*` completa (UEG3 con sufijo EG3 bypass, cláusula 9.3.2.3 y cláusula 9.3.3.1.1.7).
pub fn cabac_mvd_comp(c: &mut Codificador, base: usize, inc0: usize, valor: i32) {
    if valor == 0 {
        c.decision(base + inc0, 0);
        return;
    }
    let mag = valor.unsigned_abs();
    c.decision(base + inc0, 1);
    let ctx_pref = [base + 3, base + 4, base + 5, base + 6];
    if mag < 9 {
        for paso in 1..mag {
            let idx = (paso as usize - 1).min(3);
            c.decision(ctx_pref[idx], 1);
        }
        let fin = (mag as usize - 1).min(3);
        c.decision(ctx_pref[fin], 0);
    } else {
        for paso in 0..8usize {
            c.decision(ctx_pref[paso.min(3)], 1);
        }
        cabac_eg_bypass(c, mag - 9, 3);
    }
    c.bypass(u8::from(valor < 0));
}

/// `coeff_abs_level_minus1` + signo para un coeficiente no nulo (cláusula 9.3.2.4 y cláusula 9.3.3.1.3 ec. 9-24).
fn cabac_nivel_bloque(
    c: &mut Codificador,
    val: i32,
    base_one: usize,
    base_abs: usize,
    c1: &mut usize,
    c2: &mut usize,
    max_c2: usize,
) {
    let mag = val.unsigned_abs();
    debug_assert!(mag >= 1);
    if mag == 1 {
        c.decision(base_one + *c1, 0);
        if *c1 != 0 {
            *c1 = (*c1 + 1).min(4);
        }
    } else {
        c.decision(base_one + *c1, 1);
        let rem = mag - 2;
        if rem < 13 {
            for _ in 0..rem {
                c.decision(base_abs + *c2, 1);
            }
            c.decision(base_abs + *c2, 0);
        } else {
            for _ in 0..13 {
                c.decision(base_abs + *c2, 1);
            }
            cabac_eg_bypass(c, rem - 13, 0);
        }
        *c2 = (*c2 + 1).min(max_c2);
        *c1 = 0;
    }
    c.bypass(u8::from(val < 0));
}

/// Bloque `ChromaDC` 4:2:2 (`ctxBlockCat = 3`, `maxNumCoeff = 8`, cláusula 9.3.3.1.3 ec. 9-22
/// , último coeficiente implícito en `idx = 7`, tope `c2 <= 3` ec. 9-24
/// ). Devuelve si el bloque tiene algún coeficiente no nulo (`cbf`).
pub fn cabac_bloque_croma_dc_422(
    c: &mut Codificador,
    coeffs: &[i32; 8],
    na: bool,
    nb: bool,
) -> bool {
    let ctx_cbf = ctx::CBF_CROMA_DC + usize::from(na) + 2 * usize::from(nb);
    let Some(ultimo) = coeffs.iter().rposition(|&v| v != 0) else {
        c.decision(ctx_cbf, 0);
        return false;
    };
    c.decision(ctx_cbf, 1);

    for (i, &v) in coeffs.iter().enumerate().take(7) {
        // ec. 9-22: ctxIdxInc = Min(levelListIdx / NumC8x8, 2), NumC8x8 = 2.
        let inc = (i / 2).min(2);
        if v != 0 {
            c.decision(ctx::SIG_CROMA_DC + inc, 1);
            let es_ultimo = i == ultimo;
            c.decision(ctx::LAST_CROMA_DC + inc, u8::from(es_ultimo));
            if es_ultimo {
                break;
            }
        } else {
            c.decision(ctx::SIG_CROMA_DC + inc, 0);
        }
    }

    let (mut c1, mut c2) = (1usize, 0usize);
    for &v in coeffs[..=ultimo].iter().rev() {
        if v != 0 {
            cabac_nivel_bloque(
                c,
                v,
                ctx::ONE_CROMA_DC,
                ctx::ABS_CROMA_DC,
                &mut c1,
                &mut c2,
                MAX_C2_CROMA_DC,
            );
        }
    }
    true
}

/// Bloque residual 4×4 o AC en CABAC (`Intra16x16DC`, `Luma4x4` o `ChromaAC`, cláusula 9.3.3).
pub fn cabac_bloque_4x4(
    c: &mut Codificador,
    coeffs: &[i32],
    cfg: CtxBloque4x4,
    na: bool,
    nb: bool,
) -> bool {
    debug_assert_eq!(coeffs.len(), cfg.max_pos + 1);
    let ctx_cbf = cfg.cbf + usize::from(na) + 2 * usize::from(nb);
    let Some(ultimo) = coeffs.iter().rposition(|&v| v != 0) else {
        c.decision(ctx_cbf, 0);
        return false;
    };
    c.decision(ctx_cbf, 1);

    for (i, &v) in coeffs.iter().enumerate().take(cfg.max_pos) {
        if v != 0 {
            c.decision(cfg.sig + i, 1);
            let es_ultimo = i == ultimo;
            c.decision(cfg.last + i, u8::from(es_ultimo));
            if es_ultimo {
                break;
            }
        } else {
            c.decision(cfg.sig + i, 0);
        }
    }

    let (mut c1, mut c2) = (1usize, 0usize);
    for &v in coeffs[..=ultimo].iter().rev() {
        if v != 0 {
            cabac_nivel_bloque(c, v, cfg.one, cfg.abs, &mut c1, &mut c2, cfg.max_c2);
        }
    }
    true
}

/// Bloque residual `Luma8x8` en CABAC (`ctxBlockCat = 5`, sin `coded_block_flag`, tabla 9-43).
pub fn cabac_bloque_luma_8x8(c: &mut Codificador, coeffs: &[i32; 64]) {
    let ultimo = coeffs
        .iter()
        .rposition(|&v| v != 0)
        .expect("bloque 8x8 codificado en CBP debe tener al menos un coeficiente no nulo");
    for (i, &v) in coeffs.iter().enumerate().take(63) {
        let sig_inc = usize::from(SIG8X8[i]);
        let last_inc = usize::from(LAST8X8[i]);
        if v != 0 {
            c.decision(ctx::SIG_LUMA_8X8 + sig_inc, 1);
            let es_ultimo = i == ultimo;
            c.decision(ctx::LAST_LUMA_8X8 + last_inc, u8::from(es_ultimo));
            if es_ultimo {
                break;
            }
        } else {
            c.decision(ctx::SIG_LUMA_8X8 + sig_inc, 0);
        }
    }
    let (mut c1, mut c2) = (1usize, 0usize);
    for &v in coeffs[..=ultimo].iter().rev() {
        if v != 0 {
            cabac_nivel_bloque(
                c,
                v,
                ctx::ONE_LUMA_8X8,
                ctx::ABS_LUMA_8X8,
                &mut c1,
                &mut c2,
                4,
            );
        }
    }
}

// ============================================================================
// Rejilla de vecinos Chroma AC 4:2:2 (8×16, 2×4 bloques 4×4 por MB)
// ============================================================================

/// Rastreador de `TotalCoeff` de bloques `ChromaAC` en rejilla `8×16` (`2×4` bloques por MB)
/// para derivar `nC` en CAVLC (cláusula 9.2.1 y cláusula 6.4.11.5) y `(na, nb)` en CABAC (cláusula 9.3.3.1.1.9 y cláusula 6.4.13.2).
pub struct RejillaCromaAc422 {
    mb_w: usize,
    nnz: [Vec<u8>; 2],
    disponible: Vec<bool>,
}

impl RejillaCromaAc422 {
    /// Crea una rejilla vacía para un cuadro de `mb_w × mb_h` macrobloques.
    pub fn nueva(mb_w: usize, mb_h: usize) -> Self {
        let celdas = (mb_w * 2) * (mb_h * 4);
        Self {
            mb_w,
            nnz: [vec![0u8; celdas], vec![0u8; celdas]],
            disponible: vec![false; mb_w * mb_h],
        }
    }

    /// Registra un `I_PCM` en `(mb_x, mb_y)`: fija `nN = 16` en los 8 bloques de Cb y Cr (cláusula 9.2.1,
    /// ).
    pub fn marcar_ipcm(&mut self, mb_x: usize, mb_y: usize) {
        for plano in 0..2 {
            for idx in 0..8 {
                self.fijar_bloque(plano, mb_x, mb_y, idx, 16);
            }
        }
        self.disponible[mb_y * self.mb_w + mb_x] = true;
    }

    /// Fija `TotalCoeff` del bloque `chroma4x4BlkIdx = idx` (`0..8`) en `(mb_x, mb_y)`.
    pub fn fijar_bloque(&mut self, plano: usize, mb_x: usize, mb_y: usize, idx: usize, total: u8) {
        let w2 = self.mb_w * 2;
        let bx = mb_x * 2 + (idx & 1);
        let by = mb_y * 4 + (idx >> 1);
        self.nnz[plano][by * w2 + bx] = total;
    }

    /// Marca `(mb_x, mb_y)` como disponible para macrobloques posteriores del mismo corte.
    pub fn marcar_disponible(&mut self, mb_x: usize, mb_y: usize) {
        self.disponible[mb_y * self.mb_w + mb_x] = true;
    }

    /// Devuelve `(vecino_izq, vecino_sup)` como `Option<u8>` según cláusula 6.4.11.5 y cláusula 6.4.13.2 ec. 6-39.
    fn vecinos(
        &self,
        plano: usize,
        mb_x: usize,
        mb_y: usize,
        idx: usize,
    ) -> (Option<u8>, Option<u8>) {
        let w2 = self.mb_w * 2;
        let lx = idx & 1;
        let ly = idx >> 1;
        let bx = mb_x * 2 + lx;
        let by = mb_y * 4 + ly;

        let izq = if lx > 0 || (mb_x > 0 && self.disponible[mb_y * self.mb_w + (mb_x - 1)]) {
            Some(self.nnz[plano][by * w2 + (bx - 1)])
        } else {
            None
        };

        let sup = if ly > 0 || (mb_y > 0 && self.disponible[(mb_y - 1) * self.mb_w + mb_x]) {
            Some(self.nnz[plano][(by - 1) * w2 + bx])
        } else {
            None
        };

        (izq, sup)
    }

    /// `nC` CAVLC de un bloque `ChromaAC` 4:2:2 (cláusula 9.2.1).
    pub fn nc_cavlc(&self, plano: usize, mb_x: usize, mb_y: usize, idx: usize) -> i32 {
        match self.vecinos(plano, mb_x, mb_y, idx) {
            (Some(a), Some(b)) => (i32::from(a) + i32::from(b) + 1) >> 1,
            (Some(a), None) => i32::from(a),
            (None, Some(b)) => i32::from(b),
            (None, None) => 0,
        }
    }

    /// `(condTermFlagA, condTermFlagB)` CABAC de un bloque `ChromaAC` 4:2:2 (cláusula 9.3.3.1.1.9).
    pub fn cbf_cabac(
        &self,
        plano: usize,
        mb_x: usize,
        mb_y: usize,
        idx: usize,
        intra: bool,
    ) -> (bool, bool) {
        let (izq, sup) = self.vecinos(plano, mb_x, mb_y, idx);
        (izq.map_or(intra, |n| n != 0), sup.map_or(intra, |n| n != 0))
    }
}
