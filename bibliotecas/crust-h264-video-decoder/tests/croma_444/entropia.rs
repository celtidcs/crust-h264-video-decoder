//! Primitivas de codificación entrópica 4:4:4 (CAVLC y CABAC) para las barreras de 4:4:4.
//!
//! Implementa de forma literal las piezas de UIT-T H.264 (V15, 08/2024) necesarias para generar
//! flujos sintéticos 4:4:4 (`ChromaArrayType = 3` y `separate_colour_plane_flag = 1`):
//! - Codificador aritmético CABAC de **1024 contextos** (`ctxIdx 0..1023`), inicializando
//!   `0..459` desde `crust_h264_common::cabac_tables::CTX_INIT` y `460..1023` (tablas 9-25 a
//!   9-33) por su mapeo espejo exacto (verificado 564/564 contra la norma
//!   y JM 19.0 `lcommon/inc/ctx_tables.h`).
//! - Bloques CABAC `ctxBlockCat = 0..2, 5..13`, incluyendo `coded_block_flag` en bloques 8×8
//!   (`ctxIdx 1012..1023`, tabla 9-33) solo cuando `ChromaArrayType == 3` (cláusula 7.3.5.3.3,
//!   ).
//! - `coded_block_pattern` sin sufijo de croma en CAVLC (tabla 9-4(b))
//!   y en CABAC (cláusula 9.3.2.6).
//! - Intercalado de 4 sub-bloques 4×4 en CAVLC 8×8 (`level8x8[4*i + i4x4]`, cláusula 7.3.5.3.1,
//!   ).

use crust_h264_common::cabac_tables::{CTX_INIT, LAST8X8, RANGE_LPS, SIG8X8, STATE_TRANS};
use crust_h264_common::cavlc;
use crust_h264_common::BitWriter;

/// Modelo de inicialización de los cortes I (tablas 9-12 a 9-33, columna I).
pub const MODELO_I: usize = 0;

/// `codIRange` inicial del codificador CABAC (cláusula 9.3.4.1).
const RANGO_INICIAL: u32 = 510;

/// Número total de contextos CABAC en H.264 con 4:4:4 (`ctxIdx 0..=1023`, tabla 9-11).
const TOTAL_CONTEXTOS_444: usize = 1024;

/// Tabla 9-4(b): `codeNum -> coded_block_pattern` para `Intra_4x4/8x8`
/// con `ChromaArrayType == 0` o `3`.
const CBP_INTRA_SIN_CROMA: [u8; 16] = [15, 0, 7, 11, 13, 14, 3, 5, 10, 12, 1, 2, 4, 8, 6, 9];

/// Tabla 9-4(b): `codeNum -> coded_block_pattern` para `Inter` con
/// `ChromaArrayType == 0` o `3`.
const CBP_INTER_SIN_CROMA: [u8; 16] = [0, 1, 2, 4, 8, 3, 5, 10, 12, 15, 7, 11, 13, 14, 6, 9];

/// Contextos CABAC base (`ctxIdx`, tablas 9-34, 9-39, 9-40, 9-42 y 9-43 de la norma).
pub mod ctx {
    /// `mb_type` de corte I, primer bin (`ctxIdxOffset = 3`).
    pub const MB_TYPE_I: usize = 3;
    /// `mb_type` `I_16x16` en corte I: `cbp_luma != 0`, `cbp_chroma != 0`, `pred_hi`, `pred_lo`.
    pub const I16_LUMA: usize = 6;
    /// Véase [`I16_LUMA`].
    pub const I16_CROMA_NZ: usize = 7;
    /// Véase [`I16_LUMA`].
    pub const I16_PRED_HI: usize = 9;
    /// Véase [`I16_LUMA`].
    pub const I16_PRED_LO: usize = 10;
    /// `mb_skip_flag` de corte P (`ctxIdxOffset = 11`).
    pub const SKIP_P: usize = 11;
    /// `mb_type` de corte P (`S = 11`: `+3 = 14`, `+4 = 15`, `+5 = 16`, `+6 = 17`).
    pub const MB_TYPE_P_0: usize = 14;
    /// Véase [`MB_TYPE_P_0`].
    pub const MB_TYPE_P_1: usize = 15;
    /// Véase [`MB_TYPE_P_0`].
    pub const MB_TYPE_P_2: usize = 16;
    /// Véase [`MB_TYPE_P_0`].
    pub const MB_TYPE_P_INTRA: usize = 17;
    /// `mb_skip_flag` de corte B (`ctxIdxOffset = 24`).
    pub const SKIP_B: usize = 24;
    /// `mb_type` de corte B (`ctxIdxOffset = 27`).
    pub const MB_TYPE_B: usize = 27;
    /// `mvd_l*[][][0]` base (`ctxIdxOffset = 40`).
    pub const MVD_X: usize = 40;
    /// `mvd_l*[][][1]` base (`ctxIdxOffset = 47`).
    pub const MVD_Y: usize = 47;
    /// `mb_qp_delta` base (`ctxIdxOffset = 60`).
    pub const QP_DELTA: usize = 60;
    /// `prev_intra4x4_pred_mode_flag` / `prev_intra8x8_pred_mode_flag` (`ctxIdx = 68`).
    pub const PREV_INTRA_MODE: usize = 68;
    /// `rem_intra4x4_pred_mode` / `rem_intra8x8_pred_mode` (`ctxIdx = 69`, tabla 9-34).
    pub const REM_INTRA_MODE: usize = 69;
    /// `coded_block_pattern` prefijo de luma (`ctxIdxOffset = 73`).
    pub const CBP_LUMA: usize = 73;
    /// `transform_size_8x8_flag` base (`ctxIdxOffset = 399`, tabla 9-34).
    pub const TRANSFORM_8X8: usize = 399;
}

/// Índice espejo en `0..459` para inicializar `(m, n)` de cualquier `ctxIdx` en `0..1023`
/// (tablas 9-25 a 9-33; verificado 564/564 contra JM 19.0 `ctx_tables.h`).
const fn origen_espejo_444(idx: usize) -> usize {
    match idx {
        0..=459 => idx,
        460..=471 => 85 + (idx - 460),
        472..=483 => 85 + (idx - 472),
        484..=527 => 105 + (idx - 484),
        528..=571 => 105 + (idx - 528),
        572..=615 => 166 + (idx - 572),
        616..=659 => 166 + (idx - 616),
        660..=674 => 402 + (idx - 660),
        675..=689 => 436 + (idx - 675),
        690..=698 => 417 + (idx - 690),
        699..=707 => 451 + (idx - 699),
        708..=717 => 426 + (idx - 708),
        718..=732 => 402 + (idx - 718),
        733..=747 => 436 + (idx - 733),
        748..=756 => 417 + (idx - 748),
        757..=765 => 451 + (idx - 757),
        766..=775 => 426 + (idx - 766),
        776..=819 => 277 + (idx - 776),
        820..=863 => 277 + (idx - 820),
        864..=907 => 338 + (idx - 864),
        908..=951 => 338 + (idx - 908),
        952..=981 => 227 + (idx - 952),
        982..=1011 => 227 + (idx - 982),
        1012..=1023 => 93 + ((idx - 1012) & 3),
        _ => 0,
    }
}

/// Codificador aritmético CABAC de 1024 contextos (cláusula 9.3.4.2 a cláusula 9.3.4.5, con `ctxIdx 460..1023`).
pub struct Codificador444 {
    low: u32,
    range: u32,
    pendientes: u32,
    primero: bool,
    bits: Vec<u8>,
    contextos: Vec<(u8, u8)>,
}

impl Codificador444 {
    /// Inicializa los 1024 contextos (cláusula 9.3.1.1 ec. 9-5) con `SliceQPY = qp` y `modelo`
    /// ([`MODELO_I`] o `cabac_init_idc + 1`), y el motor aritmético (cláusula 9.3.4.1).
    pub fn nuevo(qp: i32, modelo: usize) -> Self {
        let qp_acotado = qp.clamp(0, 51);
        let contextos = (0..TOTAL_CONTEXTOS_444)
            .map(|idx| {
                let (m, n) = CTX_INIT[origen_espejo_444(idx)][modelo];
                let pre = (((i32::from(m) * qp_acotado) >> 4) + i32::from(n)).clamp(1, 126);
                if pre <= 63 {
                    ((63 - pre) as u8, 0)
                } else {
                    ((pre - 64) as u8, 1)
                }
            })
            .collect();
        Self {
            low: 0,
            range: RANGO_INICIAL,
            pendientes: 0,
            primero: true,
            bits: Vec::new(),
            contextos,
        }
    }

    /// Reinicia el motor aritmético conservando los contextos (cláusula 9.3.1.2, tras `I_PCM`).
    pub fn reiniciar_motor(&mut self) {
        self.low = 0;
        self.range = RANGO_INICIAL;
        self.pendientes = 0;
        self.primero = true;
        self.bits.clear();
    }

    /// `PutBit` (cláusula 9.3.4.2, figura 9-8).
    fn poner_bit(&mut self, b: u8) {
        if self.primero {
            self.primero = false;
        } else {
            self.bits.push(b);
        }
        while self.pendientes > 0 {
            self.bits.push(1 - b);
            self.pendientes -= 1;
        }
    }

    /// `RenormE` (cláusula 9.3.4.3, figura 9-7).
    fn renormalizar(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.poner_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.poner_bit(1);
            } else {
                self.low -= 256;
                self.pendientes += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    /// `EncodeDecision` (cláusula 9.3.4.2, figura 9-6) del bin `bin` sobre `ctx`.
    pub fn decision(&mut self, ctx: usize, bin: u8) {
        let (estado, mps) = self.contextos[ctx];
        let lps = u32::from(RANGE_LPS[usize::from(estado)][((self.range >> 6) & 3) as usize]);
        self.range -= lps;
        if bin == mps {
            self.contextos[ctx].0 = STATE_TRANS[usize::from(estado)][1];
        } else {
            self.low += self.range;
            self.range = lps;
            let nuevo_mps = if estado == 0 { 1 - mps } else { mps };
            self.contextos[ctx] = (STATE_TRANS[usize::from(estado)][0], nuevo_mps);
        }
        self.renormalizar();
    }

    /// `EncodeBypass` (cláusula 9.3.4.4, figura 9-10) del bin equiprobable `bin`.
    pub fn bypass(&mut self, bin: u8) {
        self.low <<= 1;
        if bin != 0 {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.poner_bit(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.poner_bit(0);
        } else {
            self.low -= 512;
            self.pendientes += 1;
        }
    }

    /// `EncodeTerminate(0)` (cláusula 9.3.4.5, figura 9-10).
    pub fn terminacion_0(&mut self) {
        self.range -= 2;
        self.renormalizar();
    }

    /// `EncodeTerminate(1)` + `EncodeFlush` (cláusula 9.3.4.5, figuras 9-10 y 9-11).
    pub fn terminar(&mut self) -> Vec<u8> {
        self.range -= 2;
        self.low += self.range;
        self.range = 2;
        self.renormalizar();
        self.poner_bit(((self.low >> 9) & 1) as u8);
        let v = ((self.low >> 7) & 3) | 1;
        self.bits.push(((v >> 1) & 1) as u8);
        self.bits.push((v & 1) as u8);
        let mut bytes = vec![0u8; self.bits.len().div_ceil(8)];
        for (i, &b) in self.bits.iter().enumerate() {
            bytes[i / 8] |= b << (7 - i % 8);
        }
        bytes
    }
}

/// Configuración de contextos CABAC para un bloque residual de 15 o 16 coeficientes
/// (`ctxBlockCat = 0, 1, 2, 6, 7, 8, 10, 11, 12`, tablas 9-34, 9-40 y 9-42).
#[derive(Clone, Copy)]
pub struct CtxBloque4x4 {
    /// Último índice del bloque (`15` para bloques de 16, `14` para AC de 15).
    pub max_pos: usize,
    /// `ctxIdxOffset` de `coded_block_flag`.
    pub cbf: usize,
    /// `ctxIdxOffset` de `significant_coeff_flag` (cuadro).
    pub sig: usize,
    /// `ctxIdxOffset` de `last_significant_coeff_flag` (cuadro).
    pub last: usize,
    /// `ctxIdxOffset` de `coeff_abs_level_minus1` (bin 0).
    pub one: usize,
    /// `ctxIdxOffset` de `coeff_abs_level_minus1` (bins > 0).
    pub abs: usize,
}

/// Configuración de contextos CABAC para un bloque 8×8 (`ctxBlockCat = 5, 9, 13`, tablas 9-33,
/// 9-34, 9-40 y 9-43).
#[derive(Clone, Copy)]
pub struct CtxBloque8x8 {
    /// `ctxIdxOffset` de `coded_block_flag` (`1012` Y, `1016` Cb, `1020` Cr; solo `CAT == 3`).
    pub cbf: usize,
    /// `ctxIdxOffset` de `significant_coeff_flag` (cuadro).
    pub sig: usize,
    /// `ctxIdxOffset` de `last_significant_coeff_flag` (cuadro).
    pub last: usize,
    /// `ctxIdxOffset` de `coeff_abs_level_minus1` (bin 0).
    pub one: usize,
    /// `ctxIdxOffset` de `coeff_abs_level_minus1` (bins > 0).
    pub abs: usize,
}

/// Contextos de `Intra16x16DCLevel` por plano (`cat = 0, 6, 10`).
pub const CTX_16DC: [CtxBloque4x4; 3] = [
    CtxBloque4x4 {
        max_pos: 15,
        cbf: 85,
        sig: 105,
        last: 166,
        one: 227,
        abs: 232,
    },
    CtxBloque4x4 {
        max_pos: 15,
        cbf: 460,
        sig: 484,
        last: 572,
        one: 952,
        abs: 957,
    },
    CtxBloque4x4 {
        max_pos: 15,
        cbf: 472,
        sig: 528,
        last: 616,
        one: 982,
        abs: 987,
    },
];

/// Contextos de `Intra16x16ACLevel` por plano (`cat = 1, 7, 11`).
pub const CTX_16AC: [CtxBloque4x4; 3] = [
    CtxBloque4x4 {
        max_pos: 14,
        cbf: 89,
        sig: 120,
        last: 181,
        one: 237,
        abs: 242,
    },
    CtxBloque4x4 {
        max_pos: 14,
        cbf: 464,
        sig: 499,
        last: 587,
        one: 962,
        abs: 967,
    },
    CtxBloque4x4 {
        max_pos: 14,
        cbf: 476,
        sig: 543,
        last: 631,
        one: 992,
        abs: 997,
    },
];

/// Contextos de `Level4x4` por plano (`cat = 2, 8, 12`).
pub const CTX_4X4: [CtxBloque4x4; 3] = [
    CtxBloque4x4 {
        max_pos: 15,
        cbf: 93,
        sig: 134,
        last: 195,
        one: 247,
        abs: 252,
    },
    CtxBloque4x4 {
        max_pos: 15,
        cbf: 468,
        sig: 513,
        last: 601,
        one: 972,
        abs: 977,
    },
    CtxBloque4x4 {
        max_pos: 15,
        cbf: 480,
        sig: 557,
        last: 645,
        one: 1002,
        abs: 1007,
    },
];

/// Contextos de `Level8x8` por plano (`cat = 5, 9, 13`).
pub const CTX_8X8: [CtxBloque8x8; 3] = [
    CtxBloque8x8 {
        cbf: 1012,
        sig: 402,
        last: 417,
        one: 426,
        abs: 431,
    },
    CtxBloque8x8 {
        cbf: 1016,
        sig: 660,
        last: 690,
        one: 708,
        abs: 713,
    },
    CtxBloque8x8 {
        cbf: 1020,
        sig: 718,
        last: 748,
        one: 766,
        abs: 771,
    },
];

// ============================================================================
// Funciones auxiliares CAVLC y empaquetado I_PCM 4:4:4
// ============================================================================

/// Escribe `coded_block_pattern` (`me(v)`) de un MB `Intra_4x4`/`Intra_8x8` con
/// `ChromaArrayType == 0` o `3` (tabla 9-4(b)).
pub fn escribir_cbp_intra_sin_croma(w: &mut BitWriter, cbp_luma: u32) {
    let code_num = CBP_INTRA_SIN_CROMA
        .iter()
        .position(|&v| u32::from(v) == cbp_luma)
        .expect("cbp_luma Intra debe estar en 0..=15");
    w.write_ue(code_num as u32);
}

/// Escribe `coded_block_pattern` (`me(v)`) de un MB Inter con `ChromaArrayType == 0` o `3`
/// (tabla 9-4(b)).
pub fn escribir_cbp_inter_sin_croma(w: &mut BitWriter, cbp_luma: u32) {
    let code_num = CBP_INTER_SIN_CROMA
        .iter()
        .position(|&v| u32::from(v) == cbp_luma)
        .expect("cbp_luma Inter debe estar en 0..=15");
    w.write_ue(code_num as u32);
}

/// Escribe `prev_intra4x4/8x8_pred_mode_flag` y, si difiere de `mpm`, `rem_intra4x4/8x8_pred_mode`
/// (`u(3)` MSB-primero, cláusula 7.3.5.1).
pub fn cavlc_intra_pred_mode(w: &mut BitWriter, modo: u32, mpm: u32) {
    if modo == mpm {
        w.write_bit(true);
    } else {
        w.write_bit(false);
        let rem = if modo < mpm { modo } else { modo - 1 };
        w.write_bits(rem, 3);
    }
}

/// Codifica un bloque 8×8 en CAVLC como 4 sub-bloques 4×4 intercalados
/// (`sub[i4x4][k] = coeffs64[4 * k + i4x4]`, cláusula 7.3.5.3.1).
pub fn cavlc_bloque_8x8(w: &mut BitWriter, coeffs64: &[i32; 64], ncs: [i32; 4]) {
    for (i4x4, &nc) in ncs.iter().enumerate() {
        let mut sub = [0i32; 16];
        for (k, dst) in sub.iter_mut().enumerate() {
            *dst = coeffs64[4 * k + i4x4];
        }
        cavlc::encode_residual_block(w, &sub, 16, nc);
    }
}

/// Escribe `pcm_alignment_zero_bit` y las 768 muestras `I_PCM` 4:4:4 (`ChromaArrayType = 3`,
/// cláusula 7.3.5, `RawMbBits = 256*BitDepthY + 512*BitDepthC`).
pub fn escribir_muestras_pcm_444(
    w: &mut BitWriter,
    bits_luma: u8,
    bits_croma: u8,
    y: &[u16; 256],
    u: &[u16; 256],
    v: &[u16; 256],
) {
    w.align_zero();
    for &s in y {
        w.write_bits(u32::from(s), u32::from(bits_luma));
    }
    for &s in u {
        w.write_bits(u32::from(s), u32::from(bits_croma));
    }
    for &s in v {
        w.write_bits(u32::from(s), u32::from(bits_croma));
    }
}

/// Empaqueta un bloque `I_PCM` 4:4:4 en octetos para intercalarlo tras `Codificador444::terminar`.
pub fn empaquetar_pcm_444_bytes(
    bits_luma: u8,
    bits_croma: u8,
    y: &[u16; 256],
    u: &[u16; 256],
    v: &[u16; 256],
) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_muestras_pcm_444(&mut w, bits_luma, bits_croma, y, u, v);
    assert!(
        w.is_byte_aligned(),
        "RawMbBits 4:4:4 siempre es múltiplo de 8"
    );
    w.into_bytes()
}

/// Escribe `pcm_alignment_zero_bit` y 256 muestras de un plano (`separate_colour_plane_flag = 1`,
/// `ChromaArrayType = 0`, sin `pcm_sample_chroma`).
pub fn escribir_muestras_pcm_plano(w: &mut BitWriter, bits: u8, plano: &[u16; 256]) {
    w.align_zero();
    for &s in plano {
        w.write_bits(u32::from(s), u32::from(bits));
    }
}

/// Empaqueta un `I_PCM` de plano único (`separate_colour_plane_flag = 1`) en octetos para CABAC.
pub fn empaquetar_pcm_plano_bytes(bits: u8, plano: &[u16; 256]) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_muestras_pcm_plano(&mut w, bits, plano);
    assert!(
        w.is_byte_aligned(),
        "256 * BitDepthY siempre es múltiplo de 8"
    );
    w.into_bytes()
}

// ============================================================================
// Funciones auxiliares CABAC 4:4:4 (cláusula 9.3)
// ============================================================================

/// `mb_type` `I_16x16` con `CodedBlockPatternChroma = 0` en un corte I (obligatorio en
/// `ChromaArrayType == 0 || 3`, cláusula 7.4.5, tablas 9-36 y 9-39).
pub fn cabac_mb_type_i16_sin_croma(
    c: &mut Codificador444,
    inc: usize,
    cbp_luma_15: bool,
    modo_pred: u32,
) {
    c.decision(ctx::MB_TYPE_I + inc, 1);
    c.terminacion_0();
    c.decision(ctx::I16_LUMA, u8::from(cbp_luma_15));
    c.decision(ctx::I16_CROMA_NZ, 0);
    c.decision(ctx::I16_PRED_HI, ((modo_pred >> 1) & 1) as u8);
    c.decision(ctx::I16_PRED_LO, (modo_pred & 1) as u8);
}

/// `mb_type` `I_NxN` (`I_4x4` o `I_8x8`) en un corte I (`bin 0 = 0`, tabla 9-36).
pub fn cabac_mb_type_i_nxn(c: &mut Codificador444, inc: usize) {
    c.decision(ctx::MB_TYPE_I + inc, 0);
}

/// `mb_type` `P_L0_16x16` en un corte P (`0 0 0` en ctx `14, 15, 16`, tabla 9-36).
pub fn cabac_mb_type_p_l0_16x16(c: &mut Codificador444) {
    c.decision(ctx::MB_TYPE_P_0, 0);
    c.decision(ctx::MB_TYPE_P_1, 0);
    c.decision(ctx::MB_TYPE_P_2, 0);
}

/// Prefijo `mb_type` de `I_PCM` en un corte P (`1` en ctx 14, `1` en ctx 17; el llamador cierra
/// con `terminar()`, tabla 9-36).
pub fn cabac_mb_type_p_ipcm_prefijo(c: &mut Codificador444) {
    c.decision(ctx::MB_TYPE_P_0, 1);
    c.decision(ctx::MB_TYPE_P_INTRA, 1);
}

/// `mb_type` `B_Bi_16x16` (`mb_type = 3`, tabla 9-36) en un corte B.
pub fn cabac_mb_type_b_bi_16x16(c: &mut Codificador444, inc: usize) {
    c.decision(ctx::MB_TYPE_B + inc, 1);
    c.decision(ctx::MB_TYPE_B + 3, 1);
    c.decision(ctx::MB_TYPE_B + 4, 0);
    for _ in 0..3 {
        c.decision(ctx::MB_TYPE_B + 5, 0);
    }
}

/// `transform_size_8x8_flag` en CABAC (`ctxIdx = 399 + a + b`, tabla 9-34).
pub fn cabac_transform_size_8x8(c: &mut Codificador444, inc: usize, valor: bool) {
    c.decision(ctx::TRANSFORM_8X8 + inc, u8::from(valor));
}

/// `prev_intra4x4/8x8_pred_mode_flag` + `rem_intra4x4/8x8_pred_mode` (FL `cMax = 7` LSB-primero
/// en `ctxIdx = 69`, cláusula 9.3.2.4, tabla 9-34).
pub fn cabac_intra_pred_mode(c: &mut Codificador444, modo: u32, mpm: u32) {
    if modo == mpm {
        c.decision(ctx::PREV_INTRA_MODE, 1);
    } else {
        c.decision(ctx::PREV_INTRA_MODE, 0);
        let rem = if modo < mpm { modo } else { modo - 1 };
        c.decision(ctx::REM_INTRA_MODE, (rem & 1) as u8);
        c.decision(ctx::REM_INTRA_MODE, ((rem >> 1) & 1) as u8);
        c.decision(ctx::REM_INTRA_MODE, ((rem >> 2) & 1) as u8);
    }
}

/// `mb_qp_delta` en CABAC (cláusula 9.3.2.7, tabla 9-3).
pub fn cabac_mb_qp_delta(c: &mut Codificador444, delta: i32, previo_no_cero: bool) {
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

/// `coded_block_pattern` en CABAC para `ChromaArrayType == 0` o `3` (cláusula 9.3.2.6
/// ): solo el prefijo de 4 bits de luma, sin sufijo de croma.
pub fn cabac_cbp_sin_croma(
    c: &mut Codificador444,
    top: Option<u8>,
    left: Option<u8>,
    cbp_luma: u32,
) {
    let tz = top.map_or(0u32, |v| !u32::from(v) & 0xF);
    let lz = left.map_or(0u32, |v| !u32::from(v) & 0xF);

    let b0 = cbp_luma & 1;
    let b1 = (cbp_luma >> 1) & 1;
    let b2 = (cbp_luma >> 2) & 1;
    let b3 = (cbp_luma >> 3) & 1;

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
}

/// Sufijo Exp-Golomb de orden `k` en modo bypass (cláusula 9.3.2.3).
fn cabac_eg_bypass(c: &mut Codificador444, mut rem: u32, mut k: u32) {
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
pub fn cabac_mvd_comp(c: &mut Codificador444, base: usize, inc0: usize, valor: i32) {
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

/// `coeff_abs_level_minus1` + signo para un coeficiente no nulo (`max_c2 = 4` en todos los
/// `ctxBlockCat = 0..2, 5..13`, cláusula 9.3.3.1.3 ec. 9-24).
fn cabac_nivel_bloque(
    c: &mut Codificador444,
    val: i32,
    base_one: usize,
    base_abs: usize,
    c1: &mut usize,
    c2: &mut usize,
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
        *c2 = (*c2 + 1).min(4);
        *c1 = 0;
    }
    c.bypass(u8::from(val < 0));
}

/// Bloque residual 4×4, 16DC o 16AC en CABAC (`ctxBlockCat = 0..2, 6..8, 10..12`, cláusula 9.3.3).
/// Devuelve si el bloque tiene algún coeficiente no nulo (`coded_block_flag`).
pub fn cabac_bloque_4x4(
    c: &mut Codificador444,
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
            cabac_nivel_bloque(c, v, cfg.one, cfg.abs, &mut c1, &mut c2);
        }
    }
    true
}

/// Bloque residual 8×8 en CABAC (`ctxBlockCat = 5, 9, 13`, tabla 9-43).
///
/// - Si `con_cbf = Some((na, nb))` (`ChromaArrayType == 3`), emite `coded_block_flag` en
///   `cfg.cbf + na + 2*nb` (`ctxIdx 1012..1023`, cláusula 7.3.5.3.3).
/// - Si `con_cbf = None` (`separate_colour_plane_flag == 1`, `ChromaArrayType == 0`), omite
///   `coded_block_flag` y exige al menos un coeficiente no nulo.
pub fn cabac_bloque_8x8(
    c: &mut Codificador444,
    coeffs: &[i32; 64],
    cfg: CtxBloque8x8,
    con_cbf: Option<(bool, bool)>,
) -> bool {
    let ultimo = match (con_cbf, coeffs.iter().rposition(|&v| v != 0)) {
        (Some((na, nb)), None) => {
            c.decision(cfg.cbf + usize::from(na) + 2 * usize::from(nb), 0);
            return false;
        }
        (Some((na, nb)), Some(u)) => {
            c.decision(cfg.cbf + usize::from(na) + 2 * usize::from(nb), 1);
            u
        }
        (None, Some(u)) => u,
        (None, None) => panic!("bloque 8x8 sin coded_block_flag debe tener coeficientes"),
    };

    for (i, &v) in coeffs.iter().enumerate().take(63) {
        let sig_inc = usize::from(SIG8X8[i]);
        let last_inc = usize::from(LAST8X8[i]);
        if v != 0 {
            c.decision(cfg.sig + sig_inc, 1);
            let es_ultimo = i == ultimo;
            c.decision(cfg.last + last_inc, u8::from(es_ultimo));
            if es_ultimo {
                break;
            }
        } else {
            c.decision(cfg.sig + sig_inc, 0);
        }
    }

    let (mut c1, mut c2) = (1usize, 0usize);
    for &v in coeffs[..=ultimo].iter().rev() {
        if v != 0 {
            cabac_nivel_bloque(c, v, cfg.one, cfg.abs, &mut c1, &mut c2);
        }
    }
    true
}
