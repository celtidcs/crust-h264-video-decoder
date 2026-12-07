//! Primitivas de codificación entrópica (CAVLC y CABAC) para las barreras de vídeo entrelazado
//! de PAFF (UIT-T H.264 V15, 08/2024).
//!
//! Reutiliza las tablas oficiales de `crust_h264_common::cabac_tables` (`CTX_INIT`, `RANGE_LPS`,
//! `STATE_TRANS`, `LAST8X8`), `crust_h264_common::cavlc` y `BitWriter`, y añade las
//! piezas específicas de codificación en campo:
//! - Bancos CABAC de mapas de significación en campo (`ctxIdxOffset = 277, 338, 436, 451`,
//!   tabla 9-11 y tabla 9-34).
//! - Columna de campo de la tabla 9-43 (`SIG8X8_CAMPO`, contrastada
//!   63/63 con JM 19.0 `ldecod/src/cabac.c:1982` `pos2ctx_map8x8i`).
//! - Binarización CABAC y CAVLC de `ref_idx`, `B_Direct_16x16`, `B_L0_16x16`, `B_Bi_16x16`,
//!   `P_L0_16x16`, `I_4x4`, `I_8x8`, `I_16x16` e `I_PCM` (4:2:0 y 4:2:2).

use crust_h264_common::cabac_tables::{CTX_INIT, LAST8X8, RANGE_LPS, STATE_TRANS};
use crust_h264_common::cavlc;
use crust_h264_common::BitWriter;

/// Modelo de inicialización de los cortes I (tablas 9-12 a 9-23, columna I).
pub const MODELO_I: usize = 0;

/// `codIRange` inicial del codificador CABAC (cláusula 9.3.4.1).
const RANGO_INICIAL: u32 = 510;

/// Número de contextos CABAC base (perfiles hasta High 4:2:2, `ctxIdx 0..=459`, tabla 9-11).
const NUM_CONTEXTOS_BASE: usize = 460;

/// Tope `max_c2` de `coeff_abs_level_minus1` en luma (`ctxBlockCat = 0, 1, 2, 5`, ec. 9-24).
const MAX_C2_LUMA: usize = 4;

/// Columna `(field coded macroblocks)` de la tabla 9-43 para
/// `significant_coeff_flag` en `ctxBlockCat = 5` (8×8 luma en campo; contrastada 63/63 con JM
/// 19.0 `ldecod/src/cabac.c:1982` `pos2ctx_map8x8i`).
#[rustfmt::skip]
pub const SIG8X8_CAMPO: [u8; 63] = [
     0,  1,  1,  2,  2,  3,  3,  4,  5,  6,  7,  7,  7,  8,  4,  5,
     6,  9, 10, 10,  8, 11, 12, 11,  9,  9, 10, 10,  8, 11, 12, 11,
     9,  9, 10, 10,  8, 11, 12, 11,  9,  9, 10, 10,  8, 13, 13,  9,
     9, 10, 10,  8, 13, 13,  9,  9, 10, 10, 14, 14, 14, 14, 14,
];

/// Contextos CABAC (`ctxIdx`, tablas 9-34, 9-39, 9-40, 9-42 y 9-43 de la norma).
pub mod ctx {
    /// `mb_type` de corte I, primer bin (`ctxIdxOffset = 3`, tabla 9-34).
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
    /// `mb_skip_flag` de corte P (`ctxIdxOffset = 11`, tabla 9-34).
    pub const SKIP_P: usize = 11;
    /// `mb_type` de corte P (`ctxIdxOffset = 14`, tabla 9-39; sufijo intra `17..=20`).
    pub const MB_TYPE_P_0: usize = 14;
    /// Véase [`MB_TYPE_P_0`].
    pub const MB_TYPE_P_1: usize = 15;
    /// Véase [`MB_TYPE_P_0`].
    pub const MB_TYPE_P_2: usize = 16;
    /// `mb_skip_flag` de corte B (`ctxIdxOffset = 24`, tabla 9-34).
    pub const SKIP_B: usize = 24;
    /// `mb_type` de corte B (`ctxIdxOffset = 27`, tabla 9-34).
    pub const MB_TYPE_B: usize = 27;
    /// `mvd_l*[][][0]` base (`ctxIdxOffset = 40`, tabla 9-34).
    pub const MVD_X: usize = 40;
    /// `mvd_l*[][][1]` base (`ctxIdxOffset = 47`, tabla 9-34).
    pub const MVD_Y: usize = 47;
    /// `ref_idx_l0` / `ref_idx_l1` base (`ctxIdxOffset = 54`, cláusula 9.3.3.1.1.6).
    pub const REF_IDX: usize = 54;
    /// `mb_qp_delta` base (`ctxIdxOffset = 60`, tabla 9-34).
    pub const QP_DELTA: usize = 60;
    /// `intra_chroma_pred_mode` base (`ctxIdxOffset = 64`, tabla 9-34).
    pub const CHROMA_PRED: usize = 64;
    /// `prev_intra4x4_pred_mode_flag` / `prev_intra8x8_pred_mode_flag` (`ctxIdx = 68`).
    pub const PREV_INTRA_MODE: usize = 68;
    /// `rem_intra4x4_pred_mode` / `rem_intra8x8_pred_mode` (`ctxIdx = 69`).
    pub const REM_INTRA_MODE: usize = 69;
    /// `coded_block_pattern` prefijo de luma (`ctxIdxOffset = 73`, tabla 9-34).
    pub const CBP_LUMA: usize = 73;
    /// `coded_block_pattern` sufijo de croma, bin 0 (`ctxIdxOffset = 77`).
    pub const CBP_CROMA_0: usize = 77;
    /// `coded_block_pattern` sufijo de croma, bin 1 (`ctxIdxOffset = 81`).
    pub const CBP_CROMA_1: usize = 81;
    /// `coded_block_flag` (`ctxBlockCat = 0..4`, `ctxIdxOffset = 85`, tabla 9-40).
    pub const CBF_I16_DC: usize = 85;
    /// `coded_block_flag` `Luma4x4` (`cat = 2`: `85 + 8 = 93`).
    pub const CBF_LUMA_4X4: usize = 93;
    /// `significant_coeff_flag` en campo (`cat < 5`: `ctxIdxOffset = 277`).
    pub const SIG_CAMPO: usize = 277;
    /// `last_significant_coeff_flag` en campo (`cat < 5`: `ctxIdxOffset = 338`).
    pub const LAST_CAMPO: usize = 338;
    /// `coeff_abs_level_minus1` base (`cat < 5`: `ctxIdxOffset = 227`, tabla 9-34).
    pub const ONE_BASE: usize = 227;
    /// `transform_size_8x8_flag` base (`ctxIdxOffset = 399`, tabla 9-34).
    pub const TRANSFORM_8X8: usize = 399;
    /// `coeff_abs_level_minus1` 8×8 luma (`ctxIdxOffset = 426`, tabla 9-34).
    pub const ONE_8X8: usize = 426;
    /// `coeff_abs_level_minus1` 8×8 luma bins > 0 (`426 + 5 = 431`).
    pub const ABS_8X8: usize = 431;
    /// `significant_coeff_flag` 8×8 luma en campo (`ctxIdxOffset = 436`).
    pub const SIG_8X8_CAMPO: usize = 436;
    /// `last_significant_coeff_flag` 8×8 luma en campo (`ctxIdxOffset = 451`).
    pub const LAST_8X8_CAMPO: usize = 451;
}

/// Codificador aritmético CABAC base (`ctxIdx 0..=459`, cláusula 9.3.4.2 a cláusula 9.3.4.5).
pub struct Codificador {
    low: u32,
    range: u32,
    pendientes: u32,
    primero: bool,
    bits: Vec<u8>,
    contextos: [(u8, u8); NUM_CONTEXTOS_BASE],
}

impl Codificador {
    /// Inicializa los 460 contextos (cláusula 9.3.1.1 ec. 9-5) con `SliceQPY = qp` y `modelo`
    /// ([`MODELO_I`] o `cabac_init_idc + 1`), y el motor aritmético (cláusula 9.3.4.1).
    pub fn nuevo(qp: i32, modelo: usize) -> Self {
        let qp_acotado = qp.clamp(0, 51);
        let mut contextos = [(0u8, 0u8); NUM_CONTEXTOS_BASE];
        for (idx, destino) in contextos.iter_mut().enumerate() {
            let (m, n) = CTX_INIT[idx][modelo];
            let pre = (((i32::from(m) * qp_acotado) >> 4) + i32::from(n)).clamp(1, 126);
            *destino = if pre <= 63 {
                ((63 - pre) as u8, 0)
            } else {
                ((pre - 64) as u8, 1)
            };
        }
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

/// Configuración de contextos CABAC para un bloque de 16 coeficientes (`cat = 0` o `2`,
/// tabla 9-34 y tabla 9-40).
#[derive(Clone, Copy)]
pub struct CtxBloque16 {
    /// `ctxIdxOffset` de `coded_block_flag`.
    pub cbf: usize,
    /// `ctxIdxBlockCatOffset` de `significant_coeff_flag` y `last_significant_coeff_flag`.
    pub off_mapa: usize,
    /// `ctxIdxOffset` de `coeff_abs_level_minus1` (bin 0).
    pub one: usize,
    /// `ctxIdxOffset` de `coeff_abs_level_minus1` (bins > 0).
    pub abs: usize,
}

/// Contextos de `Intra16x16DCLevel` (`ctxBlockCat = 0`, tabla 9-40).
pub const CTX_I16_DC: CtxBloque16 = CtxBloque16 {
    cbf: ctx::CBF_I16_DC,
    off_mapa: 0,
    one: ctx::ONE_BASE,
    abs: ctx::ONE_BASE + 5,
};

/// Contextos de `LumaLevel4x4` (`ctxBlockCat = 2`, tabla 9-40).
pub const CTX_LUMA_4X4: CtxBloque16 = CtxBloque16 {
    cbf: ctx::CBF_LUMA_4X4,
    off_mapa: 29,
    one: ctx::ONE_BASE + 20,
    abs: ctx::ONE_BASE + 25,
};

// ============================================================================
// Funciones auxiliares CAVLC (cláusulas 9.1 y 9.2)
// ============================================================================

/// Escribe `ref_idx_lX` en CAVLC (`te(v)`, cláusula 9.1): con `2` referencias
/// activas emite 1 bit `!ref_idx`; con más de 2 emite `ue(ref_idx)`; con `1` no escribe nada.
pub fn cavlc_ref_idx(w: &mut BitWriter, ref_idx: u32, num_ref_active: u32) {
    if num_ref_active == 2 {
        w.write_bit(ref_idx == 0);
    } else if num_ref_active > 2 {
        w.write_ue(ref_idx);
    }
}

/// `prev_intra4x4/8x8_pred_mode_flag` + `rem_intra4x4/8x8_pred_mode` en CAVLC (cláusula 7.3.5.1).
pub fn cavlc_intra_pred_mode(w: &mut BitWriter, modo: u32, mpm: u32) {
    if modo == mpm {
        w.write_bit(true);
    } else {
        w.write_bit(false);
        let rem = if modo < mpm { modo } else { modo - 1 };
        w.write_bits(rem, 3);
    }
}

/// Bloque 8×8 de luma en CAVLC: 4 sub-bloques 4×4 intercalados (`level8x8[4*i + i4x4]`,
/// cláusula 7.3.5.3.1).
pub fn cavlc_bloque_8x8(w: &mut BitWriter, coeffs64: &[i32; 64], ncs: [i32; 4]) {
    for (i4x4, &nc) in ncs.iter().enumerate() {
        let mut sub = [0i32; 16];
        for i in 0..16 {
            sub[i] = coeffs64[4 * i + i4x4];
        }
        cavlc::encode_residual_block(w, &sub, 16, nc);
    }
}

/// Alinea a octeto con ceros (`pcm_alignment_zero_bit`) y escribe `256` muestras de luma + `64`
/// de Cb + `64` de Cr a 8 bits (`I_PCM` 4:2:0, cláusula 7.3.5).
pub fn escribir_pcm_420_8b(w: &mut BitWriter, y: &[u8; 256], cb: &[u8; 64], cr: &[u8; 64]) {
    while !w.is_byte_aligned() {
        w.write_bit(false);
    }
    for &s in y.iter().chain(cb.iter()).chain(cr.iter()) {
        w.write_bits(u32::from(s), 8);
    }
}

/// Empaqueta un `I_PCM` 4:2:0 de 8 bits en `384` octetos para CABAC (cláusula 7.3.5, ec. 7-7).
pub fn empaquetar_pcm_420_8b(y: &[u8; 256], cb: &[u8; 64], cr: &[u8; 64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(384);
    out.extend_from_slice(y);
    out.extend_from_slice(cb);
    out.extend_from_slice(cr);
    out
}

/// Alinea a octeto con ceros y escribe `256` muestras de luma + `128` de Cb + `128` de Cr a 8
/// bits (`I_PCM` 4:2:2, cláusula 7.3.5).
pub fn escribir_pcm_422_8b(w: &mut BitWriter, y: &[u8; 256], cb: &[u8; 128], cr: &[u8; 128]) {
    while !w.is_byte_aligned() {
        w.write_bit(false);
    }
    for &s in y.iter().chain(cb.iter()).chain(cr.iter()) {
        w.write_bits(u32::from(s), 8);
    }
}

/// Empaqueta un `I_PCM` 4:2:2 de 8 bits en `512` octetos para CABAC (cláusula 7.3.5, ec. 7-7).
pub fn empaquetar_pcm_422_8b(y: &[u8; 256], cb: &[u8; 128], cr: &[u8; 128]) -> Vec<u8> {
    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(y);
    out.extend_from_slice(cb);
    out.extend_from_slice(cr);
    out
}

// ============================================================================
// Funciones auxiliares CABAC (cláusula 9.3)
// ============================================================================

/// `mb_type` `I_16x16` en un corte I (tabla 9-36).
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
        _ => unreachable!("cbp_chroma solo toma 0, 1 o 2"),
    }
    c.decision(ctx::I16_PRED_HI, ((modo_pred >> 1) & 1) as u8);
    c.decision(ctx::I16_PRED_LO, (modo_pred & 1) as u8);
}

/// `mb_type` `I_NxN` (`I_4x4` o `I_8x8`) en corte I (`bin 0 = 0`, tabla 9-36).
pub fn cabac_mb_type_i_nxn(c: &mut Codificador, inc: usize) {
    c.decision(ctx::MB_TYPE_I + inc, 0);
}

/// `mb_type` `P_L0_16x16` en corte P (`0 0 0` en ctx `14, 15, 16`, tabla 9-36).
pub fn cabac_mb_type_p_l0_16x16(c: &mut Codificador) {
    c.decision(ctx::MB_TYPE_P_0, 0);
    c.decision(ctx::MB_TYPE_P_1, 0);
    c.decision(ctx::MB_TYPE_P_2, 0);
}

/// `mb_type` `B_Direct_16x16` (`mb_type = 0`) en corte B (`0` en `27 + inc`, tabla 9-36).
pub fn cabac_mb_type_b_direct(c: &mut Codificador, inc: usize) {
    c.decision(ctx::MB_TYPE_B + inc, 0);
}

/// `mb_type` `B_L0_16x16` (`mb_type = 1`) en corte B (`1 0 0` en `27+inc, 30, 32`, tabla 9-36).
pub fn cabac_mb_type_b_l0_16x16(c: &mut Codificador, inc: usize) {
    c.decision(ctx::MB_TYPE_B + inc, 1);
    c.decision(ctx::MB_TYPE_B + 3, 0);
    c.decision(ctx::MB_TYPE_B + 5, 0);
}

/// `mb_type` `B_Bi_16x16` (`mb_type = 3`) en corte B (`1 1 0 0 0 0`, tabla 9-36).
pub fn cabac_mb_type_b_bi_16x16(c: &mut Codificador, inc: usize) {
    c.decision(ctx::MB_TYPE_B + inc, 1);
    c.decision(ctx::MB_TYPE_B + 3, 1);
    c.decision(ctx::MB_TYPE_B + 4, 0);
    for _ in 0..3 {
        c.decision(ctx::MB_TYPE_B + 5, 0);
    }
}

/// `ref_idx_l0` o `ref_idx_l1` en CABAC (binarización unaria, cláusula 9.3.2.1 y cláusula 9.3.3.1.1.6
/// : bin 0 usa `54 + inc0`, bin 1 usa `58`, bins `>= 2` usan `59`).
pub fn cabac_ref_idx(c: &mut Codificador, inc0: usize, ref_idx: u32) {
    for bin_idx in 0..ref_idx {
        let ctx_id = match bin_idx {
            0 => ctx::REF_IDX + inc0,
            1 => ctx::REF_IDX + 4,
            _ => ctx::REF_IDX + 5,
        };
        c.decision(ctx_id, 1);
    }
    let ctx_fin = match ref_idx {
        0 => ctx::REF_IDX + inc0,
        1 => ctx::REF_IDX + 4,
        _ => ctx::REF_IDX + 5,
    };
    c.decision(ctx_fin, 0);
}

/// `transform_size_8x8_flag` en CABAC (`ctxIdx = 399 + inc`, tabla 9-34).
pub fn cabac_transform_size_8x8(c: &mut Codificador, inc: usize, valor: bool) {
    c.decision(ctx::TRANSFORM_8X8 + inc, u8::from(valor));
}

/// `prev_intra4x4/8x8_pred_mode_flag` + `rem_intra4x4/8x8_pred_mode` en CABAC (tabla 9-34).
pub fn cabac_intra_pred_mode(c: &mut Codificador, modo: u32, mpm: u32) {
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
        _ => unreachable!("intra_chroma_pred_mode solo toma 0..=3"),
    }
}

/// `mb_qp_delta` en CABAC (cláusula 9.3.2.7, tabla 9-3, `ctxIdxOffset = 60`).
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

/// `coded_block_pattern` completo en CABAC para 4:2:0 y 4:2:2 (cláusula 9.3.2.6 y cláusula 9.3.3.1.1.4).
pub fn cabac_cbp_croma(c: &mut Codificador, top: Option<u8>, left: Option<u8>, cbp: u32) {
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

/// Componente `mvd_l*` completa (UEG3 con sufijo EG3 bypass, cláusula 9.3.2.3 y cláusula 9.3.3.1.1.7).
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

/// `coeff_abs_level_minus1` + signo para un coeficiente no nulo (cláusulas 9.3.2.4, 9.3.3.1.3 ec. 9-24).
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

/// Bloque residual de 16 coeficientes (`Intra16x16DC` o `Luma4x4`) en CABAC, seleccionando los
/// bancos de significación de campo (`277`/`338`, tabla 9-34).
pub fn cabac_bloque_16(
    c: &mut Codificador,
    coeffs: &[i32; 16],
    cfg: CtxBloque16,
    na: bool,
    nb: bool,
) -> bool {
    let base_sig = ctx::SIG_CAMPO + cfg.off_mapa;
    let base_last = ctx::LAST_CAMPO + cfg.off_mapa;
    let ctx_cbf = cfg.cbf + usize::from(na) + 2 * usize::from(nb);
    let Some(ultimo) = coeffs.iter().rposition(|&v| v != 0) else {
        c.decision(ctx_cbf, 0);
        return false;
    };
    c.decision(ctx_cbf, 1);

    for (i, &v) in coeffs.iter().enumerate().take(15) {
        if v != 0 {
            c.decision(base_sig + i, 1);
            let es_ultimo = i == ultimo;
            c.decision(base_last + i, u8::from(es_ultimo));
            if es_ultimo {
                break;
            }
        } else {
            c.decision(base_sig + i, 0);
        }
    }

    let (mut c1, mut c2) = (1usize, 0usize);
    for &v in coeffs[..=ultimo].iter().rev() {
        if v != 0 {
            cabac_nivel_bloque(c, v, cfg.one, cfg.abs, &mut c1, &mut c2, MAX_C2_LUMA);
        }
    }
    true
}

/// Bloque residual `Luma8x8` en CABAC (`ctxBlockCat = 5`, sin `coded_block_flag`, tabla 9-43
/// ), con bancos y columna `ctxIdxInc` de campo.
pub fn cabac_bloque_luma_8x8(c: &mut Codificador, coeffs: &[i32; 64]) {
    let ultimo = coeffs
        .iter()
        .rposition(|&v| v != 0)
        .expect("bloque 8x8 en CBP debe tener al menos un coeficiente no nulo");
    for (i, &v) in coeffs.iter().enumerate().take(63) {
        let sig_inc = usize::from(SIG8X8_CAMPO[i]);
        let last_inc = usize::from(LAST8X8[i]);
        if v != 0 {
            c.decision(ctx::SIG_8X8_CAMPO + sig_inc, 1);
            let es_ultimo = i == ultimo;
            c.decision(ctx::LAST_8X8_CAMPO + last_inc, u8::from(es_ultimo));
            if es_ultimo {
                break;
            }
        } else {
            c.decision(ctx::SIG_8X8_CAMPO + sig_inc, 0);
        }
    }
    let (mut c1, mut c2) = (1usize, 0usize);
    for &v in coeffs[..=ultimo].iter().rev() {
        if v != 0 {
            cabac_nivel_bloque(
                c,
                v,
                ctx::ONE_8X8,
                ctx::ABS_8X8,
                &mut c1,
                &mut c2,
                MAX_C2_LUMA,
            );
        }
    }
}
