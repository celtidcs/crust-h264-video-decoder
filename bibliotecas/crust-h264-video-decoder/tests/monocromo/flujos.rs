//! Flujos sintéticos monocromos (4:0:0, 8 bits) de la barrera del monocromo.
//!
//! Imagen de 2×1 macrobloques, perfil High, `chroma_format_idc` 0, con matrices de escalado de
//! secuencia presentes (las 8 listas de cláusula 7.3.2.1.1 con `chroma_format_idc` distinto de 3) y sin
//! filtro de desbloqueo. Tres imágenes, IDR (POC 0), P (POC 4) y B (POC 2), las tres de referencia:
//! - IDR: macrobloque 0 `I_4x4` con predicción DC y CBP distinto de 0 sin coeficientes (sale a
//!   128, cláusula 8.3.1.2.3); macrobloque 1 `I_PCM` sin muestras de croma (sale a [`MUESTRA_PCM`]).
//! - P: macrobloque 0 `P_L0_16x16` con vector nulo, macrobloque 1 `P_Skip`.
//! - B: macrobloque 0 `B_Bi_16x16` con vectores nulos, macrobloque 1 `B_Skip` (directo espacial).
//!
//! En CAVLC, la P lleva ponderación explícita (`pred_weight_table` sin croma, cláusula 7.3.3.2) y la B,
//! ponderación implícita (`weighted_bipred_idc` 2); en CABAC, sin ponderación.
//!
//! Lo comparten `tests/monocromo.rs` y la prueba de caja blanca `src/monocromo_tests.rs`.
#![allow(dead_code)]

use super::cabac::{Codificador, MODELO_I};
use crust_h264_common::BitWriter;

/// Cabecera NAL de un SPS (cláusula 7.3.1, tabla 7-1).
const NAL_SPS: u8 = 0x67;
/// Cabecera NAL de un PPS.
const NAL_PPS: u8 = 0x68;
/// Cabecera NAL de un corte IDR.
const NAL_IDR: u8 = 0x65;
/// Cabecera NAL de un corte no IDR de referencia (`nal_ref_idc` 2).
const NAL_CORTE_REF: u8 = 0x41;
/// `profile_idc` del perfil High (cláusula A.2.4).
const PERFIL_HIGH: u32 = 100;
/// `level_idc` 3.0.
const NIVEL_30: u32 = 30;
/// `chroma_format_idc` monocromo (tabla 6-1).
const MONOCROMO: u32 = 0;
/// Listas de escalado del SPS con `chroma_format_idc` distinto de 3 (cláusula 7.3.2.1.1).
const LISTAS_ESCALADO: usize = 8;
/// `max_num_ref_frames`: las tres imágenes son de referencia.
const REFERENCIAS: u32 = 3;
/// Macrobloques por fila; una sola fila.
const ANCHO_MB: u32 = 2;
/// `slice_type` de los cortes (tabla 7-6; +5: todos los de la imagen son del mismo tipo).
const CORTE_P: u32 = 5;
/// Véase [`CORTE_P`].
const CORTE_B: u32 = 6;
/// Véase [`CORTE_P`].
const CORTE_I: u32 = 7;
/// `disable_deblocking_filter_idc` 1: sin filtro.
const SIN_FILTRO: u32 = 1;
/// `mb_type` `I_NxN` en un corte I (tabla 7-11).
const MB_I_NXN: u32 = 0;
/// `mb_type` `I_16x16_2_1_0` (tabla 7-11): predicción DC, válida sin vecinos, y
/// CodedBlockPatternChroma 1, prohibido en 4:0:0 (cláusula 7.4.5).
pub const MB_I16X16_CON_CROMA: u32 = 7;
/// Mensaje con el que el decodificador rechaza ese macrobloque.
pub const RECHAZO_I16X16_CON_CROMA: &str = "I_16x16 with chroma coefficients in 4:0:0";
/// `mb_type` `I_PCM` en un corte I (tabla 7-11).
const MB_I_PCM: u32 = 25;
/// `mb_type` `P_L0_16x16` (tabla 7-13).
const MB_P_L0_16X16: u32 = 0;
/// `mb_type` `B_Bi_16x16` (tabla 7-14).
const MB_B_BI_16X16: u32 = 3;
/// Bloques 4×4 de luma de un macrobloque.
const BLOQUES_4X4: usize = 16;
/// Muestras de luma de un macrobloque.
const MUESTRAS_MB: usize = 256;
/// Valor de las muestras del `I_PCM` de la IDR.
pub const MUESTRA_PCM: u8 = 200;
/// Predicción sin vecinos: 1 << (BitDepthY − 1) (cláusula 8.3.1.2.3).
pub const SIN_VECINOS: u8 = 128;
/// Ponderación explícita de la P en CAVLC: `luma_log2_weight_denom`, peso y desplazamiento
/// (cláusula 8.4.2.3, ecuación 8-449: ((x · 2 + 1) >> 1) + 10 = x + 10).
const DENOM_LUMA: u32 = 1;
/// Véase [`DENOM_LUMA`].
const PESO_LUMA: i32 = 2;
/// Véase [`DENOM_LUMA`].
pub const DESPLAZAMIENTO_LUMA: u8 = 10;
/// `weighted_bipred_idc` 2: ponderación implícita (cláusula 8.4.2.3.1).
const BIPRED_IMPLICITA: u32 = 2;
/// `SliceQPY` de todos los cortes (ecuación 7-30).
const QP: i32 = 26;
/// `cabac_init_idc` de los cortes P y B.
const CABAC_INIT_IDC: usize = 0;
/// `pic_order_cnt_lsb` de cada imagen (4 bits, `log2_max_pic_order_cnt_lsb_minus4` 0).
const POC_P: u32 = 4;
/// Véase [`POC_P`].
const POC_B: u32 = 2;

/// Contextos CABAC (`ctxIdx`) que usan estos flujos (tablas 9-34 y 9-39).
mod ctx {
    /// `mb_type` de un corte I, primer bin, sin vecinos que cuenten (ctxIdxInc 0); +1 si el
    /// vecino A existe y no es `I_NxN`.
    pub const MB_TYPE_I: usize = 3;
    /// Bins 2 a 6 de un `I_16x16` en un corte I con b3 = 1 (tabla 9-39, ctxIdxOffset 3: 3, 4,
    /// (b3 != 0) ? 5 : 6, (b3 != 0) ? 6 : 7 y 7).
    pub const MB_TYPE_I16X16_CON_CROMA: [usize; 5] = [6, 7, 8, 9, 10];
    /// `coded_block_flag` de `Intra16x16DCLevel` (ctxBlockCat 0) con los dos vecinos no
    /// disponibles en un macrobloque intra: 85 + 3.
    pub const CBF_DC_I16X16_SIN_VECINOS: usize = 88;
    /// `mb_skip_flag` de un corte P; +1 si el vecino A existe y no está saltado.
    pub const SKIP_P: usize = 11;
    /// `mb_type` de un corte P, bins 0, 1 y 2 (este con b1 = 0).
    pub const MB_TYPE_P: [usize; 3] = [14, 15, 16];
    /// `mb_skip_flag` de un corte B; +1 si el vecino A existe y no está saltado.
    pub const SKIP_B: usize = 24;
    /// `mb_type` de un corte B: bin 0 sin vecinos, bin 1, bin 2 con b1 = 1 ((b1 != 0) ? 4 : 5) y
    /// bins siguientes.
    pub const MB_TYPE_B: [usize; 4] = [27, 30, 31, 32];
    /// Primer bin de `mvd_l*[][][0]` y de `mvd_l*[][][1]` sin vecinos (ctxIdxInc 0).
    pub const MVD_X: usize = 40;
    /// Véase [`MVD_X`].
    pub const MVD_Y: usize = 47;
    /// Primer bin de `mb_qp_delta` tras un macrobloque sin `mb_qp_delta` (ctxIdxInc 0).
    pub const QP_DELTA: usize = 60;
    /// `prev_intra4x4_pred_mode_flag`.
    pub const PREV_INTRA4X4: usize = 68;
    /// Primer contexto del prefijo de luma de `coded_block_pattern`.
    pub const CBP_LUMA: usize = 73;
    /// `coded_block_flag` de un bloque `Luma4x4` (ctxBlockCat 2: 85 + 8).
    pub const CBF_LUMA_4X4: usize = 93;
}

/// Añade a `flujo` un NAL con código de inicio y prevención de emulación (cláusula 7.4.1.1).
fn anadir_nal(flujo: &mut Vec<u8>, cabecera: u8, rbsp: &[u8]) {
    flujo.extend_from_slice(&[0, 0, 0, 1, cabecera]);
    let mut ceros = 0;
    for &b in rbsp {
        if ceros >= 2 && b <= 3 {
            flujo.push(3);
            ceros = 0;
        }
        flujo.push(b);
        ceros = if b == 0 { ceros + 1 } else { 0 };
    }
}

/// SPS High 4:0:0 de 8 bits de 2×1 macrobloques, con `recorte_izquierda` unidades de recorte a
/// la izquierda (CropUnitX 1 en monocromo, ecuación 7-19).
pub fn sps(recorte_izquierda: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(PERFIL_HIGH, 8);
    w.write_bits(0, 8); // constraint_set0..5_flag y reserved_zero_2bits
    w.write_bits(NIVEL_30, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(MONOCROMO); // chroma_format_idc
    w.write_ue(0); // bit_depth_luma_minus8
    w.write_ue(0); // bit_depth_chroma_minus8
    w.write_bit(false); // qpprime_y_zero_transform_bypass_flag
    w.write_bit(true); // seq_scaling_matrix_present_flag
    for _ in 0..LISTAS_ESCALADO {
        w.write_bit(false); // seq_scaling_list_present_flag[i]: regla A (tabla 7-2)
    }
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(0); // pic_order_cnt_type
    w.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4
    w.write_ue(REFERENCIAS);
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(ANCHO_MB - 1);
    w.write_ue(0); // pic_height_in_map_units_minus1
    w.write_bit(true); // frame_mbs_only_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(recorte_izquierda != 0); // frame_cropping_flag
    if recorte_izquierda != 0 {
        w.write_ue(recorte_izquierda);
        w.write_ue(0);
        w.write_ue(0);
        w.write_ue(0);
    }
    w.write_bit(false); // vui_parameters_present_flag
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Los PPS de estos flujos.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum IdPps {
    /// CAVLC sin ponderación (IDR).
    Cavlc = 0,
    /// CAVLC con `weighted_pred_flag` (P).
    CavlcPonderadaP = 1,
    /// CAVLC con ponderación implícita en B.
    CavlcImplicitaB = 2,
    /// CABAC sin ponderación.
    Cabac = 3,
}

/// PPS `id` (cláusula 7.3.2.2).
fn pps(id: IdPps) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(id as u32);
    w.write_ue(0); // seq_parameter_set_id
    w.write_bit(id == IdPps::Cabac); // entropy_coding_mode_flag
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    w.write_ue(0); // num_slice_groups_minus1
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_bit(id == IdPps::CavlcPonderadaP); // weighted_pred_flag
    w.write_bits(
        if id == IdPps::CavlcImplicitaB {
            BIPRED_IMPLICITA
        } else {
            0
        },
        2,
    ); // weighted_bipred_idc
    w.write_se(0); // pic_init_qp_minus26
    w.write_se(0); // pic_init_qs_minus26
    w.write_se(0); // chroma_qp_index_offset
    w.write_bit(true); // deblocking_filter_control_present_flag
    w.write_bit(false); // constrained_intra_pred_flag
    w.write_bit(false); // redundant_pic_cnt_present_flag
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Tipo de imagen y, con él, la cabecera del corte.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Imagen {
    Idr,
    P,
    B,
}

/// Cabecera del corte único de la imagen (cláusula 7.3.3), hasta `disable_deblocking_filter_idc`.
fn cabecera(w: &mut BitWriter, imagen: Imagen, pps: IdPps) {
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(match imagen {
        Imagen::Idr => CORTE_I,
        Imagen::P => CORTE_P,
        Imagen::B => CORTE_B,
    });
    w.write_ue(pps as u32);
    let (frame_num, poc) = match imagen {
        Imagen::Idr => (0, 0),
        Imagen::P => (1, POC_P),
        Imagen::B => (2, POC_B),
    };
    w.write_bits(frame_num, 4);
    if imagen == Imagen::Idr {
        w.write_ue(0); // idr_pic_id
    }
    w.write_bits(poc, 4); // pic_order_cnt_lsb
    if imagen == Imagen::B {
        w.write_bit(true); // direct_spatial_mv_pred_flag
    }
    if imagen != Imagen::Idr {
        w.write_bit(false); // num_ref_idx_active_override_flag
        w.write_bit(false); // ref_pic_list_modification_flag_l0
    }
    if imagen == Imagen::B {
        w.write_bit(false); // ref_pic_list_modification_flag_l1
    }
    if pps == IdPps::CavlcPonderadaP {
        // pred_weight_table (cláusula 7.3.3.2) con ChromaArrayType 0: sin chroma_log2_weight_denom ni
        // pesos de croma.
        w.write_ue(DENOM_LUMA);
        w.write_bit(true); // luma_weight_l0_flag[0]
        w.write_se(PESO_LUMA);
        w.write_se(i32::from(DESPLAZAMIENTO_LUMA));
    }
    if imagen == Imagen::Idr {
        w.write_bit(false); // no_output_of_prior_pics_flag
        w.write_bit(false); // long_term_reference_flag
    } else {
        w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    }
    if pps == IdPps::Cabac && imagen != Imagen::Idr {
        w.write_ue(CABAC_INIT_IDC as u32);
    }
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
}

/// Corte IDR en CAVLC. Con `mb0_i16_con_croma`, el macrobloque 0 es un `I_16x16` con
/// CodedBlockPatternChroma 1, que el decodificador debe rechazar.
fn idr_cavlc(mb0_i16_con_croma: bool) -> Vec<u8> {
    let mut w = BitWriter::new();
    cabecera(&mut w, Imagen::Idr, IdPps::Cavlc);
    if mb0_i16_con_croma {
        w.write_ue(MB_I16X16_CON_CROMA);
        w.write_se(0); // mb_qp_delta (sin intra_chroma_pred_mode en 4:0:0)
        w.write_bit(true); // Intra16x16DCLevel: coeff_token TotalCoeff 0 con nC 0
    } else {
        w.write_ue(MB_I_NXN);
        for _ in 0..BLOQUES_4X4 {
            w.write_bit(true); // prev_intra4x4_pred_mode_flag
        }
        // Sin intra_chroma_pred_mode. coded_block_pattern 15 = codeNum 0 en la tabla 9-4(b)
        // (en la (a), codeNum 0 sería 47, con croma).
        w.write_ue(0);
        w.write_se(0); // mb_qp_delta
        for _ in 0..BLOQUES_4X4 {
            w.write_bit(true); // coeff_token TotalCoeff 0 con nC 0
        }
    }
    w.write_ue(MB_I_PCM);
    w.align_zero(); // pcm_alignment_zero_bit
    w.write_aligned_bytes(&[MUESTRA_PCM; MUESTRAS_MB]); // sin pcm_sample_chroma
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Corte P en CAVLC con ponderación explícita.
fn p_cavlc() -> Vec<u8> {
    let mut w = BitWriter::new();
    cabecera(&mut w, Imagen::P, IdPps::CavlcPonderadaP);
    w.write_ue(0); // mb_skip_run
    w.write_ue(MB_P_L0_16X16);
    w.write_se(0); // mvd_l0 x
    w.write_se(0); // mvd_l0 y
                   // coded_block_pattern 1 (solo el 8×8 de arriba a la izquierda) = codeNum 1 en la tabla
                   // 9-4(b); en la (a), codeNum 1 sería 16, con croma.
    w.write_ue(1);
    w.write_se(0); // mb_qp_delta
    for _ in 0..4 {
        w.write_bit(true); // coeff_token TotalCoeff 0 con nC 0
    }
    w.write_ue(1); // mb_skip_run: el macrobloque 1 es P_Skip
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Corte B en CAVLC con ponderación implícita.
fn b_cavlc() -> Vec<u8> {
    let mut w = BitWriter::new();
    cabecera(&mut w, Imagen::B, IdPps::CavlcImplicitaB);
    w.write_ue(0); // mb_skip_run
    w.write_ue(MB_B_BI_16X16);
    for _ in 0..4 {
        w.write_se(0); // mvd_l0 x, mvd_l0 y, mvd_l1 x, mvd_l1 y
    }
    w.write_ue(0); // coded_block_pattern 0 (codeNum 0 en las dos tablas)
    w.write_ue(1); // mb_skip_run: el macrobloque 1 es B_Skip
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Escribe la cabecera y los `cabac_alignment_one_bit` de un corte CABAC.
fn cabecera_cabac(imagen: Imagen) -> BitWriter {
    let mut w = BitWriter::new();
    cabecera(&mut w, imagen, IdPps::Cabac);
    while w.bit_len() % 8 != 0 {
        w.write_bit(true); // cabac_alignment_one_bit
    }
    w
}

/// Prefijo de luma de `coded_block_pattern` en CABAC (cláusula 9.3.3.1.1.4) sin vecinos disponibles:
/// `condTermFlagN` = 0 para los de otro macrobloque y, dentro del macrobloque, 1 si el bloque
/// 8×8 vecino no tiene coeficientes. Sin sufijo de croma (ChromaArrayType 0, cláusula 9.3.2.6).
fn cbp_luma_cabac(c: &mut Codificador, bins: [u8; 4]) {
    let sin = |b: u8| usize::from(b == 0);
    let inc = [
        0,
        sin(bins[0]),
        2 * sin(bins[0]),
        sin(bins[2]) + 2 * sin(bins[1]),
    ];
    for (b, i) in bins.iter().zip(inc) {
        c.decision(ctx::CBP_LUMA + i, *b);
    }
}

/// Corte IDR en CABAC: `I_NxN` con CBP de luma 1 sin coeficientes e `I_PCM`.
fn idr_cabac() -> Vec<u8> {
    let w = cabecera_cabac(Imagen::Idr);
    let mut rbsp = w.into_bytes();
    let mut c = Codificador::nuevo(QP, MODELO_I);
    c.decision(ctx::MB_TYPE_I, 0); // I_NxN
    for _ in 0..BLOQUES_4X4 {
        c.decision(ctx::PREV_INTRA4X4, 1);
    }
    cbp_luma_cabac(&mut c, [1, 0, 0, 0]);
    c.decision(ctx::QP_DELTA, 0); // mb_qp_delta 0

    // coded_block_flag de los cuatro 4×4 del 8×8 codificado: en un macrobloque intra, un vecino
    // no disponible cuenta 1 (cláusula 9.3.3.1.1.9): ctxIdxInc 3, 2, 1 y 0.
    for inc in [3, 2, 1, 0] {
        c.decision(ctx::CBF_LUMA_4X4 + inc, 0);
    }
    c.terminacion_0(); // end_of_slice_flag
    c.decision(ctx::MB_TYPE_I, 1); // el vecino A es I_NxN: ctxIdxInc 0
    rbsp.extend(c.terminar()); // bin de terminación 1: I_PCM, y EncodeFlush
    rbsp.extend_from_slice(&[MUESTRA_PCM; MUESTRAS_MB]);
    c.reiniciar_motor(); // cláusula 9.3.1.2
    rbsp.extend(c.terminar()); // end_of_slice_flag = 1
    rbsp
}

/// Corte IDR en CABAC cuyo macrobloque 0 es un `I_16x16_2_1_0` (CodedBlockPatternChroma 1)
/// por lo demás bien formado, seguido de un `I_PCM`. Con `I_16x16_2_0_0` en su lugar, el flujo se
/// decodifica a 128 y 200; con este, solo la regla de cláusula 7.4.5 lo rechaza (sin ella, el
/// decodificador lo acepta y devuelve una imagen).
fn idr_cabac_i16_con_croma() -> Vec<u8> {
    let mut rbsp = cabecera_cabac(Imagen::Idr).into_bytes();
    let mut c = Codificador::nuevo(QP, MODELO_I);
    // mb_type I_16x16_2_1_0 (tabla 9-36): 1, terminación 0, luma 0, croma distinta de 0, croma
    // 1, modo de predicción 2 = 1 0.
    c.decision(ctx::MB_TYPE_I, 1);
    c.terminacion_0();
    for (ctx, bin) in ctx::MB_TYPE_I16X16_CON_CROMA
        .into_iter()
        .zip([0, 1, 0, 1, 0])
    {
        c.decision(ctx, bin);
    }
    c.decision(ctx::QP_DELTA, 0); // mb_qp_delta 0, sin intra_chroma_pred_mode en 4:0:0
    c.decision(ctx::CBF_DC_I16X16_SIN_VECINOS, 0); // sin Intra16x16DCLevel; sin AC (luma 0)
    c.terminacion_0(); // end_of_slice_flag
    c.decision(ctx::MB_TYPE_I + 1, 1); // el vecino A es I_16x16: ctxIdxInc 1
    rbsp.extend(c.terminar()); // bin de terminación 1: I_PCM, y EncodeFlush
    rbsp.extend_from_slice(&[MUESTRA_PCM; MUESTRAS_MB]);
    c.reiniciar_motor(); // cláusula 9.3.1.2
    rbsp.extend(c.terminar()); // end_of_slice_flag = 1
    rbsp
}

/// Corte P en CABAC: `P_L0_16x16` con vector nulo y CBP 0, y `P_Skip`.
fn p_cabac() -> Vec<u8> {
    let mut rbsp = cabecera_cabac(Imagen::P).into_bytes();
    let mut c = Codificador::nuevo(QP, CABAC_INIT_IDC + 1);
    c.decision(ctx::SKIP_P, 0);
    for ctx in ctx::MB_TYPE_P {
        c.decision(ctx, 0); // P_L0_16x16 = 0 0 0
    }
    c.decision(ctx::MVD_X, 0);
    c.decision(ctx::MVD_Y, 0);
    cbp_luma_cabac(&mut c, [0; 4]);
    c.terminacion_0();
    c.decision(ctx::SKIP_P + 1, 1); // P_Skip; el vecino A no está saltado
    rbsp.extend(c.terminar());
    rbsp
}

/// Corte B en CABAC: `B_Bi_16x16` con vectores nulos y CBP 0, y `B_Skip`.
fn b_cabac() -> Vec<u8> {
    let mut rbsp = cabecera_cabac(Imagen::B).into_bytes();
    let mut c = Codificador::nuevo(QP, CABAC_INIT_IDC + 1);
    c.decision(ctx::SKIP_B, 0);
    // B_Bi_16x16 = 1 1 0 0 0 0 (tabla 9-37).
    c.decision(ctx::MB_TYPE_B[0], 1);
    c.decision(ctx::MB_TYPE_B[1], 1);
    c.decision(ctx::MB_TYPE_B[2], 0);
    for _ in 0..3 {
        c.decision(ctx::MB_TYPE_B[3], 0);
    }
    for _ in 0..2 {
        c.decision(ctx::MVD_X, 0);
        c.decision(ctx::MVD_Y, 0);
    }
    cbp_luma_cabac(&mut c, [0; 4]);
    c.terminacion_0();
    c.decision(ctx::SKIP_B + 1, 1); // B_Skip
    rbsp.extend(c.terminar());
    rbsp
}

/// Flujo completo IDR, P y B en CAVLC, con `recorte_izquierda` unidades de recorte.
pub fn flujo_cavlc(recorte_izquierda: u32) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(recorte_izquierda));
    for id in [IdPps::Cavlc, IdPps::CavlcPonderadaP, IdPps::CavlcImplicitaB] {
        anadir_nal(&mut f, NAL_PPS, &pps(id));
    }
    anadir_nal(&mut f, NAL_IDR, &idr_cavlc(false));
    anadir_nal(&mut f, NAL_CORTE_REF, &p_cavlc());
    anadir_nal(&mut f, NAL_CORTE_REF, &b_cavlc());
    f
}

/// Flujo completo IDR, P y B en CABAC.
pub fn flujo_cabac() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(0));
    anadir_nal(&mut f, NAL_PPS, &pps(IdPps::Cabac));
    anadir_nal(&mut f, NAL_IDR, &idr_cabac());
    anadir_nal(&mut f, NAL_CORTE_REF, &p_cabac());
    anadir_nal(&mut f, NAL_CORTE_REF, &b_cabac());
    f
}

/// Flujo con una sola IDR CAVLC cuyo macrobloque 0 es un `I_16x16` con croma.
pub fn flujo_i16_con_croma() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(0));
    anadir_nal(&mut f, NAL_PPS, &pps(IdPps::Cavlc));
    anadir_nal(&mut f, NAL_IDR, &idr_cavlc(true));
    f
}

/// Flujo con una sola IDR CABAC cuyo macrobloque 0 es un `I_16x16` con croma.
pub fn flujo_i16_con_croma_cabac() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(0));
    anadir_nal(&mut f, NAL_PPS, &pps(IdPps::Cabac));
    anadir_nal(&mut f, NAL_IDR, &idr_cabac_i16_con_croma());
    f
}

/// Luma esperada de cada macrobloque, en orden de salida (IDR, B, P), del flujo CAVLC: la P suma
/// [`DESPLAZAMIENTO_LUMA`] y la B es la media de la IDR y la P (pesos implícitos 32 y 32 con
/// POC 0, 2 y 4, cláusula 8.4.2.3.1: (a · 32 + b · 32 + 32) >> 6).
pub fn luma_esperada_cavlc() -> [[u8; 2]; 3] {
    let idr = [SIN_VECINOS, MUESTRA_PCM];
    let p = idr.map(|m| m + DESPLAZAMIENTO_LUMA);
    let b = [0, 1].map(|i| ((u32::from(idr[i]) * 32 + u32::from(p[i]) * 32 + 32) >> 6) as u8);
    [idr, b, p]
}

/// Luma esperada del flujo CABAC (sin ponderación ni residuo: las tres imágenes iguales).
pub fn luma_esperada_cabac() -> [[u8; 2]; 3] {
    [[SIN_VECINOS, MUESTRA_PCM]; 3]
}
