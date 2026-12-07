//! Flujos sintéticos de alta profundidad (9 a 14 bits) para sus barreras.
//!
//! Todos los valores esperados se derivan exclusivamente de UIT-T H.264 (V15, 08/2024) en
//! la norma, con cita exacta de cláusula y ecuación.
//! Cada flujo se genera con [`BitWriter`] y el codificador aritmético común
//! [`super::cabac::Codificador`].

use super::cabac::{Codificador, MODELO_I};
use crust_h264_common::BitWriter;

/// Cabecera NAL de un SPS (cláusula 7.3.1, tabla 7-1).
const NAL_SPS: u8 = 0x67;
/// Cabecera NAL de un PPS (cláusula 7.3.1, tabla 7-1).
const NAL_PPS: u8 = 0x68;
/// Cabecera NAL de un corte IDR (cláusula 7.3.1, tabla 7-1).
const NAL_IDR: u8 = 0x65;
/// Cabecera NAL de un corte no IDR de referencia (`nal_ref_idc` 2, cláusula 7.3.1).
const NAL_CORTE_REF: u8 = 0x41;

/// `profile_idc` del perfil High 10 (cláusula A.2.5).
const PERFIL_HIGH_10: u32 = 110;
/// `profile_idc` del perfil High 4:4:4 Predictive (cláusula A.2.7), que permite
/// `qpprime_y_zero_transform_bypass_flag` igual a 1 con 4:2:0 y hasta 14 bits.
const PERFIL_HIGH_444_PRED: u32 = 244;
/// `level_idc` 4.0 (cláusula A.3).
const NIVEL_40: u32 = 40;

/// `chroma_format_idc` monocromo 4:0:0 (tabla 6-1).
const CROMA_400: u32 = 0;
/// `chroma_format_idc` 4:2:0 (tabla 6-1).
const CROMA_420: u32 = 1;
/// Listas de escalado del SPS con `chroma_format_idc` distinto de 3 (cláusula 7.3.2.1.1).
const LISTAS_ESCALADO_SPS: usize = 8;
/// Longitud de una lista de escalado 4×4 (cláusula 7.3.2.1.1.1).
const TAM_LISTA_4X4: usize = 16;
/// `delta_scale` inicial para fijar `nextScale = 1` desde `lastScale = 8` (cláusula 7.3.2.1.1.1,
/// : `(8 + (-7) + 256) % 256 = 1`).
const DELTA_ESCALA_A_UNO: i32 = -7;

/// `slice_type` de los cortes (tabla 7-6; +5: toda la imagen del mismo tipo).
const CORTE_P: u32 = 5;
/// Véase [`CORTE_P`].
const CORTE_B: u32 = 6;
/// Véase [`CORTE_P`].
const CORTE_I: u32 = 7;

/// `disable_deblocking_filter_idc` 0: filtro de desbloqueo activo (cláusula 7.4.3).
const FILTRO_ACTIVO: u32 = 0;
/// `disable_deblocking_filter_idc` 1: filtro de desbloqueo desactivado (cláusula 7.4.3).
const SIN_FILTRO: u32 = 1;

/// `mb_type` `I_16x16_2_0_0`: predicción DC, `cbp_luma = 0`, `cbp_chroma = 0` (tabla 7-11).
const MB_I16_DC_SIN_CBP: u32 = 3;
/// `mb_type` `I_16x16_2_1_0`: predicción DC, `cbp_luma = 0`, `cbp_chroma = 1` (tabla 7-11).
const MB_I16_DC_CROMA_DC: u32 = 7;
/// `mb_type` `I_PCM` en un corte I (tabla 7-11).
const MB_I_PCM: u32 = 25;
/// `mb_type` `P_L0_16x16` en un corte P (tabla 7-13).
const MB_P_L0_16X16: u32 = 0;
/// `mb_type` `B_Bi_16x16` en un corte B (tabla 7-14).
const MB_B_BI_16X16: u32 = 3;

/// `weighted_bipred_idc` 1: ponderación explícita en cortes B (cláusula 8.4.3).
const BIPRED_EXPLICITA: u32 = 1;
/// `pic_init_qp` por defecto (`pic_init_qp_minus26 = 0`, ecuación 7-32).
const PIC_INIT_QP: i32 = 26;
/// `cabac_init_idc` usado en cortes P y B (modelo 1 en `Codificador::nuevo`).
const CABAC_INIT_IDC: usize = 0;
/// `pic_order_cnt_lsb` de P y B en la barrera de ponderación explícita.
const POC_P: u32 = 4;
/// Véase [`POC_P`].
const POC_B: u32 = 2;

/// Lado de un macrobloque de luma en muestras (cláusula 6.2).
pub const LADO_MB_LUMA: usize = 16;
/// Lado de un macrobloque de croma 4:2:0 en muestras (tabla 6-1).
pub const LADO_MB_CROMA: usize = 8;

/// `level_prefix` CAVLC pedidos en la barrera 6 (criterio (i'), cláusula 9.2.2).
pub const NIVEL_CAVLC_LP16: i32 = 2_065;
/// Véase [`NIVEL_CAVLC_LP16`].
pub const NIVEL_CAVLC_LP18: i32 = 14_353;
/// Véase [`NIVEL_CAVLC_LP16`]: `level_prefix = 25 = 11 + 14`, tope normativo a 14 bits (`15592`).
pub const NIVEL_CAVLC_LP25: i32 = 2_095_121;
/// Nivel CABAC > 2^16 para la barrera 6 (criterio (i)): prefijo UEG0 de 17 unos (> 16).
pub const NIVEL_CABAC_GRANDE: i32 = 132_000;
/// Prefijo UEG0 CABAC muy por encima del tope de 20 unos (`PREFIJO_EG0_NIVEL_MAX`, criterio (i)).
const PREFIJO_UEG0_EXCESIVO: usize = 25;
/// Nivel más negativo de un flujo conforme a 14 bits: −2^(7 + 14) (cláusula 8.5.12.1 y cláusula 8.5.13.1, líneas
/// 13473 y 13624; en el DC, la cota de `f` de la línea 13296). Con CABAC necesita un prefijo EG0 de
/// 20 unos: `coeff_abs_level_minus1` − 14 = 2^21 − 15 >= 2^20 − 1.
pub const NIVEL_MINIMO_CONFORME: i32 = -(1 << 21);
/// Nivel justo por debajo del mínimo conforme (−2^21 − 1): CAVLC lo tiene que rechazar.
pub const NIVEL_CAVLC_SOBRE_COTA: i32 = -(1 << 21) - 1;
/// Menor nivel cuyo sufijo EG0 CABAC lleva 21 unos de prefijo (`coeff_abs_level_minus1` − 14 =
/// 2^21 − 1): |c| = 2^21 + 14 > 2^21 no cabe en un flujo conforme y se tiene que rechazar.
pub const NIVEL_CABAC_PREFIJO_21: i32 = (1 << 21) + 14;
/// `level_prefix` CAVLC por encima del tope de 32 (criterio (i)).
const LEVEL_PREFIX_EXCESIVO: usize = 33;

/// `coeff_token` de longitud fija (6 bits, columna `8 <= nC` de la tabla 9-5)
/// para `TotalCoeff = 0, TrailingOnes = 0` (`000011`), requerido cuando el vecino izquierdo es un
/// macrobloque `I_PCM` (`nA = 16`, cláusula 9.2.1).
const COEFF_TOKEN_NC_GE_8_CERO: u32 = 0b000_011;
/// `coeff_token` de longitud fija (6 bits, columna `8 <= nC` de la tabla 9-5)
/// para `TotalCoeff = 1, TrailingOnes = 1` (`000001`), requerido tras un `I_PCM` con `dc = 1`.
const COEFF_TOKEN_NC_GE_8_T1_UNO: u32 = 0b000_001;
/// Anchura en bits de `coeff_token` en la columna `8 <= nC` (tabla 9-5).
const BITS_COEFF_TOKEN_NC_GE_8: u32 = 6;

/// `codeNum` de `coded_block_pattern = 0` para macrobloques inter en 4:2:0 (tabla 9-4a,
/// ).
const CODENUM_CBP_INTER_CERO: u32 = 0;

/// Contextos CABAC (`ctxIdx`, tablas 9-34 y 9-39 de la norma).
mod ctx {
    /// `mb_type` de un corte I, primer bin (ctxIdxOffset 3).
    pub const MB_TYPE_I: usize = 3;
    /// `mb_type` `I_16x16` en corte I: luma!=0, croma!=0, croma==2, pred_hi, pred_lo.
    pub const I16_LUMA: usize = 6;
    /// Véase [`I16_LUMA`].
    pub const I16_CROMA_NZ: usize = 7;
    /// Véase [`I16_LUMA`].
    pub const I16_CROMA_2: usize = 8;
    /// Véase [`I16_LUMA`].
    pub const I16_PRED_HI: usize = 9;
    /// Véase [`I16_LUMA`].
    pub const I16_PRED_LO: usize = 10;
    /// `mb_skip_flag` de un corte P (ctxIdxOffset 11).
    pub const SKIP_P: usize = 11;
    /// `mb_type` de un corte P para `P_L0_16x16` (`0 0 0`).
    pub const MB_TYPE_P: [usize; 3] = [14, 15, 16];
    /// `mb_skip_flag` de un corte B (ctxIdxOffset 24).
    pub const SKIP_B: usize = 24;
    /// `mb_type` de un corte B para `B_Bi_16x16` (`1 1 0 0 0 0`).
    pub const MB_TYPE_B: [usize; 4] = [27, 30, 31, 32];
    /// `mvd_l*[][][0]` base (ctxIdxOffset 40; bins 1..4 en +3..+6).
    pub const MVD_X: usize = 40;
    /// `mvd_l*[][][1]` base (ctxIdxOffset 47).
    pub const MVD_Y: usize = 47;
    /// `mb_qp_delta` base (ctxIdxOffset 60; bin 1 en 62, bin >= 2 en 63).
    pub const QP_DELTA: usize = 60;
    /// `intra_chroma_pred_mode` base (ctxIdxOffset 64).
    pub const CHROMA_PRED: usize = 64;
    /// `coded_block_pattern` prefijo de luma (ctxIdxOffset 73) y sufijo de croma (77).
    pub const CBP_LUMA: usize = 73;
    /// Véase [`CBP_LUMA`].
    pub const CBP_CROMA: usize = 77;
    /// `coded_block_flag` base para `Intra16x16DC` (cat 0: 85 + 0) y `ChromaDC` (cat 3: 85 + 12).
    pub const CBF_I16_DC: usize = 85;
    /// Véase [`CBF_I16_DC`].
    pub const CBF_CROMA_DC: usize = 97;
    /// `significant_coeff_flag[0]` para `Intra16x16DC` (105 + 0) y `ChromaDC` (105 + 44).
    pub const SIG0_I16_DC: usize = 105;
    /// Véase [`SIG0_I16_DC`].
    pub const SIG0_CROMA_DC: usize = 149;
    /// `last_significant_coeff_flag[0]` para `Intra16x16DC` (166 + 0) y `ChromaDC` (166 + 44).
    pub const LAST0_I16_DC: usize = 166;
    /// Véase [`LAST0_I16_DC`].
    pub const LAST0_CROMA_DC: usize = 210;
    /// `coeff_abs_level_minus1` primer bin (`c1 = 1`) y prefijo TU (`c2 = 0`) de `Intra16x16DC`.
    pub const ONE_I16_DC: usize = 228;
    /// Véase [`ONE_I16_DC`].
    pub const ABS_I16_DC: usize = 232;
    /// `coeff_abs_level_minus1` primer bin (`c1 = 1`) y prefijo TU (`c2 = 0`) de `ChromaDC`.
    pub const ONE_CROMA_DC: usize = 258;
    /// Véase [`ONE_CROMA_DC`].
    pub const ABS_CROMA_DC: usize = 262;
}

/// Modo de codificación entrópica del flujo sintético.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entropia {
    /// CAVLC (`entropy_coding_mode_flag = 0`, cláusula 9.2).
    Cavlc,
    /// CABAC (`entropy_coding_mode_flag = 1`, cláusula 9.3).
    Cabac,
}

/// Selección de listas de escalado en el SPS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscaladoSps {
    /// Sin matrices (`Flat_4x4_16`, `weightScale4x4 = 16`, cláusula 7.4.2.1.1).
    Plano16,
    /// Lista 0 (Intra 4×4 Y) igual a 1 en sus 16 entradas (`weightScale4x4 = 1`, cláusula 7.3.2.1.1.1).
    LumaIntraUno,
}

/// Parámetros del SPS sintético (cláusula 7.3.2.1.1).
#[derive(Clone, Copy)]
struct ConfigSps {
    perfil: u32,
    croma_idc: u32,
    bits_luma: u8,
    bits_croma: u8,
    bypass: bool,
    escalado: EscaladoSps,
    max_refs: u32,
    ancho_mbs: u32,
}

/// Parámetros del PPS sintético (cláusula 7.3.2.2).
#[derive(Clone, Copy)]
struct ConfigPps {
    id: u32,
    entropia: Entropia,
    ponderada_p: bool,
    bipred_idc: u32,
    cqp1: i32,
    cqp2: i32,
}

/// Pesos y desplazamientos explícitos de una lista de referencias (cláusula 7.3.3.2).
#[derive(Clone, Copy)]
struct PesosLista {
    luma: (i32, i32),
    cb: (i32, i32),
    cr: (i32, i32),
}

/// Tabla de ponderación explícita para cortes P o B (cláusula 7.3.3.2).
#[derive(Clone, Copy)]
struct TablaPesos {
    denom_luma: u32,
    denom_croma: u32,
    l0: PesosLista,
    l1: Option<PesosLista>,
}

/// Tipo de imagen del corte (cláusula 7.3.3).
#[derive(Clone, Copy, PartialEq, Eq)]
enum TipoImagen {
    Idr,
    P,
    B,
}

/// Parámetros de cabecera de corte (cláusula 7.3.3).
#[derive(Clone, Copy)]
struct ConfigCorte {
    imagen: TipoImagen,
    pps_id: u32,
    entropia: Entropia,
    frame_num: u32,
    poc_lsb: u32,
    slice_qp_delta: i32,
    deblock_idc: u32,
    pesos: Option<TablaPesos>,
}

/// Añade a `flujo` una unidad NAL con código de inicio y bytes de prevención (cláusula 7.4.1.1).
fn anadir_nal(flujo: &mut Vec<u8>, cabecera: u8, rbsp: &[u8]) {
    flujo.extend_from_slice(&[0, 0, 0, 1, cabecera]);
    let mut ceros = 0u8;
    for &b in rbsp {
        if ceros >= 2 && b <= 3 {
            flujo.push(3);
            ceros = 0;
        }
        flujo.push(b);
        ceros = if b == 0 { ceros + 1 } else { 0 };
    }
}

/// Construye un RBSP de SPS (cláusula 7.3.2.1.1).
fn construir_sps(cfg: ConfigSps) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(cfg.perfil, 8);
    w.write_bits(0, 8);
    w.write_bits(NIVEL_40, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(cfg.croma_idc);
    w.write_ue(u32::from(cfg.bits_luma - 8)); // bit_depth_luma_minus8 (clause 7.4.2.1.1, ec. 7-3)
    w.write_ue(u32::from(cfg.bits_croma - 8)); // bit_depth_chroma_minus8 (clause 7.4.2.1.1, ec. 7-5)
    w.write_bit(cfg.bypass);
    match cfg.escalado {
        EscaladoSps::Plano16 => w.write_bit(false),
        EscaladoSps::LumaIntraUno => {
            w.write_bit(true); // seq_scaling_matrix_present_flag
            w.write_bit(true); // lista 0 (Intra 4x4 Y) presente
            w.write_se(DELTA_ESCALA_A_UNO); // j=0: nextScale = 1
            for _ in 1..TAM_LISTA_4X4 {
                w.write_se(0); // j=1..15: mantiene 1
            }
            for _ in 1..LISTAS_ESCALADO_SPS {
                w.write_bit(false);
            }
        }
    }
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(0); // pic_order_cnt_type
    w.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4
    w.write_ue(cfg.max_refs);
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(cfg.ancho_mbs - 1);
    w.write_ue(0); // pic_height_in_map_units_minus1 (1 fila de MBs)
    w.write_bit(true); // frame_mbs_only_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Construye un RBSP de PPS (cláusula 7.3.2.2).
fn construir_pps(cfg: ConfigPps) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(cfg.id);
    w.write_ue(0); // seq_parameter_set_id
    w.write_bit(cfg.entropia == Entropia::Cabac);
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    w.write_ue(0); // num_slice_groups_minus1
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_bit(cfg.ponderada_p);
    w.write_bits(cfg.bipred_idc, 2);
    w.write_se(0); // pic_init_qp_minus26 (SliceQPY base = 26)
    w.write_se(0); // pic_init_qs_minus26
    w.write_se(cfg.cqp1);
    w.write_bit(true); // deblocking_filter_control_present_flag
    w.write_bit(false); // constrained_intra_pred_flag
    w.write_bit(false); // redundant_pic_cnt_present_flag
    if cfg.cqp2 != cfg.cqp1 {
        w.write_bit(false); // transform_8x8_mode_flag
        w.write_bit(false); // pic_scaling_matrix_present_flag
        w.write_se(cfg.cqp2);
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Escribe una lista L0 o L1 de `pred_weight_table` para 4:2:0 (cláusula 7.3.3.2).
fn escribir_pesos_lista(w: &mut BitWriter, p: PesosLista) {
    w.write_bit(true); // luma_weight_lX_flag[0]
    w.write_se(p.luma.0);
    w.write_se(p.luma.1);
    w.write_bit(true); // chroma_weight_lX_flag[0]
    w.write_se(p.cb.0);
    w.write_se(p.cb.1);
    w.write_se(p.cr.0);
    w.write_se(p.cr.1);
}

/// Escribe la cabecera de corte (cláusula 7.3.3) hasta el final de los campos de desbloqueo.
fn escribir_cabecera_corte(w: &mut BitWriter, cfg: ConfigCorte) {
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(match cfg.imagen {
        TipoImagen::Idr => CORTE_I,
        TipoImagen::P => CORTE_P,
        TipoImagen::B => CORTE_B,
    });
    w.write_ue(cfg.pps_id);
    w.write_bits(cfg.frame_num, 4);
    if cfg.imagen == TipoImagen::Idr {
        w.write_ue(0); // idr_pic_id
    }
    w.write_bits(cfg.poc_lsb, 4);
    if cfg.imagen == TipoImagen::B {
        w.write_bit(true); // direct_spatial_mv_pred_flag
    }
    if cfg.imagen != TipoImagen::Idr {
        w.write_bit(false); // num_ref_idx_active_override_flag
        w.write_bit(false); // ref_pic_list_modification_flag_l0
    }
    if cfg.imagen == TipoImagen::B {
        w.write_bit(false); // ref_pic_list_modification_flag_l1
    }
    if let Some(t) = cfg.pesos {
        w.write_ue(t.denom_luma);
        w.write_ue(t.denom_croma);
        escribir_pesos_lista(w, t.l0);
        if let Some(l1) = t.l1 {
            escribir_pesos_lista(w, l1);
        }
    }
    if cfg.imagen == TipoImagen::Idr {
        w.write_bit(false); // no_output_of_prior_pics_flag
        w.write_bit(false); // long_term_reference_flag
    } else {
        w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    }
    if cfg.entropia == Entropia::Cabac && cfg.imagen != TipoImagen::Idr {
        w.write_ue(CABAC_INIT_IDC as u32);
    }
    w.write_se(cfg.slice_qp_delta);
    w.write_ue(cfg.deblock_idc);
    if cfg.deblock_idc != SIN_FILTRO {
        w.write_se(0); // slice_alpha_c0_offset_div2
        w.write_se(0); // slice_beta_offset_div2
    }
}

/// Cabecera de un corte CABAC más los `cabac_alignment_one_bit` (cláusula 7.3.4).
fn cabecera_corte_cabac(cfg: ConfigCorte) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, cfg);
    while !w.is_byte_aligned() {
        w.write_bit(true);
    }
    w.into_bytes()
}

// --- Funciones auxiliares CAVLC (cláusula 9.2) ---

/// Escribe un nivel CAVLC con |val| >= 2 como primer y único coeficiente (`k = 0, t1 = 0`,
/// `suffixLength = 0`, cláusula 9.2.2).
fn escribir_nivel_cavlc(w: &mut BitWriter, val: i32) {
    debug_assert!(val.unsigned_abs() >= 2);
    // Con t1 = 0, k = 0: levelCode_final = raw + 2. Positivo: val = (levelCode_final + 2) >> 1, luego
    // raw = 2*val - 4. Negativo: val = (-levelCode_final - 1) >> 1, luego raw = -2*val - 3.
    let raw = if val > 0 {
        u32::try_from(2 * i64::from(val) - 4).expect("val >= 2")
    } else {
        u32::try_from(-2 * i64::from(val) - 3).expect("val <= -2")
    };
    if raw <= 13 {
        w.write_bits(0, raw);
        w.write_bit(true);
    } else if raw <= 29 {
        w.write_bits(0, 14);
        w.write_bit(true);
        w.write_bits(raw - 14, 4);
    } else if raw <= 4_125 {
        w.write_bits(0, 15);
        w.write_bit(true);
        w.write_bits(raw - 30, 12);
    } else {
        // level_prefix >= 16: base = 30 + (1 << (lp - 3)) - 4096, sufijo de (lp - 3) bits.
        let mut lp: u32 = 16;
        loop {
            let paso = 1u32 << (lp - 3);
            let base = 30 + paso - 4_096;
            if raw < base + paso {
                w.write_bits(0, lp);
                w.write_bit(true);
                w.write_bits(raw - base, lp - 3);
                break;
            }
            lp += 1;
        }
    }
}

/// Escribe un bloque `Intra16x16DC` CAVLC (`nC = 0`, `maxNumCoeff = 16`, tabla 9-5) con un solo
/// coeficiente `val` (de cualquier signo) en la posición 0.
fn escribir_i16_dc_cavlc(w: &mut BitWriter, val: i32) {
    if val == 0 {
        w.write_bit(true); // tc=0, t1=0 -> '1'
    } else if val.unsigned_abs() == 1 {
        w.write_bits(0b01, 2); // tc=1, t1=1 -> '01'
        w.write_bit(val < 0); // trailing_ones_sign_flag
        w.write_bit(true); // total_zeros = 0 -> '1'
    } else {
        w.write_bits(0b000_101, 6); // tc=1, t1=0 -> '000101'
        escribir_nivel_cavlc(w, val);
        w.write_bit(true); // total_zeros = 0 -> '1'
    }
}

/// Escribe un bloque `ChromaDC` 2×2 CAVLC (`nC = -1`, `maxNumCoeff = 4`, tabla 9-5) con un solo
/// coeficiente en la posición 0 (`val >= 0`).
fn escribir_croma_dc_cavlc(w: &mut BitWriter, val: i32) {
    if val == 0 {
        w.write_bits(0b01, 2); // tc=0, t1=0 -> '01'
    } else if val == 1 {
        w.write_bit(true); // tc=1, t1=1 -> '1'
        w.write_bit(false); // signo '+'
        w.write_bit(true); // total_zeros = 0 -> '1'
    } else {
        w.write_bits(0b000_111, 6); // tc=1, t1=0 -> '000111'
        escribir_nivel_cavlc(w, val);
        w.write_bit(true); // total_zeros = 0 -> '1'
    }
}

/// Escribe las muestras de un `I_PCM` empaquetadas a `bits_luma` y `bits_croma` bits por muestra
/// (cláusula 7.3.5; ecuación 7-7).
fn escribir_muestras_pcm(
    w: &mut BitWriter,
    bits_luma: u8,
    bits_croma: u8,
    y: &[u16],
    u: &[u16],
    v: &[u16],
) {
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

/// Empaqueta las muestras de un `I_PCM` en un vector de octetos alineado a octeto para CABAC
/// (cláusula 7.3.5 y cláusula 9.3.1.2).
fn empaquetar_pcm_bytes(bits_luma: u8, bits_croma: u8, y: &[u16], u: &[u16], v: &[u16]) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_muestras_pcm(&mut w, bits_luma, bits_croma, y, u, v);
    assert!(w.is_byte_aligned(), "RawMbBits siempre es múltiplo de 8");
    w.into_bytes()
}

// --- Funciones auxiliares CABAC (cláusula 9.3) ---

/// Escribe `mb_type` de un macrobloque `I_16x16_2_0_0` (sin croma) o `I_16x16_2_1_0` (con croma DC)
/// en un corte I (tablas 9-36 y 9-39 de la norma).
fn cabac_mb_type_i16_dc(c: &mut Codificador, vecino_izq_i16_o_pcm: bool, con_croma_dc: bool) {
    let inc = usize::from(vecino_izq_i16_o_pcm);
    c.decision(ctx::MB_TYPE_I + inc, 1);
    c.terminacion_0();
    c.decision(ctx::I16_LUMA, 0); // cbp_luma = 0
    if con_croma_dc {
        c.decision(ctx::I16_CROMA_NZ, 1);
        c.decision(ctx::I16_CROMA_2, 0); // cbp_chroma = 1
    } else {
        c.decision(ctx::I16_CROMA_NZ, 0); // cbp_chroma = 0
    }
    c.decision(ctx::I16_PRED_HI, 1); // modo DC = 2 ('10')
    c.decision(ctx::I16_PRED_LO, 0);
}

/// Escribe `mb_qp_delta` en CABAC (cláusula 9.3.2.7, tabla 9-3).
fn cabac_mb_qp_delta(c: &mut Codificador, delta: i32, previo_no_cero: bool) {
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

/// Escribe un nivel `val` (de cualquier signo) único en la posición 0 de un bloque DC
/// (`Intra16x16DC` o `ChromaDC`) en CABAC (cláusula 9.3.2.4 y cláusula 9.3.3.2).
fn cabac_dc_unico(
    c: &mut Codificador,
    val: i32,
    ctx_cbf: usize,
    ctx_sig0: usize,
    ctx_last0: usize,
    ctx_one: usize,
    ctx_abs: usize,
) {
    if val == 0 {
        c.decision(ctx_cbf, 0);
        return;
    }
    c.decision(ctx_cbf, 1);
    c.decision(ctx_sig0, 1);
    c.decision(ctx_last0, 1);
    let signo = u8::from(val < 0); // coeff_sign_flag
    let magnitud = val.unsigned_abs();
    if magnitud == 1 {
        c.decision(ctx_one, 0);
        c.bypass(signo);
        return;
    }
    c.decision(ctx_one, 1);
    let rem = magnitud - 2;
    if rem < 13 {
        for _ in 0..rem {
            c.decision(ctx_abs, 1);
        }
        c.decision(ctx_abs, 0);
    } else {
        for _ in 0..13 {
            c.decision(ctx_abs, 1);
        }
        // Sufijo Exp-Golomb de orden 0 en modo bypass (cláusula 9.3.2.4).
        let suf = rem - 13;
        let x = suf + 1;
        let k = 31 - x.leading_zeros();
        for _ in 0..k {
            c.bypass(1);
        }
        c.bypass(0);
        let resto = x - (1u32 << k);
        for bit_idx in (0..k).rev() {
            c.bypass(((resto >> bit_idx) & 1) as u8);
        }
    }
    c.bypass(signo);
}

/// Escribe un `mvd` CABAC de magnitud `0` o `4` (cláusula 9.3.2.3 y cláusula 9.3.3.1.1.7).
fn cabac_mvd_pequeno(c: &mut Codificador, base: usize, inc0: usize, valor: i32) {
    if valor == 0 {
        c.decision(base + inc0, 0);
        return;
    }
    let mag = valor.unsigned_abs();
    assert!(mag < 9, "solo magnitudes dentro del prefijo TU de UEG3");
    c.decision(base + inc0, 1);
    let ctx_pref = [base + 3, base + 4, base + 5, base + 6];
    for paso in 1..mag {
        let idx = usize::try_from(paso - 1).expect("paso >= 1").min(3);
        c.decision(ctx_pref[idx], 1);
    }
    let fin = usize::try_from(mag - 1).expect("mag >= 1").min(3);
    c.decision(ctx_pref[fin], 0);
    c.bypass(u8::from(valor < 0));
}

/// Escribe un `coded_block_pattern = 0` en CABAC para 4:2:0 (cláusula 9.3.3.1.1.4).
fn cabac_cbp_cero_420(c: &mut Codificador, vecino_izq_cbp_cero: bool) {
    let a = usize::from(vecino_izq_cbp_cero);
    c.decision(ctx::CBP_LUMA + a, 0); // b0: lz_bit1 = a, tz = 0
    c.decision(ctx::CBP_LUMA + 1, 0); // b1: b0^1 = 1, tz = 0
    c.decision(ctx::CBP_LUMA + a + 2, 0); // b2: lz_bit3 = a, (b0^1)<<1 = 2
    c.decision(ctx::CBP_LUMA + 3, 0); // b3: b2^1 = 1, (b1^1)<<1 = 2
    c.decision(ctx::CBP_CROMA, 0); // croma = 0
}

// ============================================================================
// BARRERA 1: I_PCM con profundidades asimétricas 9/10 y 10/9 (CAVLC y CABAC)
// ============================================================================

/// Muestras del macrobloque 0 (`I_PCM`) de la barrera 1: incluye 0, `2^BitDepth - 1` y valores
/// mayores de 255. La última columna fija la predicción DC del macrobloque 1 (`cláusula 8.3.3.3` ec.
/// 8-119; `cláusula 8.3.4.1` ec. 8-133/8-137/8-139).
pub fn muestras_ipcm_asimetricas(bits_luma: u8, bits_croma: u8) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let max_y = (1u16 << bits_luma) - 1;
    let max_c = (1u16 << bits_croma) - 1;
    let borde_y: u16 = if bits_luma == 9 { 380 } else { 700 };
    let borde_u: u16 = if bits_croma == 9 { 340 } else { 620 };
    let borde_v: u16 = if bits_croma == 9 { 410 } else { 740 };

    let mut y = Vec::with_capacity(LADO_MB_LUMA * LADO_MB_LUMA);
    for _fila in 0..LADO_MB_LUMA {
        for col in 0..LADO_MB_LUMA {
            let v = match col {
                0 => 0,
                1 => max_y,
                15 => borde_y,
                _ => 300 + (col as u16),
            };
            y.push(v);
        }
    }
    let mut u = Vec::with_capacity(LADO_MB_CROMA * LADO_MB_CROMA);
    let mut v = Vec::with_capacity(LADO_MB_CROMA * LADO_MB_CROMA);
    for _fila in 0..LADO_MB_CROMA {
        for col in 0..LADO_MB_CROMA {
            u.push(match col {
                0 => 0,
                1 => max_c,
                7 => borde_u,
                _ => 310 + (col as u16),
            });
            v.push(match col {
                0 => max_c,
                1 => 0,
                7 => borde_v,
                _ => 350 + (col as u16),
            });
        }
    }
    (y, u, v)
}

/// Flujo IDR 2×1 MBs con MB 0 `I_PCM` y MB 1 `I_16x16` DC sin residuo (barrera 1, criterio (f')).
pub fn flujo_barrera_ipcm(bits_luma: u8, bits_croma: u8, entropia: Entropia) -> Vec<u8> {
    let (y0, u0, v0) = muestras_ipcm_asimetricas(bits_luma, bits_croma);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma,
            bits_croma,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 0,
            ancho_mbs: 2,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            id: 0,
            entropia,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
        pps_id: 0,
        entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_PCM);
            escribir_muestras_pcm(&mut w, bits_luma, bits_croma, &y0, &u0, &v0);
            // MB 1: I_16x16_2_0_0 (DC desde columna 15 del I_PCM), sin residuo.
            // Vecino izquierdo I_PCM -> nA = 16 (cláusula 9.2.1), sin vecino superior ->
            // nC = 16 >= 8; tabla 9-5: tc = 0 -> 000011.
            w.write_ue(MB_I16_DC_SIN_CBP);
            w.write_ue(0); // intra_chroma_pred_mode = DC
            w.write_se(0); // mb_qp_delta = 0
            w.write_bits(COEFF_TOKEN_NC_GE_8_CERO, BITS_COEFF_TOKEN_NC_GE_8);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            c.decision(ctx::MB_TYPE_I, 1);
            r.extend(c.terminar()); // I_PCM + EncodeFlush
            r.extend(empaquetar_pcm_bytes(bits_luma, bits_croma, &y0, &u0, &v0));
            c.reiniciar_motor(); // cláusula 9.3.1.2
            c.terminacion_0(); // end_of_slice_flag = 0 tras el I_PCM
            cabac_mb_type_i16_dc(&mut c, true, false);
            c.decision(ctx::CHROMA_PRED, 0); // DC
            cabac_mb_qp_delta(&mut c, 0, false);
            // Vecino izq = I_PCM (cbf_dc = 1), arriba no disponible (1) -> ctx = 85 + 3 = 88.
            c.decision(ctx::CBF_I16_DC + 3, 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// Barrera 1b: flujo IDR 10/10 bits 4:2:0 de 2×1 MBs con el filtro de desbloqueo activo en el
/// borde entre un `I_PCM` (MB 0, muestras uniformes a `500`) y un `I_16x16_2_1_0` (MB 1, `QPY = 40`,
/// `cqp1 = cqp2 = +1`, `dc_luma = dc_cb = dc_cr = 1` -> previas `516` en luma y `520` en croma).
/// Comprueba cláusula 8.7.2: para el `I_PCM`, `qPp = 0` en luma (`QPY = 0`,
/// no `QP′Y = 0` que daría `−12`) y `qPp = QPC(0) = 1` en croma (cláusula 8.5.8).
pub fn flujo_barrera_ipcm_con_desbloqueo(entropia: Entropia) -> Vec<u8> {
    const MUESTRA_PCM: u16 = 500;
    let y0 = vec![MUESTRA_PCM; LADO_MB_LUMA * LADO_MB_LUMA];
    let u0 = vec![MUESTRA_PCM; LADO_MB_CROMA * LADO_MB_CROMA];
    let v0 = vec![MUESTRA_PCM; LADO_MB_CROMA * LADO_MB_CROMA];
    flujo_ipcm_e_i16_con_desbloqueo(entropia, &y0, &u0, &v0)
}

/// Muestras de la columna `x` de un plano de `lado` × `lado` en el que cada columna es constante.
fn plano_por_columnas(lado: usize, columna: impl Fn(usize) -> u16) -> Vec<u16> {
    (0..lado * lado).map(|i| columna(i % lado)).collect()
}

/// Barrera 5c: como la 1b, pero el `I_PCM` lleva un escalón de 8 entre `p1` y `p0` en el borde
/// x = 16 de luma (columna 15 = 508, el resto 500) y en el borde x = 8 de croma (columna 7 = 508,
/// el resto 500). A 10 bits, `β′ = β × 4` (8-457 y 8-459): con `qPav = 20`
/// en luma y 19 en croma, β = 3 y β′ = 12, y 3 <= |p1 − p0| = 8 < 12, de modo que el borde se
/// filtra con β′ y no se filtraría con β sin escalar. El DC del MB 1 se predice de esa columna 508.
pub fn flujo_barrera_beta_escalado(entropia: Entropia) -> Vec<u8> {
    const MUESTRA_PCM: u16 = 500;
    const ESCALON_P0: u16 = 508;
    let y0 = plano_por_columnas(LADO_MB_LUMA, |x| {
        if x == LADO_MB_LUMA - 1 {
            ESCALON_P0
        } else {
            MUESTRA_PCM
        }
    });
    let croma = plano_por_columnas(LADO_MB_CROMA, |x| {
        if x == LADO_MB_CROMA - 1 {
            ESCALON_P0
        } else {
            MUESTRA_PCM
        }
    });
    flujo_ipcm_e_i16_con_desbloqueo(entropia, &y0, &croma, &croma)
}

/// Flujo IDR 10/10 bits 4:2:0 de 2×1 MBs con el filtro activo: MB 0 `I_PCM` con las muestras dadas
/// y MB 1 `I_16x16_2_1_0` con `QPY = 40`, `cqp1 = cqp2 = +1` y `dc_luma = dc_cb = dc_cr = 1`
/// (residuo 16 en luma y 20 en croma sobre la predicción DC de la columna izquierda del `I_PCM`).
fn flujo_ipcm_e_i16_con_desbloqueo(
    entropia: Entropia,
    y0: &[u16],
    u0: &[u16],
    v0: &[u16],
) -> Vec<u8> {
    const SLICE_QPY: i32 = 40;
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma: 10,
            bits_croma: 10,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 0,
            ancho_mbs: 2,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            id: 0,
            entropia,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 1,
            cqp2: 1,
        }),
    );
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
        pps_id: 0,
        entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: SLICE_QPY - PIC_INIT_QP,
        deblock_idc: FILTRO_ACTIVO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_PCM);
            escribir_muestras_pcm(&mut w, 10, 10, y0, u0, v0);
            // MB 1: I_16x16_2_1_0 con QPY = 40 (mb_qp_delta del I_PCM inferido a 0, cláusula 7.4.5
            // ). Vecino izq I_PCM -> nC = 16 >= 8 (cláusula 9.2.1,
            // tabla 9-5): tc = 1, t1 = 1 -> 000001; signo '+' -> 0; tz = 0 -> 1.
            w.write_ue(MB_I16_DC_CROMA_DC);
            w.write_ue(0); // intra_chroma_pred_mode = DC
            w.write_se(0); // mb_qp_delta = 0 -> QPY = 40
            w.write_bits(COEFF_TOKEN_NC_GE_8_T1_UNO, BITS_COEFF_TOKEN_NC_GE_8);
            w.write_bit(false); // trailing_ones_sign_flag = '+'
            w.write_bit(true); // total_zeros = 0 (maxNumCoeff = 16, tabla 9-7)

            // ChromaDC usa siempre nC = -1 (cláusula 9.2.1).
            escribir_croma_dc_cavlc(&mut w, 1);
            escribir_croma_dc_cavlc(&mut w, 1);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(SLICE_QPY, MODELO_I);
            c.decision(ctx::MB_TYPE_I, 1);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_bytes(10, 10, y0, u0, v0));
            c.reiniciar_motor(); // cláusula 9.3.1.2
            c.terminacion_0(); // end_of_slice_flag = 0
            cabac_mb_type_i16_dc(&mut c, true, true);
            c.decision(ctx::CHROMA_PRED, 0); // DC

            // Tras I_PCM, ctxIdxInc de mb_qp_delta es 0 (cláusula 9.3.3.1.1.5).
            cabac_mb_qp_delta(&mut c, 0, false);
            // Vecino izq I_PCM (condTermFlagA = 1, cláusula 9.3.3.1.1.9), arriba no
            // disponible en intra (condTermFlagB = 1) -> ctxIdxInc = 3.
            cabac_dc_unico(
                &mut c,
                1,
                ctx::CBF_I16_DC + 3,
                ctx::SIG0_I16_DC,
                ctx::LAST0_I16_DC,
                ctx::ONE_I16_DC,
                ctx::ABS_I16_DC,
            );
            cabac_dc_unico(
                &mut c,
                1,
                ctx::CBF_CROMA_DC + 3,
                ctx::SIG0_CROMA_DC,
                ctx::LAST0_CROMA_DC,
                ctx::ONE_CROMA_DC,
                ctx::ABS_CROMA_DC,
            );
            cabac_dc_unico(
                &mut c,
                1,
                ctx::CBF_CROMA_DC + 3,
                ctx::SIG0_CROMA_DC,
                ctx::LAST0_CROMA_DC,
                ctx::ONE_CROMA_DC,
                ctx::ABS_CROMA_DC,
            );
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// BARRERA 2: SliceQPY negativo y mb_qp_delta que cruza la vuelta de ec. 7-39
// ============================================================================

/// Especificación de un macrobloque `I_16x16` DC de la barrera 2 o 3.
#[derive(Clone, Copy)]
struct MbI16Dc {
    mb_qp_delta: i32,
    dc_luma: i32,
    con_croma_dc: bool,
    dc_cb: i32,
    dc_cr: i32,
}

/// Construye un flujo IDR 4:2:0 de `mbs.len()` macrobloques `I_16x16` DC en fila (CAVLC o CABAC).
fn flujo_fila_i16_dc(sps: ConfigSps, pps: ConfigPps, cab: ConfigCorte, mbs: &[MbI16Dc]) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps(sps));
    anadir_nal(&mut f, NAL_PPS, &construir_pps(pps));
    let rbsp = match pps.entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for mb in mbs {
                w.write_ue(if mb.con_croma_dc {
                    MB_I16_DC_CROMA_DC
                } else {
                    MB_I16_DC_SIN_CBP
                });
                w.write_ue(0); // intra_chroma_pred_mode = DC
                w.write_se(mb.mb_qp_delta);
                escribir_i16_dc_cavlc(&mut w, mb.dc_luma);
                if mb.con_croma_dc {
                    escribir_croma_dc_cavlc(&mut w, mb.dc_cb);
                    escribir_croma_dc_cavlc(&mut w, mb.dc_cr);
                }
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let slice_qpy = PIC_INIT_QP + cab.slice_qp_delta;
            let mut c = Codificador::nuevo(slice_qpy, MODELO_I);
            let mut prev_dqp = false;
            let mut prev_cbf_y: usize = 1; // no disponible en intra -> 1 (cláusula 9.3.3.1.1.9)
            let mut prev_cbf_u: usize = 1;
            let mut prev_cbf_v: usize = 1;
            for (idx, mb) in mbs.iter().enumerate() {
                cabac_mb_type_i16_dc(&mut c, idx > 0, mb.con_croma_dc);
                c.decision(ctx::CHROMA_PRED, 0);
                cabac_mb_qp_delta(&mut c, mb.mb_qp_delta, prev_dqp);
                prev_dqp = mb.mb_qp_delta != 0;
                // Vecino arriba no disponible -> nb = 1 (bit +2).
                cabac_dc_unico(
                    &mut c,
                    mb.dc_luma,
                    ctx::CBF_I16_DC + prev_cbf_y + 2,
                    ctx::SIG0_I16_DC,
                    ctx::LAST0_I16_DC,
                    ctx::ONE_I16_DC,
                    ctx::ABS_I16_DC,
                );
                prev_cbf_y = usize::from(mb.dc_luma != 0);
                if mb.con_croma_dc {
                    cabac_dc_unico(
                        &mut c,
                        mb.dc_cb,
                        ctx::CBF_CROMA_DC + prev_cbf_u + 2,
                        ctx::SIG0_CROMA_DC,
                        ctx::LAST0_CROMA_DC,
                        ctx::ONE_CROMA_DC,
                        ctx::ABS_CROMA_DC,
                    );
                    cabac_dc_unico(
                        &mut c,
                        mb.dc_cr,
                        ctx::CBF_CROMA_DC + prev_cbf_v + 2,
                        ctx::SIG0_CROMA_DC,
                        ctx::LAST0_CROMA_DC,
                        ctx::ONE_CROMA_DC,
                        ctx::ABS_CROMA_DC,
                    );
                    prev_cbf_u = usize::from(mb.dc_cb != 0);
                    prev_cbf_v = usize::from(mb.dc_cr != 0);
                } else {
                    prev_cbf_u = 0;
                    prev_cbf_v = 0;
                }
                if idx + 1 < mbs.len() {
                    c.terminacion_0();
                } else {
                    r.extend(c.terminar());
                }
            }
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// Barrera 2a (10 bits, `QpBdOffsetY = 12`): `SliceQPY = -12` (`-QpBdOffsetY`, `QP′Y = 0`) en
/// MB 0 (`dc = 64 -> r = 3 -> 515`), y `mb_qp_delta = -6` en MB 1 que cruza la vuelta de ec. 7-39
/// a `QPY = 46, QP′Y = 58` (`dc = 1 -> r = 32 -> 547`).
pub fn flujo_barrera_qp_negativo_extremo(entropia: Entropia) -> Vec<u8> {
    let mbs = [
        MbI16Dc {
            mb_qp_delta: 0,
            dc_luma: 64,
            con_croma_dc: false,
            dc_cb: 0,
            dc_cr: 0,
        },
        MbI16Dc {
            mb_qp_delta: -6,
            dc_luma: 1,
            con_croma_dc: false,
            dc_cb: 0,
            dc_cr: 0,
        },
    ];
    flujo_fila_i16_dc(
        ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma: 10,
            bits_croma: 10,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 0,
            ancho_mbs: 2,
        },
        ConfigPps {
            id: 0,
            entropia,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        },
        ConfigCorte {
            imagen: TipoImagen::Idr,
            pps_id: 0,
            entropia,
            frame_num: 0,
            poc_lsb: 0,
            slice_qp_delta: -38, // 26 - 38 = -12 = -QpBdOffsetY (ec. 7-32)
            deblock_idc: SIN_FILTRO,
            pesos: None,
        },
        &mbs,
    )
}

/// Barrera 2b (10 bits, `QpBdOffsetY = 12`): `SliceQPY = -6` intermedio (`QP′Y = 6`, `dc = 64 ->
/// 517`), vuelta hacia abajo `mb_qp_delta = -20` (`QPY = 38, QP′Y = 50`, `dc = 2 -> 543`) y vuelta
/// hacia arriba `mb_qp_delta = +20` (`QPY = -6, QP′Y = 6`, `dc = 64 -> 548`).
pub fn flujo_barrera_qp_negativo_intermedio_y_doble_vuelta(entropia: Entropia) -> Vec<u8> {
    let mbs = [
        MbI16Dc {
            mb_qp_delta: 0,
            dc_luma: 64,
            con_croma_dc: false,
            dc_cb: 0,
            dc_cr: 0,
        },
        MbI16Dc {
            mb_qp_delta: -20,
            dc_luma: 2,
            con_croma_dc: false,
            dc_cb: 0,
            dc_cr: 0,
        },
        MbI16Dc {
            mb_qp_delta: 20,
            dc_luma: 64,
            con_croma_dc: false,
            dc_cb: 0,
            dc_cr: 0,
        },
    ];
    flujo_fila_i16_dc(
        ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma: 10,
            bits_croma: 10,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 0,
            ancho_mbs: 3,
        },
        ConfigPps {
            id: 0,
            entropia,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        },
        ConfigCorte {
            imagen: TipoImagen::Idr,
            pps_id: 0,
            entropia,
            frame_num: 0,
            poc_lsb: 0,
            slice_qp_delta: -32, // 26 - 32 = -6
            deblock_idc: SIN_FILTRO,
            pesos: None,
        },
        &mbs,
    )
}

// ============================================================================
// BARRERA 3: Croma con qPI negativo y QP′ > 51 (hasta 87) a 14 bits
// ============================================================================

/// Barrera 3 (14/14 bits, `QpBdOffset = 36`, `cqp1 = -12`, `cqp2 = -6`, `SliceQPY = -18`):
/// - MB 0: `QPY = -18` -> Cb `qPI = -30` (`QP′C = 6`, `dc = 64 -> r = 10 -> 8202`),
///   Cr `qPI = -24` (`QP′C = 12`, `dc = 64 -> r = 20 -> 8212`), luma `8192`.
/// - MB 1: `mb_qp_delta = -19` -> vuelta ec. 7-39 a `QPY = 51`, `QP′Y = 87` (`dc = 1 -> r = 896 ->
///   9088`); Cb `qPI = 39 -> QPC = 35` (tabla 8-15) -> `QP′C = 71` (`dc = 1
///   -> r = 288 -> 8490`); Cr `qPI = 45 -> QPC = 38` -> `QP′C = 74` (`dc = 1 -> r = 416 -> 8628`).
pub fn flujo_barrera_croma_qpi_neg_y_qp_prima_87(entropia: Entropia) -> Vec<u8> {
    let mbs = [
        MbI16Dc {
            mb_qp_delta: 0,
            dc_luma: 0,
            con_croma_dc: true,
            dc_cb: 64,
            dc_cr: 64,
        },
        MbI16Dc {
            mb_qp_delta: -19,
            dc_luma: 1,
            con_croma_dc: true,
            dc_cb: 1,
            dc_cr: 1,
        },
    ];
    flujo_fila_i16_dc(
        ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma: 14,
            bits_croma: 14,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 0,
            ancho_mbs: 2,
        },
        ConfigPps {
            id: 0,
            entropia,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: -12,
            cqp2: -6,
        },
        ConfigCorte {
            imagen: TipoImagen::Idr,
            pps_id: 0,
            entropia,
            frame_num: 0,
            poc_lsb: 0,
            slice_qp_delta: -44, // 26 - 44 = -18
            deblock_idc: SIN_FILTRO,
            pesos: None,
        },
        &mbs,
    )
}

// ============================================================================
// BARRERA 4: Ponderación explícita P y B a 9/10 bits con o0 + o1 impar
// ============================================================================

/// Flujo 1×1 MB (luma 9 bits, croma 10 bits; IDR POC 0, P POC 4, B POC 2) con ponderación
/// explícita en P y B y `o0 + o1` impar en luma (`3 + 2`), Cb (`5 + 2`) y Cr (`-3 + 2`) para
/// verificar el escalado previo de cada desplazamiento (cláusula 8.4.3 ec. 8-291/292/296/297,
/// , antes de ec. 8-276).
pub fn flujo_barrera_ponderacion_explicita(entropia: Entropia) -> Vec<u8> {
    const Y_IDR: u16 = 100;
    const U_IDR: u16 = 200;
    const V_IDR: u16 = 300;
    let y0 = vec![Y_IDR; LADO_MB_LUMA * LADO_MB_LUMA];
    let u0 = vec![U_IDR; LADO_MB_CROMA * LADO_MB_CROMA];
    let v0 = vec![V_IDR; LADO_MB_CROMA * LADO_MB_CROMA];

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma: 9,
            bits_croma: 10,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 3,
            ancho_mbs: 1,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            id: 0,
            entropia,
            ponderada_p: true,
            bipred_idc: BIPRED_EXPLICITA,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let cab_idr = ConfigCorte {
        imagen: TipoImagen::Idr,
        pps_id: 0,
        entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let cab_p = ConfigCorte {
        imagen: TipoImagen::P,
        pps_id: 0,
        entropia,
        frame_num: 1,
        poc_lsb: POC_P,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: Some(TablaPesos {
            denom_luma: 2,
            denom_croma: 2,
            l0: PesosLista {
                luma: (5, 7),
                cb: (3, 9),
                cr: (6, -5),
            },
            l1: None,
        }),
    };
    let cab_b = ConfigCorte {
        imagen: TipoImagen::B,
        pps_id: 0,
        entropia,
        frame_num: 2,
        poc_lsb: POC_B,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: Some(TablaPesos {
            denom_luma: 2,
            denom_croma: 2,
            l0: PesosLista {
                luma: (4, 3),
                cb: (4, 5),
                cr: (4, -3),
            },
            l1: Some(PesosLista {
                luma: (4, 2),
                cb: (4, 2),
                cr: (4, 2),
            }),
        }),
    };

    match entropia {
        Entropia::Cavlc => {
            let mut w_idr = BitWriter::new();
            escribir_cabecera_corte(&mut w_idr, cab_idr);
            w_idr.write_ue(MB_I_PCM);
            escribir_muestras_pcm(&mut w_idr, 9, 10, &y0, &u0, &v0);
            w_idr.rbsp_trailing_bits();
            anadir_nal(&mut f, NAL_IDR, &w_idr.into_bytes());

            let mut w_p = BitWriter::new();
            escribir_cabecera_corte(&mut w_p, cab_p);
            w_p.write_ue(0); // mb_skip_run
            w_p.write_ue(MB_P_L0_16X16);
            w_p.write_se(0);
            w_p.write_se(0);
            w_p.write_ue(CODENUM_CBP_INTER_CERO);
            w_p.rbsp_trailing_bits();
            anadir_nal(&mut f, NAL_CORTE_REF, &w_p.into_bytes());

            let mut w_b = BitWriter::new();
            escribir_cabecera_corte(&mut w_b, cab_b);
            w_b.write_ue(0); // mb_skip_run
            w_b.write_ue(MB_B_BI_16X16);
            for _ in 0..4 {
                w_b.write_se(0);
            }
            w_b.write_ue(CODENUM_CBP_INTER_CERO);
            w_b.rbsp_trailing_bits();
            anadir_nal(&mut f, NAL_CORTE_REF, &w_b.into_bytes());
        }
        Entropia::Cabac => {
            let mut r_idr = cabecera_corte_cabac(cab_idr);
            let mut ci = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            ci.decision(ctx::MB_TYPE_I, 1);
            r_idr.extend(ci.terminar());
            r_idr.extend(empaquetar_pcm_bytes(9, 10, &y0, &u0, &v0));
            ci.reiniciar_motor();
            r_idr.extend(ci.terminar());
            anadir_nal(&mut f, NAL_IDR, &r_idr);

            let mut r_p = cabecera_corte_cabac(cab_p);
            let mut cp = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            cp.decision(ctx::SKIP_P, 0);
            for c_idx in ctx::MB_TYPE_P {
                cp.decision(c_idx, 0);
            }
            cp.decision(ctx::MVD_X, 0);
            cp.decision(ctx::MVD_Y, 0);
            cabac_cbp_cero_420(&mut cp, false);
            r_p.extend(cp.terminar());
            anadir_nal(&mut f, NAL_CORTE_REF, &r_p);

            let mut r_b = cabecera_corte_cabac(cab_b);
            let mut cb = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            cb.decision(ctx::SKIP_B, 0);
            cb.decision(ctx::MB_TYPE_B[0], 1);
            cb.decision(ctx::MB_TYPE_B[1], 1);
            cb.decision(ctx::MB_TYPE_B[2], 0);
            for _ in 0..3 {
                cb.decision(ctx::MB_TYPE_B[3], 0);
            }
            for _ in 0..2 {
                cb.decision(ctx::MVD_X, 0);
                cb.decision(ctx::MVD_Y, 0);
            }
            cabac_cbp_cero_420(&mut cb, false);
            r_b.extend(cb.terminar());
            anadir_nal(&mut f, NAL_CORTE_REF, &r_b);
        }
    }
    f
}

// ============================================================================
// BARRERA 5: Desbloqueo activo a 10 bits (bS = 4 intra y bS = 1 inter)
// ============================================================================

/// Barrera 5a (`bS = 4` intra a 10 bits, `QPY = 32`, `QP′Y = 44`, `α′ = 32*4 = 128`,
/// `β′ = 9*4 = 36`, `(α′ >> 2) + 2 = 34`, cláusula 8.7.2.2–cláusula 8.7.2.4):
/// 3×1 MBs `I_16x16` DC con valores previos `512 | 551 | 571`.
/// - Borde `x = 16` (salto `39 >= 34` y `< 128`): filtro débil `bS = 4` (ec. 8-480/8-487):
///   `p0′ = 522, q0′ = 541`. Atrapa tanto α sin escalar (`32 < 39`) como usar `QP′Y = 44`
///   (`α′ = 508` -> filtro fuerte).
/// - Borde `x = 32` (salto `20 < 34`): filtro fuerte `bS = 4` (ec. 8-477..8-486):
///   `p2′ = 554, p1′ = 556, p0′ = 559 | q0′ = 564, q1′ = 566, q2′ = 569`.
pub fn flujo_barrera_desbloqueo_bs4(entropia: Entropia) -> Vec<u8> {
    let mbs = [
        MbI16Dc {
            mb_qp_delta: 0,
            dc_luma: 0,
            con_croma_dc: false,
            dc_cb: 0,
            dc_cr: 0,
        },
        MbI16Dc {
            mb_qp_delta: 0,
            dc_luma: 6,
            con_croma_dc: false,
            dc_cb: 0,
            dc_cr: 0,
        },
        MbI16Dc {
            mb_qp_delta: 0,
            dc_luma: 3,
            con_croma_dc: false,
            dc_cb: 0,
            dc_cr: 0,
        },
    ];
    flujo_fila_i16_dc(
        ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma: 10,
            bits_croma: 10,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 0,
            ancho_mbs: 3,
        },
        ConfigPps {
            id: 0,
            entropia,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        },
        ConfigCorte {
            imagen: TipoImagen::Idr,
            pps_id: 0,
            entropia,
            frame_num: 0,
            poc_lsb: 0,
            slice_qp_delta: 6, // 26 + 6 = 32
            deblock_idc: FILTRO_ACTIVO,
            pesos: None,
        },
        &mbs,
    )
}

/// Barrera 5b (`bS = 1` inter a 10 bits, `QPY = 36`, `QPC = 34`, cláusula 8.7.2.1,
/// cláusula 8.7.2.2–cláusula 8.7.2.3):
/// - IDR (sin desbloqueo): MB 0 `I_PCM` uniforme `500`, MB 1 `I_PCM` uniforme `560`.
/// - P (desbloqueo activo, `QPY = 36`): MB 0 `P_L0_16x16` con `mv = (-4, 0)` (repite `500`),
///   MB 1 `P_L0_16x16` con `mvd = (+4, 0) -> mv = (0, 0)` (repite `560`). En `x = 16`,
///   `|mv0 - mv1| = 4 -> bS = 1`: luma `tC0′ = 2*4 = 8, tC = 10 -> p1′ = 508, p0′ = 510 | q0′ = 550,
///   q1′ = 552`; croma `x = 8` (`QPC = 34`, `tC0′ = 8, tC = 9`) `-> p0′ = 509 | q0′ = 551`.
pub fn flujo_barrera_desbloqueo_bs1(entropia: Entropia) -> Vec<u8> {
    const VALOR_IZQ: u16 = 500;
    const VALOR_DER: u16 = 560;
    const MVD_NEG4: i32 = -4;
    const MVD_POS4: i32 = 4;
    const QP_P: i32 = 36;

    let y_izq = vec![VALOR_IZQ; LADO_MB_LUMA * LADO_MB_LUMA];
    let c_izq = vec![VALOR_IZQ; LADO_MB_CROMA * LADO_MB_CROMA];
    let y_der = vec![VALOR_DER; LADO_MB_LUMA * LADO_MB_LUMA];
    let c_der = vec![VALOR_DER; LADO_MB_CROMA * LADO_MB_CROMA];

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma: 10,
            bits_croma: 10,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 1,
            ancho_mbs: 2,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            id: 0,
            entropia,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let cab_idr = ConfigCorte {
        imagen: TipoImagen::Idr,
        pps_id: 0,
        entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let cab_p = ConfigCorte {
        imagen: TipoImagen::P,
        pps_id: 0,
        entropia,
        frame_num: 1,
        poc_lsb: 2,
        slice_qp_delta: QP_P - PIC_INIT_QP,
        deblock_idc: FILTRO_ACTIVO,
        pesos: None,
    };

    match entropia {
        Entropia::Cavlc => {
            let mut w_idr = BitWriter::new();
            escribir_cabecera_corte(&mut w_idr, cab_idr);
            w_idr.write_ue(MB_I_PCM);
            escribir_muestras_pcm(&mut w_idr, 10, 10, &y_izq, &c_izq, &c_izq);
            w_idr.write_ue(MB_I_PCM);
            escribir_muestras_pcm(&mut w_idr, 10, 10, &y_der, &c_der, &c_der);
            w_idr.rbsp_trailing_bits();
            anadir_nal(&mut f, NAL_IDR, &w_idr.into_bytes());

            let mut w_p = BitWriter::new();
            escribir_cabecera_corte(&mut w_p, cab_p);
            // MB 0: mvd = (-4, 0)
            w_p.write_ue(0);
            w_p.write_ue(MB_P_L0_16X16);
            w_p.write_se(MVD_NEG4);
            w_p.write_se(0);
            w_p.write_ue(CODENUM_CBP_INTER_CERO);
            // MB 1: mvd = (+4, 0) -> mv_pred = (-4, 0) (cláusula 8.4.1.3.1) -> mv = (0, 0)
            w_p.write_ue(0);
            w_p.write_ue(MB_P_L0_16X16);
            w_p.write_se(MVD_POS4);
            w_p.write_se(0);
            w_p.write_ue(CODENUM_CBP_INTER_CERO);
            w_p.rbsp_trailing_bits();
            anadir_nal(&mut f, NAL_CORTE_REF, &w_p.into_bytes());
        }
        Entropia::Cabac => {
            let mut r_idr = cabecera_corte_cabac(cab_idr);
            let mut ci = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            ci.decision(ctx::MB_TYPE_I, 1);
            r_idr.extend(ci.terminar());
            r_idr.extend(empaquetar_pcm_bytes(10, 10, &y_izq, &c_izq, &c_izq));
            ci.reiniciar_motor();
            ci.terminacion_0();
            ci.decision(ctx::MB_TYPE_I + 1, 1);
            r_idr.extend(ci.terminar());
            r_idr.extend(empaquetar_pcm_bytes(10, 10, &y_der, &c_der, &c_der));
            ci.reiniciar_motor();
            r_idr.extend(ci.terminar());
            anadir_nal(&mut f, NAL_IDR, &r_idr);

            let mut r_p = cabecera_corte_cabac(cab_p);
            let mut cp = Codificador::nuevo(QP_P, CABAC_INIT_IDC + 1);
            // MB 0
            cp.decision(ctx::SKIP_P, 0);
            for c_idx in ctx::MB_TYPE_P {
                cp.decision(c_idx, 0);
            }
            cabac_mvd_pequeno(&mut cp, ctx::MVD_X, 0, MVD_NEG4);
            cabac_mvd_pequeno(&mut cp, ctx::MVD_Y, 0, 0);
            cabac_cbp_cero_420(&mut cp, false);
            cp.terminacion_0();
            // MB 1: vecino izq no saltado (SKIP_P+1), |mvd_A_x| = 4 > 2 (inc0 = 1, cláusula 9.3.3.1.1.7)
            cp.decision(ctx::SKIP_P + 1, 0);
            for c_idx in ctx::MB_TYPE_P {
                cp.decision(c_idx, 0);
            }
            cabac_mvd_pequeno(&mut cp, ctx::MVD_X, 1, MVD_POS4);
            cabac_mvd_pequeno(&mut cp, ctx::MVD_Y, 0, 0);
            cabac_cbp_cero_420(&mut cp, true);
            r_p.extend(cp.terminar());
            anadir_nal(&mut f, NAL_CORTE_REF, &r_p);
        }
    }
    f
}

// ============================================================================
// BARRERA 6: Escapes CAVLC (level_prefix 16, 18, 25), CABAC (> 2^16) y errores
// ============================================================================

/// Barrera 6a/6b: flujo IDR 1×1 MB de 14 bits (`SliceQPY = -36`, `QP′Y = 0`, `bypass = 0`) con un
/// único coeficiente DC `I_16x16` igual a `nivel` (en `lp = 25` usa [`EscaladoSps::LumaIntraUno`]
/// para mantener `dcY = 327_363 < 2^21` conforme a cláusula 8.5.10).
pub fn flujo_barrera_escape_valido(
    entropia: Entropia,
    nivel: i32,
    escalado: EscaladoSps,
) -> Vec<u8> {
    let mbs = [MbI16Dc {
        mb_qp_delta: 0,
        dc_luma: nivel,
        con_croma_dc: false,
        dc_cb: 0,
        dc_cr: 0,
    }];
    flujo_fila_i16_dc(
        ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma: 14,
            bits_croma: 14,
            bypass: false,
            escalado,
            max_refs: 0,
            ancho_mbs: 1,
        },
        ConfigPps {
            id: 0,
            entropia,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        },
        ConfigCorte {
            imagen: TipoImagen::Idr,
            pps_id: 0,
            entropia,
            frame_num: 0,
            poc_lsb: 0,
            slice_qp_delta: -62, // 26 - 62 = -36 = -QpBdOffsetY -> QP′Y = 0
            deblock_idc: SIN_FILTRO,
            pesos: None,
        },
        &mbs,
    )
}

/// Barrera 6c: flujo CABAC de 14 bits con un prefijo UEG0 de 25 unos (más que el tope de 20,
/// `PREFIJO_EG0_NIVEL_MAX`), que debe dar error de flujo y nunca pánico ni truncado silencioso.
pub fn flujo_barrera_cabac_ueg0_excesivo() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma: 14,
            bits_croma: 14,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            id: 0,
            entropia: Entropia::Cabac,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
        pps_id: 0,
        entropia: Entropia::Cabac,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: -62,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let mut r = cabecera_corte_cabac(cab);
    let mut c = Codificador::nuevo(-36, MODELO_I);
    cabac_mb_type_i16_dc(&mut c, false, false);
    c.decision(ctx::CHROMA_PRED, 0);
    cabac_mb_qp_delta(&mut c, 0, false);
    c.decision(ctx::CBF_I16_DC + 3, 1);
    c.decision(ctx::SIG0_I16_DC, 1);
    c.decision(ctx::LAST0_I16_DC, 1);
    c.decision(ctx::ONE_I16_DC, 1);
    for _ in 0..13 {
        c.decision(ctx::ABS_I16_DC, 1);
    }
    for _ in 0..PREFIJO_UEG0_EXCESIVO {
        c.bypass(1);
    }
    c.bypass(0);
    for _ in 0..PREFIJO_UEG0_EXCESIVO {
        c.bypass(0);
    }
    c.bypass(0);
    r.extend(c.terminar());
    anadir_nal(&mut f, NAL_IDR, &r);
    f
}

/// Barrera 6d: flujo CAVLC de 14 bits con `level_prefix = 33` (> tope 32), que debe dar error de
/// flujo y nunca pánico ni truncado.
pub fn flujo_barrera_cavlc_level_prefix_excesivo() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_420,
            bits_luma: 14,
            bits_croma: 14,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            id: 0,
            entropia: Entropia::Cavlc,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let mut w = BitWriter::new();
    escribir_cabecera_corte(
        &mut w,
        ConfigCorte {
            imagen: TipoImagen::Idr,
            pps_id: 0,
            entropia: Entropia::Cavlc,
            frame_num: 0,
            poc_lsb: 0,
            slice_qp_delta: -62,
            deblock_idc: SIN_FILTRO,
            pesos: None,
        },
    );
    w.write_ue(MB_I16_DC_SIN_CBP);
    w.write_ue(0); // intra_chroma_pred_mode
    w.write_se(0); // mb_qp_delta
    w.write_bits(0b000_101, 6); // tc=1, t1=0
    for _ in 0..LEVEL_PREFIX_EXCESIVO {
        w.write_bit(false);
    }
    w.write_bit(true);
    w.write_bits(0, 30); // sufijo ficticio
    w.write_bit(true); // total_zeros = 0
    w.rbsp_trailing_bits();
    anadir_nal(&mut f, NAL_IDR, &w.into_bytes());
    f
}

// ============================================================================
// BARRERA 7: Monocromo 4:0:0 de 10 bits y 4:0:0 con BitDepthY 8 y BitDepthC 10
// ============================================================================

/// Flujo monocromo (4:0:0, cláusula 7.4.2.1.1 nota 5) de 2×1 MBs: MB 0 `I_16x16` DC
/// (sin vecinos -> `1 << (BitDepthY - 1)`), MB 1 `I_PCM` sin croma con valor `muestra_pcm`.
pub fn flujo_barrera_monocromo(
    bits_luma: u8,
    bits_croma: u8,
    muestra_pcm: u16,
    entropia: Entropia,
) -> Vec<u8> {
    let y_pcm = vec![muestra_pcm; LADO_MB_LUMA * LADO_MB_LUMA];
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_10,
            croma_idc: CROMA_400,
            bits_luma,
            bits_croma,
            bypass: false,
            escalado: EscaladoSps::Plano16,
            max_refs: 0,
            ancho_mbs: 2,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            id: 0,
            entropia,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
        pps_id: 0,
        entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I16_DC_SIN_CBP);
            // Sin intra_chroma_pred_mode en 4:0:0 (cláusula 7.3.5.1).
            w.write_se(0);
            escribir_i16_dc_cavlc(&mut w, 0);
            w.write_ue(MB_I_PCM);
            escribir_muestras_pcm(&mut w, bits_luma, bits_croma, &y_pcm, &[], &[]);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            cabac_mb_type_i16_dc(&mut c, false, false);
            cabac_mb_qp_delta(&mut c, 0, false);
            c.decision(ctx::CBF_I16_DC + 3, 0);
            c.terminacion_0();
            c.decision(ctx::MB_TYPE_I + 1, 1); // vecino izq = I_16x16
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_bytes(
                bits_luma,
                bits_croma,
                &y_pcm,
                &[],
                &[],
            ));
            c.reiniciar_motor();
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// BARRERA 8: Puerta del bypass con QP′Y == 0 vs QPY == 0 (añadido 1)
// ============================================================================

/// Barrera 8 (10 bits, `QpBdOffsetY = 12`, `qpprime_y_zero_transform_bypass_flag = 1`, cláusula 7.4.5.1
/// ):
/// - Con `qpy = 0` (`QP′Y = 12 != 0`): `TransformBypassModeFlag = 0`, se decodifica normal
///   (`dc = 64 -> r = 10 -> 522`).
/// - Con `qpy = -12` (`QP′Y = 0`): `TransformBypassModeFlag = 1`, debe rechazarse con
///   `DecodeError::Unsupported` distinto de `"bit depth > 8"`.
pub fn flujo_barrera_puerta_bypass(qpy: i32, entropia: Entropia) -> Vec<u8> {
    let mbs = [MbI16Dc {
        mb_qp_delta: 0,
        dc_luma: 64,
        con_croma_dc: false,
        dc_cb: 0,
        dc_cr: 0,
    }];
    flujo_fila_i16_dc(
        ConfigSps {
            perfil: PERFIL_HIGH_444_PRED,
            croma_idc: CROMA_420,
            bits_luma: 10,
            bits_croma: 10,
            bypass: true,
            escalado: EscaladoSps::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
        },
        ConfigPps {
            id: 0,
            entropia,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        },
        ConfigCorte {
            imagen: TipoImagen::Idr,
            pps_id: 0,
            entropia,
            frame_num: 0,
            poc_lsb: 0,
            slice_qp_delta: qpy - PIC_INIT_QP,
            deblock_idc: SIN_FILTRO,
            pesos: None,
        },
        &mbs,
    )
}
