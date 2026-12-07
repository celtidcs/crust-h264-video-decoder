//! Generadores de flujos Annex B 4:2:2 (`ChromaArrayType = 2`) para las barreras B1–B12 de
//! de 4:2:2, más el alcance 4:4:4 (`I_PCM`) y el truncamiento.
//!
//! Todos los flujos son conformes con UIT-T H.264 (V15, 08/2024)
//! (`profile_idc = 122` High 4:2:2 para 8..10 bits y `244` High 4:4:4 Predictive para 14 bits) y
//! aptos para contrastarse muestra a muestra contra JM 19.0 (`ldecod`).

use super::cabac::{Codificador, MODELO_I};
use super::entropia::{
    cabac_bloque_4x4, cabac_bloque_croma_dc_422, cabac_bloque_luma_8x8, cabac_cbp_422,
    cabac_intra_chroma_pred_mode, cabac_intra_pred_mode_prev, cabac_mb_qp_delta,
    cabac_mb_type_b_bi_16x16, cabac_mb_type_i16, cabac_mb_type_i_nxn, cabac_mb_type_p_ipcm_prefijo,
    cabac_mb_type_p_l0_16x16, cabac_mvd_comp, cabac_transform_size_8x8, ctx, empaquetar_pcm_bytes,
    escribir_croma_dc_422_cavlc, escribir_luma_8x8_cavlc, escribir_muestras_pcm, RejillaCromaAc422,
    BITS_COEFF_TOKEN_NC_GE_8, COEFF_TOKEN_NC_GE_8_CERO, CTX_CROMA_AC, CTX_I16_DC, CTX_LUMA_4X4,
};
use crust_h264_common::cavlc;
use crust_h264_common::BitWriter;

/// Lado de un macrobloque de luma en muestras (cláusula 6.2).
pub const LADO_MB_LUMA: usize = 16;
/// Ancho de un macrobloque de croma 4:2:2 en muestras (`MbWidthC = 8`, tabla 6-1).
const ANCHO_MB_CROMA_422: usize = 8;
/// Alto de un macrobloque de croma 4:2:2 en muestras (`MbHeightC = 16`, tabla 6-1).
const ALTO_MB_CROMA_422: usize = 16;

/// Cabeceras NAL (cláusula 7.3.1, tabla 7-1).
const NAL_SPS: u8 = 0x67;
const NAL_PPS: u8 = 0x68;
const NAL_IDR: u8 = 0x65;
const NAL_CORTE_REF: u8 = 0x41;

/// `profile_idc` del perfil High 4:2:2 (cláusula A.2.6).
const PERFIL_HIGH_422: u32 = 122;
/// `profile_idc` del perfil High 4:4:4 Predictive (cláusula A.2.7), válido para
/// 4:2:2 a 14 bits y para la prueba de alcance 4:4:4.
const PERFIL_HIGH_444_PRED: u32 = 244;
/// `level_idc` 4.0 (cláusula A.3).
const NIVEL_40: u32 = 40;

/// `chroma_format_idc` 4:2:2 (tabla 6-1).
const CROMA_422: u32 = 2;
/// `chroma_format_idc` 4:4:4 (tabla 6-1), usado solo en la prueba de rechazo (criterio (a)).
const CROMA_444: u32 = 3;

/// `slice_type` (tabla 7-6; +5: toda la imagen del mismo tipo).
const CORTE_P: u32 = 5;
const CORTE_B: u32 = 6;
const CORTE_I: u32 = 7;

/// `disable_deblocking_filter_idc` (cláusula 7.4.3).
const FILTRO_ACTIVO: u32 = 0;
const SIN_FILTRO: u32 = 1;

/// `mb_type` en cortes I, P y B (tablas 7-11, 7-13 y 7-14).
const MB_I_NXN: u32 = 0;
const MB_I16_DC_SIN_CBP: u32 = 3;
const MB_I16_DC_CROMA_DC: u32 = 7;
const MB_I16_DC_CROMA_AC: u32 = 11;
const MB_I_PCM: u32 = 25;
const MB_P_L0_16X16: u32 = 0;
const MB_P_I_PCM: u32 = 30;
const MB_B_BI_16X16: u32 = 3;

/// `weighted_bipred_idc` 1: ponderación explícita en cortes B (cláusula 8.4.3).
const BIPRED_EXPLICITA: u32 = 1;
/// `pic_init_qp` por defecto (`pic_init_qp_minus26 = 0`, ec. 7-32).
const PIC_INIT_QP: i32 = 26;
/// `cabac_init_idc = 0` en cortes P y B (modelo 1 en `Codificador::nuevo`).
const CABAC_INIT_IDC: usize = 0;

/// Modo de codificación entrópica del flujo sintético.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entropia {
    /// CAVLC (`entropy_coding_mode_flag = 0`, cláusula 9.2).
    Cavlc,
    /// CABAC (`entropy_coding_mode_flag = 1`, cláusula 9.3).
    Cabac,
}

/// Selección de listas de escalado en el SPS 4:2:2 (cláusula 7.3.2.1.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EscaladoSps422 {
    /// Sin matrices (`Flat_4x4_16` y `Flat_8x8_16`).
    Plano16,
    /// B12b: `4x4[0] = 16` (Y), `4x4[1] = 32` (Cb), `4x4[2] = 48` (Cr) y `8x8[0] = 64` (Y 8×8).
    CromaPersonalizado,
}

/// Parámetros del SPS sintético (cláusula 7.3.2.1.1).
#[derive(Clone, Copy)]
struct ConfigSps {
    perfil: u32,
    croma_idc: u32,
    bits_luma: u8,
    bits_croma: u8,
    escalado: EscaladoSps422,
    max_refs: u32,
    ancho_mbs: u32,
    alto_mbs: u32,
    recorte: Option<(u32, u32, u32, u32)>,
}

/// Parámetros del PPS sintético (cláusula 7.3.2.2).
#[derive(Clone, Copy)]
struct ConfigPps {
    entropia: Entropia,
    transform_8x8: bool,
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

/// Tabla de ponderación explícita (cláusula 7.3.3.2).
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
    entropia: Entropia,
    frame_num: u32,
    poc_lsb: u32,
    slice_qp_delta: i32,
    deblock_idc: u32,
    pesos: Option<TablaPesos>,
}

/// Fronteras de croma para las barreras B5 de predicción intra 8×16 (`2×2` MBs).
pub struct BordesIntraCroma {
    /// Esquina superior izquierda `p[-1, -1]` en Cb y Cr.
    pub esquina: (u16, u16),
    /// Borde superior `p[0..8, -1]` en Cb y Cr.
    pub superior: ([u16; 8], [u16; 8]),
    /// Borde izquierdo `p[-1, 0..16]` en Cb y Cr.
    pub izquierdo: ([u16; 16], [u16; 16]),
}

/// Añade una unidad NAL Annex B con prevención de emulación (cláusula 7.4.1.1).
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

/// Escribe una lista de escalado plana de `tam` entradas con peso constante `peso` (cláusula 7.3.2.1.1.1,
/// `lastScale = 8` inicial -> `delta_0 = peso - 8`, resto `0`).
fn escribir_lista_escalado_plana(w: &mut BitWriter, tam: usize, peso: i32) {
    w.write_se(peso - 8);
    for _ in 1..tam {
        w.write_se(0);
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
    if cfg.croma_idc == CROMA_444 {
        w.write_bit(false); // separate_colour_plane_flag
    }
    w.write_ue(u32::from(cfg.bits_luma - 8));
    w.write_ue(u32::from(cfg.bits_croma - 8));
    w.write_bit(false); // qpprime_y_zero_transform_bypass_flag
    match cfg.escalado {
        EscaladoSps422::Plano16 => w.write_bit(false),
        EscaladoSps422::CromaPersonalizado => {
            w.write_bit(true); // seq_scaling_matrix_present_flag (8 listas para 4:2:2)
            for &(presente, peso) in &[(true, 16), (true, 32), (true, 48)] {
                w.write_bit(presente);
                escribir_lista_escalado_plana(&mut w, 16, peso);
            }
            for _ in 3..6 {
                w.write_bit(false); // Inter 4x4: respaldo A
            }
            w.write_bit(true); // lista 6 (Intra 8x8 Y) = plano 64
            escribir_lista_escalado_plana(&mut w, 64, 64);
            w.write_bit(false); // lista 7 (Inter 8x8 Y): respaldo A
        }
    }
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(0); // pic_order_cnt_type
    w.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4
    w.write_ue(cfg.max_refs);
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(cfg.ancho_mbs - 1);
    w.write_ue(cfg.alto_mbs - 1);
    w.write_bit(true); // frame_mbs_only_flag
    w.write_bit(true); // direct_8x8_inference_flag
    if let Some((izq, der, sup, inf)) = cfg.recorte {
        w.write_bit(true);
        w.write_ue(izq);
        w.write_ue(der);
        w.write_ue(sup);
        w.write_ue(inf);
    } else {
        w.write_bit(false);
    }
    w.write_bit(false); // vui_parameters_present_flag
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Construye un RBSP de PPS (cláusula 7.3.2.2).
fn construir_pps(cfg: ConfigPps) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // pic_parameter_set_id
    w.write_ue(0); // seq_parameter_set_id
    w.write_bit(cfg.entropia == Entropia::Cabac);
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    w.write_ue(0); // num_slice_groups_minus1
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_bit(cfg.ponderada_p);
    w.write_bits(cfg.bipred_idc, 2);
    w.write_se(0); // pic_init_qp_minus26
    w.write_se(0); // pic_init_qs_minus26
    w.write_se(cfg.cqp1);
    w.write_bit(true); // deblocking_filter_control_present_flag
    w.write_bit(false); // constrained_intra_pred_flag
    w.write_bit(false); // redundant_pic_cnt_present_flag
    if cfg.transform_8x8 || cfg.cqp2 != cfg.cqp1 {
        w.write_bit(cfg.transform_8x8);
        w.write_bit(false); // pic_scaling_matrix_present_flag
        w.write_se(cfg.cqp2);
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Escribe una lista L0 o L1 de `pred_weight_table` (cláusula 7.3.3.2).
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

/// Escribe una cabecera de corte (cláusula 7.3.3).
fn escribir_cabecera_corte(w: &mut BitWriter, cfg: ConfigCorte) {
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(match cfg.imagen {
        TipoImagen::Idr => CORTE_I,
        TipoImagen::P => CORTE_P,
        TipoImagen::B => CORTE_B,
    });
    w.write_ue(0); // pic_parameter_set_id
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

/// Cabecera de corte CABAC alineada a octeto con `cabac_alignment_one_bit` (cláusula 7.3.4).
fn cabecera_corte_cabac(cfg: ConfigCorte) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, cfg);
    while !w.is_byte_aligned() {
        w.write_bit(true);
    }
    w.into_bytes()
}

/// Muestras de un macrobloque `I_PCM` 4:2:2 (`256` Y, `128` Cb, `128` Cr).
struct MuestrasPcm422 {
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
}

impl MuestrasPcm422 {
    fn uniforme(y: u16, u: u16, v: u16) -> Self {
        Self {
            y: vec![y; LADO_MB_LUMA * LADO_MB_LUMA],
            u: vec![u; ANCHO_MB_CROMA_422 * ALTO_MB_CROMA_422],
            v: vec![v; ANCHO_MB_CROMA_422 * ALTO_MB_CROMA_422],
        }
    }

    fn desde_fn(
        fy: impl Fn(usize, usize) -> u16,
        fu: impl Fn(usize, usize) -> u16,
        fv: impl Fn(usize, usize) -> u16,
    ) -> Self {
        let mut y = Vec::with_capacity(LADO_MB_LUMA * LADO_MB_LUMA);
        for row in 0..LADO_MB_LUMA {
            for col in 0..LADO_MB_LUMA {
                y.push(fy(col, row));
            }
        }
        let mut u = Vec::with_capacity(ANCHO_MB_CROMA_422 * ALTO_MB_CROMA_422);
        let mut v = Vec::with_capacity(ANCHO_MB_CROMA_422 * ALTO_MB_CROMA_422);
        for row in 0..ALTO_MB_CROMA_422 {
            for col in 0..ANCHO_MB_CROMA_422 {
                u.push(fu(col, row));
                v.push(fv(col, row));
            }
        }
        Self { y, u, v }
    }
}

/// Construye el RBSP de un corte IDR compuesto únicamente por macrobloques `I_PCM` en rejilla
/// `ancho_mbs × alto_mbs` (orden raster).
fn construir_idr_ipcm(
    entropia: Entropia,
    bits_luma: u8,
    bits_croma: u8,
    ancho_mbs: usize,
    mbs: &[MuestrasPcm422],
    deblock_idc: u32,
) -> Vec<u8> {
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
        entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc,
        pesos: None,
    };
    match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for mb in mbs {
                w.write_ue(MB_I_PCM);
                escribir_muestras_pcm(&mut w, bits_luma, bits_croma, &mb.y, &mb.u, &mb.v);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            for (idx, mb) in mbs.iter().enumerate() {
                let mb_x = idx % ancho_mbs;
                let mb_y = idx / ancho_mbs;
                let inc = usize::from(mb_x > 0) + usize::from(mb_y > 0);
                c.decision(ctx::MB_TYPE_I + inc, 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_bytes(
                    bits_luma, bits_croma, &mb.y, &mb.u, &mb.v,
                ));
                c.reiniciar_motor();
                if idx + 1 < mbs.len() {
                    c.terminacion_0();
                } else {
                    r.extend(c.terminar());
                }
            }
            r
        }
    }
}

/// Construye un flujo IDR 1×1 MB `I_16x16_2_1_0` con `ChromaDCLevel` explícito en Cb y Cr.
fn flujo_i16_croma_dc_unico(
    sps: ConfigSps,
    pps: ConfigPps,
    slice_qp_delta: i32,
    dc_cb: [i32; 8],
    dc_cr: [i32; 8],
) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps(sps));
    anadir_nal(&mut f, NAL_PPS, &construir_pps(pps));
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
        entropia: pps.entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp = match pps.entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I16_DC_CROMA_DC);
            w.write_ue(0); // intra_chroma_pred_mode = DC
            w.write_se(0); // mb_qp_delta = 0
            cavlc::encode_residual_block(&mut w, &[0; 16], 16, 0);
            escribir_croma_dc_422_cavlc(&mut w, &dc_cb);
            escribir_croma_dc_422_cavlc(&mut w, &dc_cr);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP + slice_qp_delta, MODELO_I);
            cabac_mb_type_i16(&mut c, 0, false, 1, 2);
            cabac_intra_chroma_pred_mode(&mut c, 0, 0);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_4x4(&mut c, &[0; 16], CTX_I16_DC, true, true);
            cabac_bloque_croma_dc_422(&mut c, &dc_cb, true, true);
            cabac_bloque_croma_dc_422(&mut c, &dc_cr, true, true);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// B1 y B2 — Chroma DC 2×4 en CAVLC (nC = -2, tabla 9-9b) y CABAC (ec. 9-22, 9-24)
// ============================================================================

/// B1 (CAVLC) y B2a/B2b (CABAC): 1×1 MB, 8/8 bits, `QPY = 26`, `ChromaDCLevel` arbitrarios.
pub fn flujo_b1_b2_croma_dc(entropia: Entropia, dc_cb: [i32; 8], dc_cr: [i32; 8]) -> Vec<u8> {
    flujo_i16_croma_dc_unico(
        ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        },
        ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        },
        0,
        dc_cb,
        dc_cr,
    )
}

// ============================================================================
// B3 — Decuantización DC 2×4 con qPDC = QP′C + 3 (ec. 8-327..8-329)
// ============================================================================

/// B3a (`8/8`, `QPY = 35`, `lv0 = 1`), B3b (`10/10`, `QPY = 25`, `lv0 = 1`) y B3c (`8/8`,
/// `QPY = 24`, `lv0 = 4`).
pub fn flujo_b3_qpdc(entropia: Entropia, bits: u8, slice_qp_delta: i32, lv0: i32) -> Vec<u8> {
    flujo_i16_croma_dc_unico(
        ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: bits,
            bits_croma: bits,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        },
        ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        },
        slice_qp_delta,
        [lv0, 0, 0, 0, 0, 0, 0, 0],
        [0; 8],
    )
}

// ============================================================================
// B4 — Vecinos Chroma AC en rejilla 8×16 (idx = 6 vs idx = 2, cláusula 6.4.11.5 / cláusula 6.4.13.2)
// ============================================================================

/// B4: 1×2 MBs (`16×32` luma, `8×32` croma), 8/8 bits, `QPY = 26`.
/// MB (0, 0): `Cb AC[6]` tiene `[1, 1, 0..0]` (`TotalCoeff = 2`), `AC[2]` es 0.
/// MB (0, 1): `Cb AC[0]` tiene `[1, 0..0]` (`TotalCoeff = 1`), vecino superior = `idx = 6`.
pub fn flujo_b4_vecinos_ac(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 2,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
        entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };

    let mut ac_mb0 = [[[0i32; 15]; 8]; 2];
    ac_mb0[0][6][0] = 1;
    ac_mb0[0][6][1] = 1;
    let mut ac_mb1 = [[[0i32; 15]; 8]; 2];
    ac_mb1[0][0][0] = 1;
    let ac_por_mb = [ac_mb0, ac_mb1];

    let mut rej = RejillaCromaAc422::nueva(1, 2);
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for (mb_y, ac_mb) in ac_por_mb.iter().enumerate() {
                w.write_ue(MB_I16_DC_CROMA_AC);
                w.write_ue(0); // Intra_Chroma_DC
                w.write_se(0); // mb_qp_delta = 0
                cavlc::encode_residual_block(&mut w, &[0; 16], 16, 0);
                escribir_croma_dc_422_cavlc(&mut w, &[0; 8]);
                escribir_croma_dc_422_cavlc(&mut w, &[0; 8]);
                for (plano, bloques) in ac_mb.iter().enumerate() {
                    for (idx, blk) in bloques.iter().enumerate() {
                        let nc = rej.nc_cavlc(plano, 0, mb_y, idx);
                        let tc = cavlc::encode_residual_block(&mut w, blk, 15, nc);
                        rej.fijar_bloque(plano, 0, mb_y, idx, tc as u8);
                    }
                }
                rej.marcar_disponible(0, mb_y);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            for (mb_y, ac_mb) in ac_por_mb.iter().enumerate() {
                // MB (0,0): sin vecinos (inc=0); MB (0,1): vecino superior I_16x16 (inc=1).
                let inc_mbt = usize::from(mb_y > 0);
                cabac_mb_type_i16(&mut c, inc_mbt, false, 2, 2);
                cabac_intra_chroma_pred_mode(&mut c, 0, 0);
                cabac_mb_qp_delta(&mut c, 0, false);
                // Vecino izq no disponible (Intra -> true); superior no disponible en mb_y=0 (true)
                // y disponible con DC = 0 en mb_y=1 (false).
                let nb_dc = mb_y == 0;
                cabac_bloque_4x4(&mut c, &[0; 16], CTX_I16_DC, true, nb_dc);
                cabac_bloque_croma_dc_422(&mut c, &[0; 8], true, nb_dc);
                cabac_bloque_croma_dc_422(&mut c, &[0; 8], true, nb_dc);
                for (plano, bloques) in ac_mb.iter().enumerate() {
                    for (idx, blk) in bloques.iter().enumerate() {
                        let (na, nb) = rej.cbf_cabac(plano, 0, mb_y, idx, true);
                        let hay = cabac_bloque_4x4(&mut c, blk, CTX_CROMA_AC, na, nb);
                        rej.fijar_bloque(plano, 0, mb_y, idx, u8::from(hay));
                    }
                }
                rej.marcar_disponible(0, mb_y);
                if mb_y == 0 {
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

// ============================================================================
// B5 — Predicción intra de croma 8×16: Plane, DC, Horizontal y Vertical
// ============================================================================

/// B5a (`modo = 3` Plane), B5b (`modo = 0` DC) y B5c (`modo = 1` Horizontal, `modo = 2` Vertical):
/// 2×2 MBs (`32×32` luma, `16×32` croma), 8/8 bits. MB (0,0), (1,0) y (0,1) son `I_PCM`; MB (1,1)
/// es `I_16x16_2_0_0` sin residuo con el modo intra de croma solicitado.
pub fn flujo_b5_intra_croma(
    entropia: Entropia,
    modo_croma: u32,
    bordes: &BordesIntraCroma,
) -> Vec<u8> {
    let mb00 = MuestrasPcm422::uniforme(128, bordes.esquina.0, bordes.esquina.1);
    let mb10 = MuestrasPcm422::desde_fn(
        |_, _| 128,
        |x, _| bordes.superior.0[x],
        |x, _| bordes.superior.1[x],
    );
    let mb01 = MuestrasPcm422::desde_fn(
        |_, _| 128,
        |_, y| bordes.izquierdo.0[y],
        |_, y| bordes.izquierdo.1[y],
    );
    let pcms = [&mb00, &mb10, &mb01];

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 2,
            alto_mbs: 2,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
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
            for mb in pcms {
                w.write_ue(MB_I_PCM);
                escribir_muestras_pcm(&mut w, 8, 8, &mb.y, &mb.u, &mb.v);
            }
            w.write_ue(MB_I16_DC_SIN_CBP);
            w.write_ue(modo_croma);
            w.write_se(0);
            // Vecinos izq y sup son I_PCM -> nA = nB = 16 -> nC = 16 >= 8.
            w.write_bits(COEFF_TOKEN_NC_GE_8_CERO, BITS_COEFF_TOKEN_NC_GE_8);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            for (idx, mb) in pcms.iter().enumerate() {
                let inc = usize::from(idx > 0); // (0,0)->0, (1,0)->1 (izq), (0,1)->1 (sup)
                c.decision(ctx::MB_TYPE_I + inc, 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_bytes(8, 8, &mb.y, &mb.u, &mb.v));
                c.reiniciar_motor();
                c.terminacion_0();
            }
            // MB (1,1): vecinos izq y sup son I_PCM (inc = 2, cmode = 0, cbf_dc = 1).
            cabac_mb_type_i16(&mut c, 2, false, 0, 2);
            cabac_intra_chroma_pred_mode(&mut c, 0, modo_croma);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_4x4(&mut c, &[0; 16], CTX_I16_DC, true, true);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// B6 — Compensación de movimiento vertical de croma 4:2:2 (ec. 8-231..8-234)
// ============================================================================

/// Gradiente de referencia Cb de B6 en `(x, y)` (`x = 0..8, y = 0..32`).
pub fn ref_cb_b6(x: usize, y: usize) -> u16 {
    (20 + 6 * y + 4 * x) as u16
}

/// Gradiente de referencia Cr de B6 en `(x, y)` (`x = 0..8, y = 0..32`).
pub fn ref_cr_b6(x: usize, y: usize) -> u16 {
    (230 - 5 * y - 3 * x) as u16
}

/// B6: 2 cuadros (IDR + P), 1×2 MBs (`16×32` luma, `8×32` croma), 8/8 bits.
/// Cuadro 1: MB (0, 0) `mv = (0, -3)` (shift negativo + recorte superior `yIntC = -1 -> 0`) y
/// MB (0, 1) `mv = (3, 5)` (`mvd = (3, 8)` sobre `mvp = (0, -3)`, shift positivo + recorte
/// inferior `yIntC = 32 -> 31`, mata altura efectiva 16 de 4:2:0).
pub fn flujo_b6_mc_vertical(entropia: Entropia) -> Vec<u8> {
    let mb0 = MuestrasPcm422::desde_fn(|_, _| 128, ref_cb_b6, ref_cr_b6);
    let mb1 = MuestrasPcm422::desde_fn(
        |_, _| 128,
        |x, y| ref_cb_b6(x, y + ALTO_MB_CROMA_422),
        |x, y| ref_cr_b6(x, y + ALTO_MB_CROMA_422),
    );

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 1,
            ancho_mbs: 1,
            alto_mbs: 2,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm(entropia, 8, 8, 1, &[mb0, mb1], SIN_FILTRO),
    );

    let cab_p = ConfigCorte {
        imagen: TipoImagen::P,
        entropia,
        frame_num: 1,
        poc_lsb: 2,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp_p = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab_p);
            // MB (0, 0): mv = (0, -3), mvp = (0, 0) -> mvd = (0, -3).
            w.write_ue(0); // mb_skip_run
            w.write_ue(MB_P_L0_16X16);
            w.write_se(0);
            w.write_se(-3);
            cavlc::write_cbp_inter(&mut w, 0);
            // MB (0, 1): mv = (3, 5), mvp = mvB = (0, -3) (cláusula 8.4.1.3.1) -> mvd = (3, 8).
            w.write_ue(0); // mb_skip_run
            w.write_ue(MB_P_L0_16X16);
            w.write_se(3);
            w.write_se(8);
            cavlc::write_cbp_inter(&mut w, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_p);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            // MB (0, 0): sin vecinos.
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, -3);
            cabac_cbp_422(&mut c, None, None, 0);
            c.terminacion_0();
            // MB (0, 1): vecino sup = MB (0, 0) (no skip -> SKIP_P + 1; mvd_x = 0 -> inc 0;
            // |mvd_y| = 3 en [3, 32] -> inc 1; cbp = 0).
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 3);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 1, 8);
            cabac_cbp_422(&mut c, Some(0), None, 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_p);
    f
}

// ============================================================================
// B7 — Desbloqueo 4:2:2: I_8x8 (y = 4, 8, 12 y x = 4), P 8×8 (b8 = 0 y b8 = 2) y bS vertical
// ============================================================================

/// B7a: 1×1 MB `I_8x8` (`transform_size_8x8_flag = 1`), `QPY = 34` (`QPC = 32`, `qPDC = 35`),
/// `disable_deblocking_filter_idc = 0`.
/// - `Cb`: `ChromaDCLevel[0] = [0, 2, 0, 1, 0, 0, 0, 0]` -> franjas horizontales `[135, 130, 121, 126]`
///   que ejercitan `y = 4`, `y = 8` y `y = 12` con `t8x8 = 1`.
/// - `Cr`: `ChromaDCLevel[1] = [0, 0, 2, 0, 0, 0, 0, 0]` -> mitades verticales `133 | 124` que
///   ejercitan el borde vertical interno `x = 4` a lo largo de las 16 filas con `t8x8 = 1`.
pub fn flujo_b7a_desbloqueo_i8x8(entropia: Entropia) -> Vec<u8> {
    let dc_cb = [0, 2, 0, 1, 0, 0, 0, 0];
    let dc_cr = [0, 0, 2, 0, 0, 0, 0, 0];
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: true,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
        entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 8, // QPY = 34
        deblock_idc: FILTRO_ACTIVO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_NXN);
            w.write_bit(true); // transform_size_8x8_flag = 1
            for _ in 0..4 {
                w.write_bit(true); // prev_intra8x8_pred_mode_flag = 1 (DC = 2)
            }
            w.write_ue(0); // Intra_Chroma_DC
            cavlc::write_cbp_intra(&mut w, 16); // cbp_luma = 0, cbp_chroma = 1
            w.write_se(0); // mb_qp_delta = 0
            escribir_croma_dc_422_cavlc(&mut w, &dc_cb);
            escribir_croma_dc_422_cavlc(&mut w, &dc_cr);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP + 8, MODELO_I);
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 0, true);
            for _ in 0..4 {
                cabac_intra_pred_mode_prev(&mut c);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, 0);
            cabac_cbp_422(&mut c, None, None, 16);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_croma_dc_422(&mut c, &dc_cb, true, true);
            cabac_bloque_croma_dc_422(&mut c, &dc_cr, true, true);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// B7b: 2 cuadros (IDR `I_PCM` + P `P_L0_16x16` con `transform_size_8x8_flag = 1`), 1×1 MB,
/// `QPY = 34` (`QPC = 32`), `bloque_8x8` en `{0, 2}`:
/// - `bloque_8x8 = 0` (`cbp_luma = 1`): `y = 4` y `y = 8` tienen `bS = 2` solo en `x = 0..3`; `y = 12` `bS = 0`.
/// - `bloque_8x8 = 2` (`cbp_luma = 4`): `y = 4` tiene `bS = 0` mientras `y = 8` y `y = 12` tienen
///   `bS = 2` en `x = 0..3` (mata tomar el `bS` de `y = 4` del borde `y = 8`).
pub fn flujo_b7b_desbloqueo_p_8x8(entropia: Entropia, bloque_8x8: usize) -> Vec<u8> {
    assert!(bloque_8x8 == 0 || bloque_8x8 == 2);
    const FRANJAS_CB: [u16; 4] = [140, 128, 116, 128];
    const FRANJAS_CR: [u16; 4] = [116, 128, 140, 128];
    let mb0 = MuestrasPcm422::desde_fn(
        |_, _| 128,
        |_, y| FRANJAS_CB[y / 4],
        |_, y| FRANJAS_CR[y / 4],
    );

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 1,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: true,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm(entropia, 8, 8, 1, &[mb0], SIN_FILTRO),
    );

    let cbp = 1u32 << bloque_8x8;
    let mut scan8 = [0i32; 64];
    scan8[0] = 1;
    let cab_p = ConfigCorte {
        imagen: TipoImagen::P,
        entropia,
        frame_num: 1,
        poc_lsb: 2,
        slice_qp_delta: 8, // QPY = 34
        deblock_idc: FILTRO_ACTIVO,
        pesos: None,
    };
    let rbsp_p = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab_p);
            w.write_ue(0); // mb_skip_run
            w.write_ue(MB_P_L0_16X16);
            w.write_se(0);
            w.write_se(0);
            cavlc::write_cbp_inter(&mut w, cbp);
            w.write_bit(true); // transform_size_8x8_flag = 1
            w.write_se(0); // mb_qp_delta = 0
                           // Tanto para b8 = 0 como para b8 = 2 (b8=0..1 nulos): nC de sub 0..3 = [0, 1, 1, 0].
            escribir_luma_8x8_cavlc(&mut w, &scan8, [0, 1, 1, 0]);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_p);
            let mut c = Codificador::nuevo(PIC_INIT_QP + 8, CABAC_INIT_IDC + 1);
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_422(&mut c, None, None, cbp);
            cabac_transform_size_8x8(&mut c, 0, true);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_luma_8x8(&mut c, &scan8);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_p);
    f
}

/// B7c: 2 cuadros (IDR + P), 2×1 MBs, `QPY = 34` (`QPC = 32`), `t8x8 = 0`.
/// MB 0 `P_Skip`; MB 1 `P_L0_16x16` con un solo bloque luma 4×4 codificado (`luma4x4BlkIdx = 2`,
/// `y = 4..7`): el borde vertical `x = 8` de croma debe filtrar solo `y = 4..7` (`y / 4`, no `y / 2`).
pub fn flujo_b7c_desbloqueo_bs_vertical(entropia: Entropia) -> Vec<u8> {
    let mb0 = MuestrasPcm422::uniforme(128, 120, 136);
    let mb1 = MuestrasPcm422::uniforme(128, 136, 120);

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 1,
            ancho_mbs: 2,
            alto_mbs: 1,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm(entropia, 8, 8, 2, &[mb0, mb1], SIN_FILTRO),
    );

    let mut blk_uno = [0i32; 16];
    blk_uno[0] = 1;
    let cab_p = ConfigCorte {
        imagen: TipoImagen::P,
        entropia,
        frame_num: 1,
        poc_lsb: 2,
        slice_qp_delta: 8, // QPY = 34
        deblock_idc: FILTRO_ACTIVO,
        pesos: None,
    };
    let rbsp_p = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab_p);
            w.write_ue(1); // mb_skip_run = 1 (MB 0 P_Skip)
            w.write_ue(MB_P_L0_16X16);
            w.write_se(0);
            w.write_se(0);
            cavlc::write_cbp_inter(&mut w, 1); // cbp_luma = 1 (bloques 0..3)
            w.write_se(0); // mb_qp_delta = 0
            cavlc::encode_residual_block(&mut w, &[0; 16], 16, 0); // blk 0 (0,0)
            cavlc::encode_residual_block(&mut w, &[0; 16], 16, 0); // blk 1 (1,0)
            cavlc::encode_residual_block(&mut w, &blk_uno, 16, 0); // blk 2 (0,1)
            cavlc::encode_residual_block(&mut w, &[0; 16], 16, 1); // blk 3 (1,1): left=1, top=0
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_p);
            let mut c = Codificador::nuevo(PIC_INIT_QP + 8, CABAC_INIT_IDC + 1);
            // MB 0: P_Skip.
            c.decision(ctx::SKIP_P, 1);
            c.terminacion_0();
            // MB 1: vecino izquierdo P_Skip (mb_skip = true -> inc 0; mvd = 0 -> inc 0; cbp = 0).
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_422(&mut c, None, Some(0), 1);
            cabac_mb_qp_delta(&mut c, 0, false);
            // Inter -> vecinos no disponibles o P_Skip dan na = false, nb = false.
            cabac_bloque_4x4(&mut c, &[0; 16], CTX_LUMA_4X4, false, false); // blk 0
            cabac_bloque_4x4(&mut c, &[0; 16], CTX_LUMA_4X4, false, false); // blk 1
            cabac_bloque_4x4(&mut c, &blk_uno, CTX_LUMA_4X4, false, false); // blk 2
            cabac_bloque_4x4(&mut c, &[0; 16], CTX_LUMA_4X4, true, false); // blk 3: izq=blk2
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_p);
    f
}

// ============================================================================
// B8 — I_PCM 4:2:2 a 8 bits (512 B) y 10 bits (640 B + desbloqueo qPp = 0)
// ============================================================================

/// B8a: 2×1 MBs, 8/8 bits, `QPY = 26`, `SIN_FILTRO`.
/// MB 0 `I_PCM` (512 B) con mitades superior/inferior distintas en Cb y Cr; MB 1 `I_16x16_2_2_0`
/// con `Cb AC[4][0] = 1` (ejercita reinicio CABAC en byte 512 y `nA = 16` en CAVLC en `8×16`).
pub fn flujo_b8a_ipcm_8bits(entropia: Entropia) -> Vec<u8> {
    let mb0 = MuestrasPcm422::desde_fn(
        |_, _| 100,
        |_, y| if y < 8 { 110 } else { 190 },
        |_, y| if y < 8 { 60 } else { 210 },
    );
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 2,
            alto_mbs: 1,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
        entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };

    let mut ac_mb1 = [[[0i32; 15]; 8]; 2];
    ac_mb1[0][4][0] = 1;
    let mut rej = RejillaCromaAc422::nueva(2, 1);
    rej.marcar_ipcm(0, 0);

    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_PCM);
            escribir_muestras_pcm(&mut w, 8, 8, &mb0.y, &mb0.u, &mb0.v);
            w.write_ue(MB_I16_DC_CROMA_AC);
            w.write_ue(0); // Intra_Chroma_DC
            w.write_se(0);
            w.write_bits(COEFF_TOKEN_NC_GE_8_CERO, BITS_COEFF_TOKEN_NC_GE_8);
            escribir_croma_dc_422_cavlc(&mut w, &[0; 8]);
            escribir_croma_dc_422_cavlc(&mut w, &[0; 8]);
            for (plano, bloques) in ac_mb1.iter().enumerate() {
                for (idx, blk) in bloques.iter().enumerate() {
                    let nc = rej.nc_cavlc(plano, 1, 0, idx);
                    let tc = cavlc::encode_residual_block(&mut w, blk, 15, nc);
                    rej.fijar_bloque(plano, 1, 0, idx, tc as u8);
                }
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            c.decision(ctx::MB_TYPE_I, 1);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_bytes(8, 8, &mb0.y, &mb0.u, &mb0.v));
            c.reiniciar_motor();
            c.terminacion_0();
            cabac_mb_type_i16(&mut c, 1, false, 2, 2);
            cabac_intra_chroma_pred_mode(&mut c, 0, 0);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_4x4(&mut c, &[0; 16], CTX_I16_DC, true, true);
            cabac_bloque_croma_dc_422(&mut c, &[0; 8], true, true);
            cabac_bloque_croma_dc_422(&mut c, &[0; 8], true, true);
            for (plano, bloques) in ac_mb1.iter().enumerate() {
                for (idx, blk) in bloques.iter().enumerate() {
                    let (na, nb) = rej.cbf_cabac(plano, 1, 0, idx, true);
                    let hay = cabac_bloque_4x4(&mut c, blk, CTX_CROMA_AC, na, nb);
                    rej.fijar_bloque(plano, 1, 0, idx, u8::from(hay));
                }
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// Par `2×1` MBs (`MB 0 = I_PCM`, `MB 1 = I_16x16_2_1_0` con `ChromaDC` en Cb y Cr) con
/// desbloqueo activo, compartido por B8b (`10/10`) y B11a desbloqueo (`9/10` y `10/9`).
fn flujo_ipcm_mas_i16_desbloqueo(
    entropia: Entropia,
    bits_y: u8,
    bits_c: u8,
    slice_qp_delta: i32,
    pcm_vals: (u16, u16, u16),
    dc_cb: [i32; 8],
    dc_cr: [i32; 8],
) -> Vec<u8> {
    let mb0 = MuestrasPcm422::uniforme(pcm_vals.0, pcm_vals.1, pcm_vals.2);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: bits_y,
            bits_croma: bits_c,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 2,
            alto_mbs: 1,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
        entropia,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta,
        deblock_idc: FILTRO_ACTIVO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_PCM);
            escribir_muestras_pcm(&mut w, bits_y, bits_c, &mb0.y, &mb0.u, &mb0.v);
            w.write_ue(MB_I16_DC_CROMA_DC);
            w.write_ue(0);
            w.write_se(0);
            w.write_bits(COEFF_TOKEN_NC_GE_8_CERO, BITS_COEFF_TOKEN_NC_GE_8);
            escribir_croma_dc_422_cavlc(&mut w, &dc_cb);
            escribir_croma_dc_422_cavlc(&mut w, &dc_cr);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP + slice_qp_delta, MODELO_I);
            c.decision(ctx::MB_TYPE_I, 1);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_bytes(bits_y, bits_c, &mb0.y, &mb0.u, &mb0.v));
            c.reiniciar_motor();
            c.terminacion_0();
            cabac_mb_type_i16(&mut c, 1, false, 1, 2);
            cabac_intra_chroma_pred_mode(&mut c, 0, 0);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_4x4(&mut c, &[0; 16], CTX_I16_DC, true, true);
            cabac_bloque_croma_dc_422(&mut c, &dc_cb, true, true);
            cabac_bloque_croma_dc_422(&mut c, &dc_cr, true, true);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// B8b: `I_PCM` 4:2:2 a 10/10 bits (640 B) + desbloqueo en `x = 8` con `qPp = QPC(QPY = 0) = 0`.
pub fn flujo_b8b_ipcm_10bits_desbloqueo(entropia: Entropia) -> Vec<u8> {
    flujo_ipcm_mas_i16_desbloqueo(
        entropia,
        10,
        10,
        14, // QPY = 40 -> QPC = 36, QP′C = 48, qPDC = 51
        (500, 500, 540),
        [1, 0, 0, 0, 0, 0, 0, 0],
        [-1, 0, 0, 0, 0, 0, 0, 0],
    )
}

// ============================================================================
// B9 — Predicción ponderada explícita 4:2:2 P y B a 10 bits (cláusula 8.4.2.3.2 / cláusula 8.4.3)
// ============================================================================

/// B9a: 2 cuadros (IDR + P), 1×1 MB, 10/10 bits, `weighted_pred_flag = 1`.
/// Cuadro 0: `Cb = 400` (`y = 0..7`), `600` (`y = 8..15`), `Cr = 300`; Cuadro 1: `denom = 2`,
/// `w_Cb = 5, o_Cb = 3`, `w_Cr = 3, o_Cr = -5`.
pub fn flujo_b9a_ponderada_p(entropia: Entropia) -> Vec<u8> {
    let mb0 =
        MuestrasPcm422::desde_fn(|_, _| 500, |_, y| if y < 8 { 400 } else { 600 }, |_, _| 300);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 10,
            bits_croma: 10,
            escalado: EscaladoSps422::Plano16,
            max_refs: 1,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: true,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm(entropia, 10, 10, 1, &[mb0], SIN_FILTRO),
    );
    let cab_p = ConfigCorte {
        imagen: TipoImagen::P,
        entropia,
        frame_num: 1,
        poc_lsb: 2,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: Some(TablaPesos {
            denom_luma: 2,
            denom_croma: 2,
            l0: PesosLista {
                luma: (4, 0),
                cb: (5, 3),
                cr: (3, -5),
            },
            l1: None,
        }),
    };
    let rbsp_p = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab_p);
            w.write_ue(0);
            w.write_ue(MB_P_L0_16X16);
            w.write_se(0);
            w.write_se(0);
            cavlc::write_cbp_inter(&mut w, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_p);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_422(&mut c, None, None, 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_p);
    f
}

/// B9b: 3 cuadros (`I0` POC 0 + `P1` POC 4 `I_PCM` + `B2` POC 2 `B_Bi_16x16`), 1×1 MB, 10/10 bits,
/// `weighted_bipred_idc = 1`, `o0 + o1` impar en Cb (`1 + 2`) y en Cr (`-3 + 2`), con mitades
/// superior e inferior distintas en `L1` para cubrir las 16 filas de croma.
pub fn flujo_b9b_ponderada_b(entropia: Entropia) -> Vec<u8> {
    let mb_l0 = MuestrasPcm422::uniforme(500, 400, 300);
    let mb_l1 = MuestrasPcm422::desde_fn(
        |_, _| 500,
        |_, y| if y < 8 { 600 } else { 700 },
        |_, y| if y < 8 { 500 } else { 200 },
    );

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 10,
            bits_croma: 10,
            escalado: EscaladoSps422::Plano16,
            max_refs: 3,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: BIPRED_EXPLICITA,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm(entropia, 10, 10, 1, &[mb_l0], SIN_FILTRO),
    );

    // P1 (POC 4): referencia L1 codificada con I_PCM.
    let cab_p = ConfigCorte {
        imagen: TipoImagen::P,
        entropia,
        frame_num: 1,
        poc_lsb: 4,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp_p = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab_p);
            w.write_ue(0); // mb_skip_run
            w.write_ue(MB_P_I_PCM);
            escribir_muestras_pcm(&mut w, 10, 10, &mb_l1.y, &mb_l1.u, &mb_l1.v);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_p);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_ipcm_prefijo(&mut c);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_bytes(10, 10, &mb_l1.y, &mb_l1.u, &mb_l1.v));
            c.reiniciar_motor();
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_p);

    // B2 (POC 2): B_Bi_16x16 con o0 + o1 impar en Cb (1 + 2) y Cr (-3 + 2).
    let cab_b = ConfigCorte {
        imagen: TipoImagen::B,
        entropia,
        frame_num: 2,
        poc_lsb: 2,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: Some(TablaPesos {
            denom_luma: 2,
            denom_croma: 2,
            l0: PesosLista {
                luma: (4, 0),
                cb: (3, 1),
                cr: (5, -3),
            },
            l1: Some(PesosLista {
                luma: (4, 0),
                cb: (5, 2),
                cr: (3, 2),
            }),
        }),
    };
    let rbsp_b = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab_b);
            w.write_ue(0); // mb_skip_run
            w.write_ue(MB_B_BI_16X16);
            for _ in 0..4 {
                w.write_se(0);
            }
            cavlc::write_cbp_inter(&mut w, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_b);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            c.decision(ctx::SKIP_B, 0);
            cabac_mb_type_b_bi_16x16(&mut c, 0);
            for _ in 0..2 {
                cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            }
            cabac_cbp_422(&mut c, None, None, 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_b);
    f
}

// ============================================================================
// B10 — second_chroma_qp_index_offset != chroma_qp_index_offset (-12 vs +12)
// ============================================================================

/// B10: 1×1 MB, 8/8 bits, `QPY = 32`, `cqp1 = -12` (Cb `qPDC = 23 < 36`), `cqp2 = +12`
/// (Cr `qPDC = 40 >= 36`), mismo `ChromaDCLevel = [2, 0..0]` en Cb y Cr.
pub fn flujo_b10_segundo_cqp(entropia: Entropia) -> Vec<u8> {
    flujo_i16_croma_dc_unico(
        ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        },
        ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: -12,
            cqp2: 12,
        },
        6, // QPY = 32
        [2, 0, 0, 0, 0, 0, 0, 0],
        [2, 0, 0, 0, 0, 0, 0, 0],
    )
}

// ============================================================================
// B11 — Profundidades asimétricas (9/10 y 10/9) y 14/14 bits (qPDC = 78 y 3)
// ============================================================================

/// B11a (intra + `QP′C` + `qPDC`): 1×1 MB, `QPY = 24`, `lv0 = 2`, profundidades `(bits_y, bits_c)`.
pub fn flujo_b11a_asimetrico_intra(entropia: Entropia, bits_y: u8, bits_c: u8) -> Vec<u8> {
    flujo_i16_croma_dc_unico(
        ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: bits_y,
            bits_croma: bits_c,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        },
        ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        },
        -2, // QPY = 24
        [2, 0, 0, 0, 0, 0, 0, 0],
        [0; 8],
    )
}

/// B11a (desbloqueo asimétrico en `x = 8` con `QPY = 36 -> QPC = 34`, `qPav = 18`, `α_base = 5`):
/// - `9/10`: salto 11 < `α_C = 20` (SÍ filtra; con escala de luma `10` no filtraría).
/// - `10/9`: salto 11 >= `α_C = 10` (NO filtra; con escala de luma `20` filtraría erróneamente).
pub fn flujo_b11a_asimetrico_desbloqueo(entropia: Entropia, bits_y: u8, bits_c: u8) -> Vec<u8> {
    let (pcm, lv0) = if bits_y == 9 && bits_c == 10 {
        ((250, 500, 500), 1)
    } else {
        ((500, 250, 250), 2)
    };
    flujo_ipcm_mas_i16_desbloqueo(
        entropia,
        bits_y,
        bits_c,
        10, // QPY = 36 -> QPC = 34
        pcm,
        [lv0, 0, 0, 0, 0, 0, 0, 0],
        [0; 8],
    )
}

/// B11b: `14/14` bits en 4:2:2 (`profile_idc = 244`, `QpBdOffsetC = 36`), `qPDC = 78` (`QPY = 51`,
/// `slice_qp_delta = 25`, `lv0 = 1`) o `qPDC = 3` (`QPY = -36`, `slice_qp_delta = -62`, `lv0 = 32`).
pub fn flujo_b11b_14_bits(entropia: Entropia, slice_qp_delta: i32, lv0: i32) -> Vec<u8> {
    flujo_i16_croma_dc_unico(
        ConfigSps {
            perfil: PERFIL_HIGH_444_PRED,
            croma_idc: CROMA_422,
            bits_luma: 14,
            bits_croma: 14,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        },
        ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        },
        slice_qp_delta,
        [lv0, 0, 0, 0, 0, 0, 0, 0],
        [0; 8],
    )
}

// ============================================================================
// B12 — Recorte vertical impar (CropUnitY = 1) y listas de escalado de croma
// ============================================================================

/// B12a: 1×1 MB `I_PCM`, 8/8 bits, `left = 1, right = 0, top = 1, bottom = 2` -> `14×13` luma y
/// `7×13` croma (altura impar por `CropUnitY = 1`, cláusula 7.4.2.1.1 ec. 7-21..7-24).
pub fn flujo_b12a_recorte_impar(entropia: Entropia) -> Vec<u8> {
    let mb0 = MuestrasPcm422::desde_fn(
        |x, y| (y * 16 + x) as u16,
        |x, y| (y * 10 + x) as u16,
        |x, y| (200 - y * 10 + x) as u16,
    );
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: Some((1, 0, 1, 2)),
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm(entropia, 8, 8, 1, &[mb0], SIN_FILTRO),
    );
    f
}

/// B12b: 1×1 MB `I_8x8` (`t8x8 = 1`, `cbp = 16`), 8/8 bits, `QPY = 26` (`qPDC = 29`), con
/// `ScalingList4x4[0] = 16`, `[1] = 32` (Cb), `[2] = 48` (Cr) y `ScalingList8x8[0] = 64` (Y 8×8).
/// Comprueba que croma usa sus listas 4×4 propias y nunca la lista 8×8 de luma.
pub fn flujo_b12b_escalado_croma_8x8(entropia: Entropia) -> Vec<u8> {
    let dc = [2, 0, 0, 0, 0, 0, 0, 0];
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::CromaPersonalizado,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: true,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let cab = ConfigCorte {
        imagen: TipoImagen::Idr,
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
            w.write_ue(MB_I_NXN);
            w.write_bit(true); // transform_size_8x8_flag = 1
            for _ in 0..4 {
                w.write_bit(true); // prev_intra8x8_pred_mode_flag = 1 (DC)
            }
            w.write_ue(0); // Intra_Chroma_DC
            cavlc::write_cbp_intra(&mut w, 16);
            w.write_se(0);
            escribir_croma_dc_422_cavlc(&mut w, &dc);
            escribir_croma_dc_422_cavlc(&mut w, &dc);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 0, true);
            for _ in 0..4 {
                cabac_intra_pred_mode_prev(&mut c);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, 0);
            cabac_cbp_422(&mut c, None, None, 16);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_croma_dc_422(&mut c, &dc, true, true);
            cabac_bloque_croma_dc_422(&mut c, &dc, true, true);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// Límites de alcance (criterio (a): 4:4:4, rechazado en la 0.1 y decodificado desde la 0.2.0) y
// robustez (criterio (p))
// ============================================================================

/// Muestra `i` (barrido de trama) del plano `plano` (0 = Y, 1 = Cb, 2 = Cr) del `I_PCM` 4:4:4 de
/// [`flujo_ipcm_444`]: distinta en cada plano para que un cambio de orden o de plano se note.
pub fn muestra_ipcm_444(plano: usize, i: usize) -> u8 {
    const DESPLAZAMIENTO_PLANO: usize = 50;
    ((i * (2 * plano + 1) + DESPLAZAMIENTO_PLANO * plano) % 256) as u8
}

/// 1×1 MB `I_PCM` 4:4:4 de 8 bits (High 4:4:4 Predictive). Antes de la 0.2.0 debía rechazarse; desde
/// entonces se decodifica (criterio (a) de 4:2:2, convertido).
pub fn flujo_ipcm_444() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444_PRED,
            croma_idc: CROMA_444,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia: Entropia::Cavlc,
            transform_8x8: false,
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
            entropia: Entropia::Cavlc,
            frame_num: 0,
            poc_lsb: 0,
            slice_qp_delta: 0,
            deblock_idc: SIN_FILTRO,
            pesos: None,
        },
    );
    w.write_ue(MB_I_PCM);
    w.align_zero();
    // I_PCM 4:4:4 a 8 bits: 256 Y + 256 Cb + 256 Cr = 768 bytes (cláusula 7.3.5 y ec. 7-7).
    for plano in 0..3 {
        for i in 0..(LADO_MB_LUMA * LADO_MB_LUMA) {
            w.write_bits(u32::from(muestra_ipcm_444(plano, i)), 8);
        }
    }
    w.rbsp_trailing_bits();
    anadir_nal(&mut f, NAL_IDR, &w.into_bytes());
    f
}

/// Flujo 4:2:2 truncado en mitad del cuerpo `I_PCM` (antes de los 512 bytes de MB 0): debe
/// devolver error sin pánico ni lecturas fuera de los planos (criterio (p)).
pub fn flujo_ipcm_422_truncado(entropia: Entropia) -> Vec<u8> {
    let mut f = flujo_b8a_ipcm_8bits(entropia);
    let nuevo_tam = f.len().saturating_sub(200);
    f.truncate(nuevo_tam);
    f
}

// ============================================================================
// L1 y L2 — Límites: recorte con CropUnitY 1 cerca del alto y Skip fuera del relleno
// ============================================================================

/// `mb_type` `B_L0_16x16` en un corte B (tabla 7-14).
const MB_B_L0_16X16: u32 = 1;

/// L1: 1×1 MB `I_PCM` 4:2:2 de 8 bits con `frame_crop_top_offset = sup` y
/// `frame_crop_bottom_offset = inf`. Con `CropUnitY = SubHeightC = 1` (ec. 7-20, solo cuadros) el
/// alto entregado es `16 − (sup + inf)`. Con `sup + inf` entre 8 y 15 el flujo es conforme
/// (`(sup + inf) · CropUnitY < 16`), pero no lo sería con la `CropUnitY = 2` de 4:2:0: un
/// decodificador que validara la ventana con la unidad de 4:2:0 lo rechazaría.
pub fn flujo_l1_recorte_alto(entropia: Entropia, sup: u32, inf: u32) -> Vec<u8> {
    let mb0 = MuestrasPcm422::desde_fn(
        |x, y| (y * 16 + x) as u16,
        |x, y| (y * 10 + x) as u16,
        |x, y| (200 - y * 10 + x) as u16,
    );
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: Some((0, 0, sup, inf)),
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm(entropia, 8, 8, 1, &[mb0], SIN_FILTRO),
    );
    f
}

/// Tipo del macrobloque saltado de L2.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Salto {
    /// `P_Skip` en un corte P (cláusula 8.4.1.1).
    P,
    /// `B_Skip` con predicción directa espacial en un corte B (cláusula 8.4.1.2.2).
    B,
}

/// `mvd_l0[1]` del MB 0 de L2, en cuartos de muestra: 12 filas hacia abajo.
const MVD_Y_L2: i32 = 48;

/// Filas que el vector de L2 desplaza hacia abajo: `mv_y >> 2` en luma y, en 4:2:2, también en
/// croma (`yIntC = yAL / SubHeightC + (mvCLX[1] >> 2)`, ec. 8-232, con `mvCLX[1] = mvLX[1]`).
pub const DESPLAZAMIENTO_L2: usize = (MVD_Y_L2 >> 2) as usize;

/// Luma de referencia de L2 en `(x, y)` (`x, y = 0..32`).
pub fn ref_y_l2(x: usize, y: usize) -> u16 {
    (3 * y + x) as u16
}

/// Cb de referencia de L2 en `(x, y)` (`x = 0..16, y = 0..32`).
pub fn ref_cb_l2(x: usize, y: usize) -> u16 {
    (10 + 6 * y + 2 * x) as u16
}

/// Cr de referencia de L2 en `(x, y)` (`x = 0..16, y = 0..32`).
pub fn ref_cr_l2(x: usize, y: usize) -> u16 {
    (240 - 5 * y - 3 * x) as u16
}

/// `mb_type` `B_L0_16x16` en CABAC (`1 0 0`, tabla 9-37; bins en `27 + inc`, `27 + 3` y
/// `27 + 5`, porque `b1 = 0`, tabla 9-39).
fn cabac_mb_type_b_l0_16x16(c: &mut Codificador, inc: usize) {
    c.decision(ctx::MB_TYPE_B + inc, 1);
    c.decision(ctx::MB_TYPE_B + 3, 0);
    c.decision(ctx::MB_TYPE_B + 5, 0);
}

/// L2: 2 cuadros (IDR + P o B), 2×2 MBs (`32×32` luma, `16×32` croma), 8/8 bits, sin filtro.
/// - IDR: cuatro `I_PCM` con los gradientes [`ref_y_l2`], [`ref_cb_l2`] y [`ref_cr_l2`].
/// - Segundo cuadro: MB 0, 1 y 2 en `P_L0_16x16` (o `B_L0_16x16`) con `mv = (0, 48)`: el MB 0
///   con `mvd = (0, 48)` y los MB 1 y 2 con `mvd = 0` (su `mvp` es `(0, 48)`, cláusula 8.4.1.3.1). El
///   MB 3 (1, 1) es `P_Skip` (o `B_Skip`): A = MB 2 y B = MB 1 están disponibles y no son nulos,
///   así que su vector es la mediana `(0, 48)`. En B, `refIdxL0 = 0`, `refIdxL1 = −1` y el
///   colocado es intra (`colZeroFlag = 0`, cláusula 8.4.1.2.2), así que predice solo de L0 con `(0, 48)`.
/// - En la última fila de MBs, el bloque de croma de referencia (16 filas desde la 28) acaba en la
///   43: 12 filas por debajo del plano y más allá del relleno de croma. Todo el cuadro es la
///   referencia desplazada 12 filas con recorte al borde (ecs. 8-239 y 8-240).
pub fn flujo_l2_skip_fuera_del_relleno(entropia: Entropia, salto: Salto) -> Vec<u8> {
    let mbs: Vec<MuestrasPcm422> = (0..4usize)
        .map(|i| {
            let (ox, oy) = ((i % 2) * LADO_MB_LUMA, (i / 2) * LADO_MB_LUMA);
            let (cx, cy) = ((i % 2) * ANCHO_MB_CROMA_422, (i / 2) * ALTO_MB_CROMA_422);
            MuestrasPcm422::desde_fn(
                move |x, y| ref_y_l2(ox + x, oy + y),
                move |x, y| ref_cb_l2(cx + x, cy + y),
                move |x, y| ref_cr_l2(cx + x, cy + y),
            )
        })
        .collect();

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            bits_luma: 8,
            bits_croma: 8,
            escalado: EscaladoSps422::Plano16,
            max_refs: 1,
            ancho_mbs: 2,
            alto_mbs: 2,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm(entropia, 8, 8, 2, &mbs, SIN_FILTRO),
    );

    let cab = ConfigCorte {
        imagen: match salto {
            Salto::P => TipoImagen::P,
            Salto::B => TipoImagen::B,
        },
        entropia,
        frame_num: 1,
        poc_lsb: 2,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            let tipo = match salto {
                Salto::P => MB_P_L0_16X16,
                Salto::B => MB_B_L0_16X16,
            };
            for mvd_y in [MVD_Y_L2, 0, 0] {
                w.write_ue(0); // mb_skip_run
                w.write_ue(tipo);
                w.write_se(0);
                w.write_se(mvd_y);
                cavlc::write_cbp_inter(&mut w, 0);
            }
            w.write_ue(1); // mb_skip_run: el MB 3 es P_Skip o B_Skip y cierra el corte
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            let saltar = match salto {
                Salto::P => ctx::SKIP_P,
                Salto::B => ctx::SKIP_B,
            };
            let tipo = |c: &mut Codificador, inc: usize| match salto {
                Salto::P => cabac_mb_type_p_l0_16x16(c),
                Salto::B => cabac_mb_type_b_l0_16x16(c, inc),
            };
            // MB 0 (0, 0): sin vecinos.
            c.decision(saltar, 0);
            tipo(&mut c, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, MVD_Y_L2);
            cabac_cbp_422(&mut c, None, None, 0);
            c.terminacion_0();
            // MB 1 (1, 0): A = MB 0 (no saltado; |mvd_y| = 48 > 32 -> inc 2), sin B.
            c.decision(saltar + 1, 0);
            tipo(&mut c, 1);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 2, 0);
            cabac_cbp_422(&mut c, None, Some(0), 0);
            c.terminacion_0();
            // MB 2 (0, 1): B = MB 0 (|mvd_y| = 48 -> inc 2), sin A.
            c.decision(saltar + 1, 0);
            tipo(&mut c, 1);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 2, 0);
            cabac_cbp_422(&mut c, Some(0), None, 0);
            c.terminacion_0();
            // MB 3 (1, 1): saltado; A = MB 2 y B = MB 1, ninguno saltado -> inc 2.
            c.decision(saltar + 2, 1);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp);
    f
}
