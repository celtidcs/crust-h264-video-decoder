//! Sintaxis común de flujos sintéticos H.264 MBAFF para las barreras de
//! MBAFF (UIT-T H.264 V15, 08/2024).
//!
//! Todos los flujos son conformes a UIT-T H.264 (salvo las barreras negativas `R3a`), con
//! `vui_parameters_present_flag = 0`, en **CAVLC y CABAC**.

use crust_h264_common::BitWriter;

/// Lado de un macrobloque de luma (tabla 6-1).
pub const LADO_MB: usize = 16;

/// `nal_unit_type` y `nal_ref_idc` (cláusula 7.3.1, tabla 7-1).
pub(super) const NAL_SPS: u8 = 0x67;
pub(super) const NAL_PPS: u8 = 0x68;
pub(super) const NAL_IDR: u8 = 0x65;
pub(super) const NAL_CORTE_REF: u8 = 0x41;
pub(super) const NAL_CORTE_NO_REF: u8 = 0x01;

/// `profile_idc`: Main (cláusula A.2.2), High (cláusula A.2.4) y High 4:2:2 (cláusula A.2.6).
pub(super) const PERFIL_MAIN: u32 = 77;
pub(super) const PERFIL_HIGH: u32 = 100;
pub(super) const PERFIL_HIGH_422: u32 = 122;

/// `level_idc` 3.1.
const NIVEL_31: u32 = 31;

/// `chroma_format_idc` (tabla 6-1).
pub(super) const CROMA_420: u32 = 1;
pub(super) const CROMA_422: u32 = 2;

/// `pic_init_qp_minus26 = 0` -> base QP 26 (ec. 7-30).
pub(super) const PIC_INIT_QP: i32 = 26;

/// `cabac_init_idc = 0` en cortes P y B (cláusula 7.3.3).
pub(super) const CABAC_INIT_IDC: usize = 0;

/// `slice_type` (+5: todos los cortes del cuadro comparten tipo, tabla 7-6).
const CORTE_P: u32 = 5;
const CORTE_B: u32 = 6;
const CORTE_I: u32 = 7;

/// `disable_deblocking_filter_idc` (cláusula 7.4.3).
pub(super) const FILTRO_ACTIVO: u32 = 0;
pub(super) const SIN_FILTRO: u32 = 1;
pub(super) const FILTRO_SIN_BORDES_CORTE: u32 = 2;

/// `mb_type` en cortes I, P y B (tablas 7-11, 7-13 y 7-14).
pub(super) const MB_I_NXN: u32 = 0;
pub(super) const MB_I16_DC_0_0: u32 = 3;
pub(super) const MB_I_PCM: u32 = 25;
pub(super) const MB_P_L0_16X16: u32 = 0;
pub(super) const MB_P_I_NXN: u32 = 5;
pub(super) const MB_P_I16_DC_0_0: u32 = 8;
pub(super) const MB_P_I_PCM: u32 = 30;
pub(super) const MB_B_L0_16X16: u32 = 1;
pub(super) const MB_B_BI_16X16: u32 = 3;

/// Modo `Intra_4x4` / `Intra_8x8` / `Intra_16x16` DC (cláusulas 8.3.1, 8.3.2, 8.3.3).
pub(super) const MODO_DC: u32 = 2;

/// Modo `Intra_Chroma` DC (`intra_chroma_pred_mode = 0`, cláusula 8.3.4.1).
pub(super) const MODO_CROMA_DC: u32 = 0;

/// Modo de codificación entrópica del flujo sintético.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entropia {
    /// CAVLC (`entropy_coding_mode_flag = 0`).
    Cavlc,
    /// CABAC (`entropy_coding_mode_flag = 1`).
    Cabac,
}

/// Tipo y rol de referencia del corte NAL (cláusula 7.3.1 y tabla 7-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TipoCorte {
    Idr,
    IRef,
    PRef,
    BNoRef,
}

impl TipoCorte {
    fn slice_type(self) -> u32 {
        match self {
            Self::Idr | Self::IRef => CORTE_I,
            Self::PRef => CORTE_P,
            Self::BNoRef => CORTE_B,
        }
    }

    fn es_ref(self) -> bool {
        matches!(self, Self::Idr | Self::IRef | Self::PRef)
    }

    fn es_idr(self) -> bool {
        self == Self::Idr
    }
}

/// Pesos explícitos de una entrada de L0 o de L1 en `pred_weight_table` (cláusula 7.3.3.2
/// ), con los dos indicadores de presencia a 1.
#[derive(Clone, Copy, Debug)]
pub(super) struct PesosEntrada {
    pub(super) log2_wd: u32,
    pub(super) w_y: i32,
    pub(super) o_y: i32,
    pub(super) w_cb: i32,
    pub(super) o_cb: i32,
    pub(super) w_cr: i32,
    pub(super) o_cr: i32,
}

/// Configuración de SPS para flujos con `frame_mbs_only_flag = 0` (cláusula 7.3.2.1.1).
struct ConfigSps {
    perfil: u32,
    croma_idc: u32,
    poc_type: u32,
    max_refs: u32,
    ancho_mbs: u32,
    alto_campo_mbs: u32,
    direct_8x8_inference: bool,
    recorte: Option<(u32, u32, u32, u32)>,
}

/// Configuración de PPS (cláusula 7.3.2.2).
struct ConfigPps {
    entropia: Entropia,
    bottom_poc_present: bool,
    ref_l0_defecto: u32,
    ref_l1_defecto: u32,
    weighted_pred: bool,
    weighted_bipred_idc: u32,
    transform_8x8: bool,
}

/// Configuración de cabecera de corte (cláusula 7.3.3).
pub(super) struct ConfigCorte<'a> {
    pub(super) tipo: TipoCorte,
    pub(super) entropia: Entropia,
    pub(super) first_mb: u32,
    pub(super) poc_type: u32,
    pub(super) bottom_poc_present: bool,
    pub(super) frame_num: u32,
    pub(super) poc_lsb: u32,
    pub(super) delta_poc_bottom: i32,
    pub(super) direct_spatial: bool,
    pub(super) num_ref_l0: Option<u32>,
    pub(super) num_ref_l1: Option<u32>,
    pub(super) pesos_l0: Option<PesosEntrada>,
    pub(super) pesos_l0_lista: &'a [PesosEntrada],
    /// Pesos de L1, que se escriben solo en los cortes B que traen pesos de L0
    /// (`weighted_bipred_idc` 1).
    pub(super) pesos_l1_lista: &'a [PesosEntrada],
    pub(super) slice_qp_delta: i32,
    pub(super) deblock_idc: u32,
}

/// Muestras de un macrobloque `I_PCM` 4:2:0 de 8 bits (`256 + 64 + 64`).
pub(super) struct Pcm420 {
    pub(super) y: [u8; 256],
    pub(super) cb: [u8; 64],
    pub(super) cr: [u8; 64],
}

impl Pcm420 {
    pub(super) fn uniforme(y: u8, cb: u8, cr: u8) -> Self {
        Self {
            y: [y; 256],
            cb: [cb; 64],
            cr: [cr; 64],
        }
    }
}

/// Envuelve un RBSP en una unidad NAL Annex B con prevención de emulación (`00 00 03`).
pub(super) fn anadir_nal(flujo: &mut Vec<u8>, nal_header: u8, rbsp: &[u8]) {
    flujo.extend_from_slice(&[0, 0, 0, 1, nal_header]);
    let mut ceros = 0u8;
    for &b in rbsp {
        if ceros == 2 && b <= 3 {
            flujo.push(3);
            ceros = 0;
        }
        flujo.push(b);
        ceros = if b == 0 { ceros.saturating_add(1) } else { 0 };
    }
}

/// Construye un SPS con `frame_mbs_only_flag = 0` (cláusula 7.3.2.1.1).
fn construir_sps_interno(cfg: ConfigSps, mbaff: bool) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(cfg.perfil, 8);
    w.write_bits(0, 8); // constraint_set*_flag
    w.write_bits(NIVEL_31, 8);
    w.write_ue(0); // seq_parameter_set_id
    if cfg.perfil == PERFIL_HIGH || cfg.perfil == PERFIL_HIGH_422 {
        w.write_ue(cfg.croma_idc);
        w.write_ue(0); // bit_depth_luma_minus8
        w.write_ue(0); // bit_depth_chroma_minus8
        w.write_bit(false); // qpprime_y_zero_transform_bypass_flag
        w.write_bit(false); // seq_scaling_matrix_present_flag
    }
    w.write_ue(0); // log2_max_frame_num_minus4 = 0 -> MaxFrameNum = 16, MaxPicNum campo = 32
    w.write_ue(cfg.poc_type);
    if cfg.poc_type == 0 {
        w.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4 = 0 -> MaxPicOrderCntLsb = 16
    }
    w.write_ue(cfg.max_refs);
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(cfg.ancho_mbs - 1);
    w.write_ue(cfg.alto_campo_mbs - 1);
    w.write_bit(false); // frame_mbs_only_flag = 0
    w.write_bit(mbaff); // mb_adaptive_frame_field_flag
    w.write_bit(cfg.direct_8x8_inference); // direct_8x8_inference_flag
    if let Some((l, r, t, b)) = cfg.recorte {
        w.write_bit(true);
        w.write_ue(l);
        w.write_ue(r);
        w.write_ue(t);
        w.write_ue(b);
    } else {
        w.write_bit(false);
    }
    w.write_bit(false); // vui_parameters_present_flag
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Construye un SPS MBAFF 4:2:0 (`frame_mbs_only_flag = 0, mb_adaptive_frame_field_flag = 1`).
pub(super) fn construir_sps_mbaff(
    perfil: u32,
    max_refs: u32,
    ancho_mbs: u32,
    alto_pares: u32,
) -> Vec<u8> {
    construir_sps_mbaff_croma(perfil, CROMA_420, max_refs, ancho_mbs, alto_pares)
}

/// Construye un SPS MBAFF con `chroma_format_idc = croma_idc` (solo se escribe en High y High
/// 4:2:2; en Main es 4:2:0, cláusula 7.4.2.1.1).
pub(super) fn construir_sps_mbaff_croma(
    perfil: u32,
    croma_idc: u32,
    max_refs: u32,
    ancho_mbs: u32,
    alto_pares: u32,
) -> Vec<u8> {
    construir_sps_interno(
        ConfigSps {
            perfil,
            croma_idc,
            poc_type: 0,
            max_refs,
            ancho_mbs,
            alto_campo_mbs: alto_pares,
            direct_8x8_inference: true,
            recorte: None,
        },
        true,
    )
}

/// Construye un PPS (cláusula 7.3.2.2).
fn construir_pps_interno(cfg: ConfigPps, constrained_intra: bool) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // pic_parameter_set_id
    w.write_ue(0); // seq_parameter_set_id
    w.write_bit(cfg.entropia == Entropia::Cabac);
    w.write_bit(cfg.bottom_poc_present);
    w.write_ue(0); // num_slice_groups_minus1
    w.write_ue(cfg.ref_l0_defecto - 1);
    w.write_ue(cfg.ref_l1_defecto - 1);
    w.write_bit(cfg.weighted_pred);
    w.write_bits(cfg.weighted_bipred_idc, 2);
    w.write_se(0); // pic_init_qp_minus26
    w.write_se(0); // pic_init_qs_minus26
    w.write_se(0); // chroma_qp_index_offset
    w.write_bit(true); // deblocking_filter_control_present_flag
    w.write_bit(constrained_intra); // constrained_intra_pred_flag
    w.write_bit(false); // redundant_pic_cnt_present_flag
    if cfg.transform_8x8 {
        w.write_bit(true); // transform_8x8_mode_flag
        w.write_bit(false); // pic_scaling_matrix_present_flag
        w.write_se(0); // second_chroma_qp_index_offset
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Construye un PPS con soporte explícito de `constrained_intra_pred_flag` para MBAFF.
#[allow(clippy::too_many_arguments)]
pub(super) fn construir_pps_mbaff(
    entropia: Entropia,
    bottom_poc_present: bool,
    ref_l0_defecto: u32,
    weighted_pred: bool,
    weighted_bipred_idc: u32,
    constrained_intra: bool,
    transform_8x8: bool,
) -> Vec<u8> {
    construir_pps_interno(
        ConfigPps {
            entropia,
            bottom_poc_present,
            ref_l0_defecto,
            ref_l1_defecto: 1,
            weighted_pred,
            weighted_bipred_idc,
            transform_8x8,
        },
        constrained_intra,
    )
}

/// Escribe la cabecera de corte para `frame_mbs_only_flag = 0` (cláusula 7.3.3).
pub(super) fn escribir_cabecera_corte(w: &mut BitWriter, cfg: &ConfigCorte<'_>) {
    let st = cfg.tipo.slice_type();
    w.write_ue(cfg.first_mb); // first_mb_in_slice
    w.write_ue(st);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(cfg.frame_num, 4);
    w.write_bit(false); // field_pic_flag: todos los cortes MBAFF pertenecen a un cuadro.
    if cfg.tipo.es_idr() {
        w.write_ue(0); // idr_pic_id
    }
    if cfg.poc_type == 0 {
        w.write_bits(cfg.poc_lsb, 4);
        if cfg.bottom_poc_present {
            w.write_se(cfg.delta_poc_bottom);
        }
    }
    if st == CORTE_B {
        w.write_bit(cfg.direct_spatial);
    }
    if st == CORTE_P || st == CORTE_B {
        if let Some(n0) = cfg.num_ref_l0 {
            w.write_bit(true); // num_ref_idx_active_override_flag
            w.write_ue(n0 - 1);
            if st == CORTE_B {
                w.write_ue(cfg.num_ref_l1.unwrap_or(1) - 1);
            }
        } else {
            w.write_bit(false);
        }
    }
    // ref_pic_list_modification (cláusula 7.3.3.1)
    if st == CORTE_P || st == CORTE_B {
        w.write_bit(false); // sin reordenación L0
        if st == CORTE_B {
            w.write_bit(false); // sin reordenación L1
        }
    }
    // pred_weight_table explícita (cláusula 7.3.3.2): en P, y en B con los pesos de L1 detrás.
    if st == CORTE_P || st == CORTE_B {
        let lista_unica;
        let entradas: &[PesosEntrada] = if !cfg.pesos_l0_lista.is_empty() {
            cfg.pesos_l0_lista
        } else if let Some(p) = cfg.pesos_l0 {
            lista_unica = [p];
            &lista_unica
        } else {
            &[]
        };
        if let Some(prim) = entradas.first() {
            w.write_ue(prim.log2_wd);
            w.write_ue(prim.log2_wd);
            escribir_pesos(w, entradas);
            if st == CORTE_B {
                escribir_pesos(w, cfg.pesos_l1_lista);
            }
        }
    }
    // dec_ref_pic_marking (cláusula 7.3.3.3)
    if cfg.tipo.es_ref() {
        if cfg.tipo.es_idr() {
            w.write_bit(false); // no_output_of_prior_pics_flag
            w.write_bit(false); // long_term_reference_flag
        } else {
            w.write_bit(false); // sliding window
        }
    }
    if cfg.entropia == Entropia::Cabac && st != CORTE_I {
        w.write_ue(CABAC_INIT_IDC as u32);
    }
    w.write_se(cfg.slice_qp_delta);
    w.write_ue(cfg.deblock_idc);
    if cfg.deblock_idc != SIN_FILTRO {
        w.write_se(0); // slice_alpha_c0_offset_div2
        w.write_se(0); // slice_beta_offset_div2
    }
}

/// Entradas de una lista en `pred_weight_table` (cláusula 7.3.3.2): luma y croma presentes en todas.
fn escribir_pesos(w: &mut BitWriter, entradas: &[PesosEntrada]) {
    for p in entradas {
        w.write_bit(true); // luma_weight_lX_flag
        w.write_se(p.w_y);
        w.write_se(p.o_y);
        w.write_bit(true); // chroma_weight_lX_flag
        w.write_se(p.w_cb);
        w.write_se(p.o_cb);
        w.write_se(p.w_cr);
        w.write_se(p.o_cr);
    }
}

/// Cabecera de corte alineada a octeto con unos (`cabac_alignment_one_bit`, cláusula 7.3.4).
pub(super) fn cabecera_corte_cabac(cfg: &ConfigCorte<'_>) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, cfg);
    while !w.is_byte_aligned() {
        w.write_bit(true);
    }
    w.into_bytes()
}

/// Configura una cabecera de corte base limpia para abreviar constructores.
pub(super) fn cab_base(tipo: TipoCorte, entropia: Entropia) -> ConfigCorte<'static> {
    ConfigCorte {
        tipo,
        entropia,
        first_mb: 0,
        poc_type: 0,
        bottom_poc_present: false,
        frame_num: 0,
        poc_lsb: 0,
        delta_poc_bottom: 0,
        direct_spatial: false,
        num_ref_l0: None,
        num_ref_l1: None,
        pesos_l0: None,
        pesos_l0_lista: &[],
        pesos_l1_lista: &[],
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
    }
}
