//! Generadores de flujos PAFF en CAVLC y CABAC (UIT-T H.264 V15, cláusula 7.3 y cláusula 9.3).
//!
//! Todos los flujos son conformes a UIT-T H.264 (salvo las barreras negativas `R1` y `R2`), con
//! `vui_parameters_present_flag = 0`, en **CAVLC y CABAC**.

use super::entropia::{
    cabac_bloque_16, cabac_bloque_luma_8x8, cabac_cbp_croma, cabac_intra_chroma_pred_mode,
    cabac_intra_pred_mode, cabac_mb_qp_delta, cabac_mb_type_b_bi_16x16, cabac_mb_type_b_direct,
    cabac_mb_type_b_l0_16x16, cabac_mb_type_i16, cabac_mb_type_i_nxn, cabac_mb_type_p_l0_16x16,
    cabac_mvd_comp, cabac_ref_idx, cabac_transform_size_8x8, cavlc_bloque_8x8,
    cavlc_intra_pred_mode, cavlc_ref_idx, ctx, empaquetar_pcm_420_8b, empaquetar_pcm_422_8b,
    escribir_pcm_420_8b, escribir_pcm_422_8b, Codificador, CTX_I16_DC, CTX_LUMA_4X4, MODELO_I,
};
use crust_h264_common::cavlc;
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
const PERFIL_HIGH_422: u32 = 122;

/// `level_idc` 3.1.
const NIVEL_31: u32 = 31;

/// `chroma_format_idc` (tabla 6-1).
pub(super) const CROMA_420: u32 = 1;
const CROMA_422: u32 = 2;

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

/// `mb_type` en cortes I, P y B (tablas 7-11, 7-13 y 7-14).
pub(super) const MB_I_NXN: u32 = 0;
pub(super) const MB_I16_DC_0_0: u32 = 3;
pub(super) const MB_I_PCM: u32 = 25;
pub(super) const MB_P_L0_16X16: u32 = 0;
const MB_B_DIRECT_16X16: u32 = 0;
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

/// Formato de croma para la barrera de `CropUnitY` (`E1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatoE1 {
    /// `chroma_format_idc = 1` (`CropUnitY = 4`, ec. 7-20).
    Yuv420,
    /// `chroma_format_idc = 2` (`CropUnitY = 2`, ec. 7-20).
    Yuv422,
}

/// Estructura de imagen del corte (cláusula 7.3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EstructuraCorte {
    /// Cuadro completo (`field_pic_flag = 0`).
    Cuadro,
    /// Campo superior (`field_pic_flag = 1, bottom_field_flag = 0`).
    CampoSuperior,
    /// Campo inferior (`field_pic_flag = 1, bottom_field_flag = 1`).
    CampoInferior,
}

impl EstructuraCorte {
    fn es_campo(self) -> bool {
        self != Self::Cuadro
    }

    fn es_inferior(self) -> bool {
        self == Self::CampoInferior
    }
}

/// Tipo y rol de referencia del corte NAL (cláusula 7.3.1 y tabla 7-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TipoCorte {
    Idr,
    IRef,
    INoRef,
    PRef,
    BNoRef,
}

impl TipoCorte {
    fn nal_header(self) -> u8 {
        match self {
            Self::Idr => NAL_IDR,
            Self::IRef | Self::PRef => NAL_CORTE_REF,
            Self::INoRef | Self::BNoRef => NAL_CORTE_NO_REF,
        }
    }

    fn slice_type(self) -> u32 {
        match self {
            Self::Idr | Self::IRef | Self::INoRef => CORTE_I,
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

/// Operación `memory_management_control_operation` (cláusula 7.3.3.3).
#[derive(Clone, Copy, Debug)]
enum MmcoOp {
    /// MMCO 1: desmarcar referencia short-term (`difference_of_pic_nums_minus1`).
    DesmarcarSt(u32),
    /// MMCO 2: desmarcar referencia long-term (`long_term_pic_num`).
    DesmarcarLt(u32),
    /// MMCO 3: asignar `long_term_frame_idx` a ST (`diff_pic_num_minus1`, `lt_frame_idx`).
    StALt(u32, u32),
    /// MMCO 4: fijar `max_long_term_frame_idx_plus1`.
    MaxLtPlus1(u32),
    /// MMCO 5: desmarcar todas las referencias y reiniciar `frame_num`/POC.
    ReiniciarTodo,
    /// MMCO 6: marcar imagen/campo actual como long-term (`long_term_frame_idx`).
    ActualALt(u32),
}

/// Operación `modification_of_pic_nums_idc` en lista L0 (cláusula 7.3.3.1).
#[derive(Clone, Copy, Debug)]
enum ReordOp {
    RestaPicNum(u32),
    SumaPicNum(u32),
}

/// Pesos explícitos de una entrada L0 en `pred_weight_table` (cláusula 7.3.3.2).
#[derive(Clone, Copy, Debug)]
pub(super) struct PesosL0 {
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
    pub(super) estructura: EstructuraCorte,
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
    reord_l0: &'a [ReordOp],
    pub(super) pesos_l0: Option<PesosL0>,
    pub(super) pesos_l0_lista: &'a [PesosL0],
    mmcos: &'a [MmcoOp],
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

/// Muestras de un macrobloque `I_PCM` 4:2:2 de 8 bits (`256 + 128 + 128`).
struct Pcm422 {
    y: [u8; 256],
    cb: [u8; 128],
    cr: [u8; 128],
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
fn construir_sps(cfg: ConfigSps) -> Vec<u8> {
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
    w.write_bit(false); // mb_adaptive_frame_field_flag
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

/// Construye un PPS (cláusula 7.3.2.2).
fn construir_pps(cfg: ConfigPps) -> Vec<u8> {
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
    w.write_bit(false); // constrained_intra_pred_flag
    w.write_bit(false); // redundant_pic_cnt_present_flag
    if cfg.transform_8x8 {
        w.write_bit(true); // transform_8x8_mode_flag
        w.write_bit(false); // pic_scaling_matrix_present_flag
        w.write_se(0); // second_chroma_qp_index_offset
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Escribe la cabecera de corte para `frame_mbs_only_flag = 0` (cláusula 7.3.3).
pub(super) fn escribir_cabecera_corte(w: &mut BitWriter, cfg: &ConfigCorte<'_>) {
    let st = cfg.tipo.slice_type();
    w.write_ue(cfg.first_mb); // first_mb_in_slice
    w.write_ue(st);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(cfg.frame_num, 4);
    // frame_mbs_only_flag == 0 -> field_pic_flag y, si vale 1, bottom_field_flag (4639-4642).
    w.write_bit(cfg.estructura.es_campo());
    if cfg.estructura.es_campo() {
        w.write_bit(cfg.estructura.es_inferior());
    }
    if cfg.tipo.es_idr() {
        w.write_ue(0); // idr_pic_id
    }
    if cfg.poc_type == 0 {
        w.write_bits(cfg.poc_lsb, 4);
        if cfg.bottom_poc_present && !cfg.estructura.es_campo() {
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
        if cfg.reord_l0.is_empty() {
            w.write_bit(false);
        } else {
            w.write_bit(true);
            for &op in cfg.reord_l0 {
                match op {
                    ReordOp::RestaPicNum(diff_m1) => {
                        w.write_ue(0);
                        w.write_ue(diff_m1);
                    }
                    ReordOp::SumaPicNum(diff_m1) => {
                        w.write_ue(1);
                        w.write_ue(diff_m1);
                    }
                }
            }
            w.write_ue(3); // fin de reordenación L0
        }
        if st == CORTE_B {
            w.write_bit(false); // sin reordenación L1
        }
    }
    // pred_weight_table explícita para cortes P (cláusula 7.3.3.2)
    if st == CORTE_P {
        let lista_unica;
        let entradas: &[PesosL0] = if !cfg.pesos_l0_lista.is_empty() {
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
            for p in entradas {
                w.write_bit(true);
                w.write_se(p.w_y);
                w.write_se(p.o_y);
                w.write_bit(true);
                w.write_se(p.w_cb);
                w.write_se(p.o_cb);
                w.write_se(p.w_cr);
                w.write_se(p.o_cr);
            }
        }
    }
    // dec_ref_pic_marking (cláusula 7.3.3.3)
    if cfg.tipo.es_ref() {
        if cfg.tipo.es_idr() {
            w.write_bit(false); // no_output_of_prior_pics_flag
            w.write_bit(false); // long_term_reference_flag
        } else if cfg.mmcos.is_empty() {
            w.write_bit(false); // sliding window
        } else {
            w.write_bit(true); // adaptive_ref_pic_marking_mode_flag
            for &op in cfg.mmcos {
                match op {
                    MmcoOp::DesmarcarSt(d) => {
                        w.write_ue(1);
                        w.write_ue(d);
                    }
                    MmcoOp::DesmarcarLt(ltp) => {
                        w.write_ue(2);
                        w.write_ue(ltp);
                    }
                    MmcoOp::StALt(d, ltf) => {
                        w.write_ue(3);
                        w.write_ue(d);
                        w.write_ue(ltf);
                    }
                    MmcoOp::MaxLtPlus1(v) => {
                        w.write_ue(4);
                        w.write_ue(v);
                    }
                    MmcoOp::ReiniciarTodo => w.write_ue(5),
                    MmcoOp::ActualALt(ltf) => {
                        w.write_ue(6);
                        w.write_ue(ltf);
                    }
                }
            }
            w.write_ue(0); // fin MMCO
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

/// Cabecera de corte alineada a octeto con unos (`cabac_alignment_one_bit`, cláusula 7.3.4).
pub(super) fn cabecera_corte_cabac(cfg: &ConfigCorte<'_>) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, cfg);
    while !w.is_byte_aligned() {
        w.write_bit(true);
    }
    w.into_bytes()
}

/// Construye un corte I (IDR, I ref o I no-ref) de macrobloques `I_PCM` 4:2:0.
fn construir_corte_i_pcm_420(cab: &ConfigCorte<'_>, ancho_mbs: usize, mbs: &[Pcm420]) -> Vec<u8> {
    match cab.entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for mb in mbs {
                w.write_ue(MB_I_PCM);
                escribir_pcm_420_8b(&mut w, &mb.y, &mb.cb, &mb.cr);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP + cab.slice_qp_delta, MODELO_I);
            for (idx, mb) in mbs.iter().enumerate() {
                if idx > 0 {
                    c.terminacion_0();
                }
                let mb_x = idx % ancho_mbs;
                let mb_y = idx / ancho_mbs;
                let inc = usize::from(mb_x > 0) + usize::from(mb_y > 0);
                c.decision(ctx::MB_TYPE_I + inc, 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_420_8b(&mb.y, &mb.cb, &mb.cr));
                c.reiniciar_motor();
            }
            r.extend(c.terminar());
            r
        }
    }
}

/// Construye un corte I (IDR o I ref) de macrobloques `I_PCM` 4:2:2.
fn construir_corte_i_pcm_422(cab: &ConfigCorte<'_>, ancho_mbs: usize, mbs: &[Pcm422]) -> Vec<u8> {
    match cab.entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for mb in mbs {
                w.write_ue(MB_I_PCM);
                escribir_pcm_422_8b(&mut w, &mb.y, &mb.cb, &mb.cr);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP + cab.slice_qp_delta, MODELO_I);
            for (idx, mb) in mbs.iter().enumerate() {
                if idx > 0 {
                    c.terminacion_0();
                }
                let mb_x = idx % ancho_mbs;
                let mb_y = idx / ancho_mbs;
                let inc = usize::from(mb_x > 0) + usize::from(mb_y > 0);
                c.decision(ctx::MB_TYPE_I + inc, 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_422_8b(&mb.y, &mb.cb, &mb.cr));
                c.reiniciar_motor();
            }
            r.extend(c.terminar());
            r
        }
    }
}

/// Construye un corte P de `mbs.len()` MBs `P_L0_16x16` en una sola fila (o columna `1×N`),
/// cada uno con `(ref_idx, (mvd_x, mvd_y))` y `cbp = 0`.
fn construir_corte_p_16x16(
    cab: &ConfigCorte<'_>,
    ancho_mbs: usize,
    num_ref_l0: u32,
    mbs: &[(u32, (i32, i32))],
) -> Vec<u8> {
    match cab.entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for &(ref_idx, (mvdx, mvdy)) in mbs {
                w.write_ue(0); // mb_skip_run = 0
                w.write_ue(MB_P_L0_16X16);
                cavlc_ref_idx(&mut w, ref_idx, num_ref_l0);
                w.write_se(mvdx);
                w.write_se(mvdy);
                cavlc::write_cbp_inter(&mut w, 0);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP + cab.slice_qp_delta, CABAC_INIT_IDC + 1);
            let mut refs = vec![0u32; mbs.len()];
            let mut mvds = vec![(0i32, 0i32); mbs.len()];
            for (idx, &(ref_idx, (mvdx, mvdy))) in mbs.iter().enumerate() {
                if idx > 0 {
                    c.terminacion_0();
                }
                let mb_x = idx % ancho_mbs;
                let mb_y = idx / ancho_mbs;
                let inc_skip = usize::from(mb_x > 0) + usize::from(mb_y > 0);
                c.decision(ctx::SKIP_P + inc_skip, 0);
                cabac_mb_type_p_l0_16x16(&mut c);
                if num_ref_l0 > 1 {
                    let ra = usize::from(mb_x > 0 && refs[idx - 1] > 0);
                    let rb = usize::from(mb_y > 0 && refs[idx - ancho_mbs] > 0);
                    cabac_ref_idx(&mut c, ra + 2 * rb, ref_idx);
                }
                let ax = if mb_x > 0 {
                    mvds[idx - 1].0.unsigned_abs()
                } else {
                    0
                };
                let bx = if mb_y > 0 {
                    mvds[idx - ancho_mbs].0.unsigned_abs()
                } else {
                    0
                };
                let ay = if mb_x > 0 {
                    mvds[idx - 1].1.unsigned_abs()
                } else {
                    0
                };
                let by = if mb_y > 0 {
                    mvds[idx - ancho_mbs].1.unsigned_abs()
                } else {
                    0
                };
                let inc_x = if ax + bx > 32 {
                    2
                } else if ax + bx > 2 {
                    1
                } else {
                    0
                };
                let inc_y = if ay + by > 32 {
                    2
                } else if ay + by > 2 {
                    1
                } else {
                    0
                };
                cabac_mvd_comp(&mut c, ctx::MVD_X, inc_x, mvdx);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, inc_y, mvdy);
                let top = if mb_y > 0 { Some(0u8) } else { None };
                let left = if mb_x > 0 { Some(0u8) } else { None };
                cabac_cbp_croma(&mut c, top, left, 0);
                refs[idx] = ref_idx;
                mvds[idx] = (mvdx, mvdy);
            }
            r.extend(c.terminar());
            r
        }
    }
}

/// Configura una cabecera de corte base limpia para abreviar constructores.
pub(super) fn cab_base(
    tipo: TipoCorte,
    estructura: EstructuraCorte,
    entropia: Entropia,
) -> ConfigCorte<'static> {
    ConfigCorte {
        tipo,
        estructura,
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
        reord_l0: &[],
        pesos_l0: None,
        pesos_l0_lista: &[],
        mmcos: &[],
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
    }
}

// ============================================================================
// E1 — Entrelazado: frame_mbs_only_flag = 0 solo cuadros + CropUnitY (4:2:0 y 4:2:2)
// ============================================================================

/// **E1**: `16×32` (`1×1` par, `frame_mbs_only_flag = 0`, `field_pic_flag = 0`),
/// `bottom_field_pic_order_in_frame_present_flag = 1`, `frame_crop_bottom_offset = 1`:
/// - `Yuv420` -> `CropUnitY = 4` (ec. 7-20) -> salida `16×28`.
/// - `Yuv422` -> `CropUnitY = 2` (ec. 7-20) -> salida `16×30`.
pub fn flujo_e1_fmo0_cuadro_recorte(entropia: Entropia, formato: FormatoE1) -> Vec<u8> {
    let (perfil, croma_idc) = match formato {
        FormatoE1::Yuv420 => (PERFIL_HIGH, CROMA_420),
        FormatoE1::Yuv422 => (PERFIL_HIGH_422, CROMA_422),
    };
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil,
            croma_idc,
            poc_type: 0,
            max_refs: 0,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: Some((0, 0, 0, 1)),
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: true,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let mut cab = cab_base(TipoCorte::Idr, EstructuraCorte::Cuadro, entropia);
    cab.bottom_poc_present = true;
    cab.delta_poc_bottom = 2;
    let rbsp = match formato {
        FormatoE1::Yuv420 => {
            let mut mbs = Vec::with_capacity(2);
            for mb_y in 0..2usize {
                let mut y = [0u8; 256];
                let mut cb = [0u8; 64];
                let mut cr = [0u8; 64];
                for dy in 0..16 {
                    let row = mb_y * 16 + dy;
                    for dx in 0..16 {
                        y[dy * 16 + dx] = (16 + row * 4 + dx) as u8;
                    }
                }
                for dy in 0..8 {
                    let crow = mb_y * 8 + dy;
                    for dx in 0..8 {
                        cb[dy * 8 + dx] = (40 + crow * 6 + dx) as u8;
                        cr[dy * 8 + dx] = (220 - crow * 6 - dx) as u8;
                    }
                }
                mbs.push(Pcm420 { y, cb, cr });
            }
            construir_corte_i_pcm_420(&cab, 1, &mbs)
        }
        FormatoE1::Yuv422 => {
            let mut mbs = Vec::with_capacity(2);
            for mb_y in 0..2usize {
                let mut y = [0u8; 256];
                let mut cb = [0u8; 128];
                let mut cr = [0u8; 128];
                for dy in 0..16 {
                    let row = mb_y * 16 + dy;
                    for dx in 0..16 {
                        y[dy * 16 + dx] = (16 + row * 4 + dx) as u8;
                    }
                    for dx in 0..8 {
                        cb[dy * 8 + dx] = (40 + row * 3 + dx) as u8;
                        cr[dy * 8 + dx] = (220 - row * 3 - dx) as u8;
                    }
                }
                mbs.push(Pcm422 { y, cb, cr });
            }
            construir_corte_i_pcm_422(&cab, 1, &mbs)
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// E2a y E2b — PAFF par complementario (top->bot y bot IDR primero->top)
// ============================================================================

/// **E2a**: par complementario `16×32` (`Top IDR fn=0` + `Bot P fn=0` referenciando `Top`,
/// `PicNum = 0` par cláusula 8.2.4.1, `mv = (4, 0)`).
pub fn flujo_e2a_paff_par_top_idr_bot_p(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 1,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let mut y = [0u8; 256];
    let mut cb = [0u8; 64];
    let mut cr = [0u8; 64];
    for fy in 0..16 {
        for x in 0..16 {
            y[fy * 16 + x] = (40 + x * 4 + fy * 6) as u8;
        }
    }
    for cfy in 0..8 {
        for cx in 0..8 {
            cb[cfy * 8 + cx] = (90 + cx * 4) as u8;
            cr[cfy * 8 + cx] = (150 - cx * 4) as u8;
        }
    }
    let cab_t = cab_base(TipoCorte::Idr, EstructuraCorte::CampoSuperior, entropia);
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_i_pcm_420(&cab_t, 1, &[Pcm420 { y, cb, cr }]),
    );
    let mut cab_b = cab_base(TipoCorte::PRef, EstructuraCorte::CampoInferior, entropia);
    cab_b.poc_lsb = 2;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&cab_b, 1, 1, &[(0, (4, 0))]),
    );
    f
}

/// **E2b**: par complementario `16×32` con **IDR campo inferior primero** (`bottom_field_flag = 1`,
/// como `cama1_vtc_c`) + `Top P fn=0` referenciando `Bot` (`mv = (0, 4)`).
pub fn flujo_e2b_paff_par_bot_idr_primero(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 1,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let mut y = [0u8; 256];
    let mut cb = [0u8; 64];
    let mut cr = [0u8; 64];
    for fy in 0..16 {
        for x in 0..16 {
            y[fy * 16 + x] = (30 + x * 5 + fy * 4) as u8;
        }
    }
    for cfy in 0..8 {
        for cx in 0..8 {
            cb[cfy * 8 + cx] = (80 + cx * 6) as u8;
            cr[cfy * 8 + cx] = (190 - cx * 6) as u8;
        }
    }
    let cab_b = cab_base(TipoCorte::Idr, EstructuraCorte::CampoInferior, entropia);
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_i_pcm_420(&cab_b, 1, &[Pcm420 { y, cb, cr }]),
    );
    let mut cab_t = cab_base(TipoCorte::PRef, EstructuraCorte::CampoSuperior, entropia);
    cab_t.poc_lsb = 2;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&cab_t, 1, 1, &[(0, (0, 4))]),
    );
    f
}

// ============================================================================
// E3 — Alternancia de paridad (cláusula 8.2.4.2.5) y reordenación PicNum (cláusula 8.2.4.3)
// ============================================================================

/// **E3**: `64×32` (`4×1` MB por campo), 2 pares de referencia (`fn = 0, 1`) + par P (`fn = 2`):
/// - `Top(2)` sin reordenación -> orden cláusula 8.2.4.2.5 `[120, 160, 40, 80]`.
/// - `Bot(2)` con reordenación de la cláusula 8.2.4.3.1: `currPicNum = 5`, `-5 -> 0 = Top(0)`,
///   `+4 -> 4 = Top(2)`) y `ref_idx = [1, 0, 2, 3]` -> `[120, 40, 160, 80]`.
pub fn flujo_e3_paff_listas_y_reordenacion(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 3,
            ancho_mbs: 4,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 4,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let par_uniforme = |y: u8, cb: u8, cr: u8| -> Vec<Pcm420> {
        (0..4).map(|_| Pcm420::uniforme(y, cb, cr)).collect()
    };
    let refs_i = [
        (
            TipoCorte::Idr,
            EstructuraCorte::CampoSuperior,
            0,
            0,
            40,
            80,
            160,
        ),
        (
            TipoCorte::IRef,
            EstructuraCorte::CampoInferior,
            0,
            2,
            80,
            96,
            144,
        ),
        (
            TipoCorte::IRef,
            EstructuraCorte::CampoSuperior,
            1,
            4,
            120,
            112,
            128,
        ),
        (
            TipoCorte::IRef,
            EstructuraCorte::CampoInferior,
            1,
            6,
            160,
            128,
            112,
        ),
    ];
    for (tipo, est, fn_, poc, y, cb, cr) in refs_i {
        let mut cab = cab_base(tipo, est, entropia);
        cab.frame_num = fn_;
        cab.poc_lsb = poc;
        let rbsp = construir_corte_i_pcm_420(&cab, 4, &par_uniforme(y, cb, cr));
        anadir_nal(&mut f, tipo.nal_header(), &rbsp);
    }
    let mut cab_t2 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoSuperior, entropia);
    cab_t2.frame_num = 2;
    cab_t2.poc_lsb = 8;
    let mbs_t2 = [(0, (0, 0)), (1, (0, 0)), (2, (0, 0)), (3, (0, 0))];
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&cab_t2, 4, 4, &mbs_t2),
    );
    const REORD_B2: [ReordOp; 2] = [ReordOp::RestaPicNum(4), ReordOp::SumaPicNum(3)];
    let mut cab_b2 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoInferior, entropia);
    cab_b2.frame_num = 2;
    cab_b2.poc_lsb = 10;
    cab_b2.reord_l0 = &REORD_B2;
    let mbs_b2 = [(1, (0, 0)), (0, (0, 0)), (2, (0, 0)), (3, (0, 0))];
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&cab_b2, 4, 4, &mbs_b2),
    );
    f
}

// ============================================================================
// E4a y E4b — POC tipo 2 en campos y POC tipo 0 con MMCO 5 (brechas UIT)
// ============================================================================

/// **E4a**: `16×32`, `pic_order_cnt_type = 2` (cláusula 8.2.1.3 ec. 8-12):
/// par IDR (`fn=0, ref`, POC `0`) -> par no-ref (`fn=1`, POC `1`) -> par ref (`fn=1`, POC `2`).
pub fn flujo_e4a_paff_poc_tipo2(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 2,
            max_refs: 1,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let campos = [
        (TipoCorte::Idr, EstructuraCorte::CampoSuperior, 0, 50),
        (TipoCorte::IRef, EstructuraCorte::CampoInferior, 0, 60),
        (TipoCorte::INoRef, EstructuraCorte::CampoSuperior, 1, 110),
        (TipoCorte::INoRef, EstructuraCorte::CampoInferior, 1, 120),
        (TipoCorte::IRef, EstructuraCorte::CampoSuperior, 1, 170),
        (TipoCorte::IRef, EstructuraCorte::CampoInferior, 1, 180),
    ];
    for (tipo, est, fn_, y) in campos {
        let mut cab = cab_base(tipo, est, entropia);
        cab.poc_type = 2;
        cab.frame_num = fn_;
        anadir_nal(
            &mut f,
            tipo.nal_header(),
            &construir_corte_i_pcm_420(&cab, 1, &[Pcm420::uniforme(y, 128, 128)]),
        );
    }
    f
}

/// **E4b**: `16×32`, `pic_order_cnt_type = 0` (`MaxPicOrderCntLsb = 16`) con **MMCO 5** en cuadro
/// con `delta_pic_order_cnt_bottom = -9` (cláusula 8.2.1.1, JM `header.c:780`):
/// `F0` (IDR `0/-2`, POC `-2`), `F1` (`8/-1`, POC `-1`, MMCO 5 -> `Top=9, Bot=0`,
/// `prevPicOrderCntLsb = 9`), `Par 2` no-ref (`poc_lsb = 0, 1` -> POC `16/17`), `Par 3` ref
/// (`poc_lsb = 8, 10` -> POC `8/10`). Orden exacto `[40, 100, 150/160, 200/210]` (con bug
/// `prev = 0` saldría `[40, 100, 200/210, 150/160]`!).
pub fn flujo_e4b_paff_poc_tipo0_mmco5(entropia: Entropia) -> Vec<u8> {
    const MMCO_5: [MmcoOp; 1] = [MmcoOp::ReiniciarTodo];
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 2,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: true,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    // Cuadro 0 (IDR, poc_lsb=0, delta=-2 -> Top=0, Bot=-2, POC=-2): Y = 40
    let mut c0 = cab_base(TipoCorte::Idr, EstructuraCorte::Cuadro, entropia);
    c0.bottom_poc_present = true;
    c0.delta_poc_bottom = -2;
    let mbs0 = [
        Pcm420::uniforme(40, 128, 128),
        Pcm420::uniforme(40, 128, 128),
    ];
    anadir_nal(&mut f, NAL_IDR, &construir_corte_i_pcm_420(&c0, 1, &mbs0));
    // Cuadro 1 (I ref, fn=1, poc_lsb=8, delta=-9 -> Top=8, Bot=-1, POC=-1; MMCO 5 -> Top=9, Bot=0)
    let mut c1 = cab_base(TipoCorte::IRef, EstructuraCorte::Cuadro, entropia);
    c1.bottom_poc_present = true;
    c1.frame_num = 1;
    c1.poc_lsb = 8;
    c1.delta_poc_bottom = -9;
    c1.mmcos = &MMCO_5;
    let mbs1 = [
        Pcm420::uniforme(100, 128, 128),
        Pcm420::uniforme(100, 128, 128),
    ];
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_i_pcm_420(&c1, 1, &mbs1),
    );
    // Par 2: ambos campos son no-ref. La referencia previa sigue siendo el cuadro con MMCO 5.
    for (est, poc, y) in [
        (EstructuraCorte::CampoSuperior, 0, 200),
        (EstructuraCorte::CampoInferior, 1, 210),
    ] {
        let mut c2 = cab_base(TipoCorte::INoRef, est, entropia);
        c2.bottom_poc_present = true;
        c2.frame_num = 1;
        c2.poc_lsb = poc;
        let rbsp = construir_corte_i_pcm_420(&c2, 1, &[Pcm420::uniforme(y, 128, 128)]);
        anadir_nal(&mut f, NAL_CORTE_NO_REF, &rbsp);
    }
    // Par 3 (campos I ref, fn=1, poc_lsb=8 y 10 -> POC 8 y 10 < 16!): Y = 150/160
    for (est, poc, y) in [
        (EstructuraCorte::CampoSuperior, 8, 150),
        (EstructuraCorte::CampoInferior, 10, 160),
    ] {
        let mut c3 = cab_base(TipoCorte::IRef, est, entropia);
        c3.bottom_poc_present = true;
        c3.frame_num = 1;
        c3.poc_lsb = poc;
        let rbsp = construir_corte_i_pcm_420(&c3, 1, &[Pcm420::uniforme(y, 128, 128)]);
        anadir_nal(&mut f, NAL_CORTE_REF, &rbsp);
    }
    f
}

// ============================================================================
// E5 — MMCO 1, 2, 3, 4 y 6 sobre campos individuales (brecha UIT)
// ============================================================================

/// **E5**: `32×32` (`2×1` MB por campo), MMCO `4, 3` en `Top(1)` (fija `MaxLTF = 2` y promociona
/// solo `Bot(0)` (`picNumX = 3 - 3 = 0`) a `LTFIdx = 1`, cláusula 8.2.5.4.3), MMCO
/// `6, 1` en `Bot(1)` (marca `Bot(1)` como `LTFIdx = 2` y desmarca solo `Top(0)` `picNumX = 0`,
/// cláusula 8.2.5.4.1 `9917-9920`), y MMCO `2 (long_term_pic_num = 2)` en `Top(2)` (desmarca solo
/// `Bot(0)` por `LongTermPicNum = 2 * 1 = 2`, dejando `Bot(1)` `LTFIdx = 2` vivo para `Bot(2)`,
/// cláusula 8.2.5.4.2 `9932-9935`).
pub fn flujo_e5_paff_mmco_1_2_3_6(entropia: Entropia) -> Vec<u8> {
    const MMCO_T1: [MmcoOp; 2] = [MmcoOp::MaxLtPlus1(3), MmcoOp::StALt(2, 1)];
    const MMCO_B1: [MmcoOp; 2] = [MmcoOp::ActualALt(2), MmcoOp::DesmarcarSt(2)];
    const MMCO_T2: [MmcoOp; 1] = [MmcoOp::DesmarcarLt(2)];
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 3,
            ancho_mbs: 2,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 3,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let dos = |y: u8| [Pcm420::uniforme(y, 128, 128), Pcm420::uniforme(y, 128, 128)];
    let mut c_t0 = cab_base(TipoCorte::Idr, EstructuraCorte::CampoSuperior, entropia);
    c_t0.poc_lsb = 0;
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_i_pcm_420(&c_t0, 2, &dos(40)),
    );
    let mut c_b0 = cab_base(TipoCorte::IRef, EstructuraCorte::CampoInferior, entropia);
    c_b0.poc_lsb = 2;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_i_pcm_420(&c_b0, 2, &dos(60)),
    );

    let mut c_t1 = cab_base(TipoCorte::IRef, EstructuraCorte::CampoSuperior, entropia);
    c_t1.frame_num = 1;
    c_t1.poc_lsb = 4;
    c_t1.mmcos = &MMCO_T1;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_i_pcm_420(&c_t1, 2, &dos(100)),
    );
    let mut c_b1 = cab_base(TipoCorte::IRef, EstructuraCorte::CampoInferior, entropia);
    c_b1.frame_num = 1;
    c_b1.poc_lsb = 6;
    c_b1.mmcos = &MMCO_B1;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_i_pcm_420(&c_b1, 2, &dos(120)),
    );

    // Top(2): RefPicList0 = [Top(1) (ST, 100), Bot(0) (LT 1, 60), Bot(1) (LT 2, 120)].
    let mut c_t2 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoSuperior, entropia);
    c_t2.frame_num = 2;
    c_t2.poc_lsb = 8;
    c_t2.mmcos = &MMCO_T2;
    let rbsp_t2 = construir_corte_p_16x16(&c_t2, 2, 3, &[(1, (0, 0)), (2, (0, 0))]);
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_t2);
    // Bot(2): RefPicList0 = [Top(2) ([60, 120]), Top(1) (100), Bot(1) (LT 2, 120)].
    let mut c_b2 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoInferior, entropia);
    c_b2.frame_num = 2;
    c_b2.poc_lsb = 10;
    let rbsp_b2 = construir_corte_p_16x16(&c_b2, 2, 3, &[(1, (0, 0)), (2, (0, 0))]);
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_b2);
    f
}

// ============================================================================
// E6 — Salida de campo suelto sin pareja (cláusula C.4.5.3 / JM write_unpaired_field)
// ============================================================================

/// **E6**: `16×32`, un único campo superior IDR (`Y=200, Cb=90, Cr=170`) sin campo inferior;
/// al vaciar el DPB sale un fotograma completo con líneas impares neutras `128`.
pub fn flujo_e6_paff_campo_suelto(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 1,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let cab = cab_base(TipoCorte::Idr, EstructuraCorte::CampoSuperior, entropia);
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_i_pcm_420(&cab, 1, &[Pcm420::uniforme(200, 90, 170)]),
    );
    f
}

// ============================================================================
// E7 — Barrido de campo (Tablas 8-13 y 8-14) + CABAC campo + Tabla 9-43
// ============================================================================

/// **E7**: `32×32` (`2×1` MB por campo), High `t8x8 = 1`, `QPY = 26`, sin filtro:
/// - `Top IDR`: MB 0 `I_4x4` DC (`cbp = 1`, `blk0` `idx=1: 4, idx=3: -2` en Tabla 8-13),
///   MB 1 `I_8x8` DC (`t8x8 = 1`, `cbp = 1`, `blk8_0` `idx=1: 2, idx=2: 2, idx=14: 2` en Tabla
///   8-14; `idx = 14` usa columna campo de Tabla 9-43 `ctxIdxInc = 4` vs `5` en cuadro!).
/// - `Bot I`: `I_PCM` uniforme `128`.
pub fn flujo_e7_paff_barrido_campo_4x4_8x8(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 1,
            ancho_mbs: 2,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: true,
        }),
    );
    let mut c4 = [0i32; 16];
    c4[1] = 4;
    c4[3] = -2;
    let cero16 = [0i32; 16];
    let mut c8 = [0i32; 64];
    c8[1] = 2;
    c8[2] = 2;
    c8[14] = 2;

    let cab_t = cab_base(TipoCorte::Idr, EstructuraCorte::CampoSuperior, entropia);
    let rbsp_t = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &cab_t);
            // MB 0: I_4x4 DC, cbp = 1
            w.write_ue(MB_I_NXN);
            w.write_bit(false); // transform_size_8x8_flag = 0
            for _ in 0..16 {
                cavlc_intra_pred_mode(&mut w, MODO_DC, MODO_DC);
            }
            w.write_ue(MODO_CROMA_DC);
            cavlc::write_cbp_intra(&mut w, 1);
            w.write_se(0); // mb_qp_delta
            cavlc::encode_residual_block(&mut w, &c4, 16, 0);
            cavlc::encode_residual_block(&mut w, &cero16, 16, 2); // blk1: nA = 2
            cavlc::encode_residual_block(&mut w, &cero16, 16, 2); // blk2: nB = 2
            cavlc::encode_residual_block(&mut w, &cero16, 16, 0); // blk3: nA=0, nB=0
                                                                  // MB 1: I_8x8 DC, cbp = 1
            w.write_ue(MB_I_NXN);
            w.write_bit(true); // transform_size_8x8_flag = 1
            for _ in 0..4 {
                cavlc_intra_pred_mode(&mut w, MODO_DC, MODO_DC);
            }
            w.write_ue(MODO_CROMA_DC);
            cavlc::write_cbp_intra(&mut w, 1);
            w.write_se(0);
            // sub0 tc=0, sub1 tc=1, sub2 tc=2 -> nC de sub3 = (2+1+1)>>1 = 2
            cavlc_bloque_8x8(&mut w, &c8, [0, 0, 0, 2]);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&cab_t);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            // MB 0: I_4x4 DC, cbp = 1
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 0, false);
            for _ in 0..16 {
                cabac_intra_pred_mode(&mut c, MODO_DC, MODO_DC);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
            cabac_cbp_croma(&mut c, None, None, 1);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_16(&mut c, &c4, CTX_LUMA_4X4, true, true);
            cabac_bloque_16(&mut c, &cero16, CTX_LUMA_4X4, true, true);
            cabac_bloque_16(&mut c, &cero16, CTX_LUMA_4X4, true, true);
            cabac_bloque_16(&mut c, &cero16, CTX_LUMA_4X4, false, false);
            c.terminacion_0();
            // MB 1: I_8x8 DC, cbp = 1
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 0, true);
            for _ in 0..4 {
                cabac_intra_pred_mode(&mut c, MODO_DC, MODO_DC);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
            cabac_cbp_croma(&mut c, None, Some(1), 1);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_luma_8x8(&mut c, &c8);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp_t);
    let mut cab_b = cab_base(TipoCorte::IRef, EstructuraCorte::CampoInferior, entropia);
    cab_b.poc_lsb = 2;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_i_pcm_420(
            &cab_b,
            2,
            &[
                Pcm420::uniforme(128, 128, 128),
                Pcm420::uniforme(128, 128, 128),
            ],
        ),
    );
    f
}

// ============================================================================
// E8a y E8b — MV de croma por paridad Tabla 8-10 (±2 en 4:2:0, 0 en 4:2:2)
// ============================================================================

/// **E8a**: `16×32` 4:2:0: rampa vertical en Cb/Cr en `Top(0)`; `Bot(0)` predice de `Top(0)`
/// (`+2` octavos, tabla 8-10); `Top(1)` predice de `Bot(0)` (`-2` octavos,
/// ).
pub fn flujo_e8a_paff_croma_paridad_420(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 2,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 2,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let mut cb = [0u8; 64];
    let mut cr = [0u8; 64];
    for cfy in 0..8 {
        for cx in 0..8 {
            cb[cfy * 8 + cx] = (40 + 24 * cfy) as u8;
            cr[cfy * 8 + cx] = (216 - 24 * cfy) as u8;
        }
    }
    let cab_t0 = cab_base(TipoCorte::Idr, EstructuraCorte::CampoSuperior, entropia);
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_i_pcm_420(
            &cab_t0,
            1,
            &[Pcm420 {
                y: [100; 256],
                cb,
                cr,
            }],
        ),
    );
    let mut cab_b0 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoInferior, entropia);
    cab_b0.poc_lsb = 2;
    cab_b0.num_ref_l0 = Some(1);
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&cab_b0, 1, 1, &[(0, (0, 0))]),
    );

    let mut cab_t1 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoSuperior, entropia);
    cab_t1.frame_num = 1;
    cab_t1.poc_lsb = 4;
    // RefPicList0 de Top(1): [0]=Top(0), [1]=Bot(0) -> ref_idx=1 selecciona Bot(0) (-2 octavos!)
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&cab_t1, 1, 2, &[(1, (0, 0))]),
    );
    let mut cab_b1 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoInferior, entropia);
    cab_b1.frame_num = 1;
    cab_b1.poc_lsb = 6;
    // RefPicList0 de Bot(1): [0]=Bot(0) (misma paridad, 0 desplazamiento)
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&cab_b1, 1, 2, &[(0, (0, 0))]),
    );
    f
}

/// **E8b**: mismo patrón vertical en **4:2:2 (`ChromaArrayType = 2`)**: cláusula 8.4.1.4
/// exige `mvCLX[1] = mvLX[1]` (**0 desplazamiento** en paridad opuesta).
pub fn flujo_e8b_paff_croma_paridad_422(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_422,
            croma_idc: CROMA_422,
            poc_type: 0,
            max_refs: 2,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 2,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let mut cb = [0u8; 128];
    let mut cr = [0u8; 128];
    for cfy in 0..16 {
        for cx in 0..8 {
            cb[cfy * 8 + cx] = (40 + 12 * cfy) as u8;
            cr[cfy * 8 + cx] = (220 - 12 * cfy) as u8;
        }
    }
    let cab_t0 = cab_base(TipoCorte::Idr, EstructuraCorte::CampoSuperior, entropia);
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_i_pcm_422(
            &cab_t0,
            1,
            &[Pcm422 {
                y: [100; 256],
                cb,
                cr,
            }],
        ),
    );
    let mut cab_b0 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoInferior, entropia);
    cab_b0.poc_lsb = 2;
    cab_b0.num_ref_l0 = Some(1);
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&cab_b0, 1, 1, &[(0, (0, 0))]),
    );

    let mut cab_t1 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoSuperior, entropia);
    cab_t1.frame_num = 1;
    cab_t1.poc_lsb = 4;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&cab_t1, 1, 2, &[(1, (0, 0))]),
    );
    let mut cab_b1 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoInferior, entropia);
    cab_b1.frame_num = 1;
    cab_b1.poc_lsb = 6;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&cab_b1, 1, 2, &[(0, (0, 0))]),
    );
    f
}

// ============================================================================
// E9a y E9b — Directo temporal (Frm_To_Fld) y espacial (colZeroFlag sin escalar)
// ============================================================================

/// Construye un cuadro IDR `ancho_mbs × 2` con rampa vertical `Y(x, y) = 20 + 6*y`, Cb/Cr = 128.
fn cuadro_rampa_vertical(ancho_mbs: usize) -> Vec<Pcm420> {
    let mut mbs = Vec::with_capacity(ancho_mbs * 2);
    for mby in 0..2usize {
        for _ in 0..ancho_mbs {
            let mut y = [0u8; 256];
            for dy in 0..16 {
                let row = mby * 16 + dy;
                let val = (20 + 6 * row) as u8;
                y[dy * 16..dy * 16 + 16].fill(val);
            }
            mbs.push(Pcm420 {
                y,
                cb: [128; 64],
                cr: [128; 64],
            });
        }
    }
    mbs
}

/// **E9a**: `16×32`: cuadro IDR (`POC 0`) -> cuadro P futuro (`POC 4`, `mv = (0, 8)`) -> par B de
/// campos temporal (`POC Top = 2, Bot = 3`): `colPic = cuadro`, `Frm_To_Fld` escala `mvCol[1]`
/// `/ 2 = 4` (ec. 8-193) y `tb` usa el POC exacto de cada campo (`2` y `3`).
pub fn flujo_e9a_paff_directo_temporal(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 2,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let c0 = cab_base(TipoCorte::Idr, EstructuraCorte::Cuadro, entropia);
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_i_pcm_420(&c0, 1, &cuadro_rampa_vertical(1)),
    );
    let mut c1 = cab_base(TipoCorte::PRef, EstructuraCorte::Cuadro, entropia);
    c1.frame_num = 1;
    c1.poc_lsb = 4;
    // MB 0: mvd=(0,8) -> mv=(0,8); MB 1 (debajo): mvp=(0,8) -> mvd=(0,0) -> mv=(0,8)!
    let rbsp_c1 = construir_corte_p_16x16(&c1, 1, 1, &[(0, (0, 8)), (0, (0, 0))]);
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_c1);

    for (est, poc) in [
        (EstructuraCorte::CampoSuperior, 2),
        (EstructuraCorte::CampoInferior, 3),
    ] {
        let mut cb = cab_base(TipoCorte::BNoRef, est, entropia);
        cb.frame_num = 2;
        cb.poc_lsb = poc;
        cb.direct_spatial = false;
        let rbsp = match entropia {
            Entropia::Cavlc => {
                let mut w = BitWriter::new();
                escribir_cabecera_corte(&mut w, &cb);
                w.write_ue(0); // mb_skip_run
                w.write_ue(MB_B_DIRECT_16X16);
                cavlc::write_cbp_inter(&mut w, 0);
                w.rbsp_trailing_bits();
                w.into_bytes()
            }
            Entropia::Cabac => {
                let mut r = cabecera_corte_cabac(&cb);
                let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
                c.decision(ctx::SKIP_B, 0);
                cabac_mb_type_b_direct(&mut c, 0);
                cabac_cbp_croma(&mut c, None, None, 0);
                r.extend(c.terminar());
                r
            }
        };
        anadir_nal(&mut f, NAL_CORTE_NO_REF, &rbsp);
    }
    f
}

/// **E9b**: `32×32` (`2×1` MB por campo): cuadro IDR (`POC 0`) -> cuadro P futuro (`POC 4`,
/// `mvCol = (0, 2)`) -> par B de campos espacial (`POC 2`): MB 0 `B_L0_16x16` `mv = (0, 8)`,
/// MB 1 `B_Direct_16x16`. Por cláusula 8.4.1.2.2 NOTE 2, `colZeroFlag` **NO**
/// escala `mvCol[1]` -> `|2| > 1` -> `colZeroFlag = 0` -> MB 1 conserva `mv = (0, 8)`.
pub fn flujo_e9b_paff_directo_espacial_colzero(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 2,
            ancho_mbs: 2,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let c0 = cab_base(TipoCorte::Idr, EstructuraCorte::Cuadro, entropia);
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_i_pcm_420(&c0, 2, &cuadro_rampa_vertical(2)),
    );
    let mut c1 = cab_base(TipoCorte::PRef, EstructuraCorte::Cuadro, entropia);
    c1.frame_num = 1;
    c1.poc_lsb = 4;
    // 2x2 MBs en cuadro P: MB(0,0) mvd=(0,2), los otros 3 mvp=(0,2) -> mvd=(0,0) -> todos mv=(0,2)!
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(
            &c1,
            2,
            1,
            &[(0, (0, 2)), (0, (0, 0)), (0, (0, 0)), (0, (0, 0))],
        ),
    );

    for (est, poc) in [
        (EstructuraCorte::CampoSuperior, 2),
        (EstructuraCorte::CampoInferior, 2),
    ] {
        let mut cb = cab_base(TipoCorte::BNoRef, est, entropia);
        cb.frame_num = 2;
        cb.poc_lsb = poc;
        cb.direct_spatial = true;
        let rbsp = match entropia {
            Entropia::Cavlc => {
                let mut w = BitWriter::new();
                escribir_cabecera_corte(&mut w, &cb);
                // MB 0: B_L0_16x16 mv=(0,8), cbp=0
                w.write_ue(0);
                w.write_ue(MB_B_L0_16X16);
                w.write_se(0);
                w.write_se(8);
                cavlc::write_cbp_inter(&mut w, 0);
                // MB 1: B_Direct_16x16, cbp=0
                w.write_ue(0);
                w.write_ue(MB_B_DIRECT_16X16);
                cavlc::write_cbp_inter(&mut w, 0);
                w.rbsp_trailing_bits();
                w.into_bytes()
            }
            Entropia::Cabac => {
                let mut r = cabecera_corte_cabac(&cb);
                let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
                // MB 0: B_L0_16x16 mv=(0,8), cbp=0
                c.decision(ctx::SKIP_B, 0);
                cabac_mb_type_b_l0_16x16(&mut c, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 8);
                cabac_cbp_croma(&mut c, None, None, 0);
                c.terminacion_0();
                // MB 1: B_Direct_16x16 (left non-skip -> skip inc=1; left != Direct -> mb_type 1)
                c.decision(ctx::SKIP_B + 1, 0);
                cabac_mb_type_b_direct(&mut c, 1);
                cabac_cbp_croma(&mut c, None, Some(0), 0);
                r.extend(c.terminar());
                r
            }
        };
        anadir_nal(&mut f, NAL_CORTE_NO_REF, &rbsp);
    }
    f
}

// ============================================================================
// E10 — Ponderada explícita (P) e implícita con POC de campo (B, brecha UIT)
// ============================================================================

/// **E10**: `16×32`, `weighted_pred_flag = 1`, `weighted_bipred_idc = 2`:
/// - Par 0 (`POC 0/1`): `Y=60, Cb=80, Cr=160`.
/// - Par 1 (`POC 6/7`, P con WP explícita): `Top -> (80, 104, 140)`, `Bot -> (140, 80, 160)`.
/// - Par 2 (`POC 2/5`, B con WP implícita cláusula 8.4.3): `Top (tb=2,td=6 ->
///   w0=43,w1=21)` -> `(67, 88, 153)`; `Bot (tb=4,td=6 -> w0=22,w1=42)` -> `(113, 80, 160)`.
pub fn flujo_e10_paff_ponderada(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 2,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: true,
            weighted_bipred_idc: 2,
            transform_8x8: false,
        }),
    );
    // Par 0: POC 0 y 1
    let mut c_t0 = cab_base(TipoCorte::Idr, EstructuraCorte::CampoSuperior, entropia);
    c_t0.poc_lsb = 0;
    let mb0 = [Pcm420::uniforme(60, 80, 160)];
    anadir_nal(&mut f, NAL_IDR, &construir_corte_i_pcm_420(&c_t0, 1, &mb0));
    let mut c_b0 = cab_base(TipoCorte::IRef, EstructuraCorte::CampoInferior, entropia);
    c_b0.poc_lsb = 1;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_i_pcm_420(&c_b0, 1, &mb0),
    );

    // Par 1: POC 6 y 7, WP explícita en P
    let mut c_t1 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoSuperior, entropia);
    c_t1.frame_num = 1;
    c_t1.poc_lsb = 6;
    c_t1.pesos_l0 = Some(PesosL0 {
        log2_wd: 3,
        w_y: 12,
        o_y: -10,
        w_cb: 10,
        o_cb: 4,
        w_cr: 6,
        o_cr: 20,
    });
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&c_t1, 1, 1, &[(0, (0, 0))]),
    );

    let mut c_b1 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoInferior, entropia);
    c_b1.frame_num = 1;
    c_b1.poc_lsb = 7;
    c_b1.pesos_l0 = Some(PesosL0 {
        log2_wd: 3,
        w_y: 16,
        o_y: 20,
        w_cb: 8,
        o_cb: 0,
        w_cr: 8,
        o_cr: 0,
    });
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&c_b1, 1, 1, &[(0, (0, 0))]),
    );

    // Par 2: POC 2 y 5, B_Bi_16x16 con WP implícita (wbp = 2)
    for (est, poc) in [
        (EstructuraCorte::CampoSuperior, 2),
        (EstructuraCorte::CampoInferior, 5),
    ] {
        let mut cb = cab_base(TipoCorte::BNoRef, est, entropia);
        cb.frame_num = 2;
        cb.poc_lsb = poc;
        cb.direct_spatial = true;
        let rbsp = match entropia {
            Entropia::Cavlc => {
                let mut w = BitWriter::new();
                escribir_cabecera_corte(&mut w, &cb);
                w.write_ue(0);
                w.write_ue(MB_B_BI_16X16);
                w.write_se(0);
                w.write_se(0);
                w.write_se(0);
                w.write_se(0);
                cavlc::write_cbp_inter(&mut w, 0);
                w.rbsp_trailing_bits();
                w.into_bytes()
            }
            Entropia::Cabac => {
                let mut r = cabecera_corte_cabac(&cb);
                let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
                c.decision(ctx::SKIP_B, 0);
                cabac_mb_type_b_bi_16x16(&mut c, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
                cabac_cbp_croma(&mut c, None, None, 0);
                r.extend(c.terminar());
                r
            }
        };
        anadir_nal(&mut f, NAL_CORTE_NO_REF, &rbsp);
    }
    f
}

// ============================================================================
// E11 — Desbloqueo PAFF: bS = 3 horizontal intra, mvlimit = 2 y bS = 2 coefs
// ============================================================================

/// **E11a**: campo IDR `32×32` (`2×2` MBs `I_16x16` DC a `QPY = 42`, `deblock_idc = 0`, valores
/// previos `[118, 138, 138, 118]`): el borde vertical `x = 16` filtra con **`bS = 4`** (5 tomas)
/// y el borde horizontal `y = 16` con **`bS = 3`** (3 tomas, cláusula 8.7.2.1).
pub fn flujo_e11a_paff_desbloqueo_intra_bs3(entropia: Entropia) -> Vec<u8> {
    const DC_LV: [i32; 4] = [-2, 4, 4, -4];
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 1,
            ancho_mbs: 2,
            alto_campo_mbs: 2,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let mut cab_t = cab_base(TipoCorte::Idr, EstructuraCorte::CampoSuperior, entropia);
    cab_t.slice_qp_delta = 16; // QPY = 42
    cab_t.deblock_idc = FILTRO_ACTIVO;
    let rbsp_t = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &cab_t);
            for &lv in &DC_LV {
                w.write_ue(MB_I16_DC_0_0);
                w.write_ue(MODO_CROMA_DC);
                w.write_se(0);
                let mut dc = [0i32; 16];
                dc[0] = lv;
                cavlc::encode_residual_block(&mut w, &dc, 16, 0);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&cab_t);
            let mut c = Codificador::nuevo(42, MODELO_I);
            for (idx, &lv) in DC_LV.iter().enumerate() {
                if idx > 0 {
                    c.terminacion_0();
                }
                let inc = usize::from(idx % 2 > 0) + usize::from(idx / 2 > 0);
                cabac_mb_type_i16(&mut c, inc, false, 0, MODO_DC);
                cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
                cabac_mb_qp_delta(&mut c, 0, false);
                let mut dc = [0i32; 16];
                dc[0] = lv;
                cabac_bloque_16(&mut c, &dc, CTX_I16_DC, true, true);
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp_t);
    let mut cab_b = cab_base(TipoCorte::IRef, EstructuraCorte::CampoInferior, entropia);
    cab_b.poc_lsb = 2;
    let neutros: Vec<Pcm420> = (0..4).map(|_| Pcm420::uniforme(128, 128, 128)).collect();
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_i_pcm_420(&cab_b, 2, &neutros),
    );
    f
}

/// **E11b**: campo P `32×32` (`2×2` MBs a `QPY = 42`, `deblock_idc = 0`) sobre campo IDR escalón
/// (`110` en `MB(0,0)`, `140` en los demás):
/// - `MB(0,0) mv=(0,0)`, `MB(1,0) mv=(0,1)` (`|dMV_y|=1 < 2 -> bS=0` en `x=16`),
/// - `MB(0,1) mv=(0,2)` (`|dMV_y|=2 >= mvlimit(2) -> bS=1` en `y=16`, NOTE 3),
/// - `MB(1,1) mv=(0,1)` + `blk0 c[0]=-1` (`bS = 2` en `y=16` col `16..19`).
pub fn flujo_e11b_paff_desbloqueo_p_mvlimit2_bs2(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 2,
            ancho_mbs: 2,
            alto_campo_mbs: 2,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let ref_mbs = [
        Pcm420::uniforme(110, 128, 128),
        Pcm420::uniforme(140, 128, 128),
        Pcm420::uniforme(140, 128, 128),
        Pcm420::uniforme(140, 128, 128),
    ];
    let neutros = [
        Pcm420::uniforme(128, 128, 128),
        Pcm420::uniforme(128, 128, 128),
        Pcm420::uniforme(128, 128, 128),
        Pcm420::uniforme(128, 128, 128),
    ];
    let c_t0 = cab_base(TipoCorte::Idr, EstructuraCorte::CampoSuperior, entropia);
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_i_pcm_420(&c_t0, 2, &ref_mbs),
    );
    let mut c_b0 = cab_base(TipoCorte::IRef, EstructuraCorte::CampoInferior, entropia);
    c_b0.poc_lsb = 2;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_i_pcm_420(&c_b0, 2, &neutros),
    );

    let mut c_t1 = cab_base(TipoCorte::PRef, EstructuraCorte::CampoSuperior, entropia);
    c_t1.frame_num = 1;
    c_t1.poc_lsb = 4;
    c_t1.slice_qp_delta = 16; // QPY = 42
    c_t1.deblock_idc = FILTRO_ACTIVO;
    let mut c_blk0 = [0i32; 16];
    c_blk0[0] = -1;
    let cero16 = [0i32; 16];
    let rbsp_t1 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c_t1);
            // MB(0,0) mvd=(0,0), MB(1,0) mvd=(0,1), MB(0,1) mvd=(0,2): todos cbp=0
            for &(mx, my) in &[(0, 0), (0, 1), (0, 2)] {
                w.write_ue(0);
                w.write_ue(MB_P_L0_16X16);
                w.write_se(mx);
                w.write_se(my);
                cavlc::write_cbp_inter(&mut w, 0);
            }
            // MB(1,1): mvp=(0,1) -> mvd=(0,0), cbp=1, blk0 c[0]=-1
            w.write_ue(0);
            w.write_ue(MB_P_L0_16X16);
            w.write_se(0);
            w.write_se(0);
            cavlc::write_cbp_inter(&mut w, 1);
            w.write_se(0); // mb_qp_delta
            cavlc::encode_residual_block(&mut w, &c_blk0, 16, 0);
            cavlc::encode_residual_block(&mut w, &cero16, 16, 1); // blk1: (1+0+1)>>1 = 1
            cavlc::encode_residual_block(&mut w, &cero16, 16, 1); // blk2: (0+1+1)>>1 = 1
            cavlc::encode_residual_block(&mut w, &cero16, 16, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c_t1);
            let mut c = Codificador::nuevo(42, CABAC_INIT_IDC + 1);
            // MB(0,0): skip inc=0, mvd=(0,0)
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.terminacion_0();
            // MB(1,0): skip inc=1, mvd=(0,1) (left mvd=0 -> inc=0)
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 1);
            cabac_cbp_croma(&mut c, None, Some(0), 0);
            c.terminacion_0();
            // MB(0,1): skip inc=1, mvd=(0,2) (top mvd=0 -> inc=0)
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 2);
            cabac_cbp_croma(&mut c, Some(0), None, 0);
            c.terminacion_0();
            // MB(1,1): skip inc=2, mvd=(0,0) (|mvdA_y|+|mvdB_y| = 2+1 = 3 > 2 -> inc_y = 1!)
            c.decision(ctx::SKIP_P + 2, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 1, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 1);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_16(&mut c, &c_blk0, CTX_LUMA_4X4, false, false);
            cabac_bloque_16(&mut c, &cero16, CTX_LUMA_4X4, true, false);
            cabac_bloque_16(&mut c, &cero16, CTX_LUMA_4X4, false, true);
            cabac_bloque_16(&mut c, &cero16, CTX_LUMA_4X4, false, false);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_t1);
    let mut c_b1 = cab_base(TipoCorte::IRef, EstructuraCorte::CampoInferior, entropia);
    c_b1.frame_num = 1;
    c_b1.poc_lsb = 6;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_i_pcm_420(&c_b1, 2, &neutros),
    );
    f
}

// ============================================================================
// R1 y R2 — Barreras negativas (PAFF y MBAFF)
// ============================================================================

/// **R1**: SPS con `frame_mbs_only_flag = 0` y `direct_8x8_inference_flag = 0` (prohibido por
/// cláusula 7.4.2.1.1) + PPS + corte IDR mínimo para activar el SPS.
pub fn flujo_r1_fmo0_sin_direct_8x8(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 0,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: false,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 1,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let cab = cab_base(TipoCorte::Idr, EstructuraCorte::Cuadro, entropia);
    let mbs = [
        Pcm420::uniforme(128, 128, 128),
        Pcm420::uniforme(128, 128, 128),
    ];
    anadir_nal(&mut f, NAL_IDR, &construir_corte_i_pcm_420(&cab, 1, &mbs));
    f
}

/// **R2**: campo P PAFF con `num_ref_idx_l0_active = 3`, solo 1 campo de referencia en el DPB y
/// `ref_idx = 5` fuera de rango (cláusula 7.4.5.1): debe rechazarse con `DecodeError::Truncated`.
pub fn flujo_r2_paff_ref_idx_fuera_de_rango(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_MAIN,
            croma_idc: CROMA_420,
            poc_type: 0,
            max_refs: 1,
            ancho_mbs: 1,
            alto_campo_mbs: 1,
            direct_8x8_inference: true,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            bottom_poc_present: false,
            ref_l0_defecto: 3,
            ref_l1_defecto: 1,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            transform_8x8: false,
        }),
    );
    let c_t = cab_base(TipoCorte::Idr, EstructuraCorte::CampoSuperior, entropia);
    let mb_t = [Pcm420::uniforme(100, 128, 128)];
    anadir_nal(&mut f, NAL_IDR, &construir_corte_i_pcm_420(&c_t, 1, &mb_t));
    let mut c_b = cab_base(TipoCorte::PRef, EstructuraCorte::CampoInferior, entropia);
    c_b.poc_lsb = 2;
    anadir_nal(
        &mut f,
        NAL_CORTE_REF,
        &construir_corte_p_16x16(&c_b, 1, 3, &[(5, (0, 0))]),
    );
    f
}
