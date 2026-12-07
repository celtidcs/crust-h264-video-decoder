//! Generadores de flujos sintéticos H.264 4:4:4 (`chroma_format_idc = 3`) para las barreras de
//! de 4:4:4 (`ChromaArrayType = 3`, `separate_colour_plane_flag = 1` y
//! `qpprime_y_zero_transform_bypass_flag = 1`).
//!
//! Todos los flujos son conformes a UIT-T H.264 (V15, 08/2024) con `vui_parameters_present_flag
//! = 0` (orden normativo `(Y, Cb, Cr)` en el decodificador y en JM 19.0) y cubren tanto CAVLC
//! como CABAC.

use super::entropia::{
    cabac_bloque_4x4, cabac_bloque_8x8, cabac_cbp_sin_croma, cabac_intra_pred_mode,
    cabac_mb_qp_delta, cabac_mb_type_b_bi_16x16, cabac_mb_type_i16_sin_croma, cabac_mb_type_i_nxn,
    cabac_mb_type_p_ipcm_prefijo, cabac_mb_type_p_l0_16x16, cabac_mvd_comp,
    cabac_transform_size_8x8, cavlc_bloque_8x8, cavlc_intra_pred_mode, ctx,
    empaquetar_pcm_444_bytes, empaquetar_pcm_plano_bytes, escribir_cbp_inter_sin_croma,
    escribir_cbp_intra_sin_croma, escribir_muestras_pcm_444, escribir_muestras_pcm_plano,
    Codificador444, CTX_16AC, CTX_16DC, CTX_4X4, CTX_8X8, MODELO_I,
};
use crust_h264_common::cavlc;
use crust_h264_common::BitWriter;

/// Lado de un macrobloque de luma (y de croma en 4:4:4, tabla 6-1).
pub const LADO_MB: usize = 16;

/// `nal_unit_type` y `nal_ref_idc` (cláusula 7.3.1, tabla 7-1).
const NAL_SPS: u8 = 0x67;
const NAL_PPS: u8 = 0x68;
const NAL_IDR: u8 = 0x65;
const NAL_CORTE_REF: u8 = 0x41;
const NAL_CORTE_NO_REF: u8 = 0x01;

/// `profile_idc` High 4:4:4 Predictive (cláusula A.2.7) y CAVLC 4:4:4 Intra (cláusula A.2.11).
const PERFIL_HIGH_444: u32 = 244;
const PERFIL_CAVLC_444_INTRA: u32 = 44;

/// `level_idc` 4.0.
const NIVEL_40: u32 = 40;

/// `chroma_format_idc = 3` (4:4:4, tabla 6-1).
const CROMA_444: u32 = 3;

/// `pic_init_qp_minus26 = 0` -> base QP 26 (ec. 7-30).
const PIC_INIT_QP: i32 = 26;

/// `cabac_init_idc = 0` en cortes P/B.
const CABAC_INIT_IDC: usize = 0;

/// `slice_type` (+5: todos los cortes del cuadro son del mismo tipo, tabla 7-6).
const CORTE_P: u32 = 5;
const CORTE_B: u32 = 6;
const CORTE_I: u32 = 7;

/// `disable_deblocking_filter_idc` (cláusula 7.4.3).
const FILTRO_ACTIVO: u32 = 0;
const SIN_FILTRO: u32 = 1;

/// `mb_type` en cortes I (tabla 7-11).
const MB_I_NXN: u32 = 0;
const MB_I16_VERT_0_0: u32 = 1;
const MB_I16_HOR_0_0: u32 = 2;
const MB_I16_DC_0_0: u32 = 3;
const MB_I16_DC_0_15: u32 = 15;
const MB_I_PCM: u32 = 25;

/// `mb_type` en cortes P y B (tablas 7-13 y 7-14).
const MB_P_L0_16X16: u32 = 0;
const MB_P_I_PCM: u32 = 30;
const MB_B_BI_16X16: u32 = 3;

/// Modos `Intra_4x4` / `Intra_8x8` / `Intra_16x16` (cláusulas 8.3.1, 8.3.2, 8.3.3).
const MODO_VERT: u32 = 0;
const MODO_HOR: u32 = 1;
const MODO_DC: u32 = 2;
const MODO_DDL: u32 = 3;

/// Orden zig-zag 4×4 (`(fila, col)`, tabla 8-13).
const ZZ4: [(usize, usize); 16] = [
    (0, 0),
    (0, 1),
    (1, 0),
    (2, 0),
    (1, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (2, 1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (2, 3),
    (3, 2),
    (3, 3),
];

/// Orden zig-zag 8×8 (`(fila, col)`, tabla 8-14).
const ZZ8: [(usize, usize); 64] = [
    (0, 0),
    (0, 1),
    (1, 0),
    (2, 0),
    (1, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (2, 1),
    (3, 0),
    (4, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 4),
    (0, 5),
    (1, 4),
    (2, 3),
    (3, 2),
    (4, 1),
    (5, 0),
    (6, 0),
    (5, 1),
    (4, 2),
    (3, 3),
    (2, 4),
    (1, 5),
    (0, 6),
    (0, 7),
    (1, 6),
    (2, 5),
    (3, 4),
    (4, 3),
    (5, 2),
    (6, 1),
    (7, 0),
    (7, 1),
    (6, 2),
    (5, 3),
    (4, 4),
    (3, 5),
    (2, 6),
    (1, 7),
    (2, 7),
    (3, 6),
    (4, 5),
    (5, 4),
    (6, 3),
    (7, 2),
    (7, 3),
    (6, 4),
    (5, 5),
    (4, 6),
    (3, 7),
    (4, 7),
    (5, 6),
    (6, 5),
    (7, 4),
    (7, 5),
    (6, 6),
    (5, 7),
    (6, 7),
    (7, 6),
    (7, 7),
];

/// Entropía de un flujo sintético.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entropia {
    /// CAVLC (`entropy_coding_mode_flag = 0`).
    Cavlc,
    /// CABAC (`entropy_coding_mode_flag = 1`).
    Cabac,
}

/// Tipo de imagen para la cabecera de corte.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TipoImagen {
    Idr,
    P,
    BNoRef,
}

/// Configuración de las 12 listas de escalado de SPS o PPS (`0..5` 4×4, `6..11` 8×8;
/// `None` = lista ausente -> aplica regla de respaldo A o B de tabla 7-2).
#[derive(Clone, Copy)]
enum ListasEscalado12 {
    /// `*_scaling_matrix_present_flag = 0` (`Flat_4x4_16` y `Flat_8x8_16`).
    Ausente,
    /// `*_scaling_matrix_present_flag = 1` con valores constantes opcionales para `0..12`.
    Presente([Option<u8>; 12]),
}

/// Parámetros de un SPS 4:4:4 progresivo (cláusula 7.3.2.1.1).
struct ConfigSps {
    perfil: u32,
    sep: bool,
    bits_luma: u8,
    bits_croma: u8,
    bypass: bool,
    escalado: ListasEscalado12,
    max_refs: u32,
    ancho_mbs: u32,
    alto_mbs: u32,
    recorte: Option<(u32, u32, u32, u32)>,
}

/// Parámetros de un PPS 4:4:4 (cláusula 7.3.2.2).
struct ConfigPps {
    entropia: Entropia,
    transform_8x8: bool,
    escalado: ListasEscalado12,
    ponderada_p: bool,
    bipred_idc: u32,
    cqp1: i32,
    cqp2: i32,
}

/// Pesos explícitos de una lista (`L0` o `L1`) para 1 referencia en `pred_weight_table`.
#[derive(Clone, Copy)]
struct PesosLista {
    y: (i32, i32),
    cb: (i32, i32),
    cr: (i32, i32),
}

/// Tabla `pred_weight_table` explícita (cláusula 7.3.3.2).
#[derive(Clone, Copy)]
struct TablaPesos {
    denom_y: u32,
    denom_c: u32,
    l0: PesosLista,
    l1: Option<PesosLista>,
}

/// Cabecera de corte (cláusula 7.3.3).
#[derive(Clone, Copy)]
struct ConfigCorte {
    first_mb: u32,
    imagen: TipoImagen,
    entropia: Entropia,
    colour_plane_id: Option<u32>,
    frame_num: u32,
    poc_lsb: u32,
    slice_qp_delta: i32,
    deblock_idc: u32,
    pesos: Option<TablaPesos>,
}

/// Muestras de un macrobloque `I_PCM` 4:4:4 (`ChromaArrayType = 3`: 256×3 muestras).
#[derive(Clone)]
struct MuestrasPcm444 {
    y: [u16; 256],
    u: [u16; 256],
    v: [u16; 256],
}

impl MuestrasPcm444 {
    fn uniforme(y: u16, u: u16, v: u16) -> Self {
        Self {
            y: [y; 256],
            u: [u; 256],
            v: [v; 256],
        }
    }

    fn desde_fn(
        fy: impl Fn(usize, usize) -> u16,
        fu: impl Fn(usize, usize) -> u16,
        fv: impl Fn(usize, usize) -> u16,
    ) -> Self {
        let mut s = Self::uniforme(0, 0, 0);
        for row in 0..LADO_MB {
            for col in 0..LADO_MB {
                let i = row * LADO_MB + col;
                s.y[i] = fy(col, row);
                s.u[i] = fu(col, row);
                s.v[i] = fv(col, row);
            }
        }
        s
    }
}

/// Añade un NAL Annex-B con código de inicio `00 00 00 01` y prevención de emulación (cláusula 7.4.1.1).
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

/// Escribe una lista de escalado constante `valor` de tamaño `tam` (`16` o `64`, cláusula 7.3.2.1.1.1).
fn escribir_lista_constante(w: &mut BitWriter, tam: usize, valor: u8) {
    // lastScale parte de 8: delta_scale[0] = valor - 8 -> nextScale = valor.
    w.write_se(i32::from(valor) - 8);
    for _ in 1..tam {
        w.write_se(0);
    }
}

/// Construye un SPS 4:4:4 progresivo con hasta 12 listas de escalado (cláusula 7.3.2.1.1).
fn construir_sps(cfg: ConfigSps) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(cfg.perfil, 8);
    w.write_bits(0, 8); // constraint_set0..5_flag = 0
    w.write_bits(NIVEL_40, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(CROMA_444);
    w.write_bit(cfg.sep); // separate_colour_plane_flag
    w.write_ue(u32::from(cfg.bits_luma - 8));
    w.write_ue(u32::from(cfg.bits_croma - 8));
    w.write_bit(cfg.bypass); // qpprime_y_zero_transform_bypass_flag
    match cfg.escalado {
        ListasEscalado12::Ausente => w.write_bit(false),
        ListasEscalado12::Presente(listas) => {
            w.write_bit(true);
            for (i, opt) in listas.iter().enumerate() {
                match opt {
                    Some(v) => {
                        w.write_bit(true);
                        escribir_lista_constante(&mut w, if i < 6 { 16 } else { 64 }, *v);
                    }
                    None => w.write_bit(false),
                }
            }
        }
    }
    w.write_ue(0); // log2_max_frame_num_minus4 = 0 -> 4 bits
    w.write_ue(0); // pic_order_cnt_type = 0
    w.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4 = 0 -> 4 bits
    w.write_ue(cfg.max_refs);
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(cfg.ancho_mbs - 1);
    w.write_ue(cfg.alto_mbs - 1);
    w.write_bit(true); // frame_mbs_only_flag = 1 (progresivo)
    w.write_bit(true); // direct_8x8_inference_flag = 1
    match cfg.recorte {
        Some((izq, der, arr, abj)) => {
            w.write_bit(true);
            w.write_ue(izq);
            w.write_ue(der);
            w.write_ue(arr);
            w.write_ue(abj);
        }
        None => w.write_bit(false),
    }
    w.write_bit(false); // vui_parameters_present_flag = 0 -> orden (Y, Cb, Cr)
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Construye un PPS 4:4:4 con extensión High (hasta 12 listas cuando `t8x8 = true`, cláusula 7.3.2.2).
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
    let hay_ext = cfg.transform_8x8
        || !matches!(cfg.escalado, ListasEscalado12::Ausente)
        || cfg.cqp2 != cfg.cqp1;
    if hay_ext {
        w.write_bit(cfg.transform_8x8);
        match cfg.escalado {
            ListasEscalado12::Ausente => w.write_bit(false),
            ListasEscalado12::Presente(listas) => {
                w.write_bit(true);
                let total = if cfg.transform_8x8 { 12 } else { 6 };
                for (i, opt) in listas.iter().take(total).enumerate() {
                    match opt {
                        Some(v) => {
                            w.write_bit(true);
                            escribir_lista_constante(&mut w, if i < 6 { 16 } else { 64 }, *v);
                        }
                        None => w.write_bit(false),
                    }
                }
            }
        }
        w.write_se(cfg.cqp2);
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Escribe una lista `L0` o `L1` de `pred_weight_table` (cláusula 7.3.3.2, `ChromaArrayType = 3`).
fn escribir_pesos_lista(w: &mut BitWriter, p: PesosLista) {
    w.write_bit(true); // luma_weight_lX_flag
    w.write_se(p.y.0);
    w.write_se(p.y.1);
    w.write_bit(true); // chroma_weight_lX_flag
    w.write_se(p.cb.0);
    w.write_se(p.cb.1);
    w.write_se(p.cr.0);
    w.write_se(p.cr.1);
}

/// Escribe la cabecera de corte (cláusula 7.3.3, con `colour_plane_id` cuando `sep = 1`).
fn escribir_cabecera_corte(w: &mut BitWriter, cfg: ConfigCorte) {
    w.write_ue(cfg.first_mb);
    let stype = match cfg.imagen {
        TipoImagen::Idr => CORTE_I,
        TipoImagen::P => CORTE_P,
        TipoImagen::BNoRef => CORTE_B,
    };
    w.write_ue(stype);
    w.write_ue(0); // pic_parameter_set_id
    if let Some(cpid) = cfg.colour_plane_id {
        w.write_bits(cpid, 2); // colour_plane_id
    }
    w.write_bits(cfg.frame_num, 4);
    if cfg.imagen == TipoImagen::Idr {
        w.write_ue(0); // idr_pic_id
    }
    w.write_bits(cfg.poc_lsb, 4);
    if cfg.imagen == TipoImagen::BNoRef {
        w.write_bit(true); // direct_spatial_mv_pred_flag
    }
    if cfg.imagen != TipoImagen::Idr {
        w.write_bit(false); // num_ref_idx_active_override_flag
        w.write_bit(false); // ref_pic_list_modification_flag_l0
        if cfg.imagen == TipoImagen::BNoRef {
            w.write_bit(false); // ref_pic_list_modification_flag_l1
        }
    }
    if let Some(tp) = cfg.pesos {
        w.write_ue(tp.denom_y);
        w.write_ue(tp.denom_c);
        escribir_pesos_lista(w, tp.l0);
        if let Some(l1) = tp.l1 {
            escribir_pesos_lista(w, l1);
        }
    }
    match cfg.imagen {
        TipoImagen::Idr => {
            w.write_bit(false); // no_output_of_prior_pics_flag
            w.write_bit(false); // long_term_reference_flag
        }
        TipoImagen::P => w.write_bit(false), // adaptive_ref_pic_marking_mode_flag
        TipoImagen::BNoRef => {}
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
    if cfg.entropia == Entropia::Cabac {
        while !w.is_byte_aligned() {
            w.write_bit(true); // cabac_alignment_one_bit
        }
    }
}

/// Cabecera de corte CABAC ya alineada a octeto.
fn cabecera_corte_cabac(cfg: ConfigCorte) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, cfg);
    w.into_bytes()
}

/// Convierte una matriz 4×4 en orden raster (`[fila][col]`) al orden zig-zag 4×4.
fn a_zigzag_4x4(m: &[[i32; 4]; 4]) -> [i32; 16] {
    let mut zz = [0i32; 16];
    for (k, &(r, c)) in ZZ4.iter().enumerate() {
        zz[k] = m[r][c];
    }
    zz
}

/// Convierte una matriz 8×8 en orden raster (`[fila][col]`) al orden zig-zag 8×8.
fn a_zigzag_8x8(m: &[[i32; 8]; 8]) -> [i32; 64] {
    let mut zz = [0i32; 64];
    for (k, &(r, c)) in ZZ8.iter().enumerate() {
        zz[k] = m[r][c];
    }
    zz
}

/// Construye un corte IDR compuesto íntegramente por macrobloques `I_PCM` 4:4:4 (`sep = 0`).
fn construir_idr_ipcm_444(
    entropia: Entropia,
    bits_luma: u8,
    bits_croma: u8,
    mbs: &[MuestrasPcm444],
    deblock_idc: u32,
) -> Vec<u8> {
    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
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
                escribir_muestras_pcm_444(&mut w, bits_luma, bits_croma, &mb.y, &mb.u, &mb.v);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP, MODELO_I);
            for (idx, mb) in mbs.iter().enumerate() {
                if idx > 0 {
                    c.terminacion_0();
                }
                let inc = usize::from(idx > 0);
                c.decision(ctx::MB_TYPE_I + inc, 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_444_bytes(
                    bits_luma, bits_croma, &mb.y, &mb.u, &mb.v,
                ));
                c.reiniciar_motor();
            }
            r.extend(c.terminar());
            r
        }
    }
}

/// Construye un corte IDR de `mbs.len()` macrobloques `I_PCM` para un único plano (`sep = 1`).
fn construir_idr_ipcm_plano(
    entropia: Entropia,
    bits: u8,
    cpid: u32,
    first_mb: u32,
    mbs: &[[u16; 256]],
) -> Vec<u8> {
    let cab = ConfigCorte {
        first_mb,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: Some(cpid),
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for mb in mbs {
                w.write_ue(MB_I_PCM);
                escribir_muestras_pcm_plano(&mut w, bits, mb);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP, MODELO_I);
            for (idx, mb) in mbs.iter().enumerate() {
                if idx > 0 {
                    c.terminacion_0();
                }
                let inc = usize::from(idx > 0);
                c.decision(ctx::MB_TYPE_I + inc, 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_plano_bytes(bits, mb));
                c.reiniciar_motor();
            }
            r.extend(c.terminar());
            r
        }
    }
}

/// Emite el bloque `I_8x8` de un único MB `1×1` con `cbp = 1` y `blk0` codificado (`sep = 0`).
fn construir_corte_unico_i8x8_sep0(
    entropia: Entropia,
    qp_delta: i32,
    y_zz: &[i32; 64],
    cb_zz: &[i32; 64],
    cr_zz: &[i32; 64],
) -> Vec<u8> {
    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: qp_delta,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_NXN);
            w.write_bit(true); // transform_size_8x8_flag = 1
            for _ in 0..4 {
                cavlc_intra_pred_mode(&mut w, MODO_DC, MODO_DC);
            }
            escribir_cbp_intra_sin_croma(&mut w, 1);
            w.write_se(0); // mb_qp_delta
                           // Cada bloque 8x8 CAVLC son 4 sub-bloques 4x4; los nC internos del bloque 0
                           // siguen cláusula 9.2.1 sobre la rejilla 4x4 del propio plano.
            for blk in [y_zz, cb_zz, cr_zz] {
                let mut tc = [0i32; 4];
                for (i4, t) in tc.iter_mut().enumerate() {
                    *t = (0..16).filter(|&k| blk[4 * k + i4] != 0).count() as i32;
                }
                let ncs = [0, tc[0], tc[0], (tc[1] + tc[2] + 1) >> 1];
                cavlc_bloque_8x8(&mut w, blk, ncs);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP + qp_delta, MODELO_I);
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 0, true);
            for _ in 0..4 {
                cabac_intra_pred_mode(&mut c, MODO_DC, MODO_DC);
            }
            cabac_cbp_sin_croma(&mut c, None, None, 1);
            cabac_mb_qp_delta(&mut c, 0, false);
            // En ChromaArrayType = 3, bloque 8x8 lleva coded_block_flag con (na, nb) = (true, true).
            cabac_bloque_8x8(&mut c, y_zz, CTX_8X8[0], Some((true, true)));
            cabac_bloque_8x8(&mut c, cb_zz, CTX_8X8[1], Some((true, true)));
            cabac_bloque_8x8(&mut c, cr_zz, CTX_8X8[2], Some((true, true)));
            r.extend(c.terminar());
            r
        }
    }
}

/// Construye un corte IDR `1×1` `I_8x8` para un único plano `cpid` (`sep = 1`, SIN `cbf` 8×8).
fn construir_corte_unico_i8x8_sep1(
    entropia: Entropia,
    cpid: u32,
    qp_delta: i32,
    zz: &[i32; 64],
) -> Vec<u8> {
    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: Some(cpid),
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: qp_delta,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_NXN);
            w.write_bit(true);
            for _ in 0..4 {
                cavlc_intra_pred_mode(&mut w, MODO_DC, MODO_DC);
            }
            escribir_cbp_intra_sin_croma(&mut w, 1);
            w.write_se(0);
            let mut tc = [0i32; 4];
            for (i4, t) in tc.iter_mut().enumerate() {
                *t = (0..16).filter(|&k| zz[4 * k + i4] != 0).count() as i32;
            }
            let ncs = [0, tc[0], tc[0], (tc[1] + tc[2] + 1) >> 1];
            cavlc_bloque_8x8(&mut w, zz, ncs);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP + qp_delta, MODELO_I);
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 0, true);
            for _ in 0..4 {
                cabac_intra_pred_mode(&mut c, MODO_DC, MODO_DC);
            }
            cabac_cbp_sin_croma(&mut c, None, None, 1);
            cabac_mb_qp_delta(&mut c, 0, false);
            // ChromaArrayType = 0 -> SIN coded_block_flag.
            cabac_bloque_8x8(&mut c, zz, CTX_8X8[0], None);
            r.extend(c.terminar());
            r
        }
    }
}

/// Destino entrópico para emitir los 16 modos `Intra_4x4`.
enum DestinoModos<'a> {
    Cavlc(&'a mut BitWriter),
    Cabac(&'a mut Codificador444),
}

/// Emite los 16 modos `Intra_4x4` de un MB `I_4x4` calculando cada MPM (cláusula 8.3.1.1
/// ). `modos_izq` indica los 4 modos del borde derecho del MB izquierdo
/// (`[fila0, fila1, fila2, fila3]`), o `None` si no hay MB izquierdo; `hay_sup_mb` indica si
/// existe MB superior (suponiendo modo 2 DC en su borde inferior, p. ej. `I_PCM`).
fn escribir_modos_i4x4(
    mut destino: DestinoModos<'_>,
    modos: &[u32; 16],
    modos_izq: Option<[u32; 4]>,
    hay_sup_mb: bool,
) {
    // Coordenadas (bx, by) en bloques 4x4 del orden de escaneo 0..16.
    const POS: [(usize, usize); 16] = [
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
    let mut rejilla = [[MODO_DC; 4]; 4];
    for (idx, &(bx, by)) in POS.iter().enumerate() {
        let mpm = if (bx == 0 && modos_izq.is_none()) || (by == 0 && !hay_sup_mb) {
            MODO_DC
        } else {
            let ma = if bx > 0 {
                rejilla[by][bx - 1]
            } else {
                modos_izq.expect("vecino izquierdo disponible")[by]
            };
            let mb = if by > 0 { rejilla[by - 1][bx] } else { MODO_DC };
            ma.min(mb)
        };
        let modo = modos[idx];
        match &mut destino {
            DestinoModos::Cavlc(w) => cavlc_intra_pred_mode(w, modo, mpm),
            DestinoModos::Cabac(c) => cabac_intra_pred_mode(c, modo, mpm),
        }
        rejilla[by][bx] = modo;
    }
}

// ============================================================================
// D1 — Croma como luma: nC por plano, CABAC cat 5..13 y coded_block_flag 8×8
// ============================================================================

/// Coeficientes de `MB 0\blk5` de D1a: `Cb` (`tc = 3`, `nA = 3`) y `Cr` (`tc = 8`, `nA = 8`).
const D1A_CB_B5: [i32; 16] = [0, 1, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// Véase [`D1A_CB_B5`].
const D1A_CR_B5: [i32; 16] = [1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0];

/// **D1a**: `2×1` MBs 8/8b, `sep = 0`, `QPY = 26`, `I_4x4`:
/// - MB 0 (`cbp = 2`, cuadrante 1 `blk4..7`): `blk5, 7, 13, 15` usan modo Hor (`128`), `blk5`
///   codifica `Y: tc=0`, `Cb: tc=3`, `Cr: tc=8` (aislando los tres planos y sin fuga a `blk7`).
/// - MB 1 (`cbp = 1`, `blk0` `c00 = +1` en Y, Cb, Cr): en CAVLC `blk0` cae en **3 columnas
///   distintas** de tabla 9-5 (`nC = 0, 3, 8`); en CABAC ejercita `cat 2, 8, 12` con vecinos
///   `(false, true)` en Y y `(true, true)` en Cb/Cr.
pub fn flujo_d1a_residuo_i4x4_nc_y_cat_8_12(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    let perfil = match entropia {
        Entropia::Cavlc => PERFIL_CAVLC_444_INTRA,
        Entropia::Cabac => PERFIL_HIGH_444,
    };
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let mut modos_mb0 = [MODO_DC; 16];
    for b in [5usize, 7, 13, 15] {
        modos_mb0[b] = MODO_HOR;
    }
    let modos_mb1 = [MODO_DC; 16];
    let cero = [0i32; 16];
    let mut uno = [0i32; 16];
    uno[0] = 1;

    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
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
            // MB 0: I_4x4, cbp = 2 (cuadrante 1: blk4, blk5, blk6, blk7).
            w.write_ue(MB_I_NXN);
            escribir_modos_i4x4(DestinoModos::Cavlc(&mut w), &modos_mb0, None, false);
            escribir_cbp_intra_sin_croma(&mut w, 2);
            w.write_se(0);
            for (b5, tc5) in [(&cero, 0i32), (&D1A_CB_B5, 3), (&D1A_CR_B5, 8)] {
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk4 (izq=blk1=0)
                cavlc::encode_residual_block(&mut w, b5, 16, 0); // blk5 (izq=blk4=0)
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk6 (izq=blk3=0, sup=blk4=0)
                cavlc::encode_residual_block(&mut w, &cero, 16, (tc5 + 1) >> 1);
                // blk7 (izq=0, sup=tc5)
            }
            // MB 1: I_4x4, cbp = 1 (cuadrante 0: blk0..3). Vecino izq de blk0 es MB0\blk5!
            w.write_ue(MB_I_NXN);
            escribir_modos_i4x4(
                DestinoModos::Cavlc(&mut w),
                &modos_mb1,
                Some([MODO_HOR; 4]),
                false,
            );
            escribir_cbp_intra_sin_croma(&mut w, 1);
            w.write_se(0);
            for nc_izq in [0i32, 3, 8] {
                cavlc::encode_residual_block(&mut w, &uno, 16, nc_izq); // blk0: nC = 0, 3, 8
                cavlc::encode_residual_block(&mut w, &cero, 16, 1); // blk1: izq=blk0(1)
                cavlc::encode_residual_block(&mut w, &cero, 16, 1); // blk2: izq=MB0\blk7(0), sup=blk0(1) -> (0+1+1)>>1 = 1
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk3: izq=0, sup=0
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP, MODELO_I);
            // MB 0: I_4x4, cbp = 2.
            cabac_mb_type_i_nxn(&mut c, 0);
            escribir_modos_i4x4(DestinoModos::Cabac(&mut c), &modos_mb0, None, false);
            cabac_cbp_sin_croma(&mut c, None, None, 2);
            cabac_mb_qp_delta(&mut c, 0, false);
            for (pl, b5) in [&cero, &D1A_CB_B5, &D1A_CR_B5].into_iter().enumerate() {
                let cfg = CTX_4X4[pl];
                // blk4: izq=blk1(0), sup=None(Intra->true).
                cabac_bloque_4x4(&mut c, &cero, cfg, false, true);
                // blk5: izq=blk4(0), sup=None(Intra->true).
                let cbf5 = cabac_bloque_4x4(&mut c, b5, cfg, false, true);
                // blk6: izq=blk3(0), sup=blk4(0).
                cabac_bloque_4x4(&mut c, &cero, cfg, false, false);
                // blk7: izq=blk6(0), sup=blk5(cbf5).
                cabac_bloque_4x4(&mut c, &cero, cfg, false, cbf5);
            }
            c.terminacion_0();
            // MB 1: I_4x4 (vecino MB0 es I_NxN -> inc = 0), cbp = 1 (left = Some(2)).
            cabac_mb_type_i_nxn(&mut c, 0);
            escribir_modos_i4x4(
                DestinoModos::Cabac(&mut c),
                &modos_mb1,
                Some([MODO_HOR; 4]),
                false,
            );
            cabac_cbp_sin_croma(&mut c, None, Some(2), 1);
            cabac_mb_qp_delta(&mut c, 0, false);
            for (pl, na0) in [false, true, true].iter().enumerate() {
                let cfg = CTX_4X4[pl];
                // blk0: izq=MB0\blk5(na0), sup=None(Intra->true).
                cabac_bloque_4x4(&mut c, &uno, cfg, *na0, true);
                // blk1: izq=blk0(true), sup=None(true).
                cabac_bloque_4x4(&mut c, &cero, cfg, true, true);
                // blk2: izq=MB0\blk7(false), sup=blk0(true).
                cabac_bloque_4x4(&mut c, &cero, cfg, false, true);
                // blk3: izq=blk2(false), sup=blk1(false).
                cabac_bloque_4x4(&mut c, &cero, cfg, false, false);
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// **D1b** (CABAC): `3×1` MBs 8/8b, `sep = 0`, `t8x8 = 1`, `QPY = 36` (`QPC = 34`):
/// - MB 0 (`I_4x4`, `t8x8 = 0`, `cbp = 2`): `blk5` y `blk7` (modo Hor `128`) tienen `c00 = 1` en
///   `Y` y `Cr` (`bits = 1`), y `0` en `Cb` (`bits = 0`), con `bits_8x8 = 0` en los 3 planos.
/// - MB 1 (`I_8x8`, `t8x8 = 1`, `cbp = 3`):
///   - `blk0`: vecino izq MB 0 tiene `t8x8 == 0` -> `condTermFlagA = 0` (cláusula 9.3.3.1.1.9
///     ); borde superior Intra -> `condTermFlagB = 1` -> `ctxIdx = 1014,
///     1018, 1022`. `Y` (`cbf=1, c00=2`), `Cb` (`cbf=0`), `Cr` (`cbf=1, c00=2`).
///   - `blk1`: vecino izq `blk0` (mismo MB `t8x8 = 1`) -> `na = true` en Y/Cr (`ctx 1015/1023`),
///     `false` en Cb (`ctx 1018`). `Y` (`cbf=1, c00=2`), `Cb` (`cbf=0`), `Cr` (`cbf=1, c00=2`).
/// - MB 2 (`I_4x4`, `t8x8 = 0`, `inc_t8 = 1`, `cbp = 1`): `blk0` hereda el `cbf` de `MB 1\blk1`
///   (`8×8 -> 4×4`, `na = true` en Y/Cr, `false` en Cb) y codifica `c00 = 1` en los 3 planos.
pub fn flujo_d1b_cabac_cbf_8x8_y_aislamiento_bits() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
            max_refs: 0,
            ancho_mbs: 3,
            alto_mbs: 1,
            recorte: None,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia: Entropia::Cabac,
            transform_8x8: true,
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let mut modos_mb0 = [MODO_DC; 16];
    for b in [5usize, 7, 13, 15] {
        modos_mb0[b] = MODO_HOR;
    }
    let modos_dc = [MODO_DC; 16];
    let cero4 = [0i32; 16];
    let mut uno4 = [0i32; 16];
    uno4[0] = 1;
    let cero8 = [0i32; 64];
    let mut dos8 = [0i32; 64];
    dos8[0] = 2;

    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia: Entropia::Cabac,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 10, // QPY = 36, QPC = 34
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let mut r = cabecera_corte_cabac(cab);
    let mut c = Codificador444::nuevo(PIC_INIT_QP + 10, MODELO_I);

    // MB 0: I_4x4 (t8x8 = 0), cbp = 2 (cuadrante 1: blk4..7).
    cabac_mb_type_i_nxn(&mut c, 0);
    cabac_transform_size_8x8(&mut c, 0, false);
    escribir_modos_i4x4(DestinoModos::Cabac(&mut c), &modos_mb0, None, false);
    cabac_cbp_sin_croma(&mut c, None, None, 2);
    cabac_mb_qp_delta(&mut c, 0, false);
    for (pl, codifica) in [true, false, true].iter().enumerate() {
        let cfg = CTX_4X4[pl];
        let b = if *codifica { &uno4 } else { &cero4 };
        cabac_bloque_4x4(&mut c, &cero4, cfg, false, true); // blk4
        let c5 = cabac_bloque_4x4(&mut c, b, cfg, false, true); // blk5
        cabac_bloque_4x4(&mut c, &cero4, cfg, false, false); // blk6
        cabac_bloque_4x4(&mut c, b, cfg, false, c5); // blk7
    }
    c.terminacion_0();

    // MB 1: I_8x8 (t8x8 = 1, izq MB0 t8x8=0 -> inc=0), cbp = 3 (blk0 y blk1).
    // MPM según cláusula 8.3.2.1 ec. 8-72: blk0/blk1 tienen B ausente -> MPM=2;
    // blk2 tiene A = MB0\blk13 (MODO_HOR = 1) y B = blk0 (2) -> MPM = min(1, 2) = 1; blk3 -> 2.
    cabac_mb_type_i_nxn(&mut c, 0);
    cabac_transform_size_8x8(&mut c, 0, true);
    for mpm in [MODO_DC, MODO_DC, MODO_HOR, MODO_DC] {
        cabac_intra_pred_mode(&mut c, MODO_DC, mpm);
    }
    cabac_cbp_sin_croma(&mut c, None, Some(2), 3);
    cabac_mb_qp_delta(&mut c, 0, false);
    for (pl, codifica) in [true, false, true].iter().enumerate() {
        let cfg = CTX_8X8[pl];
        let b = if *codifica { &dos8 } else { &cero8 };
        // blk0: izq MB0 t8x8=0 -> condTermFlagA = false; sup ausente Intra -> condTermFlagB = true.
        let cbf0 = cabac_bloque_8x8(&mut c, b, cfg, Some((false, true)));
        // blk1: izq blk0 (mismo MB t8x8=1 -> cbf0); sup ausente Intra -> true.
        cabac_bloque_8x8(&mut c, b, cfg, Some((cbf0, true)));
    }
    c.terminacion_0();

    // MB 2: I_4x4 (t8x8 = 0; izq MB1 tiene t8x8 = 1 -> inc = 1!), cbp = 1 (blk0..3).
    cabac_mb_type_i_nxn(&mut c, 0);
    cabac_transform_size_8x8(&mut c, 1, false);
    escribir_modos_i4x4(
        DestinoModos::Cabac(&mut c),
        &modos_dc,
        Some([MODO_DC; 4]),
        false,
    );
    cabac_cbp_sin_croma(&mut c, None, Some(3), 1);
    cabac_mb_qp_delta(&mut c, 0, false);
    for (pl, na_desde_8x8) in [true, false, true].iter().enumerate() {
        let cfg = CTX_4X4[pl];
        // blk0 hereda el coded_block_flag de MB1\blk1 (8x8 -> 4x4).
        cabac_bloque_4x4(&mut c, &uno4, cfg, *na_desde_8x8, true);
        cabac_bloque_4x4(&mut c, &cero4, cfg, true, true);
        // blk2: izq MB1\blk1 (y=4..7 sigue dentro de blk1 8x8 -> mismo na_desde_8x8!).
        cabac_bloque_4x4(&mut c, &cero4, cfg, *na_desde_8x8, true);
        cabac_bloque_4x4(&mut c, &cero4, cfg, false, false);
    }
    r.extend(c.terminar());
    anadir_nal(&mut f, NAL_IDR, &r);
    f
}

/// **D1e** (CABAC, añadida para matar una mutación de la revisión): `2×1` MBs 8/8b, `sep = 0`,
/// `t8x8 = 1`, `QPY = 36` (`QPC = 34`):
/// - MB 0: `I_PCM` uniforme `Y = 100`, `Cb = 110`, `Cr = 120`.
/// - MB 1 (`I_8x8`, `t8x8 = 1`, `cbp = 1`, modos DC): `blk0` lleva `c00 = 2` en los 3 planos. Su
///   vecino izquierdo es el `I_PCM`, que cuenta como bloque 8×8 codificado: `condTermFlagA = 1`
///   (cláusula 9.3.3.1.1.9). Borde superior Intra ausente: `condTermFlagB = 1`.
///   Si el decodificador tratara el `I_PCM` como un vecino sin 8×8 (`condTermFlagA = 0`), leería
///   el `coded_block_flag` con otro contexto y la salida cambiaría.
pub fn flujo_d1e_cabac_cbf_8x8_vecino_ipcm() -> Vec<u8> {
    let mb0 = MuestrasPcm444::uniforme(100, 110, 120);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            entropia: Entropia::Cabac,
            transform_8x8: true,
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia: Entropia::Cabac,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 10, // QPY = 36, QPC = 34
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let mut dos8 = [0i32; 64];
    dos8[0] = 2;
    let mut r = cabecera_corte_cabac(cab);
    let mut c = Codificador444::nuevo(PIC_INIT_QP + 10, MODELO_I);

    // MB 0: I_PCM (bin 0 de mb_type = 1 y terminación = 1), muestras alineadas y motor reiniciado.
    c.decision(ctx::MB_TYPE_I, 1);
    r.extend(c.terminar());
    r.extend(empaquetar_pcm_444_bytes(8, 8, &mb0.y, &mb0.u, &mb0.v));
    c.reiniciar_motor();
    c.terminacion_0();

    // MB 1: I_8x8. mb_type: izq I_PCM (no es I_NxN) -> inc 1; transform_size_8x8_flag: izq sin
    // t8x8 -> inc 0. MPM = DC en los 4 bloques (el I_PCM aporta DC, cláusula 8.3.2.1).
    cabac_mb_type_i_nxn(&mut c, 1);
    cabac_transform_size_8x8(&mut c, 0, true);
    for _ in 0..4 {
        cabac_intra_pred_mode(&mut c, MODO_DC, MODO_DC);
    }
    // CBP: el I_PCM vecino da condTermFlagA = 0, como un cbp con los 4 bits (cláusula 9.3.3.1.1.4).
    cabac_cbp_sin_croma(&mut c, None, Some(0xF), 1);
    // mb_qp_delta: el MB anterior es I_PCM -> inc 0.
    cabac_mb_qp_delta(&mut c, 0, false);
    for cfg in CTX_8X8 {
        // blk0: izq I_PCM -> condTermFlagA = 1; sup ausente Intra -> condTermFlagB = 1.
        cabac_bloque_8x8(&mut c, &dos8, cfg, Some((true, true)));
    }
    r.extend(c.terminar());
    anadir_nal(&mut f, NAL_IDR, &r);
    f
}

/// **D1c** (CABAC, `sep = 1`): `1×1` MB 8/8b, `t8x8 = 1`, `QPY = 36`, 3 cortes IDR (`cpid = 0,
/// 1, 2`), `I_8x8`, `cbp = 1`, `blk0 c00 = 2`, **SIN `coded_block_flag`** (cláusula 7.3.5.3.3
/// , `ChromaArrayType = 0`).
pub fn flujo_d1c_sep1_sin_cbf_8x8_cabac() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: true,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            entropia: Entropia::Cabac,
            transform_8x8: true,
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let mut dos8 = [0i32; 64];
    dos8[0] = 2;
    for cpid in 0..3u32 {
        anadir_nal(
            &mut f,
            NAL_IDR,
            &construir_corte_unico_i8x8_sep1(Entropia::Cabac, cpid, 10, &dos8),
        );
    }
    f
}

/// **D1d** (CAVLC 8×8 4:4:4): `1×1` MB 8/8b, `profile_idc = 44`, `sep = 0`, `t8x8 = 1`,
/// `QPY = 36` (`QPC = 34`), `I_8x8`, `blk0` con coeficientes en las 4 sub-bandas intercaladas
/// `[2, 1, -1, 1, 0..]` (cláusula 7.3.5.3.1).
pub fn flujo_d1d_residuo_i8x8_444_cavlc() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_CAVLC_444_INTRA,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            transform_8x8: true,
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let mut zz = [0i32; 64];
    zz[0] = 2;
    zz[1] = 1;
    zz[2] = -1;
    zz[3] = 1;
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_unico_i8x8_sep0(Entropia::Cavlc, 10, &zz, &zz, &zz),
    );
    f
}

// ============================================================================
// D2 — Predicción Intra 4:4:4 en Cb/Cr con modos de luma (cláusula 8.3.4.5)
// ============================================================================

/// **D2**: `2×2` MBs 8/8b, `sep = 0`, `t8x8 = 1`, sin filtro:
/// - MB 0 (`I_PCM`): `Y = 100`, fila 15 de `Cb` y `Cr` = `[40, 200, 200, 40, ...]`.
/// - MB 1 (`I_PCM`): `Y = 100`, `Cb = 60`, `Cr = 180`.
/// - MB 2 (`I_8x8`, `cbp = 0`, los 4 bloques con modo 3 `DDL`): aplica filtro paso-bajo 1-2-1
///   (cláusula 8.3.2.2.1) sobre `Cb` y `Cr`.
/// - MB 3 (`I_16x16`, `cbp = 0`, modo 0 Vertical): copia `Cb = 60, Cr = 180` desde MB 1 (en lugar
///   de DC de `Intra_Chroma` 4:2:0/4:2:2).
pub fn flujo_d2_intra_444_i8x8_ddl_y_i16x16_vert(entropia: Entropia) -> Vec<u8> {
    const PATRON_FILA15: [u16; 16] = [
        40, 200, 200, 40, 40, 200, 200, 40, 40, 200, 200, 40, 40, 200, 200, 40,
    ];
    let mb0 =
        MuestrasPcm444::desde_fn(|_, _| 100, |x, _| PATRON_FILA15[x], |x, _| PATRON_FILA15[x]);
    let mb1 = MuestrasPcm444::uniforme(100, 60, 180);

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            transform_8x8: true,
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    // MPM de los 4 bloques 8x8 de MB 2 (vecino sup MB 0 es I_PCM -> modo 2):
    // blk0: A=ausente -> MPM=2; blk1: A=3, B=2 -> MPM=2; blk2: A=ausente -> MPM=2; blk3: A=3, B=3 -> MPM=3.
    let mpms_mb2 = [MODO_DC, MODO_DC, MODO_DC, MODO_DDL];
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for mb in [&mb0, &mb1] {
                w.write_ue(MB_I_PCM);
                escribir_muestras_pcm_444(&mut w, 8, 8, &mb.y, &mb.u, &mb.v);
            }
            // MB 2: I_8x8, cbp = 0 (sin mb_qp_delta).
            w.write_ue(MB_I_NXN);
            w.write_bit(true);
            for mpm in mpms_mb2 {
                cavlc_intra_pred_mode(&mut w, MODO_DDL, mpm);
            }
            escribir_cbp_intra_sin_croma(&mut w, 0);
            // MB 3: I_16x16_0_0_0 (Vertical, cbp_luma = 0, cbp_chroma = 0).
            w.write_ue(MB_I16_VERT_0_0);
            w.write_se(0); // mb_qp_delta
                           // DC de Y, Cb y Cr todos a cero; vecino izquierdo MB 2 (cbp = 0 -> nA = 0),
                           // vecino superior MB 1 (I_PCM -> nB = 16): nC = (0 + 16 + 1) >> 1 = 8!
            let cero = [0i32; 16];
            for _ in 0..3 {
                cavlc::encode_residual_block(&mut w, &cero, 16, 8);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP, MODELO_I);
            for (idx, mb) in [&mb0, &mb1].iter().enumerate() {
                if idx > 0 {
                    c.terminacion_0();
                }
                c.decision(ctx::MB_TYPE_I + usize::from(idx > 0), 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_444_bytes(8, 8, &mb.y, &mb.u, &mb.v));
                c.reiniciar_motor();
            }
            // MB 2 (0, 1): sup = MB 0 (I_PCM != I_NxN -> inc = 1).
            c.terminacion_0();
            cabac_mb_type_i_nxn(&mut c, 1);
            cabac_transform_size_8x8(&mut c, 0, true);
            for mpm in mpms_mb2 {
                cabac_intra_pred_mode(&mut c, MODO_DDL, mpm);
            }
            // sup = I_PCM (condTermFlagB = 0), izq = None (0) -> top = None, left = None.
            cabac_cbp_sin_croma(&mut c, None, None, 0);
            // MB 3 (1, 1): izq = MB 2 (I_8x8 == I_NxN -> 0), sup = MB 1 (I_PCM != I_NxN -> 1) -> inc = 1.
            c.terminacion_0();
            cabac_mb_type_i16_sin_croma(&mut c, 1, false, MODO_VERT);
            cabac_mb_qp_delta(&mut c, 0, false);
            // DC de Y, Cb y Cr vacíos: izq MB 2 no es I_16x16 -> na = false; sup MB 1 es I_PCM -> nb = true!
            let cero = [0i32; 16];
            for cfg in CTX_16DC {
                cabac_bloque_4x4(&mut c, &cero, cfg, false, true);
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// D3 — Listas de escalado 6..11 (Tabla 7-2 paso-de-2) e iYCbCr = colour_plane_id
// ============================================================================

/// **D3a**: SPS Regla A paso-de-2 (`i = 6: 32`, `i = 7: 48`, `8..11` ausentes -> `8->6=32`,
/// `10->8=32`), `QPY = 36` (`QPC = 34`), `I_8x8 blk0 c00 = 2`.
pub fn flujo_d3a_escalado_8x8_sps_regla_a_paso2(entropia: Entropia) -> Vec<u8> {
    let mut listas = [None; 12];
    listas[6] = Some(32);
    listas[7] = Some(48);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Presente(listas),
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let mut dos8 = [0i32; 64];
    dos8[0] = 2;
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_unico_i8x8_sep0(entropia, 10, &dos8, &dos8, &dos8),
    );
    f
}

/// **D3b**: PPS Regla B paso-de-2 (SPS todas las 8×8 a `16`; PPS `6: 16, 7: 48, 8: 24, 9: 64`,
/// `10..11` ausentes -> `10->8=24` frente a `10->9=64` o SPS `16`).
pub fn flujo_d3b_escalado_8x8_pps_regla_b_paso2(entropia: Entropia) -> Vec<u8> {
    let mut sps_l = [None; 12];
    for slot in &mut sps_l[6..12] {
        *slot = Some(16);
    }
    let mut pps_l = [None; 12];
    pps_l[6] = Some(16);
    pps_l[7] = Some(48);
    pps_l[8] = Some(24);
    pps_l[9] = Some(64);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Presente(sps_l),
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
            escalado: ListasEscalado12::Presente(pps_l),
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let mut dos8 = [0i32; 64];
    dos8[0] = 2;
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_corte_unico_i8x8_sep0(entropia, 10, &dos8, &dos8, &dos8),
    );
    f
}

/// **D3c**: `separate_colour_plane_flag = 1`, SPS `i = 6: 16`, `i = 8: 32`, `i = 10: 48` ->
/// `iYCbCr = colour_plane_id` (cláusula 8.5.9) produce `138`, `148`, `158`.
pub fn flujo_d3c_escalado_8x8_sep1_por_cpid(entropia: Entropia) -> Vec<u8> {
    let mut listas = [None; 12];
    listas[6] = Some(16);
    listas[8] = Some(32);
    listas[10] = Some(48);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: true,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Presente(listas),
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let mut dos8 = [0i32; 64];
    dos8[0] = 2;
    for cpid in 0..3u32 {
        anadir_nal(
            &mut f,
            NAL_IDR,
            &construir_corte_unico_i8x8_sep1(entropia, cpid, 10, &dos8),
        );
    }
    f
}

// ============================================================================
// D4 — MC de croma con filtro luma 6-tomas (cláusula 8.4.2.2) y ponderada P/B 10 bits
// ============================================================================

/// **D4a**: `2×1` MBs 8/8b, `sep = 0`, sin filtro, IDR `I_PCM` + P `P_L0_16x16` (`cbp = 0`):
/// - MB 0 (`mv = (2, 0)` medio píxel horizontal): `Cb` tiene escalón vertical `40 | 200` en `x = 4`.
/// - MB 1 (`mv = (0, 2)` medio píxel vertical; `mvp = (2, 0)` -> `mvd = (-2, 2)`): `Cr` tiene
///   escalón horizontal `40 | 200` en `y = 4`.
/// - El filtro 6-tomas (cláusula 8.4.2.2.1) genera sub/sobre-impulso `[40, 45, 20, 120, 220, 195, 200]`.
pub fn flujo_d4a_mc_croma_6_tomas(entropia: Entropia) -> Vec<u8> {
    let mb0 = MuestrasPcm444::desde_fn(|_, _| 128, |x, _| if x < 4 { 40 } else { 200 }, |_, _| 128);
    let mb1 = MuestrasPcm444::desde_fn(|_, _| 128, |_, _| 200, |_, y| if y < 4 { 40 } else { 200 });

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm_444(entropia, 8, 8, &[mb0, mb1], SIN_FILTRO),
    );

    let cab_p = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::P,
        entropia,
        colour_plane_id: None,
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
            // MB 0: P_L0_16x16, mvd = (2, 0), cbp = 0.
            w.write_ue(0); // mb_skip_run = 0
            w.write_ue(MB_P_L0_16X16);
            w.write_se(2);
            w.write_se(0);
            escribir_cbp_inter_sin_croma(&mut w, 0);
            // MB 1: P_L0_16x16, mvp = (2, 0) -> mvd = (-2, 2) => mv = (0, 2), cbp = 0.
            w.write_ue(0);
            w.write_ue(MB_P_L0_16X16);
            w.write_se(-2);
            w.write_se(2);
            escribir_cbp_inter_sin_croma(&mut w, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_p);
            let mut c = Codificador444::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            // MB 0: no skip, P_L0_16x16, mvd = (2, 0), cbp = 0.
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 2);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_sin_croma(&mut c, None, None, 0);
            c.terminacion_0();
            // MB 1: izq MB 0 no skip -> SKIP_P + 1; mvd_x izq |2| < 3 -> inc 0; mvd_y izq 0 -> inc 0.
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, -2);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 2);
            cabac_cbp_sin_croma(&mut c, None, Some(0), 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_p);
    f
}

/// **D4b**: `2×1` MBs 10/10b, `sep = 0`, predicción ponderada explícita P y B (`denom_y = 2`,
/// `denom_c = 3`, `o0_raw + o1_raw` impar en B para verificar desplazamiento `<< (BitDepthC - 8)`
/// antes de promediar, cláusula 8.4.2.3.2 ec. 8-276).
pub fn flujo_d4b_ponderada_explicita_p_y_b_10b(entropia: Entropia) -> Vec<u8> {
    let idr0 = MuestrasPcm444::uniforme(200, 300, 400);
    let idr1 = MuestrasPcm444::uniforme(200, 301, 401);
    let p_mb1 = MuestrasPcm444::uniforme(600, 700, 800);

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 10,
            bits_croma: 10,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
            max_refs: 2,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: true,
            bipred_idc: 1,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm_444(entropia, 10, 10, &[idr0, idr1], SIN_FILTRO),
    );

    // Fotograma 1 (P, POC = 4, ref): MB 0 P_L0_16x16 ponderado, MB 1 I_PCM (ref L1 para B).
    let cab_p = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::P,
        entropia,
        colour_plane_id: None,
        frame_num: 1,
        poc_lsb: 4,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: Some(TablaPesos {
            denom_y: 2,
            denom_c: 3,
            l0: PesosLista {
                y: (5, 3),
                cb: (9, 5),
                cr: (6, -3),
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
            escribir_cbp_inter_sin_croma(&mut w, 0);
            w.write_ue(0);
            w.write_ue(MB_P_I_PCM);
            escribir_muestras_pcm_444(&mut w, 10, 10, &p_mb1.y, &p_mb1.u, &p_mb1.v);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_p);
            let mut c = Codificador444::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_sin_croma(&mut c, None, None, 0);
            c.terminacion_0();
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_ipcm_prefijo(&mut c);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_444_bytes(
                10, 10, &p_mb1.y, &p_mb1.u, &p_mb1.v,
            ));
            c.reiniciar_motor();
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_p);

    // Fotograma 2 (B no-ref, POC = 2): L0 = IDR (POC 0), L1 = P (POC 4).
    // MB 0 B_Skip (directo), MB 1 B_Bi_16x16 con mvL0 = mvL1 = (0, 0), cbp = 0.
    let cab_b = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::BNoRef,
        entropia,
        colour_plane_id: None,
        frame_num: 2,
        poc_lsb: 2,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: Some(TablaPesos {
            denom_y: 2,
            denom_c: 3,
            l0: PesosLista {
                y: (3, 2),
                cb: (5, 3),
                cr: (7, -2),
            },
            l1: Some(PesosLista {
                y: (5, -1),
                cb: (11, 2),
                cr: (9, 5),
            }),
        }),
    };
    let rbsp_b = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab_b);
            w.write_ue(1); // mb_skip_run = 1 (MB 0 B_Skip)
            w.write_ue(MB_B_BI_16X16);
            w.write_se(0);
            w.write_se(0);
            w.write_se(0);
            w.write_se(0);
            escribir_cbp_inter_sin_croma(&mut w, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_b);
            let mut c = Codificador444::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            c.decision(ctx::SKIP_B, 1); // MB 0 B_Skip
            c.terminacion_0();
            c.decision(ctx::SKIP_B, 0); // MB 1 (izq B_Skip -> inc = 0)
            cabac_mb_type_b_bi_16x16(&mut c, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_sin_croma(&mut c, None, Some(0), 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_NO_REF, &rbsp_b);
    f
}

// ============================================================================
// D5 — Deblocking 4:4:4 (chromaStyleFilteringFlag = 0 y salto 4, 12 con t8 = 1)
// ============================================================================

/// **D5a**: `2×1` MBs 8/8b, `sep = 0`, `QPY = 34` (`QPC = 32`), filtro activo:
/// - MB 0 `I_16x16` DC `cbp = 0` (`128`), MB 1 `I_16x16` DC con `Cb/Cr lv0 = 5` (`r = +8 -> 136`).
/// - Frontera `x = 16` (`bS = 4`): con `chromaStyleFilteringFlag = 0` (ec. 8-450) aplica filtro
///   fuerte 5-tomas en `Cb`/`Cr` (`[128, 129, 130, 131, 133, 134, 135, 136]`).
pub fn flujo_d5a_desbloqueo_bs4_fuerte_5_tomas(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let cero = [0i32; 16];
    let mut dc5 = [0i32; 16];
    dc5[0] = 5;
    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 8, // QPY = 34, QPC = 32
        deblock_idc: FILTRO_ACTIVO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            // MB 0: I_16x16 DC, cbp = 0.
            w.write_ue(MB_I16_DC_0_0);
            w.write_se(0);
            for _ in 0..3 {
                cavlc::encode_residual_block(&mut w, &cero, 16, 0);
            }
            // MB 1: I_16x16 DC, cbp = 0 (nA = 0 porque MB 0 no tiene AC).
            w.write_ue(MB_I16_DC_0_0);
            w.write_se(0);
            cavlc::encode_residual_block(&mut w, &cero, 16, 0);
            cavlc::encode_residual_block(&mut w, &dc5, 16, 0);
            cavlc::encode_residual_block(&mut w, &dc5, 16, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP + 8, MODELO_I);
            cabac_mb_type_i16_sin_croma(&mut c, 0, false, MODO_DC);
            cabac_mb_qp_delta(&mut c, 0, false);
            for cfg in CTX_16DC {
                cabac_bloque_4x4(&mut c, &cero, cfg, true, true);
            }
            c.terminacion_0();
            // MB 1: izq MB 0 es I_16x16 (inc = 1) con DC cbf = false; sup ausente Intra -> nb = true.
            cabac_mb_type_i16_sin_croma(&mut c, 1, false, MODO_DC);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_4x4(&mut c, &cero, CTX_16DC[0], false, true);
            cabac_bloque_4x4(&mut c, &dc5, CTX_16DC[1], false, true);
            cabac_bloque_4x4(&mut c, &dc5, CTX_16DC[2], false, true);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// **D5b**: `1×1` MB 8/8b, `sep = 0`, `t8x8 = 1`, `QPY = 34` (`QPC = 32`), filtro activo, IDR + P:
/// - IDR (`I_PCM`): `Y = 124` (compensa el residual `+4` de los 4 bloques 8×8 de luma -> `Y = 128`
///   uniforme antes del filtro), `Cb` franjas verticales `[140×4, 128×4, 116×4, 128×4]`, `Cr`
///   franjas horizontales idénticas.
/// - P (`P_L0_16x16`, `mv = (0, 0)`, `cbp = 15`, `t8x8 = 1`): los 4 bloques 8×8 de **luma** llevan
///   `c00 = 1` (`r = +4` -> `bS = 2` en todas las aristas internas cláusula 8.7.2.1); `Cb` y `Cr` vacíos.
/// - Con `t8x8 = 1`, cláusula 8.7 omite `x = 4, 12` e `y = 4, 12` en `Cb`/`Cr`
///   y filtra únicamente `x = 8` (en `Cb`) e `y = 8` (en `Cr`) con `p1/q1` (`chromaStyle = 0`).
pub fn flujo_d5b_desbloqueo_t8_salta_4_y_12_y_bs2_p1q1(entropia: Entropia) -> Vec<u8> {
    let franja = |k: usize| -> u16 {
        if k < 4 {
            140
        } else if k < 8 {
            128
        } else if k < 12 {
            116
        } else {
            128
        }
    };
    let mb_idr = MuestrasPcm444::desde_fn(|_, _| 124, |x, _| franja(x), |_, y| franja(y));

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &construir_idr_ipcm_444(entropia, 8, 8, &[mb_idr], SIN_FILTRO),
    );

    let mut uno8 = [0i32; 64];
    uno8[0] = 1;
    let cero8 = [0i32; 64];
    let cab_p = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::P,
        entropia,
        colour_plane_id: None,
        frame_num: 1,
        poc_lsb: 2,
        slice_qp_delta: 8, // QPY = 34, QPC = 32
        deblock_idc: FILTRO_ACTIVO,
        pesos: None,
    };
    let rbsp_p = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab_p);
            w.write_ue(0); // mb_skip_run = 0
            w.write_ue(MB_P_L0_16X16);
            w.write_se(0);
            w.write_se(0);
            escribir_cbp_inter_sin_croma(&mut w, 15);
            w.write_bit(true); // transform_size_8x8_flag = 1 (tras CBP en Inter)
            w.write_se(0); // mb_qp_delta
                           // Y: los 4 bloques 8x8 tienen c00=1 (solo sub0 tiene tc=1; sub1..3 tienen tc=0).
                           // Rejilla 4x4 de Y tras b8: sub0=(0,0) tc=1, sub1=(1,0) tc=0, sub2=(0,1) tc=0, sub3=(1,1) tc=0.
                           // b8=0: [0, 1, 1, 0]; b8=1: izq de (2,0) es (1,0)=0 -> [0, 1, 1, 0];
                           // b8=2: sup de (0,2) es (0,1)=0 -> [0, 1, 1, 0]; b8=3: izq=(1,2)=0, sup=(2,1)=0 -> [0, 1, 1, 0]!
            for _ in 0..4 {
                cavlc_bloque_8x8(&mut w, &uno8, [0, 1, 1, 0]);
            }
            // Cb y Cr: 4 bloques 8x8 vacíos cada uno (nC = 0 en todos).
            for _ in 0..8 {
                cavlc_bloque_8x8(&mut w, &cero8, [0, 0, 0, 0]);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_p);
            let mut c = Codificador444::nuevo(PIC_INIT_QP + 8, CABAC_INIT_IDC + 1);
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_sin_croma(&mut c, None, None, 15);
            cabac_transform_size_8x8(&mut c, 0, true);
            cabac_mb_qp_delta(&mut c, 0, false);
            // Inter -> vecinos externos ausentes dan condTermFlagN = false!
            // Y (cat 5): b0=(F,F)->T, b1=(T,F)->T, b2=(F,T)->T, b3=(T,T)->T.
            let y0 = cabac_bloque_8x8(&mut c, &uno8, CTX_8X8[0], Some((false, false)));
            let y1 = cabac_bloque_8x8(&mut c, &uno8, CTX_8X8[0], Some((y0, false)));
            let y2 = cabac_bloque_8x8(&mut c, &uno8, CTX_8X8[0], Some((false, y0)));
            cabac_bloque_8x8(&mut c, &uno8, CTX_8X8[0], Some((y2, y1)));
            // Cb (cat 9) y Cr (cat 13): todos vacíos (cbf = 0).
            for cfg in [CTX_8X8[1], CTX_8X8[2]] {
                for _ in 0..4 {
                    cabac_bloque_8x8(&mut c, &cero8, cfg, Some((false, false)));
                }
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_p);
    f
}

// ============================================================================
// D6 — I_PCM 4:4:4 (8b + I_16x16 AC cat 1/7/11, 10b + qPp=0, y sep=1 10b)
// ============================================================================

/// **D6a**: `2×1` MBs 8/8b, `sep = 0`, `QPY = 26`, sin filtro:
/// - MB 0 `I_PCM` (`768` B exactos: `Y = 100, Cb = 150, Cr = 200`).
/// - MB 1 `I_16x16_2_0_15` (`cbp_luma = 15`): DC `lv0 = 1` (`r = +3`) y AC `blk0` `c[0,1] = 1`
///   en los tres planos. Ejercita `768` B + reinicio CABAC + `nA = 16` en CAVLC + categorías
///   CABAC `ctxBlockCat = 1, 7, 11` (`Intra16x16ACLevel` de Y, Cb y Cr)!
pub fn flujo_d6a_ipcm_444_8b_y_vecino(entropia: Entropia) -> Vec<u8> {
    let mb0 = MuestrasPcm444::uniforme(100, 150, 200);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let mut dc1 = [0i32; 16];
    dc1[0] = 1;
    let mut ac0 = [0i32; 15];
    ac0[0] = 1; // posición zig-zag 1 -> (0, 1)
    let ac_cero = [0i32; 15];
    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    // Coordenadas 4x4 de los 16 bloques AC en orden de escaneo (para derivar vecinos nA/nB).
    const POS_AC: [(usize, usize); 16] = [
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
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_PCM);
            escribir_muestras_pcm_444(&mut w, 8, 8, &mb0.y, &mb0.u, &mb0.v);
            w.write_ue(MB_I16_DC_0_15);
            w.write_se(0);
            for _ in 0..3 {
                // DC: izq = I_PCM (nA = 16), sup = ausente -> nC = 16.
                cavlc::encode_residual_block(&mut w, &dc1, 16, 16);
                let mut nz = [[0i32; 4]; 4];
                for (idx, &(bx, by)) in POS_AC.iter().enumerate() {
                    let na = if bx == 0 { 16 } else { nz[by][bx - 1] };
                    let nc = if by == 0 {
                        na
                    } else {
                        (na + nz[by - 1][bx] + 1) >> 1
                    };
                    let blk = if idx == 0 { &ac0 } else { &ac_cero };
                    cavlc::encode_residual_block(&mut w, blk, 15, nc);
                    nz[by][bx] = i32::from(idx == 0);
                }
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP, MODELO_I);
            c.decision(ctx::MB_TYPE_I, 1);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_444_bytes(8, 8, &mb0.y, &mb0.u, &mb0.v));
            c.reiniciar_motor();
            c.terminacion_0();
            // MB 1: izq MB 0 = I_PCM (inc = 1).
            cabac_mb_type_i16_sin_croma(&mut c, 1, true, MODO_DC);
            cabac_mb_qp_delta(&mut c, 0, false);
            for (cfg_dc, cfg_ac) in CTX_16DC.iter().zip(&CTX_16AC) {
                // DC (cat 0, 6, 10): izq I_PCM -> true; sup ausente Intra -> true.
                cabac_bloque_4x4(&mut c, &dc1, *cfg_dc, true, true);
                // 16 bloques AC (cat 1, 7, 11).
                let mut cbf = [[false; 4]; 4];
                for (idx, &(bx, by)) in POS_AC.iter().enumerate() {
                    let na = if bx == 0 { true } else { cbf[by][bx - 1] };
                    let nb = if by == 0 { true } else { cbf[by - 1][bx] };
                    let blk = if idx == 0 { &ac0 } else { &ac_cero };
                    cbf[by][bx] = cabac_bloque_4x4(&mut c, blk, *cfg_ac, na, nb);
                }
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// **D6b**: `2×1` MBs 10/10b, `sep = 0`, `QPY = 34` (`QPC = 32, QP′C = 44`), filtro activo:
/// - MB 0 `I_PCM` (`960` B, muestras `500`), MB 1 `I_16x16` DC `Cb lv0 = 1` (`r = +7 -> 507`).
/// - Frontera `x = 16`: `qPp = QPC(QPY = 0) = 0`, `qPq = 32` -> `qPav = 16` -> rama débil `bS = 4`.
pub fn flujo_d6b_ipcm_444_10b_desbloqueo_qpp0(entropia: Entropia) -> Vec<u8> {
    let mb0 = MuestrasPcm444::uniforme(500, 500, 500);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 10,
            bits_croma: 10,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let cero = [0i32; 16];
    let mut dc1 = [0i32; 16];
    dc1[0] = 1;
    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 8, // QPY = 34, QPC = 32, QP'C = 44
        deblock_idc: FILTRO_ACTIVO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_PCM);
            escribir_muestras_pcm_444(&mut w, 10, 10, &mb0.y, &mb0.u, &mb0.v);
            w.write_ue(MB_I16_DC_0_0);
            w.write_se(0);
            cavlc::encode_residual_block(&mut w, &cero, 16, 16);
            cavlc::encode_residual_block(&mut w, &dc1, 16, 16);
            cavlc::encode_residual_block(&mut w, &cero, 16, 16);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP + 8, MODELO_I);
            c.decision(ctx::MB_TYPE_I, 1);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_444_bytes(10, 10, &mb0.y, &mb0.u, &mb0.v));
            c.reiniciar_motor();
            c.terminacion_0();
            cabac_mb_type_i16_sin_croma(&mut c, 1, false, MODO_DC);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_4x4(&mut c, &cero, CTX_16DC[0], true, true);
            cabac_bloque_4x4(&mut c, &dc1, CTX_16DC[1], true, true);
            cabac_bloque_4x4(&mut c, &cero, CTX_16DC[2], true, true);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// **D6c**: `1×1` MB 10/10b, `sep = 1`, 3 cortes IDR (`cpid = 0, 1, 2`), cada uno `I_PCM` de
/// `320` bytes exactos (sin `pcm_sample_chroma`): `Y = 300, Cb = 600, Cr = 900`.
pub fn flujo_d6c_ipcm_sep1_10b_320b(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: true,
            bits_luma: 10,
            bits_croma: 10,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            transform_8x8: false,
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    for (cpid, val) in [(0u32, 300u16), (1, 600), (2, 900)] {
        anadir_nal(
            &mut f,
            NAL_IDR,
            &construir_idr_ipcm_plano(entropia, 10, cpid, 0, &[[val; 256]]),
        );
    }
    f
}

// ============================================================================
// D7 — QP de Cb y Cr (cqp2 != cqp1, sin +3 en DC, ignorados en sep = 1)
// ============================================================================

/// **D7a**: `2×1` MBs 8/8b, `sep = 0`, `cqp1 = -12`, `cqp2 = +12`, `QPY = 32` (`QPC_Cb = 20`,
/// `QPC_Cr = 37`), sin filtro:
/// - MB 0 `I_16x16` DC (`lv0 = 10` en Y, Cb, Cr): verifica cláusula 8.5.10 **sin `+3`** (`144, 132, 156`).
/// - MB 1 `I_4x4` DC (`cbp = 8`, solo `blk15` `c00 = 2` en Y, Cb, Cr -> cero fuga a `blk0..14`):
///   verifica 4×4 AC con `QPY = 32, QPC_Cb = 20, QPC_Cr = 37` (`+13, +3, +22`).
pub fn flujo_d7a_qp_cb_cr_distintos_y_dc_sin_mas3(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: -12,
            cqp2: 12,
        }),
    );

    let cero = [0i32; 16];
    let mut dc10 = [0i32; 16];
    dc10[0] = 10;
    let mut dos = [0i32; 16];
    dos[0] = 2;
    let modos_dc = [MODO_DC; 16];

    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 6, // QPY = 32
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            // MB 0: I_16x16 DC cbp = 0.
            w.write_ue(MB_I16_DC_0_0);
            w.write_se(0);
            for _ in 0..3 {
                cavlc::encode_residual_block(&mut w, &dc10, 16, 0);
            }
            // MB 1: I_4x4 cbp = 8 (cuadrante 3: blk12..15). Todos los vecinos tienen nz = 0.
            w.write_ue(MB_I_NXN);
            escribir_modos_i4x4(
                DestinoModos::Cavlc(&mut w),
                &modos_dc,
                Some([MODO_DC; 4]),
                false,
            );
            escribir_cbp_intra_sin_croma(&mut w, 8);
            w.write_se(0);
            for _ in 0..3 {
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk12
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk13
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk14
                cavlc::encode_residual_block(&mut w, &dos, 16, 0); // blk15
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP + 6, MODELO_I);
            cabac_mb_type_i16_sin_croma(&mut c, 0, false, MODO_DC);
            cabac_mb_qp_delta(&mut c, 0, false);
            for cfg in CTX_16DC {
                cabac_bloque_4x4(&mut c, &dc10, cfg, true, true);
            }
            c.terminacion_0();
            // MB 1: izq MB 0 es I_16x16 (!= I_NxN -> inc = 1), cbp = 8 (left = Some(0)).
            cabac_mb_type_i_nxn(&mut c, 1);
            escribir_modos_i4x4(
                DestinoModos::Cabac(&mut c),
                &modos_dc,
                Some([MODO_DC; 4]),
                false,
            );
            cabac_cbp_sin_croma(&mut c, None, Some(0), 8);
            cabac_mb_qp_delta(&mut c, 0, false);
            for cfg in CTX_4X4 {
                cabac_bloque_4x4(&mut c, &cero, cfg, false, false); // blk12
                cabac_bloque_4x4(&mut c, &cero, cfg, false, false); // blk13
                cabac_bloque_4x4(&mut c, &cero, cfg, false, false); // blk14
                cabac_bloque_4x4(&mut c, &dos, cfg, false, false); // blk15
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// **D7b**: `1×1` MB 8/8b, `sep = 1`, `cqp1 = -12`, `cqp2 = +12`, `QPY = 32`, 3 cortes IDR
/// (`cpid = 0, 1, 2`), `I_4x4` `blk15 c00 = 2`: los tres planos ignoran `cqp1/cqp2` y usan `QPY = 32`
/// (cláusula 7.4.2.2 NOTE -> `141` en `blk15` de los tres planos).
pub fn flujo_d7b_qp_sep1_ignora_offsets_croma(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: true,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            transform_8x8: false,
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: -12,
            cqp2: 12,
        }),
    );

    let cero = [0i32; 16];
    let mut dos = [0i32; 16];
    dos[0] = 2;
    let modos_dc = [MODO_DC; 16];
    for cpid in 0..3u32 {
        let cab = ConfigCorte {
            first_mb: 0,
            imagen: TipoImagen::Idr,
            entropia,
            colour_plane_id: Some(cpid),
            frame_num: 0,
            poc_lsb: 0,
            slice_qp_delta: 6, // QPY = 32
            deblock_idc: SIN_FILTRO,
            pesos: None,
        };
        let rbsp = match entropia {
            Entropia::Cavlc => {
                let mut w = BitWriter::new();
                escribir_cabecera_corte(&mut w, cab);
                w.write_ue(MB_I_NXN);
                escribir_modos_i4x4(DestinoModos::Cavlc(&mut w), &modos_dc, None, false);
                escribir_cbp_intra_sin_croma(&mut w, 8);
                w.write_se(0);
                cavlc::encode_residual_block(&mut w, &cero, 16, 0);
                cavlc::encode_residual_block(&mut w, &cero, 16, 0);
                cavlc::encode_residual_block(&mut w, &cero, 16, 0);
                cavlc::encode_residual_block(&mut w, &dos, 16, 0);
                w.rbsp_trailing_bits();
                w.into_bytes()
            }
            Entropia::Cabac => {
                let mut r = cabecera_corte_cabac(cab);
                let mut c = Codificador444::nuevo(PIC_INIT_QP + 6, MODELO_I);
                cabac_mb_type_i_nxn(&mut c, 0);
                escribir_modos_i4x4(DestinoModos::Cabac(&mut c), &modos_dc, None, false);
                cabac_cbp_sin_croma(&mut c, None, None, 8);
                cabac_mb_qp_delta(&mut c, 0, false);
                cabac_bloque_4x4(&mut c, &cero, CTX_4X4[0], false, false);
                cabac_bloque_4x4(&mut c, &cero, CTX_4X4[0], false, false);
                cabac_bloque_4x4(&mut c, &cero, CTX_4X4[0], false, false);
                cabac_bloque_4x4(&mut c, &dos, CTX_4X4[0], false, false);
                r.extend(c.terminar());
                r
            }
        };
        anadir_nal(&mut f, NAL_IDR, &rbsp);
    }
    f
}

// ============================================================================
// D8 — separate_colour_plane_flag = 1 (intercalado, NOTE 5, crop impar) y 9/10
// ============================================================================

/// **D8a**: `2×2` MBs 8/8b, `sep = 1`, sin filtro, 2 fotogramas, **6 cortes por fotograma**
/// intercalados en orden `(cpid, first_mb)`: `(2,0), (0,0), (1,0), (2,2), (1,2), (0,2)`:
/// - Fotograma 0 (IDR `I_PCM`): 4 cuadrantes distintos en cada plano (`40..160`, `50..170`, `60..180`).
/// - Fotograma 1 (P `P_L0_16x16`, `cbp = 0`): MV distinto por plano (`Y: (0,0)`, `Cb: (+64,0)`,
///   `Cr: (0,+64)`). Comprueba ensamblado de AU sin cerrar al cambiar `cpid` e independencia de MVs.
pub fn flujo_d8a_sep1_cortes_intercalados_y_mv_por_plano(entropia: Entropia) -> Vec<u8> {
    const ORDEN: [(u32, u32); 6] = [(2, 0), (0, 0), (1, 0), (2, 2), (1, 2), (0, 2)];
    const VALORES: [[u16; 4]; 3] = [[40, 80, 120, 160], [50, 90, 130, 170], [60, 100, 140, 180]];
    const MVS: [(i32, i32); 3] = [(0, 0), (64, 0), (0, 64)];

    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: true,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    // Fotograma 0: IDR con 6 cortes intercalados.
    for &(cpid, fmb) in &ORDEN {
        let base = fmb as usize;
        let p0 = [VALORES[cpid as usize][base]; 256];
        let p1 = [VALORES[cpid as usize][base + 1]; 256];
        anadir_nal(
            &mut f,
            NAL_IDR,
            &construir_idr_ipcm_plano(entropia, 8, cpid, fmb, &[p0, p1]),
        );
    }

    // Fotograma 1: P con los mismos 6 cortes intercalados. En cada corte de 2 MBs (fila completa),
    // MB 0 del corte no tiene vecino izquierdo ni superior en el corte (mvp = (0, 0) -> mvd = mv);
    // MB 1 del corte solo tiene vecino izquierdo MB 0 (mvp = mv -> mvd = (0, 0)!).
    for &(cpid, fmb) in &ORDEN {
        let (mvx, mvy) = MVS[cpid as usize];
        let cab_p = ConfigCorte {
            first_mb: fmb,
            imagen: TipoImagen::P,
            entropia,
            colour_plane_id: Some(cpid),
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
                // Primer MB del corte: mvd = (mvx, mvy).
                w.write_ue(0);
                w.write_ue(MB_P_L0_16X16);
                w.write_se(mvx);
                w.write_se(mvy);
                escribir_cbp_inter_sin_croma(&mut w, 0);
                // Segundo MB del corte: mvp = (mvx, mvy) -> mvd = (0, 0).
                w.write_ue(0);
                w.write_ue(MB_P_L0_16X16);
                w.write_se(0);
                w.write_se(0);
                escribir_cbp_inter_sin_croma(&mut w, 0);
                w.rbsp_trailing_bits();
                w.into_bytes()
            }
            Entropia::Cabac => {
                let mut r = cabecera_corte_cabac(cab_p);
                let mut c = Codificador444::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
                c.decision(ctx::SKIP_P, 0);
                cabac_mb_type_p_l0_16x16(&mut c);
                cabac_mvd_comp(&mut c, ctx::MVD_X, 0, mvx);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, mvy);
                cabac_cbp_sin_croma(&mut c, None, None, 0);
                c.terminacion_0();
                // Segundo MB del corte: izq tiene |mvd| = 0 o 64 (> 32 -> inc = 2).
                let inc_x = if mvx.unsigned_abs() > 32 { 2 } else { 0 };
                let inc_y = if mvy.unsigned_abs() > 32 { 2 } else { 0 };
                c.decision(ctx::SKIP_P + 1, 0);
                cabac_mb_type_p_l0_16x16(&mut c);
                cabac_mvd_comp(&mut c, ctx::MVD_X, inc_x, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, inc_y, 0);
                cabac_cbp_sin_croma(&mut c, None, Some(0), 0);
                r.extend(c.terminar());
                r
            }
        };
        anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_p);
    }
    f
}

/// **D8b**: `1×1` MB, `sep = 1`, `BitDepthY = 10, BitDepthC = 8`, recorte `right = 1, bottom = 3`
/// -> dimensiones impares **`15×13`** (`CropUnitX = CropUnitY = 1`, ecs. 7-19..7-20
/// ), `QPY = 26`, 3 cortes IDR (`cpid = 0, 1, 2`) `I_16x16` DC `lv0 = 4`:
/// por cláusula 7.4.2.1.1 NOTE 5, los 3 planos usan `BitDepthY = 10` (`525`).
pub fn flujo_d8b_sep1_note5_bitdepthy_y_recorte_impar(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: true,
            bits_luma: 10,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
            max_refs: 0,
            ancho_mbs: 1,
            alto_mbs: 1,
            recorte: Some((0, 1, 0, 3)), // 15 x 13
        }),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps(ConfigPps {
            entropia,
            transform_8x8: false,
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let mut dc4 = [0i32; 16];
    dc4[0] = 4;
    for cpid in 0..3u32 {
        let cab = ConfigCorte {
            first_mb: 0,
            imagen: TipoImagen::Idr,
            entropia,
            colour_plane_id: Some(cpid),
            frame_num: 0,
            poc_lsb: 0,
            slice_qp_delta: 0, // QPY = 26, QP'Y = 38
            deblock_idc: SIN_FILTRO,
            pesos: None,
        };
        let rbsp = match entropia {
            Entropia::Cavlc => {
                let mut w = BitWriter::new();
                escribir_cabecera_corte(&mut w, cab);
                w.write_ue(MB_I16_DC_0_0);
                w.write_se(0);
                cavlc::encode_residual_block(&mut w, &dc4, 16, 0);
                w.rbsp_trailing_bits();
                w.into_bytes()
            }
            Entropia::Cabac => {
                let mut r = cabecera_corte_cabac(cab);
                let mut c = Codificador444::nuevo(PIC_INIT_QP, MODELO_I);
                cabac_mb_type_i16_sin_croma(&mut c, 0, false, MODO_DC);
                cabac_mb_qp_delta(&mut c, 0, false);
                cabac_bloque_4x4(&mut c, &dc4, CTX_16DC[0], true, true);
                r.extend(c.terminar());
                r
            }
        };
        anadir_nal(&mut f, NAL_IDR, &rbsp);
    }
    f
}

/// **D8c**: `2×1` MBs con profundidades asimétricas `BitDepthY != BitDepthC` (`9/10` o `10/9`),
/// `sep = 0`, `QPY = 26`, filtro activo: MB 0 `I_16x16` DC vacío, MB 1 `I_16x16` DC con niveles
/// `(lv_y, lv_cb, lv_cr)`. Verifica `QpBdOffsetY != QpBdOffsetC`, `Clip1C` y umbrales de
/// desbloqueo escalados con `BitDepthC` bajo `chromaStyleFilteringFlag = 0`.
pub fn flujo_d8c_asimetrico_sep0(
    entropia: Entropia,
    bits_luma: u8,
    bits_croma: u8,
    lv_mb1: [i32; 3],
) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma,
            bits_croma,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let cero = [0i32; 16];
    let mut dcs = [[0i32; 16]; 3];
    for (dc, &lv) in dcs.iter_mut().zip(&lv_mb1) {
        dc[0] = lv;
    }
    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: 0,
        deblock_idc: FILTRO_ACTIVO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I16_DC_0_0);
            w.write_se(0);
            for _ in 0..3 {
                cavlc::encode_residual_block(&mut w, &cero, 16, 0);
            }
            w.write_ue(MB_I16_DC_0_0);
            w.write_se(0);
            for dc in &dcs {
                cavlc::encode_residual_block(&mut w, dc, 16, 0);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(PIC_INIT_QP, MODELO_I);
            cabac_mb_type_i16_sin_croma(&mut c, 0, false, MODO_DC);
            cabac_mb_qp_delta(&mut c, 0, false);
            for cfg in CTX_16DC {
                cabac_bloque_4x4(&mut c, &cero, cfg, true, true);
            }
            c.terminacion_0();
            cabac_mb_type_i16_sin_croma(&mut c, 1, false, MODO_DC);
            cabac_mb_qp_delta(&mut c, 0, false);
            for (pl, dc) in dcs.iter().enumerate() {
                cabac_bloque_4x4(&mut c, dc, CTX_16DC[pl], false, true);
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// D9 — transform_bypass (QP'Y = 0), DPCM intra (cláusula 8.5.15), Inter y 10 bits
// ============================================================================

/// Matriz 4×4 no simétrica para D9a (DPCM vertical ec. 8-412 frente a horizontal ec. 8-413).
const D9A_MATRIZ_C4: [[i32; 4]; 4] = [[1, 2, -1, 0], [2, -1, 3, 1], [-1, 0, 1, 2], [3, 1, -2, -1]];

/// **D9a**: `1×1` MB 8/8b, `sep = 0`, `bypass = 1`, `QPY = 0` (`QP′Y = 0`), `cqp1 = cqp2 = +12`
/// (`QPC = 12 != 0`, pero `TransformBypassModeFlag = 1` en los 3 planos!), `I_4x4` `cbp = 12`:
/// - `blk10` (`0..3, 12..15`): modo 0 Vertical (`top = blk8 = 128`) + [`D9A_MATRIZ_C4`] -> ec. `8-412`.
/// - `blk11` y `blk14`: modo 0 Vertical (`128`), aíslan `blk10` para cero fuga.
/// - `blk15` (`12..15, 12..15`): modo 1 Horizontal (`left = blk14 = 128`) + [`D9A_MATRIZ_C4`] -> ec. `8-413`.
pub fn flujo_d9a_bypass_dpcm_i4x4_vert_hor(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: true,
            escalado: ListasEscalado12::Ausente,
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
            transform_8x8: false,
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 12,
            cqp2: 12,
        }),
    );

    let mut modos = [MODO_DC; 16];
    modos[10] = MODO_VERT;
    modos[11] = MODO_VERT;
    modos[14] = MODO_VERT;
    modos[15] = MODO_HOR;
    let zz_c4 = a_zigzag_4x4(&D9A_MATRIZ_C4);
    let tc_c4 = zz_c4.iter().filter(|&&v| v != 0).count() as i32;
    let cero = [0i32; 16];
    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: -PIC_INIT_QP, // QPY = 0 -> QP'Y = 0
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_NXN);
            escribir_modos_i4x4(DestinoModos::Cavlc(&mut w), &modos, None, false);
            escribir_cbp_intra_sin_croma(&mut w, 12); // cuadrantes 2 (blk8..11) y 3 (blk12..15)
            w.write_se(0);
            for _ in 0..3 {
                // Cuadrante 2: blk8 (0,2), blk9 (1,2), blk10 (0,3) = zz_c4, blk11 (1,3).
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk8
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk9
                cavlc::encode_residual_block(&mut w, &zz_c4, 16, 0); // blk10 (izq=ausente, sup=0)
                cavlc::encode_residual_block(&mut w, &cero, 16, (tc_c4 + 1) >> 1); // blk11 (izq=tc_c4, sup=0)
                                                                                   // Cuadrante 3: blk12 (2,2), blk13 (3,2), blk14 (2,3), blk15 (3,3) = zz_c4.
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk12 (izq=blk9=0, sup=blk6=0)
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk13
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk14 (izq=blk11=0, sup=blk12=0)
                cavlc::encode_residual_block(&mut w, &zz_c4, 16, 0); // blk15 (izq=blk14=0, sup=blk13=0)
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(0, MODELO_I);
            cabac_mb_type_i_nxn(&mut c, 0);
            escribir_modos_i4x4(DestinoModos::Cabac(&mut c), &modos, None, false);
            cabac_cbp_sin_croma(&mut c, None, None, 12);
            cabac_mb_qp_delta(&mut c, 0, false);
            for cfg in CTX_4X4 {
                // Cuadrante 2: blk8 (izq=ausente Intra->T, sup=blk2=F), blk9 (F,F), blk10 (T,F)->T, blk11 (T,F)->F.
                cabac_bloque_4x4(&mut c, &cero, cfg, true, false); // blk8
                cabac_bloque_4x4(&mut c, &cero, cfg, false, false); // blk9
                let c10 = cabac_bloque_4x4(&mut c, &zz_c4, cfg, true, false); // blk10
                cabac_bloque_4x4(&mut c, &cero, cfg, c10, false); // blk11
                                                                  // Cuadrante 3: blk12..15 todos tienen izq=F, sup=F.
                cabac_bloque_4x4(&mut c, &cero, cfg, false, false); // blk12
                cabac_bloque_4x4(&mut c, &cero, cfg, false, false); // blk13
                cabac_bloque_4x4(&mut c, &cero, cfg, false, false); // blk14
                cabac_bloque_4x4(&mut c, &zz_c4, cfg, false, false); // blk15
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// Matriz 8×8 dispersa para D9b (fila 7 y col 7 nulas -> `blk3` queda en `128` sin fuga).
pub fn matriz_d9b_c8() -> [[i32; 8]; 8] {
    let mut m = [[0i32; 8]; 8];
    m[0][0] = 2;
    m[1][0] = -1;
    m[4][0] = 3;
    m[0][3] = 1;
    m[2][3] = 2;
    m
}

/// **D9b**: `1×1` MB 8/8b, `sep = 0`, `bypass = 1`, `t8x8 = 1`, `QPY = 0`, `cqp1 = cqp2 = +12`:
/// - `I_8x8` (`cbp = 6`: `blk1` modo 1 Hor ec. `8-413`, `blk2` modo 0 Ver ec. `8-412`, `blk0` y
///   `blk3` modo 2 DC en `128`).
pub fn flujo_d9b_bypass_dpcm_i8x8_vert_hor(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: true,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 12,
            cqp2: 12,
        }),
    );

    let zz8 = a_zigzag_8x8(&matriz_d9b_c8());
    let mut tc = [0i32; 4];
    for (i4, t) in tc.iter_mut().enumerate() {
        *t = (0..16).filter(|&k| zz8[4 * k + i4] != 0).count() as i32;
    }
    // MPM de los 4 bloques 8x8 en 1x1 MB:
    // blk0: A=None, B=None -> MPM=2 (modo=2); blk1: B=None -> MPM=2 (modo=1);
    // blk2: A=None -> MPM=2 (modo=0); blk3: A=blk2(0), B=blk1(1) -> MPM=min(0,1)=0 (modo=2).
    let modos_mpms = [
        (MODO_DC, MODO_DC),
        (MODO_HOR, MODO_DC),
        (MODO_VERT, MODO_DC),
        (MODO_DC, MODO_VERT),
    ];
    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: -PIC_INIT_QP,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            w.write_ue(MB_I_NXN);
            w.write_bit(true);
            for (modo, mpm) in modos_mpms {
                cavlc_intra_pred_mode(&mut w, modo, mpm);
            }
            escribir_cbp_intra_sin_croma(&mut w, 6); // blk1 y blk2
            w.write_se(0);
            for _ in 0..3 {
                // blk1 (b8=1, top ausente, izq=blk0=0):
                // sub0=(2,0): izq=0; sub1=(3,0): izq=tc[0]; sub2=(2,1): izq=0, sup=tc[0] -> (tc[0]+1)>>1;
                // sub3=(3,1): izq=tc[2], sup=tc[1] -> (tc[2]+tc[1]+1)>>1.
                let ncs_b1 = [0, tc[0], (tc[0] + 1) >> 1, (tc[2] + tc[1] + 1) >> 1];
                cavlc_bloque_8x8(&mut w, &zz8, ncs_b1);
                // blk2 (b8=2, izq ausente, sup=blk0=0):
                // sub0=(0,2): sup=0; sub1=(1,2): izq=tc[0], sup=0 -> (tc[0]+1)>>1;
                // sub2=(0,3): sup=tc[0]; sub3=(1,3): izq=tc[2], sup=tc[1] -> (tc[2]+tc[1]+1)>>1.
                let ncs_b2 = [0, (tc[0] + 1) >> 1, tc[0], (tc[2] + tc[1] + 1) >> 1];
                cavlc_bloque_8x8(&mut w, &zz8, ncs_b2);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(0, MODELO_I);
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 0, true);
            for (modo, mpm) in modos_mpms {
                cabac_intra_pred_mode(&mut c, modo, mpm);
            }
            cabac_cbp_sin_croma(&mut c, None, None, 6);
            cabac_mb_qp_delta(&mut c, 0, false);
            for cfg in CTX_8X8 {
                // blk1: izq=blk0(0), sup=ausente Intra(T); blk2: izq=ausente Intra(T), sup=blk0(0).
                cabac_bloque_8x8(&mut c, &zz8, cfg, Some((false, true)));
                cabac_bloque_8x8(&mut c, &zz8, cfg, Some((true, false)));
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// **D9c**: `2×1` MBs 8/8b, `sep = 0`, `bypass = 1`, `QPY = 0`, `cqp1 = cqp2 = +12`, 2 fotogramas:
/// - Fotograma 0 (IDR): MB 0 `I_PCM = 100`; MB 1 `I_16x16` modo 1 Horizontal (`DC[0,0] = 3`,
///   `DC[0,1] = 2`, sin AC) -> DPCM 16×16 ensamblado ec. `8-413` (`[103×4, 105×12]` en fila 0).
/// - Fotograma 1 (P): MB 0 `P_Skip`; MB 1 `P_L0_16x16` (`mv = (0,0)`, `QPY = 0`, `cbp = 1`), `blk0`
///   con `c[0,0] = 7, c[1,0] = -2` -> **SIN DPCM** (cláusula 8.5.12): solo cambian `(16, 0)` y `(16, 1)`.
pub fn flujo_d9c_bypass_dpcm_i16x16_e_inter(entropia: Entropia) -> Vec<u8> {
    let mb0 = MuestrasPcm444::uniforme(100, 100, 100);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: true,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 12,
            cqp2: 12,
        }),
    );

    // DC 16x16: DC[0,0] = 3 (zz 0), DC[0,1] = 2 (zz 1).
    let mut dc = [0i32; 16];
    dc[0] = 3;
    dc[1] = 2;
    let cab_i = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: -PIC_INIT_QP,
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp_i = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab_i);
            w.write_ue(MB_I_PCM);
            escribir_muestras_pcm_444(&mut w, 8, 8, &mb0.y, &mb0.u, &mb0.v);
            w.write_ue(MB_I16_HOR_0_0);
            w.write_se(0);
            for _ in 0..3 {
                cavlc::encode_residual_block(&mut w, &dc, 16, 16); // izq I_PCM -> nA = 16
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_i);
            let mut c = Codificador444::nuevo(0, MODELO_I);
            c.decision(ctx::MB_TYPE_I, 1);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_444_bytes(8, 8, &mb0.y, &mb0.u, &mb0.v));
            c.reiniciar_motor();
            c.terminacion_0();
            cabac_mb_type_i16_sin_croma(&mut c, 1, false, MODO_HOR);
            cabac_mb_qp_delta(&mut c, 0, false);
            for cfg in CTX_16DC {
                cabac_bloque_4x4(&mut c, &dc, cfg, true, true);
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp_i);

    // Fotograma 1 (P): MB 0 P_Skip; MB 1 P_L0_16x16 mv=(0,0), cbp=1, blk0 c[0,0]=7, c[1,0]=-2 (zz[2]).
    let mut blk_inter = [0i32; 16];
    blk_inter[0] = 7;
    blk_inter[2] = -2;
    let cero = [0i32; 16];
    let cab_p = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::P,
        entropia,
        colour_plane_id: None,
        frame_num: 1,
        poc_lsb: 2,
        slice_qp_delta: -PIC_INIT_QP,
        deblock_idc: SIN_FILTRO,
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
            escribir_cbp_inter_sin_croma(&mut w, 1);
            w.write_se(0);
            for _ in 0..3 {
                cavlc::encode_residual_block(&mut w, &blk_inter, 16, 0); // blk0 (tc = 2)
                cavlc::encode_residual_block(&mut w, &cero, 16, 2); // blk1 (izq=blk0=2)
                cavlc::encode_residual_block(&mut w, &cero, 16, 1); // blk2 (izq=0, sup=2 -> (0+2+1)>>1 = 1)
                cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk3
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab_p);
            let mut c = Codificador444::nuevo(0, CABAC_INIT_IDC + 1);
            c.decision(ctx::SKIP_P, 1);
            c.terminacion_0();
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_sin_croma(&mut c, None, Some(0), 1);
            cabac_mb_qp_delta(&mut c, 0, false);
            for cfg in CTX_4X4 {
                cabac_bloque_4x4(&mut c, &blk_inter, cfg, false, false); // blk0
                cabac_bloque_4x4(&mut c, &cero, cfg, true, false); // blk1
                cabac_bloque_4x4(&mut c, &cero, cfg, false, true); // blk2
                cabac_bloque_4x4(&mut c, &cero, cfg, false, false); // blk3
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp_p);
    f
}

/// **D9d**: `2×2` MBs 10/10b (`QpBdOffsetY = 12`), `sep = 0`, `bypass = 1`, `SliceQPY = 0`:
/// - MB 0 y MB 1: `I_PCM = 512`.
/// - MB 2 (`mb_qp_delta = 0 -> QPY = 0, QP′Y = 12 != 0`): `I_4x4`, `cbp = 8`, `blk15` modo 0
///   Vertical con `c[0,0] = 8` -> decodificación **normal** (`r = +5` en los 16 píxeles -> `517`).
/// - MB 3 (`mb_qp_delta = -12 -> QPY = -12, QP′Y = 0`): `I_4x4`, `cbp = 8`, `blk15` modo 0
///   Vertical con `c[0,0] = 8, c[1,0] = -3` -> **bypass + DPCM Vertical** (`col 0 = [520, 517, 517, 517]`).
pub fn flujo_d9d_bypass_10b_qp_prima_vs_qpy(entropia: Entropia) -> Vec<u8> {
    let mb_pcm = MuestrasPcm444::uniforme(512, 512, 512);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 10,
            bits_croma: 10,
            bypass: true,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );

    let mut modos = [MODO_DC; 16];
    modos[15] = MODO_VERT;
    let cero = [0i32; 16];
    let mut b_norm = [0i32; 16];
    b_norm[0] = 8;
    let mut b_byp = [0i32; 16];
    b_byp[0] = 8;
    b_byp[2] = -3; // (1, 0) en zig-zag 4x4

    let cab = ConfigCorte {
        first_mb: 0,
        imagen: TipoImagen::Idr,
        entropia,
        colour_plane_id: None,
        frame_num: 0,
        poc_lsb: 0,
        slice_qp_delta: -PIC_INIT_QP, // SliceQPY = 0 -> QP'Y = 12
        deblock_idc: SIN_FILTRO,
        pesos: None,
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for _ in 0..2 {
                w.write_ue(MB_I_PCM);
                escribir_muestras_pcm_444(&mut w, 10, 10, &mb_pcm.y, &mb_pcm.u, &mb_pcm.v);
            }
            let modos_izq_mb3 = Some([MODO_DC, MODO_DC, MODO_DC, MODO_VERT]);
            for (es_mb3, qp_d, blk15) in [(false, 0i32, &b_norm), (true, -12, &b_byp)] {
                w.write_ue(MB_I_NXN);
                escribir_modos_i4x4(
                    DestinoModos::Cavlc(&mut w),
                    &modos,
                    if es_mb3 { modos_izq_mb3 } else { None },
                    true,
                );
                escribir_cbp_intra_sin_croma(&mut w, 8);
                w.write_se(qp_d);
                for _ in 0..3 {
                    cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk12
                    cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk13
                    cavlc::encode_residual_block(&mut w, &cero, 16, 0); // blk14
                    cavlc::encode_residual_block(&mut w, blk15, 16, 0); // blk15
                }
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador444::nuevo(0, MODELO_I);
            for idx in 0..2 {
                if idx > 0 {
                    c.terminacion_0();
                }
                c.decision(ctx::MB_TYPE_I + usize::from(idx > 0), 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_444_bytes(
                    10, 10, &mb_pcm.y, &mb_pcm.u, &mb_pcm.v,
                ));
                c.reiniciar_motor();
            }
            // MB 2 (0,1): sup = I_PCM -> inc_mb = 1, cbp top = None (I_PCM -> 0), qp_delta = 0.
            // MB 3 (1,1): izq = MB 2 (I_4x4 -> 0), sup = I_PCM (1) -> inc_mb = 1; cbp left = Some(8), qp_delta = -12.
            let modos_izq_mb3 = Some([MODO_DC, MODO_DC, MODO_DC, MODO_VERT]);
            for (es_mb3, qp_d, blk15) in [(false, 0i32, &b_norm), (true, -12, &b_byp)] {
                c.terminacion_0();
                cabac_mb_type_i_nxn(&mut c, 1);
                escribir_modos_i4x4(
                    DestinoModos::Cabac(&mut c),
                    &modos,
                    if es_mb3 { modos_izq_mb3 } else { None },
                    true,
                );
                let left_cbp = if es_mb3 { Some(8) } else { None };
                cabac_cbp_sin_croma(&mut c, None, left_cbp, 8);
                cabac_mb_qp_delta(&mut c, qp_d, false);
                for cfg in CTX_4X4 {
                    cabac_bloque_4x4(&mut c, &cero, cfg, false, false);
                    cabac_bloque_4x4(&mut c, &cero, cfg, false, false);
                    cabac_bloque_4x4(&mut c, &cero, cfg, false, false);
                    cabac_bloque_4x4(&mut c, blk15, cfg, false, false);
                }
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// R1 — Robustez: I_PCM 4:4:4 truncado (< 768 bytes)
// ============================================================================

/// **R1**: flujo 4:4:4 `I_PCM` de 8/8 bits truncado a la mitad del tercer plano (< `768` B).
pub fn flujo_r1_ipcm_444_truncado(entropia: Entropia) -> Vec<u8> {
    let mb0 = MuestrasPcm444::uniforme(100, 150, 200);
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: false,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            transform_8x8: false,
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    let mut rbsp = construir_idr_ipcm_444(entropia, 8, 8, &[mb0], SIN_FILTRO);
    rbsp.truncate(rbsp.len().saturating_sub(128));
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// R2 — Robustez: sep = 1 con orden decreciente dentro de un mismo plano
// ============================================================================

/// **R2**: `2×2` MBs 8/8b, `profile_idc = 244` (High 4:4:4 Predictive, ASO prohibido por cláusula A.2.7
/// ), `sep = 1`, 6 cortes IDR `I_PCM` cubriendo los 3 planos, pero en
/// `colour_plane_id = 1` el corte `first_mb_in_slice = 2` precede al de `first_mb_in_slice = 0`
/// (viola cláusula 6.3 `3080-3082`, cláusula 7.4.1.2.5 `5733-5738` y cláusula 7.4.3 `6770-6772`).
pub fn flujo_r2_sep1_orden_decreciente_mismo_plano(entropia: Entropia) -> Vec<u8> {
    const ORDEN: [(u32, u32); 6] = [(0, 0), (1, 2), (2, 0), (0, 2), (1, 0), (2, 2)];
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps(ConfigSps {
            perfil: PERFIL_HIGH_444,
            sep: true,
            bits_luma: 8,
            bits_croma: 8,
            bypass: false,
            escalado: ListasEscalado12::Ausente,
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
            escalado: ListasEscalado12::Ausente,
            ponderada_p: false,
            bipred_idc: 0,
            cqp1: 0,
            cqp2: 0,
        }),
    );
    for &(cpid, fmb) in &ORDEN {
        let p0 = [100u16; 256];
        let p1 = [120u16; 256];
        anadir_nal(
            &mut f,
            NAL_IDR,
            &construir_idr_ipcm_plano(entropia, 8, cpid, fmb, &[p0, p1]),
        );
    }
    f
}
