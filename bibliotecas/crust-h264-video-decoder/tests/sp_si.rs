//! Barreras de los cortes SP y SI (UIT-T H.264 08/2024, cláusula 8.6), con la salida calculada a mano
//! desde la norma. La batería H.264.1 solo trae SP primarios (`SP1_BT_A` y `sp2_bt_b`); estos
//! flujos sintéticos cubren los SP de conmutación, los macrobloques SI en CAVLC y CABAC y la
//! predicción intra restringida con vecinos SI.
//!
//! Todos usan QPY 26 y QSY 30. Salvo la barrera de cláusula 8.6.2 con coeficientes AC (al final, con su
//! modelo), usan imágenes planas, sin filtro de desbloqueo, para que cada resultado dependa de un
//! solo coeficiente DC por bloque:
//! - SI sin vecinos (predicción DC 128): `cp00` = 16 · 128 = 2048. Con QSY 30 (8-432),
//!   `cs00` = (2048 · 13107 + 2^19) >> 20 = 26, y 8.5.12 con qP = QSY (8-331) da
//!   d00 = 26 · 160 << 1 = 8320 y (8320 + 32) >> 6 = 130. Los bloques siguientes predicen 130 y
//!   vuelven a dar 130. Con QPY saldría 127.
//! - Croma SI (predicción 128, QSC 29 por la tabla 8-15): `dcp00` = 4 · 2048 = 8192 y
//!   (8192 · 7282 + 2^19) >> 20 = 57 (8-439). f vale 57 en las cuatro posiciones (8-430) y,
//!   escalado como en 8-431, c00 = (57 · 288 << 4) >> 5 = 8208, que da (8208 + 32) >> 6 = 128.
//!   Copiado sin escalar, como dice 8-441, daría 1 (véase la interpretación en los defectos conocidos).
//! - SP sobre una referencia plana de 100 con nivel DC 2 en cada bloque 4×4: `cp00` = 1600.
//!   Primario (8-416 y 8-420): 1600 + ((2 · 208 · 16) << 4 >> 10) = 1704, cuantizado con QSY 30
//!   da 21 y 105 en la salida. Conmutación (8-432 y 8-433): 1600 cuantizado da 20, más el nivel
//!   2 son 22 y 110 en la salida. La croma, sin niveles, vale 128 en los dos.

#[path = "comun/cabac.rs"]
mod cabac;
#[path = "comun/intra4x4.rs"]
mod intra4x4;

use cabac::{Codificador, MODELO_I};
use crust_h264_common::cavlc::{encode_residual_block, write_cbp_inter, write_cbp_intra};
use crust_h264_common::BitWriter;
use crust_h264_video_decoder::{DecodeError, Decoder};
use intra4x4::{diagonal_abajo_izquierda, sin_arriba_derecha};

/// Cabecera NAL de un SPS, un PPS y un corte IDR, con `nal_ref_idc` 3 (tabla 7-1).
const NAL_SPS: u8 = 0x67;
/// Cabecera NAL de un PPS.
const NAL_PPS: u8 = 0x68;
/// Cabecera NAL de un corte IDR.
const NAL_IDR: u8 = 0x65;
/// Cabecera NAL de un corte no IDR de referencia.
const NAL_CORTE: u8 = 0x61;
/// `profile_idc` del perfil Extended (cláusula A.2.3).
const PERFIL_EXTENDED: u32 = 88;
/// `level_idc` 3.0.
const NIVEL_30: u32 = 30;
/// `pic_order_cnt_type` 2 (cláusula 8.2.1.3).
const POC_TIPO_2: u32 = 2;
/// `slice_type` 9: todos los cortes de la imagen son SI (tabla 7-6).
const CORTE_SI: u32 = 9;
/// `slice_type` 8: todos los cortes de la imagen son SP.
const CORTE_SP: u32 = 8;
/// `slice_type` 7: todos los cortes de la imagen son I.
const CORTE_I: u32 = 7;
/// `slice_type` 3: un corte SP en una imagen que puede tener cortes de otro tipo.
const CORTE_SP_SUELTO: u32 = 3;
/// `slice_type` 0: un corte P en una imagen que puede tener cortes de otro tipo.
const CORTE_P_SUELTO: u32 = 0;
/// `disable_deblocking_filter_idc` 1: sin filtro (cláusula 7.4.3).
const SIN_FILTRO: u32 = 1;
/// `slice_qs_delta`: QSY = 26 + 4 = 30 (7-33), distinto de QPY = 26.
const DELTA_QS: i32 = 4;
/// `SliceQPY` de todos los cortes (26 + `pic_init_qp_minus26` 0).
const QP_CORTE: i32 = 26;
/// `mb_type` SI en un corte SI (tabla 7-12).
const MB_SI: u32 = 0;
/// `mb_type` `I_NxN` en un corte SI: el SI ocupa el 0 (tablas 7-12 y 7-11).
const MB_I4X4_EN_SI: u32 = 1;
/// `mb_type` `I_PCM` en un corte I (tabla 7-11).
const MB_I_PCM: u32 = 25;
/// `mb_type` `I_PCM` en un corte SI: el SI ocupa el 0 y los de I van detrás (tabla 7-12).
const MB_I_PCM_EN_SI: u32 = MB_I_PCM + 1;
/// `mb_type` `P_L0_16x16` (tabla 7-13).
const MB_P_16X16: u32 = 0;
/// `coded_block_pattern` con los cuatro 8×8 de luma y sin croma.
const CBP_LUMA: u32 = 15;
/// Nivel DC de cada bloque 4×4 del macrobloque SP, en zigzag.
const NIVELES_SP: [i32; 16] = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// Muestra de luma de la referencia `I_PCM` de los SP.
const LUMA_REFERENCIA: u8 = 100;
/// Croma de la referencia y salida de croma de todos los casos.
const CROMA_PLANA: u8 = 128;
/// Muestras de luma y de croma de un `I_PCM` 4:2:0.
const MUESTRAS_LUMA: usize = 256;
/// Muestras de croma de un `I_PCM` 4:2:0.
const MUESTRAS_CROMA: usize = 128;
/// Salida de un SI plano (ver la documentación del módulo).
const LUMA_SI: u8 = 130;
/// Salida del SP primario.
const LUMA_SP_PRIMARIO: u8 = 105;
/// Salida del SP de conmutación.
const LUMA_SP_CONMUTACION: u8 = 110;
/// Predicción sin vecinos disponibles (cláusula 8.3.1.2.3).
const SIN_VECINOS: u8 = 128;
/// Posición (x, y) de cada bloque 4×4 de luma en el orden de cláusula 6.4.3.
const BLOQUE_XY: [(usize, usize); 16] = [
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
/// `ctxIdx` del prefijo de `mb_type` SI (tabla 9-34; ctxIdxInc 0 sin vecinos).
const CTX_PREFIJO_SI: usize = 0;
/// `ctxIdx` de `prev_intra4x4_pred_mode_flag` (tabla 9-34).
const CTX_PREV_INTRA4X4: usize = 68;
/// `ctxIdx` de `intra_chroma_pred_mode` con ctxIdxInc 0.
const CTX_CROMA_INTRA: usize = 64;
/// `ctxIdx` base del prefijo (luma) de `coded_block_pattern`.
const CTX_CBP_LUMA: usize = 73;
/// `ctxIdx` del primer bin del sufijo (croma) de `coded_block_pattern` con ctxIdxInc 0.
const CTX_CBP_CROMA: usize = 77;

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

fn cerrar(mut w: BitWriter) -> Vec<u8> {
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// SPS Extended de `ancho` × 1 macrobloques.
fn sps(ancho: u32) -> Vec<u8> {
    sps_de(ancho, 1)
}

/// SPS Extended de `ancho` × `alto` macrobloques, solo de cuadros.
fn sps_de(ancho: u32, alto: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(PERFIL_EXTENDED, 8);
    w.write_bits(0, 8);
    w.write_bits(NIVEL_30, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(POC_TIPO_2);
    w.write_ue(1); // max_num_ref_frames
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(ancho - 1);
    w.write_ue(alto - 1); // pic_height_in_map_units_minus1
    w.write_bit(true); // frame_mbs_only_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    cerrar(w)
}

fn pps(cabac: bool, cip: bool) -> Vec<u8> {
    pps_con_qs(cabac, cip, 0)
}

/// Como [`pps`], con `pic_init_qs_minus26` = `qs_menos_26`.
fn pps_con_qs(cabac: bool, cip: bool, qs_menos_26: i32) -> Vec<u8> {
    pps_completo(cabac, cip, qs_menos_26, false)
}

/// Como [`pps_con_qs`]; con `transform_8x8`, añade la extensión de cláusula 7.3.2.2 con
/// `transform_8x8_mode_flag` 1, sin matrices y `second_chroma_qp_index_offset` 0.
fn pps_completo(cabac: bool, cip: bool, qs_menos_26: i32, transform_8x8: bool) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // pic_parameter_set_id
    w.write_ue(0); // seq_parameter_set_id
    w.write_bit(cabac);
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    w.write_ue(0); // num_slice_groups_minus1
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_bit(false); // weighted_pred_flag
    w.write_bits(0, 2); // weighted_bipred_idc
    w.write_se(0); // pic_init_qp_minus26
    w.write_se(qs_menos_26); // pic_init_qs_minus26
    w.write_se(0); // chroma_qp_index_offset
    w.write_bit(true); // deblocking_filter_control_present_flag
    w.write_bit(cip); // constrained_intra_pred_flag
    w.write_bit(false); // redundant_pic_cnt_present_flag
    if transform_8x8 {
        w.write_bit(true); // transform_8x8_mode_flag
        w.write_bit(false); // pic_scaling_matrix_present_flag
        w.write_se(0); // second_chroma_qp_index_offset
    }
    cerrar(w)
}

/// Cabecera de un corte IDR SI (cláusula 7.3.3): sin `sp_for_switch_flag`, con `slice_qs_delta`.
fn cabecera_si(w: &mut BitWriter) {
    escribir_cabecera_si(w, None);
}

/// La de [`cabecera_si`] en una imagen MBAFF: `field_pic_flag` 0 tras `frame_num`, porque el SPS
/// tiene `frame_mbs_only_flag` 0 (cláusula 7.3.3).
fn cabecera_si_mbaff(w: &mut BitWriter) {
    escribir_cabecera_si(w, Some(false));
}

/// Cabecera IDR SI con `field_pic_flag` si el SPS la pide (`Some`).
fn escribir_cabecera_si(w: &mut BitWriter, field_pic_flag: Option<bool>) {
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_SI);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(0, 4); // frame_num
    if let Some(campo) = field_pic_flag {
        w.write_bit(campo);
    }
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_se(DELTA_QS);
    w.write_ue(SIN_FILTRO);
}

/// Predicción de un macrobloque `Intra_4x4` (SI o I) con los 16 modos predichos (DC) y croma DC,
/// y `coded_block_pattern` 0, en CAVLC.
fn mb_intra4x4_sin_residuo(w: &mut BitWriter) {
    for _ in 0..16 {
        w.write_bit(true); // prev_intra4x4_pred_mode_flag
    }
    w.write_ue(0); // intra_chroma_pred_mode: DC
    write_cbp_intra(w, 0);
}

/// Macrobloque SI en CAVLC con los 16 modos DC, croma DC y nivel DC [`NIVELES_SP`] en cada
/// bloque de luma (`coded_block_pattern` 15).
fn mb_si_con_residuo(w: &mut BitWriter) {
    w.write_ue(MB_SI);
    for _ in 0..16 {
        w.write_bit(true); // prev_intra4x4_pred_mode_flag
    }
    w.write_ue(0); // intra_chroma_pred_mode: DC
    write_cbp_intra(w, CBP_LUMA);
    w.write_se(0); // mb_qp_delta
    for &(x, y) in &BLOQUE_XY {
        let nc = i32::from(x > 0 || y > 0);
        encode_residual_block(w, &NIVELES_SP, 16, nc);
    }
}

/// Salida esperada de cada bloque 4×4 de un SI plano con nivel DC 2, en el orden de cláusula 6.4.3,
/// solo con las ecuaciones de la norma: predicción DC de las 4 muestras de la izquierda y las 4
/// de arriba dentro del macrobloque (8-48 a 8-51: `(4L + 4T + 4) >> 3`, solo L, solo T o 128),
/// `cp00` = 16 · pred (8-415), cuantización con QSY 30 (8-432, `LevelScale2(0, 0, 0)` = 13107),
/// suma del nivel (8-433) y 8.5.12 con qP = QSY (`LevelScale4x4(0, 0, 0)` = 160, desplazamiento
/// 1): `(c · 320 + 32) >> 6`.
fn luma_si_con_residuo() -> [[i32; 4]; 4] {
    luma_si_por_bloques(None, NIVELES_SP[0])
}

/// Salida de cada bloque 4×4 (`[fila][columna]`) de un SI con los 16 modos DC y nivel DC `nivel`
/// en cada bloque, con las ecuaciones de [`luma_si_con_residuo`]. `izquierda` es el valor plano
/// de cada fila de bloques de la columna de la izquierda, si está disponible (cláusula 8.3.1.2); arriba
/// no hay nada.
fn luma_si_por_bloques(izquierda: Option<[i32; 4]>, nivel: i32) -> [[i32; 4]; 4] {
    let mut v = [[0i32; 4]; 4];
    for &(x, y) in &BLOQUE_XY {
        let l = if x > 0 {
            Some(v[y][x - 1])
        } else {
            izquierda.map(|c| c[y])
        };
        let t = if y > 0 { Some(v[y - 1][x]) } else { None };
        let pred = match (l, t) {
            (Some(l), Some(t)) => (4 * l + 4 * t + 4) >> 3,
            (Some(l), None) => l,
            (None, Some(t)) => t,
            (None, None) => i32::from(SIN_VECINOS),
        };
        let cs = (16 * pred * 13107 + (1 << 19)) >> 20;
        let c = cs + nivel;
        v[y][x] = ((c * 320 + 32) >> 6).clamp(0, 255);
    }
    v
}

/// Imagen IDR SI de `macrobloques` (en CAVLC: `MB_SI` o `MB_I4X4_EN_SI`), todos sin residuo.
fn flujo_si_cavlc(macrobloques: &[u32], cip: bool) -> Vec<u8> {
    let ancho = u32::try_from(macrobloques.len()).expect("ancho");
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(ancho));
    anadir_nal(&mut f, NAL_PPS, &pps(false, cip));
    let mut w = BitWriter::new();
    cabecera_si(&mut w);
    for &mb in macrobloques {
        w.write_ue(mb);
        mb_intra4x4_sin_residuo(&mut w);
    }
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));
    f
}

/// La misma imagen SI de un macrobloque SI en CABAC (cláusula 9.3).
fn flujo_si_cabac() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(1));
    anadir_nal(&mut f, NAL_PPS, &pps(true, false));
    let mut w = BitWriter::new();
    cabecera_si(&mut w);
    while !w.is_byte_aligned() {
        w.write_bit(true); // cabac_alignment_one_bit
    }
    let mut rbsp = w.into_bytes();
    let mut c = Codificador::nuevo(QP_CORTE, MODELO_I);
    c.decision(CTX_PREFIJO_SI, 0); // mb_type: prefijo 0 = SI (cláusula 9.3.2.5)
    for _ in 0..16 {
        c.decision(CTX_PREV_INTRA4X4, 1);
    }
    c.decision(CTX_CROMA_INTRA, 0); // intra_chroma_pred_mode 0
                                    // coded_block_pattern 0: ctxIdxInc de cada bin de luma = condA + 2 · condB, con cond 1 si el
                                    // 8×8 vecino del mismo macrobloque no tiene residuo y 0 si no está (cláusula 9.3.3.1.1.4).
    for inc in [0, 1, 2, 3] {
        c.decision(CTX_CBP_LUMA + inc, 0);
    }
    c.decision(CTX_CBP_CROMA, 0);
    rbsp.extend(c.terminar()); // end_of_slice_flag 1
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// Imagen IDR `I_PCM` (luma [`LUMA_REFERENCIA`]) seguida de una imagen SP con un
/// `P_L0_16x16` de vector cero y nivel DC 2 en cada bloque de luma.
fn flujo_sp(conmutacion: bool) -> Vec<u8> {
    flujo_sp_con_qs(conmutacion, 0)
}

/// Como [`flujo_sp`], con `pic_init_qs_minus26` = `qs_pps` en el PPS y `slice_qs_delta` =
/// [`DELTA_QS`] − `qs_pps` en el corte: la misma QSY = 26 + `qs_pps` + (4 − `qs_pps`) = 30 (7-33).
fn flujo_sp_con_qs(conmutacion: bool, qs_pps: i32) -> Vec<u8> {
    flujo_sp_con(
        conmutacion,
        &pps_con_qs(false, false, qs_pps),
        DELTA_QS - qs_pps,
    )
}

/// Como [`flujo_sp`], con el PPS `pps` y `slice_qs_delta` en el corte SP.
fn flujo_sp_con(conmutacion: bool, pps: &[u8], slice_qs_delta: i32) -> Vec<u8> {
    flujo_sp_completo(conmutacion, pps, slice_qs_delta, None)
}

/// Como [`flujo_sp_con`]; con `dc_croma`, el macrobloque SP lleva además esos `ChromaDCLevel` en
/// Cb y en Cr (`CodedBlockPatternChroma` 1).
fn flujo_sp_completo(
    conmutacion: bool,
    pps: &[u8],
    slice_qs_delta: i32,
    dc_croma: Option<&[i32; 4]>,
) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(1));
    anadir_nal(&mut f, NAL_PPS, pps);
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_I);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(0, 4); // frame_num
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    w.write_ue(MB_I_PCM);
    w.align_zero();
    w.write_aligned_bytes(&[LUMA_REFERENCIA; MUESTRAS_LUMA]);
    w.write_aligned_bytes(&[CROMA_PLANA; MUESTRAS_CROMA]);
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));

    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_SP);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(1, 4); // frame_num
    w.write_bit(false); // num_ref_idx_active_override_flag
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    w.write_se(0); // slice_qp_delta
    w.write_bit(conmutacion); // sp_for_switch_flag
    w.write_se(slice_qs_delta);
    w.write_ue(SIN_FILTRO);
    w.write_ue(0); // mb_skip_run
    w.write_ue(MB_P_16X16);
    w.write_se(0); // mvd_l0 x
    w.write_se(0); // mvd_l0 y
    write_cbp_inter(
        &mut w,
        if dc_croma.is_some() {
            CBP_LUMA_Y_DC_CROMA
        } else {
            CBP_LUMA
        },
    );
    w.write_se(0); // mb_qp_delta
                   // Cada bloque tiene un coeficiente: nC es 0 sin vecinos y 1 con uno o dos (cláusula 9.2.1).
    for &(x, y) in &BLOQUE_XY {
        let nc = i32::from(x > 0 || y > 0);
        encode_residual_block(&mut w, &NIVELES_SP, 16, nc);
    }
    if let Some(dc) = dc_croma {
        for _ in 0..2 {
            encode_residual_block(&mut w, dc, 4, NC_DC_CROMA_420);
        }
    }
    anadir_nal(&mut f, NAL_CORTE, &cerrar(w));
    f
}

/// Luma y croma (Cb seguido de Cr) de cada imagen decodificada.
fn imagenes(f: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
    Decoder::new()
        .decode_stream(f)
        .expect("decodificar")
        .into_iter()
        .map(|i| {
            let i = i.into_bits8().expect("8 bits");
            (i.y, [i.u, i.v].concat())
        })
        .collect()
}

/// Exige que la luma de las columnas `x0..x1` de una imagen de `ancho` muestras valga `luma`.
fn exigir_region(img: &(Vec<u8>, Vec<u8>), ancho: usize, (x0, x1): (usize, usize), luma: u8) {
    for (i, &m) in img.0.iter().enumerate() {
        if (x0..x1).contains(&(i % ancho)) {
            assert_eq!(m, luma, "luma en ({}, {})", i % ancho, i / ancho);
        }
    }
}

#[test]
fn si_plano_en_cavlc_cuantiza_la_prediccion_con_qsy() {
    let img = imagenes(&flujo_si_cavlc(&[MB_SI], false));
    assert_eq!(img.len(), 1);
    exigir_region(&img[0], 16, (0, 16), LUMA_SI);
    assert!(img[0].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

#[test]
fn si_con_residuo_suma_los_niveles_a_la_prediccion_cuantizada() {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(1));
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    let mut w = BitWriter::new();
    cabecera_si(&mut w);
    mb_si_con_residuo(&mut w);
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));
    let img = imagenes(&f);
    let esperado = luma_si_con_residuo();
    // Con el proceso del SP primario (8-416), el nivel se escalaría con QPY antes de cuantizar
    // y saldría otra imagen.
    assert_ne!(esperado[0][0], i32::from(LUMA_SI));
    for (i, &m) in img[0].0.iter().enumerate() {
        let (x, y) = (i % 16, i / 16);
        assert_eq!(i32::from(m), esperado[y / 4][x / 4], "luma en ({x}, {y})");
    }
}

#[test]
fn si_plano_en_cabac_igual_que_en_cavlc() {
    let img = imagenes(&flujo_si_cabac());
    assert_eq!(img, imagenes(&flujo_si_cavlc(&[MB_SI], false)));
}

/// Repartos de QSY 30 entre `pic_init_qs_minus26` y `slice_qs_delta` (7-33): +2 y +2, y −3 y +7.
const QS_EN_PPS: [i32; 2] = [2, -3];

#[test]
fn qsy_suma_el_pic_init_qs_del_pps_y_el_delta_del_corte() {
    // 7-33: QSY = 26 + pic_init_qs_minus26 + slice_qs_delta. Con 2 + 2 y con
    // −3 + 7, QSY es 30, como en `sp_primario_suma_los_niveles_antes_de_cuantizar`, y la salida es
    // la de la cabecera de este archivo: cp00 = 16 · 100 = 1600; 8-416 (con QPY 26) da
    // 1600 + ((2 · 208 · 16) << 4 >> 10) = 1704; 8-420 lo cuantiza con QSY 30
    // (LevelScale2(0, 0, 0) = 13107): (1704 · 13107 + 2^19) >> 20 = 21; y 8.5.12 con qP = QSY
    // (LevelScale4x4(0, 0, 0) = 160, << 1) da (21 · 320 + 32) >> 6 = 105.
    // Si se restara pic_init_qs_minus26, QSY sería 26 o 36 y la luma, otra.
    for qs in QS_EN_PPS {
        let img = imagenes(&flujo_sp_con_qs(false, qs));
        assert_eq!(img.len(), 2, "pic_init_qs_minus26 {qs}");
        exigir_region(&img[1], 16, (0, 16), LUMA_SP_PRIMARIO);
        assert_eq!(img, imagenes(&flujo_sp(false)), "pic_init_qs_minus26 {qs}");
    }
}

/// `coded_block_pattern` sin luma y con DC de croma (`CodedBlockPatternChroma` 1, 7-36).
const CBP_SOLO_DC_CROMA: u32 = 16;
/// `ChromaDCLevel` de Cb y de Cr del SI con DC de croma: nivel 3 en el coeficiente 0.
const DC_CROMA_SI: [i32; 4] = [3, 0, 0, 0];
/// `nC` del DC de croma 4:2:0 (cláusula 9.2.1).
const NC_DC_CROMA_420: i32 = -1;
/// Salida de croma del SI con [`DC_CROMA_SI`], calculada con QSC (ver la prueba).
const CROMA_SI_CON_DC: u8 = 135;
/// La misma salida si la croma se cuantizara con QPC 26 en vez de con QSC.
const CROMA_SI_CON_QPC: u8 = 133;

#[test]
fn la_croma_de_un_si_con_dc_se_cuantiza_con_qsc() {
    // cláusula 8.6.2.2 con predicción DC 128 y QSC 29 (tabla 8-15 con qPI = QSY 30;
    // LevelScale2(5, 0, 0) = 7282, LevelScale4x4(5, 0, 0) = 16 · 18 = 288):
    // - dcp00 = 4 · 2048 = 8192 y los demás 0 (8-427);
    // - 8-439: dcs00 = (8192 · 7282 + 2^19) >> 20 = 57, los demás 0;
    // - 8-440: dcr00 = 57 + 3 = 60, los demás 0 + 0 = 0;
    // - 8-441 (8-430): f vale 60 en las cuatro posiciones;
    // - escalado de 8-431 (interpretación de 8-441, ver la documentación del módulo):
    //   c00 = (60 · 288 << 4) >> 5 = 8640 en los cuatro bloques;
    // - 8.5.12 con qP = QSC y solo el DC: (8640 + 32) >> 6 = 135 en todas las muestras.
    // Con QPC 26 (LevelScale2(2, 0, 0) = 10082, LevelScale4x4(2, 0, 0) = 208):
    // (8192 · 10082 + 2^19) >> 20 = 79, 79 + 3 = 82, (82 · 208 << 4) >> 5 = 8528 y
    // (8528 + 32) >> 6 = 133. Cuentas repetidas con un modelo escrito desde la norma.
    assert_ne!(CROMA_SI_CON_DC, CROMA_SI_CON_QPC);
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(1));
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    let mut w = BitWriter::new();
    cabecera_si(&mut w);
    w.write_ue(MB_SI);
    for _ in 0..16 {
        w.write_bit(true); // prev_intra4x4_pred_mode_flag
    }
    w.write_ue(0); // intra_chroma_pred_mode: DC
    write_cbp_intra(&mut w, CBP_SOLO_DC_CROMA);
    w.write_se(0); // mb_qp_delta
    for _ in 0..2 {
        encode_residual_block(&mut w, &DC_CROMA_SI, 4, NC_DC_CROMA_420);
    }
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));
    let img = imagenes(&f);
    assert_eq!(img.len(), 1);
    exigir_region(&img[0], 16, (0, 16), LUMA_SI);
    assert!(
        img[0].1.iter().all(|&m| m == CROMA_SI_CON_DC),
        "croma {:?}",
        img[0].1.iter().collect::<std::collections::BTreeSet<_>>()
    );
}

#[test]
fn sp_primario_suma_los_niveles_antes_de_cuantizar() {
    let img = imagenes(&flujo_sp(false));
    assert_eq!(img.len(), 2);
    exigir_region(&img[1], 16, (0, 16), LUMA_SP_PRIMARIO);
    assert!(img[1].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

#[test]
fn sp_de_conmutacion_suma_los_niveles_a_la_prediccion_cuantizada() {
    let img = imagenes(&flujo_sp(true));
    assert_eq!(img.len(), 2);
    exigir_region(&img[1], 16, (0, 16), LUMA_SP_CONMUTACION);
    assert!(img[1].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

#[test]
fn con_cip_un_vecino_si_no_da_muestras_a_un_intra() {
    // Imagen de 2×1: SI y, a su derecha, un I_4x4 en DC sin residuo. Con
    // constrained_intra_pred_flag, el SI no está disponible para las muestras del I (cláusula 8.3.1.2):
    // el I predice 128. Sin él, predice de la columna del SI, 130.
    let con = imagenes(&flujo_si_cavlc(&[MB_SI, MB_I4X4_EN_SI], true));
    exigir_region(&con[0], 32, (0, 16), LUMA_SI);
    exigir_region(&con[0], 32, (16, 32), SIN_VECINOS);
    let sin = imagenes(&flujo_si_cavlc(&[MB_SI, MB_I4X4_EN_SI], false));
    exigir_region(&sin[0], 32, (16, 32), LUMA_SI);
}

#[test]
fn con_cip_un_vecino_si_da_muestras_a_otro_si() {
    // cláusula 8.3.1.2.1: con constrained_intra_pred_flag, un vecino SI solo deja
    // de estar disponible si el macrobloque en curso no es SI. Imagen de 2×1: un SI con nivel DC
    // 2 en cada bloque (sale en escalones, ver luma_si_con_residuo) y, a su derecha, un SI sin
    // residuo en DC. El de la derecha predice de la columna 15 del de la izquierda (170 en la
    // primera fila de bloques). Si no la tuviera, predeciría 128 y saldría plano, LUMA_SI.
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(2));
    anadir_nal(&mut f, NAL_PPS, &pps(false, true));
    let mut w = BitWriter::new();
    cabecera_si(&mut w);
    mb_si_con_residuo(&mut w);
    w.write_ue(MB_SI);
    mb_intra4x4_sin_residuo(&mut w);
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));
    let img = imagenes(&f);
    let izquierdo = luma_si_con_residuo();
    let derecho = luma_si_por_bloques(Some(izquierdo.map(|fila| fila[3])), 0);
    assert_ne!(derecho[0][0], i32::from(LUMA_SI));
    assert_eq!(img.len(), 1);
    for (i, &m) in img[0].0.iter().enumerate() {
        let (x, y) = (i % 32, i / 32);
        let bloques = if x < 16 { &izquierdo } else { &derecho };
        let esperado = bloques[y / 4][(x % 16) / 4];
        assert_eq!(i32::from(m), esperado, "luma en ({x}, {y})");
    }
    assert!(img[0].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

/// Muestras de luma de los dos `I_PCM` de la referencia del caso del filtro.
const LUMA_FILTRO: [u8; 2] = [100, 110];

/// Imagen IDR de 2×1 `I_PCM` con luma [`LUMA_FILTRO`] y una imagen SP (QSY 30) con dos
/// `P_L0_16x16` de vector cero y sin residuo, con el filtro de desbloqueo activo. Con `mixto`,
/// el segundo macrobloque va en un corte P de la misma imagen.
fn flujo_sp_filtrado(mixto: bool) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(2));
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_I);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(0, 4); // frame_num
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    for luma in LUMA_FILTRO {
        w.write_ue(MB_I_PCM);
        w.align_zero();
        w.write_aligned_bytes(&[luma; MUESTRAS_LUMA]);
        w.write_aligned_bytes(&[CROMA_PLANA; MUESTRAS_CROMA]);
    }
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));

    // Un corte por tipo: `CORTE_SP` cubre la imagen; si es mixta, un SP y luego un P.
    let tipos: &[(u32, u32)] = if mixto {
        &[(CORTE_SP_SUELTO, 1), (CORTE_P_SUELTO, 1)]
    } else {
        &[(CORTE_SP, 2)]
    };
    let mut primero = 0;
    for &(tipo, macrobloques) in tipos {
        let mut w = BitWriter::new();
        w.write_ue(primero); // first_mb_in_slice
        w.write_ue(tipo);
        w.write_ue(0); // pic_parameter_set_id
        w.write_bits(1, 4); // frame_num
        w.write_bit(false); // num_ref_idx_active_override_flag
        w.write_bit(false); // ref_pic_list_modification_flag_l0
        w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
        w.write_se(0); // slice_qp_delta
        if tipo != CORTE_P_SUELTO {
            w.write_bit(false); // sp_for_switch_flag
            w.write_se(DELTA_QS);
        }
        w.write_ue(0); // disable_deblocking_filter_idc: con filtro, también entre cortes
        w.write_se(0); // slice_alpha_c0_offset_div2
        w.write_se(0); // slice_beta_offset_div2
        for _ in 0..macrobloques {
            w.write_ue(0); // mb_skip_run
            w.write_ue(MB_P_16X16);
            w.write_se(0); // mvd_l0 x
            w.write_se(0); // mvd_l0 y
            write_cbp_inter(&mut w, 0);
        }
        anadir_nal(&mut f, NAL_CORTE, &cerrar(w));
        primero += macrobloques;
    }
    f
}

#[test]
fn el_filtro_trata_como_intra_los_macrobloques_de_un_corte_sp() {
    // Con QSY 30 y sin niveles, los SP reconstruyen 100 y 110 (1600 y 1760 cuantizados dan 20 y
    // 22, que vuelven a 100 y 110). El borde entre los dos macrobloques tiene bS 4 por estar en
    // un corte SP (cláusula 8.7.2.1), y qPav = QPY = 26 da α = 15 y β = 6 (tabla 8-16): se filtra. Como
    // |p0 − q0| = 10 no es menor que (α >> 2) + 2 = 5, solo cambian p0 y q0 (8-480 y 8-487):
    // (2 · 100 + 100 + 110 + 2) >> 2 = 103 y (2 · 110 + 110 + 100 + 2) >> 2 = 108. Con bS 0, el
    // de dos P sin coeficientes con el mismo vector, el borde quedaría en 100 y 110. Si el
    // segundo macrobloque está en un corte P, el borde sigue teniendo bS 4: basta que uno de los
    // dos lados esté en un corte SP.
    for mixto in [false, true] {
        exigir_borde_filtrado(&imagenes(&flujo_sp_filtrado(mixto)));
    }
}

/// Exige la imagen SP filtrada de [`el_filtro_trata_como_intra_los_macrobloques_de_un_corte_sp`].
fn exigir_borde_filtrado(img: &[(Vec<u8>, Vec<u8>)]) {
    assert_eq!(img.len(), 2);
    for (i, &m) in img[1].0.iter().enumerate() {
        let x = i % 32;
        let esperado = match x {
            0..=14 => 100,
            15 => 103,
            16 => 108,
            _ => 110,
        };
        assert_eq!(m, esperado, "luma en ({x}, {})", i / 32);
    }
    assert!(img[1].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

/// Columna de luma de la referencia en la que empieza el escalón del caso del borde interno.
const COLUMNA_ESCALON: usize = 4;

/// Imagen IDR de un `I_PCM` con luma 100 en las columnas `0..COLUMNA_ESCALON` y 110 en el
/// resto, seguida de una imagen SP con un `P_L0_16x16` de vector cero, sin residuo y con filtro.
fn flujo_sp_borde_interno() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(1));
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_I);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(0, 4); // frame_num
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    w.write_ue(MB_I_PCM);
    w.align_zero();
    let luma: Vec<u8> = (0..MUESTRAS_LUMA)
        .map(|i| LUMA_FILTRO[usize::from(i % 16 >= COLUMNA_ESCALON)])
        .collect();
    w.write_aligned_bytes(&luma);
    w.write_aligned_bytes(&[CROMA_PLANA; MUESTRAS_CROMA]);
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));

    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_SP);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(1, 4); // frame_num
    w.write_bit(false); // num_ref_idx_active_override_flag
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    w.write_se(0); // slice_qp_delta
    w.write_bit(false); // sp_for_switch_flag
    w.write_se(DELTA_QS);
    w.write_ue(0); // disable_deblocking_filter_idc: con filtro
    w.write_se(0); // slice_alpha_c0_offset_div2
    w.write_se(0); // slice_beta_offset_div2
    w.write_ue(0); // mb_skip_run
    w.write_ue(MB_P_16X16);
    w.write_se(0); // mvd_l0 x
    w.write_se(0); // mvd_l0 y
    write_cbp_inter(&mut w, 0);
    anadir_nal(&mut f, NAL_CORTE, &cerrar(w));
    f
}

#[test]
fn el_borde_interno_de_un_macrobloque_sp_tiene_bs_3() {
    // Cada bloque 4×4 de la referencia es plano: el SP sin niveles reconstruye 100 y 110 igual
    // que en el caso anterior. El borde interno de x = 4 tiene bS 3 (cláusula 8.7.2.1: macrobloque de un
    // corte SP, borde que no es de macrobloque). Con indexA 26, tC0 = 1 (tabla 8-17) y, como
    // ap = aq = 0 < β = 6, tC = 3 (8-465). Δ = Clip3(−3, 3, ((10 << 2) − 10 + 4) >> 3) = 3
    // (8-467): p0 = 103 y q0 = 107. p1 = 100 + Clip3(−1, 1, (100 + 105 − 200) >> 1) = 101 y
    // q1 = 110 + Clip3(−1, 1, (110 + 105 − 220) >> 1) = 109 (8-470 y 8-472). Los bordes se
    // filtran en orden, cada uno sobre el resultado del anterior (cláusula 8.7): en x = 8, p2 ya vale
    // 109, Δ = 0 y p1 = 110 + Clip3(−1, 1, (109 + 110 − 220) >> 1) = 109. En x = 12 todo vale
    // 110 y no cambia nada. Con bS 0, el de un P sin coeficientes y movimiento uniforme,
    // quedaría el escalón.
    let img = imagenes(&flujo_sp_borde_interno());
    assert_eq!(img.len(), 2);
    for (i, &m) in img[1].0.iter().enumerate() {
        let x = i % 16;
        let esperado = match x {
            0 | 1 => 100,
            2 => 101,
            3 => 103,
            4 => 107,
            5 | 6 => 109,
            _ => 110,
        };
        assert_eq!(m, esperado, "luma en ({x}, {})", i / 16);
    }
    assert!(img[1].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

/// SPS Extended MBAFF de `ancho` pares de macrobloques en una fila (`16·ancho × 32`):
/// `frame_mbs_only_flag` 0 y `mb_adaptive_frame_field_flag` 1 (cláusula 7.3.2.1.1).
fn sps_mbaff(ancho: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(PERFIL_EXTENDED, 8);
    w.write_bits(0, 8);
    w.write_bits(NIVEL_30, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(POC_TIPO_2);
    w.write_ue(1); // max_num_ref_frames
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(ancho - 1); // pic_width_in_mbs_minus1
    w.write_ue(0); // pic_height_in_map_units_minus1: un par
    w.write_bit(false); // frame_mbs_only_flag
    w.write_bit(true); // mb_adaptive_frame_field_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    cerrar(w)
}

/// Imagen IDR MBAFF con un par de cuadro de `I_PCM` (luma [`LUMA_FILTRO`]: 100 arriba y 110
/// abajo) seguida de una imagen SP con el par de cuadro en `P_L0_16x16` de vector cero, sin
/// residuo y con filtro.
fn flujo_sp_mbaff() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_mbaff(1));
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_I);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(0, 4); // frame_num
    w.write_bit(false); // field_pic_flag
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    for (i, luma) in LUMA_FILTRO.into_iter().enumerate() {
        if i == 0 {
            w.write_bit(false); // mb_field_decoding_flag: par de cuadro
        }
        w.write_ue(MB_I_PCM);
        w.align_zero();
        w.write_aligned_bytes(&[luma; MUESTRAS_LUMA]);
        w.write_aligned_bytes(&[CROMA_PLANA; MUESTRAS_CROMA]);
    }
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));

    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_SP);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(1, 4); // frame_num
    w.write_bit(false); // field_pic_flag
    w.write_bit(false); // num_ref_idx_active_override_flag
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    w.write_se(0); // slice_qp_delta
    w.write_bit(false); // sp_for_switch_flag
    w.write_se(DELTA_QS);
    w.write_ue(0); // disable_deblocking_filter_idc: con filtro
    w.write_se(0); // slice_alpha_c0_offset_div2
    w.write_se(0); // slice_beta_offset_div2
    for i in 0..2 {
        w.write_ue(0); // mb_skip_run
        if i == 0 {
            w.write_bit(false); // mb_field_decoding_flag: par de cuadro
        }
        w.write_ue(MB_P_16X16);
        w.write_se(0); // mvd_l0 x
        w.write_se(0); // mvd_l0 y
        write_cbp_inter(&mut w, 0);
    }
    anadir_nal(&mut f, NAL_CORTE, &cerrar(w));
    f
}

#[test]
fn en_mbaff_el_filtro_trata_como_intra_el_par_sp() {
    // El caso de `el_filtro_trata_como_intra_los_macrobloques_de_un_corte_sp`, girado: el
    // borde horizontal entre los dos macrobloques de cuadro del par tiene bS 4 por el corte SP
    // (cláusula 8.7.2.1) y deja 103 en la fila 15 y 108 en la 16. Con bS 0 quedarían 100 y 110.
    let img = imagenes(&flujo_sp_mbaff());
    assert_eq!(img.len(), 2);
    for (i, &m) in img[1].0.iter().enumerate() {
        let y = i / 16;
        let esperado = match y {
            0..=14 => 100,
            15 => 103,
            16 => 108,
            _ => 110,
        };
        assert_eq!(m, esperado, "luma en ({}, {y})", i % 16);
    }
    assert!(img[1].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

// --- cláusula 8.6.2 con coeficientes AC -------------------------------------------------------------
//
// Imagen IDR `I_PCM` con un patrón sin simetrías y, sobre ella, una imagen SP de conmutación
// (`sp_for_switch_flag` 1, QSY 30, QSC 29 por la tabla 8-15) con un `P_L0_16x16` de vector cero
// (la predicción es la referencia) y `coded_block_pattern` 47. Los niveles van en posiciones que
// no son simétricas y con signo: un error de signo en la cuantización de la predicción (8-432,
// 8-435, 8-439) o de fila por columna en la suma de los niveles (8-433, 8-437, 8-440) cambia la
// salida. Los valores esperados los da un modelo escrito desde la norma
// (8-415, 8-418/8-419, 8-432 a 8-441, cláusula 8.5.6 con la tabla 8-13, cláusula 8.5.12 con qP = QSY/QSC por
// 8-331/8-333). El modelo comprueba que cada una de estas variantes cambia la salida: signo dentro
// del desplazamiento en la luma o en la croma, niveles o predicción traspuestos e índice
// `j·2+i` en 8-440. Toma el redondeo simétrico en 8-435/8-439, el índice por filas en 8-440/8-441
// y el escalado de 8-431 en 8-441 (interpretación anotada en los defectos conocidos).
//
// Derivación del bloque 4×4 de luma 0 (filas `i`, columnas `j`):
// - p = [[80, 89, 98, 100], [87, 89, 98, 100], [87, 96, 98, 107], [87, 96, 98, 107]] (8-414);
// - cp = Cf·p·Cfᵀ (8-415): fila 0 [1517, −168, −7, −29], columna 0 [1517, −56, −7, 7];
// - cs (8-432, QSY 30: LevelScale2(0, ·) y desplazamiento 20): cs00 = (1517·13107 + 2^19) >> 20
//   = 19 y cs01 = −((168·8066 + 2^19) >> 20) = −1; el resto, 0;
// - cr de [`NIVELES_SP_AC`] por la tabla 8-13: c01 = −3, c20 = 1, c03 = 2, c30 = −1 y c00 = 2;
// - c = cr + cs (8-433): c00 21, c01 −4, c03 2, c20 1, c30 −1;
// - 8.5.12 con qP 30 (8-336: d = c·LevelScale4x4(0, ·) << 1) y 8-338 a 8-354: la primera fila de
//   r es [87, 81, 133, 126], la de [`ESPERADO_LUMA`].
// DC de Cb: dcp = [[8217, −643], [381, 1]] (8-427); dcs = [[57, −4], [3, 0]] (8-439, QSC 29:
// LevelScale2(5, 0, 0) = 7282, desplazamiento 20); dcr = dcs + [[0, 3], [−2, 0]] = [[57, −1],
// [1, 0]] (8-440); f = [[57, 59], [55, 57]] (8-430); c00 = (f·288 << 4) >> 5 = [8208, 8496, 7920,
// 8208] (8-431).

/// `LumaLevel4x4` de cada bloque del SP con AC, en orden de barrido (cláusula 8.5.6): c01, c20, c03 y
/// c30 no tienen pareja simétrica.
const NIVELES_SP_AC: [i32; 16] = [2, -3, 0, 1, 0, 0, 2, 0, 0, -1, 0, 0, 0, 0, 0, 0];
/// `ChromaDCLevel` de Cb y de Cr: el 1 y el 2 se cambian si el índice se traspone.
const DC_CROMA_SP_AC: [[i32; 4]; 2] = [[0, 3, -2, 0], [1, 0, 0, -2]];
/// `ChromaACLevel` de cada bloque de Cb y de Cr (posiciones 1 a 15 del barrido).
const AC_CROMA_SP_AC: [[i32; 15]; 2] = [
    [-2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 2, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];
/// `coded_block_pattern` con luma y croma con AC (15 + 2 · 16).
const CBP_LUMA_Y_CROMA_AC: u32 = 47;
/// Ancho de una componente de croma 4:2:0 de un macrobloque.
const ANCHO_CROMA: usize = 8;

/// Luma de la referencia `I_PCM` en (x, y): rampas distintas en x y en y más un resto.
fn luma_patron(x: usize, y: usize) -> u8 {
    u8::try_from(80 + 6 * x + 2 * y + (3 * x + 5 * y) % 7).expect("muestra")
}

/// Cb de la referencia en (x, y).
fn cb_patron(x: usize, y: usize) -> u8 {
    u8::try_from(120 + 5 * x + (x * y) % 5 - 3 * y).expect("muestra")
}

/// Cr de la referencia en (x, y).
fn cr_patron(x: usize, y: usize) -> u8 {
    u8::try_from(100 + 6 * y + (x + 2 * y) % 3 - 4 * x).expect("muestra")
}

/// `nC` de un bloque con vecinos `a` y `b` dentro del macrobloque (cláusula 9.2.1).
fn nc_de(a: Option<usize>, b: Option<usize>) -> i32 {
    let n = match (a, b) {
        (Some(a), Some(b)) => (a + b + 1) >> 1,
        (Some(n), None) | (None, Some(n)) => n,
        (None, None) => 0,
    };
    i32::try_from(n).expect("nC")
}

/// IDR `I_PCM` con los patrones y una imagen SP de conmutación con un `P_L0_16x16` de vector cero
/// y los niveles de luma y croma de arriba.
fn flujo_sp_con_ac() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(1));
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_I);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(0, 4); // frame_num
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    w.write_ue(MB_I_PCM);
    w.align_zero();
    let luma: Vec<u8> = (0..MUESTRAS_LUMA)
        .map(|i| luma_patron(i % 16, i / 16))
        .collect();
    w.write_aligned_bytes(&luma);
    let croma: Vec<u8> = [cb_patron as fn(usize, usize) -> u8, cr_patron]
        .iter()
        .flat_map(|p| (0..MUESTRAS_CROMA / 2).map(move |i| p(i % ANCHO_CROMA, i / ANCHO_CROMA)))
        .collect();
    w.write_aligned_bytes(&croma);
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));

    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_SP);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(1, 4); // frame_num
    w.write_bit(false); // num_ref_idx_active_override_flag
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    w.write_se(0); // slice_qp_delta
    w.write_bit(true); // sp_for_switch_flag
    w.write_se(DELTA_QS);
    w.write_ue(SIN_FILTRO);
    w.write_ue(0); // mb_skip_run
    w.write_ue(MB_P_16X16);
    w.write_se(0); // mvd_l0 x
    w.write_se(0); // mvd_l0 y
    write_cbp_inter(&mut w, CBP_LUMA_Y_CROMA_AC);
    w.write_se(0); // mb_qp_delta
                   // Luma (cláusula 7.3.5.3), con el nC de los vecinos dentro del macrobloque (cláusula 9.2.1).
    let mut totales = [[0usize; 4]; 4];
    for &(x, y) in &BLOQUE_XY {
        let a = (x > 0).then(|| totales[y][x - 1]);
        let b = (y > 0).then(|| totales[y - 1][x]);
        totales[y][x] = encode_residual_block(&mut w, &NIVELES_SP_AC, 16, nc_de(a, b));
    }
    // DC de Cb y de Cr (nC −1) y, después, los AC de los cuatro bloques de cada componente.
    for dc in &DC_CROMA_SP_AC {
        encode_residual_block(&mut w, dc, 4, -1);
    }
    for ac in &AC_CROMA_SP_AC {
        let mut t = [[0usize; 2]; 2];
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let a = (x > 0).then(|| t[y][x - 1]);
            let b = (y > 0).then(|| t[y - 1][x]);
            t[y][x] = encode_residual_block(&mut w, ac, 15, nc_de(a, b));
        }
    }
    anadir_nal(&mut f, NAL_CORTE, &cerrar(w));
    f
}

/// Luma esperada `[y][x]` de la imagen SP de conmutación con AC (ver [`flujo_sp_con_ac`]).
#[rustfmt::skip]
const ESPERADO_LUMA: [[u8; 16]; 16] = [
    [87, 81, 133, 126, 112, 106, 158, 151, 137, 131, 183, 176, 157, 151, 203, 196],
    [87, 81, 133, 126, 112, 106, 158, 151, 137, 131, 183, 176, 157, 151, 203, 196],
    [74, 68, 120, 113, 99, 93, 145, 138, 124, 118, 170, 163, 144, 138, 190, 183],
    [94, 87, 139, 133, 119, 112, 164, 158, 144, 137, 189, 183, 164, 157, 209, 203],
    [97, 91, 143, 136, 117, 111, 163, 156, 142, 136, 188, 181, 167, 161, 213, 206],
    [97, 91, 143, 136, 117, 111, 163, 156, 142, 136, 188, 181, 167, 161, 213, 206],
    [84, 78, 130, 123, 104, 98, 150, 143, 129, 123, 175, 168, 154, 148, 200, 193],
    [104, 97, 149, 143, 124, 117, 169, 163, 149, 142, 194, 188, 174, 167, 219, 213],
    [102, 96, 148, 141, 127, 121, 173, 166, 152, 146, 198, 191, 177, 171, 223, 216],
    [102, 96, 148, 141, 127, 121, 173, 166, 152, 146, 198, 191, 177, 171, 223, 216],
    [89, 83, 135, 128, 114, 108, 160, 153, 139, 133, 185, 178, 164, 158, 210, 203],
    [109, 102, 154, 148, 134, 127, 179, 173, 159, 152, 204, 198, 184, 177, 229, 223],
    [112, 106, 158, 151, 137, 131, 183, 176, 157, 151, 203, 196, 182, 176, 228, 221],
    [112, 106, 158, 151, 137, 131, 183, 176, 157, 151, 203, 196, 182, 176, 228, 221],
    [99, 93, 145, 138, 124, 118, 170, 163, 144, 138, 190, 183, 169, 163, 215, 208],
    [119, 112, 164, 158, 144, 137, 189, 183, 164, 157, 209, 203, 189, 182, 234, 228],
];

/// Cb esperada `[y][x]` de la imagen SP de conmutación con AC.
#[rustfmt::skip]
const ESPERADO_CB: [[u8; 8]; 8] = [
    [121, 130, 147, 156, 126, 134, 152, 160],
    [109, 118, 135, 144, 114, 123, 140, 148],
    [104, 112, 130, 138, 108, 117, 134, 143],
    [110, 118, 136, 144, 114, 123, 140, 149],
    [117, 125, 143, 151, 121, 130, 147, 156],
    [105, 114, 131, 139, 109, 118, 135, 144],
    [99, 108, 125, 134, 104, 112, 130, 138],
    [105, 114, 131, 140, 110, 118, 136, 144],
];

/// Cr esperada `[y][x]` de la imagen SP de conmutación con AC.
#[rustfmt::skip]
const ESPERADO_CR: [[u8; 8]; 8] = [
    [111, 117, 111, 99, 102, 108, 102, 90],
    [108, 114, 108, 96, 99, 105, 99, 87],
    [102, 108, 102, 90, 93, 99, 93, 81],
    [99, 105, 99, 88, 90, 96, 90, 79],
    [142, 148, 142, 131, 115, 121, 115, 104],
    [139, 145, 140, 128, 112, 118, 113, 101],
    [133, 140, 134, 122, 106, 113, 107, 95],
    [131, 137, 131, 119, 104, 110, 104, 92],
];

#[test]
fn sp_de_conmutacion_con_ac_sigue_el_modelo_de_la_norma() {
    let img = imagenes(&flujo_sp_con_ac());
    assert_eq!(img.len(), 2);
    // La referencia es el patrón: la imagen IDR no tiene residuo.
    assert_eq!(img[0].0[17], luma_patron(1, 1));
    let luma: Vec<u8> = ESPERADO_LUMA.concat();
    assert_eq!(img[1].0, luma, "luma");
    let croma: Vec<u8> = [ESPERADO_CB.concat(), ESPERADO_CR.concat()].concat();
    assert_eq!(img[1].1, croma, "croma");
}

/// Luma de la columna `x` del `I_PCM` del caso del modo predicho junto a un SI en MBAFF.
fn luma_rampa(x: usize) -> u8 {
    /// Luma de la columna 0 y paso entre columnas: 40, 50, ..., 190.
    const INICIO: usize = 40;
    const PASO: usize = 10;
    u8::try_from(INICIO + PASO * x).expect("luma de 8 bits")
}

/// Imagen IDR SI MBAFF de 2 × 1 pares de cuadro (32 × 32) con `constrained_intra_pred_flag` 1:
/// - par 0: dos SI sin residuo con los 16 modos DC (salen planos, [`LUMA_SI`]);
/// - par 1: arriba un `I_PCM` con la luma de [`luma_rampa`] y croma 128; abajo un `I_4x4` (no SI)
///   sin residuo, con el bloque 0 con `rem_intra4x4_pred_mode` = `rem_bloque_0` (o, si es
///   `None`, con el modo predicho) y los otros 15 con el modo predicho.
fn flujo_si_mbaff_modo_vecino(rem_bloque_0: Option<u32>) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_mbaff(2));
    anadir_nal(&mut f, NAL_PPS, &pps(false, true));
    let mut w = BitWriter::new();
    cabecera_si_mbaff(&mut w);
    w.write_bit(false); // mb_field_decoding_flag del par 0: cuadro
    for _ in 0..2 {
        w.write_ue(MB_SI);
        mb_intra4x4_sin_residuo(&mut w);
    }
    w.write_bit(false); // mb_field_decoding_flag del par 1: cuadro
    w.write_ue(MB_I_PCM_EN_SI);
    w.align_zero();
    let luma: Vec<u8> = (0..MUESTRAS_LUMA).map(|i| luma_rampa(i % 16)).collect();
    w.write_aligned_bytes(&luma);
    w.write_aligned_bytes(&[CROMA_PLANA; MUESTRAS_CROMA]);
    w.write_ue(MB_I4X4_EN_SI);
    w.write_bit(rem_bloque_0.is_none()); // prev_intra4x4_pred_mode_flag del bloque 0
    if let Some(rem) = rem_bloque_0 {
        w.write_bits(rem, 3);
    }
    for _ in 1..16 {
        w.write_bit(true); // prev_intra4x4_pred_mode_flag
    }
    w.write_ue(0); // intra_chroma_pred_mode: DC
    write_cbp_intra(&mut w, 0);
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));
    f
}

#[test]
fn en_mbaff_un_vecino_si_da_su_modo_aunque_no_de_muestras() {
    // cláusula 8.3.1.1, paso 2: dcPredModePredictedFlag solo vale 1 si mbAddrA o
    // mbAddrB no está disponible o es Inter con constrained_intra_pred_flag 1. Un SI tiene
    // MbPartPredMode Intra_4x4 (tabla 7-12) y da su modo; la regla SI de
    // cláusula 8.3.1.2 solo le quita las muestras.
    //
    // El I_4x4 es el MB inferior del par 1, de cuadro; su izquierda es el par 0, de cuadro, y
    // la tabla 6-4 le da como A el SI inferior (mbAddrA + 1, yM = yN) y como B el I_PCM de
    // encima (CurrMbAddr - 1, yM = -1). Los modos del SI son todos DC (2); el I_PCM aporta 2
    // (no es Intra_4x4 ni Intra_8x8, paso 2 de cláusula 8.3.1.1).
    // - Bloque 0: min(2, 2) = 2 (8-41), y rem 0 da Vertical: copia la fila 15 del I_PCM.
    // - Bloques 2, 8 y 10 (columna 0, A en el SI): min(2, 0) = 0, Vertical. Si el SI no diera
    //   su modo, predirían DC (2) y, sin izquierda (el SI no da muestras al I con CIP) y con la
    //   fila de encima 40, 50, 60, 70, el bloque 2 saldría (220 + 2) >> 2 = 55 (8-50).
    // - Los demás tienen A y B en Vertical (o B en el I_PCM): min = 0, Vertical.
    // El I_4x4 entero copia la fila 15 del I_PCM: cada columna x vale luma_rampa(x). La croma
    // de todos vale 128 (SI plano, ver la cabecera del módulo; DC de arriba en el I_4x4).
    // Bloque 0: modo predicho DC (2) y modo 0 < 2, así que rem_intra4x4_pred_mode = 0
    // .
    let img = imagenes(&flujo_si_mbaff_modo_vecino(Some(REM_VERTICAL)));
    assert_eq!(img.len(), 1);
    for (i, &m) in img[0].0.iter().enumerate() {
        let (x, y) = (i % 32, i / 32);
        let esperado = if x < 16 { LUMA_SI } else { luma_rampa(x - 16) };
        assert_eq!(m, esperado, "luma en ({x}, {y})");
    }
    assert!(img[0].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

/// Macrobloque de las imágenes SI de 2 × 2 de los casos del modo predicho con
/// `constrained_intra_pred_flag` 1, fuera de MBAFF.
#[derive(Clone, Copy)]
enum MbCip {
    /// SI sin residuo con los 16 modos predichos (DC) y croma DC: sale plano, [`LUMA_SI`].
    Si,
    /// `I_PCM` con la luma `(x, y) -> muestra` y la croma [`CROMA_PLANA`].
    Pcm(fn(usize, usize) -> u8),
    /// `I_4x4` (no SI) sin residuo y croma DC: los bloques de la lista (índice de cláusula 6.4.3,
    /// `rem_intra4x4_pred_mode`) con ese `rem` y los demás con el modo predicho.
    INxN(&'static [(usize, u32)]),
}

/// Luma de la columna 15 (filas 0-14) del `I_PCM` de
/// `con_cip_un_si_arriba_a_la_derecha_no_da_muestras_a_un_intra_4x4`: el SI de su derecha
/// predice de ella y no queda igual a la fila 15 del `I_PCM`.
const COLUMNA_15_PCM: u8 = 50;

/// `rem_intra4x4_pred_mode` que da `Intra_4x4_Vertical` (0) con el modo predicho DC (2):
/// como 0 < 2, el modo es el propio `rem`.
const REM_VERTICAL: u32 = 0;
/// `rem_intra4x4_pred_mode` que da `Intra_4x4_Horizontal` (1) con el modo predicho DC (2).
const REM_HORIZONTAL: u32 = 1;
/// `rem_intra4x4_pred_mode` que da `Intra_4x4_Diagonal_Down_Left` (3) con el modo predicho DC
/// (2): 3 ≥ 2, el modo es `rem + 1`.
const REM_DIAGONAL_ABAJO_IZQUIERDA: u32 = 2;

/// Imagen IDR SI de 2 × 2 macrobloques (32 × 32) en CAVLC con `constrained_intra_pred_flag` 1 y
/// los macrobloques `mbs` en orden de barrido.
fn flujo_si_cip_2x2(mbs: [MbCip; 4]) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_de(2, 2));
    anadir_nal(&mut f, NAL_PPS, &pps(false, true));
    let mut w = BitWriter::new();
    cabecera_si(&mut w);
    for mb in mbs {
        escribir_mb_cip(&mut w, mb);
    }
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));
    f
}

/// La imagen de [`flujo_si_cip_2x2`] en un cuadro MBAFF de 2 × 1 pares de cuadro: `mbs` va en
/// orden de barrido de la imagen (arriba a la izquierda, arriba a la derecha, abajo a la
/// izquierda y abajo a la derecha), y en el flujo va par a par (cláusula 7.3.4).
fn flujo_si_cip_2x2_mbaff(mbs: [MbCip; 4]) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_mbaff(2));
    anadir_nal(&mut f, NAL_PPS, &pps(false, true));
    let mut w = BitWriter::new();
    cabecera_si_mbaff(&mut w);
    for par in 0..2 {
        w.write_bit(false); // mb_field_decoding_flag: cuadro
        escribir_mb_cip(&mut w, mbs[par]);
        escribir_mb_cip(&mut w, mbs[par + 2]);
    }
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));
    f
}

/// Escribe en CAVLC el macrobloque `mb` de un corte SI.
fn escribir_mb_cip(w: &mut BitWriter, mb: MbCip) {
    match mb {
        MbCip::Si => {
            w.write_ue(MB_SI);
            mb_intra4x4_sin_residuo(w);
        }
        MbCip::Pcm(luma) => {
            w.write_ue(MB_I_PCM_EN_SI);
            w.align_zero();
            let muestras: Vec<u8> = (0..MUESTRAS_LUMA)
                .map(|i| luma(i % LADO_MB_LUMA, i / LADO_MB_LUMA))
                .collect();
            w.write_aligned_bytes(&muestras);
            w.write_aligned_bytes(&[CROMA_PLANA; MUESTRAS_CROMA]);
        }
        MbCip::INxN(rems) => {
            w.write_ue(MB_I4X4_EN_SI);
            for blk in 0..16 {
                match rems.iter().find(|&&(b, _)| b == blk) {
                    Some(&(_, rem)) => {
                        w.write_bit(false); // prev_intra4x4_pred_mode_flag
                        w.write_bits(rem, 3);
                    }
                    None => w.write_bit(true), // prev_intra4x4_pred_mode_flag
                }
            }
            w.write_ue(0); // intra_chroma_pred_mode: DC
            write_cbp_intra(w, 0);
        }
    }
}

/// Exige que la luma de una imagen de 32 × 32 valga `esperado(x, y)` y la croma [`CROMA_PLANA`].
fn exigir_imagen_2x2(img: &[(Vec<u8>, Vec<u8>)], esperado: impl Fn(usize, usize) -> u8) {
    let ancho = 2 * LADO_MB_LUMA;
    assert_eq!(img.len(), 1);
    assert_eq!(img[0].0.len(), ancho * ancho);
    for (i, &m) in img[0].0.iter().enumerate() {
        let (x, y) = (i % ancho, i / ancho);
        assert_eq!(m, esperado(x, y), "luma en ({x}, {y})");
    }
    assert!(img[0].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

#[test]
fn con_cip_un_si_a_la_izquierda_da_su_modo_a_un_intra_4x4() {
    // cláusula 8.3.1.1, paso 2: dcPredModePredictedFlag solo vale 1 si mbAddrA o
    // mbAddrB no está disponible o es Inter con constrained_intra_pred_flag 1. Un SI tiene
    // MbPartPredMode Intra_4x4 (tabla 7-12) y da su modo; la regla SI de
    // cláusula 8.3.1.2 solo le quita las muestras. Es el caso de una sonda de revisión
    // (A en un SI) fuera de MBAFF.
    //
    // Imagen: SI | I_PCM (cada columna x vale luma_rampa(x)) / SI | I_4x4.
    // - Los dos SI salen planos (LUMA_SI): el de abajo predice del de arriba, que es SI.
    // - I_4x4, bloque 0: A en el SI (modo 2), B en el I_PCM (2, no es Intra_4x4 ni Intra_8x8):
    //   predice 2 y rem 0 da Vertical, que copia la fila 15 del I_PCM.
    // - Bloques 2, 8 y 10 (columna 0, A en el SI): min(2, 0) = 0, Vertical (8-41). Si el SI no
    //   diera su modo, predirían DC (2) y, sin izquierda (el SI no da muestras al I con CIP),
    //   el bloque 2 saldría de la fila de encima 40, 50, 60, 70: (220 + 2) >> 2 = 55 (8-50).
    // - Los demás tienen A y B en Vertical (o B en el I_PCM): min = 0, Vertical.
    // El I_4x4 entero copia la fila 15 del I_PCM. La croma del I_4x4 es la DC de la de arriba
    // (128): la izquierda es un SI.
    let img = imagenes(&flujo_si_cip_2x2([
        MbCip::Si,
        MbCip::Pcm(|x, _| luma_rampa(x)),
        MbCip::Si,
        MbCip::INxN(&[(0, REM_VERTICAL)]),
    ]));
    exigir_imagen_2x2(&img, |x, _| {
        if x < LADO_MB_LUMA {
            LUMA_SI
        } else {
            luma_rampa(x - LADO_MB_LUMA)
        }
    });
}

#[test]
fn con_cip_un_si_encima_da_su_modo_a_un_intra_4x4() {
    // El mismo caso con B en el SI (cláusula 8.3.1.1, paso 2).
    //
    // Imagen: SI | SI / I_PCM (cada fila y vale luma_rampa(y)) | I_4x4.
    // - Los dos SI salen planos (LUMA_SI): el de la derecha predice del de la izquierda, SI.
    // - I_4x4, bloque 0: A en el I_PCM (2) y B en el SI (2): predice 2 y rem 1 da Horizontal,
    //   que copia la columna 15 del I_PCM.
    // - Bloques 1, 4 y 5 (fila 0, B en el SI): min(1, 2) = 1, Horizontal (8-41). Si el SI no
    //   diera su modo, predirían DC (2) y, sin arriba (el SI no da muestras al I con CIP), el
    //   bloque 1 saldría de la columna de su izquierda 40, 50, 60, 70: (220 + 2) >> 2 = 55
    //   (8-49).
    // - Los demás tienen A y B en Horizontal (o A en el I_PCM): min = 1, Horizontal.
    // El I_4x4 entero copia la columna 15 del I_PCM: cada fila vale luma_rampa(y - 16). La
    // croma del I_4x4 es la DC de la de la izquierda (128): arriba hay un SI.
    let img = imagenes(&flujo_si_cip_2x2([
        MbCip::Si,
        MbCip::Si,
        MbCip::Pcm(|_, y| luma_rampa(y)),
        MbCip::INxN(&[(0, REM_HORIZONTAL)]),
    ]));
    exigir_imagen_2x2(&img, |_, y| {
        if y < LADO_MB_LUMA {
            LUMA_SI
        } else {
            luma_rampa(y - LADO_MB_LUMA)
        }
    });
}

#[test]
fn con_cip_un_si_arriba_a_la_derecha_no_da_muestras_a_un_intra_4x4() {
    // Imagen: I_PCM | SI / I_4x4 | SI. El I_PCM vale luma_rampa(x) salvo su columna 15 en las
    // filas 0-14, que vale COLUMNA_15_PCM.
    // El bloque 5 del I_4x4 (columnas 12-15, filas 16-19) va en Diagonal_Down_Left (modo
    // predicho 2, rem 2). Arriba tiene la fila 15 del I_PCM, 160, 170, 180, 190; arriba a la
    // derecha, el SI, que con CIP no da muestras a un macrobloque que no es SI (norma
    // UIT-T H.264): se sustituyen por p[3, -1] = 190.
    // El SI predice en DC desde la columna 15 del I_PCM, de 50 salvo la fila 15: su bloque
    // inferior izquierdo predice cerca de 68 ((4 · 50 + 3 · 50 + 190 + 4) >> 3, 8-48, antes de
    // cuantizar la predicción con QSY, cláusula 8.6.2), lejos de 190; de ahí saldrían las muestras de
    // arriba a la derecha si el SI las diera. Los demás bloques del I_4x4 van en DC; aquí solo
    // se mira el 5.
    let img = imagenes(&flujo_si_cip_2x2([
        MbCip::Pcm(|x, y| {
            if x == LADO_MB_LUMA - 1 && y < LADO_MB_LUMA - 1 {
                COLUMNA_15_PCM
            } else {
                luma_rampa(x)
            }
        }),
        MbCip::Si,
        MbCip::INxN(&[(5, REM_DIAGONAL_ABAJO_IZQUIERDA)]),
        MbCip::Si,
    ]));
    assert_eq!(img.len(), 1);
    let arriba = [12, 13, 14, 15].map(luma_rampa);
    let esperado = diagonal_abajo_izquierda(sin_arriba_derecha(arriba));
    for (y, fila) in esperado.iter().enumerate() {
        for (x, &m) in fila.iter().enumerate() {
            let (xi, yi) = (12 + x, LADO_MB_LUMA + y);
            let real = img[0].0[yi * 2 * LADO_MB_LUMA + xi];
            assert_eq!(real, m, "luma en ({xi}, {yi})");
        }
    }
}

#[test]
fn en_mbaff_un_vecino_si_no_da_muestras_a_un_intra() {
    // La imagen de en_mbaff_un_vecino_si_da_su_modo_aunque_no_de_muestras con el bloque 0 del
    // I_4x4 en su modo predicho, min(2, 2) = DC. Con CIP, el SI de la izquierda no da muestras a
    // un macrobloque que no es SI: la DC sale solo de la fila de encima,
    // la 15 del I_PCM, 40, 50, 60, 70: (220 + 2) >> 2 = 55 (8-50). Con la columna del SI (130)
    // saldría (4 · 130 + 220 + 4) >> 3 = 93 (8-48). Solo se mira el bloque 0.
    let img = imagenes(&flujo_si_mbaff_modo_vecino(None));
    assert_eq!(img.len(), 1);
    for y in 0..4 {
        for x in 0..4 {
            let (xi, yi) = (LADO_MB_LUMA + x, LADO_MB_LUMA + y);
            let m = img[0].0[yi * 2 * LADO_MB_LUMA + xi];
            assert_eq!(m, DC_SIN_IZQUIERDA, "luma en ({xi}, {yi})");
        }
    }
}

/// DC del bloque 0 del I_4x4 de en_mbaff_un_vecino_si_no_da_muestras_a_un_intra: la media de
/// 40, 50, 60 y 70 (8-50).
const DC_SIN_IZQUIERDA: u8 = 55;

/// Croma del `I_PCM` inferior del par 0 de [`flujo_si_mbaff_croma_mixta`].
const CROMA_PCM_MIXTA: u8 = 200;
/// Luma de los `I_PCM` de [`flujo_si_mbaff_croma_mixta`].
const LUMA_PCM_MIXTA: u8 = 100;

/// Imagen IDR SI MBAFF de 2 × 1 pares (32 × 32) con `constrained_intra_pred_flag` 1:
/// - par 0, de cuadro: arriba un SI sin residuo; abajo un `I_PCM` con luma [`LUMA_PCM_MIXTA`] y
///   croma [`CROMA_PCM_MIXTA`];
/// - par 1, de campo: arriba un `I_4x4` (no SI) sin residuo con todos los modos predichos (DC) y
///   croma DC; abajo un `I_PCM` con luma [`LUMA_PCM_MIXTA`] y croma [`CROMA_PLANA`].
fn flujo_si_mbaff_croma_mixta() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_mbaff(2));
    anadir_nal(&mut f, NAL_PPS, &pps(false, true));
    let mut w = BitWriter::new();
    cabecera_si_mbaff(&mut w);
    let pcm = |w: &mut BitWriter, croma: u8| {
        w.write_ue(MB_I_PCM_EN_SI);
        w.align_zero();
        w.write_aligned_bytes(&[LUMA_PCM_MIXTA; MUESTRAS_LUMA]);
        w.write_aligned_bytes(&[croma; MUESTRAS_CROMA]);
    };
    w.write_bit(false); // mb_field_decoding_flag del par 0: cuadro
    w.write_ue(MB_SI);
    mb_intra4x4_sin_residuo(&mut w);
    pcm(&mut w, CROMA_PCM_MIXTA);
    w.write_bit(true); // mb_field_decoding_flag del par 1: campo
    w.write_ue(MB_I4X4_EN_SI);
    mb_intra4x4_sin_residuo(&mut w);
    pcm(&mut w, CROMA_PLANA);
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));
    f
}

#[test]
fn en_mbaff_la_croma_no_toma_las_filas_de_un_vecino_si() {
    // El I_4x4 es el MB superior (de campo) del par 1; su izquierda es el par 0, de cuadro. Por
    // la tabla 6-4, sus filas de croma 0-3 tienen A en el SI y las 4-7, en el I_PCM. Con CIP, el
    // SI no da muestras a un MB que no es SI y el I_PCM, sí: la DC de
    // croma (cláusula 8.3.4.1 a cláusula 8.3.4.3; sin arriba) sale 128 en los bloques de
    // las filas 0-3 y la croma del I_PCM (200) en los de las filas 4-7. Si el SI diera muestras,
    // toda la columna valdría y la izquierda se juzgaría entera. En la imagen, la fila de croma y
    // del MB de campo superior es la 2y del cuadro; las impares son del I_PCM inferior (128).
    let img = imagenes(&flujo_si_mbaff_croma_mixta());
    assert_eq!(img.len(), 1);
    let (ancho, alto) = (LADO_MB_LUMA, LADO_MB_LUMA);
    let plano = ancho * alto;
    assert_eq!(img[0].1.len(), 2 * plano);
    for (i, &m) in img[0].1.iter().enumerate() {
        let (cx, cy) = (i % ancho, (i % plano) / ancho);
        let esperado = match (cx < ancho / 2, cy % 2 == 0) {
            (true, _) if cy < alto / 2 => CROMA_PLANA,
            (true, _) => CROMA_PCM_MIXTA,
            (false, false) => CROMA_PLANA,
            (false, true) if cy / 2 < 4 => CROMA_PLANA,
            (false, true) => CROMA_PCM_MIXTA,
        };
        assert_eq!(m, esperado, "croma {} en ({cx}, {cy})", i / plano);
    }
}

/// `mb_type` `I_16x16_2_0_0` (predicción DC, sin AC ni croma codificados) en un corte SI: el
/// 3 de la tabla 7-11 desplazado en uno por el SI (tabla 7-12).
const MB_I16X16_DC_EN_SI: u32 = 3 + 1;

#[test]
fn con_cip_un_si_encima_no_da_muestras_a_un_intra_16x16() {
    comprobar_si_encima_de_un_intra_16x16(false);
}

#[test]
fn en_mbaff_un_si_encima_no_da_muestras_a_un_intra_16x16() {
    comprobar_si_encima_de_un_intra_16x16(true);
}

/// Imagen IDR SI de 16 × 32 con CIP (en MBAFF, un par de cuadro): arriba un SI sin residuo
/// (LUMA_SI); abajo un I_16x16 DC sin residuo. Su única vecina es el SI de encima, que con CIP
/// no le da muestras (cláusula 8.3.3): sin vecinos, la DC vale 128 (8-121). Con la fila
/// del SI saldría LUMA_SI.
fn comprobar_si_encima_de_un_intra_16x16(mbaff: bool) {
    let mut f = Vec::new();
    let sps = if mbaff { sps_mbaff(1) } else { sps_de(1, 2) };
    anadir_nal(&mut f, NAL_SPS, &sps);
    anadir_nal(&mut f, NAL_PPS, &pps(false, true));
    let mut w = BitWriter::new();
    if mbaff {
        cabecera_si_mbaff(&mut w);
        w.write_bit(false); // mb_field_decoding_flag: cuadro
    } else {
        cabecera_si(&mut w);
    }
    w.write_ue(MB_SI);
    mb_intra4x4_sin_residuo(&mut w);
    // I_16x16 con Intra16x16DCLevel sin coeficientes: nC = nB = 0, porque el SI no tiene
    // coeficientes (cláusula 9.2.1).
    w.write_ue(MB_I16X16_DC_EN_SI);
    w.write_ue(0); // intra_chroma_pred_mode: DC
    w.write_se(0); // mb_qp_delta
    encode_residual_block(&mut w, &[0; 16], 16, 0);
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));
    let img = imagenes(&f);
    assert_eq!(img.len(), 1);
    for (i, &m) in img[0].0.iter().enumerate() {
        let esperado = if i / LADO_MB_LUMA < LADO_MB_LUMA {
            LUMA_SI
        } else {
            SIN_VECINOS
        };
        assert_eq!(m, esperado, "luma en ({}, {})", i % 16, i / 16);
    }
    assert!(img[0].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

#[test]
fn en_mbaff_un_si_encima_da_su_modo_a_un_intra_4x4() {
    // La imagen de con_cip_un_si_encima_da_su_modo_a_un_intra_4x4 en un cuadro MBAFF de pares de
    // cuadro: el I_4x4 es el MB inferior del par 1 y su B (tabla 6-4) es el SI superior del mismo
    // par. Las cuentas son las de aquel caso (cláusula 8.3.1.1).
    let img = imagenes(&flujo_si_cip_2x2_mbaff([
        MbCip::Si,
        MbCip::Si,
        MbCip::Pcm(|_, y| luma_rampa(y)),
        MbCip::INxN(&[(0, REM_HORIZONTAL)]),
    ]));
    exigir_imagen_2x2(&img, |_, y| {
        if y < LADO_MB_LUMA {
            LUMA_SI
        } else {
            luma_rampa(y - LADO_MB_LUMA)
        }
    });
}

/// `pic_init_qs_minus26` del PPS de las pruebas de QSY en el límite: QS inicial 51.
const QS_PPS_MAXIMO: i32 = 25;
/// Mayor QSY permitido (7-33: QSY en 0..51).
const QSY_MAXIMO: i32 = 51;
/// Término constante de 7-33.
const QS_BASE: i32 = 26;

#[test]
fn un_sp_con_transform_8x8_se_rechaza() {
    // El perfil Extended, el único con cortes SP y SI, no admite transform_8x8_mode_flag en el
    // PPS (cláusula A.2.3), y cláusula 8.6 solo define la transformada 4×4: el SP se
    // rechaza como no soportado en vez de decodificarse con un proceso que no existe.
    let f = flujo_sp_con(false, &pps_completo(false, false, 0, true), DELTA_QS);
    assert_eq!(
        Decoder::new().decode_stream(&f).map(|v| v.len()),
        Err(DecodeError::Unsupported(
            "SP/SI slices outside 4:2:0 8-bit 4x4 (Extended profile)"
        ))
    );
}

#[test]
fn qsy_fuera_de_0_a_51_se_rechaza() {
    // 7-33 con: QSY = 26 + pic_init_qs_minus26 + slice_qs_delta ha de estar en
    // 0..51. Con QS inicial 51, slice_qs_delta 1 da QSY 52 y se rechaza; 0 da 51 y se decodifica.
    let pps = pps_con_qs(false, false, QS_PPS_MAXIMO);
    let qs_inicial = QS_BASE + QS_PPS_MAXIMO;
    assert_eq!(qs_inicial, QSY_MAXIMO);
    let fuera = flujo_sp_con(false, &pps, 1);
    assert_eq!(
        Decoder::new().decode_stream(&fuera).map(|v| v.len()),
        Err(DecodeError::Unsupported("QSY out of range"))
    );
    let limite = flujo_sp_con(false, &pps, 0);
    assert_eq!(
        Decoder::new().decode_stream(&limite).map(|v| v.len()),
        Ok(2)
    );
}

/// `coded_block_pattern` con los cuatro 8×8 de luma y DC de croma (`CodedBlockPatternChroma` 1).
const CBP_LUMA_Y_DC_CROMA: u32 = CBP_LUMA + 16;
/// Salida de croma del SP primario con [`DC_CROMA_SI`] (ver la prueba).
const CROMA_SP_CON_DC: u8 = 133;

#[test]
fn el_dc_de_croma_de_un_sp_primario_cuenta_con_coded_block_pattern_chroma_1() {
    // SP primario sobre la referencia de croma plana 128, con ChromaDCLevel [3, 0, 0, 0] en Cb y
    // Cr y CodedBlockPatternChroma 1 (solo DC). cláusula 8.6.1, QPC 26 y QSC 29 (tabla 8-15):
    // - 8-427: dcp00 = 4 · 16 · 128 = 8192, los demás 0;
    // - 8-428: dcs00 = 8192 + ((3 · LevelScale4x4(2, 0, 0) = 208 · A00 = 16) << 4 >> 9)
    //   = 8192 + (9984 << 4 >> 9) = 8192 + 312 = 8504, los demás 0;
    // - 8-429: dcr00 = (8504 · 7282 + 2^19) >> 20 = 59, los demás 0;
    // - 8-430: f vale 59 en las cuatro posiciones; 8-431: c00 = (59 · 288 << 4) >> 5 = 8496;
    // - 8.5.12 con qP = QSC y solo el DC: (8496 + 32) >> 6 = 133 en todas las muestras.
    // Sin el nivel (si se ignorara con CodedBlockPatternChroma 1): 8192 da 57, 8208 y 128.
    let f = flujo_sp_completo(false, &pps(false, false), DELTA_QS, Some(&DC_CROMA_SI));
    let img = imagenes(&f);
    assert_eq!(img.len(), 2);
    exigir_region(&img[1], 16, (0, 16), LUMA_SP_PRIMARIO);
    assert!(
        img[1].1.iter().all(|&m| m == CROMA_SP_CON_DC),
        "croma {:?}",
        img[1].1.iter().collect::<std::collections::BTreeSet<_>>()
    );
}

/// Niveles de cada bloque 4×4 de luma de la barrera del nC de un SP, en orden de barrido:
/// TotalCoeff 2 (con TrailingOnes 1), así que cada bloque aporta nN = 2 a sus vecinos (cláusula 9.2.1).
const NIVELES_DOS_COEFICIENTES: [i32; 16] = [2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// TotalCoeff de [`NIVELES_DOS_COEFICIENTES`].
const TOTAL_COEFF_DOS: i32 = 2;
/// Lado de un macrobloque de luma en muestras (tabla 6-1).
const LADO_MB_LUMA: usize = 16;

/// nC de un bloque de luma (cláusula 9.2.1, paso 7) de un macrobloque cuyos
/// bloques tienen todos [`TOTAL_COEFF_DOS`]: el vecino A existe si el bloque no está en la columna
/// 0 o hay un macrobloque a la izquierda; el B, si no está en la fila 0 (imagen de una fila).
fn nc_dos_coeficientes((x, y): (usize, usize), con_izquierdo: bool) -> i32 {
    match (x > 0 || con_izquierdo, y > 0) {
        (true, true) => (TOTAL_COEFF_DOS + TOTAL_COEFF_DOS + 1) >> 1,
        (true, false) | (false, true) => TOTAL_COEFF_DOS,
        (false, false) => 0,
    }
}

/// IDR de 2×1 `I_PCM` de luma [`LUMA_REFERENCIA`] y una imagen SP primaria con dos
/// `P_L0_16x16` de vector nulo, `coded_block_pattern` 15 y [`NIVELES_DOS_COEFICIENTES`] en sus 32
/// bloques de luma, cada uno con el nC de la norma.
fn flujo_sp_dos_macrobloques_con_residuo() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(2));
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_I);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(0, 4); // frame_num
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    for _ in 0..2 {
        w.write_ue(MB_I_PCM);
        w.align_zero();
        w.write_aligned_bytes(&[LUMA_REFERENCIA; MUESTRAS_LUMA]);
        w.write_aligned_bytes(&[CROMA_PLANA; MUESTRAS_CROMA]);
    }
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));

    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_SP);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(1, 4); // frame_num
    w.write_bit(false); // num_ref_idx_active_override_flag
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    w.write_se(0); // slice_qp_delta
    w.write_bit(false); // sp_for_switch_flag
    w.write_se(DELTA_QS);
    w.write_ue(SIN_FILTRO);
    for con_izquierdo in [false, true] {
        w.write_ue(0); // mb_skip_run
        w.write_ue(MB_P_16X16);
        // El predictor del segundo es el vector del primero (8-207 y 8-208): mvd nulo.
        w.write_se(0); // mvd_l0 x
        w.write_se(0); // mvd_l0 y
        write_cbp_inter(&mut w, CBP_LUMA);
        w.write_se(0); // mb_qp_delta
        for &xy in &BLOQUE_XY {
            let nc = nc_dos_coeficientes(xy, con_izquierdo);
            encode_residual_block(&mut w, &NIVELES_DOS_COEFICIENTES, 16, nc);
        }
    }
    anadir_nal(&mut f, NAL_CORTE, &cerrar(w));
    f
}

/// R13 de una revisión: el nC de un bloque de luma cuenta el TotalCoeff de los bloques vecinos
/// aunque estén en un macrobloque SP inter (cláusula 9.2.1). Los dos
/// macrobloques SP tienen la misma predicción (la referencia plana con vector nulo), el mismo QP y
/// los mismos niveles, así que por cláusula 8.6.1 se reconstruyen igual; solo cambia el nC con el que se
/// escriben los bloques de la columna 0 del segundo, que ven a la izquierda bloques con
/// TotalCoeff 2 (nC 2, tabla 9-5 de 2 ≤ nC < 4). Si el decodificador anotara 0 para los bloques
/// del primero, leería esos `coeff_token` con la tabla de 0 ≤ nC < 2.
#[test]
fn el_nc_de_luma_cuenta_los_coeficientes_del_macrobloque_sp_de_la_izquierda() {
    let img = imagenes(&flujo_sp_dos_macrobloques_con_residuo());
    assert_eq!(img.len(), 2);
    let ancho = 2 * LADO_MB_LUMA;
    let luma = &img[1].0;
    assert_eq!(luma.len(), ancho * LADO_MB_LUMA);
    for (y, fila) in luma.chunks_exact(ancho).enumerate() {
        let (izquierdo, derecho) = fila.split_at(ancho / 2);
        assert_eq!(izquierdo, derecho, "fila {y}");
    }
    assert!(
        luma.iter().any(|&m| m != LUMA_REFERENCIA),
        "los niveles cambian la luma"
    );
    assert!(img[1].1.iter().all(|&m| m == CROMA_PLANA), "croma");
}

/// `Intra4x4PredMode` `Intra_4x4_Vertical` (tabla 8-2).
const MODO_I4_VERTICAL: u8 = 0;
/// `Intra4x4PredMode` `Intra_4x4_Horizontal` (tabla 8-2).
const MODO_I4_HORIZONTAL: u8 = 1;
/// `Intra4x4PredMode` `Intra_4x4_DC` (tabla 8-2); también el modo predicho cuando
/// `dcPredModePredictedFlag` vale 1 (8-41).
const MODO_I4_DC: u8 = 2;
/// Bloques 4×4 por lado de la imagen de 2 × 2 macrobloques.
const BLOQUES_LADO_2X2: usize = 2 * 4;
/// `ctxIdxOffset` del sufijo de `mb_type` en un corte SI: el de los cortes I (tabla 9-34).
const CTX_SUFIJO_MB_TYPE_SI: usize = 3;

/// Macrobloque de las imágenes SI de 2 × 2 en CAVLC y en CABAC: si es SI (si no, `I_NxN`) y el
/// `Intra4x4PredMode` de sus 16 bloques. Todos van sin residuo y con croma DC.
#[derive(Clone, Copy)]
struct MbModo {
    si: bool,
    modo: u8,
}

/// SI en DC, SI en Horizontal (A es el SI de su izquierda), SI en Vertical (B es el SI de arriba)
/// e `I_NxN` en DC con A y B SI.
const IMAGEN_INXN_ENTRE_SI: [MbModo; 4] = [
    MbModo {
        si: true,
        modo: MODO_I4_DC,
    },
    MbModo {
        si: true,
        modo: MODO_I4_HORIZONTAL,
    },
    MbModo {
        si: true,
        modo: MODO_I4_VERTICAL,
    },
    MbModo {
        si: false,
        modo: MODO_I4_DC,
    },
];

/// SI en DC, SI en Horizontal, `I_NxN` en DC (B es un SI) y SI en Vertical (A es el `I_NxN` y B el
/// SI de arriba).
const IMAGEN_SI_TRAS_INXN: [MbModo; 4] = [
    MbModo {
        si: true,
        modo: MODO_I4_DC,
    },
    MbModo {
        si: true,
        modo: MODO_I4_HORIZONTAL,
    },
    MbModo {
        si: false,
        modo: MODO_I4_DC,
    },
    MbModo {
        si: true,
        modo: MODO_I4_VERTICAL,
    },
];

/// Macrobloques A (izquierda) y B (arriba) del macrobloque `mb` de una imagen de 2 × 2 en orden de
/// barrido (6.4.9), si existen.
fn vecinos_2x2(mb: usize) -> [Option<usize>; 2] {
    let a = if mb % 2 == 1 { Some(mb - 1) } else { None };
    let b = if mb >= 2 { Some(mb - 2) } else { None };
    [a, b]
}

/// `(prev_intra4x4_pred_mode_flag, rem_intra4x4_pred_mode)` de cada bloque (orden de 6.4.3) que
/// codifican los modos de `mbs` con el modo predicho de 8.3.1.1: sin A o
/// sin B dentro de la imagen, DC; si no, el menor de los dos. Con CIP, un SI o un `I_NxN` vecino
/// da su modo: solo los Inter fuerzan DC.
fn banderas_de_modo(mbs: &[MbModo; 4]) -> [[(bool, u32); 16]; 4] {
    let mut modos = [[0u8; BLOQUES_LADO_2X2]; BLOQUES_LADO_2X2];
    let mut banderas = [[(true, 0u32); 16]; 4];
    for (n, (mb, salida)) in mbs.iter().zip(banderas.iter_mut()).enumerate() {
        let (mx, my) = (4 * (n % 2), 4 * (n / 2));
        for (&(bx, by), bandera) in BLOQUE_XY.iter().zip(salida.iter_mut()) {
            let (x, y) = (mx + bx, my + by);
            let predicho = if x > 0 && y > 0 {
                modos[y][x - 1].min(modos[y - 1][x])
            } else {
                MODO_I4_DC
            };
            *bandera = match mb.modo.cmp(&predicho) {
                std::cmp::Ordering::Equal => (true, 0),
                std::cmp::Ordering::Less => (false, u32::from(mb.modo)),
                std::cmp::Ordering::Greater => (false, u32::from(mb.modo - 1)),
            };
            modos[y][x] = mb.modo;
        }
    }
    banderas
}

/// Imagen IDR SI de 2 × 2 macrobloques con `constrained_intra_pred_flag` 1 y los macrobloques
/// `mbs`, en CAVLC o en CABAC.
fn flujo_si_cip_modos(mbs: &[MbModo; 4], cabac: bool) -> Vec<u8> {
    let banderas = banderas_de_modo(mbs);
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_de(2, 2));
    anadir_nal(&mut f, NAL_PPS, &pps(cabac, true));
    let mut w = BitWriter::new();
    cabecera_si(&mut w);
    if !cabac {
        for (mb, banderas) in mbs.iter().zip(&banderas) {
            w.write_ue(if mb.si { MB_SI } else { MB_I4X4_EN_SI });
            for &(prev, rem) in banderas {
                w.write_bit(prev);
                if !prev {
                    w.write_bits(rem, 3);
                }
            }
            w.write_ue(0); // intra_chroma_pred_mode: DC
            write_cbp_intra(&mut w, 0);
        }
        anadir_nal(&mut f, NAL_IDR, &cerrar(w));
        return f;
    }
    while !w.is_byte_aligned() {
        w.write_bit(true); // cabac_alignment_one_bit
    }
    let mut rbsp = w.into_bytes();
    let mut c = Codificador::nuevo(QP_CORTE, MODELO_I);
    for (n, banderas) in banderas.iter().enumerate() {
        escribir_mb_cabac_si(&mut c, mbs, n, banderas);
        if n + 1 < mbs.len() {
            c.terminacion_0(); // end_of_slice_flag 0
        }
    }
    rbsp.extend(c.terminar()); // end_of_slice_flag 1
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// Escribe en CABAC el macrobloque `n` de `mbs`, con los `ctxIdxInc` de la norma:
/// - prefijo de `mb_type` (ctxIdxOffset 0): cuenta los vecinos que existen y
///   no son SI; bin 0 = SI (cláusula 9.3.2.5);
/// - sufijo de un `I_NxN` (ctxIdxOffset 3): cuenta los vecinos que existen y no son `I_NxN`;
/// - `intra_chroma_pred_mode`: todos los vecinos están en DC (0), ctxIdxInc 0 (cláusula 9.3.3.1.1.8);
/// - bins de luma de `coded_block_pattern` (cláusula 9.3.3.1.1.4): condTermFlagN 1 si
///   el 8×8 vecino existe y no tiene residuo, y ctxIdxInc = condTermFlagA + 2 · condTermFlagB;
/// - bin de croma: ningún vecino tiene croma codificada, ctxIdxInc 0.
fn escribir_mb_cabac_si(
    c: &mut Codificador,
    mbs: &[MbModo; 4],
    n: usize,
    banderas: &[(bool, u32); 16],
) {
    let [a, b] = vecinos_2x2(n);
    let cuentan = |no_cuenta: fn(&MbModo) -> bool| {
        [a, b]
            .into_iter()
            .flatten()
            .filter(|&v| !no_cuenta(&mbs[v]))
            .count()
    };
    c.decision(CTX_PREFIJO_SI + cuentan(|v| v.si), u8::from(!mbs[n].si));
    if !mbs[n].si {
        let inc = cuentan(|v| !v.si);
        c.decision(CTX_SUFIJO_MB_TYPE_SI + inc, 0); // bin 0 = I_NxN (tabla 9-36)
    }
    for &(prev, rem) in banderas {
        c.decision(CTX_PREV_INTRA4X4, u8::from(prev));
        if !prev {
            for k in 0..3 {
                c.decision(CTX_PREV_INTRA4X4 + 1, u8::from((rem >> k) & 1 == 1));
            }
        }
    }
    c.decision(CTX_CROMA_INTRA, 0); // intra_chroma_pred_mode: DC
    for b8 in 0..4 {
        let izquierda = b8 % 2 == 1 || a.is_some();
        let arriba = b8 >= 2 || b.is_some();
        c.decision(
            CTX_CBP_LUMA + usize::from(izquierda) + 2 * usize::from(arriba),
            0,
        );
    }
    c.decision(CTX_CBP_CROMA, 0);
}

/// Exige que la imagen de `mbs` dé en CAVLC y en CABAC la luma de la norma, `luma[mb]` plana en
/// cada macrobloque, y la croma [`CROMA_PLANA`]. La salida esperada no sale de la otra
/// codificación: sale de cláusula 8.3.1 y cláusula 8.6.2 (ver cada prueba).
fn exigir_si_cip_en_cavlc_y_cabac(mbs: &[MbModo; 4], luma: [u8; 4]) {
    for cabac in [false, true] {
        let img = imagenes(&flujo_si_cip_modos(mbs, cabac));
        let ancho = 2 * LADO_MB_LUMA;
        assert_eq!(img.len(), 1, "cabac {cabac}");
        assert_eq!(img[0].0.len(), ancho * ancho, "cabac {cabac}");
        for (i, &m) in img[0].0.iter().enumerate() {
            let (x, y) = (i % ancho, i / ancho);
            let mb = 2 * (y / LADO_MB_LUMA) + x / LADO_MB_LUMA;
            assert_eq!(m, luma[mb], "cabac {cabac}: luma en ({x}, {y})");
        }
        assert!(
            img[0].1.iter().all(|&m| m == CROMA_PLANA),
            "cabac {cabac}: croma"
        );
    }
}

#[test]
fn en_cabac_con_cip_un_si_da_muestras_a_otro_si_y_su_modo_a_un_intra_4x4() {
    // Barrera de una sonda de revisión (tres mutaciones de SI con CABAC y CIP). SI con CABAC
    // (cláusula 9.3.2.5) y constrained_intra_pred_flag 1, con IMAGEN_INXN_ENTRE_SI:
    // - MB0, SI en DC sin vecinos: 130 (LUMA_SI, documentación del módulo).
    // - MB1, SI en Horizontal: A es un SI y el macrobloque en curso es SI, así que sus muestras
    //   están disponibles; copia la columna 15 de MB0 (8.3.1.2.2), 130, y
    //   cláusula 8.6.2 la deja en 130 (16 · 130 cuantizado con QSY 30 da 26, y 26 · 320 da 130).
    // - MB2, SI en Vertical desde la fila 15 de MB0: 130 por lo mismo (8.3.1.2.1).
    // - MB3, I_NxN en DC: A y B son SI y él no, así que no le dan muestras
    //   y predice 128 (8-51). Sí le dan su modo (8.3.1.1): el bloque 0 tiene
    //   predicho min(Vertical, Horizontal) = 0 y escribe rem 1 para DC. Si el modo de un SI no
    //   contara, el predicho sería DC y el flujo se leería mal.
    // - En CABAC, el prefijo de mb_type de MB1, MB2 y MB3 tiene ctxIdxInc 0 (todos sus vecinos
    //   son SI) y el sufijo de MB3, 2.
    exigir_si_cip_en_cavlc_y_cabac(
        &IMAGEN_INXN_ENTRE_SI,
        [LUMA_SI, LUMA_SI, LUMA_SI, SIN_VECINOS],
    );
}

#[test]
fn en_cabac_con_cip_un_si_junto_a_un_intra_4x4_usa_el_ctx_idx_inc_de_la_norma() {
    // IMAGEN_SI_TRAS_INXN con CIP, en CAVLC y en CABAC:
    // - MB0 y MB1, como en la prueba anterior: 130.
    // - MB2, I_NxN en DC: no tiene A y B es un SI, que no le da muestras: 128 (8-51).
    // - MB3, SI en Vertical: B es el SI MB1 y el macrobloque en curso es SI, así que copia su
    //   fila 15 (130) y sale 130. Su A es el I_NxN, intra y no SI, disponible, pero la Vertical
    //   no lo lee.
    // - En CABAC: el sufijo de mb_type de MB2 tiene ctxIdxInc 1 (B es un
    //   SI, no un I_NxN) y el prefijo de MB3, 1 (A es un I_NxN, no un SI; B es un SI). Si el
    //   decodificador no marcara los SI, o los contara mal, leería esos bins con otro contexto.
    exigir_si_cip_en_cavlc_y_cabac(
        &IMAGEN_SI_TRAS_INXN,
        [LUMA_SI, LUMA_SI, SIN_VECINOS, LUMA_SI],
    );
}
