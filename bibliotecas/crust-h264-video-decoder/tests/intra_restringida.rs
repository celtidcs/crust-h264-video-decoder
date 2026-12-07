//! Barreras de la predicción intra restringida (`constrained_intra_pred_flag` 1) con vecinos inter,
//! fuera de MBAFF y en CAVLC (UIT-T H.264 08/2024, cláusula 8.3.1). La salida se calcula a mano desde la
//! norma.
//!
//! Todos los casos son una imagen IDR de 2 × 2 `I_PCM` con luma [`LUMA_REFERENCIA`] seguida de una
//! imagen P (perfil Baseline o, con `Intra_8x8`, High; sin filtro de desbloqueo), en uno o dos
//! cortes, que mezcla:
//! - `P_L0_16x16` con vector cero y sin residuo, que copian la referencia (100);
//! - `I_PCM` con una rampa de luma;
//! - un `I_4x4` o un `I_8x8` sin residuo con los modos que dicta cada caso.
//!
//! Con `constrained_intra_pred_flag` 1, un vecino inter no da muestras al intra (cláusula 8.3.1.2 y
//! cláusula 8.3.2.2) y fuerza el modo predicho DC (`dcPredModePredictedFlag` 1,
//! cláusula 8.3.1.1). Sin esa regla, un inter daría el modo 2 a `Min()` (no es
//! `Intra_4x4`), que con el otro vecino en Vertical u Horizontal ya no sale DC.

#[path = "comun/intra4x4.rs"]
mod intra4x4;

use crust_h264_common::cavlc::{write_cbp_inter, write_cbp_intra};
use crust_h264_common::BitWriter;
use crust_h264_video_decoder::Decoder;
use intra4x4::{diagonal_abajo_izquierda, sin_arriba_derecha};

/// Cabecera NAL de un SPS (`nal_ref_idc` 3, tabla 7-1).
const NAL_SPS: u8 = 0x67;
/// Cabecera NAL de un PPS.
const NAL_PPS: u8 = 0x68;
/// Cabecera NAL de un corte IDR.
const NAL_IDR: u8 = 0x65;
/// Cabecera NAL de un corte no IDR de referencia.
const NAL_CORTE: u8 = 0x61;
/// `profile_idc` del perfil Baseline (cláusula A.2.1).
const PERFIL_BASELINE: u32 = 66;
/// `profile_idc` del perfil High (cláusula A.2.4), el primero que admite `transform_8x8_mode_flag`.
const PERFIL_HIGH: u32 = 100;
/// `chroma_format_idc` 1: 4:2:0 (tabla 6-1).
const CROMA_420: u32 = 1;
/// `level_idc` 3.0.
const NIVEL_30: u32 = 30;
/// `pic_order_cnt_type` 2 (cláusula 8.2.1.3).
const POC_TIPO_2: u32 = 2;
/// `slice_type` 7: todos los cortes de la imagen son I (tabla 7-6).
const CORTE_I: u32 = 7;
/// `slice_type` 5: todos los cortes de la imagen son P.
const CORTE_P: u32 = 5;
/// `disable_deblocking_filter_idc` 1: sin filtro (cláusula 7.4.3).
const SIN_FILTRO: u32 = 1;
/// `mb_type` `I_PCM` en un corte I (tabla 7-11).
const MB_I_PCM: u32 = 25;
/// Desplazamiento de los `mb_type` intra en un corte P (tabla 7-13: los intra siguen a los 5 P).
const INTRA_EN_P: u32 = 5;
/// `mb_type` `I_NxN` (tabla 7-11).
const MB_I_NXN: u32 = 0;
/// `mb_type` `P_L0_16x16` (tabla 7-13).
const MB_P_16X16: u32 = 0;
/// Muestras de luma de un `I_PCM` 4:2:0.
const MUESTRAS_LUMA: usize = 256;
/// Muestras de croma de un `I_PCM` 4:2:0.
const MUESTRAS_CROMA: usize = 128;
/// Lado de un macrobloque de luma.
const LADO_MB: usize = 16;
/// Ancho (y alto) de la imagen: 2 macrobloques.
const LADO_IMAGEN: usize = 2 * LADO_MB;
/// Luma de los `I_PCM` de la referencia, que copian los `P_L0_16x16`.
const LUMA_REFERENCIA: u8 = 100;
/// Croma de todos los macrobloques.
const CROMA_PLANA: u8 = 128;
/// `rem_intra4x4_pred_mode` que da Vertical (0) con el modo predicho DC (2): 0 < 2, el modo es el
/// propio `rem`.
const REM_VERTICAL: u32 = 0;
/// `rem_intra4x4_pred_mode` que da Horizontal (1) con el modo predicho DC (2).
const REM_HORIZONTAL: u32 = 1;
/// `rem_intra4x4_pred_mode` que da `Intra_4x4_Diagonal_Down_Left` (3) con el modo predicho DC
/// (2): 3 ≥ 2, el modo es `rem + 1`.
const REM_DIAGONAL_ABAJO_IZQUIERDA: u32 = 2;
/// Bloques 4×4 de luma de un macrobloque.
const BLOQUES_4X4: usize = 16;
/// Bloques 8×8 de luma de un macrobloque.
const BLOQUES_8X8: usize = 4;
/// `rem_intra8x8_pred_mode` que da `Intra_8x8_Vertical` (0) con el modo predicho DC (2).
const REM_VERTICAL_8X8: u32 = 0;

/// Media de 40, 50, 60 y 70 por 8-49 y 8-50: (220 + 2) >> 2.
const DC_RAMPA: u8 = 55;

/// Luma de la columna (o fila) `i` de los `I_PCM` en rampa: 40, 50, ..., 190.
fn rampa(i: usize) -> u8 {
    /// Valor de la posición 0 y paso entre posiciones.
    const INICIO: usize = 40;
    const PASO: usize = 10;
    u8::try_from(INICIO + PASO * i).expect("luma de 8 bits")
}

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

/// Perfil de los flujos: Baseline para `I_4x4`; High, con `transform_8x8_mode_flag` 1, para
/// `I_8x8`.
#[derive(Clone, Copy)]
enum Perfil {
    Baseline,
    High,
}

/// SPS de 2 × 2 macrobloques del `perfil` (en High, 4:2:0 de 8 bits sin matrices).
fn sps(perfil: Perfil) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(
        match perfil {
            Perfil::Baseline => PERFIL_BASELINE,
            Perfil::High => PERFIL_HIGH,
        },
        8,
    );
    w.write_bits(0, 8);
    w.write_bits(NIVEL_30, 8);
    w.write_ue(0); // seq_parameter_set_id
    if let Perfil::High = perfil {
        w.write_ue(CROMA_420);
        w.write_ue(0); // bit_depth_luma_minus8
        w.write_ue(0); // bit_depth_chroma_minus8
        w.write_bit(false); // qpprime_y_zero_transform_bypass_flag
        w.write_bit(false); // seq_scaling_matrix_present_flag
    }
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(POC_TIPO_2);
    w.write_ue(1); // max_num_ref_frames
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(1); // pic_width_in_mbs_minus1
    w.write_ue(1); // pic_height_in_map_units_minus1
    w.write_bit(true); // frame_mbs_only_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    cerrar(w)
}

/// PPS CAVLC con `constrained_intra_pred_flag` 1; en High, con `transform_8x8_mode_flag` 1.
fn pps(perfil: Perfil) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // pic_parameter_set_id
    w.write_ue(0); // seq_parameter_set_id
    w.write_bit(false); // entropy_coding_mode_flag
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    w.write_ue(0); // num_slice_groups_minus1
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_bit(false); // weighted_pred_flag
    w.write_bits(0, 2); // weighted_bipred_idc
    w.write_se(0); // pic_init_qp_minus26
    w.write_se(0); // pic_init_qs_minus26
    w.write_se(0); // chroma_qp_index_offset
    w.write_bit(true); // deblocking_filter_control_present_flag
    w.write_bit(true); // constrained_intra_pred_flag
    w.write_bit(false); // redundant_pic_cnt_present_flag
    if let Perfil::High = perfil {
        w.write_bit(true); // transform_8x8_mode_flag
        w.write_bit(false); // pic_scaling_matrix_present_flag
        w.write_se(0); // second_chroma_qp_index_offset
    }
    cerrar(w)
}

/// Escribe un `I_PCM` (con su `mb_type` ya escrito) con la luma `luma(x, y)`.
fn pcm(w: &mut BitWriter, luma: fn(usize, usize) -> u8) {
    w.align_zero();
    let muestras: Vec<u8> = (0..MUESTRAS_LUMA)
        .map(|i| luma(i % LADO_MB, i / LADO_MB))
        .collect();
    w.write_aligned_bytes(&muestras);
    w.write_aligned_bytes(&[CROMA_PLANA; MUESTRAS_CROMA]);
}

/// Macrobloque de la imagen P de los casos.
#[derive(Clone, Copy)]
enum Mb {
    /// `P_L0_16x16` con vector cero y sin residuo.
    Inter,
    /// `I_PCM` con la luma `(x, y) -> muestra`.
    Pcm(fn(usize, usize) -> u8),
    /// `I_4x4` sin residuo y croma DC: los bloques de `rems` (índice de cláusula 6.4.3,
    /// `rem_intra4x4_pred_mode`) con ese `rem` y los demás con el modo predicho.
    INxN(&'static [(usize, u32)]),
    /// `I_8x8` sin residuo y croma DC: los bloques 8×8 de la lista (índice, `rem_intra8x8_pred_mode`)
    /// con ese `rem` y los demás con el modo predicho.
    I8x8(&'static [(usize, u32)]),
}

/// Escribe los indicadores de modo de `n` bloques: los de `rems` con su `rem` y los demás con
/// el modo predicho (`prev_intra4x4_pred_mode_flag` o `prev_intra8x8_pred_mode_flag`).
fn modos(w: &mut BitWriter, n: usize, rems: &[(usize, u32)]) {
    for blk in 0..n {
        match rems.iter().find(|&&(b, _)| b == blk) {
            Some(&(_, rem)) => {
                w.write_bit(false); // prev_intra_pred_mode_flag
                w.write_bits(rem, 3);
            }
            None => w.write_bit(true), // prev_intra_pred_mode_flag
        }
    }
}

/// La imagen IDR de referencia y una imagen P de 2 × 2 en Baseline con los macrobloques `mbs`
/// en orden de barrido, en un solo corte.
fn flujo(mbs: [Mb; 4]) -> Vec<u8> {
    flujo_de(Perfil::Baseline, mbs, &[0])
}

/// Como [`flujo`], del `perfil` dado y con un corte P que empieza en cada macrobloque de
/// `inicios` (el primero, 0).
fn flujo_de(perfil: Perfil, mbs: [Mb; 4], inicios: &[usize]) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(perfil));
    anadir_nal(&mut f, NAL_PPS, &pps(perfil));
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
    for _ in 0..4 {
        w.write_ue(MB_I_PCM);
        pcm(&mut w, |_, _| LUMA_REFERENCIA);
    }
    anadir_nal(&mut f, NAL_IDR, &cerrar(w));
    for (k, &inicio) in inicios.iter().enumerate() {
        let fin = inicios.get(k + 1).copied().unwrap_or(mbs.len());
        anadir_nal(&mut f, NAL_CORTE, &corte_p(inicio, &mbs[inicio..fin]));
    }
    f
}

/// Corte P de la imagen 1 que empieza en el macrobloque `inicio` con los macrobloques `mbs`.
fn corte_p(inicio: usize, mbs: &[Mb]) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(u32::try_from(inicio).expect("macrobloque")); // first_mb_in_slice
    w.write_ue(CORTE_P);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(1, 4); // frame_num
    w.write_bit(false); // num_ref_idx_active_override_flag
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    for &mb in mbs {
        w.write_ue(0); // mb_skip_run
        match mb {
            Mb::Inter => {
                w.write_ue(MB_P_16X16);
                w.write_se(0); // mvd_l0 x
                w.write_se(0); // mvd_l0 y
                write_cbp_inter(&mut w, 0);
            }
            Mb::Pcm(luma) => {
                w.write_ue(INTRA_EN_P + MB_I_PCM);
                pcm(&mut w, luma);
            }
            Mb::INxN(rems) => {
                w.write_ue(INTRA_EN_P + MB_I_NXN);
                modos(&mut w, BLOQUES_4X4, rems);
                w.write_ue(0); // intra_chroma_pred_mode: DC
                write_cbp_intra(&mut w, 0);
            }
            Mb::I8x8(rems) => {
                w.write_ue(INTRA_EN_P + MB_I_NXN);
                w.write_bit(true); // transform_size_8x8_flag
                modos(&mut w, BLOQUES_8X8, rems);
                w.write_ue(0); // intra_chroma_pred_mode: DC
                write_cbp_intra(&mut w, 0);
            }
        }
    }
    cerrar(w)
}

/// Luma de la imagen P (la segunda) del flujo, con su croma ya comprobada: [`CROMA_PLANA`].
fn luma_p(f: &[u8]) -> Vec<u8> {
    let imagenes = Decoder::new().decode_stream(f).expect("decodificar");
    assert_eq!(imagenes.len(), 2);
    let img = imagenes
        .into_iter()
        .nth(1)
        .expect("imagen P")
        .into_bits8()
        .expect("8 bits");
    let croma_plana = img.u.iter().chain(&img.v).all(|&m| m == CROMA_PLANA);
    assert!(croma_plana, "croma");
    assert_eq!(img.y.len(), LADO_IMAGEN * LADO_IMAGEN);
    img.y
}

/// Exige que la luma `luma` valga `esperado(x, y)` en toda la imagen.
fn exigir(luma: &[u8], esperado: impl Fn(usize, usize) -> u8) {
    for (i, &m) in luma.iter().enumerate() {
        let (x, y) = (i % LADO_IMAGEN, i / LADO_IMAGEN);
        assert_eq!(m, esperado(x, y), "luma en ({x}, {y})");
    }
}

#[test]
fn con_cip_un_inter_a_la_izquierda_fuerza_el_modo_predicho_dc() {
    // Imagen P: inter | I_PCM (cada columna x vale rampa(x)) / inter | I_4x4.
    // I_4x4:
    // - Bloque 0: A inter, así que predice 2, y rem 0 da Vertical: copia rampa(0..3).
    // - Bloques 2, 8 y 10 (columna 0): A inter, predicen DC. Sin izquierda (inter con CIP) y con
    //   la fila de encima 40, 50, 60, 70 (o la de un DC anterior), salen DC_RAMPA.
    // - Los demás tienen B en Vertical (o en el I_PCM, 2) y A dentro del macrobloque: min = 0,
    //   Vertical (B en un DC y A en Vertical también da 0).
    // Si el inter diera el modo 2 en vez de forzar DC, el bloque 2 predeciría min(2, 0) = 0 y
    // copiaría la rampa.
    let luma = luma_p(&flujo([
        Mb::Inter,
        Mb::Pcm(|x, _| rampa(x)),
        Mb::Inter,
        Mb::INxN(&[(0, REM_VERTICAL)]),
    ]));
    exigir(&luma, |x, y| {
        let (xl, yl) = (x % LADO_MB, y % LADO_MB);
        match (x < LADO_MB, y < LADO_MB) {
            (true, _) => LUMA_REFERENCIA,
            (false, true) => rampa(xl),
            (false, false) if xl < 4 && yl >= 4 => DC_RAMPA,
            (false, false) => rampa(xl),
        }
    });
}

#[test]
fn con_cip_un_inter_encima_fuerza_el_modo_predicho_dc() {
    // Imagen P: inter | inter / I_PCM (cada fila y vale rampa(y)) | I_4x4.
    // I_4x4:
    // - Bloque 0: B inter, predice 2, y rem 1 da Horizontal: copia rampa(0..3).
    // - Bloques 1, 4 y 5 (fila 0): B inter, predicen DC. Sin arriba (inter con CIP) y con la
    //   columna de la izquierda 40, 50, 60, 70 (o la de un DC anterior), salen DC_RAMPA.
    // - Los demás tienen A en Horizontal (o en el I_PCM, 2) y B dentro del macrobloque: min = 1,
    //   Horizontal.
    // Si el inter diera el modo 2 en vez de forzar DC, el bloque 1 predeciría min(1, 2) = 1 y
    // copiaría la rampa.
    let luma = luma_p(&flujo([
        Mb::Inter,
        Mb::Inter,
        Mb::Pcm(|_, y| rampa(y)),
        Mb::INxN(&[(0, REM_HORIZONTAL)]),
    ]));
    exigir(&luma, |x, y| {
        let (xl, yl) = (x % LADO_MB, y % LADO_MB);
        match (x < LADO_MB, y < LADO_MB) {
            (_, true) => LUMA_REFERENCIA,
            (true, false) => rampa(yl),
            (false, false) if yl < 4 && xl >= 4 => DC_RAMPA,
            (false, false) => rampa(yl),
        }
    });
}

#[test]
fn con_cip_un_inter_arriba_a_la_derecha_no_da_muestras() {
    // Imagen P: I_PCM (cada columna x vale rampa(x)) | inter / I_4x4 | inter.
    // El bloque 5 del I_4x4 (columnas 12-15, filas 16-19) va en Diagonal_Down_Left (modo
    // predicho 2, rem 2). Arriba tiene la fila 15 del I_PCM, 160, 170, 180, 190; arriba a la
    // derecha, el inter, que con CIP no está disponible: se sustituye
    // por p[3, -1] = 190. Si se tomara del inter, valdría 100.
    let luma = luma_p(&flujo([
        Mb::Pcm(|x, _| rampa(x)),
        Mb::Inter,
        Mb::INxN(&[(5, REM_DIAGONAL_ABAJO_IZQUIERDA)]),
        Mb::Inter,
    ]));
    let arriba = [rampa(12), rampa(13), rampa(14), rampa(15)];
    let esperado = diagonal_abajo_izquierda(sin_arriba_derecha(arriba));
    for (y, fila) in esperado.iter().enumerate() {
        for (x, &m) in fila.iter().enumerate() {
            let (xi, yi) = (12 + x, LADO_MB + y);
            assert_eq!(luma[yi * LADO_IMAGEN + xi], m, "luma en ({xi}, {yi})");
        }
    }
}

/// Predicción `Intra_8x8_Vertical` de un bloque con la fila `p[0..16, -1]` (ya sustituida, norma
/// UIT-T H.264) y la esquina `p[-1, -1]` si está disponible: el filtro de las muestras de referencia
/// (8-78 a 8-81) y luego `pred8x8L[x, y] = p'[x, -1]` (8-89), como
/// `[y][x]`.
fn vertical_8x8(p: [u8; 16], esquina: Option<u8>) -> [[u8; 8]; 8] {
    let p = p.map(u32::from);
    let filtrada = |x: usize| -> u8 {
        let v = match (x, esquina) {
            (0, Some(e)) => (u32::from(e) + 2 * p[0] + p[1] + 2) >> 2,
            (0, None) => (3 * p[0] + p[1] + 2) >> 2,
            _ => (p[x - 1] + 2 * p[x] + p[x + 1] + 2) >> 2,
        };
        u8::try_from(v).expect("8 bits")
    };
    [core::array::from_fn(filtrada); 8]
}

/// Exige que el bloque 8×8 de la imagen con su esquina en `(x0, y0)` valga `esperado`.
fn exigir_bloque_8x8(luma: &[u8], (x0, y0): (usize, usize), esperado: &[[u8; 8]; 8]) {
    for (y, fila) in esperado.iter().enumerate() {
        for (x, &m) in fila.iter().enumerate() {
            let (xi, yi) = (x0 + x, y0 + y);
            assert_eq!(luma[yi * LADO_IMAGEN + xi], m, "luma en ({xi}, {yi})");
        }
    }
}

#[test]
fn con_cip_un_inter_arriba_a_la_derecha_no_da_muestras_a_un_8x8() {
    // High. Imagen P: I_PCM (cada columna x vale rampa(x)) | inter / I_8x8 | inter.
    // El 8×8 número 1 del I_8x8 (columnas 8-15, filas 16-23) va en Vertical (modo predicho 2,
    // rem 0). Arriba, la fila 15 del I_PCM: rampa(8..15); arriba a la derecha, el inter, que
    // con CIP no está disponible (cláusula 8.3.2.2): se sustituye por p[7, -1]
    // . La esquina es rampa(7), del I_PCM. Tras el filtro, la columna 7 vale
    // (180 + 2 · 190 + 190 + 2) >> 2 = 188; si la fila de arriba a la derecha fuera la del inter
    // (100), valdría 165. Los otros tres 8×8 van con su modo predicho.
    let luma = luma_p(&flujo_de(
        Perfil::High,
        [
            Mb::Pcm(|x, _| rampa(x)),
            Mb::Inter,
            Mb::I8x8(&[(1, REM_VERTICAL_8X8)]),
            Mb::Inter,
        ],
        &[0],
    ));
    let mut p = [rampa(15); 16];
    for (x, m) in p.iter_mut().take(8).enumerate() {
        *m = rampa(8 + x);
    }
    let esperado = vertical_8x8(p, Some(rampa(7)));
    exigir_bloque_8x8(&luma, (8, LADO_MB), &esperado);
}

#[test]
fn con_cip_un_inter_en_la_esquina_no_da_muestras_a_un_8x8() {
    // High. Imagen P: inter | I_PCM (columna x: rampa(x)) / I_PCM (100) | I_8x8.
    // El 8×8 número 0 del I_8x8 va en Vertical (modo predicho min(2, 2) = 2, rem 0). Arriba y
    // arriba a la derecha, la fila 15 del I_PCM de encima: rampa(0..15). La esquina es del
    // inter: con CIP no está disponible, así que p'[0, -1] sale por 8-79,
    // (3 · 40 + 50 + 2) >> 2 = 43. Con la esquina del inter (100), saldría por 8-78, 58.
    let luma = luma_p(&flujo_de(
        Perfil::High,
        [
            Mb::Inter,
            Mb::Pcm(|x, _| rampa(x)),
            Mb::Pcm(|_, _| LUMA_REFERENCIA),
            Mb::I8x8(&[(0, REM_VERTICAL_8X8)]),
        ],
        &[0],
    ));
    let esperado = vertical_8x8(core::array::from_fn(rampa), None);
    exigir_bloque_8x8(&luma, (LADO_MB, LADO_MB), &esperado);
}

#[test]
fn la_esquina_de_otro_corte_no_da_muestras_a_un_8x8() {
    // High, dos cortes P: el primero es el macrobloque 0 (I_PCM, 100) y el segundo, 1 (I_PCM,
    // columna x: rampa(x)), 2 (I_PCM, 100) y 3 (I_8x8). El 8×8 número 0 del 3 tiene arriba, a
    // la izquierda y arriba a la derecha macrobloques de su corte, pero la esquina es del 0, de
    // otro corte: no está disponible (cláusula 6.4.1) y p'[0, -1] sale por 8-79,
    // 43, como en el caso anterior. Con la esquina (100), saldría 58.
    let luma = luma_p(&flujo_de(
        Perfil::High,
        [
            Mb::Pcm(|_, _| LUMA_REFERENCIA),
            Mb::Pcm(|x, _| rampa(x)),
            Mb::Pcm(|_, _| LUMA_REFERENCIA),
            Mb::I8x8(&[(0, REM_VERTICAL_8X8)]),
        ],
        &[0, 1],
    ));
    let esperado = vertical_8x8(core::array::from_fn(rampa), None);
    exigir_bloque_8x8(&luma, (LADO_MB, LADO_MB), &esperado);
}
