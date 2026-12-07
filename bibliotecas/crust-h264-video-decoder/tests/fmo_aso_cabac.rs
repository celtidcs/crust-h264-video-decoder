//! Barrera de FMO y ASO con CABAC: el recorrido de macrobloques de un corte CABAC sigue
//! `NextMbAddress` (UIT-T H.264 08/2024, cláusula 7.3.4 y cláusula 8.2.2, ecuación 8-16), no `CurrMbAddr + 1`.
//!
//! Flujo sintético de 2×2 macrobloques, perfil Main:
//! - imagen IDR en CAVLC, sin grupos de cortes, con cuatro `I_PCM` de valores distintos (cláusula 8.3.5);
//! - imagen P en CABAC con dos grupos dispersos (mapa `[0, 1, 1, 0]`, ecuación 8-18) y un corte por
//!   grupo, en los que todos los macrobloques son `P_Skip`. Con todos los vecinos saltados o no
//!   disponibles, el vector predicho es nulo (cláusula 8.4.1.1) y la imagen P copia la IDR.
//!
//! El corte del grupo 0 lleva los macrobloques 0 y 3. Si el bucle avanzara a `CurrMbAddr + 1`,
//! decodificaría el 0 y el 1, y el corte del grupo 1 volvería a traer el 1: la imagen tendría un
//! macrobloque dos veces y otro sin decodificar.
//!
//! Los bins CABAC los escribe un codificador literal de la norma (cláusula 9.3.4, `comun/cabac.rs`), con
//! las tablas públicas de `crust_h264_common::cabac_tables` (tablas 9-12 a 9-13, 9-44 y 9-45). Solo hacen
//! falta dos elementos: `mb_skip_flag` (contextos 11–13, cláusula 9.3.3.1.1.1) y `end_of_slice_flag`
//! (bin de terminación, cláusula 9.3.3.2.2.3).

#[path = "comun/cabac.rs"]
mod cabac;

use cabac::Codificador;
use crust_h264_common::BitWriter;
use crust_h264_video_decoder::Decoder;

/// Cabecera NAL de un SPS: `nal_ref_idc` 3, `nal_unit_type` 7 (cláusula 7.3.1, tabla 7-1).
const NAL_SPS: u8 = 0x67;
/// Cabecera NAL de un PPS: `nal_ref_idc` 3, `nal_unit_type` 8.
const NAL_PPS: u8 = 0x68;
/// Cabecera NAL de un corte IDR: `nal_ref_idc` 3, `nal_unit_type` 5.
const NAL_IDR: u8 = 0x65;
/// Cabecera NAL de un corte no IDR de referencia: `nal_ref_idc` 2, `nal_unit_type` 1.
const NAL_CORTE: u8 = 0x41;
/// `profile_idc` del perfil Main (cláusula A.2.2).
const PERFIL_MAIN: u32 = 77;
/// `level_idc` 3.0.
const NIVEL_30: u32 = 30;
/// `pic_order_cnt_type` 2: orden de salida = orden de decodificación (cláusula 8.2.1.3).
const POC_TIPO_2: u32 = 2;
/// `slice_type` 7: corte I, todos los de la imagen I (tabla 7-6).
const CORTE_I: u32 = 7;
/// `slice_type` 5: corte P, todos los de la imagen P (tabla 7-6).
const CORTE_P: u32 = 5;
/// `slice_group_map_type` 1, grupos dispersos (cláusula 8.2.2.2).
const GRUPOS_DISPERSOS: u32 = 1;
/// `disable_deblocking_filter_idc` 1: sin filtro (cláusula 7.4.3).
const SIN_FILTRO: u32 = 1;
/// `mb_type` `I_PCM` en un corte I (tabla 7-11).
const MB_I_PCM: u32 = 25;
/// PPS CAVLC sin grupos de cortes (imagen IDR).
const PPS_CAVLC: u32 = 0;
/// PPS CABAC con dos grupos dispersos (imagen P).
const PPS_CABAC_FMO: u32 = 1;
/// `SliceQPY` de los cortes: 26 + `pic_init_qp_minus26` (0) + `slice_qp_delta` (0) (ec. 7-30).
const QP_CORTE: i32 = 26;
/// `cabac_init_idc` de los cortes P.
const CABAC_INIT_IDC: usize = 0;
/// `ctxIdx` de `mb_skip_flag` en cortes P con `ctxIdxInc` 0 (tabla 9-34): todos los vecinos
/// disponibles están saltados, así que `condTermFlagA` y `condTermFlagB` valen 0.
const CTX_MB_SKIP_P: usize = 11;
/// Macrobloques por fila y por columna.
const LADO_IMAGEN: u32 = 2;
/// Lado de un macrobloque de luma y de croma 4:2:0, en muestras.
const LADO_MB: usize = 16;
/// Véase [`LADO_MB`].
const LADO_MB_CROMA: usize = 8;
/// Valor de las muestras del `I_PCM` del macrobloque `addr`: distinto en cada uno.
const fn valor_pcm(addr: usize) -> u8 {
    40 * (addr as u8 + 1)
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

/// SPS Main de 2×2 macrobloques, solo cuadros (cláusula 7.3.2.1.1).
fn sps() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(PERFIL_MAIN, 8);
    w.write_bits(0, 8); // constraint_set0..5_flag y reserved_zero_2bits
    w.write_bits(NIVEL_30, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(POC_TIPO_2);
    w.write_ue(1); // max_num_ref_frames
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(LADO_IMAGEN - 1);
    w.write_ue(LADO_IMAGEN - 1);
    w.write_bit(true); // frame_mbs_only_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// PPS `id`: CAVLC sin grupos o CABAC con dos grupos dispersos (cláusula 7.3.2.2).
fn pps(id: u32) -> Vec<u8> {
    let cabac_fmo = id == PPS_CABAC_FMO;
    let mut w = BitWriter::new();
    w.write_ue(id);
    w.write_ue(0); // seq_parameter_set_id
    w.write_bit(cabac_fmo); // entropy_coding_mode_flag
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    if cabac_fmo {
        w.write_ue(1); // num_slice_groups_minus1
        w.write_ue(GRUPOS_DISPERSOS);
    } else {
        w.write_ue(0);
    }
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_bit(false); // weighted_pred_flag
    w.write_bits(0, 2); // weighted_bipred_idc
    w.write_se(0); // pic_init_qp_minus26
    w.write_se(0); // pic_init_qs_minus26
    w.write_se(0); // chroma_qp_index_offset
    w.write_bit(true); // deblocking_filter_control_present_flag
    w.write_bit(false); // constrained_intra_pred_flag
    w.write_bit(false); // redundant_pic_cnt_present_flag
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Corte IDR CAVLC con los cuatro `I_PCM` (cláusulas 7.3.3, 7.3.5).
fn corte_idr() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_I);
    w.write_ue(PPS_CAVLC);
    w.write_bits(0, 4); // frame_num
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    for addr in 0..(LADO_IMAGEN * LADO_IMAGEN) as usize {
        w.write_ue(MB_I_PCM);
        w.align_zero(); // pcm_alignment_zero_bit
        w.write_aligned_bytes(&[valor_pcm(addr); LADO_MB * LADO_MB]);
        w.write_aligned_bytes(&[valor_pcm(addr); 2 * LADO_MB_CROMA * LADO_MB_CROMA]);
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Corte P CABAC de la imagen 1 que empieza en `primer_mb` con `n_mbs` macrobloques `P_Skip`.
fn corte_p_saltado(primer_mb: u32, n_mbs: usize) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(primer_mb);
    w.write_ue(CORTE_P);
    w.write_ue(PPS_CABAC_FMO);
    w.write_bits(1, 4); // frame_num
    w.write_bit(false); // num_ref_idx_active_override_flag
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    w.write_ue(CABAC_INIT_IDC as u32);
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    // slice_group_change_cycle solo existe con los tipos 3 a 5 (cláusula 7.3.3).
    while w.bit_len() % 8 != 0 {
        w.write_bit(true); // cabac_alignment_one_bit
    }
    let mut cabac = Codificador::nuevo(QP_CORTE, CABAC_INIT_IDC + 1);
    for i in 0..n_mbs {
        cabac.decision(CTX_MB_SKIP_P, 1); // mb_skip_flag
        if i + 1 < n_mbs {
            cabac.terminacion_0(); // end_of_slice_flag = 0
        }
    }
    w.write_aligned_bytes(&cabac.terminar()); // end_of_slice_flag = 1, rbsp_stop_one_bit
    w.into_bytes()
}

/// Flujo con la IDR y la imagen P, con los cortes P en el orden de `primeros` (grupo de cada uno:
/// el del macrobloque 0 es el grupo 0, con 2 macrobloques; el del 1, el grupo 1, con 2).
fn flujo(primeros: &[u32]) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps());
    anadir_nal(&mut f, NAL_PPS, &pps(PPS_CAVLC));
    anadir_nal(&mut f, NAL_PPS, &pps(PPS_CABAC_FMO));
    anadir_nal(&mut f, NAL_IDR, &corte_idr());
    for &primero in primeros {
        anadir_nal(&mut f, NAL_CORTE, &corte_p_saltado(primero, 2));
    }
    f
}

/// Las dos imágenes deben ser iguales y llevar en cada macrobloque `valor_pcm(addr)`.
fn exigir_copia(f: &[u8]) {
    let imagenes = Decoder::new()
        .decode_stream(f)
        .expect("decodificar")
        .into_iter()
        .map(|f| f.into_bits8().expect("8 bits"))
        .collect::<Vec<_>>();
    assert_eq!(imagenes.len(), 2, "IDR y P");
    let lado = LADO_IMAGEN as usize;
    for (n, img) in imagenes.iter().enumerate() {
        for addr in 0..lado * lado {
            let (mx, my) = (addr % lado, addr / lado);
            let y = img.y[my * LADO_MB * img.width + mx * LADO_MB];
            let c = (my * LADO_MB_CROMA) * (lado * LADO_MB_CROMA) + mx * LADO_MB_CROMA;
            assert_eq!(y, valor_pcm(addr), "luma, imagen {n}, macrobloque {addr}");
            assert_eq!(
                img.u[c],
                valor_pcm(addr),
                "Cb, imagen {n}, macrobloque {addr}"
            );
            assert_eq!(
                img.v[c],
                valor_pcm(addr),
                "Cr, imagen {n}, macrobloque {addr}"
            );
        }
    }
    assert_eq!(
        imagenes[0], imagenes[1],
        "P_Skip con vector nulo copia la IDR"
    );
}

#[test]
fn cabac_con_grupos_dispersos_recorre_cada_corte_por_next_mb_address() {
    exigir_copia(&flujo(&[0, 1]));
}

#[test]
fn cabac_con_grupos_dispersos_y_cortes_en_orden_inverso() {
    exigir_copia(&flujo(&[1, 0]));
}
