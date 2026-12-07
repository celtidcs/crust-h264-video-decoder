//! Barrera de FMO y ASO: grupos de cortes (FMO) y cortes fuera de orden (ASO).
//!
//! Flujos sintéticos mínimos, escritos aquí, de perfil Baseline (que admite FMO y ASO; UIT-T
//! H.264 08/2024, cláusula A.2.1). Solo usan dos clases de macrobloque cuya salida se conoce sin
//! decodificador de referencia:
//! - `I_PCM` (mb_type 25), que copia sus muestras tal cual (cláusula 8.3.5);
//! - `I_16x16` con predicción DC y sin residuo (mb_type 3, tabla 7-11), cuya salida es la media
//!   de los vecinos disponibles o 128 si no hay ninguno (cláusula 8.3.3.3 y cláusula 8.3.4.1).
//!
//! El filtro de desbloqueo va desactivado (`disable_deblocking_filter_idc` = 1) para que la
//! salida sea solo la reconstrucción. Así, un `I_16x16` sale a 128 si y solo si el decodificador
//! da por no disponibles sus vecinos de otro corte (cláusula 6.4.1); si los diera por disponibles,
//! saldría a 200, el valor de los `I_PCM` vecinos.

#[path = "comun/intra4x4.rs"]
mod intra4x4;

use crust_h264_common::cavlc::write_cbp_intra;
use crust_h264_common::BitWriter;
use crust_h264_video_decoder::{DecodeError, Decoder};
use intra4x4::{diagonal_abajo_izquierda, sin_arriba_derecha};

/// Cabecera NAL de un SPS: `nal_ref_idc` 3, `nal_unit_type` 7 (cláusula 7.3.1, tabla 7-1).
const NAL_SPS: u8 = 0x67;
/// Cabecera NAL de un PPS: `nal_ref_idc` 3, `nal_unit_type` 8.
const NAL_PPS: u8 = 0x68;
/// Cabecera NAL de un corte IDR: `nal_ref_idc` 3, `nal_unit_type` 5.
const NAL_IDR: u8 = 0x65;
/// `profile_idc` del perfil Baseline (cláusula A.2.1).
const PERFIL_BASELINE: u32 = 66;
/// `level_idc` 3.0: de sobra para imágenes de 2×2 macrobloques.
const NIVEL_30: u32 = 30;
/// `pic_order_cnt_type` 2: el orden de salida es el de decodificación y el corte no lleva campos
/// de POC (cláusula 8.2.1.3).
const POC_TIPO_2: u32 = 2;
/// `slice_type` 7: todos los cortes de la imagen son I (tabla 7-6).
const CORTE_I: u32 = 7;
/// `slice_group_map_type` 1, grupos dispersos (cláusula 8.2.2.2).
const GRUPOS_DISPERSOS: u32 = 1;
/// `disable_deblocking_filter_idc` 1: sin filtro (cláusula 7.4.3).
const SIN_FILTRO: u32 = 1;
/// `mb_type` `I_16x16_2_0_0`: predicción DC, sin croma ni AC codificados (tabla 7-11).
const MB_I16X16_DC: u32 = 3;
/// `mb_type` `I_PCM` (tabla 7-11).
const MB_I_PCM: u32 = 25;
/// `intra_chroma_pred_mode` 0: predicción DC (tabla 7-16).
const CROMA_DC: u32 = 0;
/// Valor de todas las muestras de los `I_PCM` de estas pruebas.
const MUESTRA_PCM: u8 = 200;
/// Predicción sin vecinos disponibles: `1 << (BitDepth − 1)` (cláusula 8.3.3.3 y cláusula 8.3.4.1).
const SIN_VECINOS: u8 = 128;
/// Lado de un macrobloque de luma, en muestras.
const LADO_MB: usize = 16;
/// Lado de un macrobloque de croma 4:2:0, en muestras.
const LADO_MB_CROMA: usize = 8;

/// Clase de macrobloque de las pruebas.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mb {
    /// `I_PCM` con todas sus muestras a [`MUESTRA_PCM`].
    Pcm,
    /// `I_16x16` DC sin residuo.
    Dc,
    /// `I_PCM` con la luma de cada columna `x` a [`rampa`]`(x)` y la croma a [`MUESTRA_PCM`].
    PcmRampa,
    /// `I_4x4` sin residuo y croma DC: el bloque 5 en `Intra_4x4_Diagonal_Down_Left` y los
    /// demás con el modo predicho.
    I4x4Diagonal5,
}

/// Grupos de cortes del PPS (cláusula 7.3.2.2).
#[derive(Clone, Copy)]
enum Grupos {
    /// Un solo grupo.
    Uno,
    /// Dos grupos dispersos.
    Dispersos,
    /// Dos grupos con el mapa explícito dado, una entrada por macrobloque.
    Explicitos(&'static [u32]),
}

/// `mb_type` `I_NxN` (tabla 7-11).
const MB_I_NXN: u32 = 0;
/// Bloque de cláusula 6.4.3 del `I_4x4` que va en `Intra_4x4_Diagonal_Down_Left`: el 5, (3, 0), cuyas
/// muestras de arriba a la derecha son del macrobloque de arriba a la derecha.
const BLOQUE_DIAGONAL: usize = 5;
/// `rem_intra4x4_pred_mode` que da `Intra_4x4_Diagonal_Down_Left` (3) con el modo predicho DC
/// (2): 3 ≥ 2, el modo es `rem + 1`.
const REM_DIAGONAL_ABAJO_IZQUIERDA: u32 = 2;

/// Luma de la columna `x` de un [`Mb::PcmRampa`]: 40, 50, ..., 190.
fn rampa(x: usize) -> u8 {
    /// Valor de la columna 0 y paso entre columnas.
    const INICIO: usize = 40;
    const PASO: usize = 10;
    u8::try_from(INICIO + PASO * x).expect("luma de 8 bits")
}

/// Añade a `flujo` un NAL con código de inicio, su `cabecera` y `rbsp` con los bytes de
/// prevención de emulación (cláusula 7.4.1.1).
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

/// SPS Baseline de `ancho` × `alto` macrobloques, solo cuadros, sin recorte (cláusula 7.3.2.1.1).
fn sps(ancho: u32, alto: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(PERFIL_BASELINE, 8);
    w.write_bits(0, 8); // constraint_set0..5_flag y reserved_zero_2bits
    w.write_bits(NIVEL_30, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(POC_TIPO_2);
    w.write_ue(1); // max_num_ref_frames
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(ancho - 1);
    w.write_ue(alto - 1);
    w.write_bit(true); // frame_mbs_only_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// PPS CAVLC con control del filtro y los `grupos` de cortes dados (cláusula 7.3.2.2).
fn pps(grupos: Grupos) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // pic_parameter_set_id
    w.write_ue(0); // seq_parameter_set_id
    w.write_bit(false); // entropy_coding_mode_flag
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    match grupos {
        Grupos::Uno => w.write_ue(0), // num_slice_groups_minus1
        Grupos::Dispersos => {
            w.write_ue(1); // num_slice_groups_minus1
            w.write_ue(GRUPOS_DISPERSOS);
        }
        Grupos::Explicitos(mapa) => {
            w.write_ue(1); // num_slice_groups_minus1
            w.write_ue(MAPA_EXPLICITO);
            w.write_ue(u32::try_from(mapa.len() - 1).expect("mapa")); // pic_size_in_map_units_minus1
            for &g in mapa {
                w.write_bits(g, 1); // slice_group_id: Ceil(Log2(2)) = 1 bit
            }
        }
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

/// Corte IDR (de la imagen IDR 0) que empieza en `primer_mb` con los macrobloques `mbs`, en el
/// orden de `NextMbAddress` (cláusula 7.3.3 y cláusula 7.3.4).
fn corte(primer_mb: u32, mbs: &[Mb]) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(primer_mb);
    w.write_ue(CORTE_I);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(0, 4); // frame_num
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    for &mb in mbs {
        match mb {
            Mb::Pcm => {
                w.write_ue(MB_I_PCM);
                w.align_zero(); // pcm_alignment_zero_bit
                w.write_aligned_bytes(&[MUESTRA_PCM; LADO_MB * LADO_MB]);
                w.write_aligned_bytes(&[MUESTRA_PCM; 2 * LADO_MB_CROMA * LADO_MB_CROMA]);
            }
            Mb::Dc => {
                w.write_ue(MB_I16X16_DC);
                w.write_ue(CROMA_DC);
                w.write_se(0); // mb_qp_delta
                               // Intra16x16DCLevel sin coeficientes: coeff_token con nC = 0 es «1» (tabla 9-5).
                w.write_bit(true);
            }
            Mb::PcmRampa => {
                w.write_ue(MB_I_PCM);
                w.align_zero(); // pcm_alignment_zero_bit
                let luma: Vec<u8> = (0..LADO_MB * LADO_MB).map(|i| rampa(i % LADO_MB)).collect();
                w.write_aligned_bytes(&luma);
                w.write_aligned_bytes(&[MUESTRA_PCM; 2 * LADO_MB_CROMA * LADO_MB_CROMA]);
            }
            Mb::I4x4Diagonal5 => {
                w.write_ue(MB_I_NXN);
                for blk in 0..16 {
                    let diagonal = blk == BLOQUE_DIAGONAL;
                    w.write_bit(!diagonal); // prev_intra4x4_pred_mode_flag
                    if diagonal {
                        w.write_bits(REM_DIAGONAL_ABAJO_IZQUIERDA, 3);
                    }
                }
                w.write_ue(CROMA_DC);
                write_cbp_intra(&mut w, 0);
            }
        }
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Flujo con SPS, PPS y los `cortes` dados (`(primer_mb, macrobloques)`), en ese orden.
fn flujo(ancho: u32, alto: u32, grupos: Grupos, cortes: &[(u32, &[Mb])]) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps(ancho, alto));
    anadir_nal(&mut f, NAL_PPS, &pps(grupos));
    for &(primer_mb, mbs) in cortes {
        anadir_nal(&mut f, NAL_IDR, &corte(primer_mb, mbs));
    }
    f
}

/// Comprueba que la única imagen decodificada de `f` tiene, en cada macrobloque `addr` (orden de
/// barrido, `ancho` macrobloques por fila), las muestras de luma y croma que da `valor(addr)`.
fn exigir_imagen(f: &[u8], ancho: usize, alto: usize, valor: impl Fn(usize) -> u8) {
    let imagenes = Decoder::new()
        .decode_stream(f)
        .expect("decodificar")
        .into_iter()
        .map(|f| f.into_bits8().expect("8 bits"))
        .collect::<Vec<_>>();
    assert_eq!(imagenes.len(), 1, "una sola imagen");
    let img = &imagenes[0];
    assert_eq!((img.width, img.height), (ancho * LADO_MB, alto * LADO_MB));
    let ancho_croma = ancho * LADO_MB_CROMA;
    for addr in 0..ancho * alto {
        let (mx, my) = (addr % ancho, addr / ancho);
        let esperado = valor(addr);
        for y in 0..LADO_MB {
            for x in 0..LADO_MB {
                let m = img.y[(my * LADO_MB + y) * img.width + mx * LADO_MB + x];
                assert_eq!(m, esperado, "luma del macrobloque {addr} en ({x}, {y})");
            }
        }
        for y in 0..LADO_MB_CROMA {
            for x in 0..LADO_MB_CROMA {
                let i = (my * LADO_MB_CROMA + y) * ancho_croma + mx * LADO_MB_CROMA + x;
                assert_eq!(img.u[i], esperado, "Cb del macrobloque {addr}");
                assert_eq!(img.v[i], esperado, "Cr del macrobloque {addr}");
            }
        }
    }
}

/// Imagen de 2×2 con dos grupos dispersos: el mapa (ecuación 8-18) es `[0, 1, 1, 0]`. El grupo 0
/// (macrobloques 0 y 3) va en `I_16x16` DC y el 1 (macrobloques 1 y 2) en `I_PCM`. Los vecinos
/// izquierdo y superior del macrobloque 3 son el 2 y el 1, de otro corte: no están disponibles y
/// el 3 sale a 128. Por dirección (el 3 está tras el primer macrobloque de su corte, el 0) se
/// darían por disponibles y saldría a 200, o a basura si aún no se han decodificado.
fn valor_disperso(addr: usize) -> u8 {
    if addr == 0 || addr == 3 {
        SIN_VECINOS
    } else {
        MUESTRA_PCM
    }
}

#[test]
fn fmo_disperso_no_usa_vecinos_de_otro_grupo_decodificados_antes() {
    // Primero el grupo 1 (ASO: el primer corte empieza en el macrobloque 1), luego el 0.
    let f = flujo(
        2,
        2,
        Grupos::Dispersos,
        &[(1, &[Mb::Pcm, Mb::Pcm]), (0, &[Mb::Dc, Mb::Dc])],
    );
    exigir_imagen(&f, 2, 2, valor_disperso);
}

#[test]
fn fmo_disperso_no_usa_vecinos_de_otro_grupo_aun_sin_decodificar() {
    // Primero el grupo 0: al decodificar el macrobloque 3, el 1 y el 2 aún no existen.
    let f = flujo(
        2,
        2,
        Grupos::Dispersos,
        &[(0, &[Mb::Dc, Mb::Dc]), (1, &[Mb::Pcm, Mb::Pcm])],
    );
    exigir_imagen(&f, 2, 2, valor_disperso);
}

#[test]
fn aso_cortes_en_orden_inverso_dan_la_misma_imagen() {
    // Imagen de 1×2 sin FMO. El macrobloque 1 (DC) tiene encima el 0 (PCM), de otro corte.
    let valor = |addr: usize| if addr == 0 { MUESTRA_PCM } else { SIN_VECINOS };
    let en_orden = flujo(1, 2, Grupos::Uno, &[(0, &[Mb::Pcm]), (1, &[Mb::Dc])]);
    exigir_imagen(&en_orden, 1, 2, valor);
    let al_reves = flujo(1, 2, Grupos::Uno, &[(1, &[Mb::Dc]), (0, &[Mb::Pcm])]);
    exigir_imagen(&al_reves, 1, 2, valor);
}

#[test]
fn un_macrobloque_en_dos_cortes_es_un_error() {
    // Imagen de 3×1: el primer corte (fuera de orden) cubre 1 y 2; el segundo repite el 2.
    let f = flujo(
        3,
        1,
        Grupos::Uno,
        &[(1, &[Mb::Pcm, Mb::Pcm]), (2, &[Mb::Pcm])],
    );
    assert_eq!(
        Decoder::new().decode_stream(&f).map(|v| v.len()),
        Err(DecodeError::Unsupported(
            "macroblock coded twice in one picture"
        ))
    );
}

#[test]
fn una_imagen_sin_todos_sus_cortes_al_final_es_un_error() {
    // Imagen de 2×1 de la que solo llega el corte del macrobloque 1.
    let f = flujo(2, 1, Grupos::Uno, &[(1, &[Mb::Pcm])]);
    assert_eq!(
        Decoder::new().decode_stream(&f).map(|v| v.len()),
        Err(DecodeError::Truncated)
    );
}

#[test]
fn las_muestras_de_arriba_a_la_derecha_de_otro_corte_no_estan_disponibles() {
    // Imagen de 2×2 con el mapa explícito [0, 1, 0, 0]: el macrobloque 1 es su propio corte y va
    // primero (ASO), en I_PCM (200). Luego el grupo 0: 0 (I_PCM en rampa: la columna x vale
    // rampa(x)), 2 (I_4x4) y 3 (I_PCM). El bloque 5 del 2 (columnas 12-15, filas 16-19) va en
    // Diagonal_Down_Left: arriba tiene la fila 15 del 0, de su corte (160, 170, 180, 190); arriba
    // a la derecha, el 1, ya decodificado pero de otro corte: no está disponible (cláusula 6.4.1 y
    // ) y se sustituye por p[3, -1] = 190. Si se tomara
    // del 1, valdría 200. Solo con grupos de cortes puede B estar en el corte y C no.
    let f = flujo(
        2,
        2,
        Grupos::Explicitos(&[0, 1, 0, 0]),
        &[
            (1, &[Mb::Pcm]),
            (0, &[Mb::PcmRampa, Mb::I4x4Diagonal5, Mb::Pcm]),
        ],
    );
    let img = Decoder::new()
        .decode_stream(&f)
        .expect("decodificar")
        .into_iter()
        .next()
        .expect("una imagen")
        .into_bits8()
        .expect("8 bits");
    let arriba = [12, 13, 14, 15].map(rampa);
    let esperado = diagonal_abajo_izquierda(sin_arriba_derecha(arriba));
    for (y, fila) in esperado.iter().enumerate() {
        for (x, &m) in fila.iter().enumerate() {
            let (xi, yi) = (12 + x, LADO_MB + y);
            assert_eq!(img.y[yi * img.width + xi], m, "luma en ({xi}, {yi})");
        }
    }
}

// ---- Grupos de cortes en un cuadro MBAFF ----

/// `profile_idc` del perfil Extended (cláusula A.2.3): admite a la vez grupos de cortes y MBAFF.
const PERFIL_EXTENDED: u32 = 88;
/// `slice_group_map_type` 6, mapa explícito (cláusula 7.4.2.2).
const MAPA_EXPLICITO: u32 = 6;
/// Pares de macrobloques de la imagen MBAFF de 2 × 2 pares (32 × 64 muestras).
const PARES: usize = 4;
/// Pares por fila.
const PARES_POR_FILA: usize = 2;
/// Grupo de cortes de cada unidad de mapa. En un cuadro MBAFF la unidad es el par (8-25): los
/// pares 0 y 3 van al grupo 0, el 1 y el 2 al 1.
const GRUPO_DE_PAR: [u32; PARES] = [0, 1, 1, 0];
/// Muestra del macrobloque superior del par 0. Con los dos saltos siguientes, cada macrobloque
/// de la imagen tiene su propio valor (de 40 a 180).
const MUESTRA_BASE: usize = 40;
/// Diferencia de muestra entre un par y el siguiente.
const SALTO_POR_PAR: usize = 40;
/// Diferencia de muestra entre el macrobloque superior y el inferior de un par.
const SALTO_INFERIOR: usize = 20;

/// SPS Extended MBAFF de 2 × 2 pares, sin recorte (cláusula 7.3.2.1.1).
fn sps_mbaff() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(PERFIL_EXTENDED, 8);
    w.write_bits(0, 8); // constraint_set0..5_flag y reserved_zero_2bits
    w.write_bits(NIVEL_30, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(POC_TIPO_2);
    w.write_ue(1); // max_num_ref_frames
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(1); // pic_width_in_mbs_minus1: 2 macrobloques
    w.write_ue(1); // pic_height_in_map_units_minus1: 2 filas de pares
    w.write_bit(false); // frame_mbs_only_flag
    w.write_bit(true); // mb_adaptive_frame_field_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// PPS CAVLC; con `grupos`, dos grupos de cortes de mapa explícito (cláusula 7.3.2.2).
fn pps_mapa_explicito(grupos: Option<&[u32; PARES]>) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // pic_parameter_set_id
    w.write_ue(0); // seq_parameter_set_id
    w.write_bit(false); // entropy_coding_mode_flag
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    if let Some(grupos) = grupos {
        w.write_ue(1); // num_slice_groups_minus1
        w.write_ue(MAPA_EXPLICITO);
        w.write_ue(u32::try_from(PARES - 1).expect("pares")); // pic_size_in_map_units_minus1
        for &g in grupos {
            w.write_bits(g, 1); // slice_group_id: Ceil(Log2(2)) = 1 bit
        }
    } else {
        w.write_ue(0); // num_slice_groups_minus1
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

/// Muestra (luma y croma) del macrobloque superior o inferior del par `par`.
fn muestra_par(par: usize, inferior: bool) -> u8 {
    let v = MUESTRA_BASE + SALTO_POR_PAR * par + SALTO_INFERIOR * usize::from(inferior);
    u8::try_from(v).expect("muestra")
}

/// Corte IDR de un cuadro MBAFF con los `pares` dados, de cuadro y en `I_PCM`, en el orden de
/// `NextMbAddress`. `first_mb_in_slice` cuenta pares (cláusula 7.3.4:
/// `CurrMbAddr = first_mb_in_slice * (1 + MbaffFrameFlag)`).
fn corte_mbaff(pares: &[usize]) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(u32::try_from(pares[0]).expect("par")); // first_mb_in_slice
    w.write_ue(CORTE_I);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(0, 4); // frame_num
    w.write_bit(false); // field_pic_flag
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    for &par in pares {
        for inferior in [false, true] {
            if !inferior {
                w.write_bit(false); // mb_field_decoding_flag: par de cuadro
            }
            w.write_ue(MB_I_PCM);
            w.align_zero(); // pcm_alignment_zero_bit
            let m = muestra_par(par, inferior);
            w.write_aligned_bytes(&[m; LADO_MB * LADO_MB]);
            w.write_aligned_bytes(&[m; 2 * LADO_MB_CROMA * LADO_MB_CROMA]);
        }
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Flujo MBAFF con el PPS de `grupos` y un corte por cada lista de `cortes`.
fn flujo_mbaff(grupos: Option<&[u32; PARES]>, cortes: &[&[usize]]) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_mbaff());
    anadir_nal(&mut f, NAL_PPS, &pps_mapa_explicito(grupos));
    for &pares in cortes {
        anadir_nal(&mut f, NAL_IDR, &corte_mbaff(pares));
    }
    f
}

#[test]
fn fmo_en_un_cuadro_mbaff_reparte_los_grupos_por_pares() {
    // 8-25: en un cuadro MBAFF, MbToSliceGroupMap[i] =
    // mapUnitToSliceGroupMap[i / 2], así que los dos macrobloques de un par van al grupo de su
    // unidad. Con el mapa [0, 1, 1, 0], el corte del grupo 0 lleva los pares 0 y 3 y el del 1,
    // los pares 1 y 2. La referencia independiente es la misma imagen sin grupos de cortes, en un
    // solo corte con los cuatro pares en orden; además se comprueba muestra a muestra.
    let referencia = Decoder::new()
        .decode_stream(&flujo_mbaff(None, &[&[0, 1, 2, 3]]))
        .expect("sin grupos de cortes");
    assert_eq!(referencia.len(), 1);
    let img = referencia[0].clone().into_bits8().expect("8 bits");
    let ancho = PARES_POR_FILA * LADO_MB;
    assert_eq!((img.width, img.height), (ancho, 2 * 2 * LADO_MB));
    for (i, &m) in img.y.iter().enumerate() {
        let (x, y) = (i % ancho, i / ancho);
        let par = (y / (2 * LADO_MB)) * PARES_POR_FILA + x / LADO_MB;
        let inferior = y % (2 * LADO_MB) >= LADO_MB;
        assert_eq!(m, muestra_par(par, inferior), "luma en ({x}, {y})");
    }
    let grupo = |g| -> Vec<usize> { (0..PARES).filter(|&p| GRUPO_DE_PAR[p] == g).collect() };
    let (g0, g1) = (grupo(0), grupo(1));
    let con_fmo = flujo_mbaff(Some(&GRUPO_DE_PAR), &[&g0, &g1]);
    assert_eq!(Decoder::new().decode_stream(&con_fmo), Ok(referencia));
}

// ---- Grupos de cortes en imágenes de campo ----

/// Macrobloques de cada campo de [`sps_campos`]: 1 de ancho y 3 de alto (3 unidades de mapa).
const MBS_CAMPO: usize = 3;
/// Grupo de cortes de cada unidad de mapa de un campo (8-24: la unidad es el macrobloque).
const GRUPO_DE_MB_CAMPO: [u32; MBS_CAMPO] = [0, 1, 0];
/// Diferencia de muestra entre un macrobloque del campo y el siguiente.
const SALTO_POR_MB: usize = 50;

/// SPS Extended con campos (`frame_mbs_only_flag` 0) y sin MBAFF: cada campo tiene 1 × 3
/// macrobloques (cláusula 7.3.2.1.1).
fn sps_campos() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(PERFIL_EXTENDED, 8);
    w.write_bits(0, 8); // constraint_set0..5_flag y reserved_zero_2bits
    w.write_bits(NIVEL_30, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(POC_TIPO_2);
    w.write_ue(1); // max_num_ref_frames
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(0); // pic_width_in_mbs_minus1: 1 macrobloque
    w.write_ue(u32::try_from(MBS_CAMPO - 1).expect("filas")); // pic_height_in_map_units_minus1
    w.write_bit(false); // frame_mbs_only_flag
    w.write_bit(false); // mb_adaptive_frame_field_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// PPS CAVLC; con `grupos`, dos grupos de cortes de mapa explícito por macrobloque de campo.
fn pps_mapa_de_campo(grupos: Option<&[u32; MBS_CAMPO]>) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // pic_parameter_set_id
    w.write_ue(0); // seq_parameter_set_id
    w.write_bit(false); // entropy_coding_mode_flag
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    if let Some(grupos) = grupos {
        w.write_ue(1); // num_slice_groups_minus1
        w.write_ue(MAPA_EXPLICITO);
        w.write_ue(u32::try_from(MBS_CAMPO - 1).expect("unidades")); // pic_size_in_map_units_minus1
        for &g in grupos {
            w.write_bits(g, 1); // slice_group_id: Ceil(Log2(2)) = 1 bit
        }
    } else {
        w.write_ue(0); // num_slice_groups_minus1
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

/// Muestra (luma y croma) del macrobloque `mb` del campo superior o del inferior.
fn muestra_campo(mb: usize, inferior: bool) -> u8 {
    let v = MUESTRA_BASE + SALTO_POR_MB * mb + SALTO_INFERIOR * usize::from(inferior);
    u8::try_from(v).expect("muestra")
}

/// Corte IDR de un campo con los macrobloques `mbs` en `I_PCM`, en el orden de `NextMbAddress`.
fn corte_campo(inferior: bool, mbs: &[usize]) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(u32::try_from(mbs[0]).expect("mb")); // first_mb_in_slice
    w.write_ue(CORTE_I);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(0, 4); // frame_num
    w.write_bit(true); // field_pic_flag
    w.write_bit(inferior); // bottom_field_flag
    w.write_ue(0); // idr_pic_id
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    for &mb in mbs {
        w.write_ue(MB_I_PCM);
        w.align_zero(); // pcm_alignment_zero_bit
        let m = muestra_campo(mb, inferior);
        w.write_aligned_bytes(&[m; LADO_MB * LADO_MB]);
        w.write_aligned_bytes(&[m; 2 * LADO_MB_CROMA * LADO_MB_CROMA]);
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Los dos campos IDR, con el PPS de `grupos` y, en cada campo, un corte por lista de `cortes`.
fn flujo_campos(grupos: Option<&[u32; MBS_CAMPO]>, cortes: &[&[usize]]) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_campos());
    anadir_nal(&mut f, NAL_PPS, &pps_mapa_de_campo(grupos));
    for inferior in [false, true] {
        for &mbs in cortes {
            anadir_nal(&mut f, NAL_IDR, &corte_campo(inferior, mbs));
        }
    }
    f
}

#[test]
fn fmo_en_imagenes_de_campo_reparte_los_grupos_por_macrobloques() {
    // 8-24: con field_pic_flag 1, MbToSliceGroupMap[i] =
    // mapUnitToSliceGroupMap[i], sin pares. Con el mapa [0, 1, 0], el corte del grupo 0 lleva los
    // macrobloques 0 y 2 de cada campo y el del grupo 1, el 1. La referencia independiente es
    // el mismo contenido sin grupos de cortes, un corte por campo; en ella cada fila r de un campo
    // sale en la fila 2r (superior) o 2r + 1 (inferior) del cuadro, con el valor de su macrobloque.
    let referencia = Decoder::new()
        .decode_stream(&flujo_campos(None, &[&[0, 1, 2]]))
        .expect("sin grupos de cortes");
    let lumas: Vec<_> = referencia
        .iter()
        .map(|i| i.clone().into_bits8().expect("8 bits"))
        .collect();
    for (k, inferior) in [false, true].into_iter().enumerate() {
        let img = lumas.get(k.min(lumas.len() - 1)).expect("imagen del campo");
        for mb in 0..MBS_CAMPO {
            let fila_cuadro = 2 * mb * LADO_MB + usize::from(inferior);
            assert_eq!(
                img.y[fila_cuadro * img.width],
                muestra_campo(mb, inferior),
                "campo inferior {inferior}, macrobloque {mb}"
            );
        }
    }
    let grupo = |g| -> Vec<usize> {
        (0..MBS_CAMPO)
            .filter(|&mb| GRUPO_DE_MB_CAMPO[mb] == g)
            .collect()
    };
    let (g0, g1) = (grupo(0), grupo(1));
    let con_fmo = flujo_campos(Some(&GRUPO_DE_MB_CAMPO), &[&g0, &g1]);
    assert_eq!(Decoder::new().decode_stream(&con_fmo), Ok(referencia));
}
