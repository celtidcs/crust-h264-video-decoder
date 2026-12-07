//! Barrera del monocromo: flujos monocromos (4:0:0) de 8 bits (UIT-T H.264 08/2024, ChromaArrayType 0).
//!
//! Los flujos (en `monocromo/flujos.rs`) solo traen sintaxis de luma: sin
//! `intra_chroma_pred_mode`, con la tabla 9-4(b) de `coded_block_pattern` en CAVLC y sin el
//! sufijo de croma en CABAC, `I_PCM` sin muestras de croma y `pred_weight_table` sin croma. Un
//! decodificador que leyera algo de croma se desalinearía y no daría la luma esperada.

#[path = "comun/cabac.rs"]
mod cabac;
#[path = "monocromo/flujos.rs"]
mod flujos;

use crust_h264_video_decoder::{ChromaFormat, DecodeError, Decoder, Frame};

/// Lado de un macrobloque de luma.
const LADO_MB: usize = 16;

/// Decodifica `f` y exige que cada imagen sea monocroma de 8 bits, de `ancho` × 16, sin planos de
/// croma, y que la columna `x` de luma valga lo que dice `luma(imagen, x)`.
fn exigir(f: &[u8], ancho: usize, luma: impl Fn(usize, usize) -> u8, imagenes: usize) {
    let salida: Vec<Frame> = Decoder::new()
        .decode_stream(f)
        .expect("decodificar")
        .into_iter()
        .map(|f| f.into_bits8().expect("8 bits"))
        .collect();
    assert_eq!(salida.len(), imagenes);
    for (n, img) in salida.iter().enumerate() {
        assert_eq!(img.chroma_format, ChromaFormat::Monochrome);
        assert_eq!((img.bit_depth_luma, img.bit_depth_chroma), (8, 8));
        assert_eq!((img.width, img.height), (ancho, LADO_MB));
        assert!(
            img.u.is_empty() && img.v.is_empty(),
            "sin croma en la salida"
        );
        assert!(img.is_valid());
        for y in 0..img.height {
            for x in 0..img.width {
                assert_eq!(
                    img.y[y * img.width + x],
                    luma(n, x),
                    "imagen {n}, muestra ({x}, {y})"
                );
            }
        }
    }
}

#[test]
fn cavlc_i_p_con_pesos_sin_croma_y_b_implicita() {
    let esperada = flujos::luma_esperada_cavlc();
    exigir(
        &flujos::flujo_cavlc(0),
        2 * LADO_MB,
        |n, x| esperada[n][x / LADO_MB],
        3,
    );
}

#[test]
fn cabac_i_nxn_con_cbp_de_luma_i_pcm_p_y_b() {
    let esperada = flujos::luma_esperada_cabac();
    exigir(
        &flujos::flujo_cabac(),
        2 * LADO_MB,
        |n, x| esperada[n][x / LADO_MB],
        3,
    );
}

#[test]
fn en_monocromo_la_unidad_de_recorte_horizontal_es_una_muestra() {
    // frame_crop_left_offset 1 con CropUnitX 1 (ecuación 7-19): se quita una sola columna.
    let esperada = flujos::luma_esperada_cavlc();
    exigir(
        &flujos::flujo_cavlc(1),
        2 * LADO_MB - 1,
        |n, x| esperada[n][(x + 1) / LADO_MB],
        3,
    );
}

/// cláusula 7.4.5: con ChromaArrayType 0, CodedBlockPatternChroma ha de ser 0. Se exige el mensaje
/// exacto: el macrobloque está bien formado y solo esa regla lo rechaza.
fn exigir_rechazo_i16_con_croma(flujo: &[u8]) {
    assert_eq!(
        Decoder::new().decode_stream(flujo),
        Err(DecodeError::Unsupported(flujos::RECHAZO_I16X16_CON_CROMA))
    );
}

#[test]
fn un_i_16x16_con_croma_en_monocromo_se_rechaza_en_cavlc() {
    exigir_rechazo_i16_con_croma(&flujos::flujo_i16_con_croma());
}

#[test]
fn un_i_16x16_con_croma_en_monocromo_se_rechaza_en_cabac() {
    exigir_rechazo_i16_con_croma(&flujos::flujo_i16_con_croma_cabac());
}
