//! Barreras de MBAFF (UIT-T H.264 V15).
//!
//! E12–E16 y R3b comprueban orden, geometría y todas las muestras de los tres planos en
//! CAVLC y CABAC. R3a comprueba el rechazo tipado fuera de la imagen. Las barreras del final
//! cierran los huecos de la revisión R1: la DC de croma y los contextos de `coded_block_flag`
//! con la izquierda en un par de otro modo, y la ponderación explícita de B en campo. Las dos
//! últimas cubren un cuadro B de dos cortes: colZeroFlag tras un par de campo y la ruta de 16 bits.

#[path = "mbaff/entropia.rs"]
mod entropia;
#[path = "mbaff/flujos.rs"]
mod flujos;
#[path = "mbaff/flujos_mbaff.rs"]
mod flujos_mbaff;
#[path = "mbaff/flujos_ponderada_b.rs"]
mod flujos_ponderada_b;
#[path = "mbaff/flujos_vecinos.rs"]
mod flujos_vecinos;

use crust_h264_video_decoder::{ChromaFormat, DecodeError, Decoder, Frame};
use flujos::{Entropia, LADO_MB};
use flujos_vecinos::{FormatoCroma, F420, F422};

/// Decodifica un flujo de 8 bits con [`Decoder::new`] (`Bits8`) y con
/// [`Decoder::con_muestras_de_16_bits`] (`Bits16`), exigiendo igualdad muestra a muestra en los
/// tres planos de todos los fotogramas emitidos.
fn decodificar_8_y_comprobar_equivalencia_16(flujo: &[u8]) -> Vec<Frame<u8>> {
    let f8: Vec<Frame<u8>> = Decoder::new()
        .decode_stream(flujo)
        .expect("decodificar flujo entrelazado de 8 bits")
        .into_iter()
        .map(|img| {
            img.as_bits8()
                .expect("se esperaba DecodedFrame::Bits8")
                .clone()
        })
        .collect();
    let f16: Vec<Frame<u16>> = Decoder::con_muestras_de_16_bits()
        .decode_stream(flujo)
        .expect("decodificar flujo entrelazado de 8 bits por la ruta de 16 bits")
        .into_iter()
        .map(|img| {
            img.as_bits16()
                .expect("se esperaba DecodedFrame::Bits16")
                .clone()
        })
        .collect();
    assert_eq!(f8.len(), f16.len(), "distinto número de fotogramas 8 vs 16");
    for (idx, (a, b)) in f8.iter().zip(&f16).enumerate() {
        assert_eq!(a.chroma_format, b.chroma_format, "formato fotograma {idx}");
        assert_eq!((a.width, a.height), (b.width, b.height), "tamaño {idx}");
        assert_eq!(
            (a.bit_depth_luma, a.bit_depth_chroma),
            (b.bit_depth_luma, b.bit_depth_chroma),
            "profundidad {idx}"
        );
        assert_eq!(
            (a.y.len(), a.u.len(), a.v.len()),
            (b.y.len(), b.u.len(), b.v.len())
        );
        assert!(
            a.y.iter().zip(&b.y).all(|(&x, &y)| u16::from(x) == y),
            "equivalencia u8/u16 en luma del fotograma {idx}"
        );
        assert!(
            a.u.iter().zip(&b.u).all(|(&x, &y)| u16::from(x) == y),
            "equivalencia u8/u16 en Cb del fotograma {idx}"
        );
        assert!(
            a.v.iter().zip(&b.v).all(|(&x, &y)| u16::from(x) == y),
            "equivalencia u8/u16 en Cr del fotograma {idx}"
        );
    }
    f8
}

/// Comprueba formato, dimensiones (luma y croma), profundidades `(8, 8)`, validez y **el 100 % de
/// las muestras** de `Y`, `Cb` y `Cr` de un fotograma.
fn exigir_muestras(
    img: &Frame<u8>,
    formato: ChromaFormat,
    dims: (usize, usize),
    y_esp: impl Fn(usize, usize) -> u8,
    cb_esp: impl Fn(usize, usize) -> u8,
    cr_esp: impl Fn(usize, usize) -> u8,
) {
    assert_eq!(img.chroma_format, formato);
    assert_eq!((img.bit_depth_luma, img.bit_depth_chroma), (8, 8));
    assert_eq!((img.width, img.height), dims);
    let (cw, ch) = formato.chroma_size(dims.0, dims.1);
    assert_eq!((img.chroma_width(), img.chroma_height()), (cw, ch));
    assert!(img.is_valid());
    for y in 0..img.height {
        for x in 0..img.width {
            assert_eq!(img.y[y * img.width + x], y_esp(x, y), "Y ({x}, {y})");
        }
    }
    for cy in 0..ch {
        for cx in 0..cw {
            assert_eq!(img.u[cy * cw + cx], cb_esp(cx, cy), "Cb ({cx}, {cy})");
            assert_eq!(img.v[cy * cw + cx], cr_esp(cx, cy), "Cr ({cx}, {cy})");
        }
    }
}

/// Comprueba un fotograma 4:2:0 con dos campos uniformes (`(y_t, cb_t, cr_t)` en filas pares y
/// `(y_b, cb_b, cr_b)` en filas impares).
fn exigir_par_uniforme_420(
    img: &Frame<u8>,
    dims: (usize, usize),
    top: (u8, u8, u8),
    bot: (u8, u8, u8),
) {
    exigir_muestras(
        img,
        ChromaFormat::Yuv420,
        dims,
        |_, y| if y % 2 == 0 { top.0 } else { bot.0 },
        |_, cy| if cy % 2 == 0 { top.1 } else { bot.1 },
        |_, cy| if cy % 2 == 0 { top.2 } else { bot.2 },
    );
}

#[rustfmt::skip]
const E12_F1_Y: [u8; 64] = [
     26,  29,  32,  35,  38,  41,  44,  47,  50,  53,  56,  59,  62,  65,  68,  71,
     74,  77,  80,  83,  86,  89,  92,  95,  98, 101, 104, 107, 110, 113, 116, 119,
    122, 125, 128, 131, 134, 137, 140, 143, 146, 149, 152, 155, 158, 161, 164, 167,
    170, 173, 176, 179, 182, 185, 188, 191, 194, 197, 200, 203, 206, 209, 209, 209,
];
#[rustfmt::skip]
const E12_F2_PAR01_Y: [u8; 32] = [
     32,  29,  38,  35,  44,  41,  50,  47,  56,  53,  62,  59,  68,  65,  74,  71,
     80,  77,  86,  83,  92,  89,  98,  95, 104, 101, 110, 107, 116, 113, 122, 119,
];
#[rustfmt::skip]
const E12_F2_PAR2_Y: [u8; 32] = [
     32,  35,  38,  41,  44,  47,  50,  53,  56,  59,  62,  65,  68,  71,  74,  77,
     80,  83,  86,  89,  92,  95,  98, 101, 104, 107, 110, 113, 116, 119, 122, 125,
];
#[rustfmt::skip]
const E12_F2_PAR3_Y: [u8; 32] = [
    128, 125, 134, 131, 140, 137, 146, 143, 152, 149, 158, 155, 164, 161, 170, 167,
    176, 173, 182, 179, 188, 185, 194, 191, 200, 197, 206, 203, 206, 209, 206, 209,
];
#[rustfmt::skip]
const E12_F2_PAR45_Y: [u8; 32] = [
    128, 131, 134, 137, 140, 143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173,
    176, 179, 182, 185, 188, 191, 194, 197, 200, 203, 206, 209, 209, 209, 209, 209,
];

/// Bandas exactas de luma de **E14b** (`32×32`, regla `n = 3` ec. 8-72):
/// mitad izquierda en filas pares (bandas de 8 filas `y/8`) y mitad derecha (6 bandas).
#[rustfmt::skip]
const E14B_IZQ_PAR: [[u8; 16]; 4] = [
    [128, 128, 128, 128, 128, 128, 128, 128, 115, 115, 115, 115, 115, 115, 115, 115],
    [128, 128, 128, 128, 128, 128, 128, 128, 122, 122, 122, 122, 141, 141, 141, 141],
    [128, 128, 128, 128, 128, 128, 128, 128, 125, 125, 125, 125, 133, 133, 133, 133],
    [128, 128, 128, 128, 128, 128, 128, 128, 127, 127, 127, 127, 130, 130, 130, 130],
];
#[rustfmt::skip]
const E14B_DER_BANDAS: [[u8; 16]; 6] = [
    [122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122],
    [124, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122],
    [127, 127, 127, 127, 125, 125, 125, 125, 124, 124, 124, 124, 123, 123, 123, 123],
    [129, 129, 129, 129, 127, 127, 127, 127, 126, 126, 126, 126, 125, 125, 125, 125],
    [129, 129, 129, 129, 128, 128, 128, 128, 127, 127, 127, 127, 126, 126, 126, 126],
    [129, 129, 129, 129, 129, 129, 129, 129, 128, 128, 128, 128, 127, 127, 127, 127],
];

#[rustfmt::skip]
const E15A_IZQ_Y: [u8; 64] = [
     34,  37,  40,  43,  46,  49,  52,  55,  58,  61,  64,  67,  70,  73,  76,  79,
     56,  59,  62,  65,  68,  71,  74,  77,  80,  83,  86,  89,  92,  95,  98, 101,
    105, 108, 111, 114, 117, 120, 123, 126, 129, 132, 135, 138, 141, 144, 147, 150,
    153, 156, 159, 162, 165, 168, 171, 174, 177, 180, 183, 186, 189, 192, 195, 198,
];
#[rustfmt::skip]
const E15A_DER_Y: [u8; 64] = [
     32,  32,  39,  39,  45,  45,  51,  51,  57,  57,  63,  63,  69,  69,  75,  75,
     81,  81,  87,  87,  93,  93,  99,  99, 105, 105, 111, 111, 117, 117, 123, 123,
    129, 132, 135, 138, 141, 144, 147, 150, 153, 156, 159, 162, 165, 168, 171, 174,
    177, 180, 183, 186, 189, 192, 195, 198, 201, 204, 207, 210, 213, 216, 219, 219,
];

// Incluye el filtro de bordes horizontales internos posterior al borde externo (cláusula 8.7).
#[rustfmt::skip]
const E16A_Y: [u8; 64] = [
    110, 146, 110, 146, 110, 146, 110, 146, 110, 146, 110, 146, 110, 146, 110, 146,
    110, 146, 110, 146, 110, 146, 110, 146, 110, 146, 110, 146, 114, 141, 117, 139,
    121, 135, 132, 129, 131, 129, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
];
#[rustfmt::skip]
const E16A_CB: [u8; 32] = [
    110, 146, 110, 146, 110, 146, 110, 146, 110, 146, 110, 146, 110, 146, 116, 140,
    122, 134, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
];
#[rustfmt::skip]
const E16A_CR: [u8; 32] = [
    146, 110, 146, 110, 146, 110, 146, 110, 146, 110, 146, 110, 146, 110, 140, 116,
    134, 122, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
];

#[rustfmt::skip]
const E16B_Y: [u8; 64] = [
    110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
    110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 114, 114, 116, 116,
    134, 134, 136, 136, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
];
#[rustfmt::skip]
const E16B_CB: [u8; 32] = [
    110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 114, 114,
    142, 142, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146,
];
#[rustfmt::skip]
const E16B_CR: [u8; 32] = [
    146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 146, 142, 142,
    114, 114, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
];

#[rustfmt::skip]
const E16C_TOP: [u8; 32] = [
    118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
    131, 133, 136, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
];
#[rustfmt::skip]
const E16C_BOT: [u8; 32] = [
    118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 122, 124,
    132, 134, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
];

// Incluye el filtro de bordes horizontales internos posterior al borde externo (cláusula 8.7).
#[rustfmt::skip]
const R3B_Y: [u8; 64] = [
    118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
    131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
    131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
];

// ============================================================================
// E12 — Inferencia de mb_field_decoding_flag y lookahead en par saltado
// ============================================================================

fn comprobar_e12(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_e12_mbaff_inferencia_y_lookahead(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 3);
    let dims = (3 * LADO_MB, 4 * LADO_MB);
    // Orden de visualización: F0 (POC 0), F2 B (POC 2), F1 P (POC 4).
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |_, y| (20 + 3 * y) as u8,
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |x, y| {
            let (px, py) = (x / LADO_MB, y / (2 * LADO_MB));
            let yr = y % (2 * LADO_MB);
            match (px, py) {
                (0 | 1, 0) => E12_F2_PAR01_Y[yr],
                (2, 0) => E12_F2_PAR2_Y[yr],
                (0, 1) => E12_F2_PAR3_Y[yr],
                _ => E12_F2_PAR45_Y[yr],
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[2],
        ChromaFormat::Yuv420,
        dims,
        |_, y| E12_F1_Y[y],
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e12_mbaff_inferencia_y_lookahead_cavlc() {
    comprobar_e12(Entropia::Cavlc);
}

#[test]
fn e12_mbaff_inferencia_y_lookahead_cabac() {
    comprobar_e12(Entropia::Cabac);
}

// ============================================================================
// E13 — Contextos CABAC MBAFF: ctx 70, ref_idx > 1 (9-12) y mvd *2 /2 (9-15/16)
// ============================================================================

fn comprobar_e13(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_e13_mbaff_cabac_ctx_refidx_mvd(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 3);
    let dims = (2 * LADO_MB, 4 * LADO_MB);
    exigir_par_uniforme_420(&frames[0], dims, (40, 128, 128), (80, 128, 128));
    exigir_par_uniforme_420(&frames[1], dims, (120, 128, 128), (160, 128, 128));
    exigir_muestras(
        &frames[2],
        ChromaFormat::Yuv420,
        dims,
        |x, y| {
            let par = y % 2 == 0;
            match (x < LADO_MB, y < 2 * LADO_MB) {
                (true, true) => {
                    if par {
                        160
                    } else {
                        80
                    }
                }
                (false, true) | (true, false) => {
                    if par {
                        120
                    } else {
                        160
                    }
                }
                (false, false) => 120,
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e13_mbaff_cabac_ctx_refidx_mvd_cavlc() {
    comprobar_e13(Entropia::Cavlc);
}

#[test]
fn e13_mbaff_cabac_ctx_refidx_mvd_cabac() {
    comprobar_e13(Entropia::Cabac);
}

// ============================================================================
// E14a y E14b — Tabla 6-4 Intra mixto + cip=1 alterno, e Intra_8x8 regla n=3
// ============================================================================

fn comprobar_e14a(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_e14a_mbaff_intra_mixto_y_cip(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 2);
    let dims = (2 * LADO_MB, 2 * LADO_MB);
    // F0: Par 0 campo I_PCM (180+2*fy / 60+2*fy) y Par 1 cuadro Horizontal (copia col 15).
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |_, y| {
            let fy = y / 2;
            if y % 2 == 0 {
                (180 + 2 * fy) as u8
            } else {
                (60 + 2 * fy) as u8
            }
        },
        |_, cy| if cy % 2 == 0 { 180 } else { 100 },
        |_, cy| if cy % 2 == 0 { 80 } else { 160 },
    );
    exigir_e14a_f1(&frames[1]);
}

/// `F1` de E14a y de E14c: Par 0 campo (MB0 Intra 200, MB1 Inter copia F0 Bot); Par 1 cuadro
/// DC con cip=1 -> 128.
fn exigir_e14a_f1(img: &Frame<u8>) {
    let dims = (2 * LADO_MB, 2 * LADO_MB);
    exigir_muestras(
        img,
        ChromaFormat::Yuv420,
        dims,
        |x, y| {
            if x >= LADO_MB {
                128
            } else if y % 2 == 0 {
                200
            } else {
                (60 + 2 * (y / 2)) as u8
            }
        },
        |cx, cy| {
            if cx >= LADO_MB / 2 || cy % 2 == 0 {
                128
            } else {
                100
            }
        },
        |cx, cy| {
            if cx >= LADO_MB / 2 || cy % 2 == 0 {
                128
            } else {
                160
            }
        },
    );
}

#[test]
fn e14c_mbaff_intra_8x8_mixto_y_cip_cavlc() {
    // Las mismas muestras que E14a en F1: con cip=1 la columna izquierda de cada 8×8 del MB
    // superior del par de cuadro mezcla intra e inter (tabla 6-4) y no está disponible;
    // el inferior no tiene C. F0: par 0 como E14a y par 1 en 128.
    let flujo = flujos_mbaff::flujo_e14c_mbaff_intra_8x8_mixto_y_cip();
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 2);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (2 * LADO_MB, 2 * LADO_MB),
        |x, y| match (x >= LADO_MB, y % 2 == 0) {
            (true, _) => 128,
            (false, true) => (180 + 2 * (y / 2)) as u8,
            (false, false) => (60 + 2 * (y / 2)) as u8,
        },
        |cx, cy| match (cx >= LADO_MB / 2, cy % 2 == 0) {
            (true, _) => 128,
            (false, true) => 180,
            (false, false) => 100,
        },
        |cx, cy| match (cx >= LADO_MB / 2, cy % 2 == 0) {
            (true, _) => 128,
            (false, true) => 80,
            (false, false) => 160,
        },
    );
    exigir_e14a_f1(&frames[1]);
}

fn comprobar_e14b(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_e14b_mbaff_intra_8x8_regla_n3(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (2 * LADO_MB, 2 * LADO_MB),
        |x, y| {
            if x < LADO_MB {
                if y % 2 == 0 {
                    E14B_IZQ_PAR[y / 8][x]
                } else {
                    128
                }
            } else {
                let banda = match y {
                    0..=7 => 0,
                    8..=15 => 1,
                    16..=19 => 2,
                    20..=23 => 3,
                    24..=27 => 4,
                    _ => 5,
                };
                E14B_DER_BANDAS[banda][x - LADO_MB]
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e14a_mbaff_intra_mixto_y_cip_cavlc() {
    comprobar_e14a(Entropia::Cavlc);
}

#[test]
fn e14a_mbaff_intra_mixto_y_cip_cabac() {
    comprobar_e14a(Entropia::Cabac);
}

#[test]
fn e14b_mbaff_intra_8x8_regla_n3_cavlc() {
    comprobar_e14b(Entropia::Cavlc);
}

#[test]
fn e14b_mbaff_intra_8x8_regla_n3_cabac() {
    comprobar_e14b(Entropia::Cabac);
}

// ============================================================================
// E15a y E15b — Inter MBAFF: listX[2..5], MVP ×2/÷2, WP explícita >>1 e implícita
// ============================================================================

fn comprobar_e15a(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_e15a_mbaff_inter_listx_y_mvp(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 3);
    let dims = (2 * LADO_MB, 4 * LADO_MB);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |_, y| (10 + 3 * y) as u8,
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |_, y| (30 + 3 * y) as u8,
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[2],
        ChromaFormat::Yuv420,
        dims,
        |x, y| {
            if x < LADO_MB {
                E15A_IZQ_Y[y]
            } else {
                E15A_DER_Y[y]
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
}

fn comprobar_e15b(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_e15b_mbaff_ponderada_explicita_e_implicita(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 4);
    let dims = (2 * LADO_MB, 2 * LADO_MB);
    // Orden de visualización: F0 (POC 0/1), F3 B (POC 2/5), F1 (POC 6/7), F2 P (POC 8/9).
    exigir_par_uniforme_420(&frames[0], dims, (40, 80, 160), (60, 80, 160));
    // F3 (B WP implícita): Par 0 campo (Top 66/88/153, Bot 126/96/147) vs Par 1 cuadro (66 / 93).
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |x, y| match (x < LADO_MB, y % 2 == 0) {
            (_, true) => 66,
            (true, false) => 126,
            (false, false) => 93,
        },
        |cx, cy| {
            if cx < LADO_MB / 2 && cy % 2 == 1 {
                96
            } else {
                88
            }
        },
        |cx, cy| {
            if cx < LADO_MB / 2 && cy % 2 == 1 {
                147
            } else {
                153
            }
        },
    );
    exigir_par_uniforme_420(&frames[2], dims, (120, 104, 140), (160, 104, 140));
    // F2 (P WP explícita): Par 0 campo (MB0=180/104/140, MB1=90/110/140),
    // Par 1 cuadro (MB2 rows 0..15: 90/130, 110, 140; MB3 rows 16..31: 130/180, 104, 140).
    exigir_muestras(
        &frames[3],
        ChromaFormat::Yuv420,
        dims,
        |x, y| {
            let par = y % 2 == 0;
            if x < LADO_MB {
                if par {
                    180
                } else {
                    90
                }
            } else if y < LADO_MB {
                if par {
                    90
                } else {
                    130
                }
            } else if par {
                130
            } else {
                180
            }
        },
        |cx, cy| {
            if cx < LADO_MB / 2 {
                if cy % 2 == 0 {
                    104
                } else {
                    110
                }
            } else if cy < LADO_MB / 2 {
                110
            } else {
                104
            }
        },
        |_, _| 140,
    );
}

#[test]
fn e15a_mbaff_inter_listx_y_mvp_cavlc() {
    comprobar_e15a(Entropia::Cavlc);
}

#[test]
fn e15a_mbaff_inter_listx_y_mvp_cabac() {
    comprobar_e15a(Entropia::Cabac);
}

#[test]
fn e15b_mbaff_ponderada_explicita_e_implicita_cavlc() {
    comprobar_e15b(Entropia::Cavlc);
}

#[test]
fn e15b_mbaff_ponderada_explicita_e_implicita_cabac() {
    comprobar_e15b(Entropia::Cabac);
}

// ============================================================================
// E16a, E16b y E16c — Desbloqueo MBAFF (dos pasadas, yP croma y borde vertical)
// ============================================================================

fn comprobar_e16a(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_e16a_mbaff_desbloqueo_dos_pasadas(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 2);
    let dims = (LADO_MB, 4 * LADO_MB);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |_, y| {
            if y >= 2 * LADO_MB {
                128
            } else if y % 2 == 0 {
                110
            } else {
                146
            }
        },
        |_, cy| {
            if cy >= LADO_MB {
                128
            } else if cy % 2 == 0 {
                110
            } else {
                146
            }
        },
        |_, cy| {
            if cy >= LADO_MB {
                128
            } else if cy % 2 == 0 {
                146
            } else {
                110
            }
        },
    );
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |_, y| E16A_Y[y],
        |_, cy| E16A_CB[cy],
        |_, cy| E16A_CR[cy],
    );
}

fn comprobar_e16b(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_e16b_mbaff_desbloqueo_campo_sobre_cuadro(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 2);
    let dims = (LADO_MB, 4 * LADO_MB);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |_, y| if y < 2 * LADO_MB { 110 } else { 140 },
        |_, cy| if cy < LADO_MB { 110 } else { 146 },
        |_, cy| if cy < LADO_MB { 146 } else { 110 },
    );
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |_, y| E16B_Y[y],
        |_, cy| E16B_CB[cy],
        |_, cy| E16B_CR[cy],
    );
}

fn comprobar_e16c(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_e16c_mbaff_desbloqueo_vertical_mixto(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 2);
    let dims = (2 * LADO_MB, 2 * LADO_MB);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |x, _| if x < LADO_MB { 118 } else { 138 },
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |x, y| {
            if y < LADO_MB {
                E16C_TOP[x]
            } else {
                E16C_BOT[x]
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e16a_mbaff_desbloqueo_dos_pasadas_cavlc() {
    comprobar_e16a(Entropia::Cavlc);
}

#[test]
fn e16a_mbaff_desbloqueo_dos_pasadas_cabac() {
    comprobar_e16a(Entropia::Cabac);
}

#[test]
fn e16b_mbaff_desbloqueo_campo_sobre_cuadro_cavlc() {
    comprobar_e16b(Entropia::Cavlc);
}

#[test]
fn e16b_mbaff_desbloqueo_campo_sobre_cuadro_cabac() {
    comprobar_e16b(Entropia::Cabac);
}

#[test]
fn e16c_mbaff_desbloqueo_vertical_mixto_cavlc() {
    comprobar_e16c(Entropia::Cavlc);
}

#[test]
fn e16c_mbaff_desbloqueo_vertical_mixto_cabac() {
    comprobar_e16c(Entropia::Cabac);
}

// ============================================================================
// R3a y R3b — Robustez MBAFF: first_mb_in_slice en pares y deblock_idc = 2
// ============================================================================

fn comprobar_r3a(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_r3a_mbaff_first_mb_fuera_de_rango(entropia);
    for (etiqueta, res) in [
        ("Bits8", Decoder::new().decode_stream(&flujo)),
        (
            "Bits16",
            Decoder::con_muestras_de_16_bits().decode_stream(&flujo),
        ),
    ] {
        assert_eq!(
            res,
            Err(DecodeError::Truncated),
            "R3a ({etiqueta}): first_mb_in_slice >= PicSizeInMbs/2 en MBAFF (cláusula 7.4.3) debe \
             devolver DecodeError::Truncated"
        );
    }
}

fn comprobar_r3b(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_r3b_mbaff_deblock_idc2_dos_cortes(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (LADO_MB, 4 * LADO_MB),
        |_, y| R3B_Y[y],
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn r3a_mbaff_first_mb_fuera_de_rango_cavlc() {
    comprobar_r3a(Entropia::Cavlc);
}

#[test]
fn r3a_mbaff_first_mb_fuera_de_rango_cabac() {
    comprobar_r3a(Entropia::Cabac);
}

#[test]
fn r3c_mbaff_la_esquina_de_otro_corte_no_se_lee() {
    // El par 3 (I_16x16 DC y croma DC) tiene arriba y a la izquierda pares de su corte, de 100,
    // y sale 100 (8-118 y cláusula 8.3.4.1). Su esquina es del par 0, de otro corte: no está disponible
    // (cláusula 6.4.1) y solo la usaría el modo plano, que exige que lo esté.
    // Leerla porque arriba y la izquierda sí lo están sería un error de decodificación.
    let flujo = flujos_mbaff::flujo_r3c_mbaff_esquina_de_otro_corte();
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (2 * LADO_MB, 4 * LADO_MB),
        |x, y| {
            if x < LADO_MB && y < 2 * LADO_MB {
                flujos_mbaff::R3C_ESQUINA
            } else {
                flujos_mbaff::R3C_VECINO
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn r3b_mbaff_deblock_idc2_dos_cortes_cavlc() {
    comprobar_r3b(Entropia::Cavlc);
}

#[test]
fn r3b_mbaff_deblock_idc2_dos_cortes_cabac() {
    comprobar_r3b(Entropia::Cabac);
}

fn comprobar_qp_inferior(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_qp_inferior(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    // Un único DC de nivel 4 pasa por las ecs. 8-321/8-322. Con QP 32 da 416, con QP 38 da 832.
    // El desplazamiento final de 6 bits suma 7 al DC superior de 128 y 13 al inferior de 135.
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (16, 32),
        |_, y| if y < 16 { 135 } else { 148 },
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e14c_mbaff_qp_inferior_cavlc() {
    comprobar_qp_inferior(Entropia::Cavlc);
}

#[test]
fn e14c_mbaff_qp_inferior_cabac() {
    comprobar_qp_inferior(Entropia::Cabac);
}

fn muestras_intra_c_inferior() -> [[u8; 16]; 16] {
    let arriba: [u8; 16] = core::array::from_fn(|x| (40 + 4 * x) as u8);
    let mut inferior = [[0u8; 16]; 16];
    // Orden luma4x4BlkIdx (cláusula 6.4.3), grupos 8×8 con raster local 4×4.
    for bloque in 0..16 {
        let x = 8 * ((bloque / 4) % 2) + 4 * (bloque % 2);
        let y = 8 * (bloque / 8) + 4 * ((bloque / 2) % 2);
        let superior = if y == 0 { &arriba } else { &inferior[y - 1] };
        let suma_top: u16 = superior[x..x + 4].iter().map(|&v| u16::from(v)).sum();
        if (x, y) == (12, 0) {
            // Intra_4x4 diagonal descendente izquierda. Las muestras E–H se sustituyen por D.
            let referencia = |i: usize| u16::from(arriba[(x + i).min(15)]);
            for (dy, fila) in inferior[y..y + 4].iter_mut().enumerate() {
                for (dx, pixel) in fila[x..x + 4].iter_mut().enumerate() {
                    let k = dx + dy;
                    *pixel = ((referencia(k) + 2 * referencia(k + 1) + referencia(k + 2) + 2) >> 2)
                        as u8;
                }
            }
        } else {
            let dc = if x == 0 {
                (suma_top + 2) >> 2
            } else {
                let suma_izq: u16 = inferior[y..y + 4]
                    .iter()
                    .map(|fila| u16::from(fila[x - 1]))
                    .sum();
                (suma_top + suma_izq + 4) >> 3
            };
            for fila in &mut inferior[y..y + 4] {
                fila[x..x + 4].fill(dc as u8);
            }
        }
    }
    inferior
}

fn comprobar_intra_c_inferior(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_intra_c_inferior(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    let inferior = muestras_intra_c_inferior();
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (32, 32),
        |x, y| {
            if x >= 16 {
                210
            } else if y < 16 {
                (40 + 4 * x) as u8
            } else {
                inferior[y - 16][x]
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e14d_mbaff_c_no_disponible_en_inferior_cavlc() {
    comprobar_intra_c_inferior(Entropia::Cavlc);
}

#[test]
fn e14d_mbaff_c_no_disponible_en_inferior_cabac() {
    comprobar_intra_c_inferior(Entropia::Cabac);
}

fn comprobar_directo_afrm(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_directo_afrm(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 4);
    let dims = (32, 32);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |_, _| 40,
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |_, _| 120,
        |_, _| 128,
        |_, _| 128,
    );
    // Izquierda: 8-182 toma el campo inferior, cuyo L0 apunta al almacén de luma 40.
    // Derecha: 8-183 elige la mitad de cuadro según yCol/8, con L0 de luma 120 o 40.
    let col = |x: usize, y: usize| {
        if (x < 16 && y % 2 == 0) || (x >= 16 && y < 16) {
            120
        } else {
            40
        }
    };
    exigir_muestras(
        &frames[2],
        ChromaFormat::Yuv420,
        dims,
        |x, y| {
            if x < 16 {
                (40 + col(x, y)) / 2
            } else {
                col(x, y)
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[3],
        ChromaFormat::Yuv420,
        dims,
        col,
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e15c_mbaff_directo_temporal_afrm_cavlc() {
    comprobar_directo_afrm(Entropia::Cavlc);
}

#[test]
fn e15c_mbaff_directo_temporal_afrm_cabac() {
    comprobar_directo_afrm(Entropia::Cabac);
}

// ============================================================================
// Revisión R1: DC de croma con la izquierda mixta (H3), coded_block_flag con
// vecinos A por filas (H4) y ponderación explícita de B en campo (H5)
// ============================================================================

/// Formato de salida de un [`FormatoCroma`].
fn formato_salida(formato: FormatoCroma) -> ChromaFormat {
    if formato.alto_mb == F420.alto_mb {
        ChromaFormat::Yuv420
    } else {
        ChromaFormat::Yuv422
    }
}

/// `(Cb, Cr)` de la DC de croma de los MB de campo del par 1 de F1 en **H3**, por fila de bloques
/// 4×4 del MB (`[fila][paridad]`, paridad 0 el superior y 1 el inferior); `None` = 128.
///
/// Los dos son de campo y su par izquierdo, de cuadro: por la tabla 6-4,
/// sus filas de croma yN < maxH/2 van al MB superior del par 0 (fila 2·yN, o 2·yN + 1 en el
/// inferior), que es intra (`I_PCM`), y las demás al inferior, que es P y con
/// `constrained_intra_pred_flag` 1 no está disponible (cláusula 8.3.4). Arriba no
/// hay nada. La DC de cada bloque con la izquierda disponible es la de la izquierda,
/// `(Σ p[-1, y] + 2) >> 2` (8-133, 8-137 y 8-139); sin ella, 128 (8-135, 8-138 y 8-141).
/// La croma del `I_PCM` vale Cb = 30 + 10·fila y Cr = 230 − 10·fila
/// ([`flujos_vecinos::h3_croma_mb0`]):
/// - superior, filas 0, 2, 4, 6: Cb (30 + 50 + 70 + 90 + 2) >> 2 = 60, Cr (230 + 210 + 190 +
///   170 + 2) >> 2 = 200; inferior, filas 1, 3, 5, 7: Cb 70 y Cr 190.
/// - en 4:2:2 (maxH = 16) la fila de bloques 1 también va al superior del par 0: filas 8 a 14
///   del superior, Cb 140 y Cr 120; filas 9 a 15 del inferior, Cb 150 y Cr 110.
const H3_DC_420: [[Option<(u8, u8)>; 2]; 2] = [[Some((60, 200)), Some((70, 190))], [None, None]];
const H3_DC_422: [[Option<(u8, u8)>; 2]; 4] = [
    [Some((60, 200)), Some((70, 190))],
    [Some((140, 120)), Some((150, 110))],
    [None, None],
    [None, None],
];

fn comprobar_dc_croma_izquierda_mixta(formato: FormatoCroma, dc: &[[Option<(u8, u8)>; 2]]) {
    use flujos_vecinos::{
        h3_croma_mb0, ANCHO_CROMA, H3_F0_MB0, H3_F0_MB1, H3_F0_PAR1, H3_F1_LUMA_MB0, SIN_VECINOS,
    };
    let frames = decodificar_8_y_comprobar_equivalencia_16(
        &flujos_vecinos::flujo_h3_dc_croma_izquierda_mixta(formato),
    );
    assert_eq!(frames.len(), 2);
    let dims = (2 * LADO_MB, 2 * LADO_MB);
    let alto = formato.alto_mb;
    // F0: todo I_PCM; el par 0 de cuadro con MB0 arriba y MB1 abajo.
    let f0 = |x: usize, y: usize, alto_mb: usize| {
        if x >= 1 {
            H3_F0_PAR1
        } else if y < alto_mb {
            H3_F0_MB0
        } else {
            H3_F0_MB1
        }
    };
    exigir_muestras(
        &frames[0],
        formato_salida(formato),
        dims,
        |x, y| f0(x / LADO_MB, y, LADO_MB).0,
        |cx, cy| f0(cx / ANCHO_CROMA, cy, alto).1,
        |cx, cy| f0(cx / ANCHO_CROMA, cy, alto).2,
    );
    // F1: el MB0 nuevo (I_PCM), el MB1 copia F0 (P de vector cero) y el par 1 de campo predice
    // la luma de la izquierda donde la tiene: la DC de sus bloques 4×4 de las filas 0-7 (MB0,
    // luma 90) da 90, y los de las filas 8-15, sin izquierda, toman la DC de arriba (90).
    let croma = |cx: usize, cy: usize| -> (u8, u8) {
        if cx < ANCHO_CROMA {
            return if cy < alto {
                h3_croma_mb0(cy)
            } else {
                (H3_F0_MB1.1, H3_F0_MB1.2)
            };
        }
        dc[cy / 2 / 4][cy % 2].unwrap_or((SIN_VECINOS, SIN_VECINOS))
    };
    exigir_muestras(
        &frames[1],
        formato_salida(formato),
        dims,
        |x, y| {
            if x < LADO_MB && y >= LADO_MB {
                H3_F0_MB1.0
            } else {
                H3_F1_LUMA_MB0
            }
        },
        |cx, cy| croma(cx, cy).0,
        |cx, cy| croma(cx, cy).1,
    );
}

#[test]
fn mbaff_dc_croma_con_la_izquierda_mixta_420() {
    comprobar_dc_croma_izquierda_mixta(F420, &H3_DC_420);
}

#[test]
fn mbaff_dc_croma_con_la_izquierda_mixta_422() {
    comprobar_dc_croma_izquierda_mixta(F422, &H3_DC_422);
}

/// **H4**: decodifica el flujo y lo compara muestra a muestra con
/// [`flujos_vecinos::h4_imagen_esperada`]. Si el decodificador tomara para una fila de bloques
/// otro vecino A que el de la tabla 6-4, leería los `coded_block_flag` con otros contextos,
/// perdería la sincronía de CABAC y no saldría esta imagen.
fn comprobar_cbf_vecinos_a_por_filas(formato: FormatoCroma) {
    use flujos_vecinos::{ANCHO_CROMA, H4_PARES_CAMPO};
    let frames = decodificar_8_y_comprobar_equivalencia_16(
        &flujos_vecinos::flujo_h4_cbf_vecinos_mbaff(formato),
    );
    assert_eq!(frames.len(), 1);
    let esp = flujos_vecinos::h4_imagen_esperada(formato);
    let (ancho, ancho_c) = (
        LADO_MB * H4_PARES_CAMPO.len(),
        ANCHO_CROMA * H4_PARES_CAMPO.len(),
    );
    exigir_muestras(
        &frames[0],
        formato_salida(formato),
        (ancho, 2 * LADO_MB),
        |x, y| esp.y[y * ancho + x],
        |cx, cy| esp.cb[cy * ancho_c + cx],
        |cx, cy| esp.cr[cy * ancho_c + cx],
    );
}

#[test]
fn mbaff_cbf_con_vecinos_a_por_filas_420() {
    comprobar_cbf_vecinos_a_por_filas(F420);
}

#[test]
fn mbaff_cbf_con_vecinos_a_por_filas_422() {
    comprobar_cbf_vecinos_a_por_filas(F422);
}

/// Muestras del B de **H5**, `(Y, Cb, Cr)` de las filas pares e impares de cada par.
///
/// Ponderación explícita (cláusula 8.4.2.3): unipredicción `((p·w + 4) >> 3) + o` (8-274, logWD = 3) y
/// bipredicción `((p0·w0 + p1·w1 + 8) >> 4) + ((o0 + o1 + 1) >> 1)` (8-276). En el par 0, de
/// campo, el peso es el de `refIdx >> 1` (8-284) y la referencia, el campo de la misma paridad
/// del cuadro `refIdx >> 1` si `refIdx` es par y el de la otra si es impar (cláusula 8.4.2.1). L0 = [F2,
/// F1, F0], L1 = [F1, F2, F0].
/// - MB0 (campo superior): L0 2 → F1 superior (120), pesos L0[1] (12, −30); L1 2 → F2 superior
///   (200), pesos L1[1] (6, −6): ((1440 + 1200 + 8) >> 4) + ((−36 + 1) >> 1) = 165 − 18 = 147.
///   Cb: F1 104 (6, 20) y F2 90 (4, 8): (992 >> 4) + 14 = 76. Cr: F1 140 (10, −10) y F2 170
///   (12, −4): (3448 >> 4) + (−13 >> 1) = 215 − 7 = 208.
/// - MB1 (campo inferior): L0 3 → F1 superior (120), pesos L0[1]: (1444 >> 3) − 30 = 150. Cb
///   (628 >> 3) + 20 = 98; Cr (1404 >> 3) − 10 = 165.
/// - MB2 (cuadro, filas 0-15): L0 1 → F1 (120 / 160), pesos L0[1]; L1 2 → F0 (40 / 60), pesos
///   L1[2] (10, 2): pares (1848 >> 4) + (−27 >> 1) = 115 − 14 = 101, impares (2528 >> 4) − 14 =
///   144. Cb: F1 104 (6, 20), F0 80 (7, 1): (1192 >> 4) + 11 = 85. Cr: F1 140 (10, −10), F0 160
///   (5, 5): (2208 >> 4) + (−4 >> 1) = 138 − 2 = 136.
/// - MB3 (cuadro, filas 16-31): L0 2 → F0, pesos L0[2] (5, 7): pares (204 >> 3) + 7 = 32,
///   impares (304 >> 3) + 7 = 45. Cb 80 (9, 0): 724 >> 3 = 90; Cr 160 (7, 3): (1124 >> 3) + 3 =
///   143.
///
/// Sin `>> 1` en el par 0, el MB0 tomaría los pesos L0[2] (5, 7) y L1[2] (10, 2) y saldría
/// ((600 + 2000 + 8) >> 4) + 5 = 168; el MB1 pediría L0[3], que no existe.
const H5_CAMPO: [(u8, u8, u8); 2] = [(147, 76, 208), (150, 98, 165)];
const H5_CUADRO_SUP: [(u8, u8, u8); 2] = [(101, 85, 136), (144, 85, 136)];
const H5_CUADRO_INF: [(u8, u8, u8); 2] = [(32, 90, 143), (45, 90, 143)];

fn comprobar_ponderada_explicita_b_en_campo(entropia: Entropia) {
    use flujos_ponderada_b::{flujo_ponderada_explicita_b_en_campo, H5_REFERENCIAS};
    let frames =
        decodificar_8_y_comprobar_equivalencia_16(&flujo_ponderada_explicita_b_en_campo(entropia));
    assert_eq!(frames.len(), 4);
    let dims = (2 * LADO_MB, 2 * LADO_MB);
    for (img, &((par, impar), (cb, cr))) in frames.iter().zip(H5_REFERENCIAS.iter()) {
        exigir_muestras(
            img,
            ChromaFormat::Yuv420,
            dims,
            |_, y| if y % 2 == 0 { par } else { impar },
            |_, _| cb,
            |_, _| cr,
        );
    }
    // En el par de campo, las filas pares son del MB0 y las impares del MB1; en el de cuadro, las
    // filas 0-15 (croma 0-7) son del MB2 y las demás del MB3.
    let muestra = |x: usize, y: usize, alto_mb: usize| {
        if x < 1 {
            H5_CAMPO[y % 2]
        } else if y < alto_mb {
            H5_CUADRO_SUP[y % 2]
        } else {
            H5_CUADRO_INF[y % 2]
        }
    };
    exigir_muestras(
        &frames[3],
        ChromaFormat::Yuv420,
        dims,
        |x, y| muestra(x / LADO_MB, y, LADO_MB).0,
        |cx, cy| muestra(cx / (LADO_MB / 2), cy, LADO_MB / 2).1,
        |cx, cy| muestra(cx / (LADO_MB / 2), cy, LADO_MB / 2).2,
    );
}

#[test]
fn mbaff_ponderada_explicita_b_en_campo_cavlc() {
    comprobar_ponderada_explicita_b_en_campo(Entropia::Cavlc);
}

#[test]
fn mbaff_ponderada_explicita_b_en_campo_cabac() {
    comprobar_ponderada_explicita_b_en_campo(Entropia::Cabac);
}

// ============================================================================
// Ronda h: QP de un I_PCM en el filtro y empate de POC en la tabla 8-6
// ============================================================================

/// QP del corte de la barrera del `I_PCM`: el máximo (cláusula 7.4.3). Si un `I_PCM` se filtrara con él,
/// α(51) = 255 en luma y α(QPc 39) = 71 en croma (tablas 8-15 y 8-16) alisarían los saltos de 20.
const QP_CORTE_MAXIMO: i32 = 51;
/// `(Y, Cb, Cr)` de los `I_PCM` del par izquierdo y del derecho: saltos de 20 en las tres.
const PCM_IZQUIERDO: (u8, u8, u8) = (100, 90, 160);
const PCM_DERECHO: (u8, u8, u8) = (120, 110, 140);

/// R3 de una revisión: en un `I_PCM`, qPz es 0 en luma y el QPc de QPY 0 en croma (cláusula 8.7.2,
/// y `14595-14596`), sea cual sea el QP del corte. Entre dos `I_PCM`,
/// qPav = 0 y QPc(0) = 0 (tabla 8-15), α(0) = 0 (tabla 8-16) y 8-460 no deja filtrar nada: con el
/// filtro activo y QP de corte 51, la salida es exactamente la de los `I_PCM`.
fn comprobar_i_pcm_mbaff_se_filtra_con_qp_0(entropia: Entropia) {
    let flujo = flujos_mbaff::flujo_i_pcm_con_qp_de_corte(
        entropia,
        QP_CORTE_MAXIMO,
        [PCM_IZQUIERDO, PCM_DERECHO],
    );
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    let lado = |x: usize, ancho: usize| {
        if x < ancho {
            PCM_IZQUIERDO
        } else {
            PCM_DERECHO
        }
    };
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (2 * LADO_MB, 2 * LADO_MB),
        |x, _| lado(x, LADO_MB).0,
        |cx, _| lado(cx, LADO_MB / 2).1,
        |cx, _| lado(cx, LADO_MB / 2).2,
    );
}

#[test]
fn mbaff_un_i_pcm_se_filtra_con_qp_0_cavlc() {
    comprobar_i_pcm_mbaff_se_filtra_con_qp_0(Entropia::Cavlc);
}

#[test]
fn mbaff_un_i_pcm_se_filtra_con_qp_0_cabac() {
    comprobar_i_pcm_mbaff_se_filtra_con_qp_0(Entropia::Cabac);
}

/// R18 de una revisión: con empate de POC, la tabla 8-6 da a un MB de
/// cuadro el campo **inferior** de RefPicList1[0], porque topAbsDiffPOC < bottomAbsDiffPOC es
/// falso. Flujo en [`flujos_mbaff::flujo_directo_empate_de_poc_con_par_de_campos`].
/// - El campo inferior de C apunta al inferior de Y: refPicCol está en Y y MapColToList0 da el
///   índice de Y en RefPicList0 = [Y, C, Z], el 0 (Fld_To_Frm). mvCol es
///   nulo, así que mvL0 = mvL1 = 0.
/// - El B promedia Y con C (8-273): (120 + 40 + 1) >> 1 = 80 en las filas pares (las del campo
///   superior de C, copia de Z) y (120 + 120 + 1) >> 1 = 120 en las impares.
/// - Si se tomara el campo superior, refPicCol estaría en Z (índice 2): 40 y 80.
#[test]
fn mbaff_directo_temporal_con_empate_de_poc_toma_el_campo_inferior() {
    use flujos_mbaff::{CROMA_EMPATE, LUMA_EMPATE_Y, LUMA_EMPATE_Z};
    let promedio = |a: u8, b: u8| ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
    let flujo = flujos_mbaff::flujo_directo_empate_de_poc_con_par_de_campos();
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    // Orden de salida por POC: Z (0), C (2), Y (4), B (6).
    assert_eq!(frames.len(), 4);
    let c = |y: usize| {
        if y % 2 == 0 {
            LUMA_EMPATE_Z
        } else {
            LUMA_EMPATE_Y
        }
    };
    let lumas: [&dyn Fn(usize) -> u8; 4] = [&|_| LUMA_EMPATE_Z, &c, &|_| LUMA_EMPATE_Y, &|y| {
        promedio(LUMA_EMPATE_Y, c(y))
    }];
    for (img, luma) in frames.iter().zip(lumas) {
        exigir_muestras(
            img,
            ChromaFormat::Yuv420,
            (LADO_MB, 2 * LADO_MB),
            |_, y| luma(y),
            |_, _| CROMA_EMPATE,
            |_, _| CROMA_EMPATE,
        );
    }
}

/// Luma esperada del cuadro B de
/// [`flujos_mbaff::flujo_directo_espacial_en_corte_de_continuacion`] en `(x, y)`: el par 0 de
/// campo `I_PCM`, el par 1 con Z desplazada [`flujos_mbaff::DESPLAZAMIENTO_MUESTRAS`] columnas
/// (recortada en el borde, 8-239) y el par 2 con Z sin desplazar.
fn luma_b_continuacion(x: usize, y: usize) -> u8 {
    use flujos_mbaff::{
        luma_rampa, DESPLAZAMIENTO_MUESTRAS, LUMA_CAMPO_INFERIOR, LUMA_CAMPO_SUPERIOR,
        PARES_CONTINUACION,
    };
    let ultima = PARES_CONTINUACION * LADO_MB - 1;
    match x / LADO_MB {
        0 if y % 2 == 0 => LUMA_CAMPO_SUPERIOR,
        0 => LUMA_CAMPO_INFERIOR,
        1 => luma_rampa((x + DESPLAZAMIENTO_MUESTRAS).min(ultima)),
        _ => luma_rampa(x),
    }
}

/// S11 de una revisión: colZeroFlag de un cuadro MBAFF no depende de la vista que dejó el
/// corte anterior. Flujo en [`flujos_mbaff::flujo_directo_espacial_en_corte_de_continuacion`]; el
/// segundo corte del cuadro B empieza justo después de un par de campo y RefPicList1[0] es C, un
/// par de campos decodificados (RefPicList0 = [Z, C] y RefPicList1 = [C, Z] por POC, 8.2.4.2.3,
/// ; una entrada activa en cada una).
/// - Par 1 (`B_L0_16x16`): su izquierda es de otro corte y no está disponible (6.4.8,
///   ). El superior tiene predictor nulo y vector (16, 0); el inferior hereda ese
///   vector de B (8-211). Luma: Z desplazada 4 columnas (8-223 y 8-239,
///   y `12321`).
/// - Par 2 (`B_Direct_16x16`, directo espacial): refIdxL0 = MinPositive de los vecinos = 0 y
///   refIdxL1 = −1 (8-184 y 8-185), así que solo predice de L0 (tabla 8-9 y 8-271,
///   ). Su predictor sería (16, 0) (8-207 y 8-211).
/// - colPic es el campo superior de C, porque |4 − 2| < |6 − 2| (tabla 8-6),
///   y su coubicado es un `P_Skip` con refIdxCol 0 y mvCol nulo: colZeroFlag = 1
///   . Con refIdxL0 = 0 el vector se anula: el
///   par 2 copia Z tal cual.
/// - Si colZeroFlag no se aplicara (la vista de campo del par 0 tomada por una imagen de campo),
///   el par 2 saldría desplazado 4 columnas, como el par 1.
#[test]
fn mbaff_directo_espacial_en_corte_de_continuacion_tras_un_par_de_campo_aplica_col_zero() {
    use flujos_mbaff::{luma_rampa, CROMA_CONTINUACION, PARES_CONTINUACION};
    let flujo = flujos_mbaff::flujo_directo_espacial_en_corte_de_continuacion();
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    // Orden de salida por POC: Z (0), B (2), C (4).
    assert_eq!(frames.len(), 3);
    let dims = (PARES_CONTINUACION * LADO_MB, 2 * LADO_MB);
    let lumas: [&dyn Fn(usize, usize) -> u8; 3] =
        [&|x, _| luma_rampa(x), &luma_b_continuacion, &|x, _| {
            luma_rampa(x)
        }];
    for (img, luma) in frames.iter().zip(lumas) {
        exigir_muestras(
            img,
            ChromaFormat::Yuv420,
            dims,
            luma,
            |_, _| CROMA_CONTINUACION,
            |_, _| CROMA_CONTINUACION,
        );
    }
}

/// S5 de una revisión: un cuadro MBAFF de más de 8 bits (aquí, uno de 8 bits por
/// [`Decoder::con_muestras_de_16_bits`]) cuenta como de 16 bits en sus cortes de continuación,
/// que comprueban la profundidad de sus referencias con la de la imagen en curso. Mismo flujo que
/// la barrera anterior: su cuadro B tiene un segundo corte con listas no vacías.
#[test]
fn mbaff_cuadro_b_de_varios_cortes_por_la_ruta_de_16_bits() {
    use flujos_mbaff::PARES_CONTINUACION;
    let flujo = flujos_mbaff::flujo_directo_espacial_en_corte_de_continuacion();
    let frames = Decoder::con_muestras_de_16_bits()
        .decode_stream(&flujo)
        .expect("un cuadro MBAFF de varios cortes B por la ruta de 16 bits");
    assert_eq!(frames.len(), 3);
    let b = frames[1]
        .as_bits16()
        .expect("se esperaba DecodedFrame::Bits16");
    let ancho = PARES_CONTINUACION * LADO_MB;
    assert_eq!((b.width, b.height), (ancho, 2 * LADO_MB));
    for y in 0..b.height {
        for x in 0..ancho {
            assert_eq!(
                b.y[y * ancho + x],
                u16::from(luma_b_continuacion(x, y)),
                "Y ({x}, {y})"
            );
        }
    }
}
