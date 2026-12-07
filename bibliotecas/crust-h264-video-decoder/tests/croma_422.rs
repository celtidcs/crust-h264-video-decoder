//! Barreras sintéticas del formato de croma 4:2:2 progresivo (`ChromaArrayType = 2`,
//! UIT-T H.264 V15 08/2024).
//!
//! Cubre las doce barreras B1–B12, diseñadas desde la norma, junto con
//! las adiciones de una revisión de los criterios y todos los
//! criterios (a)–(p) del soporte de 4:2:2:
//! - B1 y B2a/B2b: Chroma DC 2×4 CAVLC (`nC = -2`, tabla 9-9b) y CABAC (`ctxIdxInc` ec. 9-22 con
//!   posición dispersa, último implícito `idx = 7` y tope `c2 <= 3` ec. 9-24).
//! - B3a/B3b/B3c: `qPDC = QP′C + 3` en frontera 36, errata a 10 bits y `< 36`.
//! - B4: vecinos Chroma AC en rejilla `8×16` (`idx = 6` frente a `idx = 2`).
//! - B5a/B5b/B5c: predicción intra croma `8×16` (`Plane` `yCF = 4`, `DC` 8 bloques, `Hor`, `Ver`).
//! - B6: MC vertical de croma 4:2:2 (`mv_y >> 2`, `(mv_y & 3) << 1`, recorte superior e inferior).
//! - B7a/B7b/B7c: desbloqueo `y = 4, 8, 12` y `x = 4` con `t8x8 = 1` (Intra `I_8x8` e Inter
//!   `P_L0_16x16` en `b8 = 0` y `b8 = 2`) y mapeo vertical `bS` (`y / 4`).
//! - B8a/B8b: `I_PCM` 4:2:2 a 8 bits (512 B) y 10 bits (640 B + desbloqueo `qPp = 0`).
//! - B9a/B9b: ponderada explícita 4:2:2 en P y B a 10 bits (`o0 + o1` impar en 16 filas).
//! - B10: `second_chroma_qp_index_offset != chroma_qp_index_offset` (`-12` frente a `+12`).
//! - B11a/B11b: profundidades asimétricas (`9/10`, `10/9` intra y desbloqueo) y `14/14` bits
//!   (`qPDC = 78` y `3`).
//! - B12a/B12b: recorte vertical impar (`CropUnitY = 1`) y listas `ScalingList4x4[1, 2]` inmunes
//!   a `ScalingList8x8[0]`.
//! - Criterio (l): toda barrera de 8 bits se decodifica por [`Decoder::new`] (`Bits8`) y por
//!   [`Decoder::con_muestras_de_16_bits`] (`Bits16`) exigiendo equivalencia muestra a muestra.
//! - Criterios (a) y (p): 4:4:4 sigue rechazado y un `I_PCM` 4:2:2 truncado devuelve `Truncated`.

#[path = "comun/cabac.rs"]
mod cabac;
#[path = "croma_422/entropia.rs"]
mod entropia;
#[path = "croma_422/flujos.rs"]
mod flujos;

use crust_h264_video_decoder::{ChromaFormat, DecodeError, Decoder, Frame};
use flujos::{BordesIntraCroma, Entropia, LADO_MB_LUMA};

/// Decodifica un flujo 4:2:2 de 8 bits con [`Decoder::new`] (`Bits8`) y con
/// [`Decoder::con_muestras_de_16_bits`] (`Bits16`), y exige igualdad muestra a muestra en los tres
/// planos (criterio (l) del soporte de 4:2:2).
fn decodificar_8_y_comprobar_equivalencia_16(flujo: &[u8]) -> Vec<Frame<u8>> {
    let f8: Vec<Frame<u8>> = Decoder::new()
        .decode_stream(flujo)
        .expect("decodificar flujo 4:2:2 de 8 bits")
        .into_iter()
        .map(|img| {
            img.as_bits8()
                .expect("se esperaba DecodedFrame::Bits8")
                .clone()
        })
        .collect();
    let f16: Vec<Frame<u16>> = Decoder::con_muestras_de_16_bits()
        .decode_stream(flujo)
        .expect("decodificar flujo 4:2:2 de 8 bits por la ruta de 16 bits")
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

/// Decodifica un flujo 4:2:2 de 9 a 14 bits y extrae todos los fotogramas como [`Frame<u16>`].
fn decodificar_16(flujo: &[u8]) -> Vec<Frame<u16>> {
    Decoder::new()
        .decode_stream(flujo)
        .expect("decodificar flujo 4:2:2 de alta profundidad")
        .into_iter()
        .map(|img| {
            img.as_bits16()
                .expect("se esperaba DecodedFrame::Bits16")
                .clone()
        })
        .collect()
}

/// Comprueba formato [`ChromaFormat::Yuv422`], dimensiones `ancho × alto` (croma `ancho/2 × alto`),
/// profundidades y cada muestra de los tres planos de `img`.
fn exigir_muestras_422<M: Copy + Into<u16>>(
    img: &Frame<M>,
    dims: (usize, usize),
    bits: (u8, u8),
    y_esp: impl Fn(usize, usize) -> u16,
    u_esp: impl Fn(usize, usize) -> u16,
    v_esp: impl Fn(usize, usize) -> u16,
) {
    assert_eq!(img.chroma_format, ChromaFormat::Yuv422);
    assert_eq!((img.bit_depth_luma, img.bit_depth_chroma), bits);
    assert_eq!((img.width, img.height), dims);
    assert_eq!(
        (img.chroma_width(), img.chroma_height()),
        (dims.0 / 2, dims.1)
    );
    assert!(img.is_valid());
    for y in 0..img.height {
        for x in 0..img.width {
            assert_eq!(
                img.y[y * img.width + x].into(),
                y_esp(x, y),
                "luma ({x}, {y})"
            );
        }
    }
    let cw = img.chroma_width();
    let ch = img.chroma_height();
    for y in 0..ch {
        for x in 0..cw {
            assert_eq!(img.u[y * cw + x].into(), u_esp(x, y), "Cb ({x}, {y})");
            assert_eq!(img.v[y * cw + x].into(), v_esp(x, y), "Cr ({x}, {y})");
        }
    }
}

// ============================================================================
// B1 y B2 — Chroma DC 2×4 en CAVLC (nC = -2, tabla 9-9b) y CABAC (ec. 9-22, 9-24)
// ============================================================================

/// Coeficientes de B1 y B2a: Cb `tc=5, t1=3, tz=2`; Cr `tc=8, t1=3` (`idx = 7` implícito en CABAC,
/// `total_zeros` ausente en CAVLC).
const DC_B1_CB: [i32; 8] = [2, 1, -1, 0, 0, 1, -1, 0];
const DC_B1_CR: [i32; 8] = [1, -1, 1, -1, 1, -1, 1, 1];
/// Salida esperada (4×2 bloques de 4×4) para [`DC_B1_CB`] y [`DC_B1_CR`] a `QPY = 26` (`qPDC = 29`,
/// escaneo ec. 8-305, Hadamard 8-325 `13364-13374`, ec. 8-329 `13401-13404`).
const ESP_B1_CB: [[u16; 2]; 4] = [[130, 133], [133, 130], [128, 130], [126, 133]];
const ESP_B1_CR: [[u16; 2]; 4] = [[130, 126], [126, 130], [135, 130], [130, 126]];

#[test]
fn b1_croma_dc_2x4_cavlc_nc_menos2_y_tabla_9_9b() {
    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b1_b2_croma_dc(
        Entropia::Cavlc,
        DC_B1_CB,
        DC_B1_CR,
    ));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |x, y| ESP_B1_CB[y / 4][x / 4],
        |x, y| ESP_B1_CR[y / 4][x / 4],
    );
}

#[test]
fn b2a_croma_dc_2x4_cabac_ctx_ec_9_22_y_ultimo_implicito() {
    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b1_b2_croma_dc(
        Entropia::Cabac,
        DC_B1_CB,
        DC_B1_CR,
    ));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |x, y| ESP_B1_CB[y / 4][x / 4],
        |x, y| ESP_B1_CR[y / 4][x / 4],
    );
}

#[test]
fn b2b_croma_dc_2x4_cabac_posicion_dispersa_y_tope_c2_en_3() {
    // Revisión de los criterios (d):
    // - Cb = [0, 0, 0, 0, 1, 0, 1, 0]: en levelListIdx = 4, levelListIdx/2 = 2 mientras el número
    //   de significativos previos es 0 -> mata usar el contador de significativos en ec. 9-22
    //   .
    //   c = [[0,0],[0,0],[0,1],[1,0]] -> f = [[2,0],[-2,0],[0,2],[0,-2]] -> dc = 72*f ->
    //   r = [[2,0],[-2,0],[0,2],[0,-2]] -> Cb = [[130,128],[126,128],[128,130],[128,126]].
    // - Cr = [2, -2, 3, -3, 2, 0, 0, 0]: cinco coeficientes con |nivel| >= 2 que saturan
    //   numDecodAbsLevelGt1 en 3 (`Min(4 - 1, ...)`, ec. 9-24).
    //   c = [[2,3],[-2,0],[-3,0],[2,0]] -> f = [[2,-4],[4,-2],[12,6],[2,-4]] -> dc = 72*f ->
    //   r = [[2,-4],[5,-2],[14,7],[2,-4]] -> Cr = [[130,124],[133,126],[142,135],[130,124]].
    const DC_CB: [i32; 8] = [0, 0, 0, 0, 1, 0, 1, 0];
    const DC_CR: [i32; 8] = [2, -2, 3, -3, 2, 0, 0, 0];
    const ESP_CB: [[u16; 2]; 4] = [[130, 128], [126, 128], [128, 130], [128, 126]];
    const ESP_CR: [[u16; 2]; 4] = [[130, 124], [133, 126], [142, 135], [130, 124]];

    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b1_b2_croma_dc(
        Entropia::Cabac,
        DC_CB,
        DC_CR,
    ));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |x, y| ESP_CB[y / 4][x / 4],
        |x, y| ESP_CR[y / 4][x / 4],
    );
}

// ============================================================================
// B3 — Decuantización DC 2×4 con qPDC = QP′C + 3 (ec. 8-327..8-329)
// ============================================================================

fn comprobar_b3a(entropia: Entropia) {
    // 8/8 bits, QPY = 35 -> QPC = QP′C = 33 -> qPDC = 36 (>= 36, ec. 8-328):
    // dc = 1 * 160 << 0 = 160 -> r = (160 + 32) >> 6 = 3 -> Cb = 131 (olvidar +3 da 130).
    let salida =
        decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b3_qpdc(entropia, 8, 9, 1));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |_, _| 131,
        |_, _| 128,
    );
}

fn comprobar_b3b(entropia: Entropia) {
    // 10/10 bits, QPY = 25 -> QPC = 25, QP′C = 37 -> qPDC = 40 (>= 36, ec. 8-328):
    // dc = 1 * 256 << 0 = 256 -> r = 4 -> Cb = 516 (errata PDF con qP=37 da 515).
    let salida = decodificar_16(&flujos::flujo_b3_qpdc(entropia, 10, -1, 1));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (10, 10),
        |_, _| 512,
        |_, _| 516,
        |_, _| 512,
    );
}

fn comprobar_b3c(entropia: Entropia) {
    // 8/8 bits, QPY = 24 -> QPC = QP′C = 24 -> qPDC = 27 (< 36, ec. 8-329):
    // dc = (4 * 224 + 2) >> 2 = 224 -> r = 4 -> Cb = 132 (olvidar +3 da 131).
    let salida =
        decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b3_qpdc(entropia, 8, -2, 4));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |_, _| 132,
        |_, _| 128,
    );
}

#[test]
fn b3a_qpdc_frontera_36_cavlc() {
    comprobar_b3a(Entropia::Cavlc);
}

#[test]
fn b3a_qpdc_frontera_36_cabac() {
    comprobar_b3a(Entropia::Cabac);
}

#[test]
fn b3b_qpdc_10_bits_errata_13399_cavlc() {
    comprobar_b3b(Entropia::Cavlc);
}

#[test]
fn b3b_qpdc_10_bits_errata_13399_cabac() {
    comprobar_b3b(Entropia::Cabac);
}

#[test]
fn b3c_qpdc_rama_menor_36_cavlc() {
    comprobar_b3c(Entropia::Cavlc);
}

#[test]
fn b3c_qpdc_rama_menor_36_cabac() {
    comprobar_b3c(Entropia::Cabac);
}

// ============================================================================
// B4 — Vecinos Chroma AC en rejilla 8×16 (idx = 6 vs idx = 2, cláusula 6.4.11.5)
// ============================================================================

fn comprobar_b4(entropia: Entropia) {
    // MB (0,0) idx = 6 (x=0..3, y=12..15): d[0][1] = d[1][0] = 256 -> IDCT 4×4 (cláusula 8.5.12.2):
    const RES_MB0_IDX6: [[i16; 4]; 4] =
        [[8, 6, 2, 0], [6, 4, 0, -2], [2, 0, -4, -6], [0, -2, -6, -8]];
    // Fila y = 15 de MB (0,0) en x=0..3 es [128, 126, 122, 120] -> pred DC de x=0..3 en MB (0,1)
    // = (128+126+122+120+2)>>2 = 124 (ec. 8-134 para idx=0 y ec. 8-140 para idx=2, 4, 6;
    // ). En idx=0 (y=16..19) se suma r_row = [4, 2, -2, -4].
    const RES_MB1_IDX0: [i16; 4] = [4, 2, -2, -4];

    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b4_vecinos_ac(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, 2 * LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |x, y| {
            if y < 12 {
                128
            } else if y < 16 {
                if x < 4 {
                    (128 + RES_MB0_IDX6[y - 12][x]) as u16
                } else {
                    128
                }
            } else if x < 4 {
                if y < 20 {
                    (124 + RES_MB1_IDX0[x]) as u16
                } else {
                    124
                }
            } else {
                128
            }
        },
        |_, _| 128,
    );
}

#[test]
fn b4_vecinos_croma_ac_rejilla_8x16_cavlc() {
    comprobar_b4(Entropia::Cavlc);
}

#[test]
fn b4_vecinos_croma_ac_rejilla_8x16_cabac() {
    comprobar_b4(Entropia::Cabac);
}

// ============================================================================
// B5 — Predicción intra de croma 8×16: Plane, DC, Horizontal y Vertical
// ============================================================================

fn comprobar_b5a_plane(entropia: Entropia) {
    // cláusula 8.3.4.4 ec. 8-144..8-149 con xCF = 0, yCF = 4:
    // H = 224, V = 3264 -> a = 5696, b = 119, c = (5*3264 + 32) >> 6 = 255.
    // Borde izquierdo no lineal para matar yCF = 0 y el multiplicador 34 en c (crítica (g)).
    const SUP_CB: [u16; 8] = [100, 104, 108, 112, 116, 120, 124, 128];
    const IZQ_CB: [u16; 16] = [
        100, 100, 100, 100, 100, 100, 100, 100, 116, 132, 148, 164, 180, 196, 212, 228,
    ];
    let bordes = BordesIntraCroma {
        esquina: (100, 128),
        superior: (SUP_CB, [128; 8]),
        izquierdo: (IZQ_CB, [128; 16]),
    };

    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b5_intra_croma(
        entropia, 3, &bordes,
    ));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (2 * LADO_MB_LUMA, 2 * LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |x, y| match (x < 8, y < 16) {
            (true, true) => 100,
            (false, true) => SUP_CB[x - 8],
            (true, false) => IZQ_CB[y - 16],
            (false, false) => {
                let (lx, ly) = ((x - 8) as i32, (y - 16) as i32);
                ((5696 + 119 * (lx - 3) + 255 * (ly - 7) + 16) >> 5).clamp(0, 255) as u16
            }
        },
        |_, _| 128,
    );
}

fn comprobar_b5b_dc(entropia: Entropia) {
    // cláusula 8.3.4.1 ec. 8-132..8-141: los 8 bloques 4×4 de MB (1, 1).
    const SUP_CB: [u16; 8] = [40, 40, 40, 40, 120, 120, 120, 120];
    const IZQ_CB: [u16; 16] = [
        60, 60, 60, 60, 100, 100, 100, 100, 160, 160, 160, 160, 220, 220, 220, 220,
    ];
    const BLOQUES_MB11: [[u16; 2]; 4] = [[50, 120], [100, 110], [160, 140], [220, 170]];
    let bordes = BordesIntraCroma {
        esquina: (128, 128),
        superior: (SUP_CB, [128; 8]),
        izquierdo: (IZQ_CB, [128; 16]),
    };

    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b5_intra_croma(
        entropia, 0, &bordes,
    ));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (2 * LADO_MB_LUMA, 2 * LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |x, y| match (x < 8, y < 16) {
            (true, true) => 128,
            (false, true) => SUP_CB[x - 8],
            (true, false) => IZQ_CB[y - 16],
            (false, false) => BLOQUES_MB11[(y - 16) / 4][(x - 8) / 4],
        },
        |_, _| 128,
    );
}

fn comprobar_b5c_horizontal(entropia: Entropia) {
    // cláusula 8.3.4.2: copia p[-1, y] en toda la fila para las 16 filas.
    const IZQ_CB: [u16; 16] = [
        20, 32, 44, 56, 68, 80, 92, 104, 116, 128, 140, 152, 164, 176, 188, 200,
    ];
    const IZQ_CR: [u16; 16] = [
        220, 208, 196, 184, 172, 160, 148, 136, 124, 112, 100, 88, 76, 64, 52, 40,
    ];
    let bordes = BordesIntraCroma {
        esquina: (128, 128),
        superior: ([128; 8], [128; 8]),
        izquierdo: (IZQ_CB, IZQ_CR),
    };

    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b5_intra_croma(
        entropia, 1, &bordes,
    ));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (2 * LADO_MB_LUMA, 2 * LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |_, y| if y < 16 { 128 } else { IZQ_CB[y - 16] },
        |_, y| if y < 16 { 128 } else { IZQ_CR[y - 16] },
    );
}

fn comprobar_b5c_vertical(entropia: Entropia) {
    // cláusula 8.3.4.3: copia p[x, -1] en las 16 filas (x = 0..7).
    const SUP_CB: [u16; 8] = [30, 55, 80, 105, 130, 155, 180, 205];
    const SUP_CR: [u16; 8] = [210, 185, 160, 135, 110, 85, 60, 35];
    let bordes = BordesIntraCroma {
        esquina: (128, 128),
        superior: (SUP_CB, SUP_CR),
        izquierdo: ([128; 16], [128; 16]),
    };

    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b5_intra_croma(
        entropia, 2, &bordes,
    ));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (2 * LADO_MB_LUMA, 2 * LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |x, _| if x < 8 { 128 } else { SUP_CB[x - 8] },
        |x, _| if x < 8 { 128 } else { SUP_CR[x - 8] },
    );
}

#[test]
fn b5a_intra_croma_plane_8x16_ycf_4_cavlc() {
    comprobar_b5a_plane(Entropia::Cavlc);
}

#[test]
fn b5a_intra_croma_plane_8x16_ycf_4_cabac() {
    comprobar_b5a_plane(Entropia::Cabac);
}

#[test]
fn b5b_intra_croma_dc_8_bloques_cavlc() {
    comprobar_b5b_dc(Entropia::Cavlc);
}

#[test]
fn b5b_intra_croma_dc_8_bloques_cabac() {
    comprobar_b5b_dc(Entropia::Cabac);
}

#[test]
fn b5c_intra_croma_horizontal_16_filas_cavlc() {
    comprobar_b5c_horizontal(Entropia::Cavlc);
}

#[test]
fn b5c_intra_croma_horizontal_16_filas_cabac() {
    comprobar_b5c_horizontal(Entropia::Cabac);
}

#[test]
fn b5c_intra_croma_vertical_16_filas_cavlc() {
    comprobar_b5c_vertical(Entropia::Cavlc);
}

#[test]
fn b5c_intra_croma_vertical_16_filas_cabac() {
    comprobar_b5c_vertical(Entropia::Cabac);
}

// ============================================================================
// B6 — Compensación de movimiento vertical de croma 4:2:2 (ec. 8-231..8-234)
// ============================================================================

/// Interpolación bilineal normativa 4:2:2 (cláusula 8.4.2.2 ec. 8-231..8-234 y
/// cláusula 8.4.2.2.2 ec. 8-262..8-270 `12407-12449`) sobre una referencia `8×32`.
fn mc_croma_422_esp(
    ref_fn: impl Fn(usize, usize) -> u16,
    x: usize,
    y: usize,
    mv: (i32, i32),
) -> u16 {
    let x_int = x as i32 + (mv.0 >> 3);
    let x_frac = mv.0 & 7;
    let y_int = y as i32 + (mv.1 >> 2);
    let y_frac = (mv.1 & 3) << 1;
    let x0 = x_int.clamp(0, 7) as usize;
    let x1 = (x_int + 1).clamp(0, 7) as usize;
    let y0 = y_int.clamp(0, 31) as usize;
    let y1 = (y_int + 1).clamp(0, 31) as usize;
    let a = i32::from(ref_fn(x0, y0));
    let b = i32::from(ref_fn(x1, y0));
    let c = i32::from(ref_fn(x0, y1));
    let d = i32::from(ref_fn(x1, y1));
    (((8 - x_frac) * (8 - y_frac) * a
        + x_frac * (8 - y_frac) * b
        + (8 - x_frac) * y_frac * c
        + x_frac * y_frac * d
        + 32)
        >> 6) as u16
}

fn comprobar_b6(entropia: Entropia) {
    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b6_mc_vertical(entropia));
    assert_eq!(salida.len(), 2);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, 2 * LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        flujos::ref_cb_b6,
        flujos::ref_cr_b6,
    );
    exigir_muestras_422(
        &salida[1],
        (LADO_MB_LUMA, 2 * LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |x, y| {
            let mv = if y < 16 { (0, -3) } else { (3, 5) };
            mc_croma_422_esp(flujos::ref_cb_b6, x, y, mv)
        },
        |x, y| {
            let mv = if y < 16 { (0, -3) } else { (3, 5) };
            mc_croma_422_esp(flujos::ref_cr_b6, x, y, mv)
        },
    );
}

#[test]
fn b6_mc_vertical_croma_422_pos_y_neg_cavlc() {
    comprobar_b6(Entropia::Cavlc);
}

#[test]
fn b6_mc_vertical_croma_422_pos_y_neg_cabac() {
    comprobar_b6(Entropia::Cabac);
}

// ============================================================================
// B7 — Desbloqueo 4:2:2: I_8x8 (y = 4, 8, 12 y x = 4), P 8×8 y bS vertical
// ============================================================================

fn comprobar_b7a(entropia: Entropia) {
    // I_8x8 (`t8x8 = 1`), QPY = 34, QPC = 32, bS = 3, α = 32, β = 9, tC = 4 (cláusula 8.7 paso 3e.iv,
    // ):
    // - Cb filtra los tres bordes horizontales y = 4, 8 y 12:
    const CB_COL: [u16; 16] = [
        135, 135, 135, 133, 132, 130, 130, 127, 124, 121, 121, 123, 124, 126, 126, 126,
    ];
    // - Cr (previo 133 en x=0..3 y 124 en x=4..7) filtra el borde vertical x = 4 en las 16 filas:
    //   δ = Clip3(-4, 4, (-36 + 9 + 4) >> 3) = -3 -> (x=3, x=4) = (130, 127).
    const CR_FILA: [u16; 8] = [133, 133, 133, 130, 127, 124, 124, 124];

    let salida =
        decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b7a_desbloqueo_i8x8(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |_, y| CB_COL[y],
        |x, _| CR_FILA[x],
    );
}

fn comprobar_b7b(entropia: Entropia, bloque_8x8: usize) {
    // P_L0_16x16 con t8x8 = 1, QPY = 34 (QPC = 32, tC_croma = 3), un solo 8×8 codificado (b8 = 0
    // o b8 = 2) con LumaLevel8x8[b8][0] = 1 -> d[0][0] = 256 -> r = +4 -> luma 132 en ese 8×8.
    // Luma filtra x = 8 e y = 8 (bS = 2, α = 40, β = 10, tC0 = 2); croma filtra y = 4 y 8 (b8=0)
    // o y = 8 y 12 (b8=2) solo en cols x = 0..3.
    const CB_SIN: [u16; 16] = [
        140, 140, 140, 140, 128, 128, 128, 128, 116, 116, 116, 116, 128, 128, 128, 128,
    ];
    const CR_SIN: [u16; 16] = [
        116, 116, 116, 116, 128, 128, 128, 128, 140, 140, 140, 140, 128, 128, 128, 128,
    ];
    const CB_B8_0: [u16; 16] = [
        140, 140, 140, 137, 131, 128, 128, 125, 119, 116, 116, 116, 128, 128, 128, 128,
    ];
    const CR_B8_0: [u16; 16] = [
        116, 116, 116, 119, 125, 128, 128, 131, 137, 140, 140, 140, 128, 128, 128, 128,
    ];
    const CB_B8_2: [u16; 16] = [
        140, 140, 140, 140, 128, 128, 128, 125, 119, 116, 116, 119, 125, 128, 128, 128,
    ];
    const CR_B8_2: [u16; 16] = [
        116, 116, 116, 116, 128, 128, 128, 131, 137, 140, 140, 137, 131, 128, 128, 128,
    ];
    let (cb_izq, cr_izq) = if bloque_8x8 == 0 {
        (&CB_B8_0, &CR_B8_0)
    } else {
        (&CB_B8_2, &CR_B8_2)
    };

    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b7b_desbloqueo_p_8x8(
        entropia, bloque_8x8,
    ));
    assert_eq!(salida.len(), 2);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |_, y| CB_SIN[y],
        |_, y| CR_SIN[y],
    );
    exigir_muestras_422(
        &salida[1],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |x, y| {
            if bloque_8x8 == 0 {
                match (x, y) {
                    (0..=5, 0..=5) => 132,
                    (6..=7, 0..=5) | (0..=5, 6..=7) => 131,
                    (6..=7, 6..=7) => 130,
                    (8..=9, 0..=7) | (0..=7, 8..=9) => 129,
                    _ => 128,
                }
            } else {
                match (x, y) {
                    (0..=5, 10..=15) => 132,
                    (6..=7, 10..=15) | (0..=5, 9) => 131,
                    (0..=5, 7..=8) | (6..=7, 8..=9) => 130,
                    (0..=7, 6) | (6..=7, 7) | (8..=9, 8..=15) => 129,
                    _ => 128,
                }
            }
        },
        |x, y| if x < 4 { cb_izq[y] } else { CB_SIN[y] },
        |x, y| if x < 4 { cr_izq[y] } else { CR_SIN[y] },
    );
}

fn comprobar_b7c(entropia: Entropia) {
    // 2×1 MBs, QPY = 34 (QPC = 32, tC_croma = 3): MB 0 P_Skip, MB 1 P_L0_16x16 blk 2 (x=16..19,
    // y=4..7) con c[0] = 1 -> d[0][0] = 512 -> r = +8 -> Y = 136 antes del filtro.
    // Borde vertical x = 8 de croma: bS = 2 solo en y = 4..7 (mapeo y / 4, cláusula 8.7.2),
    // δ = ±3 -> Cb (120|136 -> 123|133) y Cr (136|120 -> 133|123) en y = 4..7.
    // A continuación, dentro del propio MB 1 (cláusula 8.7 paso 3e.iv;
    // JM `loop_filter.h:87-90` y `loopFilter.c:656-660`), los bordes horizontales de croma
    // y = 4 e y = 8 toman bS = 2 de luma (2*8, 4) = (16, 4) y (16, 8):
    // en x = 8 el escalón creado por el borde vertical (136|133 en y = 4 y 133|136 en y = 8)
    // sufre δ = ∓1 -> Cb(8,3) = 135, Cb(8,4) = 134, Cb(8,7) = 134, Cb(8,8) = 135 (y simétrico
    // en Cr). MB 0 ya terminó antes que MB 1, así que x = 7 queda en 123/133.
    const Y_ZONA: [[u16; 8]; 8] = [
        [128, 128, 129, 129, 129, 129, 128, 128], // y = 2
        [128, 128, 130, 130, 130, 130, 128, 128], // y = 3
        [130, 131, 131, 132, 132, 131, 131, 130], // y = 4
        [130, 131, 132, 132, 132, 132, 131, 130], // y = 5
        [130, 131, 131, 132, 132, 131, 131, 130], // y = 6
        [130, 131, 131, 132, 132, 131, 131, 130], // y = 7
        [128, 128, 130, 130, 130, 130, 128, 128], // y = 8
        [128, 128, 129, 129, 129, 129, 128, 128], // y = 9
    ];

    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_b7c_desbloqueo_bs_vertical(entropia),
    );
    assert_eq!(salida.len(), 2);
    exigir_muestras_422(
        &salida[1],
        (2 * LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |x, y| {
            if (14..22).contains(&x) && (2..10).contains(&y) {
                Y_ZONA[y - 2][x - 14]
            } else {
                128
            }
        },
        |x, y| match (x, y) {
            (7, 4..=7) => 123,
            (8, 3 | 8) => 135,
            (8, 4 | 7) => 134,
            (8, 5..=6) => 133,
            (0..=7, _) => 120,
            _ => 136,
        },
        |x, y| match (x, y) {
            (7, 4..=7) => 133,
            (8, 3 | 8) => 121,
            (8, 4 | 7) => 122,
            (8, 5..=6) => 123,
            (0..=7, _) => 136,
            _ => 120,
        },
    );
}

#[test]
fn b7a_desbloqueo_i8x8_y4_y8_y12_y_x4_cavlc() {
    comprobar_b7a(Entropia::Cavlc);
}

#[test]
fn b7a_desbloqueo_i8x8_y4_y8_y12_y_x4_cabac() {
    comprobar_b7a(Entropia::Cabac);
}

#[test]
fn b7b_desbloqueo_inter_8x8_bloque_superior_cavlc() {
    comprobar_b7b(Entropia::Cavlc, 0);
}

#[test]
fn b7b_desbloqueo_inter_8x8_bloque_superior_cabac() {
    comprobar_b7b(Entropia::Cabac, 0);
}

#[test]
fn b7b_desbloqueo_inter_8x8_bloque_inferior_cavlc() {
    comprobar_b7b(Entropia::Cavlc, 2);
}

#[test]
fn b7b_desbloqueo_inter_8x8_bloque_inferior_cabac() {
    comprobar_b7b(Entropia::Cabac, 2);
}

#[test]
fn b7c_desbloqueo_bs_vertical_mapeo_y_entre_4_cavlc() {
    comprobar_b7c(Entropia::Cavlc);
}

#[test]
fn b7c_desbloqueo_bs_vertical_mapeo_y_entre_4_cabac() {
    comprobar_b7c(Entropia::Cabac);
}

// ============================================================================
// B8 — I_PCM 4:2:2 a 8 bits (512 B) y 10 bits (640 B + desbloqueo qPp = 0)
// ============================================================================

fn comprobar_b8a(entropia: Entropia) {
    // MB 0 I_PCM (512 B): Y = 100, Cb = 110 (y<8) / 190 (y>=8), Cr = 60 (y<8) / 210 (y>=8).
    // MB 1 I_16x16_2_2_0: solo vecino izquierdo disponible -> pred DC copia 110/190 (Cb) y 60/210
    // (Cr) en las dos mitades (cláusula 8.3.4.1 ec. 8-133/137/139); Cb idx = 4 (x=8..11, y=8..11) suma
    // r_row = [4, 2, -2, -4] (QPY = 26 -> d[0][1] = 256).
    const RES_AC0: [i16; 4] = [4, 2, -2, -4];

    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b8a_ipcm_8bits(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (2 * LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |_, _| 100,
        |x, y| {
            let base = if y < 8 { 110i16 } else { 190i16 };
            if (8..12).contains(&x) && (8..12).contains(&y) {
                (base + RES_AC0[x - 8]) as u16
            } else {
                base as u16
            }
        },
        |_, y| if y < 8 { 60 } else { 210 },
    );
}

fn comprobar_b8b(entropia: Entropia) {
    // 10/10 bits, 640 B I_PCM (500, 500, 540) + MB 1 (QPY = 40, QPC = 36, qPDC = 51 -> r = ±14 ->
    // Cb 514, Cr 526). Desbloqueo x = 8 con qPp = QPC(QPY=0) = 0 -> qPav = 19, α = 24 > 14, β = 12:
    // Cb (500|514) -> (504|511); Cr (540|526) -> (537|530) en todas las filas y = 0..15.
    let salida = decodificar_16(&flujos::flujo_b8b_ipcm_10bits_desbloqueo(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (2 * LADO_MB_LUMA, LADO_MB_LUMA),
        (10, 10),
        |_, _| 500,
        |x, _| match x {
            0..=6 => 500,
            7 => 504,
            8 => 511,
            _ => 514,
        },
        |x, _| match x {
            0..=6 => 540,
            7 => 537,
            8 => 530,
            _ => 526,
        },
    );
}

#[test]
fn b8a_ipcm_422_8_bits_512_bytes_cavlc() {
    comprobar_b8a(Entropia::Cavlc);
}

#[test]
fn b8a_ipcm_422_8_bits_512_bytes_cabac() {
    comprobar_b8a(Entropia::Cabac);
}

#[test]
fn b8b_ipcm_422_10_bits_640_bytes_y_desbloqueo_cavlc() {
    comprobar_b8b(Entropia::Cavlc);
}

#[test]
fn b8b_ipcm_422_10_bits_640_bytes_y_desbloqueo_cabac() {
    comprobar_b8b(Entropia::Cabac);
}

// ============================================================================
// B9 — Predicción ponderada explícita 4:2:2 P y B a 10 bits (cláusula 8.4.2.3.2 / cláusula 8.4.3)
// ============================================================================

fn comprobar_b9a(entropia: Entropia) {
    // 10/10 bits (escala desplazamiento 4): o_Cb = 3<<2 = 12, o_Cr = -5<<2 = -20.
    // Cb y<8: ((400*5+2)>>2)+12 = 512; Cb y>=8: ((600*5+2)>>2)+12 = 762; Cr: ((300*3+2)>>2)-20 = 205.
    let salida = decodificar_16(&flujos::flujo_b9a_ponderada_p(entropia));
    assert_eq!(salida.len(), 2);
    exigir_muestras_422(
        &salida[1],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (10, 10),
        |_, _| 500,
        |_, y| if y < 8 { 512 } else { 762 },
        |_, _| 205,
    );
}

fn comprobar_b9b(entropia: Entropia) {
    // Orden de salida (POC 0, 2, 4): [I0, B2, P1].
    // B2 (ec. 8-276, ec. 8-296..8-297 `12687-12689`):
    // - Cb (o0=1->4, o1=2->8, (4+8+1)>>1 = 6):
    //   y<8:  ((400*3 + 600*5 + 4)>>3) + 6 = 525 + 6 = 531
    //   y>=8: ((400*3 + 700*5 + 4)>>3) + 6 = 588 + 6 = 594
    // - Cr (o0=-3->-12, o1=2->8, (-12+8+1)>>1 = -2):
    //   y<8:  ((300*5 + 500*3 + 4)>>3) - 2 = 375 - 2 = 373
    //   y>=8: ((300*5 + 200*3 + 4)>>3) - 2 = 263 - 2 = 261
    let salida = decodificar_16(&flujos::flujo_b9b_ponderada_b(entropia));
    assert_eq!(salida.len(), 3);
    exigir_muestras_422(
        &salida[1],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (10, 10),
        |_, _| 500,
        |_, y| if y < 8 { 531 } else { 594 },
        |_, y| if y < 8 { 373 } else { 261 },
    );
}

#[test]
fn b9a_ponderada_explicita_p_422_10_bits_cavlc() {
    comprobar_b9a(Entropia::Cavlc);
}

#[test]
fn b9a_ponderada_explicita_p_422_10_bits_cabac() {
    comprobar_b9a(Entropia::Cabac);
}

#[test]
fn b9b_ponderada_explicita_b_422_o0_mas_o1_impar_cavlc() {
    comprobar_b9b(Entropia::Cavlc);
}

#[test]
fn b9b_ponderada_explicita_b_422_o0_mas_o1_impar_cabac() {
    comprobar_b9b(Entropia::Cabac);
}

// ============================================================================
// B10 — second_chroma_qp_index_offset != chroma_qp_index_offset (-12 vs +12)
// ============================================================================

fn comprobar_b10(entropia: Entropia) {
    // QPY = 32, cqp1 = -12 -> Cb QPC = 20 -> qPDC = 23 (< 36: dc = 72, r = 1 -> 129);
    // cqp2 = +12 -> Cr QPC = 37 -> qPDC = 40 (>= 36: dc = 512, r = 8 -> 136).
    let salida =
        decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b10_segundo_cqp(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |_, _| 129,
        |_, _| 136,
    );
}

#[test]
fn b10_segundo_cqp_distinto_en_422_cavlc() {
    comprobar_b10(Entropia::Cavlc);
}

#[test]
fn b10_segundo_cqp_distinto_en_422_cabac() {
    comprobar_b10(Entropia::Cabac);
}

// ============================================================================
// B11 — Profundidades asimétricas (9/10 y 10/9) y 14/14 bits (qPDC = 78 y 3)
// ============================================================================

fn comprobar_b11a_intra(entropia: Entropia) {
    // 9/10 bits: neutro Y = 256, C = 512; QPY = 24 -> QP′C = 36 -> qPDC = 39 -> dc = 448 -> 519.
    let s910 = decodificar_16(&flujos::flujo_b11a_asimetrico_intra(entropia, 9, 10));
    assert_eq!(s910.len(), 1);
    exigir_muestras_422(
        &s910[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (9, 10),
        |_, _| 256,
        |_, _| 519,
        |_, _| 512,
    );
    // 10/9 bits: neutro Y = 512, C = 256; QPY = 24 -> QP′C = 30 -> qPDC = 33 -> dc = 224 -> 260.
    let s109 = decodificar_16(&flujos::flujo_b11a_asimetrico_intra(entropia, 10, 9));
    assert_eq!(s109.len(), 1);
    exigir_muestras_422(
        &s109[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (10, 9),
        |_, _| 512,
        |_, _| 260,
        |_, _| 256,
    );
}

fn comprobar_b11a_desbloqueo(entropia: Entropia) {
    // 9/10 bits: salto 11 < α_C = 20 -> SÍ filtra x = 8: (500|511) -> (503|508).
    let s910 = decodificar_16(&flujos::flujo_b11a_asimetrico_desbloqueo(entropia, 9, 10));
    assert_eq!(s910.len(), 1);
    exigir_muestras_422(
        &s910[0],
        (2 * LADO_MB_LUMA, LADO_MB_LUMA),
        (9, 10),
        |_, _| 250,
        |x, _| match x {
            0..=6 => 500,
            7 => 503,
            8 => 508,
            _ => 511,
        },
        |_, _| 500,
    );
    // 10/9 bits: salto 11 >= α_C = 10 -> NO filtra x = 8: (250|261) intacto.
    let s109 = decodificar_16(&flujos::flujo_b11a_asimetrico_desbloqueo(entropia, 10, 9));
    assert_eq!(s109.len(), 1);
    exigir_muestras_422(
        &s109[0],
        (2 * LADO_MB_LUMA, LADO_MB_LUMA),
        (10, 9),
        |_, _| 500,
        |x, _| if x < 8 { 250 } else { 261 },
        |_, _| 250,
    );
}

fn comprobar_b11b_14_bits(entropia: Entropia) {
    // Alto: QPY = 51 (delta = +25) -> QPC = 39, QP′C = 75, qPDC = 78 -> dc = 160<<7 = 20480 ->
    // r = 320 -> Cb = 8512 (olvidar +3 daría 8416).
    let alto = decodificar_16(&flujos::flujo_b11b_14_bits(entropia, 25, 1));
    assert_eq!(alto.len(), 1);
    exigir_muestras_422(
        &alto[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (14, 14),
        |_, _| 8192,
        |_, _| 8512,
        |_, _| 8192,
    );
    // Bajo: QPY = -36 (delta = -62) -> QPC = -36, QP′C = 0, qPDC = 3 (< 36: (32*224+32)>>6 = 112)
    // -> r = 2 -> Cb = 8194.
    let bajo = decodificar_16(&flujos::flujo_b11b_14_bits(entropia, -62, 32));
    assert_eq!(bajo.len(), 1);
    exigir_muestras_422(
        &bajo[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (14, 14),
        |_, _| 8192,
        |_, _| 8194,
        |_, _| 8192,
    );
}

#[test]
fn b11a_profundidades_asimetricas_intra_cavlc() {
    comprobar_b11a_intra(Entropia::Cavlc);
}

#[test]
fn b11a_profundidades_asimetricas_intra_cabac() {
    comprobar_b11a_intra(Entropia::Cabac);
}

#[test]
fn b11a_profundidades_asimetricas_desbloqueo_cavlc() {
    comprobar_b11a_desbloqueo(Entropia::Cavlc);
}

#[test]
fn b11a_profundidades_asimetricas_desbloqueo_cabac() {
    comprobar_b11a_desbloqueo(Entropia::Cabac);
}

#[test]
fn b11b_14_bits_qpdc_78_y_3_cavlc() {
    comprobar_b11b_14_bits(Entropia::Cavlc);
}

#[test]
fn b11b_14_bits_qpdc_78_y_3_cabac() {
    comprobar_b11b_14_bits(Entropia::Cabac);
}

// ============================================================================
// B12 — Recorte vertical impar (CropUnitY = 1) y listas de escalado de croma
// ============================================================================

fn comprobar_b12a(entropia: Entropia) {
    // left=1, right=0, top=1, bottom=2 con CropUnitX = 2, CropUnitY = 1 (cláusula 7.4.2.1.1 ec. 7-21..7-24,
    // ) -> luma 14×13 (origen (2, 1)), croma 7×13 (origen (1, 1), altura impar).
    let salida =
        decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b12a_recorte_impar(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (14, 13),
        (8, 8),
        |x, y| ((y + 1) * 16 + (x + 2)) as u16,
        |x, y| ((y + 1) * 10 + (x + 1)) as u16,
        |x, y| (200 - (y + 1) * 10 + (x + 1)) as u16,
    );
}

fn comprobar_b12b(entropia: Entropia) {
    // I_8x8 (`t8x8 = 1`), QPY = 26 (qPDC = 29, v[5][0] = 18, >> 2):
    // - Cb usa ScalingList4x4[1] = 32 -> dc = (2*32*18 + 2) >> 2 = 288 -> r = 5 -> 133.
    // - Cr usa ScalingList4x4[2] = 48 -> dc = (2*48*18 + 2) >> 2 = 432 -> r = 7 -> 135.
    // - Ignorar listas o usar lista Y (16) da 130; usar ScalingList8x8[0] (64) da 137.
    let salida =
        decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_b12b_escalado_croma_8x8(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, LADO_MB_LUMA),
        (8, 8),
        |_, _| 128,
        |_, _| 133,
        |_, _| 135,
    );
}

#[test]
fn b12a_recorte_vertical_impar_crop_unit_y_1_cavlc() {
    comprobar_b12a(Entropia::Cavlc);
}

#[test]
fn b12a_recorte_vertical_impar_crop_unit_y_1_cabac() {
    comprobar_b12a(Entropia::Cabac);
}

#[test]
fn b12b_listas_escalado_croma_inmunes_a_8x8_cavlc() {
    comprobar_b12b(Entropia::Cavlc);
}

#[test]
fn b12b_listas_escalado_croma_inmunes_a_8x8_cabac() {
    comprobar_b12b(Entropia::Cabac);
}

// ============================================================================
// Límites de alcance (criterio (a): 4:4:4, rechazado en la 0.1 y decodificado desde la 0.2.0) y
// robustez (criterio (p))
// ============================================================================

#[test]
fn alcance_444_ipcm_se_decodifica_desde_b3d() {
    // Antes, chroma_format_idc = 3 se rechazaba. Ahora se decodifica: un I_PCM 4:4:4
    // lleva 256 muestras por plano, en orden Y, Cb, Cr (cláusula 7.3.5), y salen tal cual.
    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_ipcm_444());
    assert_eq!(salida.len(), 1);
    let img = &salida[0];
    assert_eq!(img.chroma_format, ChromaFormat::Yuv444);
    assert_eq!((img.width, img.height), (LADO_MB_LUMA, LADO_MB_LUMA));
    assert_eq!(
        (img.chroma_width(), img.chroma_height()),
        (LADO_MB_LUMA, LADO_MB_LUMA)
    );
    for (plano, muestras) in [&img.y, &img.u, &img.v].into_iter().enumerate() {
        let esperadas: Vec<u8> = (0..LADO_MB_LUMA * LADO_MB_LUMA)
            .map(|i| flujos::muestra_ipcm_444(plano, i))
            .collect();
        assert_eq!(muestras, &esperadas, "plano {plano}");
    }
}

#[test]
fn robustez_ipcm_422_truncado_falla_sin_panico_cavlc() {
    let res = Decoder::new().decode_stream(&flujos::flujo_ipcm_422_truncado(Entropia::Cavlc));
    assert_eq!(res, Err(DecodeError::Truncated));
}

#[test]
fn robustez_ipcm_422_truncado_falla_sin_panico_cabac() {
    let res = Decoder::new().decode_stream(&flujos::flujo_ipcm_422_truncado(Entropia::Cabac));
    assert_eq!(res, Err(DecodeError::Truncated));
}

// ============================================================================
// L1 y L2 — Límites: recorte cerca del alto y Skip fuera del relleno de croma
// ============================================================================

fn comprobar_l1(entropia: Entropia, sup: u32, inf: u32) {
    // CropUnitY = SubHeightC = 1 en 4:2:2 (ec. 7-20): alto 16 − (sup + inf).
    // Con la unidad de 4:2:0 (2), (sup + inf) · 2 >= 16 y la ventana se rechazaría por exceder el
    // cuadro, aunque el flujo es conforme.
    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_l1_recorte_alto(
        entropia, sup, inf,
    ));
    assert_eq!(salida.len(), 1);
    let alto = LADO_MB_LUMA - (sup + inf) as usize;
    let s = sup as usize;
    exigir_muestras_422(
        &salida[0],
        (LADO_MB_LUMA, alto),
        (8, 8),
        move |x, y| ((y + s) * 16 + x) as u16,
        move |x, y| ((y + s) * 10 + x) as u16,
        move |x, y| (200 - (y + s) * 10 + x) as u16,
    );
}

#[test]
fn l1_recorte_inferior_9_con_crop_unit_y_1_cavlc() {
    comprobar_l1(Entropia::Cavlc, 0, 9);
}

#[test]
fn l1_recorte_inferior_9_con_crop_unit_y_1_cabac() {
    comprobar_l1(Entropia::Cabac, 0, 9);
}

#[test]
fn l1_recorte_superior_9_con_crop_unit_y_1_cavlc() {
    comprobar_l1(Entropia::Cavlc, 9, 0);
}

#[test]
fn l1_recorte_superior_9_con_crop_unit_y_1_cabac() {
    comprobar_l1(Entropia::Cabac, 9, 0);
}

fn comprobar_l2(entropia: Entropia, salto: flujos::Salto) {
    // Todo el segundo cuadro es la referencia 12 filas más abajo, con la fila 31 repetida por
    // debajo del plano (ecs. 8-239 y 8-240 en luma; 8-232 y el recorte de yIntC en croma).
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_l2_skip_fuera_del_relleno(entropia, salto),
    );
    assert_eq!(salida.len(), 2);
    let lado = 2 * LADO_MB_LUMA;
    exigir_muestras_422(
        &salida[0],
        (lado, lado),
        (8, 8),
        flujos::ref_y_l2,
        flujos::ref_cb_l2,
        flujos::ref_cr_l2,
    );
    let fila = |y: usize| (y + flujos::DESPLAZAMIENTO_L2).min(lado - 1);
    exigir_muestras_422(
        &salida[1],
        (lado, lado),
        (8, 8),
        move |x, y| flujos::ref_y_l2(x, fila(y)),
        move |x, y| flujos::ref_cb_l2(x, fila(y)),
        move |x, y| flujos::ref_cr_l2(x, fila(y)),
    );
}

#[test]
fn l2_p_skip_fuera_del_relleno_de_croma_cavlc() {
    comprobar_l2(Entropia::Cavlc, flujos::Salto::P);
}

#[test]
fn l2_p_skip_fuera_del_relleno_de_croma_cabac() {
    comprobar_l2(Entropia::Cabac, flujos::Salto::P);
}

#[test]
fn l2_b_skip_fuera_del_relleno_de_croma_cavlc() {
    comprobar_l2(Entropia::Cavlc, flujos::Salto::B);
}

#[test]
fn l2_b_skip_fuera_del_relleno_de_croma_cabac() {
    comprobar_l2(Entropia::Cabac, flujos::Salto::B);
}
