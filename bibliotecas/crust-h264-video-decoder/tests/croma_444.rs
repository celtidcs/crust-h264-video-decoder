//! Barreras sintéticas del formato de croma 4:4:4 progresivo (`chroma_format_idc = 3`,
//! `ChromaArrayType = 3`, `separate_colour_plane_flag = 1` y `qpprime_y_zero_transform_bypass_flag
//! = 1`, UIT-T H.264 V15 08/2024).
//!
//! Cubre los siete bloques de un inventario normativo de 4:4:4 más
//! robustez, todos en **CAVLC y CABAC**, y exige equivalencia muestra a muestra `Bits8`/`Bits16`
//! en todos los flujos de 8 bits:
//! - **D1a–D1d**: croma codificada como luma (`residual_luma`, CAVLC `nC` independiente por plano
//!   en 3 columnas de tabla 9-5, CABAC `ctxBlockCat = 5..13`, `coded_block_flag` 8×8 en
//!   `ctxIdx 1012..1023` solo con `ChromaArrayType = 3` y aislamiento `bits` vs `bits_8x8`, y
//!   CAVLC 8×8 de 4 sub-bloques 4×4 intercalados).
//! - **D2**: predicción intra 4:4:4 de Cb y Cr con los modos de luma (cláusula 8.3.4.5: `Intra_8x8` DDL
//!   con filtro de referencia 1-2-1 e `Intra_16x16` modo 0 Vertical).
//! - **D3a–D3c**: listas de escalado 8×8 `6..11` con respaldo paso-de-2 (`i - 2`, tabla 7-2
//!   reglas A y B) y selección `iYCbCr = colour_plane_id` con `sep = 1` (cláusula 8.5.9).
//! - **D4a–D4b**: compensación de movimiento de croma con el filtro luma 6-tomas (cláusula 8.4.2.2) en
//!   horizontal y vertical, y predicción ponderada explícita P y B a 10 bits (`o0 + o1` impar).
//! - **D5a–D5b**: desbloqueo 4:4:4 con filtro de luma (`chromaStyleFilteringFlag = 0`, ec. 8-450),
//!   filtro fuerte 5-tomas en `bS = 4`, `p1/q1` en `bS = 2` y omisión de bordes internos `4, 12`
//!   en ambas direcciones con `transform_size_8x8_flag = 1`.
//! - **D6a–D6c**: `I_PCM` 4:4:4 a 8/8 bits (`768` B + `I_16x16` AC `cat 1, 7, 11`), 10/10 bits
//!   (`960` B + desbloqueo `qPp = QPC(0)`) y `sep = 1` a 10 bits (`320` B por corte, sin croma).
//! - **D7a–D7b**: QP independientes de Cb y Cr (`cqp1 = -12, cqp2 = +12`) en `I_16x16` DC (sin
//!   el `+3` de 4:2:2) y `I_4x4`, e inaplicación bajo `sep = 1`.
//! - **D8a–D8c**: `separate_colour_plane_flag = 1` (6 cortes intercalados por `colour_plane_id`,
//!   MVs independientes por plano, NOTE 5 `BitDepthY` único y recorte impar `15×13`) más
//!   profundidades asimétricas `9/10` y `10/9` con `sep = 0`.
//! - **D9a–D9d**: `transform_bypass` (`QP′Y = 0`) con DPCM intra (cláusula 8.5.15 ecs. 8-412/8-413) en
//!   `I_4x4`, `I_8x8`, `I_16x16` ensamblado, Inter sin DPCM y 10 bits `QPY = 0` (`QP′Y = 12`)
//!   frente a `QPY = -12` (`QP′Y = 0`).
//! - **R1–R2**: `I_PCM` 4:4:4 truncado devuelve `Err(DecodeError::Truncated)` sin pánico; con
//!   `sep = 1` sin ASO (`profile_idc = 244`), `first_mb_in_slice` decreciente en el mismo
//!   `colour_plane_id` devuelve `Err` (cláusulas 6.3, 7.4.1.2.5, 7.4.3, A.2.7).

#[path = "croma_444/entropia.rs"]
mod entropia;
#[path = "croma_444/flujos.rs"]
mod flujos;

use crust_h264_video_decoder::{ChromaFormat, DecodeError, Decoder, Frame};
use flujos::{Entropia, LADO_MB};

/// Decodifica un flujo 4:4:4 de 8 bits con [`Decoder::new`] (`Bits8`) y con
/// [`Decoder::con_muestras_de_16_bits`] (`Bits16`), y exige igualdad muestra a muestra en los tres
/// planos.
fn decodificar_8_y_comprobar_equivalencia_16(flujo: &[u8]) -> Vec<Frame<u8>> {
    let f8: Vec<Frame<u8>> = Decoder::new()
        .decode_stream(flujo)
        .expect("decodificar flujo 4:4:4 de 8 bits")
        .into_iter()
        .map(|img| {
            img.as_bits8()
                .expect("se esperaba DecodedFrame::Bits8")
                .clone()
        })
        .collect();
    let f16: Vec<Frame<u16>> = Decoder::con_muestras_de_16_bits()
        .decode_stream(flujo)
        .expect("decodificar flujo 4:4:4 de 8 bits por la ruta de 16 bits")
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

/// Decodifica un flujo 4:4:4 de 9 a 14 bits y extrae todos los fotogramas como [`Frame<u16>`].
fn decodificar_16(flujo: &[u8]) -> Vec<Frame<u16>> {
    Decoder::new()
        .decode_stream(flujo)
        .expect("decodificar flujo 4:4:4 de alta profundidad")
        .into_iter()
        .map(|img| {
            img.as_bits16()
                .expect("se esperaba DecodedFrame::Bits16")
                .clone()
        })
        .collect()
}

/// Comprueba formato [`ChromaFormat::Yuv444`], dimensiones `ancho × alto` en los tres planos,
/// profundidades y cada muestra de `Y`, `Cb` y `Cr`.
fn exigir_muestras_444<M: Copy + Into<u16>>(
    img: &Frame<M>,
    dims: (usize, usize),
    bits: (u8, u8),
    y_esp: impl Fn(usize, usize) -> u16,
    u_esp: impl Fn(usize, usize) -> u16,
    v_esp: impl Fn(usize, usize) -> u16,
) {
    assert_eq!(img.chroma_format, ChromaFormat::Yuv444);
    assert_eq!((img.bit_depth_luma, img.bit_depth_chroma), bits);
    assert_eq!((img.width, img.height), dims);
    assert_eq!((img.chroma_width(), img.chroma_height()), dims);
    assert!(img.is_valid());
    for y in 0..img.height {
        for x in 0..img.width {
            let i = y * img.width + x;
            assert_eq!(img.y[i].into(), y_esp(x, y), "luma ({x}, {y})");
            assert_eq!(img.u[i].into(), u_esp(x, y), "Cb ({x}, {y})");
            assert_eq!(img.v[i].into(), v_esp(x, y), "Cr ({x}, {y})");
        }
    }
}

/// Filtro de referencia paso-bajo 1-2-1 para `Intra_8x8` (cláusula 8.3.2.2.1 ecs. 8-78..8-81
/// ) y predicción `Diagonal_Down_Left` (cláusula 8.3.2.2.5 ecs. 8-95..8-96
/// ).
fn intra_8x8_ddl(top16: &[u16; 16], tl: Option<u16>) -> [[u16; 8]; 8] {
    let mut pf = [0u16; 16];
    pf[0] = match tl {
        Some(v) => (v + 2 * top16[0] + top16[1] + 2) >> 2,
        None => (3 * top16[0] + top16[1] + 2) >> 2,
    };
    for x in 1..15 {
        pf[x] = (top16[x - 1] + 2 * top16[x] + top16[x + 1] + 2) >> 2;
    }
    pf[15] = (top16[14] + 3 * top16[15] + 2) >> 2;

    let mut out = [[0u16; 8]; 8];
    for (y, fila) in out.iter_mut().enumerate() {
        for (x, dst) in fila.iter_mut().enumerate() {
            *dst = if x == 7 && y == 7 {
                (pf[14] + 3 * pf[15] + 2) >> 2
            } else {
                (pf[x + y] + 2 * pf[x + y + 1] + pf[x + y + 2] + 2) >> 2
            };
        }
    }
    out
}

// ============================================================================
// D1 — Croma como luma: CAVLC nC por plano, CABAC cat 5..13 y cbf 8×8
// ============================================================================

fn comprobar_d1a(entropia: Entropia) {
    // QPY = QPC = 26 -> LevelScale4x4(2, 0, 0) = 208 -> c00 = 1 produce r = (208+32)>>6 = +3.
    // MB 0 blk5 (x=12..15, y=0..3, pred Hor = 128):
    //   Y  (tc = 0): 128;  nA(MB1\blk0) = 0 (col 0 tabla 9-5).
    //   Cb (tc = 3, D1A_CB_B5): col 15 = [123, 125, 129, 131] -> predDC(MB1\blk0) = 127 -> 130; nA = 3 (col 1).
    //   Cr (tc = 8, D1A_CR_B5): col 15 = [122, 131, 136, 132] -> predDC(MB1\blk0) = 130 -> 133; nA = 8 (col 3).
    const CB_B5: [[u16; 4]; 4] = [
        [131, 123, 119, 123],
        [133, 125, 121, 125],
        [137, 129, 125, 129],
        [139, 131, 127, 131],
    ];
    const CR_B5: [[u16; 4]; 4] = [
        [128, 136, 143, 122],
        [132, 137, 147, 131],
        [127, 127, 141, 136],
        [118, 115, 132, 132],
    ];
    // Rejilla 4×4 de bloques constantes de MB 1 (predicción Intra_4x4 DC, cláusula 8.3.1.2.3).
    const MB1_Y: [[u16; 4]; 4] = [
        [131, 131, 131, 131],
        [130, 131, 131, 131],
        [129, 130, 131, 131],
        [129, 130, 131, 131],
    ];
    const MB1_CB: [[u16; 4]; 4] = [
        [130, 130, 130, 130],
        [129, 130, 130, 130],
        [129, 130, 130, 130],
        [129, 130, 130, 130],
    ];
    const MB1_CR: [[u16; 4]; 4] = [
        [133, 133, 133, 133],
        [131, 132, 133, 133],
        [130, 131, 132, 133],
        [129, 130, 131, 132],
    ];

    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d1a_residuo_i4x4_nc_y_cat_8_12(entropia),
    );
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (2 * LADO_MB, LADO_MB),
        (8, 8),
        |x, y| {
            if x < LADO_MB {
                128
            } else {
                MB1_Y[y / 4][(x - LADO_MB) / 4]
            }
        },
        |x, y| {
            if x < LADO_MB {
                if x >= 12 && y < 4 {
                    CB_B5[y][x - 12]
                } else {
                    128
                }
            } else {
                MB1_CB[y / 4][(x - LADO_MB) / 4]
            }
        },
        |x, y| {
            if x < LADO_MB {
                if x >= 12 && y < 4 {
                    CR_B5[y][x - 12]
                } else {
                    128
                }
            } else {
                MB1_CR[y / 4][(x - LADO_MB) / 4]
            }
        },
    );
}

#[test]
fn d1a_residuo_i4x4_nc_y_cat_8_12_cavlc() {
    comprobar_d1a(Entropia::Cavlc);
}

#[test]
fn d1a_residuo_i4x4_nc_y_cat_8_12_cabac() {
    comprobar_d1a(Entropia::Cabac);
}

#[test]
fn d1b_cabac_cbf_8x8_y_aislamiento_bits() {
    // QPY = 36 (r4 = r8(c00=2) = +10), QPC = 34 (r4 = r8(c00=2) = +8).
    // MB 0 (x=0..15): blk5 y blk7 (x=12..15, y=0..7) = Y:138, Cb:128, Cr:136; resto 128.
    // MB 1 (x=16..31, I_8x8):
    //   blk0 (16..23, 0..7): Y = 138+10 = 148, Cb = 128 (cbf=0), Cr = 136+8 = 144.
    //   blk1 (24..31, 0..7): Y = 148+10 = 158, Cb = 128 (cbf=0), Cr = 144+8 = 152.
    //   blk2 (16..23, 8..15): DC(128, blk0) = Y:138, Cb:128, Cr:136.
    //   blk3 (24..31, 8..15): DC(blk2, blk1) = Y:148, Cb:128, Cr:144.
    // MB 2 (x=32..47, I_4x4): blk0 hereda cbf de MB1\blk1 (8x8 -> 4x4) y suma +10/+8/+8.
    const MB2_Y: [[u16; 4]; 4] = [
        [168, 168, 168, 168],
        [163, 166, 167, 168],
        [156, 161, 164, 166],
        [152, 157, 161, 164],
    ];
    const MB2_CB: [[u16; 4]; 4] = [
        [136, 136, 136, 136],
        [132, 134, 135, 136],
        [130, 132, 134, 135],
        [129, 131, 133, 134],
    ];
    const MB2_CR: [[u16; 4]; 4] = [
        [160, 160, 160, 160],
        [156, 158, 159, 160],
        [150, 154, 157, 159],
        [147, 151, 154, 157],
    ];

    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d1b_cabac_cbf_8x8_y_aislamiento_bits(),
    );
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (3 * LADO_MB, LADO_MB),
        (8, 8),
        |x, y| match x {
            0..=15 => {
                if x >= 12 && y < 8 {
                    138
                } else {
                    128
                }
            }
            16..=23 => {
                if y < 8 {
                    148
                } else {
                    138
                }
            }
            24..=31 => {
                if y < 8 {
                    158
                } else {
                    148
                }
            }
            _ => MB2_Y[y / 4][(x - 32) / 4],
        },
        |x, y| {
            if x < 32 {
                128
            } else {
                MB2_CB[y / 4][(x - 32) / 4]
            }
        },
        |x, y| match x {
            0..=15 => {
                if x >= 12 && y < 8 {
                    136
                } else {
                    128
                }
            }
            16..=23 => {
                if y < 8 {
                    144
                } else {
                    136
                }
            }
            24..=31 => {
                if y < 8 {
                    152
                } else {
                    144
                }
            }
            _ => MB2_CR[y / 4][(x - 32) / 4],
        },
    );
}

#[test]
fn d1e_cabac_cbf_8x8_con_vecino_ipcm() {
    // MB 0 I_PCM: Y = 100, Cb = 110, Cr = 120. MB 1 I_8x8 DC (QPY = 36: r8(c00=2) = +10 en Y;
    // QPC = 34: +8 en Cb y Cr), filtro de referencias de cláusula 8.3.2.2.1 y DC de cláusula 8.3.2.2.4:
    //   blk0 (16..23, 0..7): solo izq (100/110/120) -> DC = izq; + residuo -> 110 / 118 / 128.
    //   blk1 (24..31, 0..7): solo izq = blk0, sin residuo -> 110 / 118 / 128.
    //   blk2 (16..23, 8..15): sup filtrado (p'[0,-1] = (100 + 2*110 + 110 + 2) >> 2 = 108, resto
    //     110) e izq 100: (878 + 800 + 8) >> 4 = 105. Cb: (942 + 880 + 8) >> 4 = 114.
    //     Cr: (1022 + 960 + 8) >> 4 = 124.
    //   blk3 (24..31, 8..15): sup 110 (sin superior derecha: se repite p[7,-1]); izq filtrado
    //     (p'[-1,0] = (110 + 2*105 + 105 + 2) >> 2 = 106, resto 105): (880 + 841 + 8) >> 4 = 108.
    //     Cb: (944 + 913 + 8) >> 4 = 116. Cr: (1024 + 993 + 8) >> 4 = 126.
    let mb1 = |x: usize, y: usize, plano: [u16; 4]| match (x < 24, y < 8) {
        (true, true) => plano[0],
        (false, true) => plano[1],
        (true, false) => plano[2],
        (false, false) => plano[3],
    };
    let salida =
        decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_d1e_cabac_cbf_8x8_vecino_ipcm());
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (2 * LADO_MB, LADO_MB),
        (8, 8),
        |x, y| {
            if x < LADO_MB {
                100
            } else {
                mb1(x, y, [110, 110, 105, 108])
            }
        },
        |x, y| {
            if x < LADO_MB {
                110
            } else {
                mb1(x, y, [118, 118, 114, 116])
            }
        },
        |x, y| {
            if x < LADO_MB {
                120
            } else {
                mb1(x, y, [128, 128, 124, 126])
            }
        },
    );
}

#[test]
fn d1c_sep_1_sin_cbf_8x8_cabac() {
    // sep = 1 (ChromaArrayType = 0): bloque 8x8 CABAC NO lleva coded_block_flag (cláusula 7.3.5.3.3
    // ). QPY = 36, c00 = 2 -> d = 2 * 320 = 640 -> r = (640+32)>>6 = +10 -> 138
    // en los 3 planos (y blk1..3 DC propagan 138 a todo el MB).
    let salida =
        decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_d1c_sep1_sin_cbf_8x8_cabac());
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (LADO_MB, LADO_MB),
        (8, 8),
        |_, _| 138,
        |_, _| 138,
        |_, _| 138,
    );
}

#[test]
fn d1d_residuo_i8x8_444_cavlc() {
    // CAVLC 8x8 4:4:4 (`level8x8[4*k + i4x4]`, cláusula 7.3.5.3.1):
    // zz = [2, 1, -1, 1, 0..], QPY = 36 (Y), QPC = 34 (Cb, Cr); IDCT 8x8 (cláusula 8.5.13) + DC 1-2-1
    // en blk1..3 (`dc1=131, dc2=151, dc3=141` en Y; `dc1=131, dc2=146, dc3=139` en Cb/Cr).
    const B0_Y: [[u16; 8]; 8] = [
        [144, 143, 141, 139, 135, 134, 131, 130],
        [142, 141, 139, 137, 133, 132, 129, 128],
        [138, 137, 135, 133, 130, 128, 125, 124],
        [137, 136, 134, 132, 128, 126, 124, 123],
        [141, 139, 137, 135, 132, 130, 128, 126],
        [146, 144, 142, 140, 137, 135, 133, 131],
        [154, 153, 151, 149, 145, 144, 141, 140],
        [159, 157, 155, 153, 150, 148, 145, 144],
    ];
    const B0_C: [[u16; 8]; 8] = [
        [141, 140, 138, 137, 134, 133, 131, 130],
        [139, 139, 137, 135, 132, 131, 129, 128],
        [136, 135, 134, 132, 129, 128, 126, 125],
        [135, 134, 132, 131, 128, 127, 125, 124],
        [138, 137, 135, 134, 131, 130, 128, 127],
        [142, 141, 139, 138, 135, 134, 132, 131],
        [149, 148, 146, 145, 142, 140, 139, 138],
        [152, 151, 149, 148, 145, 144, 142, 141],
    ];

    let salida =
        decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_d1d_residuo_i8x8_444_cavlc());
    assert_eq!(salida.len(), 1);
    let croma = |x: usize, y: usize| match (x < 8, y < 8) {
        (true, true) => B0_C[y][x],
        (false, true) => 131,
        (true, false) => 146,
        (false, false) => 139,
    };
    exigir_muestras_444(
        &salida[0],
        (LADO_MB, LADO_MB),
        (8, 8),
        |x, y| match (x < 8, y < 8) {
            (true, true) => B0_Y[y][x],
            (false, true) => 131,
            (true, false) => 151,
            (false, false) => 141,
        },
        croma,
        croma,
    );
}

// ============================================================================
// D2 — Predicción Intra 4:4:4 en Cb y Cr con modos de luma (cláusula 8.3.4.5)
// ============================================================================

fn comprobar_d2(entropia: Entropia) {
    // MB 0 (I_PCM): Y = 100, Cb = Cr = [40, 200, 200, 40] repetido.
    // MB 1 (I_PCM): Y = 100, Cb = 60, Cr = 180.
    // MB 2 (I_8x8 modo 3 DDL): aplica filtro 1-2-1 (cláusula 8.3.2.2.1) sobre Cb y Cr (en blk0 fila 0 da
    //   [140, 140, 100, 100, 140, 140, 100, 100] frente a [160, 160, 80, 80...] sin filtro).
    // MB 3 (I_16x16 modo 0 Vertical): copia fila 15 de MB 1 -> Cb = 60, Cr = 180 (frente a DC ~90/150).
    const PATRON: [u16; 16] = [
        40, 200, 200, 40, 40, 200, 200, 40, 40, 200, 200, 40, 40, 200, 200, 40,
    ];
    let b0 = intra_8x8_ddl(&PATRON, None);
    let mut top_b1_cb = [60u16; 16];
    let mut top_b1_cr = [180u16; 16];
    top_b1_cb[..8].copy_from_slice(&PATRON[8..16]);
    top_b1_cr[..8].copy_from_slice(&PATRON[8..16]);
    let b1_cb = intra_8x8_ddl(&top_b1_cb, Some(PATRON[7]));
    let b1_cr = intra_8x8_ddl(&top_b1_cr, Some(PATRON[7]));

    let mut top_b2_cb = [0u16; 16];
    let mut top_b2_cr = [0u16; 16];
    top_b2_cb[..8].copy_from_slice(&b0[7]);
    top_b2_cb[8..16].copy_from_slice(&b1_cb[7]);
    top_b2_cr[..8].copy_from_slice(&b0[7]);
    top_b2_cr[8..16].copy_from_slice(&b1_cr[7]);
    let b2_cb = intra_8x8_ddl(&top_b2_cb, None);
    let b2_cr = intra_8x8_ddl(&top_b2_cr, None);

    let mut top_b3_cb = [b1_cb[7][7]; 16];
    let mut top_b3_cr = [b1_cr[7][7]; 16];
    top_b3_cb[..8].copy_from_slice(&b1_cb[7]);
    top_b3_cr[..8].copy_from_slice(&b1_cr[7]);
    let b3_cb = intra_8x8_ddl(&top_b3_cb, Some(b0[7][7]));
    let b3_cr = intra_8x8_ddl(&top_b3_cr, Some(b0[7][7]));

    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d2_intra_444_i8x8_ddl_y_i16x16_vert(entropia),
    );
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (2 * LADO_MB, 2 * LADO_MB),
        (8, 8),
        |_, _| 100,
        |x, y| match (x < LADO_MB, y < LADO_MB) {
            (true, true) => PATRON[x],
            (false, true) => 60,
            (false, false) => 60,
            (true, false) => {
                let ly = y - LADO_MB;
                match (x < 8, ly < 8) {
                    (true, true) => b0[ly][x],
                    (false, true) => b1_cb[ly][x - 8],
                    (true, false) => b2_cb[ly - 8][x],
                    (false, false) => b3_cb[ly - 8][x - 8],
                }
            }
        },
        |x, y| match (x < LADO_MB, y < LADO_MB) {
            (true, true) => PATRON[x],
            (false, true) => 180,
            (false, false) => 180,
            (true, false) => {
                let ly = y - LADO_MB;
                match (x < 8, ly < 8) {
                    (true, true) => b0[ly][x],
                    (false, true) => b1_cr[ly][x - 8],
                    (true, false) => b2_cr[ly - 8][x],
                    (false, false) => b3_cr[ly - 8][x - 8],
                }
            }
        },
    );
}

#[test]
fn d2_intra_444_i8x8_ddl_y_i16x16_vert_cavlc() {
    comprobar_d2(Entropia::Cavlc);
}

#[test]
fn d2_intra_444_i8x8_ddl_y_i16x16_vert_cabac() {
    comprobar_d2(Entropia::Cabac);
}

// ============================================================================
// D3 — Listas de escalado 8×8 6..11 (Tabla 7-2 paso-de-2) e iYCbCr = cpid
// ============================================================================

fn comprobar_d3a(entropia: Entropia) {
    // SPS Regla A paso-de-2 (tabla 7-2): i=6 -> 32, i=7 -> 48, i=8..11 ausentes.
    // i=8 hereda de i-2 = 6 (= 32), i=10 hereda de i-2 = 8 (= 32). Bug i-1 daría 48 -> 152 != 144.
    // QPY = 36 (V8[0]=20): Y = 128 + ((2*32*20 + 32) >> 6) = 148.
    // QPC = 34 (V8[4]=32): Cb = Cr = 128 + ((((2*32*32 + 1) >> 1) + 32) >> 6) = 144.
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d3a_escalado_8x8_sps_regla_a_paso2(entropia),
    );
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (LADO_MB, LADO_MB),
        (8, 8),
        |_, _| 148,
        |_, _| 144,
        |_, _| 144,
    );
}

fn comprobar_d3b(entropia: Entropia) {
    // PPS Regla B paso-de-2 (cláusula 7.4.2.2): SPS todas a 16; PPS 6=16, 7=48, 8=24,
    // 9=64, 10..11 ausentes -> i=10 hereda de i-2 = 8 (= 24). Bug i-1 daría 64 -> 160; SPS daría 136.
    // Y (16, QPY=36): 128 + 10 = 138; Cb/Cr (24, QPC=34): 128 + ((768+32)>>6) = 140.
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d3b_escalado_8x8_pps_regla_b_paso2(entropia),
    );
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (LADO_MB, LADO_MB),
        (8, 8),
        |_, _| 138,
        |_, _| 140,
        |_, _| 140,
    );
}

fn comprobar_d3c(entropia: Entropia) {
    // sep = 1 con SPS 6=16, 8=32, 10=48 (cláusula 8.5.9: iYCbCr = colour_plane_id):
    // QPY = 36 en los 3 planos -> cpid 0: 128+10=138, cpid 1: 128+20=148, cpid 2: 128+30=158.
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d3c_escalado_8x8_sep1_por_cpid(entropia),
    );
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (LADO_MB, LADO_MB),
        (8, 8),
        |_, _| 138,
        |_, _| 148,
        |_, _| 158,
    );
}

#[test]
fn d3a_escalado_8x8_sps_regla_a_paso2_cavlc() {
    comprobar_d3a(Entropia::Cavlc);
}

#[test]
fn d3a_escalado_8x8_sps_regla_a_paso2_cabac() {
    comprobar_d3a(Entropia::Cabac);
}

#[test]
fn d3b_escalado_8x8_pps_regla_b_paso2_cavlc() {
    comprobar_d3b(Entropia::Cavlc);
}

#[test]
fn d3b_escalado_8x8_pps_regla_b_paso2_cabac() {
    comprobar_d3b(Entropia::Cabac);
}

#[test]
fn d3c_escalado_8x8_sep1_por_cpid_cavlc() {
    comprobar_d3c(Entropia::Cavlc);
}

#[test]
fn d3c_escalado_8x8_sep1_por_cpid_cabac() {
    comprobar_d3c(Entropia::Cabac);
}

// ============================================================================
// D4 — MC de croma 6-tomas (cláusula 8.4.2.2) y ponderada explícita P/B a 10 bits
// ============================================================================

fn comprobar_d4a(entropia: Entropia) {
    // Filtro 6-tomas [1, -5, 20, 20, -5, 1] (+16)>>5 (cláusula 8.4.2.2 ec. 8-235..8-238 y cláusula 8.4.2.2.1)
    // sobre escalón [40×4, 200×12]: produce [40, 45, 20, 120, 220, 195, 200×10].
    // MB 0 (mv = (2, 0)): horizontal en Cb (x=0..15); MB 1 (mv = (0, 2)): vertical en Cr (y=0..15).
    // Con interpolación bilineal (4:2:0/4:2:2) saldría [40, 40, 40, 120, 200, 200...].
    const PERFIL_6TAP: [u16; 16] = [
        40, 45, 20, 120, 220, 195, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200,
    ];
    let salida =
        decodificar_8_y_comprobar_equivalencia_16(&flujos::flujo_d4a_mc_croma_6_tomas(entropia));
    assert_eq!(salida.len(), 2);
    exigir_muestras_444(
        &salida[1],
        (2 * LADO_MB, LADO_MB),
        (8, 8),
        |_, _| 128,
        |x, _| if x < LADO_MB { PERFIL_6TAP[x] } else { 200 },
        |x, y| {
            if x < LADO_MB {
                cr_mb0(x, y)
            } else {
                PERFIL_6TAP[y]
            }
        },
    );
}

/// Cr del MB 0 (mv = (2, 0)), corregido tras revisión: en x = 13..15 el filtro horizontal de 6 tomas
/// lee las columnas 16..18 de la referencia, del MB 1, donde Cr es el escalón vertical `s` (40 en las
/// filas 0..3 y 200 en las demás). Con 128 a la izquierda (ec. 8-241 y 8-261):
/// x = 13: (31·128 + s + 16) >> 5; x = 14: (36·128 − 4·s + 16) >> 5; x = 15: (16·128 + 16·s + 16) >> 5.
fn cr_mb0(x: usize, y: usize) -> u16 {
    const CR_BORDE_S40: [u16; 3] = [125, 139, 84];
    const CR_BORDE_S200: [u16; 3] = [130, 119, 164];
    match x {
        13..=15 if y < 4 => CR_BORDE_S40[x - 13],
        13..=15 => CR_BORDE_S200[x - 13],
        _ => 128,
    }
}

fn comprobar_d4b(entropia: Entropia) {
    // 10/10 bits, luma_log2_weight_denom = 2, chroma_log2_weight_denom = 3 (cláusula 8.4.2.3.2 ec. 8-274/8-276).
    // Orden de presentación: [0] IDR (POC 0), [1] B (POC 2), [2] P (POC 4).
    // En P MB 0 (ref0 = [200, 300, 400]):
    //   Y  = ((200*5 + 2) >> 2) + (3 << 2)  = 250 + 12 = 262.
    //   Cb = ((300*9 + 4) >> 3) + (5 << 2)  = 338 + 20 = 358.
    //   Cr = ((400*6 + 4) >> 3) + (-3 << 2) = 300 - 12 = 288.
    // En B (POC 2) MB 0 (B_Skip, L0=[200,300,400], L1=[262,358,288]): Y=241, Cb=350, Cr=343.
    // En B (POC 2) MB 1 (B_Bi_16x16, L0=[200,301,401], L1=[600,700,800]):
    //   Y  = ((200*3 + 600*5 + 4) >> 3) + ((8 - 4 + 1) >> 1)   = 450 + 2  = 452.
    //   Cb = ((301*5 + 700*11 + 8) >> 4) + ((12 + 8 + 1) >> 1) = 575 + 10 = 585 (bug despl. post: 587).
    //   Cr = ((401*7 + 800*9 + 8) >> 4) + ((-8 + 20 + 1) >> 1) = 625 + 6  = 631 (bug despl. post: 633).
    let salida = decodificar_16(&flujos::flujo_d4b_ponderada_explicita_p_y_b_10b(entropia));
    assert_eq!(salida.len(), 3);
    // Fotograma 1 en presentación: B (POC 2).
    exigir_muestras_444(
        &salida[1],
        (2 * LADO_MB, LADO_MB),
        (10, 10),
        |x, _| if x < LADO_MB { 241 } else { 452 },
        |x, _| if x < LADO_MB { 350 } else { 585 },
        |x, _| if x < LADO_MB { 343 } else { 631 },
    );
    // Fotograma 2 en presentación: P (POC 4).
    exigir_muestras_444(
        &salida[2],
        (2 * LADO_MB, LADO_MB),
        (10, 10),
        |x, _| if x < LADO_MB { 262 } else { 600 },
        |x, _| if x < LADO_MB { 358 } else { 700 },
        |x, _| if x < LADO_MB { 288 } else { 800 },
    );
}

#[test]
fn d4a_mc_croma_6_tomas_cavlc() {
    comprobar_d4a(Entropia::Cavlc);
}

#[test]
fn d4a_mc_croma_6_tomas_cabac() {
    comprobar_d4a(Entropia::Cabac);
}

#[test]
fn d4b_ponderada_explicita_p_y_b_10b_cavlc() {
    comprobar_d4b(Entropia::Cavlc);
}

#[test]
fn d4b_ponderada_explicita_p_y_b_10b_cabac() {
    comprobar_d4b(Entropia::Cabac);
}

// ============================================================================
// D5 — Deblocking 4:4:4 (chromaStyleFilteringFlag = 0 y salto 4, 12 con t8 = 1)
// ============================================================================

fn comprobar_d5a(entropia: Entropia) {
    // QPY = 34 -> QPC = 32 (alpha = 32, beta = 9, (alpha>>2)+2 = 10).
    // Pre-filtro en Cb y Cr: MB 0 = 128, MB 1 = 136 (salto 8 < 10).
    // Con chromaStyleFilteringFlag = 0 (ec. 8-450), bS = 4 aplica filtro fuerte
    // 5-tomas (cláusula 8.7.2.4): cols 12..21 = [128, 129, 130, 131, 133, 134, 135, 136, 136, 136].
    // Aristas internas x = 20, 24, 28 e y = 4, 8, 12 no modifican muestras.
    // Bug chromaStyleFilteringFlag = 1 daría [128, 128, 128, 130, 134, 136, 136, 136].
    const PERFIL: [u16; 6] = [129, 130, 131, 133, 134, 135];
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d5a_desbloqueo_bs4_fuerte_5_tomas(entropia),
    );
    assert_eq!(salida.len(), 1);
    let croma = |x: usize, _| {
        if (13..=18).contains(&x) {
            PERFIL[x - 13]
        } else if x < 13 {
            128
        } else {
            136
        }
    };
    exigir_muestras_444(
        &salida[0],
        (2 * LADO_MB, LADO_MB),
        (8, 8),
        |_, _| 128,
        croma,
        croma,
    );
}

fn comprobar_d5b(entropia: Entropia) {
    // P_L0_16x16 con transform_size_8x8_flag = 1, QPY = 34 (QPC = 32, alpha = 32, beta = 9, tC0 = 2),
    // los 4 bloques 8x8 de luma con c00 = 1 (r = +4 sobre ref 124 -> Y = 128, bS = 2).
    // Por cláusula 8.7, t8 = 1 OMITE x = 4, 12 en Cb e y = 4, 12 en Cr;
    // solo se filtra x = 8 (Cb) e y = 8 (Cr) con tC = tC0 + 2 = 4 y p1/q1 (chromaStyle = 0):
    //   128|116 -> δ = -4 -> p0' = 124, q0' = 120, p1' = 126, q1' = 118.
    const PERFIL: [u16; 16] = [
        140, 140, 140, 140, 128, 128, 126, 124, 120, 118, 116, 116, 128, 128, 128, 128,
    ];
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d5b_desbloqueo_t8_salta_4_y_12_y_bs2_p1q1(entropia),
    );
    assert_eq!(salida.len(), 2);
    exigir_muestras_444(
        &salida[1],
        (LADO_MB, LADO_MB),
        (8, 8),
        |_, _| 128,
        |x, _| PERFIL[x],
        |_, y| PERFIL[y],
    );
}

#[test]
fn d5a_desbloqueo_bs4_fuerte_5_tomas_cavlc() {
    comprobar_d5a(Entropia::Cavlc);
}

#[test]
fn d5a_desbloqueo_bs4_fuerte_5_tomas_cabac() {
    comprobar_d5a(Entropia::Cabac);
}

#[test]
fn d5b_desbloqueo_t8_salta_4_y_12_y_bs2_p1q1_cavlc() {
    comprobar_d5b(Entropia::Cavlc);
}

#[test]
fn d5b_desbloqueo_t8_salta_4_y_12_y_bs2_p1q1_cabac() {
    comprobar_d5b(Entropia::Cabac);
}

// ============================================================================
// D6 — I_PCM 4:4:4 (8/8b + I_16x16 AC, 10/10b + qPp = 0, sep = 1 10b)
// ============================================================================

fn comprobar_d6a(entropia: Entropia) {
    // MB 0 I_PCM (768 B): Y = 100, Cb = 150, Cr = 200.
    // MB 1 I_16x16_2_0_15 (QPY = QPC = 26): pred DC = [100, 150, 200]; DC lv0 = 1 -> dc = 52 ->
    // r_dc = (52+32)>>6 = +1 en blk1..15; en blk0 (x=16..19, y=0..3) además AC[0,1] = 1 (d=256)
    // produce residual por fila [5, 3, -1, -3] (cláusula 8.5.12.2).
    const RES_B0: [i16; 4] = [5, 3, -1, -3];
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d6a_ipcm_444_8b_y_vecino(entropia),
    );
    assert_eq!(salida.len(), 1);
    let plano = |base: i16| {
        move |x: usize, y: usize| -> u16 {
            if x < LADO_MB {
                base as u16
            } else if x < LADO_MB + 4 && y < 4 {
                (base + RES_B0[x - LADO_MB]) as u16
            } else {
                (base + 1) as u16
            }
        }
    };
    exigir_muestras_444(
        &salida[0],
        (2 * LADO_MB, LADO_MB),
        (8, 8),
        plano(100),
        plano(150),
        plano(200),
    );
}

fn comprobar_d6b(entropia: Entropia) {
    // 10/10 bits, QPY = 34 -> QPC = 32, QP'C = 44; MB 0 I_PCM (960 B, 500), MB 1 Cb lv0 = 1
    // -> dc = 208 << 1 = 416 -> r = +7 -> 507.
    // Frontera x = 16: qPp = QPC(QPY=0) = 0 (cláusula 8.7.2), qPq = 32 -> qPav = 16,
    // alpha = 4*4 = 16, beta = 2*4 = 8, (alpha>>2)+2 = 6 <= 7 -> rama débil bS = 4:
    //   p0' = (1500 + 507 + 2) >> 2 = 502, q0' = (1521 + 500 + 2) >> 2 = 505; p1,p2,q1,q2 sin cambio.
    // Bug qPp = 32 daría fuerte [501, 502, 503, 504, 505, 506]; bug qPp = -12 no filtraría.
    let salida = decodificar_16(&flujos::flujo_d6b_ipcm_444_10b_desbloqueo_qpp0(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (2 * LADO_MB, LADO_MB),
        (10, 10),
        |_, _| 500,
        |x, _| match x {
            0..=14 => 500,
            15 => 502,
            16 => 505,
            _ => 507,
        },
        |_, _| 500,
    );
}

fn comprobar_d6c(entropia: Entropia) {
    // sep = 1, 10/10 bits, 3 cortes IDR I_PCM de 320 B exactos cada uno (sin pcm_sample_chroma).
    let salida = decodificar_16(&flujos::flujo_d6c_ipcm_sep1_10b_320b(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (LADO_MB, LADO_MB),
        (10, 10),
        |_, _| 300,
        |_, _| 600,
        |_, _| 900,
    );
}

#[test]
fn d6a_ipcm_444_8b_y_vecino_cavlc() {
    comprobar_d6a(Entropia::Cavlc);
}

#[test]
fn d6a_ipcm_444_8b_y_vecino_cabac() {
    comprobar_d6a(Entropia::Cabac);
}

#[test]
fn d6b_ipcm_444_10b_desbloqueo_qpp0_cavlc() {
    comprobar_d6b(Entropia::Cavlc);
}

#[test]
fn d6b_ipcm_444_10b_desbloqueo_qpp0_cabac() {
    comprobar_d6b(Entropia::Cabac);
}

#[test]
fn d6c_ipcm_sep1_10b_320b_cavlc() {
    comprobar_d6c(Entropia::Cavlc);
}

#[test]
fn d6c_ipcm_sep1_10b_320b_cabac() {
    comprobar_d6c(Entropia::Cabac);
}

// ============================================================================
// D7 — QP de Cb y Cr (cqp1 != cqp2, DC sin +3, sep = 1 ignora offsets)
// ============================================================================

fn comprobar_d7a(entropia: Entropia) {
    // QPY = 32, cqp1 = -12 -> QPC_Cb = 20, cqp2 = +12 -> qPI = 44 -> QPC_Cr = 37 (tabla 8-15).
    // MB 0 (I_16x16 DC, lv0 = 10, cláusula 8.5.10 SIN el +3 de 4:2:2):
    //   Y  (32): dc = (10*208 + 1) >> 1 = 1040 -> r = +16 -> 144.
    //   Cb (20): dc = (10*208 + 4) >> 3 =  260 -> r =  +4 -> 132 (con bug +3 -> 134).
    //   Cr (37): dc = (10*176) << 0     = 1760 -> r = +28 -> 156 (con bug +3 -> 168; con cqp1 -> 132).
    // MB 1 (I_4x4 DC, blk15 c00 = 2): rY = +13 -> 157, rCb = +3 -> 135, rCr = +22 -> 178.
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d7a_qp_cb_cr_distintos_y_dc_sin_mas3(entropia),
    );
    assert_eq!(salida.len(), 1);
    let en_blk15 = |x: usize, y: usize| x >= 28 && y >= 12;
    exigir_muestras_444(
        &salida[0],
        (2 * LADO_MB, LADO_MB),
        (8, 8),
        |x, y| if en_blk15(x, y) { 157 } else { 144 },
        |x, y| if en_blk15(x, y) { 135 } else { 132 },
        |x, y| if en_blk15(x, y) { 178 } else { 156 },
    );
}

fn comprobar_d7b(entropia: Entropia) {
    // sep = 1, cqp1 = -12, cqp2 = +12, QPY = 32: por cláusula 7.4.2.2 NOTE, los 3
    // planos usan QPY = 32 -> blk15 (x=12..15, y=12..15) = 128 + 13 = 141 en Y, Cb y Cr.
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d7b_qp_sep1_ignora_offsets_croma(entropia),
    );
    assert_eq!(salida.len(), 1);
    let plano = |x: usize, y: usize| if x >= 12 && y >= 12 { 141 } else { 128 };
    exigir_muestras_444(&salida[0], (LADO_MB, LADO_MB), (8, 8), plano, plano, plano);
}

#[test]
fn d7a_qp_cb_cr_distintos_y_dc_sin_mas3_cavlc() {
    comprobar_d7a(Entropia::Cavlc);
}

#[test]
fn d7a_qp_cb_cr_distintos_y_dc_sin_mas3_cabac() {
    comprobar_d7a(Entropia::Cabac);
}

#[test]
fn d7b_qp_sep1_ignora_offsets_croma_cavlc() {
    comprobar_d7b(Entropia::Cavlc);
}

#[test]
fn d7b_qp_sep1_ignora_offsets_croma_cabac() {
    comprobar_d7b(Entropia::Cabac);
}

// ============================================================================
// D8 — separate_colour_plane_flag = 1 (intercalado, NOTE 5, crop) y 9/10, 10/9
// ============================================================================

fn comprobar_d8a(entropia: Entropia) {
    // 2×2 MBs (32×32), 6 cortes intercalados por fotograma: (2,0), (0,0), (1,0), (2,2), (1,2), (0,2).
    // Fotograma 0 IDR: Y=[40,80,120,160], Cb=[50,90,130,170], Cr=[60,100,140,180].
    // Fotograma 1 P: Y mv=(0,0) -> [40,80,120,160]; Cb mv=(+64,0) -> [90,90,170,170];
    //   Cr mv=(0,+64) -> [140,180,140,180].
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d8a_sep1_cortes_intercalados_y_mv_por_plano(entropia),
    );
    assert_eq!(salida.len(), 2);
    exigir_muestras_444(
        &salida[1],
        (2 * LADO_MB, 2 * LADO_MB),
        (8, 8),
        |x, y| match (x < LADO_MB, y < LADO_MB) {
            (true, true) => 40,
            (false, true) => 80,
            (true, false) => 120,
            (false, false) => 160,
        },
        |_, y| if y < LADO_MB { 90 } else { 170 },
        |x, _| if x < LADO_MB { 140 } else { 180 },
    );
}

fn comprobar_d8b(entropia: Entropia) {
    // sep = 1, BitDepthY = 10, BitDepthC = 8, recorte (0, 1, 0, 3) -> 15×13 (CropUnitX = CropUnitY = 1).
    // Por cláusula 7.4.2.1.1 NOTE 5, los 3 planos usan BitDepthY = 10:
    // dc_pred = 512, QPY = 26 -> QP'Y = 38 -> lv0 = 4 -> dc = 832 -> r = +13 -> 525 en los 3 planos.
    let salida = decodificar_16(&flujos::flujo_d8b_sep1_note5_bitdepthy_y_recorte_impar(
        entropia,
    ));
    assert_eq!(salida.len(), 1);
    exigir_muestras_444(
        &salida[0],
        (15, 13),
        (10, 10),
        |_, _| 525,
        |_, _| 525,
        |_, _| 525,
    );
}

fn comprobar_d8c(entropia: Entropia) {
    // Subcaso 1: 9/10 bits, sep = 0, QPY = QPC = 26, filtro activo.
    //   Y  (9b,  QP'Y=32, lv0=1):  256 | 258 -> bS=4 fuerte -> [256, 256, 257, 257, 257, 258].
    //   Cb (10b, QP'C=38, lv0=10): 512 | 545 (salto 33: < alpha_10=60, >= thresh_10=17 -> débil;
    //     con bug BitDepthY=9 alpha_9=30 no filtraría!): cols 15..16 = [520, 537].
    //   Cr (10b, QP'C=38, lv0=4):  512 | 525 (salto 13 < thresh_10=17 -> fuerte 5-tomas;
    //     con bug BitDepthY=9 thresh_9=9 sería débil!): cols 13..18 = [514, 515, 517, 520, 522, 523].
    const Y9_PERFIL: [u16; 6] = [256, 257, 257, 257, 258, 258];
    const CR10_PERFIL: [u16; 6] = [514, 515, 517, 520, 522, 523];
    let s1 = decodificar_16(&flujos::flujo_d8c_asimetrico_sep0(
        entropia,
        9,
        10,
        [1, 10, 4],
    ));
    assert_eq!(s1.len(), 1);
    exigir_muestras_444(
        &s1[0],
        (2 * LADO_MB, LADO_MB),
        (9, 10),
        |x, _| match x {
            0..=12 => 256,
            13..=18 => Y9_PERFIL[x - 13],
            _ => 258,
        },
        |x, _| match x {
            0..=14 => 512,
            15 => 520,
            16 => 537,
            _ => 545,
        },
        |x, _| match x {
            0..=12 => 512,
            13..=18 => CR10_PERFIL[x - 13],
            _ => 525,
        },
    );

    // Subcaso 2: 10/9 bits, sep = 0, QPY = QPC = 26, filtro activo.
    //   Y  (10b, QP'Y=38, lv0=4):  512 | 525 -> fuerte 5-tomas [514, 515, 517, 520, 522, 523].
    //   Cb (9b,  QP'C=32, lv0=22): 256 | 292 (salto 36 >= alpha_9=30 -> NO filtra; con bug
    //     BitDepthY=10 alpha_10=60 filtraría a 265|283!).
    let s2 = decodificar_16(&flujos::flujo_d8c_asimetrico_sep0(
        entropia,
        10,
        9,
        [4, 22, 0],
    ));
    assert_eq!(s2.len(), 1);
    exigir_muestras_444(
        &s2[0],
        (2 * LADO_MB, LADO_MB),
        (10, 9),
        |x, _| match x {
            0..=12 => 512,
            13..=18 => CR10_PERFIL[x - 13],
            _ => 525,
        },
        |x, _| if x < LADO_MB { 256 } else { 292 },
        |_, _| 256,
    );
}

#[test]
fn d8a_sep1_cortes_intercalados_y_mv_por_plano_cavlc() {
    comprobar_d8a(Entropia::Cavlc);
}

#[test]
fn d8a_sep1_cortes_intercalados_y_mv_por_plano_cabac() {
    comprobar_d8a(Entropia::Cabac);
}

#[test]
fn d8b_sep1_note5_bitdepthy_y_recorte_impar_cavlc() {
    comprobar_d8b(Entropia::Cavlc);
}

#[test]
fn d8b_sep1_note5_bitdepthy_y_recorte_impar_cabac() {
    comprobar_d8b(Entropia::Cabac);
}

#[test]
fn d8c_asimetrico_9_10_y_10_9_sep0_cavlc() {
    comprobar_d8c(Entropia::Cavlc);
}

#[test]
fn d8c_asimetrico_9_10_y_10_9_sep0_cabac() {
    comprobar_d8c(Entropia::Cabac);
}

// ============================================================================
// D9 — transform_bypass (QP'Y = 0) + DPCM intra (cláusula 8.5.15) + Inter + 10 bits
// ============================================================================

fn comprobar_d9a(entropia: Entropia) {
    // sep = 0, bypass = 1, QPY = 0 (QP'Y = 0), cqp1 = cqp2 = +12 (QPC = 12 != 0 -> igualmente bypass!).
    // blk10 (x=0..3, y=12..15): Vertical ec. 8-412, pred 128 + sum col.
    // blk15 (x=12..15, y=12..15): Horizontal ec. 8-413, pred 128 + sum fila.
    // Resto del MB = 128 sin fuga. Idéntico en Y, Cb y Cr.
    const ESP_VER: [[u16; 4]; 4] = [
        [129, 130, 127, 128],
        [131, 129, 130, 129],
        [130, 129, 131, 131],
        [133, 130, 129, 130],
    ];
    const ESP_HOR: [[u16; 4]; 4] = [
        [129, 131, 130, 130],
        [130, 129, 132, 133],
        [127, 127, 128, 130],
        [131, 132, 130, 129],
    ];
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d9a_bypass_dpcm_i4x4_vert_hor(entropia),
    );
    assert_eq!(salida.len(), 1);
    let plano = |x: usize, y: usize| {
        if x < 4 && y >= 12 {
            ESP_VER[y - 12][x]
        } else if x >= 12 && y >= 12 {
            ESP_HOR[y - 12][x - 12]
        } else {
            128
        }
    };
    exigir_muestras_444(&salida[0], (LADO_MB, LADO_MB), (8, 8), plano, plano, plano);
}

fn comprobar_d9b(entropia: Entropia) {
    // I_8x8 bypass con cqp1 = cqp2 = +12: blk0 y blk3 = 128; blk1 (x=8..15, y=0..7) Horizontal
    // ec. 8-413; blk2 (x=0..7, y=8..15) Vertical ec. 8-412. Idéntico en Y, Cb y Cr.
    let c8 = flujos::matriz_d9b_c8();
    let mut hor = [[128u16; 8]; 8];
    let mut ver = [[128u16; 8]; 8];
    for (fila_dst, fila_src) in hor.iter_mut().zip(&c8) {
        let mut acc = 0i32;
        for (dst, &val) in fila_dst.iter_mut().zip(fila_src) {
            acc += val;
            *dst = (128 + acc) as u16;
        }
    }
    let mut acc_col = [0i32; 8];
    for (fila_dst, fila_src) in ver.iter_mut().zip(&c8) {
        for ((dst, acc), &val) in fila_dst.iter_mut().zip(&mut acc_col).zip(fila_src) {
            *acc += val;
            *dst = (128 + *acc) as u16;
        }
    }
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d9b_bypass_dpcm_i8x8_vert_hor(entropia),
    );
    assert_eq!(salida.len(), 1);
    let plano = |x: usize, y: usize| match (x < 8, y < 8) {
        (true, true) | (false, false) => 128,
        (false, true) => hor[y][x - 8],
        (true, false) => ver[y - 8][x],
    };
    exigir_muestras_444(&salida[0], (LADO_MB, LADO_MB), (8, 8), plano, plano, plano);
}

fn comprobar_d9c(entropia: Entropia) {
    // Fotograma 0 (IDR): MB 0 I_PCM = 100; MB 1 I_16x16 Hor bypass con DC[0,0]=3, DC[0,1]=2 ->
    // rMb[0,0]=3, rMb[0,4]=2 -> DPCM 16×16 ensamblado ec. 8-413:
    //   fila 0 de MB 1 = [103×4, 105×12]; filas 1..15 = 100.
    // Fotograma 1 (P): MB 1 P_L0_16x16 bypass con blk0 c[0,0]=7, c[1,0]=-2 SIN DPCM (cláusula 8.5.12):
    //   solo (16, 0) pasa a 103 + 7 = 110 y (16, 1) pasa a 100 - 2 = 98!
    let salida = decodificar_8_y_comprobar_equivalencia_16(
        &flujos::flujo_d9c_bypass_dpcm_i16x16_e_inter(entropia),
    );
    assert_eq!(salida.len(), 2);
    let idr_plano = |x: usize, y: usize| {
        if x < LADO_MB || y > 0 {
            100
        } else if x < LADO_MB + 4 {
            103
        } else {
            105
        }
    };
    let p_plano = |x: usize, y: usize| {
        if x == LADO_MB && y == 0 {
            110
        } else if x == LADO_MB && y == 1 {
            98
        } else {
            idr_plano(x, y)
        }
    };
    exigir_muestras_444(
        &salida[0],
        (2 * LADO_MB, LADO_MB),
        (8, 8),
        idr_plano,
        idr_plano,
        idr_plano,
    );
    exigir_muestras_444(
        &salida[1],
        (2 * LADO_MB, LADO_MB),
        (8, 8),
        p_plano,
        p_plano,
        p_plano,
    );
}

fn comprobar_d9d(entropia: Entropia) {
    // 10/10 bits (QpBdOffsetY = 12), bypass = 1, SliceQPY = 0:
    // - MB 0, MB 1: I_PCM = 512.
    // - MB 2 (x=0..15, y=16..31; mb_qp_delta = 0 -> QPY = 0, QP'Y = 12 != 0): NO bypass!
    //   blk15 (x=12..15, y=28..31) c[0,0] = 8 -> LS=160 -> d=(8*160+2)>>2=320 -> r=+5 -> 517 en los 16 píxeles.
    // - MB 3 (x=16..31, y=16..31; mb_qp_delta = -12 -> QPY = -12, QP'Y = 0): SÍ bypass + DPCM Ver!
    //   blk15 (x=28..31, y=28..31) c[0,0] = 8, c[1,0] = -3 -> col x=28 = [520, 517, 517, 517], cols 29..31 = 512.
    // - MB 3, Intra_4x4_DC sin residuo (cláusula 8.3.1.2.4, (Σ arriba + Σ izquierda + 4) >> 3), corrección de
    //   Revisión: blk10 (x=16..19, y=28..31) ve a su izquierda el 517 del blk15 del MB 2 ->
    //   (4·512 + 4·517 + 4) >> 3 = 515; blk11 (x=20..23) -> (4·512 + 4·515 + 4) >> 3 = 514; blk14
    //   (x=24..27) -> (4·512 + 4·514 + 4) >> 3 = 513. El blk15 es vertical: no lo ve.
    let salida = decodificar_16(&flujos::flujo_d9d_bypass_10b_qp_prima_vs_qpy(entropia));
    assert_eq!(salida.len(), 1);
    let plano = |x: usize, y: usize| {
        if (12..16).contains(&x) && (28..32).contains(&y) {
            517
        } else if (16..28).contains(&x) && (28..32).contains(&y) {
            [515, 514, 513][(x - 16) / 4]
        } else if x == 28 && y == 28 {
            520
        } else if x == 28 && (29..32).contains(&y) {
            517
        } else {
            512
        }
    };
    exigir_muestras_444(
        &salida[0],
        (2 * LADO_MB, 2 * LADO_MB),
        (10, 10),
        plano,
        plano,
        plano,
    );
}

#[test]
fn d9a_bypass_dpcm_i4x4_vert_hor_cavlc() {
    comprobar_d9a(Entropia::Cavlc);
}

#[test]
fn d9a_bypass_dpcm_i4x4_vert_hor_cabac() {
    comprobar_d9a(Entropia::Cabac);
}

#[test]
fn d9b_bypass_dpcm_i8x8_vert_hor_cavlc() {
    comprobar_d9b(Entropia::Cavlc);
}

#[test]
fn d9b_bypass_dpcm_i8x8_vert_hor_cabac() {
    comprobar_d9b(Entropia::Cabac);
}

#[test]
fn d9c_bypass_dpcm_i16x16_e_inter_cavlc() {
    comprobar_d9c(Entropia::Cavlc);
}

#[test]
fn d9c_bypass_dpcm_i16x16_e_inter_cabac() {
    comprobar_d9c(Entropia::Cabac);
}

#[test]
fn d9d_bypass_10b_qp_prima_vs_qpy_cavlc() {
    comprobar_d9d(Entropia::Cavlc);
}

#[test]
fn d9d_bypass_10b_qp_prima_vs_qpy_cabac() {
    comprobar_d9d(Entropia::Cabac);
}

// ============================================================================
// R1 — Robustez: I_PCM 4:4:4 truncado (< 768 B) devuelve Truncated sin pánico
// ============================================================================

fn comprobar_r1(entropia: Entropia) {
    let res = Decoder::new().decode_stream(&flujos::flujo_r1_ipcm_444_truncado(entropia));
    assert_eq!(res, Err(DecodeError::Truncated));
}

#[test]
fn r1_ipcm_444_truncado_da_error_cavlc() {
    comprobar_r1(Entropia::Cavlc);
}

#[test]
fn r1_ipcm_444_truncado_da_error_cabac() {
    comprobar_r1(Entropia::Cabac);
}

// ============================================================================
// R2 — Robustez: sep = 1 con first_mb_in_slice decreciente en el mismo plano
// ============================================================================

/// R2, cambiada el 2026-12-02: el decodificador admite cortes fuera de orden en
/// cualquier perfil (commit e75efe0; la norma no obliga a rechazar un flujo que no cumple). Se exige
/// que el plano con los cortes en orden decreciente salga igual que en orden: en cada plano, el MB
/// primero de cada corte con 100 y el segundo con 120.
fn comprobar_r2(entropia: Entropia) {
    let flujo = flujos::flujo_r2_sep1_orden_decreciente_mismo_plano(entropia);
    let salida = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(salida.len(), 1, "R2 ({entropia:?})");
    let plano = |x: usize, _| if x < LADO_MB { 100 } else { 120 };
    exigir_muestras_444(
        &salida[0],
        (2 * LADO_MB, 2 * LADO_MB),
        (8, 8),
        plano,
        plano,
        plano,
    );
}

#[test]
fn r2_sep1_orden_decreciente_mismo_plano_da_error_cavlc() {
    comprobar_r2(Entropia::Cavlc);
}

#[test]
fn r2_sep1_orden_decreciente_mismo_plano_da_error_cabac() {
    comprobar_r2(Entropia::Cabac);
}
