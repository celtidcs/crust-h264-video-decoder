//! Barreras sintéticas de vídeo entrelazado PAFF según UIT-T H.264 V15 (08/2024).
//!
//! Los casos válidos comprueban todas las muestras de cada plano y la equivalencia entre
//! Bits8 y Bits16 en CAVLC y CABAC. El cálculo normativo de E4b sigue la cláusula 8.2.1.1.
//!
//! - E1 comprueba cuadros y recorte (cláusula 7.4.2.1.1). E2–E6 cubren pares, listas, POC, marcado
//!   y campos sin pareja (cláusulas 8.2.1, 8.2.4, 8.2.5 y cláusula C.4.5).
//! - E7 comprueba barridos y contextos de campo (cláusulas 8.5.6, 8.5.7 y 9.3).
//! - E8–E10 cubren paridad de croma, predicción directa y ponderación (cláusula 8.4).
//! - E11 comprueba el desbloqueo en campos (cláusula 8.7). R1 y R2 exigen los errores exactos de
//!   las barreras de sintaxis y referencias (cláusula 7.4.2.1.1 y cláusula 7.4.5.1).

#[path = "entrelazado/entropia.rs"]
mod entropia;
#[path = "entrelazado/flujos.rs"]
mod flujos;

use crust_h264_video_decoder::{ChromaFormat, DecodeError, Decoder, Frame};
use flujos::{Entropia, FormatoE1, LADO_MB};

// ============================================================================
// Tablas de muestras calculadas según las ecuaciones de H.264.
// ============================================================================

/// Luma esperada del campo superior `32×16` de **E7** (`I_4x4` DC + `I_8x8` DC, `QPY = 26`).
#[rustfmt::skip]
const E7_LUMA_TOP: [[u8; 32]; 16] = [
    [
        138, 138, 138, 138, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129,
        142, 140, 134, 131, 131, 134, 140, 142, 128, 128, 128, 128, 128, 128, 128, 128,
    ],
    [
        143, 143, 143, 143, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129,
        139, 136, 131, 129, 129, 131, 136, 139, 128, 128, 128, 128, 128, 128, 128, 128,
    ],
    [
        127, 127, 127, 127, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129,
        131, 130, 127, 125, 125, 127, 130, 131, 128, 128, 128, 128, 128, 128, 128, 128,
    ],
    [
        106, 106, 106, 106, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129, 129,
        126, 126, 124, 124, 124, 124, 126, 126, 128, 128, 128, 128, 128, 128, 128, 128,
    ],
    [
        106, 106, 106, 106, 118, 118, 118, 118, 124, 124, 124, 124, 127, 127, 127, 127,
        121, 122, 123, 124, 124, 123, 122, 121, 128, 128, 128, 128, 128, 128, 128, 128,
    ],
    [
        106, 106, 106, 106, 118, 118, 118, 118, 124, 124, 124, 124, 127, 127, 127, 127,
        121, 122, 125, 127, 127, 125, 122, 121, 128, 128, 128, 128, 128, 128, 128, 128,
    ],
    [
        106, 106, 106, 106, 118, 118, 118, 118, 124, 124, 124, 124, 127, 127, 127, 127,
        121, 124, 129, 131, 131, 129, 124, 121, 128, 128, 128, 128, 128, 128, 128, 128,
    ],
    [
        106, 106, 106, 106, 118, 118, 118, 118, 124, 124, 124, 124, 127, 127, 127, 127,
        122, 125, 131, 133, 133, 131, 125, 122, 128, 128, 128, 128, 128, 128, 128, 128,
    ],
    [
        106, 106, 106, 106, 112, 112, 112, 112, 118, 118, 118, 118, 123, 123, 123, 123,
        125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126,
    ],
    [
        106, 106, 106, 106, 112, 112, 112, 112, 118, 118, 118, 118, 123, 123, 123, 123,
        125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126,
    ],
    [
        106, 106, 106, 106, 112, 112, 112, 112, 118, 118, 118, 118, 123, 123, 123, 123,
        125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126,
    ],
    [
        106, 106, 106, 106, 112, 112, 112, 112, 118, 118, 118, 118, 123, 123, 123, 123,
        125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126,
    ],
    [
        106, 106, 106, 106, 109, 109, 109, 109, 114, 114, 114, 114, 119, 119, 119, 119,
        125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126,
    ],
    [
        106, 106, 106, 106, 109, 109, 109, 109, 114, 114, 114, 114, 119, 119, 119, 119,
        125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126,
    ],
    [
        106, 106, 106, 106, 109, 109, 109, 109, 114, 114, 114, 114, 119, 119, 119, 119,
        125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126,
    ],
    [
        106, 106, 106, 106, 109, 109, 109, 109, 114, 114, 114, 114, 119, 119, 119, 119,
        125, 125, 125, 125, 125, 125, 125, 125, 126, 126, 126, 126, 126, 126, 126, 126,
    ],
];

/// Filas de croma 4:2:0 de **E8a** (tabla 8-10: `+2` octavos en `Bot(0)` y `-2` en `Top(1)`).
const E8A_BOT0_CB: [u8; 8] = [46, 70, 94, 118, 142, 166, 190, 208];
const E8A_BOT0_CR: [u8; 8] = [210, 186, 162, 138, 114, 90, 66, 48];
const E8A_TOP1_CB: [u8; 8] = [46, 64, 88, 112, 136, 160, 184, 204];
const E8A_TOP1_CR: [u8; 8] = [210, 192, 168, 144, 120, 96, 72, 53];

/// Filas esperadas de **E9a** (cuadro P futuro y par B temporal con `Frm_To_Fld`).
#[rustfmt::skip]
const E9A_F1_Y: [u8; 32] = [
     32,  38,  44,  50,  56,  62,  68,  74,  80,  86,  92,  98, 104, 110, 116, 122,
    128, 134, 140, 146, 152, 158, 164, 170, 176, 182, 188, 194, 200, 206, 206, 206,
];
const E9A_B_TOP_Y: [u8; 16] = [
    28, 38, 50, 62, 74, 86, 98, 110, 122, 134, 146, 158, 170, 182, 195, 203,
];
const E9A_B_BOT_Y: [u8; 16] = [
    37, 47, 59, 71, 83, 95, 107, 119, 131, 143, 155, 167, 179, 191, 204, 207,
];

/// Filas esperadas de **E9b** (cuadro P futuro `mv=(0,2)` y par B espacial `colZeroFlag=0`).
#[rustfmt::skip]
const E9B_F1_Y: [u8; 32] = [
     22,  29,  35,  41,  47,  53,  59,  65,  71,  77,  83,  89,  95, 101, 107, 113,
    119, 125, 131, 137, 143, 149, 155, 161, 167, 173, 179, 185, 191, 197, 204, 207,
];
const E9B_B_TOP_Y: [u8; 16] = [
    44, 56, 68, 80, 92, 104, 116, 128, 140, 152, 164, 176, 188, 200, 200, 200,
];
const E9B_B_BOT_Y: [u8; 16] = [
    50, 62, 74, 86, 98, 110, 122, 134, 146, 158, 170, 182, 194, 206, 206, 206,
];

/// Luma esperada `32×32` del campo superior de **E11a** (`bS = 4` vertical / `bS = 3` horizontal).
#[rustfmt::skip]
const E11A_LUMA_TOP: [[u8; 32]; 32] = [
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 121, 123, 126,
        131, 133, 135, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138,
    ],
    [
        123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 125, 127, 129,
        129, 130, 131, 133, 133, 133, 133, 133, 133, 133, 133, 133, 133, 133, 133, 133,
    ],
    [
        126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 126, 127, 129, 131,
        128, 129, 129, 131, 131, 131, 131, 131, 131, 131, 131, 131, 131, 131, 131, 131,
    ],
    [
        130, 130, 130, 130, 130, 130, 130, 130, 130, 130, 130, 130, 130, 130, 129, 127,
        127, 126, 126, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125,
    ],
    [
        133, 133, 133, 133, 133, 133, 133, 133, 133, 133, 133, 133, 133, 132, 130, 128,
        126, 125, 124, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123,
    ],
    [
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 134, 132, 129,
        126, 124, 122, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 136, 133, 131,
        126, 123, 120, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118, 118,
    ],
];

/// Luma esperada `32×32` del campo superior P de **E11b** (`mvlimit = 2` y `bS = 2` por coefs).
#[rustfmt::skip]
const E11B_LUMA_TOP: [[u8; 32]; 32] = [
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114,
        137, 136, 136, 137, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116, 116,
        135, 134, 135, 136, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 138, 133, 131,
        132, 130, 131, 132, 132, 135, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 131, 129,
        130, 128, 129, 131, 132, 135, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 135, 133,
        132, 130, 131, 132, 132, 135, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 135, 133,
        132, 131, 131, 133, 132, 135, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        135, 134, 135, 135, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        137, 136, 136, 137, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
    [
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
        140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140,
    ],
];

// ============================================================================
// Funciones auxiliares comunes de decodificación y aserción del 100 % de las muestras
// ============================================================================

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

// ============================================================================
// E1 — Entrelazado: frame_mbs_only_flag = 0 solo cuadros + CropUnitY (4:2:0 y 4:2:2)
// ============================================================================

fn comprobar_e1_420(entropia: Entropia) {
    let flujo = flujos::flujo_e1_fmo0_cuadro_recorte(entropia, FormatoE1::Yuv420);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    // 16×32 con frame_crop_bottom_offset = 1 y CropUnitY = 4 (ec. 7-20) -> 16×28.
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (LADO_MB, 28),
        |x, y| (16 + y * 4 + x) as u8,
        |cx, cy| (40 + cy * 6 + cx) as u8,
        |cx, cy| (220 - cy * 6 - cx) as u8,
    );
}

fn comprobar_e1_422(entropia: Entropia) {
    let flujo = flujos::flujo_e1_fmo0_cuadro_recorte(entropia, FormatoE1::Yuv422);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    // 16×32 con frame_crop_bottom_offset = 1 y CropUnitY = 2 (ec. 7-20) -> 16×30.
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv422,
        (LADO_MB, 30),
        |x, y| (16 + y * 4 + x) as u8,
        |cx, cy| (40 + cy * 3 + cx) as u8,
        |cx, cy| (220 - cy * 3 - cx) as u8,
    );
}

#[test]
fn e1a_fmo0_cuadro_recorte_420_cavlc() {
    comprobar_e1_420(Entropia::Cavlc);
}

#[test]
fn e1a_fmo0_cuadro_recorte_420_cabac() {
    comprobar_e1_420(Entropia::Cabac);
}

#[test]
fn e1b_fmo0_cuadro_recorte_422_cavlc() {
    comprobar_e1_422(Entropia::Cavlc);
}

#[test]
fn e1b_fmo0_cuadro_recorte_422_cabac() {
    comprobar_e1_422(Entropia::Cabac);
}

// ============================================================================
// E2a y E2b — PAFF par complementario (Top IDR -> Bot P y Bot IDR -> Top P)
// ============================================================================

fn comprobar_e2a(entropia: Entropia) {
    const CB_BOT: [u8; 8] = [92, 96, 100, 104, 108, 112, 116, 118];
    const CR_BOT: [u8; 8] = [148, 144, 140, 136, 132, 128, 124, 122];
    let flujo = flujos::flujo_e2a_paff_par_top_idr_bot_p(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (LADO_MB, 2 * LADO_MB),
        |x, y| {
            let fy = y / 2;
            if y % 2 == 0 {
                (40 + x * 4 + fy * 6) as u8
            } else {
                let xs = (x + 1).min(LADO_MB - 1);
                (40 + xs * 4 + fy * 6) as u8
            }
        },
        |cx, cy| {
            if cy % 2 == 0 {
                (90 + cx * 4) as u8
            } else {
                CB_BOT[cx]
            }
        },
        |cx, cy| {
            if cy % 2 == 0 {
                (150 - cx * 4) as u8
            } else {
                CR_BOT[cx]
            }
        },
    );
}

fn comprobar_e2b(entropia: Entropia) {
    let flujo = flujos::flujo_e2b_paff_par_bot_idr_primero(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (LADO_MB, 2 * LADO_MB),
        |x, y| {
            let fy = y / 2;
            if y % 2 == 0 {
                let fys = (fy + 1).min(LADO_MB - 1);
                (30 + x * 5 + fys * 4) as u8
            } else {
                (30 + x * 5 + fy * 4) as u8
            }
        },
        |cx, _| (80 + cx * 6) as u8,
        |cx, _| (190 - cx * 6) as u8,
    );
}

#[test]
fn e2a_paff_par_top_idr_bot_p_cavlc() {
    comprobar_e2a(Entropia::Cavlc);
}

#[test]
fn e2a_paff_par_top_idr_bot_p_cabac() {
    comprobar_e2a(Entropia::Cabac);
}

#[test]
fn e2b_paff_par_bot_idr_primero_cavlc() {
    comprobar_e2b(Entropia::Cavlc);
}

#[test]
fn e2b_paff_par_bot_idr_primero_cabac() {
    comprobar_e2b(Entropia::Cabac);
}

// ============================================================================
// E3 — Alternancia de paridad (cláusula 8.2.4.2.5) y reordenación PicNum (cláusula 8.2.4.3.1)
// ============================================================================

fn comprobar_e3(entropia: Entropia) {
    let flujo = flujos::flujo_e3_paff_listas_y_reordenacion(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 3);
    let dims = (4 * LADO_MB, 2 * LADO_MB);
    exigir_par_uniforme_420(&frames[0], dims, (40, 80, 160), (80, 96, 144));
    exigir_par_uniforme_420(&frames[1], dims, (120, 112, 128), (160, 128, 112));
    // Par 2: Top(2) sin reordenación = [Top1, Bot1, Top0, Bot0];
    // Bot(2) con reordenación [-5 -> Top0, +4 -> Top2] y ref_idx [1, 0, 2, 3].
    const TOP2: [(u8, u8, u8); 4] = [
        (120, 112, 128),
        (160, 128, 112),
        (40, 80, 160),
        (80, 96, 144),
    ];
    const BOT2: [(u8, u8, u8); 4] = [
        (120, 112, 128),
        (40, 80, 160),
        (160, 128, 112),
        (80, 96, 144),
    ];
    exigir_muestras(
        &frames[2],
        ChromaFormat::Yuv420,
        dims,
        |x, y| {
            let mb = x / LADO_MB;
            if y % 2 == 0 {
                TOP2[mb].0
            } else {
                BOT2[mb].0
            }
        },
        |cx, cy| {
            let mb = cx / (LADO_MB / 2);
            if cy % 2 == 0 {
                TOP2[mb].1
            } else {
                BOT2[mb].1
            }
        },
        |cx, cy| {
            let mb = cx / (LADO_MB / 2);
            if cy % 2 == 0 {
                TOP2[mb].2
            } else {
                BOT2[mb].2
            }
        },
    );
}

#[test]
fn e3_paff_listas_y_reordenacion_cavlc() {
    comprobar_e3(Entropia::Cavlc);
}

#[test]
fn e3_paff_listas_y_reordenacion_cabac() {
    comprobar_e3(Entropia::Cabac);
}

// ============================================================================
// E4a y E4b — POC tipo 2 en campos y POC tipo 0 con MMCO 5 (brechas UIT)
// ============================================================================

fn comprobar_e4a(entropia: Entropia) {
    let flujo = flujos::flujo_e4a_paff_poc_tipo2(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 3);
    let dims = (LADO_MB, 2 * LADO_MB);
    exigir_par_uniforme_420(&frames[0], dims, (50, 128, 128), (60, 128, 128));
    exigir_par_uniforme_420(&frames[1], dims, (110, 128, 128), (120, 128, 128));
    exigir_par_uniforme_420(&frames[2], dims, (170, 128, 128), (180, 128, 128));
}

fn comprobar_e4b(entropia: Entropia) {
    let flujo = flujos::flujo_e4b_paff_poc_tipo0_mmco5(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 4);
    let dims = (LADO_MB, 2 * LADO_MB);
    // Orden de visualización exacto: F0 (40), F1 (100), Par 3 (150/160, POC 8/10), Par 2
    // (200/210, POC 16/17). Con bug prevPicOrderCntLsb = 0 tras MMCO 5 se invertirían 2 y 3.
    exigir_par_uniforme_420(&frames[0], dims, (40, 128, 128), (40, 128, 128));
    exigir_par_uniforme_420(&frames[1], dims, (100, 128, 128), (100, 128, 128));
    exigir_par_uniforme_420(&frames[2], dims, (150, 128, 128), (160, 128, 128));
    exigir_par_uniforme_420(&frames[3], dims, (200, 128, 128), (210, 128, 128));
}

#[test]
fn e4a_paff_poc_tipo2_cavlc() {
    comprobar_e4a(Entropia::Cavlc);
}

#[test]
fn e4a_paff_poc_tipo2_cabac() {
    comprobar_e4a(Entropia::Cabac);
}

#[test]
fn e4b_paff_poc_tipo0_mmco5_cavlc() {
    comprobar_e4b(Entropia::Cavlc);
}

#[test]
fn e4b_paff_poc_tipo0_mmco5_cabac() {
    comprobar_e4b(Entropia::Cabac);
}

// ============================================================================
// E5 — MMCO 1, 2, 3, 4 y 6 sobre campos individuales (brecha UIT)
// ============================================================================

fn comprobar_e5(entropia: Entropia) {
    let flujo = flujos::flujo_e5_paff_mmco_1_2_3_6(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 3);
    let dims = (2 * LADO_MB, 2 * LADO_MB);
    exigir_par_uniforme_420(&frames[0], dims, (40, 128, 128), (60, 128, 128));
    exigir_par_uniforme_420(&frames[1], dims, (100, 128, 128), (120, 128, 128));
    // Par 2: Top(2) = [Bot(0)=60, Bot(1)=120]; tras MMCO 2 (LongTermPicNum=2 desmarca Bot(0)),
    // Bot(2) = [Top(1)=100, Bot(1)=120].
    exigir_muestras(
        &frames[2],
        ChromaFormat::Yuv420,
        dims,
        |x, y| match (y % 2 == 0, x < LADO_MB) {
            (true, true) => 60,
            (true, false) | (false, false) => 120,
            (false, true) => 100,
        },
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e5_paff_mmco_1_2_3_6_cavlc() {
    comprobar_e5(Entropia::Cavlc);
}

#[test]
fn e5_paff_mmco_1_2_3_6_cabac() {
    comprobar_e5(Entropia::Cabac);
}

// ============================================================================
// E6 — Salida de campo suelto sin pareja (cláusula C.4.5.3 / JM write_unpaired_field)
// ============================================================================

fn comprobar_e6(entropia: Entropia) {
    let flujo = flujos::flujo_e6_paff_campo_suelto(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    exigir_par_uniforme_420(
        &frames[0],
        (LADO_MB, 2 * LADO_MB),
        (200, 90, 170),
        (128, 128, 128),
    );
}

#[test]
fn e6_paff_campo_suelto_cavlc() {
    comprobar_e6(Entropia::Cavlc);
}

#[test]
fn e6_paff_campo_suelto_cabac() {
    comprobar_e6(Entropia::Cabac);
}

// ============================================================================
// E7 — Barrido de campo (Tablas 8-13 y 8-14) + CABAC campo + Tabla 9-43
// ============================================================================

fn comprobar_e7(entropia: Entropia) {
    let flujo = flujos::flujo_e7_paff_barrido_campo_4x4_8x8(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (2 * LADO_MB, 2 * LADO_MB),
        |x, y| {
            if y % 2 == 0 {
                E7_LUMA_TOP[y / 2][x]
            } else {
                128
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e7_paff_barrido_campo_4x4_8x8_cavlc() {
    comprobar_e7(Entropia::Cavlc);
}

#[test]
fn e7_paff_barrido_campo_4x4_8x8_cabac() {
    comprobar_e7(Entropia::Cabac);
}

// ============================================================================
// E8a y E8b — MV de croma por paridad Tabla 8-10 (±2 en 4:2:0, 0 en 4:2:2)
// ============================================================================

fn comprobar_e8a(entropia: Entropia) {
    let flujo = flujos::flujo_e8a_paff_croma_paridad_420(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 2);
    let dims = (LADO_MB, 2 * LADO_MB);
    // Par 0: Top(0) rampa 40+24*cfy / 216-24*cfy; Bot(0) predice de Top(0) (+2 octavos).
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |_, _| 100,
        |_, cy| {
            let cfy = cy / 2;
            if cy % 2 == 0 {
                (40 + 24 * cfy) as u8
            } else {
                E8A_BOT0_CB[cfy]
            }
        },
        |_, cy| {
            let cfy = cy / 2;
            if cy % 2 == 0 {
                (216 - 24 * cfy) as u8
            } else {
                E8A_BOT0_CR[cfy]
            }
        },
    );
    // Par 1: Top(1) predice de Bot(0) (-2 octavos); Bot(1) copia Bot(0) (0 desplazamiento).
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |_, _| 100,
        |_, cy| {
            let cfy = cy / 2;
            if cy % 2 == 0 {
                E8A_TOP1_CB[cfy]
            } else {
                E8A_BOT0_CB[cfy]
            }
        },
        |_, cy| {
            let cfy = cy / 2;
            if cy % 2 == 0 {
                E8A_TOP1_CR[cfy]
            } else {
                E8A_BOT0_CR[cfy]
            }
        },
    );
}

fn comprobar_e8b(entropia: Entropia) {
    let flujo = flujos::flujo_e8b_paff_croma_paridad_422(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 2);
    let dims = (LADO_MB, 2 * LADO_MB);
    // En 4:2:2 (ChromaArrayType = 2), cláusula 8.4.1.4 fija desplazamiento 0:
    // tanto Par 0 como Par 1 conservan exactamente la rampa original en ambos campos.
    for frame in &frames {
        exigir_muestras(
            frame,
            ChromaFormat::Yuv422,
            dims,
            |_, _| 100,
            |_, cy| (40 + 12 * (cy / 2)) as u8,
            |_, cy| (220 - 12 * (cy / 2)) as u8,
        );
    }
}

#[test]
fn e8a_paff_croma_paridad_420_cavlc() {
    comprobar_e8a(Entropia::Cavlc);
}

#[test]
fn e8a_paff_croma_paridad_420_cabac() {
    comprobar_e8a(Entropia::Cabac);
}

#[test]
fn e8b_paff_croma_paridad_422_cavlc() {
    comprobar_e8b(Entropia::Cavlc);
}

#[test]
fn e8b_paff_croma_paridad_422_cabac() {
    comprobar_e8b(Entropia::Cabac);
}

// ============================================================================
// E9a y E9b — Directo temporal (Frm_To_Fld) y espacial (colZeroFlag sin escalar)
// ============================================================================

fn comprobar_e9a(entropia: Entropia) {
    let flujo = flujos::flujo_e9a_paff_directo_temporal(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 3);
    let dims = (LADO_MB, 2 * LADO_MB);
    // Orden de visualización: F0 (POC 0), Par B (POC 2/3), F1 (POC 4).
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |_, y| (20 + 6 * y) as u8,
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |_, y| {
            if y % 2 == 0 {
                E9A_B_TOP_Y[y / 2]
            } else {
                E9A_B_BOT_Y[y / 2]
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[2],
        ChromaFormat::Yuv420,
        dims,
        |_, y| E9A_F1_Y[y],
        |_, _| 128,
        |_, _| 128,
    );
}

fn comprobar_e9b(entropia: Entropia) {
    let flujo = flujos::flujo_e9b_paff_directo_espacial_colzero(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 3);
    let dims = (2 * LADO_MB, 2 * LADO_MB);
    // Orden de visualización: F0 (POC 0), Par B espacial (POC 2/2), F1 (POC 4).
    // En Par B, tanto MB 0 (B_L0_16x16) como MB 1 (B_Direct_16x16 con colZeroFlag = 0) usan
    // mvL0 = (0, 8): las columnas 0..32 comparten exactamente E9B_B_TOP_Y / E9B_B_BOT_Y.
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |_, y| (20 + 6 * y) as u8,
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |_, y| {
            if y % 2 == 0 {
                E9B_B_TOP_Y[y / 2]
            } else {
                E9B_B_BOT_Y[y / 2]
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
    exigir_muestras(
        &frames[2],
        ChromaFormat::Yuv420,
        dims,
        |_, y| E9B_F1_Y[y],
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e9a_paff_directo_temporal_cavlc() {
    comprobar_e9a(Entropia::Cavlc);
}

#[test]
fn e9a_paff_directo_temporal_cabac() {
    comprobar_e9a(Entropia::Cabac);
}

#[test]
fn e9b_paff_directo_espacial_colzero_cavlc() {
    comprobar_e9b(Entropia::Cavlc);
}

#[test]
fn e9b_paff_directo_espacial_colzero_cabac() {
    comprobar_e9b(Entropia::Cabac);
}

// ============================================================================
// E10 — Ponderada explícita (P) e implícita con POC de campo (B, brecha UIT)
// ============================================================================

fn comprobar_e10(entropia: Entropia) {
    let flujo = flujos::flujo_e10_paff_ponderada(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 3);
    let dims = (LADO_MB, 2 * LADO_MB);
    // Orden de visualización: Par 0 (POC 0/1), Par 2 B implícita (POC 2/5), Par 1 P (POC 6/7).
    exigir_par_uniforme_420(&frames[0], dims, (60, 80, 160), (60, 80, 160));
    exigir_par_uniforme_420(&frames[1], dims, (67, 88, 153), (113, 80, 160));
    exigir_par_uniforme_420(&frames[2], dims, (80, 104, 140), (140, 80, 160));
}

#[test]
fn e10_paff_ponderada_cavlc() {
    comprobar_e10(Entropia::Cavlc);
}

#[test]
fn e10_paff_ponderada_cabac() {
    comprobar_e10(Entropia::Cabac);
}

// ============================================================================
// E11 — Desbloqueo PAFF: bS = 3 horizontal intra, mvlimit = 2 y bS = 2 coefs
// ============================================================================

fn comprobar_e11a(entropia: Entropia) {
    let flujo = flujos::flujo_e11a_paff_desbloqueo_intra_bs3(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 1);
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        (2 * LADO_MB, 4 * LADO_MB),
        |x, y| {
            if y % 2 == 0 {
                E11A_LUMA_TOP[y / 2][x]
            } else {
                128
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
}

fn comprobar_e11b(entropia: Entropia) {
    let flujo = flujos::flujo_e11b_paff_desbloqueo_p_mvlimit2_bs2(entropia);
    let frames = decodificar_8_y_comprobar_equivalencia_16(&flujo);
    assert_eq!(frames.len(), 2);
    let dims = (2 * LADO_MB, 4 * LADO_MB);
    // Par 0: referencia IDR escalón sin filtro.
    exigir_muestras(
        &frames[0],
        ChromaFormat::Yuv420,
        dims,
        |x, y| {
            if y % 2 == 1 {
                128
            } else if y / 2 < LADO_MB && x < LADO_MB {
                110
            } else {
                140
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
    // Par 1: campo superior P desbloqueado (x=16 bS=0; y=16 col 0..15 bS=1 por mvlimit=2;
    // y=16 col 16..19 bS=2 por coef no nulo en blk0 de MB(1,1)).
    exigir_muestras(
        &frames[1],
        ChromaFormat::Yuv420,
        dims,
        |x, y| {
            if y % 2 == 0 {
                E11B_LUMA_TOP[y / 2][x]
            } else {
                128
            }
        },
        |_, _| 128,
        |_, _| 128,
    );
}

#[test]
fn e11a_paff_desbloqueo_intra_bs3_cavlc() {
    comprobar_e11a(Entropia::Cavlc);
}

#[test]
fn e11a_paff_desbloqueo_intra_bs3_cabac() {
    comprobar_e11a(Entropia::Cabac);
}

#[test]
fn e11b_paff_desbloqueo_p_mvlimit2_bs2_cavlc() {
    comprobar_e11b(Entropia::Cavlc);
}

#[test]
fn e11b_paff_desbloqueo_p_mvlimit2_bs2_cabac() {
    comprobar_e11b(Entropia::Cabac);
}

// ============================================================================
// R1 y R2 — Barreras negativas (PAFF y MBAFF) con variantes DecodeError
// ============================================================================

fn comprobar_r1(entropia: Entropia) {
    let flujo = flujos::flujo_r1_fmo0_sin_direct_8x8(entropia);
    for (etiqueta, res) in [
        ("Bits8", Decoder::new().decode_stream(&flujo)),
        (
            "Bits16",
            Decoder::con_muestras_de_16_bits().decode_stream(&flujo),
        ),
    ] {
        assert_eq!(
            res,
            Err(DecodeError::Unsupported(
                "direct_8x8_inference_flag 0 with frame_mbs_only_flag 0",
            )),
            "R1 ({etiqueta}): frame_mbs_only_flag=0 && direct_8x8_inference_flag=0 debe \
             rechazarse con el motivo exacto de SPS (cláusula 7.4.2.1.1)"
        );
    }
}

fn comprobar_r2(entropia: Entropia) {
    let flujo = flujos::flujo_r2_paff_ref_idx_fuera_de_rango(entropia);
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
            "R2 ({etiqueta}): ref_idx fuera de rango en campo PAFF (cláusula 7.4.5.1) debe devolver \
             DecodeError::Truncated"
        );
    }
}

#[test]
fn r1_fmo0_sin_direct_8x8_cavlc() {
    comprobar_r1(Entropia::Cavlc);
}

#[test]
fn r1_fmo0_sin_direct_8x8_cabac() {
    comprobar_r1(Entropia::Cabac);
}

#[test]
fn r2_paff_ref_idx_fuera_de_rango_cavlc() {
    comprobar_r2(Entropia::Cavlc);
}

#[test]
fn r2_paff_ref_idx_fuera_de_rango_cabac() {
    comprobar_r2(Entropia::Cabac);
}
