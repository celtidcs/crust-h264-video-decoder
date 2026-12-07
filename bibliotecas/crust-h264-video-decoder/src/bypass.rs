//! Macrobloques sin pérdidas: se omiten la transformada y el escalado (`TransformBypassModeFlag`,
//! UIT-T H.264 08/2024, cláusula 7.4.5 y cláusula 8.5.10 a cláusula 8.5.15).
//!
//! Con `qpprime_y_zero_transform_bypass_flag` y QP′Y igual a 0, el residuo de cada bloque es su
//! matriz de niveles tal cual, en orden de trama (`r = c`, ecs. 8-334 y 8-339), y los DC de
//! `Intra_16x16` y de la croma son también los niveles (`dcY = c`, `dcC = c`, ec. 8-323). En
//! los macrobloques intra con predicción vertical u horizontal, el residuo se acumula en la
//! dirección de la predicción (DPCM, cláusula 8.5.15): por bloque en `Intra_4x4` e `Intra_8x8`, sobre los 16×16 en
//! `Intra_16x16` y sobre el bloque de croma del macrobloque con `intra_chroma_pred_mode` 1 o 2.
//! La muestra reconstruida es `Clip1(pred + r)` (ecs. 8-299, 8-302 y 8-308).

use crust_h264_common::cavlc::{un_scan_4x4_ac_into, un_scan_4x4_dcac};
use crust_h264_common::muestra::Muestra;

use crate::constantes::BLOQUES_CROMA_MAX;
use crate::mb16::FrameDecoder;

/// Coeficientes AC de un bloque 4×4 en barrido (posiciones 1 a 15).
const COEFS_AC_4X4: usize = 15;
/// `intra_chroma_pred_mode` horizontal (tabla 7-16).
const MODO_CROMA_HORIZONTAL: u8 = 1;
/// `intra_chroma_pred_mode` vertical (tabla 7-16).
const MODO_CROMA_VERTICAL: u8 = 2;
/// `Intra4x4PredMode`, `Intra8x8PredMode` e `Intra16x16PredMode` vertical (tablas 8-2, 8-3 y 8-4).
const MODO_LUMA_VERTICAL: u8 = 0;
/// `Intra4x4PredMode`, `Intra8x8PredMode` e `Intra16x16PredMode` horizontal.
const MODO_LUMA_HORIZONTAL: u8 = 1;
/// `chroma4x4BlkIdx` → posición en `ChromaDCLevel` del DC de croma 4:2:2 (ec. 8-305 y figura 8-7:
/// `c` tiene dos columnas y cuatro filas, y el bloque `2·i + j` toma `c[i][j]`).
const DC_422_POR_BLOQUE: [usize; BLOQUES_CROMA_MAX] = [0, 2, 1, 5, 3, 6, 4, 7];
/// Bloques de croma de 4:2:0 (`MbWidthC / 4 · MbHeightC / 4`).
const BLOQUES_CROMA_420: usize = 4;

/// Dirección del DPCM (cláusula 8.5.15): `horPredFlag` 0 acumula por columnas y 1 por filas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dpcm {
    /// `horPredFlag` 0: `r[i][j] = Σ_{k ≤ i} f[k][j]` (ec. 8-412).
    Vertical,
    /// `horPredFlag` 1: `r[i][j] = Σ_{k ≤ j} f[i][k]` (ec. 8-413).
    Horizontal,
}

/// DPCM de un modo intra de luma (y de Cb y Cr con `ChromaArrayType` 3): vertical con el modo 0 y
/// horizontal con el 1; ninguno con los demás.
pub(crate) fn dpcm_de_modo_luma(modo: u8) -> Option<Dpcm> {
    match modo {
        MODO_LUMA_VERTICAL => Some(Dpcm::Vertical),
        MODO_LUMA_HORIZONTAL => Some(Dpcm::Horizontal),
        _ => None,
    }
}

/// DPCM de un `intra_chroma_pred_mode`: `horPredFlag = 2 − intra_chroma_pred_mode` con los modos 1
/// (horizontal) y 2 (vertical); ninguno con DC y plano.
pub(crate) fn dpcm_de_modo_croma(modo: u8) -> Option<Dpcm> {
    match modo {
        MODO_CROMA_HORIZONTAL => Some(Dpcm::Horizontal),
        MODO_CROMA_VERTICAL => Some(Dpcm::Vertical),
        _ => None,
    }
}

/// Acumula el residuo `r` de `ancho × alto` (en orden de trama) en la dirección `dir` (cláusula 8.5.15).
pub(crate) fn aplicar_dpcm(r: &mut [i32], ancho: usize, alto: usize, dir: Dpcm) {
    match dir {
        Dpcm::Vertical => {
            for i in 1..alto {
                for j in 0..ancho {
                    r[i * ancho + j] += r[(i - 1) * ancho + j];
                }
            }
        }
        Dpcm::Horizontal => {
            for i in 0..alto {
                for j in 1..ancho {
                    r[i * ancho + j] += r[i * ancho + j - 1];
                }
            }
        }
    }
}

/// Residuo de un bloque 4×4 con los 16 coeficientes en barrido: `r = c` en orden de trama.
pub(crate) fn residuo_4x4(barrido: &[i32; 16]) -> [i32; 16] {
    un_scan_4x4_dcac(barrido)
}

/// Residuo de un bloque 4×4 con DC aparte (`Intra_16x16` y croma): los 15 AC en barrido y `dc`.
pub(crate) fn residuo_4x4_con_dc(ac: Option<&[i32; 16]>, dc: i32) -> [i32; 16] {
    let mut r = [0i32; 16];
    if let Some(ac) = ac {
        un_scan_4x4_ac_into(&ac[..COEFS_AC_4X4], &mut r);
    }
    r[0] = dc;
    r
}

/// `dcC = c` (ec. 8-323) por `chroma4x4BlkIdx`, de los niveles `ChromaDCLevel` en orden de lectura:
/// 4 en 4:2:0 (ec. 8-304, `c` de 2×2 en trama) y 8 en 4:2:2 (ec. 8-305).
pub(crate) fn dc_croma(
    niveles: &[i32; BLOQUES_CROMA_MAX],
    bloques: usize,
) -> [i32; BLOQUES_CROMA_MAX] {
    let mut dc = [0i32; BLOQUES_CROMA_MAX];
    if bloques == BLOQUES_CROMA_MAX {
        for (d, &k) in dc.iter_mut().zip(DC_422_POR_BLOQUE.iter()) {
            *d = niveles[k];
        }
    } else {
        dc[..BLOQUES_CROMA_420].copy_from_slice(&niveles[..BLOQUES_CROMA_420]);
    }
    dc
}

/// Escribe `Clip1(pred + r)` (ecs. 8-299, 8-302 y 8-308) en un bloque de `ancho × alto` de `rec`.
/// `pred` empieza en `p_off` con paso `p_paso`; `r` va en trama con paso `ancho`; `rec` empieza en
/// `r_off` con paso `r_paso`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sumar_residuo<M: Muestra>(
    (pred, p_off, p_paso): (&[M], usize, usize),
    (r, ancho, alto): (&[i32], usize, usize),
    (rec, r_off, r_paso): (&mut [M], usize, usize),
    bits: M::Bits,
) {
    for i in 0..alto {
        for j in 0..ancho {
            let p = pred[p_off + i * p_paso + j].a_i32();
            rec[r_off + i * r_paso + j] = M::recortar(p + r[i * ancho + j], bits);
        }
    }
}

impl<M: crate::muestra_dec::MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// `TransformBypassModeFlag` del macrobloque en curso: `qpprime_y_zero_transform_bypass_flag` y
    /// QP′Y igual a 0 (cláusula 7.4.5; `cur_qp` es QP′Y). En las pasadas 4:4:4 de Cb y Cr también decide
    /// QP′Y, no el QP del plano.
    pub(crate) fn bypass_activo(&self) -> bool {
        self.transform_bypass && self.cur_qp == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpcm_vertical_acumula_por_columnas() {
        let mut r = [1, 2, 3, 4, 5, 6];
        aplicar_dpcm(&mut r, 3, 2, Dpcm::Vertical);
        assert_eq!(r, [1, 2, 3, 5, 7, 9]);
    }

    #[test]
    fn dpcm_horizontal_acumula_por_filas() {
        let mut r = [1, 2, 3, 4, 5, 6];
        aplicar_dpcm(&mut r, 3, 2, Dpcm::Horizontal);
        assert_eq!(r, [1, 3, 6, 4, 9, 15]);
    }

    #[test]
    fn modos_con_dpcm() {
        assert_eq!(dpcm_de_modo_luma(0), Some(Dpcm::Vertical));
        assert_eq!(dpcm_de_modo_luma(1), Some(Dpcm::Horizontal));
        assert_eq!(dpcm_de_modo_luma(2), None);
        assert_eq!(dpcm_de_modo_croma(1), Some(Dpcm::Horizontal));
        assert_eq!(dpcm_de_modo_croma(2), Some(Dpcm::Vertical));
        assert_eq!(dpcm_de_modo_croma(0), None);
        assert_eq!(dpcm_de_modo_croma(3), None);
    }

    #[test]
    fn dc_de_croma_sigue_la_ecuacion_8_305() {
        let niveles = [10, 11, 12, 13, 14, 15, 16, 17];
        assert_eq!(dc_croma(&niveles, 8), [10, 12, 11, 15, 13, 16, 14, 17]);
        assert_eq!(dc_croma(&niveles, 4), [10, 11, 12, 13, 0, 0, 0, 0]);
    }

    #[test]
    fn residuo_con_dc_pone_el_dc_en_la_esquina() {
        let r = residuo_4x4_con_dc(None, 7);
        assert_eq!(r[0], 7);
        assert!(r[1..].iter().all(|&v| v == 0));
        let mut ac = [0i32; 16];
        ac[0] = 5; // posición 1 del barrido en zigzag: (0, 1) en trama
        let r = residuo_4x4_con_dc(Some(&ac), 0);
        assert_eq!(r[1], 5);
    }
}
