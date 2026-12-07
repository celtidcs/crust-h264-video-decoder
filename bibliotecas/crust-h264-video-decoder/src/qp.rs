//! Parámetros de cuantización de luma y croma con cualquier profundidad (UIT-T H.264 08/2024,
//! cláusulas 7.4.2.1.1, 7.4.3, 7.4.5 y cláusula 8.5.8).
//!
//! El decodificador guarda `QP′Y` = `QPY` + `QpBdOffsetY`, que va de 0 a 51 + `QpBdOffsetY` y cabe
//! en `u8`. Con 8 bits `QpBdOffsetY` es 0 y `QP′Y` = `QPY`, así que esa ruta no cambia. La
//! decuantización usa `QP′Y` y `QP′C`; el filtro de desbloqueo y la iniciación de CABAC, `QPY`.

use crate::constantes::{QP_MAX, QP_MIN, QP_RANGO};
use crust_h264_common::muestra::BITS_MINIMOS;
use crust_h264_common::predict::qp_croma_de_qpi;

/// Paso de `QpBdOffset` por bit de profundidad (ecuaciones 7-4 y 7-6: 6 × `bit_depth_*_minus8`).
const QP_BD_OFFSET_POR_BIT: u8 = 6;

/// `QpBdOffsetY` y `QpBdOffsetC` de la secuencia activa (ecuaciones 7-4 y 7-6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct QpBdOffset {
    /// `QpBdOffsetY`.
    pub(crate) luma: u8,
    /// `QpBdOffsetC`.
    pub(crate) croma: u8,
}

impl QpBdOffset {
    /// Los desplazamientos de unas profundidades de luma y croma (de 8 a 14 bits).
    pub(crate) fn de_profundidades(bits_luma: u8, bits_croma: u8) -> Self {
        let offset = |bits: u8| QP_BD_OFFSET_POR_BIT * bits.saturating_sub(BITS_MINIMOS);
        Self {
            luma: offset(bits_luma),
            croma: offset(bits_croma),
        }
    }

    /// `QP′Y` de un `QPY`: `QPY` + `QpBdOffsetY`.
    fn prima_luma(self, qpy: i32) -> u8 {
        // qpy está en [-QpBdOffsetY, 51] en todo uso: la suma cabe en u8 (0 a 87).
        u8::try_from(qpy + i32::from(self.luma)).unwrap_or(u8::MAX)
    }

    /// `QPY` de un `QP′Y`.
    pub(crate) fn qpy(self, qp_prima: u8) -> i32 {
        i32::from(qp_prima) - i32::from(self.luma)
    }
}

/// `QP′Y` del principio de un corte: `SliceQPY` = 26 + `pic_init_qp_minus26` + `slice_qp_delta`
/// (ecuación 7-30), en `[-QpBdOffsetY, 51]` (cláusula 7.4.3). Un valor fuera se lleva al extremo, como hacía
/// el decodificador con 8 bits.
pub(crate) fn qp_prima_de_corte(pic_init_qp: i32, slice_qp_delta: i32, bd: QpBdOffset) -> u8 {
    let slice_qpy = (pic_init_qp + slice_qp_delta).clamp(-i32::from(bd.luma), i32::from(QP_MAX));
    bd.prima_luma(slice_qpy)
}

/// `SliceQPY` que usa la iniciación de los contextos de CABAC: `Clip3(0, 51, SliceQPY)`
/// (cláusula 9.3.1.1, ecuación 9-5).
pub(crate) fn slice_qpy_de_cabac(qp_prima_corte: u8, bd: QpBdOffset) -> i32 {
    bd.qpy(qp_prima_corte).clamp(QP_MIN, i32::from(QP_MAX))
}

/// `QP′Y` del macrobloque tras su `mb_qp_delta` (ecuación 7-37):
/// `QPY` = ((`QPY,PRED` + `mb_qp_delta` + 52 + 2 × `QpBdOffsetY`) % (52 + `QpBdOffsetY`)) −
/// `QpBdOffsetY`. En `QP′Y` queda (`QP′Y,PRED` + `mb_qp_delta` + 52 + `QpBdOffsetY`) % (52 +
/// `QpBdOffsetY`).
pub(crate) fn qp_prima_tras_delta(qp_prima_pred: u8, mb_qp_delta: i32, bd: QpBdOffset) -> u8 {
    let rango = QP_RANGO + i32::from(bd.luma);
    let siguiente = (i32::from(qp_prima_pred) + mb_qp_delta).rem_euclid(rango);
    // rem_euclid deja el valor en [0, rango) con rango <= 88: cabe en u8.
    u8::try_from(siguiente).unwrap_or(u8::MAX)
}

/// `QPC` de una componente de croma para un `QPY` (cláusula 8.5.8): `qPI` = `Clip3(-QpBdOffsetC, 51, QPY +
/// qPOffset)` y la tabla 8-15. Lo usa el filtro de desbloqueo (cláusula 8.7.2.2), que trabaja con `QPC` y no
/// con `QP′C`.
pub(crate) fn qpc_de_qpy(qpy: i32, desplazamiento: i32, bd: QpBdOffset) -> i32 {
    let qpi = (qpy + desplazamiento).clamp(-i32::from(bd.croma), i32::from(QP_MAX));
    qp_croma_de_qpi(qpi)
}

/// `QP′C` de una componente de croma para un `QP′Y` (cláusula 8.5.8): `QPC` + `QpBdOffsetC`.
pub(crate) fn qp_prima_croma(qp_prima_y: u8, desplazamiento: i32, bd: QpBdOffset) -> u8 {
    let qpc = qpc_de_qpy(bd.qpy(qp_prima_y), desplazamiento, bd);
    // qpc está en [-QpBdOffsetC, 39]: la suma va de 0 a 75 y cabe en u8.
    u8::try_from(qpc + i32::from(bd.croma)).unwrap_or(u8::MAX)
}

/// `QP′Y` que se guarda para el filtro de un macrobloque `I_PCM`: su `qPp` es 0 (cláusula 8.7.2.2), así que
/// `QPY` = 0 y `QP′Y` = `QpBdOffsetY`.
pub(crate) fn qp_prima_de_i_pcm(bd: QpBdOffset) -> u8 {
    bd.prima_luma(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 10 bits en luma y croma: `QpBdOffsetY` = `QpBdOffsetC` = 12.
    const BD_10: QpBdOffset = QpBdOffset {
        luma: 12,
        croma: 12,
    };
    /// 14 bits: `QpBdOffset` = 36.
    const BD_14: QpBdOffset = QpBdOffset {
        luma: 36,
        croma: 36,
    };

    #[test]
    fn los_desplazamientos_salen_de_las_profundidades() {
        assert_eq!(QpBdOffset::de_profundidades(8, 8), QpBdOffset::default());
        assert_eq!(
            QpBdOffset::de_profundidades(9, 10),
            QpBdOffset { luma: 6, croma: 12 }
        );
        assert_eq!(QpBdOffset::de_profundidades(14, 14), BD_14);
    }

    #[test]
    fn con_8_bits_todo_es_como_antes() {
        let bd = QpBdOffset::default();
        for qp in 0..=51u8 {
            assert_eq!(qp_prima_de_corte(i32::from(qp), 0, bd), qp);
            assert_eq!(slice_qpy_de_cabac(qp, bd), i32::from(qp));
            for delta in -26..=25 {
                let esperado = (i32::from(qp) + delta + 52).rem_euclid(52) as u8;
                assert_eq!(qp_prima_tras_delta(qp, delta, bd), esperado);
            }
            for off in -12..=12 {
                let qpi = (i32::from(qp) + off).clamp(0, 51) as u8;
                let esperado = crust_h264_common::predict::chroma_qp(qpi);
                assert_eq!(qp_prima_croma(qp, off, bd), esperado);
            }
        }
        assert_eq!(qp_prima_de_corte(26, 40, bd), 51);
        assert_eq!(qp_prima_de_corte(26, -40, bd), 0);
        assert_eq!(qp_prima_de_i_pcm(bd), 0);
    }

    #[test]
    fn slice_qpy_negativo_con_10_bits() {
        // SliceQPY = 26 - 34 = -8: QP′Y = 4; CABAC se inicia con Clip3(0, 51, -8) = 0.
        let q = qp_prima_de_corte(26, -34, BD_10);
        assert_eq!(q, 4);
        assert_eq!(BD_10.qpy(q), -8);
        assert_eq!(slice_qpy_de_cabac(q, BD_10), 0);
        // El mínimo es -QpBdOffsetY: QP′Y = 0.
        assert_eq!(qp_prima_de_corte(26, -60, BD_10), 0);
        assert_eq!(qp_prima_de_corte(26, 25, BD_10), 51 + 12);
    }

    #[test]
    fn la_vuelta_de_7_37_con_10_bits() {
        // QPY,PRED = 50, mb_qp_delta = +5: ((50 + 5 + 52 + 24) % 64) - 12 = 131 % 64 - 12 = -9.
        let pred = BD_10.prima_luma(50);
        let q = qp_prima_tras_delta(pred, 5, BD_10);
        assert_eq!(BD_10.qpy(q), -9);
        // QPY,PRED = -10, mb_qp_delta = -5: ((-10 - 5 + 52 + 24) % 64) - 12 = 61 - 12 = 49.
        let pred = BD_10.prima_luma(-10);
        assert_eq!(BD_10.qpy(qp_prima_tras_delta(pred, -5, BD_10)), 49);
    }

    #[test]
    fn la_vuelta_coincide_con_la_ecuacion_en_todo_el_rango() {
        for bd in [QpBdOffset::default(), BD_10, BD_14] {
            let off = i32::from(bd.luma);
            for qpy in -off..=51 {
                let lim = 26 + off / 2;
                for delta in -lim..lim {
                    let ecuacion = (qpy + delta + 52 + 2 * off).rem_euclid(52 + off) - off;
                    let q = qp_prima_tras_delta(bd.prima_luma(qpy), delta, bd);
                    assert_eq!(bd.qpy(q), ecuacion, "QPY {qpy}, delta {delta}, bd {off}");
                }
            }
        }
    }

    #[test]
    fn croma_con_qpi_negativo_y_qp_prima_alto() {
        // 10 bits: QPY = -12, desplazamiento -12: qPI = Clip3(-12, 51, -24) = -12; QPC = -12;
        // QP′C = 0.
        assert_eq!(qpc_de_qpy(-12, -12, BD_10), -12);
        assert_eq!(qp_prima_croma(0, -12, BD_10), 0);
        // 14 bits: QPY = 51, desplazamiento 12: qPI = 51, QPC = 39, QP′C = 75.
        assert_eq!(qp_prima_croma(BD_14.prima_luma(51), 12, BD_14), 75);
        // 14 bits: QPY = 20, desplazamiento 0: qPI = 20 < 30, QPC = 20, QP′C = 56 (> 51).
        assert_eq!(qp_prima_croma(BD_14.prima_luma(20), 0, BD_14), 56);
    }

    #[test]
    fn croma_con_profundidades_distintas() {
        // Luma 9 (QpBdOffsetY 6), croma 10 (QpBdOffsetC 12): QPY = -6, desplazamiento 0:
        // qPI = Clip3(-12, 51, -6) = -6, QPC = -6, QP′C = 6.
        let bd = QpBdOffset::de_profundidades(9, 10);
        assert_eq!(qp_prima_croma(0, 0, bd), 6);
        // Luma 10, croma 9: QPY = -12, qPI = Clip3(-6, 51, -12) = -6, QP′C = 0.
        let bd = QpBdOffset::de_profundidades(10, 9);
        assert_eq!(qp_prima_croma(0, 0, bd), 0);
    }

    #[test]
    fn i_pcm_se_filtra_con_qpy_cero() {
        assert_eq!(qp_prima_de_i_pcm(BD_10), 12);
        assert_eq!(BD_10.qpy(qp_prima_de_i_pcm(BD_10)), 0);
    }
}
