//! Cuantización inversa y escalado de coeficientes (UIT-T H.264 cláusula 8.5).
//!
//! Este módulo implementa el cálculo de parámetros de cuantización de luma y croma,
//! el ajuste de QP por macrobloque (`step_qp`), la asignación de tablas de cuantización
//! inversa planas y ponderadas por matrices de escalado (High Profile), y la
//! transformación inversa y descuantización de bloques 8×8 y componentes DC.

use crust_h264_common::transform::{
    inverse_quant_8x8_dq, inverse_quant_chroma_dc, inverse_quant_chroma_dc_422,
    inverse_quant_chroma_dc_weighted, Dequant8Qp, DequantQp, DQ8_FLAT, DQ_FLAT, PESO_LISTA_PLANA,
};

use crate::constantes::{BLOQUES_CROMA_MAX, BLOQUE_8X8_COEFS, QP_PRIMA_MAX};
use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::qp::{qp_prima_croma, qp_prima_tras_delta};

impl<M: crate::muestra_dec::MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Per-(qp, list) dequant constants for the fused scan-order kernel: the flat
    /// table at zero cost, or the scaling-list build once per macroblock.
    #[inline]
    pub(crate) fn dq_const(&self, qp: u8, list: usize) -> DequantQp {
        match &self.scaling {
            Some(s) => DequantQp::weighted(qp, &s[list]),
            None => DQ_FLAT[(qp as usize).min(QP_PRIMA_MAX as usize)],
        }
    }

    /// Single-coefficient twin of `dequant` for position 0 (DC-only fast path).
    pub(crate) fn dequant_dc4(&self, level: i32, qp: u8, list: usize) -> i32 {
        crust_h264_common::transform::dequantize_dc4(
            level,
            qp,
            self.scaling.as_ref().map(|s| s[list][0]),
        )
    }

    /// Escala y transforma el DC de croma de un componente (cláusula 8.5.11) con el peso DC de la lista
    /// de escalado `list`: `levels` es `ChromaDCLevel` en orden de lectura y el resultado, `dcC`
    /// por `chroma4x4BlkIdx`. En 4:2:0 se usan las 4 primeras posiciones (2×2, ec. 8-326); en
    /// 4:2:2 las 8 (2×4, ecs. 8-325 a 8-329, con `qPDC = QP′C + 3`).
    pub(crate) fn dequant_chroma_dc(
        &self,
        levels: &[i32; BLOQUES_CROMA_MAX],
        qp: u8,
        list: usize,
    ) -> [i32; BLOQUES_CROMA_MAX] {
        if self.bypass_activo() {
            // `dcC = c` (ec. 8-323): sin transformada ni escalado.
            return crate::bypass::dc_croma(levels, self.bloques_croma());
        }
        let w00 = self.scaling.as_ref().map(|s| s[list][0]);
        if self.bloques_croma() == BLOQUES_CROMA_MAX {
            return inverse_quant_chroma_dc_422(levels, qp, w00.unwrap_or(PESO_LISTA_PLANA));
        }
        let mut out = [0i32; BLOQUES_CROMA_MAX];
        if let Some(l4) = levels.first_chunk::<4>() {
            let dc = match w00 {
                Some(w) => inverse_quant_chroma_dc_weighted(l4, qp, w),
                None => inverse_quant_chroma_dc(l4, qp),
            };
            out[..4].copy_from_slice(&dc);
        }
        out
    }

    /// Avanza QP′Y con `mb_qp_delta` (cláusula 7.4.5, ecuación 7-37, ver [`crate::qp`]). Con
    /// `qpprime_y_zero_transform_bypass_flag` y QP′Y igual a 0, el macroblock es sin pérdidas
    /// ([`crate::bypass`]).
    pub(crate) fn step_qp(&mut self, delta: i32) -> Result<(), MbError> {
        self.cur_qp = qp_prima_tras_delta(self.cur_qp, delta, self.qp_bd);
        Ok(())
    }

    /// `dcY` de `Intra_16x16` por posición de bloque (trama 4×4) desde `Intra16x16DCLevel` en
    /// barrido: transformada de Hadamard y escalado (cláusula 8.5.10), o `dcY = c` sin pérdidas.
    pub(crate) fn dc_luma_i16(&self, dc_scan: &[i32; 16], qp: u8) -> [i32; 16] {
        if self.bypass_activo() {
            return crate::bypass::residuo_4x4(dc_scan);
        }
        crust_h264_common::transform::inverse_quant_luma_dc_scan(
            dc_scan,
            qp,
            self.scaling.as_ref().map(|s| s[0][0]),
        )
    }

    /// QP′C de Cb para un QP′Y (UIT-T H.264 cláusula 8.5.8, con `chroma_qp_index_offset`).
    pub(crate) fn chroma_qp_for(&self, qp_y: u8) -> u8 {
        qp_prima_croma(qp_y, self.chroma_qp_offset, self.qp_bd)
    }

    /// QP′C de Cb y de Cr, en ese orden, para un QP′Y (UIT-T H.264 cláusula 8.5.8: qPOffset es
    /// `chroma_qp_index_offset` para Cb y `second_chroma_qp_index_offset` para Cr).
    pub(crate) fn chroma_qps_for(&self, qp_y: u8) -> [u8; 2] {
        [
            qp_prima_croma(qp_y, self.chroma_qp_offset, self.qp_bd),
            qp_prima_croma(qp_y, self.chroma_qp_offset_cr, self.qp_bd),
        ]
    }

    /// Dequantizes + inverse-transforms an 8×8 block, applying the scaling matrix `list`
    /// (`2 · iYCbCr + mbIsInterFlag`, ecuación 8-316: 0 y 1 son los de Y) or flat weights.
    pub(crate) fn inv_quant8(
        &self,
        raster: &[i32; BLOQUE_8X8_COEFS],
        qp: u8,
        list: usize,
    ) -> [i32; BLOQUE_8X8_COEFS] {
        // Prebuilt per-(qp, list) constants: the flat table at zero cost, or one
        // 64-entry build per macroblock for scaling lists (was 64 x two lookups +
        // a multiply per coefficient on every block).
        match &self.scaling8 {
            Some(s) => inverse_quant_8x8_dq(raster, &Dequant8Qp::build(qp, &s[list])),
            None => {
                inverse_quant_8x8_dq(raster, &DQ8_FLAT[(qp as usize).min(QP_PRIMA_MAX as usize)])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crust_h264_common::predict::chroma_qp;

    #[test]
    fn chroma_qp_index_offset_aplica_y_limita() {
        let mut fd = FrameDecoder::new(1, 1, 26, 0, alloc::vec::Vec::new(), 0, false, false, false);
        assert_eq!(fd.chroma_qp_for(30), 29);

        fd.chroma_qp_offset = 2;
        assert_eq!(fd.chroma_qp_for(30), 31);

        fd.chroma_qp_offset = -12;
        assert_eq!(fd.chroma_qp_for(5), chroma_qp(0));

        fd.chroma_qp_offset = 99;
        assert_eq!(fd.chroma_qp_for(40), chroma_qp(51));
    }

    #[test]
    fn step_qp_acumula_modulo_52() {
        let mut fd = FrameDecoder::new(1, 1, 26, 0, alloc::vec::Vec::new(), 0, false, false, false);
        fd.step_qp(4).unwrap();
        assert_eq!(fd.cur_qp, 30);
        fd.step_qp(-10).unwrap();
        assert_eq!(fd.cur_qp, 20);
        // Desbordamiento circular sobre 52
        fd.step_qp(40).unwrap();
        assert_eq!(fd.cur_qp, 8);
        // Delta negativo envolviendo hacia atras
        fd.step_qp(-20).unwrap();
        assert_eq!(fd.cur_qp, 40);
    }

    /// D3 (antes `step_qp_rechaza_transform_bypass`): QP′Y 0 con la bandera activa el bypass,
    /// que ya no se rechaza.
    #[test]
    fn qp_prima_cero_activa_el_bypass() {
        let mut fd = FrameDecoder::new(1, 1, 0, 0, alloc::vec::Vec::new(), 0, false, false, false);
        fd.transform_bypass = true;
        fd.step_qp(0).unwrap();
        assert!(fd.bypass_activo());
        fd.transform_bypass = false;
        assert!(!fd.bypass_activo(), "sin la bandera del SPS no hay bypass");
    }

    /// Alta profundidad (d): las tablas planas cubren `QP′` hasta 87 (14 bits). Sin matrices de escalado
    /// (`Flat_4x4_16` y `Flat_8x8_16`, cláusula 7.4.2.1.1, tabla 7-2), la decuantización tiene que dar lo
    /// mismo que con unas matrices explícitas de pesos 16 en todo `QP′` de 0 a `QP_PRIMA_MAX`.
    #[test]
    fn las_tablas_planas_llegan_hasta_qp_prima_87() {
        const PESO_PLANO: i32 = 16;
        let plano =
            FrameDecoder::<u8>::new(1, 1, 26, 0, alloc::vec::Vec::new(), 0, false, false, false);
        let mut explicito =
            FrameDecoder::<u8>::new(1, 1, 26, 0, alloc::vec::Vec::new(), 0, false, false, false);
        explicito.set_scaling(
            [[PESO_PLANO; 16]; 6],
            [[PESO_PLANO; 64]; crate::params::NUM_LISTAS_8X8],
        );
        let raster: [i32; BLOQUE_8X8_COEFS] = core::array::from_fn(|i| i as i32 - 32);
        for qp in 0..=QP_PRIMA_MAX {
            for list in 0..6 {
                assert_eq!(
                    plano.dq_const(qp, list),
                    explicito.dq_const(qp, list),
                    "4x4 QP′ {qp}"
                );
            }
            for list in 0..2 {
                assert_eq!(
                    plano.inv_quant8(&raster, qp, list),
                    explicito.inv_quant8(&raster, qp, list),
                    "8x8 QP′ {qp}"
                );
            }
        }
    }

    /// Alta profundidad, añadido 1: la puerta del bypass mira QP′Y, no QPY. Con 10 bits
    /// (QpBdOffsetY 12), QPY = 0 es QP′Y = 12 y se decodifica; QPY = -12 es QP′Y = 0 y se rechaza.
    #[test]
    fn la_puerta_del_bypass_mira_qp_prima() {
        let mut fd = FrameDecoder::new(1, 1, 0, 0, alloc::vec::Vec::new(), 0, false, false, false);
        fd.transform_bypass = true;
        fd.qp_bd = crate::qp::QpBdOffset::de_profundidades(10, 10);
        fd.cur_qp = 12;
        fd.step_qp(0).unwrap();
        assert!(!fd.bypass_activo(), "QPY 0 con 10 bits no es sin pérdida");
        fd.step_qp(-12).unwrap();
        assert!(fd.bypass_activo(), "QP′Y 0 sí");
    }

    #[test]
    fn dq_const_y_inv_quant8_planos() {
        let fd = FrameDecoder::new(1, 1, 26, 0, alloc::vec::Vec::new(), 0, false, false, false);
        let _dq = fd.dq_const(26, 0);
        let raster = [0i32; 64];
        let res = fd.inv_quant8(&raster, 26, 0);
        assert_eq!(res, [0i32; 64]);
    }
}

/// Barrera (a): QPc de Cb y Cr por separado (cláusula 8.5.8).
#[cfg(test)]
#[path = "mb_dequant_qp_croma_tests.rs"]
mod qp_croma_tests;
