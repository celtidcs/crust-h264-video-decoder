//! Macrobloques de los cortes SP y SI (UIT-T H.264 08/2024, cláusula 8.6).
//!
//! Los P de un corte SP y los SI reconstruyen su residuo en el dominio transformado: la
//! predicción entra en la transformada y la suma se cuantiza con `QSY`/`QSC`
//! ([`crust_h264_common::sp`]). Aquí se reúnen la predicción y los niveles de un macrobloque, se
//! llama a ese núcleo bloque a bloque y se escriben las muestras recortadas. Los macrobloques I de
//! estos cortes siguen el camino de cláusula 8.5 de siempre.

use crate::constantes::{
    indice_nnz_croma, AcCroma, DcCroma, PredCroma, ANCHO_CROMA_MB, NNZ_POR_MB,
};
use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::muestra_dec::MuestraDec;
use crate::particiones::Categoria;
use crust_h264_common::predict::{CHROMA_4X4_SCAN_XY, LUMA_4X4_SCAN_XY};
use crust_h264_common::sp::{croma_sp, luma_sp, CuantSp, ModoSp, BLOQUES_CROMA_420};
use crust_h264_common::transform::ZIG4;
use crust_h264_common::BitReader;

/// Coeficientes de un bloque 4×4.
const COEFS_4X4: usize = 16;
/// Lado de un bloque 4×4.
const LADO_BLOQUE: usize = 4;
/// Ancho de la predicción de luma de un macrobloque (`pred_y`).
const ANCHO_PRED_Y: usize = 16;
/// Ancho de la predicción de croma 4:2:0 de un macrobloque (`c_pred`).
const ANCHO_PRED_C: usize = 8;

/// Estado de un corte SP o SI (cláusula 7.4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CorteSp {
    /// `QSY` (ec. 7-33).
    pub(crate) qs: u8,
    /// Proceso de los P de un corte SP: cláusula 8.6.1 o, con `sp_for_switch_flag`, cláusula 8.6.2. Los SI
    /// siempre van por cláusula 8.6.2.
    pub(crate) modo: ModoSp,
    /// Corte SI (`slice_type` 4 o 9).
    pub(crate) es_si: bool,
}

/// Niveles de un macrobloque para cláusula 8.6, en el orden en que los deja el análisis.
#[derive(Clone, Copy)]
pub(crate) struct NivelesSp<'a> {
    /// Luma 4×4 en orden de barrido (zig-zag), por `luma4x4BlkIdx`. Un bloque con recuento 0
    /// puede traer restos de otro macrobloque: el análisis solo limpia los bloques codificados.
    pub(crate) luma_scan: &'a [[i32; COEFS_4X4]; 16],
    /// `ChromaDCLevel` de las dos componentes.
    pub(crate) cdc: &'a DcCroma,
    /// `ChromaACLevel` en orden de barrido sin el DC (el índice `k` es la posición `k + 1`).
    pub(crate) cac: &'a AcCroma,
    /// Recuentos de coeficientes de cada bloque, como en [`crate::mb_inter::residuo`].
    pub(crate) nnzs: &'a [u8; NNZ_POR_MB],
    /// `CodedBlockPatternChroma` (0, 1 o 2).
    pub(crate) cbp_chroma: u32,
}

/// Bloque 4×4 de la predicción `pred` (de `ancho` muestras por fila) en `(x, y)`, como `i32`.
fn bloque_pred<M: MuestraDec>(pred: &[M], ancho: usize, (x, y): (usize, usize)) -> [i32; 16] {
    core::array::from_fn(|k| {
        pred.get((y + k / LADO_BLOQUE) * ancho + x + k % LADO_BLOQUE)
            .map_or(0, |m| m.a_i32())
    })
}

/// Lista en orden de barrido (zig-zag) → bloque en orden de filas (cláusula 8.5.6). `desde` es la
/// posición de barrido del primer elemento de la lista: 0 en luma, 1 en el AC de croma.
fn desescanear(lista: &[i32], desde: usize) -> [i32; 16] {
    let mut b = [0i32; 16];
    for (k, &v) in lista.iter().enumerate() {
        if let Some(&pos) = ZIG4.get(k + desde) {
            b[pos] = v;
        }
    }
    b
}

/// Niveles de un macrobloque SI, ya limpios: los bloques sin codificar valen 0.
#[derive(Clone, Copy)]
pub(crate) struct NivelesSi<'a> {
    /// `LumaLevel4x4` de cada `luma4x4BlkIdx`, en orden de barrido.
    pub(crate) luma: &'a [[i32; COEFS_4X4]; 16],
    /// `ChromaDCLevel` de Cb y Cr.
    pub(crate) croma_dc: &'a DcCroma,
    /// `ChromaACLevel` de cada bloque, en orden de barrido sin el DC.
    pub(crate) croma_ac: &'a AcCroma,
}

/// Niveles a 0 de un macrobloque (`P_Skip`, cláusula 8.6).
pub(crate) struct CerosSp {
    luma_scan: [[i32; COEFS_4X4]; 16],
    cdc: DcCroma,
    cac: AcCroma,
    nnzs: [u8; NNZ_POR_MB],
}

impl CerosSp {
    /// Vista de [`NivelesSp`] sobre estos ceros.
    pub(crate) fn niveles(&self) -> NivelesSp<'_> {
        NivelesSp {
            luma_scan: &self.luma_scan,
            cdc: &self.cdc,
            cac: &self.cac,
            nnzs: &self.nnzs,
            cbp_chroma: 0,
        }
    }
}

/// Los niveles de un `P_Skip`: todos a 0.
pub(crate) fn ceros_sp() -> CerosSp {
    CerosSp {
        luma_scan: [[0; COEFS_4X4]; 16],
        cdc: Default::default(),
        cac: Default::default(),
        nnzs: [0; NNZ_POR_MB],
    }
}

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Fija el corte SP o SI que empieza (o `None`). El primer corte SI de la imagen crea la
    /// rejilla de macrobloques SI.
    pub(crate) fn fijar_sp(&mut self, sp: Option<CorteSp>) {
        if sp.is_some_and(|s| s.es_si) && self.mb_si.is_empty() {
            self.mb_si = alloc::vec![false; self.mb_w * self.mb_h];
        }
        self.sp = sp;
    }

    /// Decodifica un macrobloque SI en CAVLC (cláusula 7.3.5, tabla 7-12; cláusula 8.6.2): cada bloque 4×4 de
    /// luma se predice con Intra_4x4 sobre los bloques ya reconstruidos y se reconstruye por
    /// cláusula 8.6.2.1 con `QSY`; la croma, con su predicción intra y cláusula 8.6.2.2 con `QSC`.
    ///
    /// # Errors
    /// Los de la lectura del flujo y de la predicción intra.
    pub(crate) fn decode_si(
        &mut self,
        r: &mut BitReader,
        mb_x: usize,
        mb_y: usize,
    ) -> Result<(), MbError> {
        let qs = self
            .sp
            .filter(|s| s.es_si)
            .map(|s| s.qs)
            .ok_or(MbError::Inconsistent("SI fuera de un corte SI"))?;
        let imb = self.idx_mb(mb_x, mb_y);
        *self
            .mb_kind
            .get_mut(imb)
            .ok_or(MbError::Inconsistent("mb_kind"))? = crust_h264_common::deblock::MB_KIND_INTRA;
        self.mb_actual_si = true;
        let hecho = self.decode_si_interior(r, (mb_x, mb_y), qs);
        self.mb_actual_si = false;
        hecho
    }

    /// Reconstruye un macrobloque por cláusula 8.6 con `modo` a partir de su predicción (`pred_y`,
    /// `c_pred`) y sus niveles, y anota los recuentos de coeficientes como el camino de cláusula 8.5.
    pub(crate) fn reconstruir_sp(
        &mut self,
        (mb_x, mb_y): (usize, usize),
        (pred_y, c_pred): (&[M; 256], &PredCroma<M>),
        niv: NivelesSp<'_>,
        (modo, qs): (ModoSp, u8),
    ) {
        let q = CuantSp {
            qp: self.cur_qp,
            qs,
        };
        let (paso, bits) = (self.paso_y(mb_x, mb_y), self.bits.luma);
        for (blk, &(lbx, lby)) in LUMA_4X4_SCAN_XY.iter().enumerate() {
            let ib = self.idx_bloque(mb_x, mb_y, lby, lbx);
            if let Some(p) = self.nnz_y.get_mut(ib) {
                *p = niv.nnzs[blk];
            }
            let pred = bloque_pred(pred_y, ANCHO_PRED_Y, (lbx * LADO_BLOQUE, lby * LADO_BLOQUE));
            let niveles = if niv.nnzs[blk] == 0 {
                [0; COEFS_4X4]
            } else {
                desescanear(&niv.luma_scan[blk], 0)
            };
            let r = luma_sp(&pred, &niveles, q, modo);
            let off = self.off_y(mb_x, mb_y, lby * LADO_BLOQUE, lbx * LADO_BLOQUE);
            for (k, &v) in r.iter().enumerate() {
                if let Some(s) = self
                    .rec_y
                    .get_mut(off + (k / LADO_BLOQUE) * paso + k % LADO_BLOQUE)
                {
                    *s = M::recortar(v, bits);
                }
            }
        }
        if !self.hay_croma() {
            return;
        }
        let (qpc, qsc) = (self.chroma_qps_for(self.cur_qp), self.chroma_qps_for(qs));
        let (paso_c, bits_c) = (self.paso_c(mb_x, mb_y), self.bits.croma);
        for c in 0..2 {
            let pred: [[i32; 16]; BLOQUES_CROMA_420] = core::array::from_fn(|b| {
                let (bx, by) = CHROMA_4X4_SCAN_XY[b];
                bloque_pred(
                    &c_pred[c],
                    ANCHO_PRED_C,
                    (bx * LADO_BLOQUE, by * LADO_BLOQUE),
                )
            });
            let dc: [i32; BLOQUES_CROMA_420] = if niv.cbp_chroma != 0 {
                core::array::from_fn(|k| niv.cdc[c][k])
            } else {
                [0; BLOQUES_CROMA_420]
            };
            let ac: [[i32; 16]; BLOQUES_CROMA_420] = core::array::from_fn(|b| {
                if niv.cbp_chroma == 2 && niv.nnzs[indice_nnz_croma(c, b)] != 0 {
                    desescanear(&niv.cac[c][b], 1)
                } else {
                    [0; 16]
                }
            });
            let r = croma_sp(
                &pred,
                &dc,
                &ac,
                CuantSp {
                    qp: qpc[c],
                    qs: qsc[c],
                },
                modo,
            );
            for (b, rb) in r.iter().enumerate() {
                let (bx, by) = CHROMA_4X4_SCAN_XY[b];
                if niv.cbp_chroma == 2 {
                    let ib = self.idx_bloque_c(mb_x, mb_y, by, bx);
                    if let Some(p) = self.nnz_c[c].get_mut(ib) {
                        *p = niv.nnzs[indice_nnz_croma(c, b)];
                    }
                }
                let off = self.off_c(mb_x, mb_y, by * LADO_BLOQUE, bx * LADO_BLOQUE);
                let plano = if c == 0 {
                    &mut self.rec_u
                } else {
                    &mut self.rec_v
                };
                for (k, &v) in rb.iter().enumerate() {
                    if let Some(s) =
                        plano.get_mut(off + (k / LADO_BLOQUE) * paso_c + k % LADO_BLOQUE)
                    {
                        *s = M::recortar(v, bits_c);
                    }
                }
            }
        }
    }

    /// El cuerpo de [`Self::decode_si`], con `mb_actual_si` puesto.
    fn decode_si_interior(
        &mut self,
        r: &mut BitReader,
        (mb_x, mb_y): (usize, usize),
        qs: u8,
    ) -> Result<(), MbError> {
        let modos = self.leer_modos_i4x4_cavlc(r, mb_x, mb_y)?;
        let cab = self.leer_cabecera_intra_cavlc(r)?;
        let disponibles = self.intra_mb_disponibles(mb_x, mb_y)?;
        // Con partición de datos, el residuo de un SI va en la B (categoría 3).
        let (luma, _) = self.con_categoria(r, Categoria::Intra, cab.cbp_luma != 0, |fd, r| {
            fd.leer_residuo_i4x4_cavlc(r, (mb_x, mb_y), cab.cbp_luma)
        })?;
        let croma = self.con_categoria(r, Categoria::Intra, cab.cbp_chroma != 0, |fd, r| {
            fd.leer_croma_intra_cavlc(r, mb_x, mb_y, cab.cbp_chroma)
        })?;
        let niveles = NivelesSi {
            luma: &luma,
            croma_dc: &croma.dc,
            croma_ac: &croma.ac,
        };
        self.reconstruir_si(
            (mb_x, mb_y),
            &modos,
            cab.chroma_mode,
            niveles,
            disponibles,
            qs,
        )
    }

    /// Reconstruye un macrobloque SI (cláusula 8.6.2) con sus modos Intra_4x4 (`modos`, en orden de
    /// trama del macrobloque), su `intra_chroma_pred_mode` y sus niveles. Cada bloque 4×4 de
    /// luma se predice sobre los ya reconstruidos; `disponibles` es la disponibilidad de arriba y
    /// de la izquierda del macrobloque. Marca la luma como codificada para los vecinos.
    ///
    /// # Errors
    /// Los de la predicción intra.
    pub(crate) fn reconstruir_si(
        &mut self,
        (mb_x, mb_y): (usize, usize),
        modos: &[u8; 16],
        modo_croma: u8,
        niv: NivelesSi<'_>,
        (arriba, izquierda): (bool, bool),
        qs: u8,
    ) -> Result<(), MbError> {
        // En cláusula 8.6.2 solo cuenta QS: el QP del macrobloque no interviene.
        let q = CuantSp {
            qp: self.cur_qp,
            qs,
        };
        let bits = self.bits.luma;
        for (blk, &(lbx, lby)) in LUMA_4X4_SCAN_XY.iter().enumerate() {
            let (bx, by) = (mb_x * LADO_BLOQUE + lbx, mb_y * LADO_BLOQUE + lby);
            let disp = (lby > 0 || arriba, lbx > 0 || izquierda);
            let modo = modos[(lby % LADO_BLOQUE) * LADO_BLOQUE + lbx % LADO_BLOQUE];
            let pred = self.prediccion_i4(bx, by, modo, disp)?;
            let p = bloque_pred(&pred, LADO_BLOQUE, (0, 0));
            let res = luma_sp(&p, &desescanear(&niv.luma[blk], 0), q, ModoSp::Conmutacion);
            let (off, paso) = self.destino_y(bx * LADO_BLOQUE, by * LADO_BLOQUE);
            for (k, &v) in res.iter().enumerate() {
                if let Some(s) = self
                    .rec_y
                    .get_mut(off + (k / LADO_BLOQUE) * paso + k % LADO_BLOQUE)
                {
                    *s = M::recortar(v, bits);
                }
            }
        }
        let w4 = self.mb_w * LADO_BLOQUE;
        for fila in 0..LADO_BLOQUE {
            let a = (mb_y * LADO_BLOQUE + fila) * w4 + mb_x * LADO_BLOQUE;
            if let Some(c) = self.coded_y.get_mut(a..a + LADO_BLOQUE) {
                c.fill(true);
            }
        }
        // Croma: predicción intra de cada componente y cláusula 8.6.2.2 (ausente en monocromo 4:0:0).
        if !self.hay_croma() {
            return Ok(());
        }
        let (cx, cy) = (mb_x * ANCHO_CROMA_MB, mb_y * self.mbhc);
        let filas_mixtas = self.filas_izquierda_croma()?;
        let (qpc, qsc) = (self.chroma_qps_for(self.cur_qp), self.chroma_qps_for(qs));
        let bits_c = self.bits.croma;
        for c in 0..2 {
            let pred = self.prediccion_croma_intra(
                c,
                (cx, cy),
                modo_croma,
                (arriba, izquierda),
                filas_mixtas,
            )?;
            let p: [[i32; 16]; BLOQUES_CROMA_420] = core::array::from_fn(|b| {
                let (bx, by) = CHROMA_4X4_SCAN_XY[b];
                bloque_pred(&pred, ANCHO_PRED_C, (bx * LADO_BLOQUE, by * LADO_BLOQUE))
            });
            let dc: [i32; BLOQUES_CROMA_420] = core::array::from_fn(|k| niv.croma_dc[c][k]);
            let ac: [[i32; 16]; BLOQUES_CROMA_420] =
                core::array::from_fn(|b| desescanear(&niv.croma_ac[c][b], 1));
            let q = CuantSp {
                qp: qpc[c],
                qs: qsc[c],
            };
            let res = croma_sp(&p, &dc, &ac, q, ModoSp::Conmutacion);
            for (b, rb) in res.iter().enumerate() {
                let (bx, by) = CHROMA_4X4_SCAN_XY[b];
                let (off, paso) = self.destino_c(cx + bx * LADO_BLOQUE, cy + by * LADO_BLOQUE);
                let plano = if c == 0 {
                    &mut self.rec_u
                } else {
                    &mut self.rec_v
                };
                for (k, &v) in rb.iter().enumerate() {
                    if let Some(s) = plano.get_mut(off + (k / LADO_BLOQUE) * paso + k % LADO_BLOQUE)
                    {
                        *s = M::recortar(v, bits_c);
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn el_desescaneo_lleva_cada_nivel_a_su_posicion_de_zigzag() {
        let lista: [i32; 16] = core::array::from_fn(|k| k as i32 + 1);
        let b = desescanear(&lista, 0);
        // Tabla 8-13: el índice de barrido 2 cae en (1, 0) y el 3 en (2, 0).
        assert_eq!((b[0], b[1], b[4], b[8]), (1, 2, 3, 4));
        // AC de croma: el primer elemento de la lista es la posición de barrido 1.
        let ac = desescanear(&lista[..15], 1);
        assert_eq!((ac[0], ac[1], ac[4]), (0, 1, 2));
    }
}
