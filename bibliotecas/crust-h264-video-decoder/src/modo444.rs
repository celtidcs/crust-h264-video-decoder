//! 4:4:4 con la croma codificada como la luma (`ChromaArrayType` 3, UIT-T H.264 08/2024).
//!
//! Con `ChromaArrayType` 3, Cb y Cr se codifican exactamente como la luma: el macrobloque lleva tres
//! `residual_luma` seguidos (Y, Cb y Cr, cláusula 7.3.5.3), y la croma se predice con los modos intra y la
//! interpolación de la luma (cláusula 8.3.4.5 y cláusula 8.4.2.2), se transforma con las mismas transformadas
//! (cláusula 8.5.5) y se filtra con el filtro de la luma (cláusula 8.7, `chromaStyleFilteringFlag` 0).
//!
//! El decodificador lo resuelve con tres pasadas: cada corte lo decodifican tres [`crate::Decoder`]
//! (ver [`crate::planos`]), uno por plano. La pasada del plano `k` analiza el residuo de los tres
//! planos, porque el flujo los intercala y cada uno lleva su propio contexto de análisis (el `nC` de
//! CAVLC y el `coded_block_flag` de CABAC miran a los bloques vecinos del mismo plano), pero usa como
//! luma solo el del plano `k` y reconstruye solo ese plano, con su profundidad, su QP (`QP′C` en Cb
//! y Cr, cláusula 8.5.8, sin el +3 del DC de 4:2:2), sus listas de escalado (`iYCbCr = k`, cláusula 8.5.9), sus pesos
//! y sus referencias: el DPB de la pasada `k` guarda el plano `k` de cada imagen como luma. La
//! rejilla `nnz_y` es siempre la de Y, porque el `bS` del filtro solo mira la luma (cláusula 8.7.2.1).

use alloc::vec;
use alloc::vec::Vec;

use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::qp::QpBdOffset;

/// Número de planos que se codifican como luma con `ChromaArrayType` 3: Y, Cb y Cr.
pub(crate) const PLANOS_444: u8 = 3;

/// Estado de una pasada 4:4:4.
pub(crate) struct Modo444 {
    /// Plano que reconstruye esta pasada: 0 (Y), 1 (Cb) o 2 (Cr).
    pub(crate) plano: u8,
    /// Rejillas de `TotalCoeff` por bloque 4×4 de Cb y Cr, para el `nC` de CAVLC (cláusula 9.2.1), con la
    /// misma forma que `nnz_y`.
    pub(crate) nnz: [Vec<u8>; 2],
    /// Bits por muestra de `pcm_sample_luma` y de las dos croma (`BitDepthY`, `BitDepthC`, `BitDepthC`).
    pub(crate) bits_pcm: [u32; 3],
}

impl<M: crate::muestra_dec::MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Pone la imagen en modo 4:4:4 para reconstruir el plano `plano`. `qp_bd` son los
    /// `QpBdOffsetY` y `QpBdOffsetC` de la secuencia, que no salen de las profundidades de la pasada
    /// (en Cb y Cr la «luma» de la pasada tiene `BitDepthC`), y `bits_pcm` las profundidades de los
    /// tres planos en un `I_PCM`.
    pub(crate) fn set_modo_444(&mut self, plano: u8, qp_bd: QpBdOffset, bits_pcm: [u32; 3]) {
        let celdas = self.nnz_y.len();
        self.qp_bd = qp_bd;
        self.modo_444 = Some(Modo444 {
            plano,
            nnz: [vec![0; celdas], vec![0; celdas]],
            bits_pcm,
        });
    }

    /// Plano que reconstruye la pasada 4:4:4, o `None` fuera de 4:4:4.
    pub(crate) fn plano_444(&self) -> Option<u8> {
        self.modo_444.as_ref().map(|m| m.plano)
    }

    /// Analiza el residuo de luma de un macrobloque. Fuera de 4:4:4 llama una vez a `leer` con
    /// `true`. En 4:4:4 la llama tres veces, una por plano y en el orden del flujo (Y, Cb y Cr), con
    /// `nnz_y` cambiada por la rejilla de ese plano, y con `true` solo para el plano de la pasada,
    /// cuyo resultado devuelve; los otros dos se analizan para seguir el flujo y sus contextos.
    ///
    /// # Errors
    /// Los de `leer`.
    pub(crate) fn por_planos<T>(
        &mut self,
        mut leer: impl FnMut(&mut Self, bool) -> Result<T, MbError>,
    ) -> Result<T, MbError> {
        let Some(plano) = self.plano_444() else {
            return leer(self, true);
        };
        let mut elegido = None;
        for p in 0..PLANOS_444 {
            self.cambiar_rejilla(p);
            let resultado = leer(self, p == plano);
            self.cambiar_rejilla(p);
            let valor = resultado?;
            if p == plano {
                elegido = Some(valor);
            }
        }
        elegido.ok_or(MbError::Inconsistent("plano 4:4:4"))
    }

    /// Intercambia `nnz_y` con la rejilla del plano `p` (nada con el plano 0). Aplicado dos veces
    /// deja todo como estaba.
    fn cambiar_rejilla(&mut self, p: u8) {
        let FrameDecoder {
            nnz_y, modo_444, ..
        } = self;
        if let (Some(m), Some(i)) = (modo_444.as_mut(), usize::from(p).checked_sub(1)) {
            if let Some(rejilla) = m.nnz.get_mut(i) {
                core::mem::swap(nnz_y, rejilla);
            }
        }
    }

    /// QP′ con el que se descuantifica el residuo «de luma» de la pasada: QP′Y en Y y fuera de 4:4:4,
    /// y QP′C del plano en Cb y Cr (cláusula 8.5.8, con `chroma_qp_index_offset` o
    /// `second_chroma_qp_index_offset`).
    pub(crate) fn qp_residuo_luma(&self, qp_prima_y: u8) -> u8 {
        match self.plano_444() {
            Some(p @ 1..) => self.chroma_qps_for(qp_prima_y)[usize::from(p - 1) & 1],
            _ => qp_prima_y,
        }
    }

    /// Pone `valor` en las rejillas de Cb y Cr del macrobloque (`I_PCM`: 16 en los tres planos,
    /// cláusula 9.2.1). Nada fuera de 4:4:4.
    pub(crate) fn rellenar_nnz_planos(&mut self, mb_x: usize, mb_y: usize, valor: u8) {
        let filas: [usize; 4] = core::array::from_fn(|ry| self.idx_bloque(mb_x, mb_y, ry, 0));
        if let Some(m) = self.modo_444.as_mut() {
            for rejilla in &mut m.nnz {
                for &base in &filas {
                    if let Some(fila) = rejilla.get_mut(base..) {
                        if let Some(celdas) = fila.get_mut(..4) {
                            celdas.fill(valor);
                        }
                    }
                }
            }
        }
    }

    /// En las pasadas de Cb y Cr, los `TotalCoeff` de Y del macrobloque (en orden de trama), para
    /// devolverlos a `nnz_y` cuando la reconstrucción la sobrescriba con los del plano. `None` en Y y
    /// fuera de 4:4:4.
    pub(crate) fn nnz_y_del_mb_en_croma_444(&self, mb_x: usize, mb_y: usize) -> Option<[u8; 16]> {
        if !matches!(self.plano_444(), Some(1..)) {
            return None;
        }
        let mut nnz = [0u8; 16];
        for (ry, fila) in nnz.chunks_exact_mut(4).enumerate() {
            fila.copy_from_slice(
                self.nnz_y
                    .get(self.idx_bloque(mb_x, mb_y, ry, 0)..)?
                    .get(..4)?,
            );
        }
        Some(nnz)
    }

    /// QP′ de cada macrobloque para el filtro de la pasada: `mb_qp` (QP′Y) en Y y fuera de 4:4:4, y
    /// QP′C del plano en Cb y Cr (`qPp` es `QPC` del macrobloque, cláusula 8.7.2.2; en un `I_PCM`, el de
    /// `QPY` 0, porque su QP′Y guardado es `QpBdOffsetY`).
    pub(crate) fn qp_filtro_del_plano(&self) -> Option<Vec<u8>> {
        match self.plano_444() {
            Some(1..) => Some(
                self.mb_qp
                    .iter()
                    .map(|&q| self.qp_residuo_luma(q))
                    .collect(),
            ),
            _ => None,
        }
    }
}
