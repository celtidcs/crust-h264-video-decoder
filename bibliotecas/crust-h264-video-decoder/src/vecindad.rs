//! Vecindad del macrobloque: su casilla, la dirección de sus muestras y sus vecinos A, B, C y D
//! (UIT-T H.264, cláusula 6.4.10 y cláusula 6.4.12).
//!
//! Es el único sitio que sabe dónde está un vecino. Fuera de MBAFF los macrobloques ocupan la
//! rejilla en trama y cada función auxiliar hace la cuenta de siempre (`idx - 1`, `idx - w4`…). En un
//! cuadro MBAFF ([`FrameDecoder::mbaff`]), el macrobloque de una casilla puede ser de campo: sus
//! muestras van de dos en dos filas y el vecino de cada fila sale de la tabla 6-4, ya resuelto para
//! el macrobloque en curso en [`crate::mbaff_estado::VecinosMb`]. Los llamadores no cambian.
//!
//! Los estados por macrobloque y las rejillas de bloques 4×4 se guardan por casilla: la columna
//! `mb_x` y la fila `mb_y` del macrobloque en la imagen. Un índice de bloque es
//! `(mb_y·4 + fila)·w4 + mb_x·4 + columna`.

use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::mbaff_estado::{EstadoMbaff, VecinosMb};
use crate::muestra_dec::MuestraDec;
use crate::pares_mbaff::{ModoPar, PlanoMb, MB_POR_PAR};
use crust_h264_common::inter::MvNeighbor;

/// Bloques 4×4 de luma por lado de macrobloque.
const BLOQUES_LADO: usize = 4;
/// Muestras de luma por lado de macrobloque (`MbWidth`, `MbHeight`; cláusula 6.2).
const LADO_MB: usize = 16;
/// Muestras de croma por fila de macrobloque en 4:2:0 y 4:2:2 (`MbWidthC`, tabla 6-1). El 4:4:4
/// lleva su croma por `modo444`, como una luma más.
const ANCHO_MB_CROMA: usize = 8;
/// Bloques 4×4 de croma por fila de macrobloque en 4:2:0 y 4:2:2.
const BLOQUES_CROMA_FILA: usize = 2;
/// Muestras por lado de un bloque 4×4.
const LADO_BLOQUE: usize = 4;
/// Filas de croma de un macrobloque 4:2:2 (`MbHeightC`, tabla 6-1).
const ALTO_MB_CROMA_422: usize = 16;

/// Marca como improbable la rama MBAFF de una función auxiliar: estas funciones se insertan en las rutas
/// calientes del vídeo que no es MBAFF, y su rama MBAFF queda fuera del camino principal.
#[cold]
#[inline(never)]
fn rama_mbaff() {}

/// Pasa el vecino de predicción `n` a las unidades del macrobloque en curso (cláusula 8.4.1.3.2):
/// - actual de campo y vecino de cuadro: `mv[1] / 2` y `refIdx * 2` (8-217 y 8-218);
/// - actual de cuadro y vecino de campo: `mv[1] * 2` y `refIdx / 2` (8-219 y 8-220).
///
/// Solo con el vecino disponible y prediciendo de esa lista (`refIdx >= 0`): si no, ya vale
/// `mv` 0 y `refIdx` −1. La división trunca hacia cero (cláusula 5.7).
#[must_use]
pub(crate) fn convertir_vecino(
    n: MvNeighbor,
    actual_campo: bool,
    vecino_campo: bool,
) -> MvNeighbor {
    if !n.available || n.ref_idx < 0 || actual_campo == vecino_campo {
        return n;
    }
    let (mv, ref_idx) = if actual_campo {
        ((n.mv.0, n.mv.1 / 2), n.ref_idx * 2)
    } else {
        ((n.mv.0, n.mv.1 * 2), n.ref_idx / 2)
    };
    MvNeighbor { mv, ref_idx, ..n }
}

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Casilla `(mb_x, mb_y)` del macrobloque de dirección `addr`.
    #[inline]
    pub(crate) fn casilla_de(&self, addr: usize) -> (usize, usize) {
        if let Some(m) = self.mbaff() {
            rama_mbaff();
            if let Some(c) = m.geometria.casilla(addr) {
                return c;
            }
        }
        (addr % self.mb_w, addr / self.mb_w)
    }

    /// Dirección del macrobloque que ocupa la casilla `(mb_x, mb_y)`: la inversa de
    /// [`Self::casilla_de`].
    #[inline]
    pub(crate) fn addr_de_casilla(&self, mb_x: usize, mb_y: usize) -> usize {
        if let Some(m) = self.mbaff() {
            rama_mbaff();
            return m.addr_de_casilla(mb_x, mb_y, self.mb_w);
        }
        mb_y * self.mb_w + mb_x
    }

    /// Índice de la casilla `(mb_x, mb_y)` en las rejillas por macrobloque (`mb_kind`, `mb_qp`,
    /// `mb_t8x8`…). Sin MBAFF coincide con la dirección; en un cuadro MBAFF, no.
    #[inline]
    pub(crate) fn idx_mb(&self, mb_x: usize, mb_y: usize) -> usize {
        mb_y * self.mb_w + mb_x
    }

    /// Desplazamiento en `rec_y` de la muestra de la fila `fila` y la columna `x` (locales,
    /// `0..16`) del macrobloque `(mb_x, mb_y)`.
    #[inline]
    pub(crate) fn off_y(&self, mb_x: usize, mb_y: usize, fila: usize, x: usize) -> usize {
        if let Some((fila0, paso)) = self.filas_mbaff(mb_x, mb_y, PlanoMb::Completo) {
            return (fila0 + fila * paso) * self.cw + mb_x * LADO_MB + x;
        }
        (mb_y * LADO_MB + fila) * self.cw + mb_x * LADO_MB + x
    }

    /// Desplazamiento en `rec_u`/`rec_v` de la muestra de la fila `fila` y la columna `x` (locales,
    /// `0..MbHeightC` y `0..8`) del macrobloque `(mb_x, mb_y)`, en 4:2:0 y 4:2:2.
    #[inline]
    pub(crate) fn off_c(&self, mb_x: usize, mb_y: usize, fila: usize, x: usize) -> usize {
        if let Some((fila0, paso)) = self.filas_mbaff(mb_x, mb_y, self.plano_croma()) {
            return (fila0 + fila * paso) * self.ccw + mb_x * ANCHO_MB_CROMA + x;
        }
        (mb_y * self.mbhc + fila) * self.ccw + mb_x * ANCHO_MB_CROMA + x
    }

    /// Desplazamiento en `rec_y` de la primera muestra del macrobloque `(mb_x, mb_y)` y distancia
    /// entre sus filas, con una sola consulta MBAFF: `off_y(mb_x, mb_y, f, x)` es
    /// `base + f * paso + x`. Para los bucles por fila o por bloque.
    #[inline]
    pub(crate) fn origen_y(&self, mb_x: usize, mb_y: usize) -> (usize, usize) {
        if let Some((fila0, paso)) = self.filas_mbaff(mb_x, mb_y, PlanoMb::Completo) {
            return (fila0 * self.cw + mb_x * LADO_MB, paso * self.cw);
        }
        ((mb_y * LADO_MB) * self.cw + mb_x * LADO_MB, self.cw)
    }

    /// Lo mismo que [`Self::origen_y`] en `rec_u`/`rec_v`.
    #[inline]
    pub(crate) fn origen_c(&self, mb_x: usize, mb_y: usize) -> (usize, usize) {
        if let Some((fila0, paso)) = self.filas_mbaff(mb_x, mb_y, self.plano_croma()) {
            return (fila0 * self.ccw + mb_x * ANCHO_MB_CROMA, paso * self.ccw);
        }
        (
            (mb_y * self.mbhc) * self.ccw + mb_x * ANCHO_MB_CROMA,
            self.ccw,
        )
    }

    /// Distancia en `rec_y` entre dos filas consecutivas del macrobloque `(mb_x, mb_y)`: el ancho
    /// del plano, o dos anchos en un macrobloque de campo de un cuadro MBAFF.
    #[inline]
    pub(crate) fn paso_y(&self, mb_x: usize, mb_y: usize) -> usize {
        self.filas_mbaff(mb_x, mb_y, PlanoMb::Completo)
            .map_or(self.cw, |(_, paso)| paso * self.cw)
    }

    /// Lo mismo que [`Self::paso_y`] en `rec_u`/`rec_v`.
    #[inline]
    pub(crate) fn paso_c(&self, mb_x: usize, mb_y: usize) -> usize {
        self.filas_mbaff(mb_x, mb_y, self.plano_croma())
            .map_or(self.ccw, |(_, paso)| paso * self.ccw)
    }

    /// Índice en las rejillas 4×4 de luma del bloque de la fila `fila4` y la columna `col4`
    /// (locales, `0..4`) del macrobloque `(mb_x, mb_y)`.
    #[inline]
    pub(crate) fn idx_bloque(&self, mb_x: usize, mb_y: usize, fila4: usize, col4: usize) -> usize {
        (mb_y * BLOQUES_LADO + fila4) * self.w4() + mb_x * BLOQUES_LADO + col4
    }

    /// Índice en la rejilla 4×4 de croma del bloque de la fila `fila` (`0..MbHeightC/4`) y la
    /// columna `col` (`0..2`) del macrobloque `(mb_x, mb_y)`.
    #[inline]
    pub(crate) fn idx_bloque_c(&self, mb_x: usize, mb_y: usize, fila: usize, col: usize) -> usize {
        (mb_y * self.filas_bloques_croma() + fila) * self.w2() + mb_x * BLOQUES_CROMA_FILA + col
    }

    /// Si el macrobloque A (a la izquierda) del macrobloque `(mb_x, mb_y)` está disponible: en la
    /// imagen, decodificado y del corte en curso (cláusula 6.4.1).
    #[inline]
    pub(crate) fn disponible_a(&self, mb_x: usize, mb_y: usize) -> bool {
        if let Some(v) = self.vecinos_mbaff(mb_x, mb_y) {
            return v.a[0].is_some();
        }
        mb_x > 0 && self.nbr_in_slice(mb_x - 1, mb_y)
    }

    /// Si el macrobloque B (encima) del macrobloque `(mb_x, mb_y)` está disponible.
    #[inline]
    pub(crate) fn disponible_b(&self, mb_x: usize, mb_y: usize) -> bool {
        if let Some(v) = self.vecinos_mbaff(mb_x, mb_y) {
            return v.b.is_some();
        }
        mb_y > 0 && self.nbr_in_slice(mb_x, mb_y - 1)
    }

    /// Si el macrobloque C (encima, a la derecha) del macrobloque `(mb_x, mb_y)` está disponible.
    #[inline]
    pub(crate) fn disponible_c(&self, mb_x: usize, mb_y: usize) -> bool {
        if let Some(v) = self.vecinos_mbaff(mb_x, mb_y) {
            return v.c.is_some();
        }
        mb_y > 0 && mb_x + 1 < self.mb_w && self.nbr_in_slice(mb_x + 1, mb_y - 1)
    }

    /// Si el macrobloque D (encima, a la izquierda) del macrobloque `(mb_x, mb_y)` está
    /// disponible.
    #[inline]
    pub(crate) fn disponible_d(&self, mb_x: usize, mb_y: usize) -> bool {
        if let Some(v) = self.vecinos_mbaff(mb_x, mb_y) {
            return v.d.is_some();
        }
        mb_x > 0 && mb_y > 0 && self.nbr_in_slice(mb_x - 1, mb_y - 1)
    }

    /// Casilla, en las rejillas por macrobloque, del macrobloque A del macrobloque en curso
    /// `(mb_x, mb_y)` si está disponible: el que contiene la muestra `(-1, 0)` (cláusula 6.4.10.1; en
    /// MBAFF, cláusula 6.4.12.2). Es el vecino de los contextos por macrobloque.
    #[inline]
    pub(crate) fn mb_a(&self, mb_x: usize, mb_y: usize) -> Option<usize> {
        if let Some(v) = self.vecinos_mbaff(mb_x, mb_y) {
            return v.a[0].map(|n| self.idx_mb(n.mb_x, n.mb_y));
        }
        self.disponible_a(mb_x, mb_y)
            .then(|| self.idx_mb(mb_x - 1, mb_y))
    }

    /// Lo mismo que [`Self::mb_a`] para el macrobloque B, el de la muestra `(0, -1)`.
    #[inline]
    pub(crate) fn mb_b(&self, mb_x: usize, mb_y: usize) -> Option<usize> {
        if let Some(v) = self.vecinos_mbaff(mb_x, mb_y) {
            return v.b.map(|n| self.idx_mb(n.mb_x, n.mb_y));
        }
        self.disponible_b(mb_x, mb_y)
            .then(|| self.idx_mb(mb_x, mb_y - 1))
    }

    /// Índice en las rejillas 4×4 de luma del bloque vecino A del bloque de la fila local `fila4`
    /// (`0..4`) de la primera columna del macrobloque. Solo si [`Self::disponible_a`].
    #[inline]
    pub(crate) fn idx_a(&self, mb_x: usize, mb_y: usize, fila4: usize) -> usize {
        let n = self.vecinos_mbaff(mb_x, mb_y);
        if let Some(n) = n.and_then(|v| v.a.get(fila4 * LADO_BLOQUE).copied().flatten()) {
            return self.idx_bloque(n.mb_x, n.mb_y, n.y_w / LADO_BLOQUE, BLOQUES_LADO - 1);
        }
        (mb_y * BLOQUES_LADO + fila4) * self.w4() + mb_x * BLOQUES_LADO - 1
    }

    /// Índice del bloque vecino B del bloque de la columna local `col4` (`0..4`) de la primera
    /// fila del macrobloque. Solo si [`Self::disponible_b`].
    #[inline]
    pub(crate) fn idx_b(&self, mb_x: usize, mb_y: usize, col4: usize) -> usize {
        if let Some(n) = self.vecinos_mbaff(mb_x, mb_y).and_then(|v| v.b) {
            return self.idx_bloque(n.mb_x, n.mb_y, n.y_w / LADO_BLOQUE, col4);
        }
        (mb_y * BLOQUES_LADO - 1) * self.w4() + mb_x * BLOQUES_LADO + col4
    }

    /// Índice del bloque vecino C del macrobloque: el de la esquina inferior izquierda del
    /// macrobloque C. Solo si [`Self::disponible_c`].
    #[inline]
    pub(crate) fn idx_c(&self, mb_x: usize, mb_y: usize) -> usize {
        if let Some(n) = self.vecinos_mbaff(mb_x, mb_y).and_then(|v| v.c) {
            return self.idx_bloque(n.mb_x, n.mb_y, n.y_w / LADO_BLOQUE, 0);
        }
        (mb_y * BLOQUES_LADO - 1) * self.w4() + (mb_x + 1) * BLOQUES_LADO
    }

    /// Índice del bloque vecino D del macrobloque: el de la esquina inferior derecha del
    /// macrobloque D. Solo si [`Self::disponible_d`].
    #[inline]
    pub(crate) fn idx_d(&self, mb_x: usize, mb_y: usize) -> usize {
        if let Some(n) = self.vecinos_mbaff(mb_x, mb_y).and_then(|v| v.d) {
            return self.idx_bloque(n.mb_x, n.mb_y, n.y_w / LADO_BLOQUE, BLOQUES_LADO - 1);
        }
        (mb_y * BLOQUES_LADO - 1) * self.w4() + mb_x * BLOQUES_LADO - 1
    }

    /// Índice en las rejillas 4×4 de croma (`nnz_c`) del bloque vecino A del bloque de la fila
    /// local `fila` (`0..MbHeightC/4`). Solo si [`Self::disponible_a`].
    #[inline]
    pub(crate) fn idx_a_c(&self, mb_x: usize, mb_y: usize, fila: usize) -> usize {
        let n = self.vecinos_mbaff(mb_x, mb_y);
        if let Some(n) = n.and_then(|v| v.a_c.get(fila * LADO_BLOQUE).copied().flatten()) {
            let ultima = BLOQUES_CROMA_FILA - 1;
            return self.idx_bloque_c(n.mb_x, n.mb_y, n.y_w / LADO_BLOQUE, ultima);
        }
        (mb_y * self.filas_bloques_croma() + fila) * self.w2() + mb_x * BLOQUES_CROMA_FILA - 1
    }

    /// Índice en las rejillas 4×4 de croma del bloque vecino B del bloque de la columna local
    /// `col` (`0..2`). Solo si [`Self::disponible_b`].
    #[inline]
    pub(crate) fn idx_b_c(&self, mb_x: usize, mb_y: usize, col: usize) -> usize {
        if let Some(n) = self.vecinos_mbaff(mb_x, mb_y).and_then(|v| v.b_c) {
            return self.idx_bloque_c(n.mb_x, n.mb_y, n.y_w / LADO_BLOQUE, col);
        }
        (mb_y * self.filas_bloques_croma() - 1) * self.w2() + mb_x * BLOQUES_CROMA_FILA + col
    }

    /// Índice del bloque 4×4 de luma `(bx, by)`, en bloques de la imagen, si está disponible
    /// para predecir el bloque en curso: dentro de la imagen, ya decodificado (`coded_y`) y de
    /// un macrobloque del corte en curso. Es la consulta de los vecinos de una partición
    /// cualquiera (cláusula 6.4.11.7), dentro o fuera del macrobloque.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si `coded_y` no cubre el bloque.
    #[inline]
    pub(crate) fn bloque_vecino(&self, bx: isize, by: isize) -> Result<Option<usize>, MbError> {
        if self.mbaff().is_some() {
            return self.bloque_vecino_mbaff(bx, by, 0);
        }
        self.bloque_vecino_trama(bx, by)
    }

    /// [`Self::bloque_vecino`] para el vecino D de una partición: el bloque que contiene su
    /// muestra de arriba a la izquierda, que es la ÚLTIMA fila de luma del bloque `(bx, by)`. En
    /// un borde mixto de MBAFF, esa fila puede caer en otro macrobloque que la primera (tabla
    /// 6-4), que es la que consulta A.
    #[inline]
    pub(crate) fn bloque_vecino_d(&self, bx: isize, by: isize) -> Result<Option<usize>, MbError> {
        if self.mbaff().is_some() {
            return self.bloque_vecino_mbaff(bx, by, (LADO_BLOQUE - 1) as isize);
        }
        self.bloque_vecino_trama(bx, by)
    }

    /// [`Self::bloque_vecino`] con los macrobloques en trama, o dentro del macrobloque en curso.
    #[inline]
    fn bloque_vecino_trama(&self, bx: isize, by: isize) -> Result<Option<usize>, MbError> {
        let (w4, h4) = (self.w4() as isize, (self.mb_h * BLOQUES_LADO) as isize);
        if bx < 0 || by < 0 || bx >= w4 || by >= h4 {
            return Ok(None);
        }
        let idx = (by * w4 + bx) as usize;
        let decodificado = self
            .coded_y
            .get(idx)
            .copied()
            .ok_or(MbError::Inconsistent("coded_y"))?;
        let (mb_x, mb_y) = (bx as usize / BLOQUES_LADO, by as usize / BLOQUES_LADO);
        Ok((decodificado && self.nbr_in_slice(mb_x, mb_y)).then_some(idx))
    }

    /// [`Self::bloque_vecino`] en un cuadro MBAFF (cláusula 6.4.11.7 con cláusula 6.4.12.2): la posición de luma
    /// del bloque, relativa al macrobloque en curso, se resuelve con sus vecinos ya calculados
    /// por la tabla 6-4. A la derecha del macrobloque solo existe C, en la fila de encima.
    /// `fila` es la fila de luma, dentro del bloque, de la muestra que se consulta.
    fn bloque_vecino_mbaff(
        &self,
        bx: isize,
        by: isize,
        fila: isize,
    ) -> Result<Option<usize>, MbError> {
        rama_mbaff();
        let Some(v) = self.mbaff().map(|e| &e.vecinos) else {
            return Ok(None);
        };
        let lado = BLOQUES_LADO as isize;
        let (x, y) = (
            bx - (v.casilla.0 * BLOQUES_LADO) as isize,
            by - (v.casilla.1 * BLOQUES_LADO) as isize,
        );
        let (vecino, columna) = match (x, y) {
            (0.., 0..) if x < lado && y < lado => return self.bloque_vecino_trama(bx, by),
            (..0, ..0) => (v.d, lado - 1),
            (..0, 0..) if y < lado => (v.a[(y * LADO_BLOQUE as isize + fila) as usize], lado - 1),
            (0.., ..0) if x < lado => (v.b, x),
            (_, ..0) if x == lado => (v.c, 0),
            _ => return Ok(None),
        };
        let Some(n) = vecino else {
            return Ok(None);
        };
        let idx = self.idx_bloque(n.mb_x, n.mb_y, n.y_w / LADO_BLOQUE, columna as usize);
        let decodificado = self
            .coded_y
            .get(idx)
            .copied()
            .ok_or(MbError::Inconsistent("coded_y"))?;
        Ok(decodificado.then_some(idx))
    }

    /// Fila de luma de la imagen de referencia donde empieza la predicción del macrobloque en
    /// curso de la fila de casillas `mb_y`, y filas de luma de esa imagen. Un macrobloque de campo
    /// de un cuadro MBAFF predice desde un campo (cláusula 8.4.2.1): su fila es la de su par en el campo,
    /// `(mb_y / 2) · 16`, y el campo tiene la mitad de filas. En cualquier otro caso,
    /// `(mb_y · 16, alto)`.
    #[inline]
    pub(crate) fn origen_mc(&self, mb_y: usize) -> (usize, usize) {
        if self.campo && self.mbaff().is_some() {
            rama_mbaff();
            return (
                (mb_y / MB_POR_PAR) * LADO_MB,
                self.mb_h * LADO_MB / MB_POR_PAR,
            );
        }
        (mb_y * LADO_MB, self.mb_h * LADO_MB)
    }

    /// Filas de los planos de croma de la imagen de referencia del macrobloque en curso: la mitad
    /// en un macrobloque de campo de un cuadro MBAFF (ver [`Self::origen_mc`]).
    #[inline]
    pub(crate) fn filas_croma_ref(&self) -> usize {
        if self.campo && self.mbaff().is_some() {
            rama_mbaff();
            return self.cch / MB_POR_PAR;
        }
        self.cch
    }

    /// El vecino de predicción de vectores leído en el bloque `idx`, en las unidades del
    /// macrobloque en curso (cláusula 8.4.1.3.2, 8-217 a 8-220). Fuera de MBAFF no cambia.
    #[inline]
    pub(crate) fn ajustar_vecino_mv(&self, idx: usize, n: MvNeighbor) -> MvNeighbor {
        if self.mbaff().is_none() {
            return n;
        }
        self.ajustar_vecino_mv_mbaff(idx, n)
    }

    fn ajustar_vecino_mv_mbaff(&self, idx: usize, n: MvNeighbor) -> MvNeighbor {
        rama_mbaff();
        let w4 = self.w4();
        let (mb_x, mb_y) = ((idx % w4) / BLOQUES_LADO, (idx / w4) / BLOQUES_LADO);
        let vecino_campo = self
            .mbaff()
            .and_then(|e| e.modo_casilla(mb_x, mb_y, self.mb_w))
            == Some(ModoPar::Campo);
        convertir_vecino(n, self.campo, vecino_campo)
    }

    /// Fila del plano de la primera fila del macrobloque `(mb_x, mb_y)` y separación entre sus
    /// filas, en un cuadro MBAFF (`RegionMb`); `None` fuera de MBAFF. El modo es el del par de esa
    /// casilla, así que vale también para un vecino ya decodificado.
    #[inline]
    fn filas_mbaff(&self, mb_x: usize, mb_y: usize, plano: PlanoMb) -> Option<(usize, usize)> {
        let m: &EstadoMbaff = self.mbaff()?;
        rama_mbaff();
        let addr = m.addr_de_casilla(mb_x, mb_y, self.mb_w);
        let region = m
            .mapa
            .modo_de_mb(addr)
            .and_then(|modo| m.geometria.region(addr, modo, plano));
        debug_assert!(region.is_some(), "casilla MBAFF sin modo fijado");
        region.map(|r| (r.origen().1, r.paso_filas().get()))
    }

    /// Vecinos del macrobloque en curso `(mb_x, mb_y)` en un cuadro MBAFF; `None` fuera de MBAFF.
    #[inline]
    fn vecinos_mbaff(&self, mb_x: usize, mb_y: usize) -> Option<&VecinosMb> {
        let v = &self.mbaff()?.vecinos;
        rama_mbaff();
        debug_assert_eq!(v.casilla, (mb_x, mb_y), "vecinos de otro macrobloque");
        Some(v)
    }

    /// Plano de croma de la geometría de pares: 4:2:0 u 4:2:2.
    #[inline]
    fn plano_croma(&self) -> PlanoMb {
        if self.mbhc == ALTO_MB_CROMA_422 {
            PlanoMb::Croma422
        } else {
            PlanoMb::Croma420
        }
    }

    /// Bloques 4×4 de luma por fila de la imagen.
    #[inline]
    fn w4(&self) -> usize {
        self.mb_w * BLOQUES_LADO
    }

    /// Bloques 4×4 de croma por fila de la imagen (4:2:0 y 4:2:2).
    #[inline]
    fn w2(&self) -> usize {
        self.mb_w * BLOQUES_CROMA_FILA
    }

    /// Filas de bloques 4×4 de croma por macrobloque: 2 en 4:2:0 y 4 en 4:2:2
    /// (`MbHeightC / 4`).
    #[inline]
    fn filas_bloques_croma(&self) -> usize {
        self.mbhc / BLOQUES_LADO
    }
}

#[cfg(test)]
mod tests {
    use crate::constantes::CHROMA_ARRAY_TYPE_422;
    use crate::corte::FiltroCorte;
    use crate::mb16::{FrameDecoder, GridPool, ParametrosCuadro, Profundidades};
    use crate::mbaff_estado::{Vecino, VecinosMb};
    use crate::pares_mbaff::ModoPar::{self, Campo, Cuadro};
    use alloc::vec::Vec;

    /// Decodificador de 3×2 macrobloques con la croma 4:2:0, todo un mismo corte.
    fn fd() -> FrameDecoder {
        let mut p = ParametrosCuadro::para_prueba(26, 0);
        (p.mb_w, p.mb_h) = (3, 2);
        FrameDecoder::with_pool(p, GridPool::default(), Profundidades::OCHO)
    }

    #[test]
    fn casilla_y_direccion_son_inversas_en_trama() {
        let fd = fd();
        for addr in 0..6 {
            let (x, y) = fd.casilla_de(addr);
            assert_eq!(fd.addr_de_casilla(x, y), addr);
        }
        assert_eq!(fd.casilla_de(4), (1, 1));
        // Sin MBAFF, el índice por macrobloque de una casilla es su dirección.
        assert_eq!(fd.idx_mb(2, 1), 5);
    }

    #[test]
    fn las_muestras_del_macrobloque_parten_de_su_esquina() {
        let fd = fd();
        // Luma: 48 muestras por fila; el MB (1, 1) empieza en la fila 16, columna 16.
        assert_eq!(fd.off_y(1, 1, 0, 0), 16 * 48 + 16);
        assert_eq!(fd.off_y(1, 1, 3, 2), 19 * 48 + 18);
        // Croma 4:2:0: 24 muestras por fila y 8 filas por MB.
        assert_eq!(fd.off_c(2, 1, 1, 7), 9 * 24 + 16 + 7);
        // Sin MBAFF, la fila siguiente está a un ancho de plano.
        assert_eq!(fd.paso_y(1, 1), 48);
        assert_eq!(fd.paso_c(1, 1), 24);
    }

    #[test]
    fn los_bloques_del_macrobloque_parten_de_su_esquina() {
        let fd = fd();
        assert_eq!(fd.idx_bloque(1, 1, 0, 0), 4 * 12 + 4);
        assert_eq!(fd.idx_bloque(2, 1, 3, 1), 7 * 12 + 9);
        assert_eq!(fd.idx_bloque_c(1, 1, 1, 1), 3 * 6 + 3);
    }

    #[test]
    fn los_bloques_vecinos_son_los_de_alrededor_en_trama() {
        let fd = fd();
        // MB (1, 1): bloques x 4..8, y 4..8 de una rejilla de 12 bloques de ancho.
        assert_eq!(fd.idx_a(1, 1, 2), 6 * 12 + 3);
        assert_eq!(fd.idx_b(1, 1, 1), 3 * 12 + 5);
        assert_eq!(fd.idx_c(1, 1), 3 * 12 + 8);
        assert_eq!(fd.idx_d(1, 1), 3 * 12 + 3);
        // Croma 4:2:0: 6 bloques de ancho y 2 filas por MB.
        assert_eq!(fd.idx_a_c(1, 1, 1), 3 * 6 + 1);
        assert_eq!(fd.idx_b_c(1, 1, 1), 6 + 3);
    }

    #[test]
    fn los_vecinos_fuera_de_la_imagen_no_estan_disponibles() {
        let fd = fd();
        assert!(!fd.disponible_a(0, 1) && fd.disponible_a(1, 1));
        assert!(!fd.disponible_b(1, 0) && fd.disponible_b(1, 1));
        assert!(!fd.disponible_c(2, 1) && fd.disponible_c(1, 1));
        assert!(!fd.disponible_d(0, 1) && fd.disponible_d(1, 1));
    }

    #[test]
    fn un_bloque_vecino_sin_decodificar_no_esta_disponible() {
        let mut fd = fd();
        assert_eq!(fd.bloque_vecino(-1, 0), Ok(None));
        assert_eq!(fd.bloque_vecino(0, 8), Ok(None));
        assert_eq!(fd.bloque_vecino(5, 1), Ok(None));
        fd.coded_y[12 + 5] = true;
        assert_eq!(fd.bloque_vecino(5, 1), Ok(Some(12 + 5)));
    }

    /// Cuadro MBAFF de 3×4 macrobloques (3×2 pares) en un solo corte. Los pares 0 (D), 1 (B),
    /// 2 (C) y 3 (A) están decodificados con los modos `vecinos`. El par 4 está en curso con el
    /// modo `actual`; su MB superior es el 8, de casilla (1, 2), y el inferior el 9, de (1, 3).
    fn cuadro_mbaff(vecinos: [ModoPar; 4], actual: ModoPar) -> FrameDecoder<u8, true> {
        let mut p = ParametrosCuadro::para_prueba(26, 0);
        (p.mb_w, p.mb_h) = (3, 4);
        let mut fd =
            FrameDecoder::<u8, true>::with_pool(p, GridPool::default(), Profundidades::OCHO);
        fd.iniciar_no_lineal(Vec::new()).unwrap();
        fd.iniciar_mbaff().unwrap();
        fd.registrar_corte(0, FiltroCorte::POR_DEFECTO);
        let mapa = &mut fd.mbaff_mut().unwrap().mapa;
        for (par, modo) in vecinos.into_iter().chain([actual]).enumerate() {
            mapa.fijar_modo(2 * par, modo).unwrap();
        }
        for addr in 0..8 {
            fd.marcar_mb(addr).unwrap();
        }
        fd
    }

    /// Prepara el MB `addr` del par en curso; el inferior (9) tras decodificar el superior.
    fn en_mb(fd: &mut FrameDecoder<u8, true>, addr: usize) -> VecinosMb {
        if addr == 9 {
            fd.marcar_mb(8).unwrap();
        }
        fd.preparar_mb_mbaff(addr).unwrap();
        fd.mbaff().unwrap().vecinos.clone()
    }

    fn v(mb_x: usize, mb_y: usize, y_w: usize) -> Option<Vecino> {
        Some(Vecino { mb_x, mb_y, y_w })
    }

    #[test]
    fn mbaff_casilla_y_direccion_son_inversas() {
        let fd = cuadro_mbaff([Cuadro; 4], Cuadro);
        for addr in 0..12 {
            let (x, y) = fd.casilla_de(addr);
            assert_eq!(fd.addr_de_casilla(x, y), addr);
        }
        // cláusula 6.4.10: el par 4 es la columna 1 de la segunda fila de pares; su inferior, la fila 3.
        assert_eq!(fd.casilla_de(9), (1, 3));
        assert_eq!(fd.idx_mb(1, 3), 10);
    }

    #[test]
    fn mbaff_un_mb_de_campo_ocupa_las_filas_de_su_paridad() {
        // RegionMb del contrato y cláusula 6.4.1 (ec. 6-5): un MB de campo empieza en la fila de su paridad
        // dentro del par y avanza de dos en dos; uno de cuadro, en su mitad y de una en una.
        let mut fd = cuadro_mbaff([Cuadro; 4], Campo);
        assert_eq!(fd.off_y(1, 2, 0, 0), 32 * 48 + 16);
        assert_eq!(fd.off_y(1, 3, 1, 2), 35 * 48 + 18);
        assert_eq!(fd.paso_y(1, 3), 2 * 48);
        assert_eq!(fd.off_y(0, 3, 1, 0), 49 * 48);
        assert_eq!(fd.paso_y(0, 3), 48);
        // Croma 4:2:0: 8 filas por MB, 24 muestras por fila.
        assert_eq!(fd.off_c(1, 3, 1, 0), 19 * 24 + 8);
        assert_eq!(fd.paso_c(1, 3), 2 * 24);
        // Croma 4:2:2: 16 filas por MB.
        fd.set_chroma_array_type(CHROMA_ARRAY_TYPE_422);
        assert_eq!(fd.off_c(1, 3, 1, 0), 35 * 24 + 8);
    }

    #[test]
    fn mbaff_a_de_un_mb_de_cuadro_con_el_par_izquierdo_de_campo() {
        // Tabla 6-4, xN < 0 e yN 0..maxH-1, currMbFrameFlag 1 y mbAddrA de campo (norma
        // UIT-T H.264): yN par en mbAddrA, impar en mbAddrA + 1; yM = yN >> 1 en el superior y
        // (yN + maxH) >> 1 en el inferior.
        let mut fd = cuadro_mbaff([Cuadro, Cuadro, Cuadro, Campo], Cuadro);
        let n = en_mb(&mut fd, 8);
        assert_eq!((n.a[4], n.a[5]), (v(0, 2, 2), v(0, 3, 2)));
        // El bloque A del bloque de la fila 1 es el de la fila 0 del superior izquierdo.
        assert_eq!(fd.idx_a(1, 2, 1), fd.idx_bloque(0, 2, 0, 3));
        let n = en_mb(&mut fd, 9);
        assert_eq!((n.a[4], n.a[5]), (v(0, 2, 10), v(0, 3, 10)));
    }

    #[test]
    fn mbaff_a_de_un_mb_de_campo_con_el_par_izquierdo_de_cuadro() {
        // Tabla 6-4, currMbFrameFlag 0 y mbAddrA de cuadro: yN < maxH/2 en
        // mbAddrA, el resto en mbAddrA + 1; yM = (yN << 1) en el superior y (yN << 1) + 1 en el
        // inferior, menos maxH en mbAddrA + 1.
        let mut fd = cuadro_mbaff([Cuadro; 4], Campo);
        let n = en_mb(&mut fd, 8);
        assert_eq!((n.a[5], n.a[9]), (v(0, 2, 10), v(0, 3, 2)));
        // Croma 4:2:0 (maxH = 8): la fila 4 ya cae en mbAddrA + 1, con yM = 0.
        assert_eq!(n.a_c[4], v(0, 3, 0));
        assert_eq!(fd.idx_a_c(1, 2, 1), fd.idx_bloque_c(0, 3, 0, 1));
        let n = en_mb(&mut fd, 9);
        assert_eq!((n.a[5], n.a[9]), (v(0, 2, 11), v(0, 3, 3)));
    }

    #[test]
    fn mbaff_a_de_pares_del_mismo_modo_va_a_la_misma_mitad() {
        // Tabla 6-4: mismo modo, mbAddrA en el superior y mbAddrA + 1 en el inferior, yM = yN.
        for modo in [Cuadro, Campo] {
            let mut fd = cuadro_mbaff([modo; 4], modo);
            assert_eq!(en_mb(&mut fd, 8).a[5], v(0, 2, 5));
            assert_eq!(en_mb(&mut fd, 9).a[5], v(0, 3, 5));
        }
    }

    #[test]
    fn mbaff_b_c_y_d_de_un_par_de_cuadro() {
        // Tabla 6-4, currMbFrameFlag 1. Superior: B + 1, C + 1 y
        // D + 1 con yM = yN. Inferior: B es CurrMbAddr - 1, C no está y D sale de mbAddrA.
        let mut fd = cuadro_mbaff([Cuadro, Cuadro, Cuadro, Campo], Cuadro);
        let n = en_mb(&mut fd, 8);
        assert_eq!((n.b, n.c, n.d), (v(1, 1, 15), v(2, 1, 15), v(0, 1, 15)));
        assert!(fd.disponible_c(1, 2));
        let n = en_mb(&mut fd, 9);
        // mbAddrA de campo: D en mbAddrA + 1, con yM = (yN + maxH) >> 1.
        assert_eq!((n.b, n.c, n.d), (v(1, 2, 15), None, v(0, 3, 7)));
        assert!(!fd.disponible_c(1, 3));
        assert_eq!(fd.idx_b(1, 3, 2), fd.idx_bloque(1, 2, 3, 2));
        let mut fd = cuadro_mbaff([Cuadro; 4], Cuadro);
        assert_eq!(en_mb(&mut fd, 9).d, v(0, 2, 15));
    }

    #[test]
    fn mbaff_b_c_y_d_de_un_par_de_campo() {
        // Tabla 6-4, currMbFrameFlag 0. Superior: vecino de cuadro en X + 1 con yM = 2·yN; de campo,
        // en X con yM = yN. Inferior: X + 1 con yM = yN.
        let mut fd = cuadro_mbaff([Cuadro; 4], Campo);
        let n = en_mb(&mut fd, 8);
        assert_eq!((n.b, n.c, n.d), (v(1, 1, 14), v(2, 1, 14), v(0, 1, 14)));
        assert_eq!(fd.idx_b(1, 2, 0), fd.idx_bloque(1, 1, 3, 0));
        let mut fd = cuadro_mbaff([Campo; 4], Campo);
        let n = en_mb(&mut fd, 8);
        assert_eq!((n.b, n.c, n.d), (v(1, 0, 15), v(2, 0, 15), v(0, 0, 15)));
        let n = en_mb(&mut fd, 9);
        assert_eq!((n.b, n.c, n.d), (v(1, 1, 15), v(2, 1, 15), v(0, 1, 15)));
    }

    #[test]
    fn mbaff_a_y_d_de_una_particion_leen_filas_distintas_del_par_izquierdo() {
        // cláusula 6.4.11.7: A de la partición de la fila de luma 4 es la muestra (-1, 4) y D de esa misma
        // partición, (-1, 3). Con el actual de cuadro y el izquierdo de campo (tabla 6-4 de la norma
        // UIT-T H.264), yN par va al superior y yN impar al inferior, con yM = yN >> 1.
        let mut fd = cuadro_mbaff([Cuadro, Cuadro, Cuadro, Campo], Cuadro);
        en_mb(&mut fd, 8);
        let (a, d, a0) = (
            fd.idx_bloque(0, 2, 0, 3),
            fd.idx_bloque(0, 3, 0, 3),
            fd.idx_bloque(0, 2, 0, 3),
        );
        for i in [a, d, a0] {
            fd.coded_y[i] = true;
        }
        // El MB (1, 2) empieza en el bloque (4, 8): la partición de la fila 4 está en el bloque 9.
        assert_eq!(fd.bloque_vecino(3, 9), Ok(Some(a)));
        assert_eq!(fd.bloque_vecino_d(3, 8), Ok(Some(d)));
        assert_eq!(fd.bloque_vecino(3, 8), Ok(Some(a0)));
        // A la derecha del MB y por debajo de la fila de encima no hay vecino (tabla 6-4).
        assert_eq!(fd.bloque_vecino(8, 9), Ok(None));
        // Dentro del MB, el bloque es el de la rejilla (el MB en curso ya está marcado, como en
        // `empezar_mb_mbaff`).
        fd.marcar_mb(8).unwrap();
        let dentro = fd.idx_bloque(1, 2, 0, 0);
        fd.coded_y[dentro] = true;
        assert_eq!(fd.bloque_vecino(4, 8), Ok(Some(dentro)));
    }

    #[test]
    fn mbaff_un_mb_de_campo_predice_desde_la_fila_de_su_par_en_el_campo() {
        use crate::dpb_campos::Paridad;
        use crate::mbaff_listas::Vista;
        // cláusula 8.4.2.1: un MB de campo predice desde un campo, de la mitad de filas (64 / 2 en luma,
        // 32 / 2 en croma 4:2:0), y su par empieza en la fila (mb_y / 2) · 16 del campo.
        let mut fd = cuadro_mbaff([Cuadro; 4], Campo);
        en_mb(&mut fd, 9);
        fd.activar_vista_mbaff(Vista::Campo(Paridad::Inferior));
        assert_eq!(fd.origen_mc(3), (16, 32));
        assert_eq!(fd.filas_croma_ref(), 16);
        // Uno de cuadro, desde el cuadro: la fila de su casilla.
        fd.activar_vista_mbaff(Vista::Cuadro);
        assert_eq!(fd.origen_mc(3), (48, 64));
        assert_eq!(fd.filas_croma_ref(), 32);
    }

    #[test]
    fn mbaff_los_vectores_vecinos_pasan_a_las_unidades_del_mb_actual() {
        use super::convertir_vecino;
        use crust_h264_common::inter::MvNeighbor;
        let n = |mv: (i32, i32), ref_idx: i32| MvNeighbor {
            available: true,
            mv,
            ref_idx,
        };
        let c = |x: MvNeighbor, actual: bool, vecino: bool| {
            let y = convertir_vecino(x, actual, vecino);
            (y.available, y.mv, y.ref_idx)
        };
        // 8-217 y 8-218: actual de campo, vecino de cuadro. -3 / 2 trunca hacia cero (cláusula 5.7).
        assert_eq!(c(n((5, -3), 1), true, false), (true, (5, -1), 2));
        // 8-219 y 8-220: actual de cuadro, vecino de campo.
        assert_eq!(c(n((5, -3), 3), false, true), (true, (5, -6), 1));
        // Mismo modo, o vecino que no predice de esa lista: sin cambios.
        assert_eq!(c(n((5, -3), 3), true, true), (true, (5, -3), 3));
        assert_eq!(c(n((0, 0), -1), true, false), (true, (0, 0), -1));
        assert_eq!(c(MvNeighbor::NONE, false, true), (false, (0, 0), -1));
    }

    #[test]
    fn mbaff_un_vecino_de_otro_corte_no_esta_disponible() {
        let mut fd = cuadro_mbaff([Cuadro; 4], Cuadro);
        fd.registrar_corte(8, FiltroCorte::POR_DEFECTO);
        let n = en_mb(&mut fd, 8);
        assert!(n.a.iter().all(Option::is_none));
        assert_eq!((n.b, n.c, n.d), (None, None, None));
        assert!(!fd.disponible_a(1, 2) && !fd.disponible_b(1, 2));
        // El superior del mismo par sí: es del corte en curso.
        assert_eq!(en_mb(&mut fd, 9).b, v(1, 2, 15));
    }
}
