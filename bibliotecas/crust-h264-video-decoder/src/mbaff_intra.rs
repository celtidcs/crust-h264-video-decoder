//! Predicción intra en un cuadro MBAFF (UIT-T H.264 V15, cláusula 6.4.12.2, tabla 6-4, y cláusula 8.3).
//!
//! En MBAFF las muestras vecinas de un macrobloque no son las de la imagen en trama: un
//! macrobloque de campo ocupa filas alternas del par, y la tabla 6-4 elige, fila a fila, el
//! macrobloque y la fila `yM` de cada vecino. Aquí todo se resuelve en coordenadas relativas al
//! macrobloque en curso (`xr`, `yr`, con `-1` para la columna izquierda o la fila de encima) a
//! partir de [`VecinosMb`], que ya trae la tabla 6-4 resuelta. Fuera de MBAFF nada de esto se
//! usa: las rutas en trama no cambian.

use crate::constantes::MB_DIM;
use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::mbaff_estado::{Vecino, VecinosMb};
use crate::muestra_dec::MuestraDec;
use crate::pares_mbaff::ModoPar;

/// Lado de un bloque 4×4 y de un bloque 8×8 de luma.
const LADO_4: usize = 4;
const LADO_8: usize = 8;
/// Ancho de la croma de un macrobloque en 4:2:0 y 4:2:2 (`MbWidthC`, tabla 6-1).
const ANCHO_CROMA: i32 = 8;
/// Modo intra 4×4/8×8 que se predice si falta un vecino (`Intra_4x4_DC`, cláusula 8.3.1.1 paso 2).
const MODO_DC: u8 = 2;
/// Filas de bloques 4×4 de croma de un macrobloque como mucho (4:2:2, `MbHeightC / 4`).
pub(crate) const FILAS_BLOQUES_CROMA_MAX: usize = 4;
/// Fila de bloques 4×4 donde empieza el bloque 8×8 número 2 (abajo a la izquierda).
const BLOQUE_8X8_2_FILA4: usize = 2;

/// Dónde cae una muestra relativa al macrobloque en curso.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Lugar {
    /// Dentro del propio macrobloque, en `(x, fila)` locales.
    Dentro(usize, usize),
    /// En un vecino (A, B, C o D), en su fila `yW` y su columna local; `None` si no está
    /// disponible.
    Vecino(Option<Vecino>, usize),
}

/// Resuelve la muestra `(xr, yr)` de luma relativa al macrobloque en curso (cláusula 6.4.12.2): la fila
/// de encima es D, B o C según `xr`; la columna izquierda, A de su fila; a la derecha o por
/// debajo del macrobloque no hay vecino disponible.
#[must_use]
pub(crate) fn lugar_luma(v: &VecinosMb, xr: i32, yr: i32) -> Lugar {
    lugar(
        v.a.get(usize::try_from(yr).unwrap_or(0)).copied().flatten(),
        (v.b, v.c, v.d),
        xr,
        yr,
        (MB_DIM as i32, MB_DIM as i32),
    )
}

/// Lo mismo en croma, en un macrobloque de `alto_croma` filas (`MbHeightC`, tabla 6-1): A de su
/// fila de croma, B y D de croma; C no se usa en croma.
#[must_use]
pub(crate) fn lugar_croma(v: &VecinosMb, xr: i32, yr: i32, alto_croma: usize) -> Lugar {
    let a = v
        .a_c
        .get(usize::try_from(yr).unwrap_or(0))
        .copied()
        .flatten();
    let alto = i32::try_from(alto_croma).unwrap_or(i32::MAX);
    lugar(a, (v.b_c, None, v.d_c), xr, yr, (ANCHO_CROMA, alto))
}

/// Tabla 6-4 en coordenadas relativas, para un macrobloque de `ancho × alto` muestras
/// (`maxW × maxH`).
fn lugar(
    a: Option<Vecino>,
    (b, c, d): (Option<Vecino>, Option<Vecino>, Option<Vecino>),
    xr: i32,
    yr: i32,
    (ancho, alto): (i32, i32),
) -> Lugar {
    let columna = |x: i32| usize::try_from(x.rem_euclid(ancho)).unwrap_or(0);
    // Por debajo del macrobloque, o a su derecha fuera de la fila de encima, no hay vecino
    // disponible (tabla 6-4).
    if yr >= alto || (yr >= 0 && xr >= ancho) {
        return Lugar::Vecino(None, columna(xr));
    }
    if yr < 0 {
        let n = if xr < 0 {
            d
        } else if xr < ancho {
            b
        } else {
            c
        };
        Lugar::Vecino(n, columna(xr))
    } else if xr < 0 {
        Lugar::Vecino(a, columna(xr))
    } else {
        Lugar::Dentro(columna(xr), usize::try_from(yr).unwrap_or(0))
    }
}

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    fn vecinos_en_curso(&self) -> Result<&VecinosMb, MbError> {
        self.mbaff()
            .map(|e| &e.vecinos)
            .ok_or(MbError::Inconsistent("cuadro MBAFF"))
    }

    /// Si la muestra de luma `(xr, yr)` sirve a la predicción intra del macrobloque en curso:
    /// dentro de él siempre; en un vecino, si está disponible y, con
    /// `constrained_intra_pred_flag`, es intra (cláusula 8.3.1.2).
    ///
    /// # Errors
    /// Los de [`Self::intra_nbr_ok`] y fuera de MBAFF.
    pub(crate) fn intra_muestra_ok(&self, xr: i32, yr: i32) -> Result<bool, MbError> {
        match lugar_luma(self.vecinos_en_curso()?, xr, yr) {
            Lugar::Dentro(..) => Ok(true),
            Lugar::Vecino(None, _) => Ok(false),
            Lugar::Vecino(Some(n), _) => self.intra_nbr_ok(n.mb_x * LADO_4, n.mb_y * LADO_4),
        }
    }

    /// Como [`Self::intra_muestra_ok`], para el modo predicho (cláusula 8.3.1.1): un vecino SI da su
    /// modo aunque no dé muestras.
    ///
    /// # Errors
    /// Los de [`Self::intra_nbr_modo_ok`] y fuera de MBAFF.
    fn intra_modo_vecino_ok(&self, xr: i32, yr: i32) -> Result<bool, MbError> {
        match lugar_luma(self.vecinos_en_curso()?, xr, yr) {
            Lugar::Dentro(..) => Ok(true),
            Lugar::Vecino(None, _) => Ok(false),
            Lugar::Vecino(Some(n), _) => self.intra_nbr_modo_ok(n.mb_x * LADO_4, n.mb_y * LADO_4),
        }
    }

    /// Si las `n` muestras de la columna `xr` desde la fila `yr` sirven todas.
    ///
    /// # Errors
    /// Los de [`Self::intra_muestra_ok`].
    pub(crate) fn intra_columna_ok(&self, xr: i32, yr: i32, n: usize) -> Result<bool, MbError> {
        for y in (yr..).take(n) {
            if !self.intra_muestra_ok(xr, y)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Disponibilidad de la columna izquierda de croma por filas de bloques 4×4, solo si es
    /// mixta: en MBAFF, con `constrained_intra_pred_flag`, las filas de un mismo macrobloque
    /// pueden caer en dos macrobloques del par izquierdo, uno intra y otro inter (tabla 6-4). La
    /// DC de cada bloque de croma mira solo sus cuatro filas `p[-1, y' + yO]` (cláusula 8.3.4.1 a
    /// cláusula 8.3.4.3). `None` si todas las filas están igual, o fuera de MBAFF.
    ///
    /// # Errors
    /// Los de [`Self::intra_nbr_ok`].
    pub(crate) fn filas_izquierda_croma(
        &self,
    ) -> Result<Option<[bool; FILAS_BLOQUES_CROMA_MAX]>, MbError> {
        let Some(v) = self.mbaff().map(|e| &e.vecinos) else {
            return Ok(None);
        };
        let mut filas = [false; FILAS_BLOQUES_CROMA_MAX];
        for (k, f) in filas.iter_mut().enumerate().take(self.mbhc / LADO_4) {
            let mut ok = true;
            for y in k * LADO_4..(k + 1) * LADO_4 {
                ok &= match lugar_croma(v, -1, rel(y), self.mbhc) {
                    Lugar::Vecino(Some(n), _) => {
                        self.intra_nbr_ok(n.mb_x * LADO_4, n.mb_y * LADO_4)?
                    }
                    _ => false,
                };
            }
            *f = ok;
        }
        let usadas = &filas[..self.mbhc / LADO_4];
        Ok((usadas.iter().any(|&f| f) && !usadas.iter().all(|&f| f)).then_some(filas))
    }

    /// Índice en `rec_y` de la muestra de luma `(xr, yr)` relativa al macrobloque en curso.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si cae en un vecino no disponible: el llamador ya comprobó que lo
    /// está.
    pub(crate) fn pos_luma_mbaff(&self, xr: i32, yr: i32) -> Result<usize, MbError> {
        let v = self.vecinos_en_curso()?;
        let (mb_x, mb_y) = v.casilla;
        match lugar_luma(v, xr, yr) {
            Lugar::Dentro(x, fila) => Ok(self.off_y(mb_x, mb_y, fila, x)),
            Lugar::Vecino(Some(n), x) => Ok(self.off_y(n.mb_x, n.mb_y, n.y_w, x)),
            Lugar::Vecino(None, _) => Err(MbError::Inconsistent("vecino intra MBAFF")),
        }
    }

    /// Lo mismo en `rec_u`/`rec_v` para la croma `(xr, yr)`.
    ///
    /// # Errors
    /// Como [`Self::pos_luma_mbaff`].
    pub(crate) fn pos_croma_mbaff(&self, xr: i32, yr: i32) -> Result<usize, MbError> {
        let v = self.vecinos_en_curso()?;
        let (mb_x, mb_y) = v.casilla;
        match lugar_croma(v, xr, yr, self.mbhc) {
            Lugar::Dentro(x, fila) => Ok(self.off_c(mb_x, mb_y, fila, x)),
            Lugar::Vecino(Some(n), x) => Ok(self.off_c(n.mb_x, n.mb_y, n.y_w, x)),
            Lugar::Vecino(None, _) => Err(MbError::Inconsistent("vecino intra MBAFF")),
        }
    }

    /// Muestra de luma `(xr, yr)` relativa al macrobloque en curso.
    ///
    /// # Errors
    /// Los de [`Self::pos_luma_mbaff`] y si cae fuera del plano.
    pub(crate) fn muestra_luma_mbaff(&self, xr: i32, yr: i32) -> Result<M, MbError> {
        let p = self.pos_luma_mbaff(xr, yr)?;
        self.rec_y
            .get(p)
            .copied()
            .ok_or(MbError::Inconsistent("rec_y"))
    }

    /// Muestra de croma `(xr, yr)` del plano `c` (0 Cb, 1 Cr).
    ///
    /// # Errors
    /// Los de [`Self::pos_croma_mbaff`] y si cae fuera del plano.
    pub(crate) fn muestra_croma_mbaff(&self, c: usize, xr: i32, yr: i32) -> Result<M, MbError> {
        let p = self.pos_croma_mbaff(xr, yr)?;
        let plano = if c == 0 { &self.rec_u } else { &self.rec_v };
        plano.get(p).copied().ok_or(MbError::Inconsistent("rec_c"))
    }

    /// Llena `out` con las muestras de luma de la fila `yr` desde la columna `xr`.
    ///
    /// # Errors
    /// Los de [`Self::muestra_luma_mbaff`].
    pub(crate) fn fila_luma_mbaff(&self, xr: i32, yr: i32, out: &mut [M]) -> Result<(), MbError> {
        for (x, o) in (xr..).zip(out.iter_mut()) {
            *o = self.muestra_luma_mbaff(x, yr)?;
        }
        Ok(())
    }

    /// Llena `out` con las muestras de luma de la columna `xr` desde la fila `yr`.
    ///
    /// # Errors
    /// Los de [`Self::muestra_luma_mbaff`].
    pub(crate) fn columna_luma_mbaff(
        &self,
        xr: i32,
        yr: i32,
        out: &mut [M],
    ) -> Result<(), MbError> {
        for (y, o) in (yr..).zip(out.iter_mut()) {
            *o = self.muestra_luma_mbaff(xr, y)?;
        }
        Ok(())
    }

    /// Índice en `rec_y` y paso de filas de la muestra de luma `(px, py)` de la rejilla, que es
    /// del macrobloque que se reconstruye: en trama `py·cw + px`; en MBAFF, por las filas de su
    /// modo.
    #[inline]
    #[must_use]
    pub(crate) fn destino_y(&self, px: usize, py: usize) -> (usize, usize) {
        if self.mbaff().is_none() {
            return (py * self.cw + px, self.cw);
        }
        let (mb_x, mb_y) = (px / MB_DIM, py / MB_DIM);
        (
            self.off_y(mb_x, mb_y, py % MB_DIM, px % MB_DIM),
            self.paso_y(mb_x, mb_y),
        )
    }

    /// Lo mismo en `rec_u`/`rec_v` para la croma `(cx, cy)` (4:2:0 y 4:2:2).
    #[inline]
    #[must_use]
    pub(crate) fn destino_c(&self, cx: usize, cy: usize) -> (usize, usize) {
        if self.mbaff().is_none() {
            return (cy * self.ccw + cx, self.ccw);
        }
        let ancho = ANCHO_CROMA as usize;
        let (mb_x, mb_y) = (cx / ancho, cy / self.mbhc);
        (
            self.off_c(mb_x, mb_y, cy % self.mbhc, cx % ancho),
            self.paso_c(mb_x, mb_y),
        )
    }

    /// Disponibilidad de arriba y de la izquierda de todo el macrobloque `(mb_x, mb_y)` para la
    /// predicción intra 16×16 y de croma, y como base de la de sus bloques. En MBAFF la izquierda
    /// exige las 16 filas, que en un par mixto caen en dos macrobloques (tabla 6-4).
    ///
    /// # Errors
    /// Los de [`Self::intra_nbr_ok`].
    pub(crate) fn intra_mb_disponibles(
        &self,
        mb_x: usize,
        mb_y: usize,
    ) -> Result<(bool, bool), MbError> {
        if self.mbaff().is_some() {
            return Ok((
                self.intra_muestra_ok(0, -1)?,
                self.intra_columna_ok(-1, 0, MB_DIM)?,
            ));
        }
        let arriba = mb_y > 0
            && self.nbr_in_slice(mb_x, mb_y - 1)
            && self.intra_nbr_ok(mb_x * LADO_4, mb_y * LADO_4 - 1)?;
        let izquierda = mb_x > 0
            && self.nbr_in_slice(mb_x - 1, mb_y)
            && self.intra_nbr_ok(mb_x * LADO_4 - 1, mb_y * LADO_4)?;
        Ok((arriba, izquierda))
    }

    /// Modo intra predicho del bloque 4×4 (`ocho = false`) o 8×8 (`ocho = true`) cuya esquina es
    /// el bloque 4×4 `(bx, by)` de la rejilla, en MBAFF (cláusula 8.3.1.1 y cláusula 8.3.2.1). Los vecinos A y B
    /// salen de las muestras `(x-1, y)` y `(x, y-1)` por la tabla 6-4. Si el vecino es un 4×4 y el
    /// bloque en curso un 8×8, A es su bloque `4·n8 + n` y B su bloque `4·n8 + 2`, con `n = 3`
    /// si el macrobloque en curso es de cuadro, A de campo y el bloque es el 8×8 número 2, y
    /// `n = 1` en otro caso (8-72).
    ///
    /// # Errors
    /// Los de [`Self::intra_muestra_ok`] y si `modes_y` no cubre el vecino.
    pub(crate) fn modo_predicho_mbaff(
        &self,
        bx: usize,
        by: usize,
        ocho: bool,
    ) -> Result<u8, MbError> {
        let v = self.vecinos_en_curso()?;
        let (mb_x, mb_y) = v.casilla;
        let (lbx, lby) = (bx % LADO_4, by % LADO_4);
        let (xr, yr) = (rel(lbx * LADO_4), rel(lby * LADO_4));
        if !self.intra_modo_vecino_ok(xr - 1, yr)? || !self.intra_modo_vecino_ok(xr, yr - 1)? {
            return Ok(MODO_DC);
        }
        let fila_vecina = |y_w: usize, b_inferior: bool| {
            if ocho {
                (y_w / LADO_8) * 2 + usize::from(b_inferior)
            } else {
                y_w / LADO_4
            }
        };
        let ia = match lugar_luma(v, xr - 1, yr) {
            Lugar::Vecino(Some(n), _) => {
                let n_tres = !self.campo && lby == BLOQUE_8X8_2_FILA4 && self.mb_de_campo(n);
                self.idx_bloque(n.mb_x, n.mb_y, fila_vecina(n.y_w, n_tres), LADO_4 - 1)
            }
            _ => self.idx_bloque(mb_x, mb_y, lby, lbx - 1),
        };
        let ib = match lugar_luma(v, xr, yr - 1) {
            Lugar::Vecino(Some(n), _) => {
                self.idx_bloque(n.mb_x, n.mb_y, fila_vecina(n.y_w, true), lbx)
            }
            _ => self.idx_bloque(mb_x, mb_y, lby - 1, lbx),
        };
        let modo = |i: usize| {
            self.modes_y
                .get(i)
                .copied()
                .ok_or(MbError::Inconsistent("modes_y"))
        };
        Ok(modo(ia)?.min(modo(ib)?))
    }
}

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Si el macrobloque vecino `n` es de campo (su par está en modo campo).
    fn mb_de_campo(&self, n: Vecino) -> bool {
        let addr = self.addr_de_casilla(n.mb_x, n.mb_y);
        self.mbaff().and_then(|e| e.mapa.modo_de_mb(addr)) == Some(ModoPar::Campo)
    }
}

/// Coordenada local a relativa con signo; las locales caben de sobra (`0..16`).
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn rel(x: usize) -> i32 {
    x as i32
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::corte::FiltroCorte;
    use crate::mb16::{GridPool, ParametrosCuadro, Profundidades};
    use crate::pares_mbaff::ModoPar::{Campo, Cuadro};
    use alloc::vec::Vec;

    /// Cuadro MBAFF de 3×4 macrobloques (2 filas de pares) con los cinco primeros pares en
    /// `modos`, sus MB 0 a 7 decodificados y los vecinos del MB 8 (casilla (1, 2), superior del
    /// par 4) ya resueltos. El par 3 es el izquierdo del MB 8 y el par 1, el de encima.
    pub(crate) fn cuadro_con_pares(modos: [ModoPar; 5]) -> FrameDecoder<u8, true> {
        let mut p = ParametrosCuadro::para_prueba(26, 0);
        (p.mb_w, p.mb_h) = (3, 4);
        let mut fd: FrameDecoder<u8, true> =
            FrameDecoder::with_pool(p, GridPool::default(), Profundidades::OCHO);
        fd.iniciar_no_lineal(Vec::new()).unwrap();
        fd.iniciar_mbaff().unwrap();
        fd.registrar_corte(0, FiltroCorte::POR_DEFECTO);
        let mapa = &mut fd.mbaff_mut().unwrap().mapa;
        for (par, modo) in modos.into_iter().enumerate() {
            mapa.fijar_modo(2 * par, modo).unwrap();
        }
        for addr in 0..8 {
            fd.marcar_mb(addr).unwrap();
        }
        fd.preparar_mb_mbaff(8).unwrap();
        fd.campo = modos[4] == Campo;
        fd
    }

    #[test]
    fn el_mpm_8x8_de_un_mb_de_cuadro_con_a_de_campo_toma_n_igual_a_3_en_el_bloque_2() {
        let mut fd = cuadro_con_pares([Cuadro, Cuadro, Cuadro, Campo, Cuadro]);
        // A del MB 8 en las filas 0 y 8: el MB de campo superior del par 3 (casilla (0, 2)), con
        // yM = 0 y yM = 4: los dos en su bloque 8×8 número 1.
        let (a_n1, a_n3) = (fd.idx_bloque(0, 2, 0, 3), fd.idx_bloque(0, 2, 1, 3));
        (fd.modes_y[a_n1], fd.modes_y[a_n3]) = (7, 5);
        // B del bloque 0: el MB inferior del par de encima (casilla (1, 1)), su bloque 4·3 + 2.
        let b0 = fd.idx_bloque(1, 1, 3, 0);
        fd.modes_y[b0] = 6;
        // B del bloque 2: el bloque 0 del propio MB, su 4×4 inferior izquierdo.
        let b2 = fd.idx_bloque(1, 2, 1, 0);
        fd.modes_y[b2] = 8;
        assert_eq!(fd.modo_predicho_mbaff(4, 8, true), Ok(6));
        assert_eq!(fd.modo_predicho_mbaff(4, 10, true), Ok(5));
        // En 4×4 no hay n: A del bloque (0, 2) es el 4×4 de la fila yM / 4 = 1.
        assert_eq!(fd.modo_predicho_mbaff(4, 10, false), Ok(5));
        fd.campo = true;
        assert_eq!(fd.modo_predicho_mbaff(4, 10, true), Ok(7));
    }

    #[test]
    fn la_izquierda_de_croma_mixta_se_decide_por_filas_de_bloques() {
        // MB 8 de campo con el par izquierdo de cuadro: sus filas de croma 0-3 tienen A en el MB
        // superior del par 3 y las 4-7 en el inferior (tabla 6-4).
        let mut fd = cuadro_con_pares([Cuadro, Cuadro, Cuadro, Cuadro, Campo]);
        assert_eq!(fd.filas_izquierda_croma(), Ok(None));
        fd.constrained_intra = true;
        let inferior = fd.idx_bloque(0, 3, 0, 0);
        fd.inter_y[inferior] = true;
        assert_eq!(
            fd.filas_izquierda_croma(),
            Ok(Some([true, false, false, false]))
        );
        let superior = fd.idx_bloque(0, 2, 0, 0);
        fd.inter_y[superior] = true;
        assert_eq!(fd.filas_izquierda_croma(), Ok(None));
    }

    fn vecino(mb_x: usize, mb_y: usize, y_w: usize) -> Option<Vecino> {
        Some(Vecino { mb_x, mb_y, y_w })
    }

    #[test]
    fn la_fila_de_encima_y_la_columna_izquierda_van_a_su_vecino() {
        let mut v = VecinosMb {
            casilla: (1, 2),
            ..VecinosMb::default()
        };
        v.b = vecino(1, 1, 15);
        v.c = vecino(2, 1, 14);
        v.d = vecino(0, 1, 13);
        v.a[3] = vecino(0, 3, 1);
        assert_eq!(lugar_luma(&v, -1, -1), Lugar::Vecino(v.d, 15));
        assert_eq!(lugar_luma(&v, 5, -1), Lugar::Vecino(v.b, 5));
        assert_eq!(lugar_luma(&v, 19, -1), Lugar::Vecino(v.c, 3));
        assert_eq!(lugar_luma(&v, -1, 3), Lugar::Vecino(v.a[3], 15));
        assert_eq!(lugar_luma(&v, -1, 4), Lugar::Vecino(None, 15));
        assert_eq!(lugar_luma(&v, 7, 9), Lugar::Dentro(7, 9));
    }

    #[test]
    fn a_la_derecha_o_por_debajo_del_macrobloque_no_hay_muestras_disponibles() {
        // Tabla 6-4 (como la tabla 6-3 en 3724-3725): con xN > maxW - 1 e
        // yN en 0..maxH - 1, o con yN > maxH - 1, mbAddrN no está disponible. Solo la fila de
        // encima (yN < 0) tiene vecino a la derecha del macrobloque: C.
        let mut v = VecinosMb {
            casilla: (1, 2),
            c: vecino(2, 1, 14),
            ..VecinosMb::default()
        };
        v.a = core::array::from_fn(|y| vecino(0, 2, y));
        v.a_c = core::array::from_fn(|y| vecino(0, 2, y));
        assert_eq!(lugar_luma(&v, 16, 3), Lugar::Vecino(None, 0));
        assert_eq!(lugar_luma(&v, 19, 15), Lugar::Vecino(None, 3));
        assert_eq!(lugar_luma(&v, 3, 16), Lugar::Vecino(None, 3));
        assert_eq!(lugar_luma(&v, -1, 16), Lugar::Vecino(None, 15));
        assert_eq!(lugar_luma(&v, 16, -1), Lugar::Vecino(v.c, 0));
        assert_eq!(lugar_luma(&v, 15, 15), Lugar::Dentro(15, 15));
        // En croma, maxW = 8 y maxH = MbHeightC: 8 en 4:2:0 y 16 en 4:2:2 (tabla 6-1).
        assert_eq!(
            lugar_croma(&v, 8, 2, ALTO_CROMA_420),
            Lugar::Vecino(None, 0)
        );
        assert_eq!(
            lugar_croma(&v, 2, 8, ALTO_CROMA_420),
            Lugar::Vecino(None, 2)
        );
        assert_eq!(
            lugar_croma(&v, -1, 8, ALTO_CROMA_420),
            Lugar::Vecino(None, 7)
        );
        assert_eq!(lugar_croma(&v, 2, 8, ALTO_CROMA_422), Lugar::Dentro(2, 8));
        assert_eq!(
            lugar_croma(&v, -1, 8, ALTO_CROMA_422),
            Lugar::Vecino(v.a_c[8], 7)
        );
        assert_eq!(
            lugar_croma(&v, 2, 16, ALTO_CROMA_422),
            Lugar::Vecino(None, 2)
        );
    }

    /// `MbHeightC` en 4:2:0 y en 4:2:2 (tabla 6-1).
    const ALTO_CROMA_420: usize = 8;
    const ALTO_CROMA_422: usize = 16;

    #[test]
    fn la_croma_usa_sus_propios_vecinos_y_su_ancho() {
        let v = VecinosMb {
            b_c: vecino(1, 1, 7),
            d_c: vecino(0, 1, 6),
            a_c: core::array::from_fn(|i| if i == 2 { vecino(0, 2, 5) } else { None }),
            b: vecino(9, 9, 9),
            ..VecinosMb::default()
        };
        assert_eq!(
            lugar_croma(&v, 3, -1, ALTO_CROMA_420),
            Lugar::Vecino(v.b_c, 3)
        );
        assert_eq!(
            lugar_croma(&v, -1, -1, ALTO_CROMA_420),
            Lugar::Vecino(v.d_c, 7)
        );
        assert_eq!(
            lugar_croma(&v, -1, 2, ALTO_CROMA_420),
            Lugar::Vecino(v.a_c[2], 7)
        );
        assert_eq!(
            lugar_croma(&v, 8, -1, ALTO_CROMA_420),
            Lugar::Vecino(None, 0)
        );
    }
}
