//! Estado de un cuadro MBAFF en el decodificador: la geometría de pares, el modo fijado de cada
//! par y los vecinos del macrobloque en curso (UIT-T H.264, cláusulas 6.4.10, 6.4.12.2 y tabla 6-4).
//!
//! La geometría y la tabla 6-4 están en [`crate::pares_mbaff`]. Aquí se guardan sus respuestas
//! para el macrobloque en curso, en casillas, que es como se indexan las rejillas
//! ([`crate::vecindad`]).

use core::num::NonZeroUsize;

use crate::constantes::CHROMA_ARRAY_TYPE_MONOCROMO;
use crate::mb16::FrameDecoder;
use crate::muestra_dec::MuestraDec;
use crate::pares_mbaff::{
    GeometriaMbaff, MapaParesMbaff, ModoPar, PlanoMb, PosicionVecina, MB_POR_PAR,
};
use crate::MbError;

/// Filas de luma de un macrobloque (`MbHeight`, cláusula 6.2).
pub(crate) const FILAS_LUMA: usize = 16;
/// Máximo de filas de croma de un macrobloque (`MbHeightC` de 4:2:2, tabla 6-1).
pub(crate) const FILAS_CROMA_MAX: usize = 16;
/// Filas de croma de un macrobloque 4:2:0 (`MbHeightC`, tabla 6-1).
const FILAS_CROMA_420: usize = 8;
/// `(xN, yN)` de luma de los vecinos B, C y D del macrobloque (cláusula 6.4.12, tabla 6-2 con
/// `maxW = 16`).
const XY_B: (i32, i32) = (0, -1);
const XY_C: (i32, i32) = (16, -1);
const XY_D: (i32, i32) = (-1, -1);
/// `xN` de las muestras de la columna A (cláusula 6.4.12).
const X_A: i32 = -1;
/// Campos de un cuadro de referencia (cláusula 8.4.2.1).
const CAMPOS_POR_CUADRO: usize = 2;

/// Muestra vecina resuelta: la casilla del macrobloque que la contiene y su fila `yW` en él.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Vecino {
    /// Columna de la casilla, en macrobloques.
    pub(crate) mb_x: usize,
    /// Fila de la casilla, en macrobloques.
    pub(crate) mb_y: usize,
    /// `yW`: fila de la muestra dentro de ese macrobloque, en su propio modo.
    pub(crate) y_w: usize,
}

/// Vecinos A, B, C y D del macrobloque en curso. A va fila a fila: en un par mixto, dos filas
/// consecutivas pueden caer en macrobloques distintos del par izquierdo (tabla 6-4). `None` es
/// un vecino no disponible: fuera de la imagen, de otro corte o sin decodificar.
#[derive(Clone, Debug, Default)]
pub(crate) struct VecinosMb {
    /// Casilla del macrobloque para el que se calcularon.
    pub(crate) casilla: (usize, usize),
    /// A de cada fila de luma.
    pub(crate) a: [Option<Vecino>; FILAS_LUMA],
    /// A de cada fila de croma (`MbHeightC` filas útiles; ninguna en monocromo).
    pub(crate) a_c: [Option<Vecino>; FILAS_CROMA_MAX],
    /// B de luma.
    pub(crate) b: Option<Vecino>,
    /// B de croma.
    pub(crate) b_c: Option<Vecino>,
    /// D de croma (la esquina de la predicción intra de croma, cláusula 8.3.4).
    pub(crate) d_c: Option<Vecino>,
    /// C de luma (cláusula 6.4.11.7: lo consulta la predicción de vectores).
    pub(crate) c: Option<Vecino>,
    /// D de luma.
    pub(crate) d: Option<Vecino>,
}

impl VecinosMb {
    /// Resuelve los vecinos del macrobloque `addr`, de modo `modo`. `filas_croma` es
    /// `MbHeightC` (0 sin croma separada). `modo_disponible` recibe la dirección superior de un
    /// par y devuelve su modo solo si ese par está disponible para el macrobloque en curso.
    pub(crate) fn calcular(
        geometria: GeometriaMbaff,
        addr: usize,
        modo: ModoPar,
        filas_croma: usize,
        modo_disponible: impl Fn(usize) -> Option<ModoPar>,
    ) -> Self {
        let resolver = |plano: PlanoMb, xy: (i32, i32)| {
            geometria
                .vecino(addr, modo, plano, xy, &modo_disponible)
                .and_then(|p| vecino_en_casilla(geometria, p))
        };
        let mut v = Self {
            casilla: geometria.casilla(addr).unwrap_or_default(),
            b: resolver(PlanoMb::Completo, XY_B),
            c: resolver(PlanoMb::Completo, XY_C),
            d: resolver(PlanoMb::Completo, XY_D),
            ..Self::default()
        };
        for (fila, a) in (0i32..).zip(v.a.iter_mut()) {
            *a = resolver(PlanoMb::Completo, (X_A, fila));
        }
        let plano_croma = match filas_croma {
            FILAS_CROMA_420 => Some(PlanoMb::Croma420),
            FILAS_CROMA_MAX => Some(PlanoMb::Croma422),
            _ => None,
        };
        if let Some(plano) = plano_croma {
            for (fila, a) in (0i32..).zip(v.a_c.iter_mut().take(filas_croma)) {
                *a = resolver(plano, (X_A, fila));
            }
            v.b_c = resolver(plano, XY_B);
            v.d_c = resolver(plano, XY_D);
        }
        v
    }
}

/// Pasa la dirección y `yW` de una consulta de la tabla 6-4 a casilla y fila local.
fn vecino_en_casilla(geometria: GeometriaMbaff, p: PosicionVecina) -> Option<Vecino> {
    let (mb_x, mb_y) = geometria.casilla(p.direccion())?;
    let y_w = usize::try_from(p.coordenadas().1).ok()?;
    Some(Vecino { mb_x, mb_y, y_w })
}

/// Estado MBAFF de un cuadro: existe solo mientras se decodifica un cuadro con
/// `MbaffFrameFlag = 1` (7-27).
#[derive(Debug)]
pub(crate) struct EstadoMbaff {
    /// Dimensiones del cuadro en pares.
    pub(crate) geometria: GeometriaMbaff,
    /// Modo definitivo de cada par ya fijado.
    pub(crate) mapa: MapaParesMbaff,
    /// Vecinos del macrobloque en curso.
    pub(crate) vecinos: VecinosMb,
    /// Listas de campos del corte en curso y vista activa (cláusula 8.4.2.1).
    pub(crate) listas: crate::mbaff_listas::ListasMbaff,
}

impl EstadoMbaff {
    /// Estado vacío de un cuadro de `mb_w × mb_h` macrobloques.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si el cuadro no tiene un número entero de pares no nulo, y los de
    /// [`MapaParesMbaff::nuevo`].
    pub(crate) fn nuevo(mb_w: usize, mb_h: usize) -> Result<Self, MbError> {
        let alto = (mb_h % MB_POR_PAR == 0)
            .then(|| NonZeroUsize::new(mb_h / MB_POR_PAR))
            .flatten();
        let geometria = NonZeroUsize::new(mb_w)
            .zip(alto)
            .and_then(|(ancho, alto)| GeometriaMbaff::nueva(ancho, alto))
            .ok_or(MbError::Inconsistent("dimensiones del cuadro MBAFF"))?;
        Ok(Self {
            geometria,
            mapa: MapaParesMbaff::nuevo(geometria)?,
            vecinos: VecinosMb::default(),
            listas: crate::mbaff_listas::ListasMbaff::default(),
        })
    }

    /// Dirección del macrobloque de la casilla `(mb_x, mb_y)`: la inversa de
    /// [`GeometriaMbaff::casilla`] (cláusula 6.4.10, `mbAddr = 2·(fila_par·ancho + columna) + mitad`).
    #[inline]
    pub(crate) fn addr_de_casilla(&self, mb_x: usize, mb_y: usize, mb_w: usize) -> usize {
        MB_POR_PAR * ((mb_y / MB_POR_PAR) * mb_w + mb_x) + mb_y % MB_POR_PAR
    }

    /// Modo del par de la casilla `(mb_x, mb_y)`, o `None` si aún no está fijado.
    #[inline]
    pub(crate) fn modo_casilla(&self, mb_x: usize, mb_y: usize, mb_w: usize) -> Option<ModoPar> {
        self.mapa.modo_de_mb(self.addr_de_casilla(mb_x, mb_y, mb_w))
    }
}

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Empieza un cuadro MBAFF (`MbaffFrameFlag = 1`, ec. 7-27). Se llama antes del primer corte.
    ///
    /// # Errors
    /// Los de [`EstadoMbaff::nuevo`] y los de [`Self::fijar_estado_mbaff`] (decodificador creado sin
    /// `MBAFF`).
    pub(crate) fn iniciar_mbaff(&mut self) -> Result<(), MbError> {
        self.fijar_estado_mbaff(EstadoMbaff::nuevo(self.mb_w, self.mb_h)?)
    }

    /// Cuántas referencias da cada cuadro de las listas al macrobloque en curso: 2 en un
    /// macrobloque de campo de un cuadro MBAFF, que predice desde los dos campos de cada cuadro
    /// (cláusula 7.4.5.1, rango de `ref_idx_lX` hasta `2·num_ref_idx_lX_active_minus1 + 1`; cláusula 8.4.2.1), y 1
    /// en cualquier otro.
    #[inline]
    pub(crate) fn factor_refs_mb(&self) -> usize {
        match self.mbaff() {
            Some(e) => {
                let (mb_x, mb_y) = e.vecinos.casilla;
                match e.modo_casilla(mb_x, mb_y, self.mb_w) {
                    Some(ModoPar::Campo) => CAMPOS_POR_CUADRO,
                    _ => 1,
                }
            }
            None => 1,
        }
    }

    /// Prepara el macrobloque `addr` de un cuadro MBAFF, cuyo par ya tiene el modo fijado:
    /// resuelve sus vecinos A, B, C y D. Un par vecino cuenta si su macrobloque superior está
    /// disponible (cláusula 6.4.10: decodificado y del corte en curso).
    ///
    /// # Errors
    /// `MbError::Inconsistent` fuera de un cuadro MBAFF o si el par de `addr` no tiene modo.
    pub(crate) fn preparar_mb_mbaff(&mut self, addr: usize) -> Result<(), MbError> {
        let filas_croma = if self.chroma_array_type == CHROMA_ARRAY_TYPE_MONOCROMO {
            0
        } else {
            self.mbhc
        };
        let e = self.mbaff().ok_or(MbError::Inconsistent("cuadro MBAFF"))?;
        let modo = e
            .mapa
            .modo_de_mb(addr)
            .ok_or(MbError::Inconsistent("modo del par MBAFF sin fijar"))?;
        let vecinos = VecinosMb::calcular(e.geometria, addr, modo, filas_croma, |superior| {
            self.mb_en_corte(superior)
                .then(|| e.mapa.modo_de_mb(superior))
                .flatten()
        });
        if let Some(e) = self.mbaff_mut() {
            e.vecinos = vecinos;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_direccion_de_una_casilla_es_la_inversa_de_la_geometria() {
        let e = EstadoMbaff::nuevo(3, 4).unwrap();
        for addr in 0..12 {
            let (x, y) = e.geometria.casilla(addr).unwrap();
            assert_eq!(e.addr_de_casilla(x, y, 3), addr);
        }
    }

    #[test]
    fn un_mb_de_campo_dobla_las_referencias_y_uno_de_cuadro_no() {
        use crate::mb16::{GridPool, ParametrosCuadro, Profundidades};
        let mut p = ParametrosCuadro::para_prueba(26, 0);
        (p.mb_w, p.mb_h) = (1, 4);
        let mut fd: FrameDecoder<u8, true> =
            FrameDecoder::with_pool(p, GridPool::default(), Profundidades::OCHO);
        assert_eq!(fd.factor_refs_mb(), 1);
        fd.iniciar_mbaff().unwrap();
        let e = fd.mbaff_mut().unwrap();
        e.mapa.fijar_modo(0, ModoPar::Cuadro).unwrap();
        e.mapa.fijar_modo(2, ModoPar::Campo).unwrap();
        e.vecinos.casilla = (0, 1);
        assert_eq!(fd.factor_refs_mb(), 1);
        fd.mbaff_mut().unwrap().vecinos.casilla = (0, 3);
        assert_eq!(fd.factor_refs_mb(), 2);
    }

    #[test]
    fn un_cuadro_sin_pares_enteros_se_rechaza() {
        assert!(EstadoMbaff::nuevo(3, 3).is_err());
        assert!(EstadoMbaff::nuevo(0, 2).is_err());
        assert!(EstadoMbaff::nuevo(3, 0).is_err());
    }
}
