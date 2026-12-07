//! Geometría de pares de macrobloques MBAFF. UIT-T H.264 V15, cláusulas 6.4.10, 6.4.12.2 y 7.4.4.

use alloc::vec::Vec;
use core::num::NonZeroUsize;

use crate::MbError;

// Cada índice de par corresponde a dos direcciones consecutivas (H.264, 4772 y 6779–6781).
pub(crate) const MB_POR_PAR: usize = 2;
// Un MB de campo ocupa filas alternas del par (H.264, tabla 6-4, 3812–3819).
const PASO_CAMPO: i32 = 2;
// Dimensiones máximas de coordenadas luma y croma (cláusula 6.4.12, ecuaciones 6-31 a 6-33).
const LADO_COMPLETO: i32 = 16;
const LADO_SUBMUESTREADO: i32 = 8;

/// Modo que comparten los dos macrobloques de un par MBAFF.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModoPar {
    /// Los macrobloques ocupan las dos mitades contiguas del par.
    Cuadro,
    /// Los macrobloques ocupan las filas de sus respectivas paridades.
    Campo,
}

/// Primera o segunda dirección de macrobloque dentro de un par.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MitadPar {
    /// Dirección par, correspondiente al campo superior en modo campo.
    Superior,
    /// Dirección impar, correspondiente al campo inferior en modo campo.
    Inferior,
}

impl MitadPar {
    fn de_direccion(direccion: usize) -> Self {
        match direccion % MB_POR_PAR {
            0 => Self::Superior,
            _ => Self::Inferior,
        }
    }

    fn desplazamiento(self) -> usize {
        match self {
            Self::Superior => 0,
            Self::Inferior => 1,
        }
    }
}

/// Posición de un par vecino en relación al par actual, según la figura 6-13.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PosicionPar {
    /// `mbAddrA`.
    Izquierda,
    /// `mbAddrB`.
    Arriba,
    /// `mbAddrC`.
    ArribaDerecha,
    /// `mbAddrD`.
    ArribaIzquierda,
}

/// Formato geométrico del macrobloque en el plano consultado.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanoMb {
    /// Luma o croma 4:4:4, de 16×16 muestras.
    Completo,
    /// Croma 4:2:0, de 8×8 muestras.
    Croma420,
    /// Croma 4:2:2, de 8×16 muestras.
    Croma422,
}

impl PlanoMb {
    fn dimensiones(self) -> (i32, i32) {
        match self {
            Self::Completo => (LADO_COMPLETO, LADO_COMPLETO),
            Self::Croma420 => (LADO_SUBMUESTREADO, LADO_SUBMUESTREADO),
            Self::Croma422 => (LADO_SUBMUESTREADO, LADO_COMPLETO),
        }
    }
}

/// Ubicación de una dirección de MB cuyo par ya tiene un modo conocido.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UbicacionMb {
    par: usize,
    mitad: MitadPar,
    modo: ModoPar,
}

impl UbicacionMb {
    /// Devuelve el índice raster del par dentro de la imagen.
    pub fn par(self) -> usize {
        self.par
    }

    /// Devuelve la mitad superior o inferior a partir de la dirección del MB.
    pub fn mitad(self) -> MitadPar {
        self.mitad
    }

    /// Devuelve el modo resuelto para el par.
    pub fn modo(self) -> ModoPar {
        self.modo
    }
}

/// Consulta disponible resuelta por la tabla 6-4 y las ecuaciones 6-36 y 6-37.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PosicionVecina {
    direccion: usize,
    y_m: i32,
    coordenadas: (i32, i32),
}

impl PosicionVecina {
    /// Devuelve `mbAddrN`, la dirección del macrobloque que contiene la muestra.
    pub fn direccion(self) -> usize {
        self.direccion
    }

    /// Devuelve `yM`, la fila de la tabla antes de normalizarla al intervalo del bloque.
    pub fn y_m(self) -> i32 {
        self.y_m
    }

    /// Devuelve `(xW, yW)`, las coordenadas locales de la muestra en el MB vecino.
    pub fn coordenadas(self) -> (i32, i32) {
        self.coordenadas
    }
}

/// Dimensiones en pares de una imagen de cuadro MBAFF. Todas sus direcciones caben en `usize`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GeometriaMbaff {
    ancho: NonZeroUsize,
    cantidad_pares: usize,
}

/// Modos definitivos de los pares de una imagen MBAFF, en raster de pares.
/// Las dos mitades comparten una celda. La disponibilidad de cada MB se conserva en su corte.
#[derive(Debug)]
pub struct MapaParesMbaff {
    modos: Vec<Option<ModoPar>>,
}

impl MapaParesMbaff {
    /// Reserva una celda pendiente por par. Devuelve error si no se puede reservar el mapa.
    pub fn nuevo(geometria: GeometriaMbaff) -> Result<Self, MbError> {
        let mut modos = Vec::new();
        modos
            .try_reserve_exact(geometria.cantidad_pares)
            .map_err(|_| MbError::Unsupported("mapa de pares MBAFF sin memoria"))?;
        modos.resize(geometria.cantidad_pares, None);
        Ok(Self { modos })
    }

    /// Devuelve el modo del par de `mb`, si la dirección es válida y el modo está fijado.
    pub fn modo_de_mb(&self, mb: usize) -> Option<ModoPar> {
        *self.modos.get(mb / MB_POR_PAR)?
    }

    /// Fija el modo definitivo antes de reconstruir el primer MB del par.
    /// Devuelve error si la dirección es inferior, está fuera de imagen o el modo ya se fijó.
    pub fn fijar_modo(&mut self, mb_superior: usize, modo: ModoPar) -> Result<(), MbError> {
        if MitadPar::de_direccion(mb_superior) != MitadPar::Superior {
            return Err(MbError::Inconsistent("dirección superior MBAFF"));
        }
        let celda = self
            .modos
            .get_mut(mb_superior / MB_POR_PAR)
            .ok_or(MbError::Inconsistent("dirección de par MBAFF"))?;
        if celda.is_some() {
            return Err(MbError::Inconsistent("modo de par MBAFF ya fijado"));
        }
        *celda = Some(modo);
        Ok(())
    }
}

/// Origen y separación entre filas de las muestras de un MB en un plano de cuadro MBAFF.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RegionMb {
    origen: (usize, usize),
    paso_filas: NonZeroUsize,
}

impl RegionMb {
    /// Devuelve `(x, y)` en muestras del plano de cuadro.
    pub fn origen(self) -> (usize, usize) {
        self.origen
    }

    /// Devuelve la distancia en filas del plano entre dos filas consecutivas del MB.
    pub fn paso_filas(self) -> NonZeroUsize {
        self.paso_filas
    }
}

impl GeometriaMbaff {
    /// Crea una geometría de dimensiones no nulas. Devuelve `None` por desbordamiento de tamaño.
    pub fn nueva(ancho: NonZeroUsize, alto: NonZeroUsize) -> Option<Self> {
        let cantidad_pares = ancho.get().checked_mul(alto.get())?;
        cantidad_pares.checked_mul(MB_POR_PAR)?;
        Some(Self {
            ancho,
            cantidad_pares,
        })
    }

    fn par_de(self, direccion: usize) -> Option<usize> {
        let par = direccion / MB_POR_PAR;
        (par < self.cantidad_pares).then_some(par)
    }

    /// Devuelve `(columna, fila)` de la casilla de estado de `mb` en unidades de MB.
    /// La casilla es independiente del modo. Devuelve `None` fuera de la imagen.
    pub fn casilla(self, mb: usize) -> Option<(usize, usize)> {
        let par = self.par_de(mb)?;
        let ancho = self.ancho.get();
        let mitad = MitadPar::de_direccion(mb).desplazamiento();
        Some((par % ancho, (par / ancho) * MB_POR_PAR + mitad))
    }

    /// Resuelve el origen y el paso de muestras para `mb` en `modo` y `plano`.
    /// Devuelve `None` para una dirección inválida o un origen que no cabe en `usize`.
    pub fn region(self, mb: usize, modo: ModoPar, plano: PlanoMb) -> Option<RegionMb> {
        let (columna, fila) = self.casilla(mb)?;
        let (ancho, alto) = plano.dimensiones();
        let ancho = usize::try_from(ancho).ok()?;
        let alto = usize::try_from(alto).ok()?;
        let x = columna.checked_mul(ancho)?;
        let mitad = MitadPar::de_direccion(mb).desplazamiento();
        let (y, paso_filas) = match modo {
            ModoPar::Cuadro => (fila.checked_mul(alto)?, NonZeroUsize::MIN),
            ModoPar::Campo => (
                (fila - mitad).checked_mul(alto)?.checked_add(mitad)?,
                NonZeroUsize::new(usize::try_from(PASO_CAMPO).ok()?)?,
            ),
        };
        Some(RegionMb {
            origen: (x, y),
            paso_filas,
        })
    }

    /// Resuelve una dirección dentro de la imagen. `modo` recibe la dirección superior del par.
    /// Devuelve `None` si la dirección es inválida o el modo todavía no está disponible.
    pub fn ubicacion(
        self,
        direccion: usize,
        modo: impl Fn(usize) -> Option<ModoPar>,
    ) -> Option<UbicacionMb> {
        let par = self.par_de(direccion)?;
        Some(UbicacionMb {
            par,
            mitad: MitadPar::de_direccion(direccion),
            modo: modo(par * MB_POR_PAR)?,
        })
    }

    /// Devuelve la dirección superior del par A, B, C o D dentro de la imagen.
    /// Esta búsqueda comprueba los bordes. El consumidor decide la disponibilidad por corte.
    pub fn superior_vecino(self, direccion: usize, posicion: PosicionPar) -> Option<usize> {
        let par = self.par_de(direccion)?;
        let ancho = self.ancho.get();
        let columna = par % ancho;
        let vecino = match posicion {
            PosicionPar::Izquierda if columna > 0 => par - 1,
            PosicionPar::Arriba => par.checked_sub(ancho)?,
            PosicionPar::ArribaDerecha if columna + 1 < ancho => par.checked_sub(ancho)? + 1,
            PosicionPar::ArribaIzquierda if columna > 0 => par.checked_sub(ancho + 1)?,
            _ => return None,
        };
        Some(vecino * MB_POR_PAR)
    }

    /// Resuelve una consulta `(xN, yN)` del plano indicado, según la tabla 6-4.
    /// `modo_vecino` recibe la dirección superior del par y devuelve su modo solo cuando está
    /// disponible para esta consulta. Para el MB propio y el superior del mismo par se usa
    /// `modo_actual`. Devuelve `None` cuando falta el vecino o la consulta queda fuera de tabla.
    pub fn vecino(
        self,
        direccion: usize,
        modo_actual: ModoPar,
        plano: PlanoMb,
        (x_n, y_n): (i32, i32),
        modo_vecino: impl Fn(usize) -> Option<ModoPar>,
    ) -> Option<PosicionVecina> {
        self.par_de(direccion)?;
        let (ancho, alto) = plano.dimensiones();
        let x_dentro = (0..ancho).contains(&x_n);
        if y_n >= 0 {
            if y_n >= alto || x_n >= ancho {
                return None;
            }
            if x_dentro {
                return Some(posicion(direccion, x_n, y_n, ancho, alto));
            }
        }

        let mitad_actual = MitadPar::de_direccion(direccion);
        let cuadro_inferior = modo_actual == ModoPar::Cuadro && mitad_actual == MitadPar::Inferior;
        let relacion = if y_n >= 0 {
            PosicionPar::Izquierda
        } else if cuadro_inferior {
            if x_dentro {
                return Some(posicion(direccion - 1, x_n, y_n, ancho, alto));
            }
            if x_n >= ancho {
                return None;
            }
            PosicionPar::Izquierda
        } else if x_n < 0 {
            PosicionPar::ArribaIzquierda
        } else if x_dentro {
            PosicionPar::Arriba
        } else {
            PosicionPar::ArribaDerecha
        };

        let superior_vecino = self.superior_vecino(direccion, relacion)?;
        let modo_vecino = modo_vecino(superior_vecino)?;
        let (mitad, y_m) = if y_n >= 0 {
            misma_fila(modo_actual, modo_vecino, mitad_actual, y_n, alto)
        } else if cuadro_inferior {
            match modo_vecino {
                ModoPar::Cuadro => (MitadPar::Superior, y_n),
                ModoPar::Campo => (MitadPar::Inferior, (y_n + alto) >> 1),
            }
        } else {
            fila_superior(modo_actual, modo_vecino, mitad_actual, y_n)?
        };
        Some(posicion(
            superior_vecino + mitad.desplazamiento(),
            x_n,
            y_m,
            ancho,
            alto,
        ))
    }

    /// Infiere `mb_field_decoding_flag` cuando falta en ambos MB del par (cláusula 7.4.4).
    /// `modo_del_corte` recibe la dirección superior y devuelve el modo de vecinos disponibles
    /// del mismo corte. Se toma A, luego B y finalmente `Cuadro`. `None` indica dirección inválida.
    pub fn inferir_modo(
        self,
        direccion: usize,
        modo_del_corte: impl Fn(usize) -> Option<ModoPar>,
    ) -> Option<ModoPar> {
        self.par_de(direccion)?;
        let modo = self
            .superior_vecino(direccion, PosicionPar::Izquierda)
            .and_then(&modo_del_corte)
            .or_else(|| {
                self.superior_vecino(direccion, PosicionPar::Arriba)
                    .and_then(modo_del_corte)
            });
        Some(modo.unwrap_or(ModoPar::Cuadro))
    }
}

// Tabla 6-4, líneas 3801–3821: el par izquierdo puede cambiar de MB en cada fila.
fn misma_fila(
    actual: ModoPar,
    vecino: ModoPar,
    mitad: MitadPar,
    y_n: i32,
    alto: i32,
) -> (MitadPar, i32) {
    use MitadPar::{Inferior, Superior};
    use ModoPar::{Campo, Cuadro};

    match (actual, vecino) {
        (Cuadro, Cuadro) | (Campo, Campo) => (mitad, y_n),
        (Cuadro, Campo) => {
            let fila = if mitad == Superior { y_n } else { y_n + alto };
            let paridad_vecina = if fila % PASO_CAMPO == 0 {
                Superior
            } else {
                Inferior
            };
            (paridad_vecina, fila / PASO_CAMPO)
        }
        (Campo, Cuadro) => {
            let fila = y_n * PASO_CAMPO + if mitad == Superior { 0 } else { 1 };
            if fila < alto {
                (Superior, fila)
            } else {
                (Inferior, fila - alto)
            }
        }
    }
}

// Tabla 6-4, líneas 3788–3799 y 3823–3841: casos en el par inmediatamente superior.
fn fila_superior(
    actual: ModoPar,
    vecino: ModoPar,
    mitad: MitadPar,
    y_n: i32,
) -> Option<(MitadPar, i32)> {
    use MitadPar::{Inferior, Superior};
    use ModoPar::{Campo, Cuadro};

    match (actual, mitad, vecino) {
        (Campo, Superior, Cuadro) => Some((Inferior, y_n.checked_mul(PASO_CAMPO)?)),
        (Campo, Superior, Campo) => Some((Superior, y_n)),
        _ => Some((Inferior, y_n)),
    }
}

fn posicion(direccion: usize, x_n: i32, y_m: i32, ancho: i32, alto: i32) -> PosicionVecina {
    PosicionVecina {
        direccion,
        y_m,
        coordenadas: (x_n.rem_euclid(ancho), y_m.rem_euclid(alto)),
    }
}

#[cfg(test)]
#[path = "pares_mbaff_pruebas.rs"]
mod pruebas;
