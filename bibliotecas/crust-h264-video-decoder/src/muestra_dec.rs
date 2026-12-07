//! Lo que el tipo de muestra de una imagen decide en el decodificador, además de lo que ya
//! resuelve [`Muestra`] en `crust-h264-common`: los planos de las referencias del DPB, las reservas
//! de memoria que se reciclan entre imágenes y el fotograma de salida.
//!
//! Una imagen se reconstruye con `u8` cuando las dos profundidades (`BitDepthY` y `BitDepthC`) son
//! de 8 bits, y con `u16` cuando alguna pasa de 8 (UIT-T H.264 08/2024, cláusula 7.4.2.1.1).
//!
//! El módulo es privado: sus tipos públicos solo se ven dentro del crate.

use alloc::vec::Vec;

pub use crust_h264_common::muestra::{Bits8, BitsAltos, Muestra, BITS_MINIMOS};

use crate::fotograma::{DecodedFrame, Frame};
use crate::pool::GridPool;

/// Los tres planos (Y, Cb y Cr) de una imagen de referencia, con bordes rellenados.
#[derive(Debug, Clone)]
pub enum PlanosRef {
    /// Muestras de 8 bits.
    Ocho([Vec<u8>; 3]),
    /// Muestras de 9 a 14 bits (o de 8 cuando la otra componente pasa de 8).
    Altos([Vec<u16>; 3]),
}

impl Default for PlanosRef {
    fn default() -> Self {
        Self::Ocho([Vec::new(), Vec::new(), Vec::new()])
    }
}

impl PlanosRef {
    /// Planos uniformes con el valor neutro de cada componente, 1 << (BitDepth − 1): los de un
    /// fotograma «inexistente» (cláusula 8.2.5.2), cuyas muestras la norma no define. Son de 16 bits si
    /// `usa_16` (el tipo de muestra que el decodificador usa con esta secuencia).
    pub(crate) fn neutros(
        profundidades: ProfundidadesSps,
        usa_16: bool,
        luma: usize,
        croma: usize,
    ) -> Self {
        let neutro = |bits: u8| 1u16 << (bits - 1);
        if usa_16 {
            let c = neutro(profundidades.croma);
            Self::Altos([
                alloc::vec![neutro(profundidades.luma); luma],
                alloc::vec![c; croma],
                alloc::vec![c; croma],
            ])
        } else {
            let gris = u8::neutro(Bits8);
            Self::Ocho([
                alloc::vec![gris; luma],
                alloc::vec![gris; croma],
                alloc::vec![gris; croma],
            ])
        }
    }

    /// Los planos son de 16 bits.
    pub(crate) fn son_de_16_bits(&self) -> bool {
        matches!(self, Self::Altos(_))
    }
}

/// `BitDepthY` y `BitDepthC` de la secuencia activa.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProfundidadesSps {
    /// `BitDepthY`.
    pub(crate) luma: u8,
    /// `BitDepthC`.
    pub(crate) croma: u8,
}

impl ProfundidadesSps {
    /// Alguna componente pasa de 8 bits: la imagen se reconstruye con `u16`.
    pub(crate) fn usa_16_bits(self) -> bool {
        self.luma > BITS_MINIMOS || self.croma > BITS_MINIMOS
    }
}

/// Planos reciclados de las referencias que salen del DPB, uno por tipo de muestra.
#[derive(Default)]
pub struct ReservaPlanos {
    /// Planos de 8 bits.
    pub(crate) ocho: Vec<Vec<u8>>,
    /// Planos de 16 bits.
    pub(crate) altos: Vec<Vec<u16>>,
}

impl ReservaPlanos {
    /// Guarda los planos de una referencia que sale del DPB.
    pub(crate) fn guardar(&mut self, planos: PlanosRef) {
        match planos {
            PlanosRef::Ocho(p) => guardar_en(&mut self.ocho, p),
            PlanosRef::Altos(p) => guardar_en(&mut self.altos, p),
        }
    }

    /// Limita cada reserva a `maximo` planos.
    pub(crate) fn limitar(&mut self, maximo: usize) {
        self.ocho.truncate(maximo);
        self.altos.truncate(maximo);
    }
}

/// Guarda los planos no vacíos en `reserva`.
fn guardar_en<M>(reserva: &mut Vec<Vec<M>>, planos: [Vec<M>; 3]) {
    reserva.extend(planos.into_iter().filter(|p| !p.is_empty()));
}

/// Una muestra del decodificador: `u8` o `u16`.
pub trait MuestraDec: Muestra {
    /// Los planos de `p` si son de este tipo de muestra.
    fn planos_ref(p: &PlanosRef) -> Option<&[Vec<Self>; 3]>;

    /// Envuelve los planos de una referencia nueva.
    fn a_planos_ref(p: [Vec<Self>; 3]) -> PlanosRef;

    /// La reserva de planos de este tipo de muestra.
    fn reserva(r: &mut ReservaPlanos) -> &mut Vec<Vec<Self>>;

    /// La profundidad `bits` en el tipo de esta muestra, o `None` si no cabe en ella.
    fn profundidad(bits: u8) -> Option<Self::Bits>;

    /// El fotograma de salida.
    fn a_fotograma(f: Frame<Self>) -> DecodedFrame;

    /// Saca de `pool` las filas de respaldo del desbloqueo de este tipo de muestra.
    fn tomar_respaldo(pool: &mut GridPool) -> [Vec<Self>; 3];

    /// Devuelve a `pool` las filas de respaldo del desbloqueo.
    fn devolver_respaldo(pool: &mut GridPool, respaldo: [Vec<Self>; 3]);
}

impl MuestraDec for u8 {
    #[inline]
    fn planos_ref(p: &PlanosRef) -> Option<&[Vec<u8>; 3]> {
        match p {
            PlanosRef::Ocho(p) => Some(p),
            PlanosRef::Altos(_) => None,
        }
    }

    fn a_planos_ref(p: [Vec<u8>; 3]) -> PlanosRef {
        PlanosRef::Ocho(p)
    }

    fn reserva(r: &mut ReservaPlanos) -> &mut Vec<Vec<u8>> {
        &mut r.ocho
    }

    fn profundidad(bits: u8) -> Option<Bits8> {
        (bits == BITS_MINIMOS).then_some(Bits8)
    }

    fn a_fotograma(f: Frame<u8>) -> DecodedFrame {
        DecodedFrame::Bits8(f)
    }

    fn tomar_respaldo(pool: &mut GridPool) -> [Vec<u8>; 3] {
        [
            core::mem::take(&mut pool.bak_y),
            core::mem::take(&mut pool.bak_u),
            core::mem::take(&mut pool.bak_v),
        ]
    }

    fn devolver_respaldo(pool: &mut GridPool, [y, u, v]: [Vec<u8>; 3]) {
        (pool.bak_y, pool.bak_u, pool.bak_v) = (y, u, v);
    }
}

impl MuestraDec for u16 {
    #[inline]
    fn planos_ref(p: &PlanosRef) -> Option<&[Vec<u16>; 3]> {
        match p {
            PlanosRef::Altos(p) => Some(p),
            PlanosRef::Ocho(_) => None,
        }
    }

    fn a_planos_ref(p: [Vec<u16>; 3]) -> PlanosRef {
        PlanosRef::Altos(p)
    }

    fn reserva(r: &mut ReservaPlanos) -> &mut Vec<Vec<u16>> {
        &mut r.altos
    }

    fn profundidad(bits: u8) -> Option<BitsAltos> {
        BitsAltos::nueva(bits)
    }

    fn a_fotograma(f: Frame<u16>) -> DecodedFrame {
        DecodedFrame::Bits16(f)
    }

    fn tomar_respaldo(pool: &mut GridPool) -> [Vec<u16>; 3] {
        core::mem::take(&mut pool.bak_altos)
    }

    fn devolver_respaldo(pool: &mut GridPool, respaldo: [Vec<u16>; 3]) {
        pool.bak_altos = respaldo;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_profundidad_elige_el_tipo_de_muestra() {
        let p = |luma, croma| ProfundidadesSps { luma, croma };
        assert!(!p(8, 8).usa_16_bits());
        assert!(p(10, 8).usa_16_bits());
        assert!(p(8, 9).usa_16_bits());
        assert_eq!(u8::profundidad(8), Some(Bits8));
        assert_eq!(u8::profundidad(10), None);
        assert_eq!(u16::profundidad(10), BitsAltos::nueva(10));
    }

    #[test]
    fn los_planos_neutros_valen_la_mitad_del_rango() {
        let PlanosRef::Altos([y, u, _]) =
            PlanosRef::neutros(ProfundidadesSps { luma: 10, croma: 9 }, true, 4, 2)
        else {
            panic!("10 bits van en u16");
        };
        assert_eq!((y[0], u[0]), (512, 256));
        let PlanosRef::Ocho([y, ..]) =
            PlanosRef::neutros(ProfundidadesSps { luma: 8, croma: 8 }, false, 4, 2)
        else {
            panic!("8 bits van en u8");
        };
        assert_eq!(y[0], 128);
    }

    #[test]
    fn la_reserva_separa_los_tipos() {
        let mut r = ReservaPlanos::default();
        r.guardar(PlanosRef::Ocho([
            alloc::vec![1],
            alloc::vec![2],
            Vec::new(),
        ]));
        r.guardar(PlanosRef::Altos([
            alloc::vec![1],
            alloc::vec![2],
            alloc::vec![3],
        ]));
        assert_eq!((r.ocho.len(), r.altos.len()), (2, 3));
        r.limitar(1);
        assert_eq!((r.ocho.len(), r.altos.len()), (1, 1));
    }
}
