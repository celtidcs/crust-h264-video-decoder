//! Tipo de muestra de la reconstrucción: `u8` con 8 bits por muestra y `u16` con 9 a 14 (UIT-T
//! H.264 08/2024, cláusula 7.4.2.1.1: `bit_depth_luma_minus8` y `bit_depth_chroma_minus8` de 0 a 6).
//!
//! Las funciones de predicción, compensación de movimiento, reconstrucción y desbloqueo son
//! genéricas en [`Muestra`]. La profundidad viaja como [`Muestra::Bits`]: en `u8` es el tipo vacío
//! [`Bits8`], así que el máximo de recorte es la constante 255 y la ruta de 8 bits se compila igual
//! que si no fuera genérica; en `u16` es [`BitsAltos`], un dato de ejecución.
//!
//! [`Muestra::como_u8`] y [`Muestra::como_u8_mut`] permiten despachar a los núcleos de 8 bits
//! (`asm`) sin `unsafe`: devuelven el mismo slice en `u8` y `None` en `u16`.

use core::fmt::Debug;

/// Profundidad mínima de las muestras (`BitDepth` con `bit_depth_*_minus8` 0).
pub const BITS_MINIMOS: u8 = 8;
/// Profundidad máxima (`bit_depth_*_minus8` 6, cláusula 7.4.2.1.1).
pub const BITS_MAXIMOS: u8 = 14;

/// Profundidad de una muestra `u8`: siempre 8 bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Bits8;

/// Profundidad de una muestra `u16`: de [`BITS_MINIMOS`] a [`BITS_MAXIMOS`] bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BitsAltos(u8);

impl BitsAltos {
    /// La profundidad `bits`, o `None` si no está entre [`BITS_MINIMOS`] y [`BITS_MAXIMOS`]. Se
    /// admite 8 para comparar la ruta `u16` con la de `u8`.
    #[must_use]
    pub fn nueva(bits: u8) -> Option<Self> {
        (BITS_MINIMOS..=BITS_MAXIMOS)
            .contains(&bits)
            .then_some(Self(bits))
    }

    /// Número de bits.
    #[must_use]
    pub fn bits(self) -> u8 {
        self.0
    }
}

/// Una muestra de luma o de croma.
pub trait Muestra: Copy + Default + PartialEq + Eq + Debug + Send + Sync + 'static {
    /// Profundidad en bits.
    type Bits: Copy + Debug + PartialEq + Eq + Send + Sync + 'static;

    /// Número de bits de `bits` (`BitDepth`).
    fn bits(bits: Self::Bits) -> u32;

    /// Valor máximo, (1 << BitDepth) − 1 (Clip1Y y Clip1C, ecuaciones 5-7 y 5-8).
    fn maximo(bits: Self::Bits) -> i32;

    /// Muestra de valor `v`, que ha de estar entre 0 y [`Muestra::maximo`].
    fn de_i32(v: i32) -> Self;

    /// Valor de la muestra.
    fn a_i32(self) -> i32;

    /// El mismo slice como `u8`, o `None` si la muestra no es `u8`.
    fn como_u8(s: &[Self]) -> Option<&[u8]>;

    /// El mismo slice como `u8`, o `None` si la muestra no es `u8`.
    fn como_u8_mut(s: &mut [Self]) -> Option<&mut [u8]>;

    /// Ejecuta `f` con el área de trabajo de la compensación de movimiento de este tipo de
    /// muestra (un `thread_local` por tipo con `std`; en la pila sin él).
    fn con_area_mc<R>(f: impl FnOnce(&mut AreaMc<Self>) -> R) -> R;

    /// Clip1 (ecuaciones 5-7 y 5-8): `v` recortado al rango `0..=`[`Muestra::maximo`].
    #[inline]
    fn recortar(v: i32, bits: Self::Bits) -> Self {
        Self::de_i32(v.clamp(0, Self::maximo(bits)))
    }

    /// Valor neutro, 1 << (BitDepth − 1): predicción sin vecinos (cláusula 8.3) y croma de 4:0:0.
    #[inline]
    fn neutro(bits: Self::Bits) -> Self {
        Self::de_i32(1 << (Self::bits(bits) - 1))
    }

    /// Factor 1 << (BitDepth − 8), que escala los desplazamientos de la ponderación (8-291 a
    /// 8-297) y los umbrales del desbloqueo (8-456 a 8-461).
    #[inline]
    fn escala(bits: Self::Bits) -> i32 {
        1 << (Self::bits(bits) - u32::from(BITS_MINIMOS))
    }
}

/// Lado de la tesela de interpolación de luma: un bloque de 16×16 más el halo de 6 tomas (2 a
/// la izquierda y arriba, 3 a la derecha y abajo).
pub const LADO_TESELA_LUMA: usize = 21;
/// Muestras de un bloque de luma de 16×16.
const MUESTRAS_BLOQUE: usize = 256;

/// Área de trabajo por hilo de la compensación de movimiento por submuestra.
///
/// Antes se creaba (y se ponía a cero) en cada llamada; un `thread_local` la crea una vez por
/// hilo. Cada ruta escribe la región que luego lee, así que no hace falta limpiarla.
pub struct AreaMc<M> {
    /// Tesela de referencia con su halo.
    pub(crate) tile: [M; LADO_TESELA_LUMA * LADO_TESELA_LUMA],
    /// Primer plano intermedio.
    pub(crate) a: [M; MUESTRAS_BLOQUE],
    /// Segundo plano intermedio.
    pub(crate) b: [M; MUESTRAS_BLOQUE],
}

#[cfg(not(feature = "std"))]
impl<M: Copy + Default> AreaMc<M> {
    fn nueva() -> Self {
        Self {
            tile: [M::default(); LADO_TESELA_LUMA * LADO_TESELA_LUMA],
            a: [M::default(); MUESTRAS_BLOQUE],
            b: [M::default(); MUESTRAS_BLOQUE],
        }
    }
}

#[cfg(feature = "std")]
std::thread_local! {
    static AREA_MC_8: core::cell::RefCell<AreaMc<u8>> = const {
        core::cell::RefCell::new(AreaMc {
            tile: [0; LADO_TESELA_LUMA * LADO_TESELA_LUMA],
            a: [0; MUESTRAS_BLOQUE],
            b: [0; MUESTRAS_BLOQUE],
        })
    };
    static AREA_MC_16: core::cell::RefCell<AreaMc<u16>> = const {
        core::cell::RefCell::new(AreaMc {
            tile: [0; LADO_TESELA_LUMA * LADO_TESELA_LUMA],
            a: [0; MUESTRAS_BLOQUE],
            b: [0; MUESTRAS_BLOQUE],
        })
    };
}

impl Muestra for u8 {
    type Bits = Bits8;

    #[inline]
    fn con_area_mc<R>(f: impl FnOnce(&mut AreaMc<Self>) -> R) -> R {
        #[cfg(feature = "std")]
        return AREA_MC_8.with(|s| f(&mut s.borrow_mut()));
        #[cfg(not(feature = "std"))]
        return f(&mut AreaMc::nueva());
    }

    #[inline]
    fn bits(_: Bits8) -> u32 {
        u32::from(BITS_MINIMOS)
    }

    #[inline]
    fn maximo(_: Bits8) -> i32 {
        i32::from(u8::MAX)
    }

    #[inline]
    fn de_i32(v: i32) -> Self {
        v as u8
    }

    #[inline]
    fn a_i32(self) -> i32 {
        i32::from(self)
    }

    #[inline]
    fn como_u8(s: &[Self]) -> Option<&[u8]> {
        Some(s)
    }

    #[inline]
    fn como_u8_mut(s: &mut [Self]) -> Option<&mut [u8]> {
        Some(s)
    }
}

impl Muestra for u16 {
    type Bits = BitsAltos;

    #[inline]
    fn con_area_mc<R>(f: impl FnOnce(&mut AreaMc<Self>) -> R) -> R {
        #[cfg(feature = "std")]
        return AREA_MC_16.with(|s| f(&mut s.borrow_mut()));
        #[cfg(not(feature = "std"))]
        return f(&mut AreaMc::nueva());
    }

    #[inline]
    fn bits(bits: BitsAltos) -> u32 {
        u32::from(bits.0)
    }

    #[inline]
    fn maximo(bits: BitsAltos) -> i32 {
        (1 << bits.0) - 1
    }

    #[inline]
    fn de_i32(v: i32) -> Self {
        v as u16
    }

    #[inline]
    fn a_i32(self) -> i32 {
        i32::from(self)
    }

    #[inline]
    fn como_u8(_: &[Self]) -> Option<&[u8]> {
        None
    }

    #[inline]
    fn como_u8_mut(_: &mut [Self]) -> Option<&mut [u8]> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u8_recorta_a_255_y_su_neutro_es_128() {
        assert_eq!(u8::recortar(-5, Bits8), 0);
        assert_eq!(u8::recortar(300, Bits8), 255);
        assert_eq!(u8::neutro(Bits8), 128);
        assert_eq!(u8::escala(Bits8), 1);
    }

    #[test]
    fn u16_recorta_segun_su_profundidad() {
        let diez = BitsAltos::nueva(10).unwrap();
        assert_eq!(u16::recortar(2000, diez), 1023);
        assert_eq!(u16::neutro(diez), 512);
        assert_eq!(u16::escala(diez), 4);
        let catorce = BitsAltos::nueva(14).unwrap();
        assert_eq!(u16::recortar(i32::MAX, catorce), 16383);
        assert_eq!(BitsAltos::nueva(7), None);
        assert_eq!(BitsAltos::nueva(15), None);
    }

    #[test]
    fn solo_u8_se_ve_como_u8() {
        assert!(u8::como_u8(&[1, 2]).is_some());
        assert!(u16::como_u8(&[1, 2]).is_none());
    }
}
