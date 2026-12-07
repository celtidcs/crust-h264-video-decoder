//! Fotogramas que entrega el decodificador: formato de croma, profundidad de bits y planos.
//!
//! Un flujo H.264 puede ser monocromo (4:0:0) o llevar croma 4:2:0, 4:2:2 o 4:4:4 (UIT-T H.264
//! 08/2024, cláusula 6.2 y tabla 6-1), con 8 a 14 bits por muestra (cláusula 7.4.2.1.1). Los fotogramas de 8 bits
//! guardan sus muestras en `u8`; los de más de 8 bits, en `u16`. [`DecodedFrame`] dice cuál de
//! los dos es cada fotograma.

use alloc::vec::Vec;

/// Formato de croma de un fotograma (`chroma_format_idc`, tabla 6-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChromaFormat {
    /// Monocromo, 4:0:0 (`chroma_format_idc` 0): solo luma.
    Monochrome,
    /// 4:2:0 (`chroma_format_idc` 1): la croma tiene la mitad de ancho y de alto.
    Yuv420,
    /// 4:2:2 (`chroma_format_idc` 2): la croma tiene la mitad de ancho.
    Yuv422,
    /// 4:4:4 (`chroma_format_idc` 3): la croma tiene el tamaño de la luma.
    Yuv444,
}

impl ChromaFormat {
    /// El formato de un `chroma_format_idc`, o `None` si no es 0, 1, 2 ni 3.
    #[must_use]
    pub fn from_idc(idc: u32) -> Option<Self> {
        match idc {
            0 => Some(Self::Monochrome),
            1 => Some(Self::Yuv420),
            2 => Some(Self::Yuv422),
            3 => Some(Self::Yuv444),
            _ => None,
        }
    }

    /// `chroma_format_idc`.
    #[must_use]
    pub fn idc(self) -> u32 {
        match self {
            Self::Monochrome => 0,
            Self::Yuv420 => 1,
            Self::Yuv422 => 2,
            Self::Yuv444 => 3,
        }
    }

    /// `(SubWidthC, SubHeightC)` de la tabla 6-1, o `None` en monocromo (no hay croma).
    #[must_use]
    pub fn subsampling(self) -> Option<(usize, usize)> {
        match self {
            Self::Monochrome => None,
            Self::Yuv420 => Some((2, 2)),
            Self::Yuv422 => Some((2, 1)),
            Self::Yuv444 => Some((1, 1)),
        }
    }

    /// Ancho y alto de un plano de croma para una luma de `width` × `height`; `(0, 0)` en
    /// monocromo.
    #[must_use]
    pub fn chroma_size(self, width: usize, height: usize) -> (usize, usize) {
        self.subsampling()
            .map_or((0, 0), |(sw, sh)| (width / sw, height / sh))
    }
}

/// Un fotograma decodificado y recortado, con planos compactos (sin relleno entre filas).
///
/// `M` es el tipo de muestra: `u8` con 8 bits por muestra y `u16` con más.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame<M = u8> {
    /// Ancho de la luma en muestras.
    pub width: usize,
    /// Alto de la luma en muestras.
    pub height: usize,
    /// Formato de croma.
    pub chroma_format: ChromaFormat,
    /// Bits por muestra de luma (`BitDepthY`, 8 a 14).
    pub bit_depth_luma: u8,
    /// Bits por muestra de croma (`BitDepthC`, 8 a 14). En monocromo no hay planos de croma y
    /// `bit_depth_chroma_minus8` no se usa (UIT-T H.264 cláusula 7.4.2.1.1, nota 5): vale `BitDepthY`.
    pub bit_depth_chroma: u8,
    /// Plano Y, `width × height` muestras.
    pub y: Vec<M>,
    /// Plano Cb, `chroma_width() × chroma_height()` muestras; vacío en monocromo.
    pub u: Vec<M>,
    /// Plano Cr, como `u`.
    pub v: Vec<M>,
}

impl<M> Frame<M> {
    /// Ancho de un plano de croma (0 en monocromo).
    #[must_use]
    pub fn chroma_width(&self) -> usize {
        self.chroma_format.chroma_size(self.width, self.height).0
    }

    /// Alto de un plano de croma (0 en monocromo).
    #[must_use]
    pub fn chroma_height(&self) -> usize {
        self.chroma_format.chroma_size(self.width, self.height).1
    }

    /// Los tamaños de los tres planos cuadran con el ancho, el alto y el formato.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let croma = self.chroma_width() * self.chroma_height();
        self.y.len() == self.width * self.height && self.u.len() == croma && self.v.len() == croma
    }
}

/// Un fotograma decodificado: de 8 bits por muestra o de más.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodedFrame {
    /// Luma y croma de 8 bits.
    Bits8(Frame<u8>),
    /// Luma o croma de 9 a 14 bits.
    Bits16(Frame<u16>),
}

impl DecodedFrame {
    /// Ancho de la luma en muestras.
    #[must_use]
    pub fn width(&self) -> usize {
        match self {
            Self::Bits8(f) => f.width,
            Self::Bits16(f) => f.width,
        }
    }

    /// Alto de la luma en muestras.
    #[must_use]
    pub fn height(&self) -> usize {
        match self {
            Self::Bits8(f) => f.height,
            Self::Bits16(f) => f.height,
        }
    }

    /// Formato de croma.
    #[must_use]
    pub fn chroma_format(&self) -> ChromaFormat {
        match self {
            Self::Bits8(f) => f.chroma_format,
            Self::Bits16(f) => f.chroma_format,
        }
    }

    /// Bits por muestra de luma y de croma.
    #[must_use]
    pub fn bit_depths(&self) -> (u8, u8) {
        match self {
            Self::Bits8(f) => (f.bit_depth_luma, f.bit_depth_chroma),
            Self::Bits16(f) => (f.bit_depth_luma, f.bit_depth_chroma),
        }
    }

    /// El fotograma de 8 bits, o `None` si es de más.
    #[must_use]
    pub fn as_bits8(&self) -> Option<&Frame<u8>> {
        match self {
            Self::Bits8(f) => Some(f),
            Self::Bits16(_) => None,
        }
    }

    /// El fotograma de 8 bits, o `None` si es de más.
    #[must_use]
    pub fn into_bits8(self) -> Option<Frame<u8>> {
        match self {
            Self::Bits8(f) => Some(f),
            Self::Bits16(_) => None,
        }
    }

    /// El fotograma de más de 8 bits, o `None` si es de 8.
    #[must_use]
    pub fn as_bits16(&self) -> Option<&Frame<u16>> {
        match self {
            Self::Bits8(_) => None,
            Self::Bits16(f) => Some(f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn submuestreo_de_la_tabla_6_1() {
        assert_eq!(ChromaFormat::Monochrome.subsampling(), None);
        assert_eq!(ChromaFormat::Yuv420.subsampling(), Some((2, 2)));
        assert_eq!(ChromaFormat::Yuv422.subsampling(), Some((2, 1)));
        assert_eq!(ChromaFormat::Yuv444.subsampling(), Some((1, 1)));
        for idc in 0..4 {
            assert_eq!(
                ChromaFormat::from_idc(idc).map(ChromaFormat::idc),
                Some(idc)
            );
        }
        assert_eq!(ChromaFormat::from_idc(4), None);
    }

    #[test]
    fn un_fotograma_monocromo_no_tiene_planos_de_croma() {
        let f = Frame {
            width: 16,
            height: 16,
            chroma_format: ChromaFormat::Monochrome,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            y: vec![0u8; 256],
            u: vec![],
            v: vec![],
        };
        assert_eq!((f.chroma_width(), f.chroma_height()), (0, 0));
        assert!(f.is_valid());
        let con_croma = Frame {
            u: vec![128],
            ..f.clone()
        };
        assert!(!con_croma.is_valid());
    }
}
