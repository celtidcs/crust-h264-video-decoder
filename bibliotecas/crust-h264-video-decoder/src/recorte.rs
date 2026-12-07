//! Recorte de ventanas de salida según la norma UIT-T H.264 cláusula 7.4.2.1.1.
//!
//! Este módulo contiene la definición de la ventana de recorte (`Recorte`) especificada
//! en el conjunto de parámetros de secuencia (SPS) y la lógica para aplicarla a los planos
//! de reconstrucción sin alterar las muestras originales decodificadas.

use alloc::vec::Vec;

use crate::fotograma::{ChromaFormat, Frame};

/// Dimensiones en muestras de luma de un fotograma a recortar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DimensionesFotograma {
    /// Ancho en muestras de luma.
    pub ancho: usize,
    /// Alto en muestras de luma.
    pub alto: usize,
}

/// Ventana de recorte del SPS en unidades de recorte (`frame_crop_*_offset`).
///
/// Cada unidad mide `CropUnitX` muestras de luma en horizontal y `CropUnitY` en vertical
/// (ecuaciones 7-19 a 7-22): 1 × 1 en monocromo y SubWidthC × SubHeightC con croma, en una
/// secuencia solo de cuadros.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Recorte {
    /// Desplazamiento desde el borde izquierdo en unidades de recorte.
    pub izquierda: usize,
    /// Desplazamiento desde el borde derecho en unidades de recorte.
    pub derecha: usize,
    /// Desplazamiento desde el borde superior en unidades de recorte.
    pub arriba: usize,
    /// Desplazamiento desde el borde inferior en unidades de recorte.
    pub abajo: usize,
}

/// Copia la ventana `(x0, y0, ancho, alto)` de un plano de `ancho_plano` muestras por fila.
fn ventana<M: Copy>(
    plano: &[M],
    ancho_plano: usize,
    x0: usize,
    y0: usize,
    ancho: usize,
    alto: usize,
) -> Vec<M> {
    let mut salida = Vec::with_capacity(ancho * alto);
    for fila in 0..alto {
        let origen = (y0 + fila) * ancho_plano + x0;
        salida.extend_from_slice(&plano[origen..origen + ancho]);
    }
    salida
}

impl Recorte {
    /// Aplica la ventana de recorte a los planos decodificados (Y, Cb y Cr) de profundidades
    /// `(BitDepthY, BitDepthC)`.
    ///
    /// En monocromo la salida no lleva croma (`u` y `v` vacíos), aunque se pasen los planos
    /// internos. Si no hay recorte activo, transfiere los vectores sin copiarlos.
    #[must_use]
    pub fn aplicar<M: Copy>(
        self,
        dims: DimensionesFotograma,
        formato: ChromaFormat,
        (bits_luma, bits_croma): (u32, u32),
        [rec_y, rec_u, rec_v]: [Vec<M>; 3],
    ) -> Frame<M> {
        // `Muestra::bits` da de 8 a 14: siempre cabe en u8.
        let profundidad = |bits: u32| u8::try_from(bits).unwrap_or(u8::MAX);
        let (cw, ch) = (dims.ancho, dims.alto);
        let (ux, uy) = formato.subsampling().unwrap_or((1, 1));
        let fotograma = |width, height, y, u, v| Frame {
            width,
            height,
            chroma_format: formato,
            bit_depth_luma: profundidad(bits_luma),
            bit_depth_chroma: profundidad(bits_croma),
            y,
            u,
            v,
        };
        let sin_croma = formato == ChromaFormat::Monochrome;

        // Sin recorte (el caso más habitual): los planos de reconstrucción son la salida
        // final y se transfieren directamente sin clonar memoria.
        if self == Self::default() {
            if sin_croma {
                return fotograma(cw, ch, rec_y, Vec::new(), Vec::new());
            }
            return fotograma(cw, ch, rec_y, rec_u, rec_v);
        }

        // El SPS ya rechazó un recorte que no cabe (params.rs), así que las restas no
        // pueden desbordar; los `saturating_sub` son una segunda barrera de seguridad.
        let (x0, y0) = (ux * self.izquierda, uy * self.arriba);
        let dw = cw.saturating_sub(ux * (self.izquierda + self.derecha));
        let dh = ch.saturating_sub(uy * (self.arriba + self.abajo));
        let y = ventana(&rec_y, cw, x0, y0, dw, dh);
        if sin_croma {
            return fotograma(dw, dh, y, Vec::new(), Vec::new());
        }
        let (ccw, _) = formato.chroma_size(cw, ch);
        let (cdw, cdh) = formato.chroma_size(dw, dh);
        let (cx0, cy0) = (x0 / ux, y0 / uy);
        let u = ventana(&rec_u, ccw, cx0, cy0, cdw, cdh);
        let v = ventana(&rec_v, ccw, cx0, cy0, cdw, cdh);
        fotograma(dw, dh, y, u, v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(BitDepthY, BitDepthC)` de 8 bits.
    const OCHO_BITS: (u32, u32) = (8, 8);
    use alloc::vec;

    #[test]
    fn recorte_por_defecto_no_modifica_dimensiones() {
        let r = Recorte::default();
        let dims = DimensionesFotograma {
            ancho: 16,
            alto: 16,
        };
        let y = vec![10u8; 16 * 16];
        let u = vec![20u8; 8 * 8];
        let v = vec![30u8; 8 * 8];
        let f = r.aplicar(
            dims,
            ChromaFormat::Yuv420,
            OCHO_BITS,
            [y.clone(), u.clone(), v.clone()],
        );
        assert_eq!(f.width, 16);
        assert_eq!(f.height, 16);
        assert_eq!(f.y, y);
        assert_eq!(f.u, u);
        assert_eq!(f.v, v);
    }

    #[test]
    fn recorte_activo_extrae_subventana_correcta() {
        let r = Recorte {
            izquierda: 1,
            derecha: 1,
            arriba: 1,
            abajo: 1,
        };
        let dims = DimensionesFotograma {
            ancho: 16,
            alto: 16,
        };
        // 1 unidad = 2 muestras de luma. De 16x16 -> (16 - 4) x (16 - 4) = 12x12.
        let mut y = vec![0u8; 16 * 16];
        for row in 0..16 {
            for col in 0..16 {
                y[row * 16 + col] = (row * 16 + col) as u8;
            }
        }
        let u = vec![50u8; 8 * 8];
        let v = vec![60u8; 8 * 8];
        let f = r.aplicar(dims, ChromaFormat::Yuv420, OCHO_BITS, [y, u, v]);
        assert_eq!(f.width, 12);
        assert_eq!(f.height, 12);
        // Primer píxel de luma debe ser (fila 2, col 2) = 2*16 + 2 = 34
        assert_eq!(f.y[0], 34);
    }

    #[test]
    fn en_monocromo_la_unidad_de_recorte_es_una_muestra_y_no_hay_croma() {
        // Ecuación 7-19: CropUnitX = 1 y CropUnitY = 2 − frame_mbs_only_flag = 1.
        let r = Recorte {
            izquierda: 1,
            derecha: 2,
            arriba: 3,
            abajo: 0,
        };
        let dims = DimensionesFotograma {
            ancho: 16,
            alto: 16,
        };
        let y: Vec<u8> = (0..=255).collect();
        let f = r.aplicar(
            dims,
            ChromaFormat::Monochrome,
            OCHO_BITS,
            [y, vec![128; 64], vec![128; 64]],
        );
        assert_eq!((f.width, f.height), (13, 13));
        assert_eq!(f.y[0], 3 * 16 + 1);
        assert!(f.u.is_empty() && f.v.is_empty());
        assert!(f.is_valid());
    }
}
