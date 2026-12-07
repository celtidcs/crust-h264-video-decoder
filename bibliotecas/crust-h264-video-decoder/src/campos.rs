//! Campos y cuadros de una secuencia entrelazada (UIT-T H.264, cláusula 3.53 «field», cláusula 3.30
//! «complementary field pair» y cláusula 6.2).
//!
//! Un cuadro tiene dos campos: el superior son sus filas pares y el inferior, las impares. Una
//! imagen de campo se decodifica como una imagen de la mitad de filas, y estas funciones pasan
//! de un cuadro a sus campos y de dos campos a su cuadro, plano a plano y sin relleno. El relleno
//! de los bordes de cada referencia (`pad_plane_into`) se hace después, con las filas de la
//! estructura que se va a usar: el de un campo repite las filas del campo, no las del cuadro.

#[allow(unused_imports)]
use alloc::vec::Vec;

/// Filas de un campo de un plano de cuadro de `alto` filas: las pares (`inferior` false) o las
/// impares (`inferior` true). `alto` es par en una secuencia con campos (ec. 7-18).
pub(crate) fn campo_de<M: Copy>(cuadro: &[M], ancho: usize, alto: usize, inferior: bool) -> Vec<M> {
    let primera = usize::from(inferior);
    cuadro
        .chunks_exact(ancho)
        .take(alto)
        .skip(primera)
        .step_by(2)
        .flatten()
        .copied()
        .collect()
}

/// Plano de cuadro de `2 · alto_campo` filas con las filas de `superior` en las pares y las de
/// `inferior` en las impares.
pub(crate) fn entrelazar<M: Copy>(
    superior: &[M],
    inferior: &[M],
    ancho: usize,
    alto_campo: usize,
) -> Vec<M> {
    let mut cuadro = Vec::with_capacity(2 * ancho * alto_campo);
    for (s, i) in superior
        .chunks_exact(ancho)
        .zip(inferior.chunks_exact(ancho))
        .take(alto_campo)
    {
        cuadro.extend_from_slice(s);
        cuadro.extend_from_slice(i);
    }
    cuadro
}

/// Las `ancho × alto` muestras de un plano con `relleno` muestras de borde por cada lado.
pub(crate) fn sin_relleno<M: Copy>(
    acolchado: &[M],
    ancho: usize,
    alto: usize,
    relleno: usize,
) -> Vec<M> {
    let paso = ancho + 2 * relleno;
    acolchado
        .chunks_exact(paso)
        .skip(relleno)
        .take(alto)
        .flat_map(|fila| fila.iter().skip(relleno).take(ancho))
        .copied()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plano de 3 × 4 con la muestra `10 · fila + columna`.
    fn cuadro() -> Vec<u8> {
        (0..4u8)
            .flat_map(|y| (0..3u8).map(move |x| 10 * y + x))
            .collect()
    }

    #[test]
    fn el_campo_superior_son_las_filas_pares_y_el_inferior_las_impares() {
        assert_eq!(campo_de(&cuadro(), 3, 4, false), [0, 1, 2, 20, 21, 22]);
        assert_eq!(campo_de(&cuadro(), 3, 4, true), [10, 11, 12, 30, 31, 32]);
    }

    #[test]
    fn entrelazar_los_dos_campos_devuelve_el_cuadro() {
        let c = cuadro();
        let (s, i) = (campo_de(&c, 3, 4, false), campo_de(&c, 3, 4, true));
        assert_eq!(entrelazar(&s, &i, 3, 2), c);
    }

    #[test]
    fn sin_relleno_devuelve_el_interior_de_un_plano_acolchado() {
        let c = cuadro();
        let acolchado = crust_h264_common::inter::pad_plane_into(Vec::new(), &c, 3, 4, 2);
        assert_eq!(sin_relleno(&acolchado, 3, 4, 2), c);
    }
}
