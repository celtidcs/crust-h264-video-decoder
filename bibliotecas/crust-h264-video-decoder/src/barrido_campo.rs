//! Barrido de campo (UIT-T H.264, cláusula 8.5.6 y cláusula 8.5.7, tablas 8-13 y 8-14).
//!
//! En un macrobloque de campo los coeficientes llegan en orden de barrido de campo, no de
//! zig-zag. El decodificador entero (CAVLC, CABAC, núcleos de reconstrucción, sin pérdidas)
//! trabaja con listas en orden de zig-zag. En vez de duplicar cada desescaneo, al leer un bloque
//! de un macrobloque de campo su lista se **reordena** a la lista en zig-zag que lleva cada
//! coeficiente a la misma posición final: `zz[P[k]] = campo[k]`, con
//! `P[k] = zigzag⁻¹(campo[k])`. Así el desescaneo de zig-zag de siempre deja el bloque como
//! lo dejaría el de campo, y el vídeo progresivo no paga nada.
//!
//! Las tablas de posiciones (`fila · ancho + columna`) salen de las tablas 8-13 y 8-14, con la
//! misma lectura de `cij` que da el [`ZIGZAG_8X8`] del decodificador; las pruebas lo comprueban
//! con el texto de la norma.

use crate::constantes::{BLOQUE_8X8_COEFS, ZIGZAG_8X8};

/// Coeficientes de un bloque 4×4.
const COEFS_4X4: usize = 16;
/// Coeficientes de AC de un bloque 4×4 (sin el DC).
pub(crate) const COEFS_AC_4X4: usize = COEFS_4X4 - 1;

/// Zig-zag 4×4 (tabla 8-13, fila «zig-zag»): posición de cada índice de barrido.
const ZIGZAG_4X4: [usize; COEFS_4X4] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Barrido de campo 4×4 (tabla 8-13, fila «field»): posición de cada índice de barrido.
pub(crate) const CAMPO_4X4: [usize; COEFS_4X4] =
    [0, 4, 1, 8, 12, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// Barrido de campo 8×8 (tabla 8-14, fila «field»): posición de cada índice de barrido.
pub(crate) const CAMPO_8X8: [usize; BLOQUE_8X8_COEFS] = [
    0, 8, 16, 1, 9, 24, 32, 17, 2, 25, 40, 48, 56, 33, 10, 3, 18, 41, 49, 57, 26, 11, 4, 19, 34,
    42, 50, 58, 27, 12, 5, 20, 35, 43, 51, 59, 28, 13, 6, 21, 36, 44, 52, 60, 29, 14, 22, 37, 45,
    53, 61, 30, 7, 15, 38, 46, 54, 62, 23, 31, 39, 47, 55, 63,
];

/// `ctxIdxInc` de `significant_coeff_flag` de los bloques 8×8 de un macrobloque de campo
/// (tabla 9-43, columna «field coded macroblocks», `levelListIdx` 0 a 62). La posición 63
/// nunca se decodifica (es la última, implícita); vale 0 como en la tabla de cuadro.
pub(crate) const SIG8X8_CAMPO: [u8; BLOQUE_8X8_COEFS] = [
    0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 7, 8, 4, 5, //
    6, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8, 11, 12, 11, //
    9, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8, 13, 13, 9, //
    9, 10, 10, 8, 13, 13, 9, 9, 10, 10, 14, 14, 14, 14, 14, 0,
];

/// Inversa de una tabla de barrido: el índice de barrido de cada posición.
const fn inversa<const N: usize>(barrido: &[usize; N]) -> [usize; N] {
    let mut inv = [0usize; N];
    let mut k = 0;
    while k < N {
        inv[barrido[k]] = k;
        k += 1;
    }
    inv
}

/// `P[k]`: índice de zig-zag que lleva el coeficiente `k` del barrido de campo a su posición.
const fn permutacion<const N: usize>(zigzag: &[usize; N], campo: &[usize; N]) -> [usize; N] {
    let inv = inversa(zigzag);
    let mut p = [0usize; N];
    let mut k = 0;
    while k < N {
        p[k] = inv[campo[k]];
        k += 1;
    }
    p
}

/// [`permutacion`] de los bloques 4×4 completos (DC y AC).
const P_4X4: [usize; COEFS_4X4] = permutacion(&ZIGZAG_4X4, &CAMPO_4X4);

/// [`permutacion`] de las listas de AC (índices de barrido 1 a 15, guardados en 0 a 14). El
/// índice 0 de los dos barridos es la posición 0, así que el AC se queda en el AC.
const P_AC: [usize; COEFS_AC_4X4] = {
    let mut p = [0usize; COEFS_AC_4X4];
    let mut k = 0;
    while k < COEFS_AC_4X4 {
        p[k] = P_4X4[k + 1] - 1;
        k += 1;
    }
    p
};

/// [`permutacion`] de los bloques 8×8.
const P_8X8: [usize; BLOQUE_8X8_COEFS] = permutacion(&ZIGZAG_8X8, &CAMPO_8X8);

/// Aplica la permutación `p` a los primeros `p.len()` elementos de `lista`.
#[inline]
fn reordenar<const N: usize>(lista: &mut [i32], p: &[usize; N]) {
    let mut campo = [0i32; N];
    campo.copy_from_slice(&lista[..N]);
    for (k, &v) in campo.iter().enumerate() {
        lista[p[k]] = v;
    }
}

/// Lista 4×4 completa (DC y AC, 16 niveles) en barrido de campo → la equivalente en zig-zag.
#[inline]
pub(crate) fn a_zigzag_4x4(lista: &mut [i32; COEFS_4X4]) {
    reordenar(lista, &P_4X4);
}

/// Lista de AC (15 niveles en `lista[0..15]`) en barrido de campo → la equivalente en zig-zag.
#[inline]
pub(crate) fn a_zigzag_ac(lista: &mut [i32]) {
    reordenar(lista, &P_AC);
}

/// Lista 8×8 (64 niveles) en barrido de campo → la equivalente en zig-zag.
#[inline]
pub(crate) fn a_zigzag_8x8(lista: &mut [i32; BLOQUE_8X8_COEFS]) {
    reordenar(lista, &P_8X8);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constantes::desescanear_8x8;
    use crust_h264_common::cavlc::{un_scan_4x4_ac_into, un_scan_4x4_dcac};

    /// Lee una fila `cij` de las tablas 8-13 o 8-14 como posiciones `i · ancho + j`.
    fn posiciones(fila: &str, ancho: usize) -> Vec<usize> {
        fila.split_whitespace()
            .map(|c| {
                let b = c.as_bytes();
                usize::from(b[1] - b'0') * ancho + usize::from(b[2] - b'0')
            })
            .collect()
    }

    // Texto literal de la tabla 8-13 de la norma UIT-T H.264 (08/2024).
    const T813_ZIGZAG: &str = "c00 c01 c10 c20 c11 c02 c03 c12 c21 c30 c31 c22 c13 c23 c32 c33";
    const T813_CAMPO: &str = "c00 c10 c01 c20 c30 c11 c21 c31 c02 c12 c22 c32 c03 c13 c23 c33";
    // Texto literal de la tabla 8-14 de la norma UIT-T H.264 (08/2024), las cuatro partes seguidas.
    const T814_ZIGZAG: &str = "c00 c01 c10 c20 c11 c02 c03 c12 c21 c30 c40 c31 c22 c13 c04 c05 \
        c14 c23 c32 c41 c50 c60 c51 c42 c33 c24 c15 c06 c07 c16 c25 c34 \
        c43 c52 c61 c70 c71 c62 c53 c44 c35 c26 c17 c27 c36 c45 c54 c63 \
        c72 c73 c64 c55 c46 c37 c47 c56 c65 c74 c75 c66 c57 c67 c76 c77";
    const T814_CAMPO: &str = "c00 c10 c20 c01 c11 c30 c40 c21 c02 c31 c50 c60 c70 c41 c12 c03 \
        c22 c51 c61 c71 c32 c13 c04 c23 c42 c52 c62 c72 c33 c14 c05 c24 \
        c43 c53 c63 c73 c34 c15 c06 c25 c44 c54 c64 c74 c35 c16 c26 c45 \
        c55 c65 c75 c36 c07 c17 c46 c56 c66 c76 c27 c37 c47 c57 c67 c77";

    #[test]
    fn las_tablas_salen_del_texto_de_la_norma_con_la_lectura_del_zigzag_del_decodificador() {
        // La misma lectura de cij reproduce los zig-zag que ya usa el decodificador.
        assert_eq!(posiciones(T813_ZIGZAG, 4), ZIGZAG_4X4);
        assert_eq!(posiciones(T814_ZIGZAG, 8), ZIGZAG_8X8);
        let mut d = [0i32; 16];
        for (k, v) in d.iter_mut().enumerate() {
            *v = k as i32;
        }
        let raster = un_scan_4x4_dcac(&d);
        for (k, &pos) in ZIGZAG_4X4.iter().enumerate() {
            assert_eq!(raster[pos], k as i32);
        }
        assert_eq!(posiciones(T813_CAMPO, 4), CAMPO_4X4);
        assert_eq!(posiciones(T814_CAMPO, 8), CAMPO_8X8);
    }

    #[test]
    fn reordenar_y_desescanear_en_zigzag_equivale_al_desescaneo_de_campo_4x4() {
        let mut lista = [0i32; 16];
        for (k, v) in lista.iter_mut().enumerate() {
            *v = 100 + k as i32;
        }
        let campo = lista;
        a_zigzag_4x4(&mut lista);
        let raster = un_scan_4x4_dcac(&lista);
        for k in 0..16 {
            assert_eq!(raster[CAMPO_4X4[k]], campo[k], "índice de barrido {k}");
        }
    }

    #[test]
    fn reordenar_el_ac_equivale_al_desescaneo_de_campo_sin_tocar_el_dc() {
        let mut ac = [0i32; 16];
        for (k, v) in ac.iter_mut().take(COEFS_AC_4X4).enumerate() {
            *v = 200 + k as i32; // índice de barrido k + 1
        }
        let campo = ac;
        a_zigzag_ac(&mut ac);
        let mut raster = [0i32; 16];
        raster[0] = -7;
        un_scan_4x4_ac_into(&ac[..COEFS_AC_4X4], &mut raster);
        assert_eq!(raster[0], -7);
        for k in 1..16 {
            assert_eq!(raster[CAMPO_4X4[k]], campo[k - 1], "índice de barrido {k}");
        }
    }

    #[test]
    fn reordenar_y_desescanear_en_zigzag_equivale_al_desescaneo_de_campo_8x8() {
        let mut lista = [0i32; BLOQUE_8X8_COEFS];
        for (k, v) in lista.iter_mut().enumerate() {
            *v = 1000 + k as i32;
        }
        let campo = lista;
        a_zigzag_8x8(&mut lista);
        let raster = desescanear_8x8(&lista);
        for k in 0..BLOQUE_8X8_COEFS {
            assert_eq!(raster[CAMPO_8X8[k]], campo[k], "índice de barrido {k}");
        }
    }

    #[test]
    fn el_contexto_8x8_de_campo_es_la_columna_de_campo_de_la_tabla_9_43() {
        // Tabla 9-43 de la norma: (levelListIdx, frame, field, last) de unas filas.
        for &(idx, cuadro, campo) in &[
            (0, 0, 0),
            (2, 2, 1),
            (13, 4, 8),
            (17, 4, 9),
            (22, 6, 12),
            (45, 8, 13),
            (58, 13, 14),
            (62, 12, 14),
        ] {
            assert_eq!(SIG8X8_CAMPO[idx], campo, "levelListIdx {idx}");
            assert_eq!(
                crust_h264_common::cabac_tables::SIG8X8[idx] & 15,
                cuadro,
                "levelListIdx {idx}"
            );
        }
    }
}
