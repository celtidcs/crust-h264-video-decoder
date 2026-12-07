//! Constantes y tablas canónicas de macrobloques según la norma UIT-T H.264.
//!
//! Centraliza los parámetros dimensionales de macrobloques (16×16), bloques (8×8),
//! sub-bloques (4×4), el rango de cuantización QP y la tabla de escaneo en zig-zag 8×8
//! (proceso de escaneo inverso según UIT-T H.264 cláusula 8.5.6), eliminando números mágicos según REF-4 y cláusula 4.2.

/// Dimensión en píxeles de un macrobloque estándar (UIT-T H.264 cláusula 6.4.1).
pub const MB_DIM: usize = 16;

/// Muestras de luma en un macrobloque 16×16, derivadas de [`MB_DIM`].
pub const MB_LUMA_MUESTRAS: usize = MB_DIM * MB_DIM;

/// Dimensión de un bloque de transformada 8×8 (UIT-T H.264 cláusula 8.5.6).
pub const BLOQUE_8X8_DIM: usize = 8;

/// Total de coeficientes en un bloque 8×8, derivado de [`BLOQUE_8X8_DIM`].
pub const BLOQUE_8X8_COEFS: usize = BLOQUE_8X8_DIM * BLOQUE_8X8_DIM;

/// Muestras de croma por componente en un macrobloque 4:2:0 (8×8), derivadas de [`BLOQUE_8X8_COEFS`].
pub const MB_CROMA_MUESTRAS: usize = BLOQUE_8X8_COEFS;

/// Dimensión de un sub-bloque de transformada 4×4.
pub const SUBBLOQUE_4X4_DIM: usize = 4;

/// Total de coeficientes en un bloque 4×4, derivado de [`SUBBLOQUE_4X4_DIM`].
pub const SUBBLOQUE_4X4_COEFS: usize = SUBBLOQUE_4X4_DIM * SUBBLOQUE_4X4_DIM;

/// Límite inferior de `QPY` con 8 bits, y del `SliceQPY` con que se inician los contextos de CABAC
/// a cualquier profundidad (UIT-T H.264 cláusula 7.4.3 y ecuación 9-5). Con más bits `QPY` baja hasta
/// −`QpBdOffsetY` (ver `qp.rs`).
pub const QP_MIN: i32 = 0;

/// Límite superior de `QPY` a cualquier profundidad (UIT-T H.264 cláusula 7.4.3).
pub const QP_MAX: u8 = 51;

/// Rango módulo para la acumulación de delta QP (UIT-T H.264 cláusula 7.4.5), derivado de [`QP_MAX`].
pub const QP_RANGO: i32 = (QP_MAX as i32) + 1;
/// Mayor `QP′Y` y `QP′C`: 51 + `QpBdOffset` de 14 bits (36) (UIT-T H.264 08/2024, ecuaciones 7-4 y 7-38).
pub const QP_PRIMA_MAX: u8 = crust_h264_common::transform::QP_PRIMA_MAX;

/// Desplazamiento base sumado a `pic_init_qp_minus26` en el PPS (UIT-T H.264 cláusula 7.4.2.2).
pub const QP_BASE_PPS: i32 = 26;

/// Valor de muestra neutra en vídeo de 8 bits por componente (`2^(BitDepth - 1)`, UIT-T H.264 cláusula 8.3).
pub const MUESTRA_NEUTRA_8BIT: u8 = 128;

/// Bits por muestra de un flujo de 8 bits (`BitDepthY` y `BitDepthC` con `bit_depth_*_minus8` = 0).
pub const BITS_POR_MUESTRA_8: u8 = 8;

/// `ChromaArrayType` de un flujo monocromo, 4:0:0 (cláusula 7.4.2.1.1).
pub const CHROMA_ARRAY_TYPE_MONOCROMO: u8 = 0;

/// `ChromaArrayType` de un flujo 4:2:0 (cláusula 7.4.2.1.1).
pub const CHROMA_ARRAY_TYPE_420: u8 = 1;

/// `ChromaArrayType` de un flujo 4:2:2 (cláusula 7.4.2.1.1).
pub const CHROMA_ARRAY_TYPE_422: u8 = 2;

/// `MbHeightC` en 4:2:0 (tabla 6-1): filas de croma de un macrobloque.
pub const ALTO_CROMA_MB_420: usize = 8;

/// `MbHeightC` en 4:2:2 (tabla 6-1): filas de croma de un macrobloque.
pub const ALTO_CROMA_MB_422: usize = 16;

/// Filas de luma de un macrobloque.
pub const ALTO_LUMA_MB: usize = 16;

/// Geometría vertical de la croma en la compensación de movimiento: `MbHeightC` y el alto del
/// plano. En 4:2:0 (y en monocromo, con planos neutros) la croma tiene la mitad de filas que la
/// luma; en 4:2:2, las mismas (tabla 6-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeomCroma {
    /// `MbHeightC`: 8 o 16.
    pub mbhc: usize,
    /// Filas del plano de croma.
    pub cch: usize,
    /// Paridad de la imagen actual cuando es un campo con `ChromaArrayType` 1: solo entonces
    /// el vector de croma lleva el desplazamiento de la tabla 8-10.
    pub(crate) campo_420: Option<crate::almacen::Estructura>,
}

/// Desplazamiento vertical del vector de croma de un campo, en octavos de muestra de croma
/// (tabla 8-10): ±2 cuando la referencia es un campo de paridad opuesta a la del actual.
pub(crate) const DESPLAZAMIENTO_CROMA_CAMPO: i32 = 2;

/// Lo que la tabla 8-10 suma a `mvLX[1]` para obtener `mvCLX[1]`. La referencia es la de
/// `refIdxLX` y `actual`, el campo que se decodifica:
/// - referencia superior y actual inferior: +2;
/// - referencia inferior y actual superior: −2;
/// - en los demás casos, 0.
pub(crate) const fn desplazamiento_croma_de_campo(
    referencia: crate::almacen::Estructura,
    actual: crate::almacen::Estructura,
) -> i32 {
    use crate::almacen::Estructura::{Inferior, Superior};
    match (referencia, actual) {
        (Superior, Inferior) => DESPLAZAMIENTO_CROMA_CAMPO,
        (Inferior, Superior) => -DESPLAZAMIENTO_CROMA_CAMPO,
        _ => 0,
    }
}

impl GeomCroma {
    /// [`Self::mvy`] de un vector que apunta a una referencia de estructura `referencia`, con
    /// el desplazamiento de la tabla 8-10 si la imagen actual es un campo 4:2:0 (cláusula 8.4.1.4).
    #[inline]
    pub(crate) fn mvy_de_ref(self, mvy: i32, referencia: crate::almacen::Estructura) -> i32 {
        match self.campo_420 {
            Some(actual) => self.mvy(mvy) + desplazamiento_croma_de_campo(referencia, actual),
            None => self.mvy(mvy),
        }
    }

    /// La fila de croma de la fila de luma `y_luma`: `y_luma / SubHeightC`.
    #[must_use]
    pub const fn y(self, y_luma: usize) -> usize {
        y_luma * self.mbhc / ALTO_LUMA_MB
    }

    /// La componente vertical del vector de croma en octavos de muestra, a partir de la de luma
    /// en cuartos (`mvCLX[1] = mvLX[1]`, cláusula 8.4.1.4). En 4:2:0 las dos cifras coinciden (8-228 y
    /// 8-230). En 4:2:2, `yIntC` suma `mvCLX[1] >> 2` e `yFracC = (mvCLX[1] & 3) << 1` (8-232 y
    /// 8-234): es lo mismo que pasar `2 · mvLX[1]` a la interpolación en octavos.
    #[must_use]
    pub const fn mvy(self, mvy: i32) -> i32 {
        if self.mbhc == ALTO_CROMA_MB_422 {
            mvy * 2
        } else {
            mvy
        }
    }
}

/// `MbWidthC` en 4:2:0 y 4:2:2 (tabla 6-1): columnas de croma de un macrobloque.
pub const ANCHO_CROMA_MB: usize = 8;

/// Bloques 4×4 de croma por componente en 4:2:2 (`4 · NumC8x8`, cláusula 7.3.5.3): el máximo de los
/// formatos que se decodifican (4 en 4:2:0).
pub const BLOQUES_CROMA_MAX: usize = 8;

/// Muestras de croma por componente de un macrobloque 4:2:2 (8 × 16): el máximo de los formatos
/// que se decodifican. Los búferes de predicción de croma tienen este tamaño; en 4:2:0 se usan las
/// 64 primeras (8 filas de 8, la misma disposición).
pub const MB_CROMA_MUESTRAS_MAX: usize = ANCHO_CROMA_MB * ALTO_CROMA_MB_422;

/// Predicción de croma de un macrobloque, `[Cb, Cr]`, en filas de 8 muestras: 8 filas (64
/// muestras) en 4:2:0 y 16 (128) en 4:2:2.
pub type PredCroma<M> = [[M; MB_CROMA_MUESTRAS_MAX]; 2];

/// Coeficientes DC de croma de un macrobloque, `[Cb, Cr]`: `ChromaDCLevel` en orden de lectura
/// (4 en 4:2:0, 8 en 4:2:2) o, tras escalar, `dcC` por `chroma4x4BlkIdx`.
pub type DcCroma = [[i32; BLOQUES_CROMA_MAX]; 2];

/// Coeficientes AC de croma de un macrobloque, `[Cb, Cr][chroma4x4BlkIdx]`, 16 por bloque.
pub type AcCroma = [[[i32; SUBBLOQUE_4X4_COEFS]; BLOQUES_CROMA_MAX]; 2];

/// Conteos de coeficientes de un macrobloque: luma 0..16 (orden z), Cb `16 + blk` y Cr
/// `24 + blk`, con `blk = chroma4x4BlkIdx` (ver [`indice_nnz_croma`]).
pub const NNZ_POR_MB: usize = 16 + 2 * BLOQUES_CROMA_MAX;

/// Índice en los conteos de un macrobloque del bloque de croma `blk` del componente `c` (0 Cb,
/// 1 Cr).
#[must_use]
pub const fn indice_nnz_croma(c: usize, blk: usize) -> usize {
    16 + c * BLOQUES_CROMA_MAX + blk
}

/// Posiciones de la caché de conteos AC de croma CAVLC por componente: 3 columnas (vecino
/// izquierdo y los 2 bloques) y hasta 5 filas (vecino de arriba y los 4 bloques de 4:2:2).
pub const TAM_CACHE_NNZ_CROMA: usize = 3 * (1 + BLOQUES_CROMA_MAX / 2);

/// Centinela en las cachés `nnz_l_cache` y `nnz_c_cache` que marca un bloque vecino como no disponible.
///
/// Se elige `0x80` (128) porque cualquier conteo válido de coeficientes en un sub-bloque 4×4 está en `0..=16`,
/// permitiendo comprobar disponibilidad de ambos vecinos sin ramificaciones (`left + top < 0x80`).
pub const NNZ_NO_DISPONIBLE: u8 = 0x80;

/// Máscara para extraer el conteo válido de coeficientes del único vecino disponible cuando el otro vale [`NNZ_NO_DISPONIBLE`].
pub const NNZ_MASCARA_VECINO_UNICO: i32 = (NNZ_NO_DISPONIBLE as i32) - 1;

/// Centinela de categoría de macrobloque vecino no disponible en la rejilla CABAC `sc_cat`.
pub const CATEGORIA_MB_NO_DISPONIBLE: u8 = 255;

/// Valor inicial del registro de rango aritmético `codIRange` al iniciar o reiniciar el motor CABAC (UIT-T H.264 cláusula 9.3.1.2).
pub const CABAC_RANGO_INICIAL: u32 = 510;

/// Rango mínimo de `codIRange` tras la renormalización aritmética `RenormD` (UIT-T H.264 cláusula 9.3.3.2.2).
pub const CABAC_RANGO_MIN_RENORM: u32 = 256;

/// Bits iniciales leídos del flujo para poblar `codIOffset` al arrancar el motor CABAC (UIT-T H.264 cláusula 9.3.1.2).
pub const CABAC_BITS_OFFSET_INICIAL: u8 = 9;

/// Total de modelos de contexto adaptativos definidos por la norma CABAC (UIT-T H.264 Tabla 9-11).
pub const CABAC_MODELOS_NORMA: usize = crust_h264_common::cabac_tables::NUM_CTX_NORMA;

/// Capacidad del vector de contextos CABAC: potencia de dos para indexar con la máscara `& 1023`.
pub const CABAC_NUM_CONTEXTOS: usize = 1024;

/// Máscara de índice de contexto CABAC (`CABAC_NUM_CONTEXTOS - 1`).
pub const CABAC_MASCARA_CONTEXTO: usize = CABAC_NUM_CONTEXTOS - 1;

/// Número de estados empaquetados (`state * 2 + mps`, `0..128`) en la tabla de transiciones CABAC.
pub const CABAC_ESTADOS_EMPAQUETADOS: usize = 128;

/// Número máximo de operaciones `memory_management_control_operation` admitidas en una cabecera de corte.
pub const MAX_OPERACIONES_MMCO: usize = 128;

/// Capacidad máxima de planos Y/U/V retenidos en `plane_pool` para reutilización de memoria (6 fotogramas × 3 planos).
pub const MAX_PLANOS_POOL: usize = 18;

/// Tabla de orden inverso de escaneo en zig-zag 8×8 para tramas progresivas (UIT-T H.264 cláusula 8.5.6).
///
/// Nota documental de fuentes (cláusula 2.5): el orden de escaneo 8×8 está especificado en el proceso cláusula 8.5.6
/// de la norma UIT-T H.264 (en distintas ediciones de la norma se referencia como Tabla 8-13 o Tabla 8-14;
/// la numeración unívoca de la tabla entre ediciones queda registrada como: **No comprobado**).
pub const ZIGZAG_8X8: [usize; BLOQUE_8X8_COEFS] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Reordena los coeficientes de un bloque 8×8 desde orden zig-zag a raster (UIT-T H.264 cláusula 8.5.6).
#[must_use]
#[inline]
pub fn desescanear_8x8(scan: &[i32; BLOQUE_8X8_COEFS]) -> [i32; BLOQUE_8X8_COEFS] {
    let mut out = [0i32; BLOQUE_8X8_COEFS];
    for k in 0..BLOQUE_8X8_COEFS {
        out[ZIGZAG_8X8[k]] = scan[k];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabla_8_10_desplaza_la_croma_entre_campos_de_paridad_opuesta() {
        use crate::almacen::Estructura::{Cuadro, Inferior, Superior};
        // : referencia superior y campo actual inferior, +2; al revés, −2.
        assert_eq!(desplazamiento_croma_de_campo(Superior, Inferior), 2);
        assert_eq!(desplazamiento_croma_de_campo(Inferior, Superior), -2);
        assert_eq!(desplazamiento_croma_de_campo(Superior, Superior), 0);
        assert_eq!(desplazamiento_croma_de_campo(Inferior, Inferior), 0);
        let geom = |campo_420| GeomCroma {
            mbhc: ALTO_CROMA_MB_420,
            cch: 8,
            campo_420,
        };
        assert_eq!(geom(Some(Inferior)).mvy_de_ref(5, Superior), 7);
        assert_eq!(geom(Some(Superior)).mvy_de_ref(5, Inferior), 3);
        // Un cuadro (o un campo que no es 4:2:0) no desplaza nada.
        assert_eq!(geom(None).mvy_de_ref(5, Superior), 5);
        assert_eq!(geom(None).mvy_de_ref(5, Cuadro), 5);
    }

    #[test]
    fn desescanear_8x8_posicion_cero_permanece_en_cero() {
        let mut scan = [0i32; 64];
        scan[0] = 42;
        let raster = desescanear_8x8(&scan);
        assert_eq!(raster[0], 42);
    }

    #[test]
    fn desescanear_8x8_posicion_final_permanece_al_final() {
        let mut scan = [0i32; 64];
        scan[63] = 99;
        let raster = desescanear_8x8(&scan);
        assert_eq!(raster[63], 99);
    }

    #[test]
    fn desescanear_8x8_recorre_todas_las_posiciones_exactas() {
        let mut scan = [0i32; 64];
        for (i, v) in scan.iter_mut().enumerate() {
            *v = i32::try_from(i).unwrap_or(0);
        }
        let raster = desescanear_8x8(&scan);
        for k in 0..64 {
            let esperado = i32::try_from(k).unwrap_or(0);
            assert_eq!(raster[ZIGZAG_8X8[k]], esperado);
        }
    }
}
