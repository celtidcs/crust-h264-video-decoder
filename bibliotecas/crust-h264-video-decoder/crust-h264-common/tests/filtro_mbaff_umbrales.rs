//! Barreras de los umbrales del filtro de desbloqueo MBAFF (UIT-T H.264 V15, 08/2024, cláusula 8.7.2.2).
//!
//! Cada caso filtra un cuadro MBAFF pequeño de macrobloques intra de cuadro y exige, muestra a
//! muestra, el resultado calculado a mano desde la norma UIT-T H.264 (08/2024):
//! - qPav redondea hacia arriba (8-453, l. 14754);
//! - indexB usa FilterOffsetB y no FilterOffsetA (8-454 y 8-455, l. 14763-14765);
//! - el QPc de Cr sale de `second_chroma_qp_index_offset` y el de Cb de
//!   `chroma_qp_index_offset` (8-309 a 8-311, l. 13151-13159, y cláusula 8.7.2, l. 14595-14600);
//! - con `transform_size_8x8_flag` solo se filtra el borde interno 8 de luma (cláusula 8.7, l. 14229).
//!
//! Tablas: α y β de la tabla 8-16 (l. 14785-14797), tC0 de la tabla 8-17 (l. 14817-14831) y QPc de
//! la tabla 8-15 (l. 13164-13172). Filtrado: 8-460 (l. 14779), 8-463 a 8-475 (l. 14834-14875) y
//! 8-476 a 8-489 (l. 14877-14931).

use crust_h264_common::deblock::mbaff::{
    filtrar_cuadro_mbaff, FuenteMbaff, MbMbaff, ModoFiltroCorte, MovimientoBloque, PlanosMbaff,
};
use crust_h264_common::deblock::{
    AltoCromaMb, DesplazamientosFiltro, DesplazamientosQpCroma, Profundidades,
};
use crust_h264_common::FueraDeRango;

/// Lado de un macrobloque de luma (tabla 6-1).
const LADO_MB: usize = 16;
/// Lado de un macrobloque de croma 4:2:0 (tabla 6-1: `MbWidthC` = `MbHeightC` = 8).
const LADO_MB_CROMA: usize = 8;
/// Lado de un bloque 4×4: separación de los bordes internos de luma (cláusula 8.7).
const LADO_BLOQUE: usize = 4;
/// Columnas de p0 y q0 del borde vertical entre los dos pares, en luma y en croma 4:2:0.
const P0_LUMA: usize = LADO_MB - 1;
const Q0_LUMA: usize = LADO_MB;
const P0_CROMA_X: usize = LADO_MB_CROMA - 1;
const Q0_CROMA_X: usize = LADO_MB_CROMA;
/// Ancho del cuadro en macrobloques: dos pares, uno junto a otro.
const DOS_PARES: usize = 2;
/// Alto del cuadro en macrobloques: una fila de pares (dos macrobloques).
const UNA_FILA_DE_PARES: usize = 2;

/// Cuadro de prueba: un macrobloque por dirección (cláusula 6.4.10: `2 · par + mitad`), todos intra, así
/// que `bS` no consulta coeficientes ni movimiento (cláusula 8.7.2.1).
struct Cuadro {
    mbs: Vec<Option<MbMbaff>>,
}

impl FuenteMbaff for Cuadro {
    type Id = u32;
    fn mb(&self, addr: usize) -> Result<Option<MbMbaff>, FueraDeRango> {
        self.mbs.get(addr).copied().ok_or(FueraDeRango("mb"))
    }
    fn coeficientes(&self, _: usize, _: usize) -> Result<bool, FueraDeRango> {
        Ok(false)
    }
    fn movimiento(&self, _: usize, _: usize) -> Result<MovimientoBloque<u32>, FueraDeRango> {
        Ok(MovimientoBloque {
            refs: [Some(0), None],
            mv: [(0, 0), (0, 0)],
        })
    }
}

/// Macrobloque intra de cuadro con el filtro activo.
fn intra(qp_prima: u8, t8: bool, desplazamientos: DesplazamientosFiltro) -> MbMbaff {
    MbMbaff {
        campo: false,
        intra: true,
        t8,
        qp_prima,
        corte: 0,
        filtro: ModoFiltroCorte::Activo,
        desplazamientos,
    }
}

/// Plano de `ancho` × `alto` muestras con `valor(x)` en la columna `x` de todas las filas.
fn por_columnas(ancho: usize, alto: usize, valor: impl Fn(usize) -> u8) -> Vec<u8> {
    (0..alto).flat_map(|_| (0..ancho).map(&valor)).collect()
}

/// Filtra un cuadro de `pares` pares de cuadro en una fila: el par `i` tiene sus dos macrobloques
/// con QP′Y `qp[i]`, `t8` y `desplazamientos`.
fn filtrar(
    qp: &[u8],
    t8: bool,
    desplazamientos: DesplazamientosFiltro,
    planos: (&mut [u8], &mut [u8], &mut [u8]),
    croma: DesplazamientosQpCroma,
) {
    let cuadro = Cuadro {
        mbs: qp
            .iter()
            .flat_map(|&q| [intra(q, t8, desplazamientos); 2])
            .map(Some)
            .collect(),
    };
    let (y, u, v) = planos;
    filtrar_cuadro_mbaff(
        PlanosMbaff {
            y,
            u,
            v,
            mb_w: qp.len(),
            mb_h: UNA_FILA_DE_PARES,
            alto_croma: AltoCromaMb::Ocho,
            profundidades: Profundidades::OCHO,
        },
        &cuadro,
        croma,
    )
    .expect("filtrar el cuadro MBAFF");
}

/// Exige `esperado(x)` en cada columna `x` de todas las filas de un plano de `ancho` muestras.
fn exigir_columnas(plano: &[u8], ancho: usize, esperado: impl Fn(usize) -> u8, que: &str) {
    for (i, &m) in plano.iter().enumerate() {
        let (x, y) = (i % ancho, i / ancho);
        assert_eq!(m, esperado(x), "{que} en ({x}, {y})");
    }
}

// ---------------------------------------------------------------------------------------------
// qPav (8-453)
// ---------------------------------------------------------------------------------------------

/// QP′Y del par izquierdo y del derecho: qPav = (40 + 41 + 1) >> 1 = 41.
const QP_IZQUIERDO_QPAV: u8 = 40;
const QP_DERECHO_QPAV: u8 = 41;
/// Luma a cada lado del borde entre pares: salto de 85, menor que α(41) = 90 y no menor que
/// α(40) = 80 (tabla 8-16).
const LUMA_IZQUIERDA_QPAV: u8 = 60;
const LUMA_DERECHA_QPAV: u8 = 145;
/// Con bS 4 (borde de macrobloque intra entre MB de cuadro, cláusula 8.7.2.1) y |p0 − q0| = 85 no menor
/// que (α >> 2) + 2 = 24, 8-480 y 8-487: p0′ = (2·60 + 60 + 145 + 2) >> 2 = 81 y
/// q0′ = (2·145 + 145 + 60 + 2) >> 2 = 124. p1, p2, q1 y q2 no cambian.
const P0_QPAV: u8 = 81;
const Q0_QPAV: u8 = 124;

/// R19 de una revisión: 8-453 redondea hacia arriba. Con qPav 40 (sin el `+ 1`) el borde no se
/// filtraría (85 ≥ α(40) = 80).
#[test]
fn qpav_del_filtro_mbaff_redondea_hacia_arriba() {
    let ancho = DOS_PARES * LADO_MB;
    let alto = UNA_FILA_DE_PARES * LADO_MB;
    let antes = |x: usize| {
        if x < LADO_MB {
            LUMA_IZQUIERDA_QPAV
        } else {
            LUMA_DERECHA_QPAV
        }
    };
    let mut y = por_columnas(ancho, alto, antes);
    filtrar(
        &[QP_IZQUIERDO_QPAV, QP_DERECHO_QPAV],
        false,
        DesplazamientosFiltro::CERO,
        (&mut y, &mut [], &mut []),
        DesplazamientosQpCroma::default(),
    );
    let esperado = |x: usize| match x {
        P0_LUMA => P0_QPAV,
        Q0_LUMA => Q0_QPAV,
        x => antes(x),
    };
    exigir_columnas(&y, ancho, esperado, "luma");
}

// ---------------------------------------------------------------------------------------------
// indexB (8-455)
// ---------------------------------------------------------------------------------------------

/// QP′Y de todos los macrobloques del caso de indexB.
const QP_INDICE_B: u8 = 30;
/// Un desplazamiento del filtro de 12 (el máximo, cláusula 7.4.3: `*_offset_div2` = 6) y otro de 0.
const DESPLAZAMIENTO_MAXIMO: i32 = 12;
/// Columnas 0-14 a 90, la 15 (p0 del borde entre pares) a 100 y las 16-31 a 110:
/// |p0 − q0| = 10 < α(30) = 25 y |p1 − p0| = 10, que queda por debajo de β(42) = 14 y no de
/// β(30) = 8 (tabla 8-16).
const LUMA_FONDO_IZQUIERDO: u8 = 90;
const LUMA_P0_INDICE_B: u8 = 100;
const LUMA_DERECHA_INDICE_B: u8 = 110;
/// Con indexB = 30 + 12 = 42 se filtra con bS 4; ap = 10 < 14 pero |p0 − q0| = 10 no es menor que
/// (25 >> 2) + 2 = 8, así que 8-480 y 8-487: p0′ = (2·90 + 100 + 110 + 2) >> 2 = 98 y
/// q0′ = (2·110 + 110 + 90 + 2) >> 2 = 105.
const P0_INDICE_B: u8 = 98;
const Q0_INDICE_B: u8 = 105;

/// Luma del caso de indexB antes de filtrar, por columna.
fn luma_indice_b(x: usize) -> u8 {
    match x {
        P0_LUMA => LUMA_P0_INDICE_B,
        x if x < P0_LUMA => LUMA_FONDO_IZQUIERDO,
        _ => LUMA_DERECHA_INDICE_B,
    }
}

/// Filtra la luma del caso de indexB con (FilterOffsetA, FilterOffsetB) = `(a, b)`.
fn filtrar_indice_b(a: i32, b: i32) -> Vec<u8> {
    let mut y = por_columnas(
        DOS_PARES * LADO_MB,
        UNA_FILA_DE_PARES * LADO_MB,
        luma_indice_b,
    );
    filtrar(
        &[QP_INDICE_B, QP_INDICE_B],
        false,
        DesplazamientosFiltro::nuevo(a, b).expect("desplazamientos en [-12, 12]"),
        (&mut y, &mut [], &mut []),
        DesplazamientosQpCroma::default(),
    );
    y
}

/// R23 de una revisión: indexB = Clip3(0, 51, qPav + FilterOffsetB) (8-455). Con FilterOffsetB 12
/// y FilterOffsetA 0, β = β(42) = 14 y el borde se filtra; con FilterOffsetA 12 y FilterOffsetB 0,
/// β = β(30) = 8 y no se filtra. Tomar FilterOffsetA para indexB da justo lo contrario.
#[test]
fn index_b_del_filtro_mbaff_usa_filter_offset_b() {
    let ancho = DOS_PARES * LADO_MB;
    let con_b = filtrar_indice_b(0, DESPLAZAMIENTO_MAXIMO);
    let esperado = |x: usize| match x {
        P0_LUMA => P0_INDICE_B,
        Q0_LUMA => Q0_INDICE_B,
        x => luma_indice_b(x),
    };
    exigir_columnas(&con_b, ancho, esperado, "luma con FilterOffsetB 12");
    let con_a = filtrar_indice_b(DESPLAZAMIENTO_MAXIMO, 0);
    exigir_columnas(&con_a, ancho, luma_indice_b, "luma con FilterOffsetA 12");
}

// ---------------------------------------------------------------------------------------------
// QPc de Cb y de Cr (8-309 a 8-311)
// ---------------------------------------------------------------------------------------------

/// QP′Y de todos los macrobloques del caso de croma.
const QP_CROMA: u8 = 30;
/// Desplazamiento de croma que no deja filtrar: qPI = 30 − 12 = 18, QPc 18 (tabla 8-15), α(18) = 5.
const DESPLAZAMIENTO_SIN_FILTRO: i32 = -12;
/// Desplazamiento de croma que filtra: qPI = 30 + 12 = 42, QPc 37 (tabla 8-15), α(37) = 56 y
/// β(37) = 11.
const DESPLAZAMIENTO_CON_FILTRO: i32 = 12;
/// Croma a cada lado del borde entre pares: salto de 20, no menor que 5 y menor que 56.
const CROMA_IZQUIERDA: u8 = 100;
const CROMA_DERECHA: u8 = 120;
/// Luma plana: ningún borde de luma cambia.
const LUMA_PLANA: u8 = 128;
/// Con bS 4 y chromaStyleFilteringFlag 1, 8-480 y 8-487: p0′ = (2·100 + 100 + 120 + 2) >> 2 = 105
/// y q0′ = (2·120 + 120 + 100 + 2) >> 2 = 115.
const P0_CROMA: u8 = 105;
const Q0_CROMA: u8 = 115;

/// Croma del caso antes de filtrar, por columna.
fn croma_antes(x: usize) -> u8 {
    if x < LADO_MB_CROMA {
        CROMA_IZQUIERDA
    } else {
        CROMA_DERECHA
    }
}

/// Croma del caso después de filtrar el borde entre pares.
fn croma_filtrada(x: usize) -> u8 {
    match x {
        P0_CROMA_X => P0_CROMA,
        Q0_CROMA_X => Q0_CROMA,
        x => croma_antes(x),
    }
}

/// Filtra el caso de croma con `chroma_qp_index_offset` `cb` y `second_chroma_qp_index_offset`
/// `cr`, y devuelve Cb y Cr.
fn filtrar_croma(cb: i32, cr: i32) -> (Vec<u8>, Vec<u8>) {
    let ancho_croma = DOS_PARES * LADO_MB_CROMA;
    let alto_croma = UNA_FILA_DE_PARES * LADO_MB_CROMA;
    let mut y = vec![LUMA_PLANA; DOS_PARES * LADO_MB * UNA_FILA_DE_PARES * LADO_MB];
    let mut u = por_columnas(ancho_croma, alto_croma, croma_antes);
    let mut v = u.clone();
    filtrar(
        &[QP_CROMA, QP_CROMA],
        false,
        DesplazamientosFiltro::CERO,
        (&mut y, &mut u, &mut v),
        DesplazamientosQpCroma {
            cb,
            cr,
            qp_bd_luma: 0,
            qp_bd_croma: 0,
        },
    );
    assert!(
        y.iter().all(|&m| m == LUMA_PLANA),
        "la luma plana no cambia"
    );
    (u, v)
}

/// R20 de una revisión: el QPc de Cr sale de `second_chroma_qp_index_offset` (8-310) y el de Cb
/// de `chroma_qp_index_offset` (8-309). Con desplazamientos distintos, solo se filtra la
/// componente cuyo desplazamiento da un α mayor que el salto.
#[test]
fn el_filtro_mbaff_toma_el_desplazamiento_de_croma_de_cada_componente() {
    let ancho_croma = DOS_PARES * LADO_MB_CROMA;
    let (u, v) = filtrar_croma(DESPLAZAMIENTO_SIN_FILTRO, DESPLAZAMIENTO_CON_FILTRO);
    exigir_columnas(&u, ancho_croma, croma_antes, "Cb con desplazamiento -12");
    exigir_columnas(&v, ancho_croma, croma_filtrada, "Cr con desplazamiento 12");
    let (u, v) = filtrar_croma(DESPLAZAMIENTO_CON_FILTRO, DESPLAZAMIENTO_SIN_FILTRO);
    exigir_columnas(&u, ancho_croma, croma_filtrada, "Cb con desplazamiento 12");
    exigir_columnas(&v, ancho_croma, croma_antes, "Cr con desplazamiento -12");
}

// ---------------------------------------------------------------------------------------------
// Bordes internos con transformada 8×8 (cláusula 8.7)
// ---------------------------------------------------------------------------------------------

/// QP′Y del caso 8×8: α(40) = 80, β(40) = 13 y tC0(40, bS 3) = 7 (tablas 8-16 y 8-17).
const QP_8X8: u8 = 40;
/// Luma por grupos de cuatro columnas: 50, 60, 70 y 80. Hay un salto de 10 en cada borde interno
/// vertical (4, 8 y 12); los tres se filtrarían sin la transformada 8×8.
const LUMA_8X8: [u8; 4] = [50, 60, 70, 80];
/// Borde 8 con bS 3 (borde interno de un MB intra), 8-463 a 8-473: ap = aq = 0, tC = 7 + 2 = 9;
/// Δ = Clip3(−9, 9, ((70 − 60)·4 + (60 − 70) + 4) >> 3) = 4, p0′ = 64 y q0′ = 66;
/// p1′ = 60 + Clip3(−7, 7, (60 + 65 − 120) >> 1) = 62 y q1′ = 70 + Clip3(−7, 7, (70 + 65 − 140) >> 1)
/// = 67 (−5 >> 1 = −3). Los bordes 4 y 12 no se tocan.
const LUMA_8X8_FILTRADA: [u8; LADO_MB] = [
    50, 50, 50, 50, 60, 60, 62, 64, 66, 67, 70, 70, 80, 80, 80, 80,
];

/// R21 de una revisión: con `transform_size_8x8_flag` 1 solo se filtra el borde interno 8 de
/// luma (cláusula 8.7, l. 14229); los bordes 4 y 12 quedan como estaban.
#[test]
fn con_transformada_8x8_el_filtro_mbaff_solo_filtra_el_borde_interno_8() {
    let por_grupo = |x: usize| LUMA_8X8[x / LADO_BLOQUE];
    let mut y = por_columnas(LADO_MB, UNA_FILA_DE_PARES * LADO_MB, por_grupo);
    filtrar(
        &[QP_8X8],
        true,
        DesplazamientosFiltro::CERO,
        (&mut y, &mut [], &mut []),
        DesplazamientosQpCroma::default(),
    );
    exigir_columnas(&y, LADO_MB, |x| LUMA_8X8_FILTRADA[x], "luma 8x8");
}
