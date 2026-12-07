//! Barrera (a): el filtro de croma usa el QPc de cada componente (UIT-T H.264
//! cláusula 8.7.2.2), con `chroma_qp_index_offset` para Cb y `second_chroma_qp_index_offset` para Cr.
//! Antes, Cr se filtraba con el desplazamiento de Cb (fallo corregido en la 0.2.0).
use super::*;

/// QPy de los dos macrobloques. Con desplazamiento 0, QPc = 20 e `indexA` 20 da α = 7
/// (tabla 8-16). Con +12, qPI = 32 da QPc = 31 (tabla 8-15) e `indexA` 31 da α = 28.
const QP: u8 = 20;
/// Desplazamiento que abre el filtro en la prueba.
const DESPLAZAMIENTO_GRANDE: i32 = 12;
/// Valor de croma a la izquierda del borde vertical `x = 8` (borde izquierdo del macrobloque 1).
const IZQUIERDA: u8 = 100;
/// Salto de croma en ese borde: no se filtra con α = 7 y sí con α = 28.
const SALTO: u8 = 20;
/// Con bS = 4 (borde de macrobloque intra) y p1 = p0 = 100, q0 = q1 = 120, el filtro fuerte de
/// croma (cláusula 8.7.2.4) da p0' = (2·p1 + p0 + q1 + 2) >> 2 = 105 y q0' = (2·q1 + q0 + p1 + 2) >> 2 = 115.
const P0_FILTRADO: u8 = 105;
/// Ver `P0_FILTRADO`.
const Q0_FILTRADO: u8 = 115;

/// Filtra una imagen de 2×1 macrobloques intra, luma plana y un salto de croma en `x = 8` en los
/// dos planos, con los desplazamientos de QP de croma `desplazamientos`. Devuelve `(u, v)`.
fn filtrar(desplazamientos: DesplazamientosQpCroma) -> (Vec<u8>, Vec<u8>) {
    let (mb_w, mb_h) = (2, 1);
    let mut y = vec![128u8; 16 * 32];
    let croma = || -> Vec<u8> {
        (0..8 * 16)
            .map(|i| {
                if i % 16 < 8 {
                    IZQUIERDA
                } else {
                    IZQUIERDA + SALTO
                }
            })
            .collect()
    };
    let (mut u, mut v) = (croma(), croma());
    let bs = [intra_mb_bs(0, 0), intra_mb_bs(1, 0)];
    let par = DesplazamientosFiltro::nuevo(0, 0).expect("par en rango");
    let info = BlockInfo {
        inter: &[],
        nnz: &[],
        mv: &[],
        ref_id: &[],
        mv1: &[],
        ref_id1: &[],
        w4: mb_w * 4,
        t8x8: &[],
        bs: &bs,
        poc0: &[],
        poc1: &[],
        kind: &[],
        desplazamientos: &[par, par],
    };
    filter_frame_rows(
        &mut y,
        &mut u,
        &mut v,
        mb_w,
        mb_h,
        0..mb_h,
        &[QP; 2],
        desplazamientos,
        &info,
    )
    .expect("filtrar");
    (u, v)
}

/// Cierto si todas las filas del plano tienen el borde `x = 8` sin filtrar.
fn borde_intacto(plano: &[u8]) -> bool {
    plano
        .chunks(16)
        .all(|f| f[7] == IZQUIERDA && f[8] == IZQUIERDA + SALTO)
}

/// Cierto si todas las filas del plano tienen el borde `x = 8` filtrado con el filtro fuerte.
fn borde_filtrado(plano: &[u8]) -> bool {
    plano
        .chunks(16)
        .all(|f| f[7] == P0_FILTRADO && f[8] == Q0_FILTRADO)
}

#[test]
fn calibracion_mismo_desplazamiento_mismo_resultado() {
    let (u, v) = filtrar(DesplazamientosQpCroma::iguales(0));
    assert!(borde_intacto(&u) && borde_intacto(&v));
    let (u, v) = filtrar(DesplazamientosQpCroma::iguales(DESPLAZAMIENTO_GRANDE));
    assert!(borde_filtrado(&u) && borde_filtrado(&v));
}

#[test]
fn cr_se_filtra_con_su_propio_desplazamiento() {
    let (u, v) = filtrar(DesplazamientosQpCroma {
        cb: 0,
        cr: DESPLAZAMIENTO_GRANDE,
        ..DesplazamientosQpCroma::default()
    });
    assert!(borde_intacto(&u), "Cb debe usar chroma_qp_index_offset = 0");
    assert!(
        borde_filtrado(&v),
        "Cr debe usar second_chroma_qp_index_offset = +12"
    );
}

#[test]
fn cb_se_filtra_con_su_propio_desplazamiento() {
    let (u, v) = filtrar(DesplazamientosQpCroma {
        cb: DESPLAZAMIENTO_GRANDE,
        cr: 0,
        ..DesplazamientosQpCroma::default()
    });
    assert!(
        borde_filtrado(&u),
        "Cb debe usar chroma_qp_index_offset = +12"
    );
    assert!(
        borde_intacto(&v),
        "Cr debe usar second_chroma_qp_index_offset = 0"
    );
}
