//! Casos de la tabla 6-4 calculados para un centro con los cuatro pares vecinos.

use super::{GeometriaMbaff, MapaParesMbaff, MitadPar, ModoPar, PlanoMb, PosicionPar};
use std::num::NonZeroUsize;

use ModoPar::{Campo, Cuadro};

// Los pares de una imagen 3×3 se numeran en raster. Para el par central (4),
// A/B/C/D empiezan respectivamente en las direcciones 6/2/4/0.
const SUPERIOR: usize = 8;
const INFERIOR: usize = 9;

fn centro() -> GeometriaMbaff {
    let tres = NonZeroUsize::new(3).unwrap();
    GeometriaMbaff::nueva(tres, tres).unwrap()
}

#[test]
fn el_modo_definitivo_se_publica_para_las_dos_mitades() {
    let mut pares = MapaParesMbaff::nuevo(centro()).unwrap();
    assert_eq!(pares.modo_de_mb(SUPERIOR), None);
    assert_eq!(pares.modo_de_mb(INFERIOR), None);
    assert!(pares.fijar_modo(INFERIOR, Cuadro).is_err());
    assert!(pares.fijar_modo(18, Cuadro).is_err());
    pares.fijar_modo(SUPERIOR, Campo).unwrap();
    assert!(pares.fijar_modo(SUPERIOR, Cuadro).is_err());
    assert_eq!(pares.modo_de_mb(SUPERIOR), Some(Campo));
    assert_eq!(pares.modo_de_mb(INFERIOR), Some(Campo));
    assert_eq!(pares.modo_de_mb(6), None);
    assert_eq!(pares.modo_de_mb(18), None);
}

#[test]
fn region_de_muestras_separa_mitades_contiguas_y_filas_alternas() {
    let g = centro();
    for (plano, x, y_superior, y_inferior_cuadro) in [
        (PlanoMb::Completo, 16, 32, 48),
        (PlanoMb::Croma420, 8, 16, 24),
        (PlanoMb::Croma422, 8, 32, 48),
    ] {
        for (dir, modo, y, paso) in [
            (SUPERIOR, Cuadro, y_superior, 1),
            (INFERIOR, Cuadro, y_inferior_cuadro, 1),
            (SUPERIOR, Campo, y_superior, 2),
            (INFERIOR, Campo, y_superior + 1, 2),
        ] {
            let region = g.region(dir, modo, plano).unwrap();
            assert_eq!(region.origen(), (x, y));
            assert_eq!(region.paso_filas().get(), paso);
        }
    }
    assert!(g.region(18, Campo, PlanoMb::Completo).is_none());
}

#[test]
fn la_casilla_del_estado_es_independiente_del_modo() {
    let g = centro();
    assert_eq!(g.casilla(SUPERIOR), Some((1, 2)));
    assert_eq!(g.casilla(INFERIOR), Some((1, 3)));
    assert_eq!(g.casilla(18), None);
}

#[test]
fn direccion_separa_indice_mitad_y_modo() {
    // H.264 cláusula 6.4.1, líneas 3120–3137. JM mb_access.c:201–206.
    let g = centro();
    let resolver = |superior| (superior == SUPERIOR).then_some(Campo);
    let arriba = g.ubicacion(SUPERIOR, resolver).unwrap();
    let abajo = g.ubicacion(INFERIOR, resolver).unwrap();
    assert_eq!(
        (arriba.par(), arriba.mitad(), arriba.modo()),
        (4, MitadPar::Superior, Campo)
    );
    assert_eq!(
        (abajo.par(), abajo.mitad(), abajo.modo()),
        (4, MitadPar::Inferior, Campo)
    );
    assert!(g.ubicacion(18, resolver).is_none());
    assert!(g.ubicacion(0, resolver).is_none());
}

#[test]
fn direcciones_superiores_no_cruzan_bordes_en_raster() {
    // H.264 cláusula 6.4.8 y cláusula 6.4.10, líneas 3290–3294 y 3358–3371. JM 158–174.
    use PosicionPar::{Arriba, ArribaDerecha, ArribaIzquierda, Izquierda};

    let g = centro();
    for (posicion, superior) in [
        (Izquierda, 6),
        (Arriba, 2),
        (ArribaDerecha, 4),
        (ArribaIzquierda, 0),
    ] {
        assert_eq!(g.superior_vecino(SUPERIOR, posicion), Some(superior));
        assert_eq!(g.superior_vecino(INFERIOR, posicion), Some(superior));
        assert_eq!(g.superior_vecino(usize::MAX, posicion), None);
    }
    assert_eq!(g.superior_vecino(6, Izquierda), None);
    assert_eq!(g.superior_vecino(6, ArribaIzquierda), None);
    assert_eq!(g.superior_vecino(10, ArribaDerecha), None);
    assert_eq!(g.superior_vecino(0, Arriba), None);
    assert_eq!(g.superior_vecino(0, ArribaDerecha), None);
}

#[test]
fn izquierda_cuadro_campo_depende_de_la_fila_y_la_mitad() {
    // Tabla 6-4, filas xN<0 e yN>=0, H.264 3801–3821. JM 397–494.
    let g = centro();
    for (direccion, actual, vecino, y_n, direccion_esperada, y_m) in [
        (SUPERIOR, Cuadro, Cuadro, 3, 6, 3),
        (INFERIOR, Cuadro, Cuadro, 3, 7, 3),
        (SUPERIOR, Cuadro, Campo, 2, 6, 1),
        (SUPERIOR, Cuadro, Campo, 3, 7, 1),
        (INFERIOR, Cuadro, Campo, 2, 6, 9),
        (INFERIOR, Cuadro, Campo, 3, 7, 9),
        (SUPERIOR, Campo, Cuadro, 7, 6, 14),
        (SUPERIOR, Campo, Cuadro, 8, 7, 0),
        (INFERIOR, Campo, Cuadro, 7, 6, 15),
        (INFERIOR, Campo, Cuadro, 8, 7, 1),
        (SUPERIOR, Campo, Campo, 3, 6, 3),
        (INFERIOR, Campo, Campo, 3, 7, 3),
    ] {
        let p = g
            .vecino(direccion, actual, PlanoMb::Completo, (-1, y_n), |sup| {
                assert_eq!(sup, 6);
                Some(vecino)
            })
            .unwrap();
        assert_eq!(
            (p.direccion(), p.y_m(), p.coordenadas()),
            (direccion_esperada, y_m, (15, y_m))
        );
    }
}

#[test]
fn fila_superior_selecciona_par_y_mitad() {
    // H.264 tabla 6-4, 3788–3799 y 3823–3841. JM 334–395, 504–559 y 581–633.
    let g = centro();
    for (x, x_w, sup_vecino) in [(-1, 15, 0), (0, 0, 2), (16, 0, 4)] {
        for (dir, actual, par_vecino, mitad, y_m) in [
            (SUPERIOR, Cuadro, Cuadro, 1, -1),
            (SUPERIOR, Cuadro, Campo, 1, -1),
            (SUPERIOR, Campo, Cuadro, 1, -2),
            (SUPERIOR, Campo, Campo, 0, -1),
            (INFERIOR, Campo, Cuadro, 1, -1),
            (INFERIOR, Campo, Campo, 1, -1),
        ] {
            let p = g
                .vecino(dir, actual, PlanoMb::Completo, (x, -1), |sup| {
                    assert_eq!(sup, sup_vecino);
                    Some(par_vecino)
                })
                .unwrap();
            assert_eq!(
                (p.direccion(), p.y_m(), p.coordenadas()),
                (sup_vecino + mitad, y_m, (x_w, y_m + 16))
            );
        }
    }
}

#[test]
fn cuadro_inferior_recibe_arriba_desde_su_propio_par() {
    // H.264 3790–3791, 3824 y 3835. JM 349–364, 525–529 y 595–599.
    let g = centro();
    for (modo_izquierdo, direccion, y_m, y_w) in [(Cuadro, 6, -1, 15), (Campo, 7, 7, 7)] {
        let p = g
            .vecino(INFERIOR, Cuadro, PlanoMb::Completo, (-1, -1), |sup| {
                assert_eq!(sup, 6);
                Some(modo_izquierdo)
            })
            .unwrap();
        assert_eq!(
            (p.direccion(), p.y_m(), p.coordenadas()),
            (direccion, y_m, (15, y_w))
        );
    }
    let arriba = g
        .vecino(INFERIOR, Cuadro, PlanoMb::Completo, (5, -1), |_| None)
        .unwrap();
    assert_eq!(
        (arriba.direccion(), arriba.y_m(), arriba.coordenadas()),
        (SUPERIOR, -1, (5, 15))
    );
    // El primer par no tiene B geométrico. El B del MB inferior sigue disponible.
    assert_eq!(g.superior_vecino(1, PosicionPar::Arriba), None);
    let b_del_inferior = g
        .vecino(1, Cuadro, PlanoMb::Completo, (5, -1), |_| {
            panic!("B es el superior de este mismo par")
        })
        .unwrap();
    assert_eq!(
        (b_del_inferior.direccion(), b_del_inferior.coordenadas()),
        (0, (5, 15))
    );
    assert!(g
        .vecino(INFERIOR, Cuadro, PlanoMb::Completo, (16, -1), |_| Some(
            Campo
        ))
        .is_none());
}

#[test]
fn limites_y_disponibilidad_preceden_a_la_consulta_del_modo() {
    // H.264 3760–3770 y 3832–3851. JM 322–330 y 562–578 sin DeblockCall.
    let g = centro();
    let propio = g
        .vecino(SUPERIOR, Campo, PlanoMb::Completo, (3, 4), |_| None)
        .unwrap();
    assert_eq!(
        (propio.direccion(), propio.y_m(), propio.coordenadas()),
        (SUPERIOR, 4, (3, 4))
    );
    for xy in [(-1, -1), (-1, 0), (2, -1), (16, -1)] {
        assert!(g
            .vecino(SUPERIOR, Campo, PlanoMb::Completo, xy, |_| None)
            .is_none());
    }
    for xy in [(0, 16), (-1, 16), (16, 0)] {
        assert!(g
            .vecino(SUPERIOR, Campo, PlanoMb::Completo, xy, |_| panic!(
                "fuera de tabla"
            ))
            .is_none());
    }
}

#[test]
fn croma_usa_ancho_y_alto_del_plano() {
    // H.264 3687–3697 y 3812–3821. JM 319–320, 454–461 y 479–486.
    let g = centro();
    for (plano, y_n, direccion, y_m) in [
        (PlanoMb::Croma420, 3, 6, 7),
        (PlanoMb::Croma420, 4, 7, 1),
        (PlanoMb::Croma422, 7, 6, 15),
        (PlanoMb::Croma422, 8, 7, 1),
    ] {
        let p = g
            .vecino(INFERIOR, Campo, plano, (-1, y_n), |_| Some(Cuadro))
            .unwrap();
        assert_eq!(
            (p.direccion(), p.y_m(), p.coordenadas()),
            (direccion, y_m, (7, y_m))
        );
    }
}

#[test]
fn inferencia_prefiere_izquierda_disponible_luego_arriba_y_luego_cuadro() {
    // H.264 cláusula 7.4.4, 7543–7554. JM mb_read.c:782–794.
    let g = centro();
    assert_eq!(
        g.inferir_modo(SUPERIOR, |a| match a {
            6 => Some(Campo),
            2 => Some(Cuadro),
            _ => None,
        }),
        Some(Campo)
    );
    assert_eq!(
        g.inferir_modo(INFERIOR, |a| match a {
            6 => Some(Cuadro),
            2 => Some(Campo),
            _ => None,
        }),
        Some(Cuadro)
    );
    assert_eq!(
        g.inferir_modo(SUPERIOR, |a| (a == 2).then_some(Campo)),
        Some(Campo)
    );
    assert_eq!(g.inferir_modo(SUPERIOR, |_| None), Some(Cuadro));
    assert_eq!(
        g.inferir_modo(18, |_| panic!("dirección inexistente")),
        None
    );
}
