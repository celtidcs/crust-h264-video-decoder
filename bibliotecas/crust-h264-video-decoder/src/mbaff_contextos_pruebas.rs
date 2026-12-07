use super::*;
use core::num::NonZeroUsize;

use ModoPar::{Campo, Cuadro};
use SaltoMb::{Codificado, Saltado};

fn geometria() -> GeometriaMbaff {
    let tres = NonZeroUsize::new(3).unwrap();
    GeometriaMbaff::nueva(tres, tres).unwrap()
}

#[test]
fn la_bandera_consulta_pares_a_y_b_en_el_corte() {
    let g = geometria();
    let modo = |mb| match mb {
        6 | 2 => Some(Campo),
        _ => None,
    };
    assert_eq!(ctx_modo_par(g, 9, modo), 2);
    assert_eq!(ctx_modo_par(g, 9, |mb| (mb == 2).then_some(Campo)), 1);
    assert_eq!(ctx_modo_par(g, 9, |_| Some(Cuadro)), 0);
    assert_eq!(ctx_modo_par(g, 0, modo), 0);
}

#[test]
fn el_salto_infiere_modo_y_consulta_los_mb_resueltos() {
    let g = geometria();
    let modo = |mb| match mb {
        6 => Some(Campo),
        2 => Some(Cuadro),
        _ => None,
    };
    let salto = |mb| match mb {
        3 | 7 | 8 => Some(Codificado),
        6 => Some(Saltado),
        _ => None,
    };
    // Inferior de campo: A es el inferior del par izquierdo y B el inferior del par superior.
    assert_eq!(ctx_salto_mb(g, 9, None, modo, salto), Some(2));
    // Inferior de cuadro: B es el superior del propio par, que puede estar leído o faltar.
    assert_eq!(ctx_salto_mb(g, 9, Some(Cuadro), modo, salto), Some(1));
    assert_eq!(ctx_salto_mb(g, 9, Some(Cuadro), modo, |_| None), Some(0));
    assert_eq!(ctx_salto_mb(g, 18, None, modo, salto), None);
}

#[test]
fn referencia_uno_cuenta_como_cero_solo_de_campo_a_cuadro() {
    for (actual, vecino, ref_uno_es_cero) in [
        (Cuadro, Campo, true),
        (Campo, Cuadro, false),
        (Cuadro, Cuadro, false),
        (Campo, Campo, false),
    ] {
        assert!(ref_idx_cero(actual, vecino, 0));
        assert_eq!(ref_idx_cero(actual, vecino, 1), ref_uno_es_cero);
        assert!(!ref_idx_cero(actual, vecino, 2));
    }
    assert_eq!(ctx_ref_idx(Cuadro, Some((Campo, 1)), Some((Campo, 2))), 2);
    assert_eq!(ctx_ref_idx(Campo, Some((Cuadro, 1)), None), 1);
}

#[test]
fn los_mvd_impares_escalan_la_magnitud_solo_en_vertical() {
    use ComponenteMvd::{Horizontal, Vertical};
    assert_eq!(abs_mvd_comp(Cuadro, Campo, Vertical, -3), 6);
    assert_eq!(abs_mvd_comp(Campo, Cuadro, Vertical, -3), 1);
    assert_eq!(abs_mvd_comp(Cuadro, Campo, Horizontal, -3), 3);
    assert_eq!(abs_mvd_comp(Campo, Campo, Vertical, -3), 3);
    assert_eq!(abs_mvd_comp(Cuadro, Campo, Vertical, i16::MIN), 65_536);
    assert_eq!(ctx_mvd(2, 0), 0);
    assert_eq!(ctx_mvd(2, 1), 1);
    assert_eq!(ctx_mvd(16, 16), 1);
    assert_eq!(ctx_mvd(16, 17), 2);
}
