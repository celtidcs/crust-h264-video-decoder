//! Pruebas de las referencias con campos (UIT-T H.264 08/2024, con la cláusula citada en cada una).
//!
//! Los almacenes son estados sintéticos (sin planos). `MaxFrameNum` vale 16 en todas.

use super::*;

/// `MaxFrameNum` de las pruebas.
const MAX_FN: u32 = 16;
/// Paridades abreviadas.
const S: Paridad = Paridad::Superior;
/// Véase [`S`].
const I: Paridad = Paridad::Inferior;

/// Par complementario de corto plazo con sus dos órdenes.
fn par(frame_num: u32, sup: i32, inf: i32) -> EstadoAlmacen {
    EstadoAlmacen {
        frame_num,
        marca: [Marca::Corto, Marca::Corto],
        orden: [Some(sup), Some(inf)],
        inexistente: false,
    }
}

/// Campo suelto de corto plazo.
fn suelto(frame_num: u32, p: Paridad, orden: i32) -> EstadoAlmacen {
    let mut e = EstadoAlmacen {
        frame_num,
        ..EstadoAlmacen::default()
    };
    e.marca[p.indice()] = Marca::Corto;
    e.orden[p.indice()] = Some(orden);
    e
}

/// Par complementario de largo plazo.
fn par_largo(frame_num: u32, idx: u32) -> EstadoAlmacen {
    EstadoAlmacen {
        frame_num,
        marca: [Marca::Largo(idx), Marca::Largo(idx)],
        orden: [Some(0), Some(0)],
        inexistente: false,
    }
}

/// Entrada de lista.
fn c(almacen: usize, paridad: Paridad) -> CampoElegido {
    CampoElegido { almacen, paridad }
}

/// Campo actual.
fn actual(paridad: Paridad, frame_num: u32, poc: i32) -> CampoActual {
    CampoActual {
        paridad,
        frame_num,
        max_frame_num: MAX_FN,
        poc,
    }
}

// ---------------------------------------------------------------- números (cláusula 8.2.4.1)

/// Ec. 8-27 y 8-30 a 8-33.
#[test]
fn numeros_de_campo() {
    assert_eq!(frame_num_wrap(14, 2, MAX_FN), -2);
    assert_eq!(frame_num_wrap(2, 2, MAX_FN), 2);
    assert_eq!(pic_num_de_campo(3, true), 7);
    assert_eq!(pic_num_de_campo(3, false), 6);
    assert_eq!(long_term_pic_num_de_campo(2, true), 5);
    assert_eq!(long_term_pic_num_de_campo(2, false), 4);
    let a = actual(S, 4, 0);
    assert_eq!((a.curr_pic_num(), a.max_pic_num()), (9, 32));
    assert_eq!(Paridad::de(Estructura::Inferior), Some(I));
    assert_eq!(Paridad::de(Estructura::Cuadro), None);
    assert_eq!(S.estructura(), Estructura::Superior);
}

// ---------------------------------------------------------------- lista P (cláusula 8.2.4.2.2 y .5)

/// cláusula 8.2.4.2.2: `FrameNumWrap` descendente; cláusula 8.2.4.2.5 (`9419-9426`):
/// empezando por la paridad actual. Con pares completos sale cuadro a cuadro.
#[test]
fn lista_p_alterna_empezando_por_la_paridad_actual() {
    let dpb = [par(1, 2, 3), par(2, 4, 5), par(3, 6, 7)];
    assert_eq!(
        lista_p_de_campo(&dpb, &actual(S, 4, 8)),
        vec![c(2, S), c(2, I), c(1, S), c(1, I), c(0, S), c(0, I)]
    );
    assert_eq!(
        lista_p_de_campo(&dpb, &actual(I, 4, 8)),
        vec![c(2, I), c(2, S), c(1, I), c(1, S), c(0, I), c(0, S)]
    );
}

/// cláusula 8.2.4.2.5: un campo que falta se salta y se toma el siguiente de esa
/// paridad. Orden por `FrameNumWrap`: 3 (solo inferior), 2 (par) y 1 (solo superior). Actual
/// superior: superiores 2, 1; inferiores 3, 2 → 2S, 3I, 1S, 2I.
#[test]
fn lista_p_salta_los_campos_que_faltan() {
    let dpb = [suelto(1, S, 2), par(2, 4, 5), suelto(3, I, 7)];
    assert_eq!(
        lista_p_de_campo(&dpb, &actual(S, 4, 8)),
        vec![c(1, S), c(2, I), c(0, S), c(1, I)]
    );
}

/// cláusula 8.2.4.2.2: el primer campo del par actual entra en la lista del segundo.
/// Actual inferior de `frame_num` 4, cuyo superior (almacén 1) ya es de corto plazo: inferiores
/// 0I; superiores 1S, 0S → 0I, 1S, 0S.
#[test]
fn lista_p_incluye_el_primer_campo_del_par_actual() {
    let dpb = [par(2, 4, 5), suelto(4, S, 8)];
    assert_eq!(
        lista_p_de_campo(&dpb, &actual(I, 4, 9)),
        vec![c(0, I), c(1, S), c(0, S)]
    );
}

/// cláusula 8.2.4.2.2: largo plazo detrás, por `LongTermFrameIdx` ascendente.
#[test]
fn lista_p_largo_plazo_por_indice() {
    let dpb = [par_largo(9, 1), par_largo(8, 0), par(2, 4, 5)];
    assert_eq!(
        lista_p_de_campo(&dpb, &actual(S, 4, 8)),
        vec![c(2, S), c(2, I), c(1, S), c(1, I), c(0, S), c(0, I)]
    );
}

// ---------------------------------------------------------------- listas B (cláusula 8.2.4.2.4)

/// cláusula 8.2.4.2.4: lista 0 con `PicOrderCnt ≤` el actual descendente y luego
/// los posteriores ascendentes; lista 1 al revés.
#[test]
fn listas_b_por_orden_de_salida() {
    let dpb = [par(0, 0, 1), par(2, 8, 9)];
    let (l0, l1) = listas_b_de_campo(&dpb, &actual(S, 1, 4), true);
    assert_eq!(l0, vec![c(0, S), c(0, I), c(1, S), c(1, I)]);
    assert_eq!(l1, vec![c(1, S), c(1, I), c(0, S), c(0, I)]);
}

/// cláusula 8.2.4.2.4: «less than or equal to», y el intercambio de la lista 1 se hace
/// sobre las listas de campos ya alternadas (`9407-9408`). El primer campo del par actual
/// (superior, `PicOrderCnt` 2, almacén 1) tiene el mismo orden que el actual (inferior, 2, como en
/// `pic_order_cnt_type` 2). Entradas 1 (2) y 0 (0): lista 0 = [1, 0] → 0I, 1S, 0S; lista 1, sin
/// posteriores, la misma → se intercambian sus dos primeras.
#[test]
fn listas_b_igual_orden_va_a_la_lista_0_y_l1_se_intercambia() {
    let dpb = [par(0, 0, 1), suelto(1, S, 2)];
    let (l0, l1) = listas_b_de_campo(&dpb, &actual(I, 1, 2), false);
    assert_eq!(l0, vec![c(0, I), c(1, S), c(0, S)]);
    assert_eq!(l1, vec![c(1, S), c(0, I), c(0, S)]);
}

/// cláusula 8.2.4.2.4: con `pic_order_cnt_type` 0 no entran los
/// «non-existing».
#[test]
fn listas_b_sin_inexistentes_con_poc_tipo_0() {
    let mut hueco = par(1, 2, 2);
    hueco.inexistente = true;
    let dpb = [par(0, 0, 1), hueco];
    let (l0, _) = listas_b_de_campo(&dpb, &actual(S, 2, 4), true);
    assert_eq!(l0, vec![c(0, S), c(0, I)]);
    let (l0, _) = listas_b_de_campo(&dpb, &actual(S, 2, 4), false);
    assert_eq!(l0.len(), 4);
}

// ---------------------------------------------------------------- cuadro con campos

/// NOTE de cláusula 8.2.4.2.1: un campo suelto no sirve para una imagen de cuadro.
#[test]
fn apto_para_cuadro_solo_con_los_dos_campos() {
    assert!(par(1, 0, 1).apto_para_cuadro());
    assert!(par_largo(1, 3).apto_para_cuadro());
    assert!(!suelto(1, S, 0).apto_para_cuadro());
    let mut mixto = par(1, 0, 1);
    mixto.marca[1] = Marca::Largo(0);
    assert!(!mixto.apto_para_cuadro());
}

// ---------------------------------------------------------------- modificación (cláusula 8.2.4.3)

/// cláusula 8.2.4.3.1 con `CurrPicNum` 9 y `MaxPicNum` 32: idc 0 con
/// `abs_diff_pic_num_minus1` 4 → 9 − 5 = 4 → el inferior de `frame_num` 2 (`PicNum` 2·2), que pasa
/// al índice 0 y sale de su sitio anterior.
#[test]
fn modificar_lista_de_campos_con_pic_num_de_campo() {
    let dpb = [par(2, 4, 5), par(3, 6, 7)];
    let a = actual(S, 4, 8);
    let inicial = lista_p_de_campo(&dpb, &a);
    assert_eq!(inicial, vec![c(1, S), c(1, I), c(0, S), c(0, I)]);
    let lista = modificar_lista_de_campos(inicial, &dpb, &a, 4, &[(0, 4)]).unwrap();
    assert_eq!(lista, vec![c(0, I), c(1, S), c(1, I), c(0, S)]);
}

/// cláusula 8.2.4.3.2: idc 2 con `LongTermPicNum` de campo; el inferior de un par de
/// largo plazo con índice 0 visto desde un superior vale 2·0.
#[test]
fn modificar_lista_de_campos_con_largo_plazo() {
    let dpb = [par(2, 4, 5), par_largo(1, 0)];
    let a = actual(S, 4, 8);
    let inicial = lista_p_de_campo(&dpb, &a);
    let lista = modificar_lista_de_campos(inicial, &dpb, &a, 2, &[(2, 0)]).unwrap();
    assert_eq!(lista, vec![c(1, I), c(0, S)]);
}

/// Una modificación que nombra un campo que no está marcado es un error.
#[test]
fn modificar_lista_de_campos_sin_el_campo_da_error() {
    let dpb = [par(2, 4, 5)];
    let a = actual(S, 4, 8);
    let inicial = lista_p_de_campo(&dpb, &a);
    assert_eq!(
        modificar_lista_de_campos(inicial, &dpb, &a, 2, &[(0, 0)]),
        Err(DecodeError::Truncated)
    );
}

// ---------------------------------------------------------------- marcado (cláusula 8.2.5)

/// cláusula 8.2.5.3: con `max_num_ref_frames` 2 y dos almacenes con referencias, se
/// desmarcan los dos campos del de menor `FrameNumWrap`.
#[test]
fn ventana_deslizante_cuenta_almacenes() {
    let mut dpb = [par(2, 4, 5), par(1, 2, 3)];
    assert_eq!(ventana_deslizante(&mut dpb, 2, 3, MAX_FN), Some(1));
    assert_eq!(dpb[1].marca, [Marca::NoRef; 2]);
    assert_eq!(dpb[0].marca, [Marca::Corto; 2]);
    let mut con_sitio = [par(2, 4, 5)];
    assert_eq!(ventana_deslizante(&mut con_sitio, 2, 3, MAX_FN), None);
}

/// cláusula 8.2.5.3: un campo suelto cuenta como un almacén; un almacén con un campo de largo plazo no se
/// elige (JM 19.0, `mbuffer.c:1659`).
#[test]
fn ventana_deslizante_con_campo_suelto_y_mixto() {
    let mut mixto = par(1, 2, 3);
    mixto.marca[1] = Marca::Largo(0);
    let mut dpb = [mixto, suelto(2, S, 4)];
    assert_eq!(ventana_deslizante(&mut dpb, 2, 3, MAX_FN), Some(1));
}

/// cláusula 8.2.5.3: el segundo campo de un par cuyo primer campo es de corto plazo.
#[test]
fn segundo_campo_de_un_par_corto() {
    assert!(segundo_campo_de_par_corto(Some(&suelto(4, S, 8)), I));
    assert!(!segundo_campo_de_par_corto(Some(&suelto(4, S, 8)), S));
    assert!(!segundo_campo_de_par_corto(None, I));
}

/// cláusula 8.2.5.4.1: `picNumX` = 9 − 2 = 7 es el superior de `frame_num` 3 visto
/// desde un superior; el inferior conserva su marca.
#[test]
fn mmco1_desmarca_solo_el_campo() {
    let mut dpb = [par(3, 6, 7)];
    mmco1_en_campo(&mut dpb, &actual(S, 4, 8), 1);
    assert_eq!(dpb[0].marca, [Marca::NoRef, Marca::Corto]);
}

/// cláusula 8.2.5.4.2: desde un inferior, el superior del par de índice 3 tiene
/// `LongTermPicNum` 2·3 = 6.
#[test]
fn mmco2_desmarca_solo_el_campo() {
    let mut dpb = [par_largo(1, 3)];
    mmco2_en_campo(&mut dpb, &actual(I, 4, 8), 6);
    assert_eq!(dpb[0].marca, [Marca::NoRef, Marca::Largo(3)]);
}

/// cláusula 8.2.5.4.3: el índice 2 se libera en otro almacén, y el campo pasa a
/// largo plazo.
#[test]
fn mmco3_libera_el_indice_en_otros_almacenes() {
    let mut dpb = [par(3, 6, 7), par_largo(1, 2)];
    mmco3_en_campo(&mut dpb, &actual(S, 4, 8), 1, 2);
    assert_eq!(dpb[0].marca, [Marca::Largo(2), Marca::Corto]);
    assert_eq!(dpb[1].marca, [Marca::NoRef; 2]);
}

/// cláusula 8.2.5.4.3: el campo complementario del mismo par conserva
/// el índice.
#[test]
fn mmco3_respeta_el_campo_complementario() {
    let mut e = par(3, 6, 7);
    e.marca[1] = Marca::Largo(2);
    let mut dpb = [e];
    mmco3_en_campo(&mut dpb, &actual(S, 4, 8), 1, 2);
    assert_eq!(dpb[0].marca, [Marca::Largo(2), Marca::Largo(2)]);
}

/// cláusula 8.2.5.4.4: con `max_long_term_frame_idx_plus1` 1 solo sobrevive el 0;
/// el 1 (el borde, `1 > 1 − 1`) también cae.
#[test]
fn mmco4_desmarca_los_indices_altos() {
    let mut dpb = [par_largo(1, 0), par_largo(2, 2), par_largo(3, 1)];
    mmco4(&mut dpb, 1);
    assert_eq!(dpb[0].marca, [Marca::Largo(0); 2]);
    assert_eq!(dpb[1].marca, [Marca::NoRef; 2]);
    assert_eq!(dpb[2].marca, [Marca::NoRef; 2]);
}

/// cláusula 8.2.5.4.5.
#[test]
fn mmco5_desmarca_todo() {
    let mut dpb = [par(1, 2, 3), par_largo(2, 0)];
    mmco5(&mut dpb);
    assert!(dpb.iter().all(|e| !e.tiene_referencia()));
}

/// cláusula 8.2.5.4.6: el índice se libera en otro almacén, pero no en el primer campo
/// del par actual.
#[test]
fn mmco6_respeta_el_primer_campo_del_par_actual() {
    let mut primero = suelto(4, S, 8);
    primero.marca[0] = Marca::Largo(1);
    let mut dpb = [primero, par_largo(2, 1)];
    mmco6_en_campo(&mut dpb, Some(0), I, 1);
    assert_eq!(dpb[0].marca[0], Marca::Largo(1));
    assert_eq!(dpb[1].marca, [Marca::NoRef; 2]);
}

// ---------------------------------------------------------------- emparejamiento (cláusulas 3.36, 3.37)

/// cláusula 3.36 y cláusula 3.37.
#[test]
fn emparejamiento_de_campos() {
    let campo = |paridad, frame_num, referencia| DatosCampo {
        paridad,
        frame_num,
        referencia,
        idr: false,
        mmco5: false,
    };
    assert!(forman_par(&campo(S, 3, true), &campo(I, 3, true)));
    assert!(forman_par(&campo(I, 3, false), &campo(S, 3, false)));
    assert!(!forman_par(&campo(S, 3, true), &campo(S, 3, true)));
    assert!(!forman_par(&campo(S, 3, true), &campo(I, 4, true)));
    assert!(!forman_par(&campo(S, 3, true), &campo(I, 3, false)));
    let idr = DatosCampo {
        idr: true,
        ..campo(I, 3, true)
    };
    assert!(!forman_par(&campo(S, 3, true), &idr));
    let con_mmco5 = DatosCampo {
        mmco5: true,
        ..campo(I, 3, true)
    };
    assert!(!forman_par(&campo(S, 3, true), &con_mmco5));
}
