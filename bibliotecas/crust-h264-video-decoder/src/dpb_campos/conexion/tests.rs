//! Pruebas de la conexión del DPB con campos (criterios de la conexión de los campos,
//! fijados el 2 de diciembre de 2026). Referencias sin planos; `MaxFrameNum` 16.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use super::*;
use crate::dpb::{ContextoListas, ImagenCerrada, RefsImagen};

/// `log2_max_frame_num` de las pruebas (`MaxFrameNum` 16).
const LOG2_MAX_FN: u32 = 4;
/// `max_num_ref_frames` de las pruebas.
const MAX_REFS: usize = 4;
/// Paridades y estructuras abreviadas.
const SUP: Estructura = Estructura::Superior;
/// Véase [`SUP`].
const INF: Estructura = Estructura::Inferior;
/// Véase [`SUP`].
const CUADRO: Estructura = Estructura::Cuadro;

/// Referencia sin planos.
fn r(frame_num: u32, poc: i32, estructura: Estructura) -> Ref {
    Arc::new(RefFrame {
        frame_num,
        poc,
        estructura,
        pic_id: next_pic_id(),
        ..RefFrame::default()
    })
}

/// Imagen de referencia cerrada, no IDR, sin MMCO.
fn cerrada<'a>(
    estructura: Estructura,
    refs: RefsImagen,
    frame_num: u32,
    poc: i32,
    par: bool,
) -> ImagenCerrada<'a> {
    let orden = match estructura {
        Estructura::Cuadro => [Some(poc), Some(poc)],
        Estructura::Superior => [Some(poc), None],
        Estructura::Inferior => [None, Some(poc)],
    };
    ImagenCerrada {
        estructura,
        refs,
        frame_num,
        poc_superior: orden[0],
        poc_inferior: orden[1],
        idr: false,
        idr_long_term: false,
        mmco: &[],
        max_refs: MAX_REFS,
        log2_max_frame_num: LOG2_MAX_FN,
        forma_par: par,
    }
}

/// Guarda un campo.
fn campo(d: &mut Decoder, e: Estructura, frame_num: u32, poc: i32, par: bool) -> Ref {
    let rf = r(frame_num, poc, e);
    d.guardar_referencia(cerrada(
        e,
        RefsImagen::Campo(rf.clone()),
        frame_num,
        poc,
        par,
    ));
    rf
}

/// Guarda un cuadro con sus dos campos.
fn cuadro(d: &mut Decoder, frame_num: u32, poc: i32) {
    let refs = RefsImagen::Cuadro {
        cuadro: r(frame_num, poc, CUADRO),
        campos: Some([r(frame_num, poc, SUP), r(frame_num, poc, INF)]),
    };
    d.guardar_referencia(cerrada(CUADRO, refs, frame_num, poc, false));
}

/// Invariante del criterio 2: cada almacén tiene alguna referencia marcada, y las marcas e
/// `id_almacen` de sus `Ref` coinciden con su estado.
fn comprobar_invariante(d: &Decoder) {
    for a in &d.almacenes {
        assert!(a.tiene_campos() && a.estado().tiene_referencia());
        for p in Paridad::TODAS {
            if let Some(rf) = a.ref_de(p.estructura()) {
                let m = a.estado().marca_de(p);
                assert_eq!((rf.long_term, rf.id_almacen), (m.largo().is_some(), a.id()));
                assert_eq!(rf.long_term_idx, m.largo().unwrap_or(0));
            }
        }
        if let Some(c) = a.ref_de(CUADRO) {
            assert_eq!(c.id_almacen, a.id());
        }
    }
}

/// Contexto de listas de un corte P.
fn contexto_p(estructura: Estructura, frame_num: u32, poc: i32) -> ContextoListas<'static> {
    ContextoListas {
        estructura,
        frame_num,
        max_frame_num: 1 << LOG2_MAX_FN,
        poc,
        es_b: false,
        num0: 8,
        num1: 0,
        mods0: &[],
        mods1: &[],
        pic_order_cnt_type: 2,
    }
}

/// (`frame_num`, estructura) de cada entrada de una lista.
fn resumen(lista: &[Ref]) -> Vec<(u32, Estructura)> {
    lista.iter().map(|x| (x.frame_num, x.estructura)).collect()
}

/// Criterio 3: el segundo campo de un par entra en el almacén del primero, con su `id_almacen`.
#[test]
fn el_par_entra_en_el_mismo_almacen() {
    let mut d = Decoder::new();
    let s = campo(&mut d, SUP, 0, 0, false);
    let id = d.id_almacen_reciente();
    let i = campo(&mut d, INF, 0, 1, true);
    assert_eq!(d.almacenes.len(), 1);
    assert_eq!(d.id_almacen_reciente(), id);
    let a = &d.almacenes[0];
    assert!(Arc::ptr_eq(a.ref_de(SUP).unwrap(), &s) || a.ref_de(SUP).unwrap().pic_id == s.pic_id);
    assert_eq!(a.ref_de(INF).unwrap().pic_id, i.pic_id);
    assert_eq!(a.ref_de(INF).unwrap().id_almacen, id.unwrap());
    assert_eq!(a.estado().marca, [Marca::Corto; 2]);
    comprobar_invariante(&d);
}

/// Criterio 3: sin par (no lo decide quien ve todas las imágenes, o misma paridad) el campo abre
/// un almacén nuevo con otra identidad.
#[test]
fn el_campo_suelto_abre_un_almacen_nuevo() {
    let mut d = Decoder::new();
    campo(&mut d, SUP, 0, 0, false);
    let id0 = d.id_almacen_reciente();
    campo(&mut d, INF, 0, 1, false);
    assert_eq!(d.almacenes.len(), 2);
    campo(&mut d, INF, 0, 2, true);
    assert_eq!(
        d.almacenes.len(),
        3,
        "misma paridad que el único campo del más reciente"
    );
    campo(&mut d, SUP, 5, 8, false);
    campo(&mut d, INF, 5, 9, true);
    let id_par = d.id_almacen_reciente();
    // El almacén más reciente ya tiene sus dos campos: el tercero abre otro (la ventana, con 4
    // almacenes, retira el más antiguo; por eso se mira la identidad y no el número).
    campo(&mut d, INF, 5, 10, true);
    assert_ne!(d.id_almacen_reciente(), id_par);
    assert!(d.almacenes[0].ref_de(SUP).is_none());
    assert_ne!(d.id_almacen_reciente(), id0);
    comprobar_invariante(&d);
}

/// Criterio 5 (cláusula 8.2.4.2.2 y cláusula 8.2.4.2.5): la lista P del segundo campo contiene el primero. Par 0
/// y superior 1; inferior actual 1: inferiores 0I; superiores 1S, 0S → 0I, 1S, 0S.
#[test]
fn la_lista_p_del_segundo_campo_contiene_el_primero() {
    let mut d = Decoder::new();
    campo(&mut d, SUP, 0, 0, false);
    campo(&mut d, INF, 0, 1, true);
    let primero = campo(&mut d, SUP, 1, 4, false);
    let (l0, l1) = d.listas_del_corte(&contexto_p(INF, 1, 5)).unwrap();
    assert_eq!(resumen(&l0), vec![(0, INF), (1, SUP), (0, SUP)]);
    assert_eq!(l0[1].pic_id, primero.pic_id);
    assert!(l1.is_empty());
}

/// Criterio 5 (NOTE de cláusula 8.2.4.2.1): la lista de un cuadro excluye un almacén con un solo campo.
#[test]
fn la_lista_de_cuadro_excluye_un_almacen_con_un_solo_campo() {
    let mut d = Decoder::new();
    cuadro(&mut d, 0, 0);
    campo(&mut d, SUP, 1, 4, false);
    let (l0, _) = d.listas_del_corte(&contexto_p(CUADRO, 2, 8)).unwrap();
    assert_eq!(resumen(&l0), vec![(0, CUADRO)]);
}

/// Criterio 4 (cláusula 8.2.5.4.1): MMCO 1 sobre un campo de un par marcado desmarca solo ese campo; el
/// almacén sigue en el DPB pero ya no entra en las listas de cuadro. Superior actual de
/// `frame_num` 2: `CurrPicNum` 5; el superior de 1 tiene `PicNum` 3 → `difference_of_pic_nums_minus1` 1.
#[test]
fn mmco1_sobre_un_campo_de_un_par_marcado() {
    let mut d = Decoder::new();
    cuadro(&mut d, 0, 0);
    campo(&mut d, SUP, 1, 4, false);
    campo(&mut d, INF, 1, 5, true);
    d.completar_par(r(1, 4, CUADRO));
    let mut img = cerrada(SUP, RefsImagen::Campo(r(2, 8, SUP)), 2, 8, false);
    img.mmco = &[Mmco::Unref(1)];
    d.guardar_referencia(img);
    assert_eq!(d.almacenes.len(), 3);
    assert_eq!(d.almacenes[1].estado().frame_num, 1);
    assert_eq!(d.almacenes[1].estado().marca, [Marca::NoRef, Marca::Corto]);
    comprobar_invariante(&d);
    let (l0, _) = d.listas_del_corte(&contexto_p(CUADRO, 3, 12)).unwrap();
    assert_eq!(resumen(&l0), vec![(0, CUADRO)]);
}

/// Criterio 4 (cláusula 8.2.5.3): el segundo campo de un par corto no pasa por la
/// ventana, aunque el DPB esté lleno; el siguiente par sí.
#[test]
fn el_segundo_campo_de_un_par_corto_no_pasa_por_la_ventana() {
    let mut d = Decoder::new();
    let guardar = |d: &mut Decoder, e, fnum, poc, par| {
        let mut img = cerrada(e, RefsImagen::Campo(r(fnum, poc, e)), fnum, poc, par);
        img.max_refs = 1;
        d.guardar_referencia(img);
    };
    guardar(&mut d, SUP, 0, 0, false);
    guardar(&mut d, INF, 0, 1, true);
    assert_eq!(d.almacenes.len(), 1);
    assert_eq!(d.almacenes[0].estado().marca, [Marca::Corto; 2]);
    guardar(&mut d, SUP, 1, 4, false);
    assert_eq!(d.almacenes.len(), 1);
    assert_eq!(d.almacenes[0].estado().frame_num, 1);
    assert_eq!(
        d.retired.len(),
        2,
        "los dos campos del par retirado van a reciclar"
    );
    comprobar_invariante(&d);
}

/// Criterio 4 (cláusula 8.2.5.1 y cláusula 8.2.5.4.6): IDR de largo plazo y MMCO 6 en el segundo campo; el par de
/// largo plazo entra en las listas de cuadro como largo plazo cuando se completa.
#[test]
fn par_de_largo_plazo_con_idr_y_mmco6() {
    let mut d = Decoder::new();
    let mut idr = cerrada(SUP, RefsImagen::Campo(r(0, 0, SUP)), 0, 0, false);
    idr.idr = true;
    idr.idr_long_term = true;
    d.guardar_referencia(idr);
    let mut segundo = cerrada(INF, RefsImagen::Campo(r(0, 1, INF)), 0, 1, true);
    segundo.mmco = &[Mmco::CurrentLong(0)];
    d.guardar_referencia(segundo);
    assert_eq!(d.almacenes[0].estado().marca, [Marca::Largo(0); 2]);
    let id = d.id_almacen_reciente().unwrap();
    d.completar_par(r(0, 0, CUADRO));
    comprobar_invariante(&d);
    let (l0, _) = d.listas_del_corte(&contexto_p(CUADRO, 1, 4)).unwrap();
    assert_eq!(resumen(&l0), vec![(0, CUADRO)]);
    assert!(l0[0].long_term && l0[0].id_almacen == id);
}

/// Criterio 6: `completar_par` pone el cuadro en el almacén más reciente, con su `id_almacen`; no
/// toca los demás ni un almacén que ya tiene cuadro.
#[test]
fn completar_par_pone_el_cuadro() {
    let mut d = Decoder::new();
    cuadro(&mut d, 0, 0);
    let id0 = d.id_almacen_reciente().unwrap();
    campo(&mut d, SUP, 1, 4, false);
    campo(&mut d, INF, 1, 5, true);
    let id = d.id_almacen_reciente().unwrap();
    d.completar_par(r(1, 4, CUADRO));
    assert_eq!(d.almacenes[0].ref_de(CUADRO).unwrap().id_almacen, id);
    assert_eq!(d.almacenes[0].ref_de(CUADRO).unwrap().frame_num, 1);
    assert_eq!(d.almacenes[1].ref_de(CUADRO).unwrap().frame_num, 0);
    assert_eq!(d.almacenes[1].id(), id0);
    let (l0, _) = d.listas_del_corte(&contexto_p(CUADRO, 2, 8)).unwrap();
    assert_eq!(resumen(&l0), vec![(1, CUADRO), (0, CUADRO)]);
}

/// El `id_almacen` que trae el `Ref` es la identidad del almacén, y el DPB guarda ese mismo `Ref`
/// sin clonarlo (quien llama lo retiene para montar el cuadro del par).
#[test]
fn el_dpb_conserva_el_id_y_no_clona_el_campo() {
    let mut d = Decoder::new();
    let id = next_pic_id();
    let primero = Arc::new(RefFrame {
        id_almacen: id,
        ..(*r(0, 0, SUP)).clone()
    });
    d.guardar_referencia(cerrada(
        SUP,
        RefsImagen::Campo(primero.clone()),
        0,
        0,
        false,
    ));
    let segundo = Arc::new(RefFrame {
        id_almacen: id,
        ..(*r(0, 1, INF)).clone()
    });
    d.guardar_referencia(cerrada(INF, RefsImagen::Campo(segundo.clone()), 0, 1, true));
    assert_eq!(d.id_almacen_reciente(), Some(id));
    assert!(Arc::ptr_eq(d.almacenes[0].ref_de(SUP).unwrap(), &primero));
    assert!(Arc::ptr_eq(d.almacenes[0].ref_de(INF).unwrap(), &segundo));
}

/// Criterio 1: sin campos, `guardar_referencia` y `listas_del_corte` dan lo mismo que el camino de
/// siempre, también con MMCO.
#[test]
fn sin_campos_es_el_camino_de_siempre() {
    let mut nuevo = Decoder::new();
    let mut viejo = Decoder::new();
    let pasos: [(u32, i32, Vec<Mmco>); 4] = [
        (0, 0, vec![]),
        (1, 2, vec![]),
        (2, 4, vec![Mmco::AssignLong(1, 0)]),
        (3, 6, vec![Mmco::Unref(0)]),
    ];
    for (fnum, poc, mmco) in pasos {
        let mut img = cerrada(
            CUADRO,
            RefsImagen::Cuadro {
                cuadro: r(fnum, poc, CUADRO),
                campos: None,
            },
            fnum,
            poc,
            false,
        );
        img.mmco = &mmco;
        img.idr = fnum == 0;
        let a = nuevo.guardar_referencia(img);
        let b = viejo.apply_ref_marking(
            (*r(fnum, poc, CUADRO)).clone(),
            &mmco,
            fnum,
            LOG2_MAX_FN,
            MAX_REFS,
        );
        assert_eq!(a, b);
    }
    let estado = |d: &Decoder| -> Vec<(u32, i32, bool, u32)> {
        d.referencias()
            .map(|x| (x.frame_num, x.poc, x.long_term, x.long_term_idx))
            .collect()
    };
    assert_eq!(estado(&nuevo), estado(&viejo));
    let c = contexto_p(CUADRO, 4, 8);
    let ln = resumen(&nuevo.listas_del_corte(&c).unwrap().0);
    let lv =
        resumen(&crate::listas_ref::build_ref_list_p(&viejo.almacenes, 4, 16, 8, &[]).unwrap());
    assert_eq!(ln, lv);
}

/// SPS mínimo con `pic_order_cnt_type` 2, `MaxFrameNum` 16 y un macrobloque.
fn sps_tipo2() -> Sps {
    let mut w = crust_h264_common::bit_writer::BitWriter::new();
    w.write_bits(77, 8);
    w.write_bits(0, 8);
    w.write_bits(30, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(2); // pic_order_cnt_type
    w.write_ue(MAX_REFS as u32); // max_num_ref_frames
    w.write_bit(true); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(0); // pic_width_in_mbs_minus1
    w.write_ue(0); // pic_height_in_map_units_minus1
    w.write_bit(true); // frame_mbs_only_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    w.rbsp_trailing_bits();
    Sps::parse(&w.into_bytes()).expect("SPS de prueba válido")
}

/// Criterio 7 (cláusula 8.2.5.2): los inexistentes de un hueco son almacenes de cuadro con sus dos campos
/// de medio alto, de corto plazo e «inexistentes».
#[test]
fn huecos_con_campos() {
    let sps = sps_tipo2();
    let mut d = Decoder::new();
    campo(&mut d, SUP, 0, 0, false);
    campo(&mut d, INF, 0, 0, true);
    d.prev_ref_frame_num = 0;
    d.insertar_huecos_con_campos(3, 16, MAX_REFS, (16, 16), &sps);
    assert_eq!(d.prev_ref_frame_num, 2);
    let fnums: Vec<u32> = d.almacenes.iter().map(|a| a.estado().frame_num).collect();
    assert_eq!(fnums, vec![2, 1, 0]);
    let a = &d.almacenes[0];
    assert!(a.estado().inexistente && a.estado().marca == [Marca::Corto; 2]);
    let (s, c) = (a.ref_de(SUP).unwrap(), a.ref_de(CUADRO).unwrap());
    assert_eq!((s.ch, c.ch, s.estructura), (8, 16, SUP));
    assert!(s.non_existing && c.non_existing);
    comprobar_invariante(&d);
}
