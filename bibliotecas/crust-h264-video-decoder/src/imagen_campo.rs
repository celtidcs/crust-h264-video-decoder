//! Referencias y salida de las secuencias con campos (UIT-T H.264 cláusulas 3.30, 3.53, 8.2.4.2.5 y
//! cláusula C.4.5).
//!
//! Un cuadro y cada uno de sus campos son imágenes de referencia distintas. Cada una lleva sus
//! planos con el relleno de sus propias filas, porque la compensación de movimiento lee fuera
//! del borde: el borde de un campo repite su primera y su última fila, no las del cuadro.
//! - Un cuadro decodificado de una secuencia con campos da además sus dos campos de referencia
//!   ([`campo_de_cuadro`]).
//! - Dos campos complementarios de referencia dan el cuadro de referencia del par
//!   ([`cuadro_de_campos`]).
//!
//! La salida es siempre un cuadro:
//! - el de dos campos complementarios es su entrelazado ([`cuadro_de_salida`]);
//! - un campo sin pareja sale entrelazado con un campo gris, como hace el modelo de referencia
//!   (JM 19.0, `ldecod/src/image.c`, `write_unpaired_field` y `clear_picture`).

use crate::almacen::Estructura;
use crate::campos::{campo_de, entrelazar, sin_relleno};
use crate::dpb::{next_pic_id, Coubicado, Ref, RefFrame, CPAD, LPAD};
use crate::fotograma::{DecodedFrame, Frame};
use crate::mb16::Recorte;
use crate::muestra_dec::{MuestraDec, PlanosRef};
use crate::recorte::DimensionesFotograma;
use crust_h264_common::inter::pad_plane_into;
use crust_h264_common::muestra::Muestra;

#[allow(unused_imports)]
use alloc::vec::Vec;

/// Ancho de los planos de croma de una referencia: `cw / 2` (el mismo que usa
/// [`RefFrame::cstride`], también en monocromo, con planos neutros).
fn ancho_croma(cw: usize) -> usize {
    cw / 2
}

/// Planos `[Y, Cb, Cr]` sin relleno de una referencia, o `None` si no son de muestras `M`.
fn planos_sin_relleno<M: MuestraDec>(r: &RefFrame) -> Option<[Vec<M>; 3]> {
    let [y, u, v] = M::planos_ref(&r.planos)?;
    let ccw = ancho_croma(r.cw);
    Some([
        sin_relleno(y, r.cw, r.ch, LPAD),
        sin_relleno(u, ccw, r.cch, CPAD),
        sin_relleno(v, ccw, r.cch, CPAD),
    ])
}

/// Referencia nueva con los planos sin relleno `planos` de `cw × ch` luma (`cw / 2 × cch` croma),
/// ya acolchados, con el estado de `base` y sin movimiento propio: el directo lo busca en `col`.
fn con_planos<M: MuestraDec>(
    base: &RefFrame,
    [y, u, v]: [Vec<M>; 3],
    (cw, ch, cch): (usize, usize, usize),
    (estructura, poc): (Estructura, i32),
    col: Coubicado,
) -> RefFrame {
    let ccw = ancho_croma(cw);
    RefFrame {
        planos: M::a_planos_ref([
            pad_plane_into(Vec::new(), &y, cw, ch, LPAD),
            pad_plane_into(Vec::new(), &u, ccw, cch, CPAD),
            pad_plane_into(Vec::new(), &v, ccw, cch, CPAD),
        ]),
        cw,
        ch,
        cch,
        frame_num: base.frame_num,
        poc,
        long_term: base.long_term,
        long_term_idx: base.long_term_idx,
        non_existing: base.non_existing,
        pic_id: next_pic_id(),
        estructura,
        id_almacen: base.id_almacen,
        col,
        ..RefFrame::default()
    }
}

/// Una copia de `r` con solo su movimiento (sin planos): lo que el directo lee de una imagen
/// coubicada. Es una copia y no un `Arc` de `r` para que el marcado del DPB, que modifica las
/// referencias guardadas, no tenga que clonar planos compartidos.
fn solo_movimiento(r: &RefFrame) -> Ref {
    alloc::sync::Arc::new(RefFrame {
        planos: PlanosRef::default(),
        cw: r.cw,
        ch: r.ch,
        cch: r.cch,
        frame_num: r.frame_num,
        poc: r.poc,
        mv: r.mv.clone(),
        ref_idx: r.ref_idx.clone(),
        mv1: r.mv1.clone(),
        ref_idx1: r.ref_idx1.clone(),
        ref_col: r.ref_col.clone(),
        w4: r.w4,
        long_term: r.long_term,
        long_term_idx: r.long_term_idx,
        non_existing: r.non_existing,
        pic_id: r.pic_id,
        estructura: r.estructura,
        id_almacen: r.id_almacen,
        col: Coubicado::Propio,
    })
}

fn campo_de_cuadro_m<M: MuestraDec>(
    cuadro: &Ref,
    inferior: bool,
    poc: i32,
    movimiento: &Ref,
) -> Option<RefFrame> {
    let [y, u, v] = planos_sin_relleno::<M>(cuadro)?;
    let (cw, ch, cch) = (cuadro.cw, cuadro.ch, cuadro.cch);
    let ccw = ancho_croma(cw);
    let planos = [
        campo_de(&y, cw, ch, inferior),
        campo_de(&u, ccw, cch, inferior),
        campo_de(&v, ccw, cch, inferior),
    ];
    let estructura = if inferior {
        Estructura::Inferior
    } else {
        Estructura::Superior
    };
    Some(con_planos(
        cuadro,
        planos,
        (cw, ch / 2, cch / 2),
        (estructura, poc),
        Coubicado::DelCuadro(movimiento.clone()),
    ))
}

/// El campo superior (`inferior` falso) o inferior de un cuadro de referencia decodificado, con
/// `poc` (su `TopFieldOrderCnt` o `BottomFieldOrderCnt`, cláusula 8.2.1). Su movimiento de imagen
/// coubicada es `movimiento`, el del cuadro.
fn campo_de_cuadro(cuadro: &Ref, inferior: bool, poc: i32, movimiento: &Ref) -> Option<RefFrame> {
    match cuadro.planos {
        PlanosRef::Ocho(_) => campo_de_cuadro_m::<u8>(cuadro, inferior, poc, movimiento),
        PlanosRef::Altos(_) => campo_de_cuadro_m::<u16>(cuadro, inferior, poc, movimiento),
    }
}

/// Los dos campos de referencia (superior, inferior) de un cuadro de referencia decodificado de
/// una secuencia con campos, con los órdenes `orden` del cuadro.
///
/// # Errors
/// `Inconsistent` si al cuadro le falta algún orden o sus planos no son de un tipo de muestra.
pub(crate) fn campos_de_cuadro(
    cuadro: &Ref,
    orden: crate::poc::OrdenCampos,
) -> Result<[Ref; 2], crate::error::DecodeError> {
    let falta = crate::error::DecodeError::Inconsistent("campos de un cuadro de referencia");
    let (Some(poc_sup), Some(poc_inf)) = (orden.superior, orden.inferior) else {
        return Err(falta);
    };
    let movimiento = solo_movimiento(cuadro);
    let sup = campo_de_cuadro(cuadro, false, poc_sup, &movimiento).ok_or(falta.clone())?;
    let inf = campo_de_cuadro(cuadro, true, poc_inf, &movimiento).ok_or(falta)?;
    Ok([alloc::sync::Arc::new(sup), alloc::sync::Arc::new(inf)])
}

fn cuadro_de_campos_m<M: MuestraDec>(superior: &Ref, inferior: &Ref, poc: i32) -> Option<RefFrame> {
    let [ys, us, vs] = planos_sin_relleno::<M>(superior)?;
    let [yi, ui, vi] = planos_sin_relleno::<M>(inferior)?;
    let (cw, ch, cch) = (superior.cw, superior.ch, superior.cch);
    let ccw = ancho_croma(cw);
    let planos = [
        entrelazar(&ys, &yi, cw, ch),
        entrelazar(&us, &ui, ccw, cch),
        entrelazar(&vs, &vi, ccw, cch),
    ];
    Some(con_planos(
        superior,
        planos,
        (cw, 2 * ch, 2 * cch),
        (Estructura::Cuadro, poc),
        Coubicado::DeLosCampos([solo_movimiento(superior), solo_movimiento(inferior)]),
    ))
}

/// El cuadro de referencia de dos campos complementarios de referencia, con `poc` (ec. 8-1: el
/// menor de los dos).
fn cuadro_de_campos(superior: &Ref, inferior: &Ref, poc: i32) -> Option<RefFrame> {
    match superior.planos {
        PlanosRef::Ocho(_) => cuadro_de_campos_m::<u8>(superior, inferior, poc),
        PlanosRef::Altos(_) => cuadro_de_campos_m::<u16>(superior, inferior, poc),
    }
}

/// El cuadro de referencia de un par complementario a partir de sus dos campos de referencia, en
/// el orden en que se decodificaron.
///
/// # Errors
/// `Inconsistent` si los dos campos no son de paridad opuesta o de un mismo tipo de muestra.
pub(crate) fn cuadro_del_par(
    primero: &Ref,
    segundo: &Ref,
) -> Result<RefFrame, crate::error::DecodeError> {
    let (sup, inf) = match (primero.estructura, segundo.estructura) {
        (Estructura::Superior, Estructura::Inferior) => (primero, segundo),
        (Estructura::Inferior, Estructura::Superior) => (segundo, primero),
        _ => return Err(crate::error::DecodeError::Inconsistent("paridades del par")),
    };
    if sup.planos.son_de_16_bits() != inf.planos.son_de_16_bits() {
        return Err(crate::error::DecodeError::Inconsistent(
            "campos de distinto tipo de muestra",
        ));
    }
    cuadro_de_campos(sup, inf, sup.poc.min(inf.poc))
        .ok_or(crate::error::DecodeError::Inconsistent("cuadro del par"))
}

/// Un campo del mismo tamaño y formato que `f` con todas sus muestras en el valor neutro
/// 1 << (BitDepth − 1) de cada componente (JM `clear_picture`).
fn campo_gris<M: Muestra + Copy>(f: &Frame<M>) -> Frame<M> {
    let gris = |bits: u8| M::de_i32(1 << (bits - 1));
    Frame {
        y: alloc::vec![gris(f.bit_depth_luma); f.y.len()],
        u: alloc::vec![gris(f.bit_depth_chroma); f.u.len()],
        v: alloc::vec![gris(f.bit_depth_chroma); f.v.len()],
        ..*f
    }
}

/// Entrelaza dos campos sin recorte y aplica el recorte del cuadro.
fn entrelazar_y_recortar<M: Muestra + Copy>(
    superior: &Frame<M>,
    inferior: &Frame<M>,
    recorte: Recorte,
) -> Frame<M> {
    let (ancho, alto_campo) = (superior.width, superior.height);
    let (ccw, cch) = (superior.chroma_width(), superior.chroma_height());
    let croma = |s: &[M], i: &[M]| {
        if ccw == 0 {
            Vec::new()
        } else {
            entrelazar(s, i, ccw, cch)
        }
    };
    recorte.aplicar(
        DimensionesFotograma {
            ancho,
            alto: 2 * alto_campo,
        },
        superior.chroma_format,
        (
            u32::from(superior.bit_depth_luma),
            u32::from(superior.bit_depth_chroma),
        ),
        [
            entrelazar(&superior.y, &inferior.y, ancho, alto_campo),
            croma(&superior.u, &inferior.u),
            croma(&superior.v, &inferior.v),
        ],
    )
}

/// Un campo decodificado y sin recortar, a la espera de su pareja para salir.
pub(crate) struct CampoDeSalida {
    /// Las muestras del campo, sin recorte.
    pub(crate) fotograma: DecodedFrame,
    /// `bottom_field_flag`.
    pub(crate) inferior: bool,
}

/// El cuadro de salida de dos campos complementarios (cualquier orden), recortado.
///
/// # Errors
/// `Inconsistent` si los dos campos no tienen el mismo tipo de muestra.
pub(crate) fn cuadro_de_salida(
    a: CampoDeSalida,
    b: CampoDeSalida,
    recorte: Recorte,
) -> Result<DecodedFrame, crate::error::DecodeError> {
    let (sup, inf) = if a.inferior { (b, a) } else { (a, b) };
    match (sup.fotograma, inf.fotograma) {
        (DecodedFrame::Bits8(s), DecodedFrame::Bits8(i)) => {
            Ok(DecodedFrame::Bits8(entrelazar_y_recortar(&s, &i, recorte)))
        }
        (DecodedFrame::Bits16(s), DecodedFrame::Bits16(i)) => {
            Ok(DecodedFrame::Bits16(entrelazar_y_recortar(&s, &i, recorte)))
        }
        _ => Err(crate::error::DecodeError::Inconsistent(
            "campos de distinto tipo de muestra",
        )),
    }
}

/// El cuadro de salida de un campo sin pareja: el campo y un campo gris en el lugar del otro.
pub(crate) fn cuadro_de_campo_suelto(campo: CampoDeSalida, recorte: Recorte) -> DecodedFrame {
    fn suelto<M: Muestra + Copy>(f: &Frame<M>, inferior: bool, recorte: Recorte) -> Frame<M> {
        let gris = campo_gris(f);
        if inferior {
            entrelazar_y_recortar(&gris, f, recorte)
        } else {
            entrelazar_y_recortar(f, &gris, recorte)
        }
    }
    match &campo.fotograma {
        DecodedFrame::Bits8(f) => DecodedFrame::Bits8(suelto(f, campo.inferior, recorte)),
        DecodedFrame::Bits16(f) => DecodedFrame::Bits16(suelto(f, campo.inferior, recorte)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fotograma::ChromaFormat;

    /// Campo 4:2:0 de 4 × 2 con la luma `base + índice` y la croma `base + 100 + índice`.
    fn campo(base: u8) -> Frame<u8> {
        Frame {
            width: 4,
            height: 2,
            chroma_format: ChromaFormat::Yuv420,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            y: (0..8).map(|i| base + i).collect(),
            u: (0..2).map(|i| base + 100 + i).collect(),
            v: (0..2).map(|i| base + 120 + i).collect(),
        }
    }

    fn de_salida(base: u8, inferior: bool) -> CampoDeSalida {
        CampoDeSalida {
            fotograma: DecodedFrame::Bits8(campo(base)),
            inferior,
        }
    }

    #[test]
    fn el_cuadro_de_salida_entrelaza_superior_en_las_pares_en_cualquier_orden() {
        let esperado = Frame {
            height: 4,
            y: alloc::vec![0, 1, 2, 3, 50, 51, 52, 53, 4, 5, 6, 7, 54, 55, 56, 57],
            u: alloc::vec![100, 101, 150, 151],
            v: alloc::vec![120, 121, 170, 171],
            ..campo(0)
        };
        for (a, b) in [(false, true), (true, false)] {
            let (x, y) = (
                de_salida(if a { 50 } else { 0 }, a),
                de_salida(if b { 50 } else { 0 }, b),
            );
            let f = cuadro_de_salida(x, y, Recorte::default()).expect("mismo tipo");
            assert_eq!(f, DecodedFrame::Bits8(esperado.clone()));
        }
    }

    #[test]
    fn un_campo_suelto_sale_con_la_otra_mitad_gris() {
        let f = cuadro_de_campo_suelto(de_salida(0, true), Recorte::default());
        let DecodedFrame::Bits8(f) = f else {
            panic!("8 bits")
        };
        assert_eq!(
            f.y,
            [128, 128, 128, 128, 0, 1, 2, 3, 128, 128, 128, 128, 4, 5, 6, 7]
        );
        assert_eq!(f.u, [128, 128, 100, 101]);
    }

    #[test]
    fn el_recorte_se_aplica_al_cuadro_entrelazado() {
        // 4:2:0: una unidad de recorte inferior son 2 filas de luma del cuadro.
        let recorte = Recorte {
            abajo: 1,
            ..Recorte::default()
        };
        let f = cuadro_de_salida(de_salida(0, false), de_salida(50, true), recorte).expect("ok");
        assert_eq!(f.height(), 2);
        assert_eq!(f.as_bits8().expect("8").y, [0, 1, 2, 3, 50, 51, 52, 53]);
    }

    /// Referencia de cuadro 4:2:0 de 2 × 4 con la luma `10 · fila + columna`.
    fn cuadro_ref() -> Ref {
        let y: Vec<u8> = (0..4u8)
            .flat_map(|f| (0..2u8).map(move |c| 10 * f + c))
            .collect();
        let u: Vec<u8> = alloc::vec![200, 201];
        let pad = |p: &[u8], w, h, r| pad_plane_into(Vec::new(), p, w, h, r);
        alloc::sync::Arc::new(RefFrame {
            planos: PlanosRef::Ocho([
                pad(&y, 2, 4, LPAD),
                pad(&u, 1, 2, CPAD),
                pad(&u, 1, 2, CPAD),
            ]),
            cw: 2,
            ch: 4,
            cch: 2,
            frame_num: 3,
            id_almacen: 77,
            ..RefFrame::default()
        })
    }

    #[test]
    fn los_campos_de_un_cuadro_tienen_sus_filas_su_relleno_y_su_almacen() {
        let c = cuadro_ref();
        let mov = solo_movimiento(&c);
        let inf = campo_de_cuadro(&c, true, 9, &mov).expect("8 bits");
        assert_eq!(
            (
                inf.ch,
                inf.cch,
                inf.estructura,
                inf.poc,
                inf.frame_num,
                inf.id_almacen
            ),
            (2, 1, Estructura::Inferior, 9, 3, 77)
        );
        assert!(matches!(inf.col, Coubicado::DelCuadro(_)));
        let y = inf.plano_luma::<u8>();
        let fila = |f: usize| &y[(LPAD + f) * inf.lstride() + LPAD..][..2];
        assert_eq!((fila(0), fila(1)), (&[10, 11][..], &[30, 31][..]));
        // El relleno de abajo repite la última fila del campo (la 3 del cuadro), no otra.
        let ultima = (LPAD + 2 + LPAD - 1) * inf.lstride() + LPAD;
        assert_eq!(&y[ultima..ultima + 2], &[30, 31]);
    }

    #[test]
    fn el_cuadro_de_dos_campos_es_su_entrelazado() {
        let c = cuadro_ref();
        let orden = crate::poc::OrdenCampos {
            superior: Some(4),
            inferior: Some(5),
        };
        let [sup, inf] = campos_de_cuadro(&c, orden).expect("campos");
        assert_eq!((sup.poc, inf.poc), (4, 5));
        // En cualquier orden de decodificación.
        let r = cuadro_del_par(&inf, &sup).expect("cuadro");
        assert_eq!(
            (r.ch, r.cch, r.estructura, r.poc),
            (4, 2, Estructura::Cuadro, 4)
        );
        assert_eq!(planos_sin_relleno::<u8>(&r), planos_sin_relleno::<u8>(&c));
        assert!(matches!(r.col, Coubicado::DeLosCampos(_)));
    }
}
