//! Barrera de los cortes de distinto tipo en una imagen y el desbloqueo (UIT-T H.264 cláusula 7.4.3:
//! `slice_type` es de cada corte; solo los cortes B tienen lista 1, cláusula 8.4.2.1; la intensidad de
//! borde compara las imágenes de referencia y el número de vectores de cada bloque, cláusula 8.7.2.1).
//!
//! El desbloqueo intercalado deriva la fila `r` cuando empieza la fila `r + 1`, que puede caer ya
//! en el corte siguiente. Si ese corte es B, la fila de un corte P no debe empaquetarse con lista 1:
//! sus bloques usan un solo vector y el bS se calcula con eso. Lo medido en `CABAST3_Sony_E` y
//! `CABASTBR3_Sony_B` (diferencias de 1 a 4 niveles en las filas de la frontera P→B) era justo eso.
use alloc::sync::Arc;
use alloc::vec;

use crate::corte::FiltroCorte;
use crate::dpb::{next_pic_id, RefFrame};
use crate::mb16::FrameDecoder;

/// Identidad (POC) de la única referencia de la lista 0 en los dos cortes.
const REF_L0: i32 = 7;
/// Identidad de la referencia de la lista 1 del corte B.
const REF_L1: i32 = 9;
/// Bloques 4×4 de un macrobloque.
const BLOQUES_MB: usize = 16;

/// Imagen de 1×2 macrobloques: el 0 en un corte P y el 1 en un corte B posterior. Los dos son
/// inter, con la misma referencia de la lista 0, vector nulo y sin coeficientes; el del corte B no
/// usa la lista 1. El borde que los separa debe quedar con bS 0.
fn imagen_p_y_luego_b() -> FrameDecoder {
    let mut fd = FrameDecoder::new(1, 2, 26, 0, vec![], 1, false, false, true);
    fd.inter_y.fill(true);
    fd.ref_idx_y.fill(0);
    fd.ref_poc0 = vec![REF_L0];
    fd.ref_poc1 = vec![];
    fd.registrar_corte(0, FiltroCorte::POR_DEFECTO);
    // Empieza el corte B en el macrobloque 1: desde aquí el estado del decodificador es el suyo.
    fd.ref_poc1 = vec![REF_L1];
    fd.registrar_corte(1, FiltroCorte::POR_DEFECTO);
    fd
}

#[test]
fn la_fila_de_un_corte_p_no_se_empaqueta_con_lista_1_aunque_ya_haya_empezado_un_corte_b() {
    let mut fd = imagen_p_y_luego_b();
    // La fila 0 (corte P) se deriva cuando ya está en curso el corte B, como en el intercalado.
    fd.derive_bs_row(0).expect("fila 0");
    fd.derive_bs_row(1).expect("fila 1");
    assert_eq!(
        fd.bs_frame[0].v, [[0; 4]; 4],
        "bordes verticales del macrobloque P"
    );
    assert_eq!(
        fd.bs_frame[0].h[1..],
        [[0; 4]; 3],
        "bordes horizontales internos del P"
    );
    assert_eq!(
        fd.bs_frame[1].h[0], [0; 4],
        "borde P→B: misma referencia, un vector cada uno y sin coeficientes"
    );
}

#[test]
fn la_barrera_distingue_un_bloque_que_si_usa_lista_1() {
    // Control: si el macrobloque del corte B usa también la lista 1, el borde ya no es 0.
    let mut fd = imagen_p_y_luego_b();
    fd.ref_idx1[BLOQUES_MB..].fill(0);
    fd.derive_bs_row(0).expect("fila 0");
    fd.derive_bs_row(1).expect("fila 1");
    assert_ne!(fd.bs_frame[1].h[0], [0; 4]);
}

#[test]
fn la_fila_de_un_corte_b_conserva_su_lista_1_aunque_ya_haya_empezado_un_corte_p() {
    // Macrobloque 0 en un corte B que usa las dos listas; macrobloque 1 en un corte P posterior.
    let mut fd = FrameDecoder::new(1, 2, 26, 0, vec![], 1, false, false, true);
    fd.inter_y.fill(true);
    fd.ref_idx_y.fill(0);
    fd.ref_idx1[..BLOQUES_MB].fill(0);
    fd.ref_poc0 = vec![REF_L0];
    fd.ref_poc1 = vec![REF_L1];
    fd.registrar_corte(0, FiltroCorte::POR_DEFECTO);
    fd.ref_poc1 = vec![];
    fd.registrar_corte(1, FiltroCorte::POR_DEFECTO);
    // La fila 0 (corte B) se deriva con el corte P ya en curso.
    fd.derive_bs_row(0).expect("fila 0");
    fd.derive_bs_row(1).expect("fila 1");
    assert_eq!(
        fd.bs_frame[1].h[0], [1; 4],
        "borde B→P: dos vectores arriba y uno abajo dan bS 1 (cláusula 8.7.2.1)"
    );
}

#[test]
fn un_corte_que_no_es_b_no_conserva_la_lista_1_del_corte_b_anterior() {
    let referencia = |poc| {
        Arc::new(RefFrame {
            poc,
            pic_id: next_pic_id(),
            estructura: crate::almacen::Estructura::Cuadro,
            id_almacen: 0,
            ..RefFrame::default()
        })
    };
    let mut fd = FrameDecoder::new(1, 2, 26, 0, vec![referencia(0)], 1, false, false, true);
    fd.set_b_context(vec![referencia(8)], 1, true, 4, 0, true);
    assert_eq!(fd.ref_poc1.len(), 1, "el corte B tiene lista 1");
    fd.registrar_corte(0, FiltroCorte::POR_DEFECTO);
    // Corte P siguiente de la misma imagen.
    fd.begin_slice(26, vec![referencia(0)], 1);
    assert!(
        fd.refs1.is_empty(),
        "RefPicList1 no existe fuera de los cortes B"
    );
    assert!(fd.ref_poc1.is_empty());
    fd.registrar_corte(1, FiltroCorte::POR_DEFECTO);
    let corte_p = fd.cortes.get(1).expect("corte P registrado");
    assert!(
        corte_p.poc1.is_empty(),
        "el corte P se registra sin lista 1"
    );
}
