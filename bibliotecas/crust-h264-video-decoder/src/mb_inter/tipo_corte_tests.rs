//! Barrera (b): el tipo de corte es de cada corte (UIT-T H.264 cláusula 7.4.3, semántica de
//! `slice_type`, tabla 7-6), y una imagen puede mezclar cortes I, P y B. El contexto B que deja
//! un corte B no puede pasar al corte siguiente: antes, un corte I o P posterior a uno B se
//! decodificaba por la ruta B (CABAST3_Sony_E y CABASTBR3_Sony_B, «B without references»).
use crate::mb16::FrameDecoder;

/// Decodificador de prueba de 1×1 macrobloques de un perfil que admite cortes B.
fn decodificador() -> FrameDecoder {
    FrameDecoder::new(1, 1, 26, 0, alloc::vec::Vec::new(), 0, false, false, true)
}

#[test]
fn un_corte_que_no_es_b_no_hereda_el_contexto_b_del_anterior() {
    let mut fd = decodificador();
    fd.set_b_context(alloc::vec::Vec::new(), 1, true, 0, 0, false);
    assert!(fd.is_b, "calibración: set_b_context marca el corte como B");
    fd.begin_slice(26, alloc::vec::Vec::new(), 0);
    assert!(
        !fd.is_b,
        "cláusula 7.4.3: un corte nuevo no es B hasta que su cabecera lo diga"
    );
}

#[test]
fn un_corte_b_tras_otro_corte_sigue_siendo_b() {
    let mut fd = decodificador();
    fd.begin_slice(26, alloc::vec::Vec::new(), 0);
    fd.set_b_context(alloc::vec::Vec::new(), 1, true, 0, 0, false);
    assert!(fd.is_b);
}
