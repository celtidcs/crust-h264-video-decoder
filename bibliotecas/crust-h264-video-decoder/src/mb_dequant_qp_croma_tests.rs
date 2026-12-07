//! Barrera (a): la decuantización de croma usa el QPc de cada componente (UIT-T H.264
//! cláusula 8.5.8: qPOffset es `chroma_qp_index_offset` para Cb y `second_chroma_qp_index_offset` para Cr).
//! Antes, Cr usaba el desplazamiento de Cb (fallo corregido en la 0.2.0).
use crust_h264_common::predict::chroma_qp;

use crate::mb16::FrameDecoder;

/// Decodificador de prueba de 1×1 macrobloques con los desplazamientos de Cb y Cr dados.
fn decodificador(cb: i32, cr: i32) -> FrameDecoder {
    let mut fd = FrameDecoder::new(1, 1, 26, cb, alloc::vec::Vec::new(), 0, false, false, false);
    fd.chroma_qp_offset_cr = cr;
    fd
}

#[test]
fn cr_usa_second_chroma_qp_index_offset() {
    // Desplazamientos del PPS de FRExt_MMCO4_Sony_B (traza de la UIT): 3 para Cb y −2 para Cr.
    let fd = decodificador(3, -2);
    assert_eq!(fd.chroma_qps_for(30), [chroma_qp(33), chroma_qp(28)]);
    // Cb sigue igual por la función de una sola componente.
    assert_eq!(fd.chroma_qp_for(30), chroma_qp(33));
}

#[test]
fn sin_second_chroma_qp_index_offset_cr_vale_lo_mismo_que_cb() {
    let fd = FrameDecoder::new(1, 1, 26, 2, alloc::vec::Vec::new(), 0, false, false, false);
    assert_eq!(fd.chroma_qps_for(30), [chroma_qp(32), chroma_qp(32)]);
}

#[test]
fn cada_componente_se_limita_a_0_51_por_separado() {
    // qPI = Clip3(−QpBdOffsetC, 51, QPy + qPOffset) con 8 bits (cláusula 8.5.8).
    let fd = decodificador(-12, 99);
    assert_eq!(fd.chroma_qps_for(5), [chroma_qp(0), chroma_qp(51)]);
}
