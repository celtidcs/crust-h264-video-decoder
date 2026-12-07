//! Barrera de la separación por tipos del cuadro MBAFF (`FrameDecoder<M, MBAFF>`).
//!
//! Comprueba el contrato del parámetro `MBAFF`:
//! - un decodificador creado sin `MBAFF` rechaza el estado MBAFF, porque sus ramas MBAFF no
//!   existen y lo ignorarían en silencio;
//! - con `MBAFF`, el estado se fija y se lee.

use crate::mb16::{FrameDecoder, GridPool, ParametrosCuadro, Profundidades};

/// Un cuadro de 1×2 macrobloques: un par, lo mínimo que acepta el estado MBAFF.
fn parametros() -> ParametrosCuadro {
    let mut p = ParametrosCuadro::para_prueba(26, 0);
    (p.mb_w, p.mb_h) = (1, 2);
    p
}

#[test]
fn un_decodificador_sin_mbaff_rechaza_el_estado_mbaff() {
    let mut fd: FrameDecoder<u8, false> =
        FrameDecoder::with_pool(parametros(), GridPool::default(), Profundidades::OCHO);
    assert!(fd.iniciar_mbaff().is_err());
    assert!(fd.mbaff().is_none());
}

#[test]
fn un_decodificador_mbaff_guarda_y_lee_su_estado() {
    let mut fd: FrameDecoder<u8, true> =
        FrameDecoder::with_pool(parametros(), GridPool::default(), Profundidades::OCHO);
    assert!(fd.mbaff().is_none());
    fd.iniciar_mbaff().unwrap();
    assert!(fd.mbaff().is_some());
    assert!(fd.mbaff_mut().is_some());
}
