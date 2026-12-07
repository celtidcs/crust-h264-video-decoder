//! Barrera de PAFF: en un campo 4:2:0 que se refiere al campo de paridad opuesta, el vector de
//! croma es el de luma ±2 (UIT-T H.264 tabla 8-10). Un `P_Skip` o un `B_Skip` a vector (0, 0) ya
//! no copia la croma de la referencia: la interpola a 2/8 de muestra. Las rutas rápidas que copian
//! o promedian sin interpolar (bandas de vector cero y racha cero-bi forzada) no valen entonces.
//!
//! La croma de las referencias crece 8 por fila de croma (`8 · y`). El campo actual es el
//! inferior y la referencia, el superior: `mvCLX[1] = 0 + 2`. En la fila 0, la ecuación 8-266 con
//! `xFracC = 0` e `yFracC = 2` da `((8 − 2) · 0 + 2 · 8 + 4) >> 3 = 2`. La copia daría 0.
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::almacen::Estructura;
use crate::dpb::{next_pic_id, RefFrame, CPAD, LPAD};
use crate::mb16::FrameDecoder;

/// Macrobloques de ancho y alto del campo de prueba: el (1, 1) tiene vecinos A, B y C.
const MB_W: usize = 3;
/// Véase [`MB_W`].
const MB_H: usize = 2;
/// Incremento de la croma de la referencia por fila de croma.
const PASO_FILA: usize = 8;
/// Croma interpolada en la fila 0 con `mvCLX[1] = 2` (ver la cabecera).
const INTERPOLADA: u8 = 2;
/// Croma copiada en la fila 0 con `mvCLX[1] = 0`.
const COPIADA: u8 = 0;

/// Plano de croma con relleno cuya fila `y` (recortada al plano) vale `PASO_FILA · y`.
fn croma_en_rampa(ccw: usize, cch: usize) -> Vec<u8> {
    let ancho = ccw + 2 * CPAD;
    (0..(cch + 2 * CPAD) * ancho)
        .map(|i| {
            let y = (i / ancho).saturating_sub(CPAD).min(cch - 1);
            (PASO_FILA * y) as u8
        })
        .collect()
}

/// Referencia de campo con luma plana y croma en rampa, de la paridad `estructura`.
fn referencia(estructura: Estructura, poc: i32) -> crate::Ref {
    let (cw, ch) = (MB_W * 16, MB_H * 16);
    Arc::new(RefFrame {
        planos: crate::muestra_dec::PlanosRef::Ocho([
            vec![100; (cw + 2 * LPAD) * (ch + 2 * LPAD)],
            croma_en_rampa(cw / 2, ch / 2),
            croma_en_rampa(cw / 2, ch / 2),
        ]),
        cw,
        ch,
        cch: ch / 2,
        poc,
        pic_id: next_pic_id(),
        estructura,
        id_almacen: 0,
        ..RefFrame::default()
    })
}

/// Campo inferior con la lista 0 `[l0]` y, si se da, un corte B con la lista 1 `[l1]`.
fn campo_inferior(l0: Estructura, l1: Option<Estructura>) -> FrameDecoder {
    let mut fd = FrameDecoder::new(
        MB_W,
        MB_H,
        26,
        0,
        vec![referencia(l0, 0)],
        1,
        false,
        false,
        l1.is_some(),
    );
    fd.set_campo(true);
    if let Some(l1) = l1 {
        fd.set_b_context(vec![referencia(l1, 8)], 1, true, 4, 0, false);
    }
    fd
}

/// Primera muestra de Cb reconstruida del macrobloque `(mb_x, mb_y)`.
fn cb(fd: &FrameDecoder, mb_x: usize, mb_y: usize) -> u8 {
    fd.rec_u[mb_y * fd.mbhc * fd.ccw + mb_x * 8]
}

#[test]
fn p_skip_cero_interpola_la_croma_del_campo_opuesto() {
    for (referida, esperada) in [
        (Estructura::Inferior, COPIADA),
        (Estructura::Superior, INTERPOLADA),
    ] {
        // Con y sin la cola de reconstrucción diferida (EDC), que tiene su propia banda de copia.
        for edc in [false, true] {
            let mut fd = campo_inferior(referida, None);
            fd.edc_active = edc;
            // Sin vecino A (mb_x = 0), cláusula 8.4.1.1 fija el vector (0, 0).
            fd.decode_p_skip(0, 0).expect("p_skip");
            fd.span_flush().expect("flush");
            fd.edc_flush().expect("edc");
            assert_eq!(
                cb(&fd, 0, 0),
                esperada,
                "referencia {referida:?}, EDC {edc}"
            );
        }
    }
}

#[test]
fn b_skip_cero_interpola_la_croma_del_campo_opuesto() {
    for (referida, esperada) in [
        (Estructura::Inferior, COPIADA),
        (Estructura::Superior, INTERPOLADA),
    ] {
        let mut fd = campo_inferior(referida, Some(referida));
        // Directo espacial sin vecinos: (0, 0) bipredicho con los índices 0 y 0.
        fd.decode_b_skip(0, 0).expect("b_skip");
        fd.bz_flush().expect("flush");
        assert_eq!(cb(&fd, 0, 0), esperada, "referencias {referida:?}");
    }
}

#[test]
fn b_skip_cero_uni_interpola_la_croma_del_campo_opuesto() {
    // El vecino A del (1, 0) predice solo con la lista 0, índice 0 y vector (0, 0); B y C no
    // existen. El directo espacial da refIdxL0 = 0, refIdxL1 = −1 y vector (0, 0): vía cero-uni.
    for (referida, esperada) in [
        (Estructura::Inferior, COPIADA),
        (Estructura::Superior, INTERPOLADA),
    ] {
        let mut fd = campo_inferior(referida, Some(referida));
        let w4 = MB_W * 4;
        for by in 0..4 {
            for bx in 0..4 {
                let i = by * w4 + bx;
                fd.ref_idx_y[i] = 0;
                fd.mv_y[i] = (0, 0);
                fd.ref_idx1[i] = -1;
                fd.inter_y[i] = true;
                fd.coded_y[i] = true;
            }
        }
        fd.decode_b_skip(1, 0).expect("b_skip");
        fd.bz_flush().expect("flush");
        assert_eq!(cb(&fd, 1, 0), esperada, "referencias {referida:?}");
    }
}

#[test]
fn una_referencia_desplazada_basta_para_cerrar_las_copias() {
    // Lista 0 del campo opuesto y lista 1 de la misma paridad: basta una referencia desplazada
    // para que no valga ninguna copia a vector cero.
    let mut fd = campo_inferior(Estructura::Superior, Some(Estructura::Inferior));
    assert!(fd.croma_cero_desplazada());
    let mut fd_igual = campo_inferior(Estructura::Inferior, Some(Estructura::Inferior));
    assert!(!fd_igual.croma_cero_desplazada());
    for f in [&mut fd, &mut fd_igual] {
        f.decode_b_skip(0, 0).expect("b_skip");
        f.bz_flush().expect("flush");
    }
    // Promedio de la lista 0 interpolada (2) y la lista 1 copiada (0): (2 + 0 + 1) >> 1 = 1.
    assert_eq!(cb(&fd, 0, 0), 1);
    assert_eq!(cb(&fd_igual, 0, 0), COPIADA);
}

#[test]
fn la_racha_cero_bi_forzada_no_vale_con_la_croma_desplazada() {
    for (referida, esperado) in [(Estructura::Inferior, true), (Estructura::Superior, false)] {
        let mut fd = campo_inferior(referida, Some(referida));
        // Dirección del (1, 1) = MB_W + 1: A = MB_W, B = 1 y C = 2.
        for vecino in [MB_W, 1, 2] {
            fd.bzero[vecino] = true;
        }
        assert_eq!(
            fd.b_skip_hot(1, 1).expect("b_skip_hot"),
            esperado,
            "referencias {referida:?}"
        );
    }
}

#[test]
fn un_cuadro_no_desplaza_la_croma() {
    // `campo` falso: la tabla 8-10 no se aplica aunque la referencia sea un campo.
    let fd = FrameDecoder::new(
        MB_W,
        MB_H,
        26,
        0,
        vec![referencia(Estructura::Superior, 0)],
        1,
        false,
        false,
        false,
    );
    assert!(!fd.croma_cero_desplazada());
}
