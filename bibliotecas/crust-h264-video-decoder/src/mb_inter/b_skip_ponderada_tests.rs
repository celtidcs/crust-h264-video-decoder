//! Barrera (c): las rutas rápidas de B_Skip con directo espacial (copias y promedios sin
//! pesos, diferidos o no) no se usan con predicción ponderada explícita (UIT-T H.264 cláusula 8.4.2.3.2):
//! esos macrobloques se compensan por `b_mc`, que aplica la tabla de pesos del corte.
//!
//! Referencias planas: la de la lista 0 vale 100 y la de la lista 1, 200. Con pesos explícitos
//! (2, 0) para la lista 0 y (0, 0) para la lista 1 y `logWD` = 0, la ecuación 8-301 da
//! `((100·2 + 200·0 + 1) >> 1) + 0 = 100`; el promedio sin pesos daría `(100 + 200 + 1) >> 1 = 150`.
use alloc::sync::Arc;
use alloc::vec;

use super::b_mc::WEIGHTED_BIPRED_EXPLICITO;
use crate::dpb::{next_pic_id, RefFrame, CPAD, LPAD};
use crate::mb16::FrameDecoder;
use crate::ponderacion::TablaPonderacion;

/// Macrobloques de ancho y alto de la imagen de prueba: el (1, 1) tiene vecinos A, B y C.
const MB_W: usize = 3;
/// Véase [`MB_W`].
const MB_H: usize = 2;
/// Valor de la referencia de la lista 0.
const VALOR_L0: u8 = 100;
/// Valor de la referencia de la lista 1.
const VALOR_L1: u8 = 200;
/// Resultado de la mezcla ponderada explícita (ver la cabecera).
const PONDERADA: u8 = 100;
/// Resultado del promedio sin pesos.
const PROMEDIO: u8 = 150;
/// POC de la imagen actual, entre las dos referencias (0 y 8).
const POC_ACTUAL: i32 = 4;

/// Referencia plana de valor `valor`, con los bordes rellenados que espera la compensación.
fn referencia(valor: u8, poc: i32) -> crate::Ref {
    let (cw, ch) = (MB_W * 16, MB_H * 16);
    Arc::new(RefFrame {
        planos: crate::muestra_dec::PlanosRef::Ocho([
            vec![valor; (cw + 2 * LPAD) * (ch + 2 * LPAD)],
            vec![valor; (cw / 2 + 2 * CPAD) * (ch / 2 + 2 * CPAD)],
            vec![valor; (cw / 2 + 2 * CPAD) * (ch / 2 + 2 * CPAD)],
        ]),
        cw,
        ch,
        cch: ch / 2,
        poc,
        pic_id: next_pic_id(),
        estructura: crate::almacen::Estructura::Cuadro,
        id_almacen: 0,
        ..RefFrame::default()
    })
}

/// Decodificador de un corte B con directo espacial y el `weighted_bipred_idc` dado; con 1, la
/// tabla de pesos de la cabecera.
fn decodificador(weighted_bipred_idc: u8) -> FrameDecoder {
    let mut fd = FrameDecoder::new(
        MB_W,
        MB_H,
        26,
        0,
        vec![referencia(VALOR_L0, 0)],
        1,
        false,
        false,
        true,
    );
    fd.set_b_context(
        vec![referencia(VALOR_L1, 8)],
        1,
        true,
        POC_ACTUAL,
        weighted_bipred_idc,
        false,
    );
    if weighted_bipred_idc == WEIGHTED_BIPRED_EXPLICITO {
        fd.set_weights(TablaPonderacion {
            luma_log2_denom: 0,
            chroma_log2_denom: 0,
            luma: [vec![(2, 0)], vec![(0, 0)]],
            chroma: [vec![[(2, 0), (2, 0)]], vec![[(0, 0), (0, 0)]]],
        });
    }
    fd
}

/// Muestra de luma reconstruida (sin relleno) en la esquina superior izquierda del macrobloque.
fn luma(fd: &FrameDecoder, mb_x: usize, mb_y: usize) -> u8 {
    fd.rec_y[mb_y * 16 * fd.cw + mb_x * 16]
}

#[test]
fn b_skip_sin_vecinos_promedia_sin_pesos_por_la_ruta_rapida() {
    // Control: sin pesos explícitos, el B_Skip (0, 0) sin vecinos deriva (0, 0) bipredicho y
    // pasa por la ruta rápida cero-bi: la prueba de abajo mide de verdad esa ruta.
    let mut fd = decodificador(0);
    fd.decode_b_skip(0, 0).expect("b_skip");
    fd.bz_flush().expect("flush");
    assert_eq!(luma(&fd, 0, 0), PROMEDIO);
}

#[test]
fn b_skip_con_pesos_explicitos_no_usa_la_ruta_rapida() {
    let mut fd = decodificador(WEIGHTED_BIPRED_EXPLICITO);
    fd.decode_b_skip(0, 0).expect("b_skip");
    fd.bz_flush().expect("flush");
    assert_eq!(
        luma(&fd, 0, 0),
        PONDERADA,
        "cláusula 8.4.2.3.2: B_Skip con la tabla de pesos"
    );
}

#[test]
fn el_arranque_cero_bi_forzado_no_vale_con_pesos_explicitos() {
    // Vecinos A, B y C del macrobloque (1, 1) marcados como cero-bi: sin pesos explícitos, la
    // continuación forzada lo difiere como promedio (control); con pesos, debe rechazarla.
    for (idc, esperado) in [(0u8, true), (WEIGHTED_BIPRED_EXPLICITO, false)] {
        let mut fd = decodificador(idc);
        // Dirección del (1, 1) = MB_W + 1: A = MB_W, B = 1 y C = 2.
        for vecino in [MB_W, 1, 2] {
            fd.bzero[vecino] = true;
        }
        assert_eq!(
            fd.b_skip_hot(1, 1).expect("b_skip_hot"),
            esperado,
            "weighted_bipred_idc = {idc}"
        );
    }
}
