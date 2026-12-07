//! Barrera (c): predicción ponderada explícita en cortes B (UIT-T H.264 cláusula 8.4.2.3.2).
//! Antes, un corte B con `weighted_bipred_idc == 1` se rechazaba (CVWP2_TOSHIBA_E).
use super::b_mc::{Mezcla, WEIGHTED_BIPRED_EXPLICITO};
use crate::mb16::FrameDecoder;
use crate::ponderacion::TablaPonderacion;

/// Muestra mezclada de una componente con la mezcla `m`.
fn mezcla(m: Mezcla, p: u8, q: u8) -> u8 {
    m.muestra(p, q, crust_h264_common::muestra::Bits8)
}

#[test]
fn ecuacion_8_301_con_redondeo_y_desplazamiento() {
    // ((100·3 + 200·5 + 2^2) >> 3) + ((4 + (−1) + 1) >> 1) = (1304 >> 3) + 2 = 163 + 2 = 165.
    let m = Mezcla::de_explicitos((3, 4), (5, -1), 2);
    assert_eq!(mezcla(m, 100, 200), 165);
}

#[test]
fn ecuacion_8_301_satura_arriba_y_abajo() {
    // ((255·64 + 255·64 + 2^5) >> 6) + 0 = 510 → Clip1 = 255.
    assert_eq!(
        mezcla(Mezcla::de_explicitos((64, 0), (64, 0), 5), 255, 255),
        255
    );
    // ((10·1 + 10·1 + 1) >> 1) + ((−100 + −100 + 1) >> 1) = 10 − 100 → Clip1 = 0.
    assert_eq!(
        mezcla(Mezcla::de_explicitos((1, -100), (1, -100), 0), 10, 10),
        0
    );
}

#[test]
fn los_pesos_implicitos_son_el_caso_log_wd_5_sin_desplazamiento() {
    // La fórmula de los implícitos que ya usaba el decodificador: (p·w0 + q·w1 + 32) >> 6.
    for (w0, w1) in [(32, 32), (16, 48), (80, -16)] {
        for (p, q) in [(0u8, 255u8), (17, 200), (255, 255)] {
            let esperado = ((i32::from(p) * w0 + i32::from(q) * w1 + 32) >> 6).clamp(0, 255) as u8;
            assert_eq!(
                mezcla(Mezcla::de_implicitos(Some((w0, w1))), p, q),
                esperado
            );
        }
    }
    assert_eq!(
        mezcla(Mezcla::de_implicitos(None), 10, 13),
        12,
        "promedio (10 + 13 + 1) >> 1"
    );
}

/// Decodificador de prueba de un corte B con la tabla de pesos dada.
fn decodificador(weighted_bipred_idc: u8, tabla: Option<TablaPonderacion>) -> FrameDecoder {
    let mut fd = FrameDecoder::new(1, 1, 26, 0, alloc::vec::Vec::new(), 0, false, false, true);
    fd.set_b_context(
        alloc::vec::Vec::new(),
        1,
        true,
        0,
        weighted_bipred_idc,
        false,
    );
    if let Some(t) = tabla {
        fd.set_weights(t);
    }
    fd
}

#[test]
fn mezclas_explicitas_de_la_tabla_del_corte_por_componente() {
    let tabla = TablaPonderacion {
        luma_log2_denom: 2,
        chroma_log2_denom: 3,
        luma: [alloc::vec![(3, 4)], alloc::vec![(5, -1)]],
        chroma: [
            alloc::vec![[(1, 0), (2, 1)]],
            alloc::vec![[(3, 2), (4, -3)]],
        ],
    };
    let fd = decodificador(WEIGHTED_BIPRED_EXPLICITO, Some(tabla));
    let [y, cb, cr] = fd.mezclas_bipred(0, 0).expect("mezclas");
    assert_eq!(y, Mezcla::de_explicitos((3, 4), (5, -1), 2));
    assert_eq!(cb, Mezcla::de_explicitos((1, 0), (3, 2), 3));
    // Cr: desplazamiento (1 + (−3) + 1) >> 1 = −1 (desplazamiento aritmético, cláusula 5.7).
    assert_eq!(cr, Mezcla::de_explicitos((2, 1), (4, -3), 3));
    assert!(
        fd.mezclas_bipred(1, 0).is_err(),
        "refIdx fuera de la tabla: incoherente"
    );
}

#[test]
fn sin_ponderacion_explicita_la_mezcla_es_la_de_siempre() {
    // idc 0 o 2 sin referencias: promedio en las tres componentes.
    for idc in [0u8, 2u8] {
        let fd = decodificador(idc, None);
        assert_eq!(
            fd.mezclas_bipred(0, 0).expect("mezclas"),
            [Mezcla::Promedio; 3]
        );
        assert!(!fd.ponderacion_explicita());
    }
}
