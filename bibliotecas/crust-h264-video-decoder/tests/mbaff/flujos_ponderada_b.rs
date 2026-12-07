//! Flujo sintético MBAFF de la ponderación explícita de un corte B (`weighted_bipred_idc` 1) con
//! macrobloques de campo que usan `refIdx > 1` (UIT-T H.264 08/2024, cláusula 8.4.2.3): en ellos el peso
//! es el de `refIdxLX >> 1` (8-284 y 8-285).

use super::entropia::{
    cabac_cbp_croma, cabac_mb_field_decoding, cabac_mb_type_b_bi_16x16, cabac_mb_type_b_l0_16x16,
    cabac_mvd_comp, cabac_ref_idx, cavlc_ref_idx, ctx, Codificador,
};
use super::flujos::{
    anadir_nal, cab_base, cabecera_corte_cabac, construir_pps_mbaff, construir_sps_mbaff,
    escribir_cabecera_corte, ConfigCorte, Entropia, PesosEntrada, TipoCorte, CABAC_INIT_IDC,
    MB_B_BI_16X16, MB_B_L0_16X16, NAL_CORTE_NO_REF, NAL_CORTE_REF, NAL_IDR, NAL_PPS, NAL_SPS,
    PERFIL_MAIN, PIC_INIT_QP,
};
use super::flujos_mbaff::{corte_mbaff_i_pcm, pares_cuadro_pcm};
use crust_h264_common::cavlc;
use crust_h264_common::BitWriter;

/// Referencias de cuadro de las listas del B (`num_ref_idx_lX_active_minus1` + 1).
const REFERENCIAS: u32 = 3;
/// `weighted_bipred_idc` 1: ponderación explícita en los cortes B (cláusula 7.4.2.2).
const BIPRED_EXPLICITA: u32 = 1;
/// `luma_log2_weight_denom` y `chroma_log2_weight_denom`.
const LOG2_WD: u32 = 3;
/// Pares de macrobloques de la imagen, en una fila (`32×32`).
const PARES: usize = 2;

/// Luma de las filas pares y de las impares, y croma `(Cb, Cr)`, de cada referencia I_PCM, por
/// orden de decodificación (F0, F1, F2).
pub const H5_REFERENCIAS: [((u8, u8), (u8, u8)); 3] = [
    ((40, 60), (80, 160)),
    ((120, 160), (104, 140)),
    ((200, 220), (90, 170)),
];

const fn pesos(y: (i32, i32), cb: (i32, i32), cr: (i32, i32)) -> PesosEntrada {
    PesosEntrada {
        log2_wd: LOG2_WD,
        w_y: y.0,
        o_y: y.1,
        w_cb: cb.0,
        o_cb: cb.1,
        w_cr: cr.0,
        o_cr: cr.1,
    }
}

/// Pesos de L0 = [F2, F1, F0] y de L1 = [F1, F2, F0] (cláusula 8.2.4.2.3: el B tiene el POC mayor, así
/// que L0 va por POC descendente y L1, igual a L0, cambia sus dos primeras entradas).
const PESOS_L0: [PesosEntrada; 3] = [
    pesos((8, 0), (8, 0), (8, 0)),
    pesos((12, -30), (6, 20), (10, -10)),
    pesos((5, 7), (9, 0), (7, 3)),
];
const PESOS_L1: [PesosEntrada; 3] = [
    pesos((4, 10), (8, 0), (8, 0)),
    pesos((6, -6), (4, 8), (12, -4)),
    pesos((10, 2), (7, 1), (5, 5)),
];

/// Macrobloque inter del B: `mb_type` y los `ref_idx` de L0 y de L1 (`None` si no usa L1).
struct MbB {
    mb_type: u32,
    ref_l0: u32,
    ref_l1: Option<u32>,
}

/// Par 0 de campo y par 1 de cuadro, en orden de decodificación (ver [`flujo_ponderada_explicita_b_en_campo`]).
const MBS: [MbB; 4] = [
    MbB {
        mb_type: MB_B_BI_16X16,
        ref_l0: 2,
        ref_l1: Some(2),
    },
    MbB {
        mb_type: MB_B_L0_16X16,
        ref_l0: 3,
        ref_l1: None,
    },
    MbB {
        mb_type: MB_B_BI_16X16,
        ref_l0: 1,
        ref_l1: Some(2),
    },
    MbB {
        mb_type: MB_B_L0_16X16,
        ref_l0: 2,
        ref_l1: None,
    },
];

/// **H5** (`32×32`, 2 × 1 pares, Main, sin filtro):
/// - F0 (IDR), F1 y F2 (I de referencia, POC 0, 2 y 4): `I_PCM` en pares de cuadro con las
///   muestras de [`H5_REFERENCIAS`].
/// - B (no de referencia, POC 6), tres referencias por lista y pesos explícitos [`PESOS_L0`] y
///   [`PESOS_L1`]: par 0 de campo con el superior `B_Bi_16x16` (`refIdxL0` 2, `refIdxL1` 2) y el
///   inferior `B_L0_16x16` (`refIdxL0` 3); par 1 de cuadro con el superior `B_Bi_16x16`
///   (`refIdxL0` 1, `refIdxL1` 2) y el inferior `B_L0_16x16` (`refIdxL0` 2). Todos con vectores
///   cero y sin residuo.
#[must_use]
pub fn flujo_ponderada_explicita_b_en_campo(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps_mbaff(PERFIL_MAIN, REFERENCIAS, 2, 1),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, BIPRED_EXPLICITA, false, false),
    );
    for (n, &((par, impar), (cb, cr))) in (0u32..).zip(H5_REFERENCIAS.iter()) {
        let mut cab = cab_base(
            if n == 0 {
                TipoCorte::Idr
            } else {
                TipoCorte::IRef
            },
            entropia,
        );
        cab.frame_num = n;
        cab.poc_lsb = 2 * n;
        let pares = pares_cuadro_pcm(
            PARES,
            1,
            |_, y| if y % 2 == 0 { par } else { impar },
            cb,
            cr,
        );
        let nal = if n == 0 { NAL_IDR } else { NAL_CORTE_REF };
        anadir_nal(&mut f, nal, &corte_mbaff_i_pcm(&cab, PARES, &pares));
    }
    let mut cab = cab_base(TipoCorte::BNoRef, entropia);
    cab.frame_num = 3;
    cab.poc_lsb = 6;
    cab.direct_spatial = true;
    cab.num_ref_l0 = Some(REFERENCIAS);
    cab.num_ref_l1 = Some(REFERENCIAS);
    cab.pesos_l0_lista = &PESOS_L0;
    cab.pesos_l1_lista = &PESOS_L1;
    let rbsp = match entropia {
        Entropia::Cavlc => corte_b_cavlc(&cab),
        Entropia::Cabac => corte_b_cabac(&cab),
    };
    anadir_nal(&mut f, NAL_CORTE_NO_REF, &rbsp);
    f
}

/// El corte B en CAVLC: `ref_idx_lX` es te(v) con `2 · 3` = 6 entradas en los macrobloques de
/// campo y 3 en los de cuadro; en los dos casos, ue(v) (cláusula 9.1.2).
fn corte_b_cavlc(cab: &ConfigCorte<'_>) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, cab);
    for (mb, datos) in MBS.iter().enumerate() {
        let campo = mb < 2;
        let entradas = if campo { 2 * REFERENCIAS } else { REFERENCIAS };
        w.write_ue(0); // mb_skip_run
        if mb % 2 == 0 {
            w.write_bit(campo); // mb_field_decoding_flag
        }
        w.write_ue(datos.mb_type);
        cavlc_ref_idx(&mut w, datos.ref_l0, entradas);
        if let Some(r1) = datos.ref_l1 {
            cavlc_ref_idx(&mut w, r1, entradas);
        }
        let vectores = if datos.ref_l1.is_some() { 4 } else { 2 };
        for _ in 0..vectores {
            w.write_se(0); // mvd_lX
        }
        cavlc::write_cbp_inter(&mut w, 0);
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// El corte B en CABAC, con el `ctxIdxInc` de cada elemento:
/// - `mb_skip_flag` (cláusula 9.3.3.1.1.1) y `mb_type` (cláusula 9.3.3.1.1.3): cada vecino disponible y no
///   saltado (ni directo) suma 1. A es el par 0 para el par 1 (tabla 6-4); B solo existe para el
///   inferior del par de cuadro (su superior).
/// - `mb_field_decoding_flag` (cláusula 9.3.3.1.1.2): 1 en el par 1, con el par izquierdo de campo.
/// - `ref_idx_lX` (cláusula 9.3.3.1.1.6, 9-12 y 9-13): el par 1 es de cuadro y su A, el MB 0, de campo
///   con `ref_idx_l0` y `ref_idx_l1` 2, mayores que 1: condTermFlagA = 1. El B del MB 3 es el MB 2, con
///   `ref_idx_l0` 1 > 0: condTermFlagB = 1.
/// - `mvd_lX` (cláusula 9.3.3.1.1.7): todos los vectores son cero, ctxIdxInc 0.
/// - `coded_block_pattern` (cláusula 9.3.3.1.1.4): vecinos con cbp 0, como en E15b.
fn corte_b_cabac(cab: &ConfigCorte<'_>) -> Vec<u8> {
    /// ctxIdxInc de `mb_skip_flag` y `mb_type`, y de `ref_idx_l0` y `ref_idx_l1`, de cada MB.
    const INC_VECINOS: [usize; 4] = [0, 0, 1, 2];
    const INC_REF: [usize; 4] = [0, 0, 1, 3];
    let mut r = cabecera_corte_cabac(cab);
    let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
    for (mb, datos) in MBS.iter().enumerate() {
        let campo = mb < 2;
        if mb == 2 {
            c.terminacion_0(); // end_of_slice_flag tras el par 0
        }
        c.decision(ctx::SKIP_B + INC_VECINOS[mb], 0);
        if mb % 2 == 0 {
            // El par 1 tiene a su izquierda el par 0, de campo.
            cabac_mb_field_decoding(&mut c, usize::from(mb > 0), campo);
        }
        if datos.ref_l1.is_some() {
            cabac_mb_type_b_bi_16x16(&mut c, INC_VECINOS[mb]);
        } else {
            cabac_mb_type_b_l0_16x16(&mut c, INC_VECINOS[mb]);
        }
        cabac_ref_idx(&mut c, INC_REF[mb], datos.ref_l0);
        if let Some(r1) = datos.ref_l1 {
            cabac_ref_idx(&mut c, INC_REF[mb], r1);
        }
        let vectores = if datos.ref_l1.is_some() { 2 } else { 1 };
        for _ in 0..vectores {
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
        }
        let (arriba, izquierda) = match mb {
            0 | 1 => (None, None),
            2 => (None, Some(0)),
            _ => (Some(0), Some(0)),
        };
        cabac_cbp_croma(&mut c, arriba, izquierda, 0);
    }
    r.extend(c.terminar());
    r
}
