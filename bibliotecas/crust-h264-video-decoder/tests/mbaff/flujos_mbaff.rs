//! Generadores de flujos sintéticos H.264 **MBAFF** (segundo bloque de las barreras: `E12..E16c`, `R3a` y
//! `R3b`, UIT-T H.264 V15, 08/2024).
//!
//! Todos los flujos activan `frame_mbs_only_flag = 0` y `mb_adaptive_frame_field_flag = 1`, con
//! `field_pic_flag = 0` (`MbaffFrameFlag = 1`, ec. 7-27), en **CAVLC y CABAC**.

use super::entropia::{
    cabac_bloque_16, cabac_cbp_croma, cabac_intra_chroma_pred_mode, cabac_intra_pred_mode,
    cabac_mb_field_decoding, cabac_mb_qp_delta, cabac_mb_type_b_bi_16x16, cabac_mb_type_b_direct,
    cabac_mb_type_b_l0_16x16, cabac_mb_type_i16, cabac_mb_type_i_nxn, cabac_mb_type_p_i16,
    cabac_mb_type_p_i_nxn, cabac_mb_type_p_i_pcm, cabac_mb_type_p_l0_16x16, cabac_mvd_comp,
    cabac_ref_idx, cabac_transform_size_8x8, cavlc_intra_pred_mode, cavlc_ref_idx, ctx,
    empaquetar_pcm_420_8b, escribir_pcm_420_8b, Codificador, EstructuraMb, CTX_I16_DC,
    CTX_LUMA_4X4, MODELO_I,
};
use super::flujos::{
    anadir_nal, cab_base, cabecera_corte_cabac, construir_pps_mbaff, construir_sps_mbaff,
    escribir_cabecera_corte, ConfigCorte, Entropia, Pcm420, PesosEntrada, TipoCorte,
    CABAC_INIT_IDC, FILTRO_ACTIVO, FILTRO_SIN_BORDES_CORTE, MB_B_BI_16X16, MB_B_L0_16X16,
    MB_I16_DC_0_0, MB_I_NXN, MB_I_PCM, MB_P_I16_DC_0_0, MB_P_I_NXN, MB_P_I_PCM, MB_P_L0_16X16,
    MODO_CROMA_DC, MODO_DC, NAL_CORTE_NO_REF, NAL_CORTE_REF, NAL_IDR, NAL_PPS, NAL_SPS,
    PERFIL_HIGH, PERFIL_MAIN, PIC_INIT_QP, SIN_FILTRO,
};
use crust_h264_common::cavlc;
use crust_h264_common::BitWriter;

const DELTA_QP_CADA_MB: i32 = 6;
const NIVEL_DC_QP: i32 = 4;
const MODO_DIAGONAL_ABAJO_IZQUIERDA: u32 = 3;
const INDICE_BLOQUE_C_SIN_VECINO: usize = 5;
const MB_B_DIRECT: u32 = 0;
// I_PCM aporta condTermFlag=0 en luma y 1 en ambos bins de croma (cláusula 9.3.3.1.1.4).
const CBP_VECINO_PCM: u8 = 0x2f;

/// Dos I_16x16 del mismo par cambian el QP de 26 a 32 y después a 38.
pub fn flujo_qp_inferior(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 1, 1, 1));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, false, false),
    );
    let cab = cab_base(TipoCorte::Idr, entropia);
    let mut dc = [0; 16];
    dc[0] = NIVEL_DC_QP;
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &cab);
            w.write_bit(false);
            for _ in 0..2 {
                w.write_ue(MB_I16_DC_0_0);
                w.write_ue(MODO_CROMA_DC);
                w.write_se(DELTA_QP_CADA_MB);
                cavlc::encode_residual_block(&mut w, &dc, 16, 0);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            cabac_mb_field_decoding(&mut c, 0, false);
            for inc in [0, 1] {
                cabac_mb_type_i16(&mut c, inc, false, 0, MODO_DC);
                cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
                cabac_mb_qp_delta(&mut c, DELTA_QP_CADA_MB, inc != 0);
                cabac_bloque_16(&mut c, &dc, CTX_I16_DC, EstructuraMb::Cuadro, true, true);
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// La última partición de la fila superior del MB inferior necesita extender la muestra D.
/// El siguiente par tiene muestras distintas y queda fuera de C para una mitad inferior de cuadro.
pub fn flujo_intra_c_inferior(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 1, 2, 1));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, false, false),
    );
    let cab = cab_base(TipoCorte::Idr, entropia);
    let mut superior = Pcm420::uniforme(0, 128, 128);
    let fila: [u8; 16] = core::array::from_fn(|x| (40 + 4 * x) as u8);
    for muestras in superior.y.chunks_exact_mut(fila.len()) {
        muestras.copy_from_slice(&fila);
    }
    let otro = Pcm420::uniforme(210, 128, 128);
    let modo = |i| {
        if i == INDICE_BLOQUE_C_SIN_VECINO {
            MODO_DIAGONAL_ABAJO_IZQUIERDA
        } else {
            MODO_DC
        }
    };
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &cab);
            w.write_bit(false);
            w.write_ue(MB_I_PCM);
            escribir_pcm_420_8b(&mut w, &superior.y, &superior.cb, &superior.cr);
            w.write_ue(MB_I_NXN);
            for i in 0..16 {
                cavlc_intra_pred_mode(&mut w, modo(i), MODO_DC);
            }
            w.write_ue(MODO_CROMA_DC);
            cavlc::write_cbp_intra(&mut w, 0);
            w.write_bit(false);
            for _ in 0..2 {
                w.write_ue(MB_I_PCM);
                escribir_pcm_420_8b(&mut w, &otro.y, &otro.cb, &otro.cr);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            cabac_mb_field_decoding(&mut c, 0, false);
            c.decision(ctx::MB_TYPE_I, 1);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_420_8b(
                &superior.y,
                &superior.cb,
                &superior.cr,
            ));
            c.reiniciar_motor();
            cabac_mb_type_i_nxn(&mut c, 1);
            for i in 0..16 {
                cabac_intra_pred_mode(&mut c, modo(i), MODO_DC);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
            cabac_cbp_croma(&mut c, Some(CBP_VECINO_PCM), None, 0);
            c.terminacion_0();
            cabac_mb_field_decoding(&mut c, 0, false);
            for _ in 0..2 {
                c.decision(ctx::MB_TYPE_I + 1, 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_420_8b(&otro.y, &otro.cb, &otro.cr));
                c.reiniciar_motor();
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

/// Construye un corte I MBAFF compuesto por pares `I_PCM` `(es_campo, mb_sup, mb_inf)` (cláusula 7.3.4
/// : sin `end_of_slice_flag` en el MB superior del par).
pub(super) fn corte_mbaff_i_pcm(
    cab: &ConfigCorte<'_>,
    ancho_pares: usize,
    pares: &[(bool, Pcm420, Pcm420)],
) -> Vec<u8> {
    match cab.entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for (es_campo, sup, inf) in pares {
                w.write_bit(*es_campo);
                w.write_ue(MB_I_PCM);
                escribir_pcm_420_8b(&mut w, &sup.y, &sup.cb, &sup.cr);
                w.write_ue(MB_I_PCM);
                escribir_pcm_420_8b(&mut w, &inf.y, &inf.cb, &inf.cr);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP + cab.slice_qp_delta, MODELO_I);
            for (p_idx, (es_campo, sup, inf)) in pares.iter().enumerate() {
                if p_idx > 0 {
                    c.terminacion_0();
                }
                let px = p_idx % ancho_pares;
                let py = p_idx / ancho_pares;
                let inc_f = usize::from(px > 0 && pares[p_idx - 1].0)
                    + usize::from(py > 0 && pares[p_idx - ancho_pares].0);
                cabac_mb_field_decoding(&mut c, inc_f, *es_campo);
                let inc_top = usize::from(px > 0) + usize::from(py > 0);
                c.decision(ctx::MB_TYPE_I + inc_top, 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_420_8b(&sup.y, &sup.cb, &sup.cr));
                c.reiniciar_motor();
                let cond_b_bot = if *es_campo { py > 0 } else { true };
                let inc_bot = usize::from(px > 0) + usize::from(cond_b_bot);
                c.decision(ctx::MB_TYPE_I + inc_bot, 1);
                r.extend(c.terminar());
                r.extend(empaquetar_pcm_420_8b(&inf.y, &inf.cb, &inf.cr));
                c.reiniciar_motor();
            }
            r.extend(c.terminar());
            r
        }
    }
}

/// Crea pares de cuadro `I_PCM` (`es_campo = false`) para una imagen `ancho_pares × alto_pares`
/// con una función de luma `y_fn(x, y)` y croma uniforme `(cb, cr)`.
pub(super) fn pares_cuadro_pcm(
    ancho_pares: usize,
    alto_pares: usize,
    y_fn: impl Fn(usize, usize) -> u8,
    cb: u8,
    cr: u8,
) -> Vec<(bool, Pcm420, Pcm420)> {
    let mut pares = Vec::with_capacity(ancho_pares * alto_pares);
    for py in 0..alto_pares {
        for px in 0..ancho_pares {
            let mut sup = Pcm420::uniforme(0, cb, cr);
            let mut inf = Pcm420::uniforme(0, cb, cr);
            for dy in 0..16 {
                for dx in 0..16 {
                    let x = px * 16 + dx;
                    sup.y[dy * 16 + dx] = y_fn(x, py * 32 + dy);
                    inf.y[dy * 16 + dx] = y_fn(x, py * 32 + 16 + dy);
                }
            }
            pares.push((false, sup, inf));
        }
    }
    pares
}

/// Escribe un MB `P_L0_16x16` (`cbp = 0`) en CAVLC, respetando cláusula 7.3.5.1:
/// `ref_idx_l0` se codifica si `num_ref_l0 > 1 || es_campo` con rango `num_ref_l0 * (1 + campo)`.
fn cavlc_p_l0(w: &mut BitWriter, num_ref_l0: u32, es_campo: bool, ref_idx: u32, mvd: (i32, i32)) {
    w.write_ue(MB_P_L0_16X16);
    let max_ref = if es_campo { num_ref_l0 * 2 } else { num_ref_l0 };
    cavlc_ref_idx(w, ref_idx, max_ref);
    w.write_se(mvd.0);
    w.write_se(mvd.1);
    cavlc::write_cbp_inter(w, 0);
}

// ============================================================================
// E12 — Inferencia de mb_field_decoding_flag y lookahead en par saltado
// ============================================================================

/// **E12**: `48×64` (`3×2` pares MBAFF):
/// - `F0` (IDR POC 0): rampa `Y = 20 + 3*y`; `F1` (P POC 4): todos los pares cuadro `mv=(0,8)`
///   (`colZeroFlag = 0`).
/// - `F2` (B POC 2, `direct_spatial = 1`):
///   - Par 0 campo (`mv = (0,8)/(0,4)`),
///   - Par 1 `B_Skip + B_Skip` -> infiere campo de `mbAddrA = Par 0` (cláusula 7.4.4),
///   - Par 2 **lookahead**: `MB 4 = B_Skip`, `MB 5 = B_L0` con `mb_field = 0` (cuadro retroactivo
///     en `MB 4`, cláusula 7.4.4 `7556-7559`),
///   - Par 3 `B_Skip + B_Skip` -> infiere campo de `mbAddrB = Par 0`,
///   - Pares 4 y 5 cuadro (`ctx(mb_field) = 72` en Par 4 con ambos vecinos inferidos campo!).
pub fn flujo_e12_mbaff_inferencia_y_lookahead(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 2, 3, 2));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, false, false),
    );
    // F0 (IDR, POC 0)
    let c0 = cab_base(TipoCorte::Idr, entropia);
    let p0 = pares_cuadro_pcm(3, 2, |_, y| (20 + 3 * y) as u8, 128, 128);
    anadir_nal(&mut f, NAL_IDR, &corte_mbaff_i_pcm(&c0, 3, &p0));

    // F1 (P ref, fn=1, POC 4): 6 pares de cuadro, MB 0 mvd=(0,8), resto mvd=(0,0) -> todos mv=(0,8)
    let mut c1 = cab_base(TipoCorte::PRef, entropia);
    c1.frame_num = 1;
    c1.poc_lsb = 4;
    let rbsp1 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c1);
            for p_idx in 0..6usize {
                w.write_ue(0); // skip_run MB sup
                w.write_bit(false); // mb_field = 0
                cavlc_p_l0(
                    &mut w,
                    1,
                    false,
                    0,
                    if p_idx == 0 { (0, 8) } else { (0, 0) },
                );
                w.write_ue(0); // skip_run MB inf
                cavlc_p_l0(&mut w, 1, false, 0, (0, 0));
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c1);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            for p_idx in 0..6usize {
                if p_idx > 0 {
                    c.terminacion_0();
                }
                let (px, py) = (p_idx % 3, p_idx / 3);
                let inc_s_top = usize::from(px > 0) + usize::from(py > 0);
                c.decision(ctx::SKIP_P + inc_s_top, 0);
                cabac_mb_field_decoding(&mut c, 0, false);
                cabac_mb_type_p_l0_16x16(&mut c);
                let mvd_y0 = if p_idx == 0 { 8 } else { 0 };
                let inc_my_top = usize::from(p_idx == 1); // left MB0 tiene |mvd_y|=8 > 2
                cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, inc_my_top, mvd_y0);
                cabac_cbp_croma(
                    &mut c,
                    if py > 0 { Some(0) } else { None },
                    if px > 0 { Some(0) } else { None },
                    0,
                );
                // MB inf del par (sin end_of_slice_flag antes)
                let inc_s_bot = usize::from(px > 0) + 1;
                c.decision(ctx::SKIP_P + inc_s_bot, 0);
                cabac_mb_type_p_l0_16x16(&mut c);
                let inc_my_bot = usize::from(p_idx == 0); // top MB0 tiene |mvd_y|=8 > 2
                cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, inc_my_bot, 0);
                cabac_cbp_croma(&mut c, Some(0), if px > 0 { Some(0) } else { None }, 0);
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp1);

    // F2 (B no-ref, fn=2, POC 2, direct_spatial = 1)
    let mut c2 = cab_base(TipoCorte::BNoRef, entropia);
    c2.frame_num = 2;
    c2.poc_lsb = 2;
    c2.direct_spatial = true;
    let rbsp2 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c2);
            // Par 0 (campo): MB0 B_L0 ref=0 mvd=(0,8), MB1 B_L0 ref=0 mvd=(0,4)
            w.write_ue(0);
            w.write_bit(true);
            w.write_ue(MB_B_L0_16X16);
            cavlc_ref_idx(&mut w, 0, 2);
            w.write_se(0);
            w.write_se(8);
            cavlc::write_cbp_inter(&mut w, 0);
            w.write_ue(0);
            w.write_ue(MB_B_L0_16X16);
            cavlc_ref_idx(&mut w, 0, 2);
            w.write_se(0);
            w.write_se(4);
            cavlc::write_cbp_inter(&mut w, 0);
            // Par 1 (MB2, MB3) saltados + MB4 (Par 2 sup) saltado -> skip_run = 3!
            w.write_ue(3);
            w.write_bit(false); // mb_field = 0 retroactivo para Par 2 (lookahead!)
            w.write_ue(MB_B_L0_16X16); // MB5 (cuadro inf, ref_idx omitido por num_ref=1)
            w.write_se(0);
            w.write_se(0);
            cavlc::write_cbp_inter(&mut w, 0);
            // Par 3 (MB6, MB7) saltados -> skip_run = 2! (infiere campo de mbAddrB = Par 0)
            w.write_ue(2);
            w.write_bit(false); // Par 4 cuadro: MB8 y MB9
            for _ in 0..2 {
                w.write_ue(MB_B_L0_16X16);
                w.write_se(0);
                w.write_se(0);
                cavlc::write_cbp_inter(&mut w, 0);
                w.write_ue(0);
            }
            // Nota: el último write_ue(0) arriba es el skip_run de MB10 (Par 5 sup)
            w.write_bit(false); // Par 5 cuadro: MB10 y MB11
            w.write_ue(MB_B_L0_16X16);
            w.write_se(0);
            w.write_se(0);
            cavlc::write_cbp_inter(&mut w, 0);
            w.write_ue(0);
            w.write_ue(MB_B_L0_16X16);
            w.write_se(0);
            w.write_se(0);
            cavlc::write_cbp_inter(&mut w, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c2);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            // Par 0 (campo): MB0 y MB1
            c.decision(ctx::SKIP_B, 0);
            cabac_mb_field_decoding(&mut c, 0, true);
            cabac_mb_type_b_l0_16x16(&mut c, 0);
            cabac_ref_idx(&mut c, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 8);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.decision(ctx::SKIP_B, 0);
            cabac_mb_type_b_l0_16x16(&mut c, 0);
            cabac_ref_idx(&mut c, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 4);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.terminacion_0();
            // Par 1: MB2 y MB3 B_Skip (temp infer campo -> A=MB0/MB1 no saltados -> inc=1)
            c.decision(ctx::SKIP_B + 1, 1);
            c.decision(ctx::SKIP_B + 1, 1);
            c.terminacion_0();
            // Par 2 (lookahead): MB4 B_Skip, MB5 coded con mb_field = 0 (ctx 70+1 = 71)
            c.decision(ctx::SKIP_B, 1);
            c.decision(ctx::SKIP_B, 0);
            cabac_mb_field_decoding(&mut c, 1, false);
            cabac_mb_type_b_l0_16x16(&mut c, 0); // A=MB2 skip, B=MB4 skip -> inc=0
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0); // vecinos disponibles y saltados
            c.terminacion_0();
            // Par 3 (0,1): MB6 y MB7 B_Skip (temp infer campo de B=Par0 -> inc=1)
            c.decision(ctx::SKIP_B + 1, 1);
            c.decision(ctx::SKIP_B + 1, 1);
            c.terminacion_0();
            // Par 4 (1,1): cuadro (ctx mb_field = 70 + 1(Par3 inf) + 1(Par1 inf) = 72!)
            c.decision(ctx::SKIP_B, 0); // A=MB6 skip, B=MB2 skip -> inc=0
            cabac_mb_field_decoding(&mut c, 2, false);
            cabac_mb_type_b_l0_16x16(&mut c, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            c.decision(ctx::SKIP_B + 1, 0); // B=MB8 no skip -> inc=1
            cabac_mb_type_b_l0_16x16(&mut c, 1);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            c.terminacion_0();
            // Par 5 (2,1): cuadro (ctx mb_field = 70 + 0(Par4) + 0(Par2) = 70)
            c.decision(ctx::SKIP_B + 2, 0);
            cabac_mb_field_decoding(&mut c, 0, false);
            cabac_mb_type_b_l0_16x16(&mut c, 2);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            c.decision(ctx::SKIP_B + 2, 0);
            cabac_mb_type_b_l0_16x16(&mut c, 2);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_NO_REF, &rbsp2);
    f
}

// ============================================================================
// E13 — Contextos CABAC MBAFF: ctx 70, ref_idx > 1 (9-12) y mvd *2 /2 (9-15/16)
// ============================================================================

/// **E13**: `32×64` (`2×2` pares MBAFF, `num_ref_l0 = 2`):
/// - `F0` (IDR): Top `40`, Bot `80`; `F1` (I ref): Top `120`, Bot `160`.
/// - `F2` (P): Par 0 campo (`ref=1, mvd_y=2` / `ref=2, mvd_y=2`), Par 1 cuadro (ec. 9-12
///   `1 <= 1 -> ctx 54` y ec. 9-15 `|2|*2 = 4 > 2 -> ctx 48`, `mvd_y=4`), Par 2 campo, Par 3
///   campo bajo Par 1 cuadro (ec. 9-16 `|4|/2 = 2 <= 2 -> ctx 47`).
pub fn flujo_e13_mbaff_cabac_ctx_refidx_mvd(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 2, 2, 2));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 2, false, 0, false, false),
    );
    let c0 = cab_base(TipoCorte::Idr, entropia);
    let p0 = pares_cuadro_pcm(2, 2, |_, y| if y % 2 == 0 { 40 } else { 80 }, 128, 128);
    anadir_nal(&mut f, NAL_IDR, &corte_mbaff_i_pcm(&c0, 2, &p0));

    let mut c1 = cab_base(TipoCorte::IRef, entropia);
    c1.frame_num = 1;
    c1.poc_lsb = 2;
    let p1 = pares_cuadro_pcm(2, 2, |_, y| if y % 2 == 0 { 120 } else { 160 }, 128, 128);
    anadir_nal(&mut f, NAL_CORTE_REF, &corte_mbaff_i_pcm(&c1, 2, &p1));

    let mut c2 = cab_base(TipoCorte::PRef, entropia);
    c2.frame_num = 2;
    c2.poc_lsb = 4;
    let rbsp2 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c2);
            let pares = [
                (true, (1, (0, 2)), (2, (0, 2))),
                (false, (0, (0, 4)), (0, (0, 4))),
                (true, (0, (0, 0)), (0, (0, 0))),
                (true, (0, (0, 0)), (1, (0, 0))),
            ];
            for (campo, (r0, m0), (r1, m1)) in pares {
                w.write_ue(0);
                w.write_bit(campo);
                cavlc_p_l0(&mut w, 2, campo, r0, m0);
                w.write_ue(0);
                cavlc_p_l0(&mut w, 2, campo, r1, m1);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c2);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            // Par 0 (campo, ctx 70): MB0 ref=1 mvd=(0,2), MB1 ref=2 mvd=(0,2)
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_field_decoding(&mut c, 0, true);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 1);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 2);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 2);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 2);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.terminacion_0();
            // Par 1 (cuadro, ctx 71): ec. 9-12 (ref=1 <= 1 -> inc 0) y ec. 9-15 (2*2=4 -> inc 1)
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_field_decoding(&mut c, 1, false);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 1, 4);
            cabac_cbp_croma(&mut c, None, Some(0), 0);
            c.decision(ctx::SKIP_P + 2, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 1, 4);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            c.terminacion_0();
            // Par 2 (campo, ctx 71): MB4 ref=0 (B=MB0 ref=1 -> inc=2), MB5 ref=0 (B=MB1 ref=2 -> 2)
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_field_decoding(&mut c, 1, true);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 2, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), None, 0);
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 2, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), None, 0);
            c.terminacion_0();
            // Par 3 (campo, ctx 71): ec. 9-16 (B=MB3 frame mvd_y=4 -> /2 = 2 <= 2 -> inc 0!)
            c.decision(ctx::SKIP_P + 2, 0);
            cabac_mb_field_decoding(&mut c, 1, true);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            c.decision(ctx::SKIP_P + 2, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 1);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp2);
    f
}

// ============================================================================
// E14a y E14b — Tabla 6-4 Intra mixto + cip=1 alterno, e Intra_8x8 regla n=3
// ============================================================================

/// **E14a**: `32×32` (`2×1` pares MBAFF, `constrained_intra_pred_flag = 1`):
/// - `F0` (IDR): Par 0 campo `I_PCM` (`MB0`: `180+2*fy`, `Cb=180, Cr=80`; `MB1`: `60+2*fy`,
///   `Cb=100, Cr=160`); Par 1 cuadro `I_4x4` modo 1 (Horizontal) + croma modo 1 -> Tabla 6-4
///   intercala `yW = yN >> 1` (MB 2) y `yW = (yN + 16) >> 1` (MB 3).
/// - `F1` (P): Par 0 campo (`MB0` `I_PCM` `Y=200` Intra, `MB1` `P_L0` Inter); Par 1 cuadro
///   `I_4x4` DC: con `cip = 1`, las filas impares caen en `MB1` Inter -> `block_available_left=0`
///   (JM `intra4x4_pred_mbaff.c:124`) -> predice `128`.
pub fn flujo_e14a_mbaff_intra_mixto_y_cip(entropia: Entropia) -> Vec<u8> {
    const MPM_MB2_HORIZ: [u32; 16] = [2, 2, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 1, 2, 1));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, true, false),
    );
    let mut mb0_f0 = Pcm420::uniforme(0, 180, 80);
    let mut mb1_f0 = Pcm420::uniforme(0, 100, 160);
    for fy in 0..16 {
        mb0_f0.y[fy * 16..fy * 16 + 16].fill((180 + 2 * fy) as u8);
        mb1_f0.y[fy * 16..fy * 16 + 16].fill((60 + 2 * fy) as u8);
    }

    // F0 (IDR): Par 0 campo I_PCM + Par 1 cuadro I_4x4 modo 1 Horiz + croma modo 1 Horiz
    let c0 = cab_base(TipoCorte::Idr, entropia);
    let rbsp0 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c0);
            w.write_bit(true); // Par 0 campo
            w.write_ue(MB_I_PCM);
            escribir_pcm_420_8b(&mut w, &mb0_f0.y, &mb0_f0.cb, &mb0_f0.cr);
            w.write_ue(MB_I_PCM);
            escribir_pcm_420_8b(&mut w, &mb1_f0.y, &mb1_f0.cb, &mb1_f0.cr);
            w.write_bit(false); // Par 1 cuadro: MB2 y MB3 I_4x4 Horiz, croma Horiz, cbp=0
            w.write_ue(MB_I_NXN);
            for &mpm in &MPM_MB2_HORIZ {
                cavlc_intra_pred_mode(&mut w, 1, mpm);
            }
            w.write_ue(1); // intra_chroma_pred_mode = 1 (Horizontal)
            cavlc::write_cbp_intra(&mut w, 0);
            w.write_ue(MB_I_NXN);
            for _ in 0..16 {
                cavlc_intra_pred_mode(&mut w, 1, 1);
            }
            w.write_ue(1);
            cavlc::write_cbp_intra(&mut w, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c0);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            // Par 0 campo: MB0 y MB1 I_PCM
            cabac_mb_field_decoding(&mut c, 0, true);
            c.decision(ctx::MB_TYPE_I, 1);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_420_8b(&mb0_f0.y, &mb0_f0.cb, &mb0_f0.cr));
            c.reiniciar_motor();
            c.decision(ctx::MB_TYPE_I, 1);
            r.extend(c.terminar());
            r.extend(empaquetar_pcm_420_8b(&mb1_f0.y, &mb1_f0.cb, &mb1_f0.cr));
            c.reiniciar_motor();
            c.terminacion_0();
            // Par 1 cuadro (ctx mb_field = 71): MB2 y MB3 I_4x4 Horiz
            cabac_mb_field_decoding(&mut c, 1, false);
            cabac_mb_type_i_nxn(&mut c, 1); // left MB0 es I_PCM (!= I_NxN -> inc=1)
            for &mpm in &MPM_MB2_HORIZ {
                cabac_intra_pred_mode(&mut c, 1, mpm);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, 1); // I_PCM no aporta al modo intra croma.
            cabac_cbp_croma(&mut c, None, Some(CBP_VECINO_PCM), 0);
            cabac_mb_type_i_nxn(&mut c, 1); // left MB0 I_PCM (1), top MB2 I_NxN (0) -> inc=1
            for _ in 0..16 {
                cabac_intra_pred_mode(&mut c, 1, 1);
            }
            cabac_intra_chroma_pred_mode(&mut c, 1, 1); // top MB2 modo 1 != 0 -> inc=1
            cabac_cbp_croma(&mut c, Some(0), Some(CBP_VECINO_PCM), 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp0);

    // F1 (P, fn=1, POC 2): Par 0 campo (MB0 I_PCM Y=200, MB1 P_L0 ref=0); Par 1 cuadro I_4x4 DC
    let mut c1 = cab_base(TipoCorte::PRef, entropia);
    c1.frame_num = 1;
    c1.poc_lsb = 2;
    let mb0_f1 = Pcm420::uniforme(200, 128, 128);
    let rbsp1 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c1);
            w.write_ue(0);
            w.write_bit(true); // Par 0 campo: MB0 I_PCM, MB1 P_L0 ref=0
            w.write_ue(MB_P_I_PCM);
            escribir_pcm_420_8b(&mut w, &mb0_f1.y, &mb0_f1.cb, &mb0_f1.cr);
            w.write_ue(0);
            cavlc_p_l0(&mut w, 1, true, 0, (0, 0));
            // Par 1 cuadro: MB2 y MB3 I_4x4 DC
            w.write_ue(0);
            w.write_bit(false);
            w.write_ue(MB_P_I_NXN);
            for _ in 0..16 {
                cavlc_intra_pred_mode(&mut w, MODO_DC, MODO_DC);
            }
            w.write_ue(MODO_CROMA_DC);
            cavlc::write_cbp_intra(&mut w, 0);
            w.write_ue(0);
            w.write_ue(MB_P_I_NXN);
            for _ in 0..16 {
                cavlc_intra_pred_mode(&mut w, MODO_DC, MODO_DC);
            }
            w.write_ue(MODO_CROMA_DC);
            cavlc::write_cbp_intra(&mut w, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c1);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            // Par 0 campo: MB0 I_PCM, MB1 P_L0 ref=0 mvd=(0,0)
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_field_decoding(&mut c, 0, true);
            r.extend(cabac_mb_type_p_i_pcm(&mut c));
            r.extend(empaquetar_pcm_420_8b(&mb0_f1.y, &mb0_f1.cb, &mb0_f1.cr));
            c.reiniciar_motor();
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.terminacion_0();
            // Par 1 cuadro (ctx mb_field = 71): MB2 y MB3 I_4x4 DC
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_field_decoding(&mut c, 1, false);
            cabac_mb_type_p_i_nxn(&mut c);
            for _ in 0..16 {
                cabac_intra_pred_mode(&mut c, MODO_DC, MODO_DC);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
            cabac_cbp_croma(&mut c, None, Some(CBP_VECINO_PCM), 0);
            c.decision(ctx::SKIP_P + 2, 0);
            cabac_mb_type_p_i_nxn(&mut c);
            for _ in 0..16 {
                cabac_intra_pred_mode(&mut c, MODO_DC, MODO_DC);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
            cabac_cbp_croma(&mut c, Some(0), Some(CBP_VECINO_PCM), 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp1);
    f
}

/// **E14c**: E14a con `Intra_8x8` en el par de cuadro de `F1` (High, `t8x8 = 1`, solo CAVLC).
/// - `F0` (IDR): Par 0 campo `I_PCM` como en E14a; Par 1 cuadro, dos `I_PCM` de 128.
/// - `F1` (P): Par 0 campo (`MB0` `I_PCM` `Y=200` Intra, `MB1` `P_L0` Inter); Par 1 cuadro, dos
///   `I_8x8` DC. Con `cip = 1`, las 8 filas de la izquierda de cada 8×8 de `MB2` mezclan el
///   intra y el inter (tabla 6-4): la columna no está disponible y, sin arriba, predice 128.
///   El 8×8 número 1 de `MB3` (inferior de cuadro) tiene arriba `MB2` y arriba a la derecha
///   nada (tabla 6-4: `C` no existe para el inferior de un par de cuadro): replica `p[7, -1]`.
pub fn flujo_e14c_mbaff_intra_8x8_mixto_y_cip() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_HIGH, 1, 2, 1));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(Entropia::Cavlc, false, 1, false, 0, true, true),
    );
    let mut mb0_f0 = Pcm420::uniforme(0, 180, 80);
    let mut mb1_f0 = Pcm420::uniforme(0, 100, 160);
    for fy in 0..16 {
        mb0_f0.y[fy * 16..fy * 16 + 16].fill((180 + 2 * fy) as u8);
        mb1_f0.y[fy * 16..fy * 16 + 16].fill((60 + 2 * fy) as u8);
    }
    let gris = Pcm420::uniforme(128, 128, 128);

    // F0 (IDR): Par 0 campo I_PCM; Par 1 cuadro I_PCM 128
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, &cab_base(TipoCorte::Idr, Entropia::Cavlc));
    w.write_bit(true); // Par 0 campo
    for mb in [&mb0_f0, &mb1_f0] {
        w.write_ue(MB_I_PCM);
        escribir_pcm_420_8b(&mut w, &mb.y, &mb.cb, &mb.cr);
    }
    w.write_bit(false); // Par 1 cuadro
    for _ in 0..2 {
        w.write_ue(MB_I_PCM);
        escribir_pcm_420_8b(&mut w, &gris.y, &gris.cb, &gris.cr);
    }
    w.rbsp_trailing_bits();
    anadir_nal(&mut f, NAL_IDR, &w.into_bytes());

    // F1 (P, fn=1, POC 2): Par 0 campo (MB0 I_PCM Y=200, MB1 P_L0 ref=0); Par 1 cuadro I_8x8 DC
    let mut c1 = cab_base(TipoCorte::PRef, Entropia::Cavlc);
    c1.frame_num = 1;
    c1.poc_lsb = 2;
    let mb0_f1 = Pcm420::uniforme(200, 128, 128);
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, &c1);
    w.write_ue(0);
    w.write_bit(true); // Par 0 campo: MB0 I_PCM, MB1 P_L0 ref=0
    w.write_ue(MB_P_I_PCM);
    escribir_pcm_420_8b(&mut w, &mb0_f1.y, &mb0_f1.cb, &mb0_f1.cr);
    w.write_ue(0);
    cavlc_p_l0(&mut w, 1, true, 0, (0, 0));
    for superior in [true, false] {
        w.write_ue(0); // mb_skip_run
        if superior {
            w.write_bit(false); // Par 1 cuadro
        }
        w.write_ue(MB_P_I_NXN);
        w.write_bit(true); // transform_size_8x8_flag
        for _ in 0..4 {
            // Modo predicho DC (2): A es intra (I_PCM) o inter con cip, y B falta o es un DC.
            w.write_bit(true); // prev_intra8x8_pred_mode_flag
        }
        w.write_ue(MODO_CROMA_DC);
        cavlc::write_cbp_intra(&mut w, 0);
    }
    w.rbsp_trailing_bits();
    anadir_nal(&mut f, NAL_CORTE_REF, &w.into_bytes());
    f
}

/// **E14b**: `32×32` (`2×1` pares MBAFF, High `t8x8 = 1`, `QPY = 26`, sin filtro):
/// - Par 0 campo: `MB0` `I_4x4` (`blk4 c[0]=-4`, `blk5` modo 1 Horiz, `blk7` modo 0 Vert +
///   `c[0]=+8`, `cbp=2`); `MB1` `I_4x4` DC.
/// - Par 1 cuadro: `MB2` `I_8x8` (`blk8_2` usa `prev_intra8x8_pred_mode_flag = 1`: por cláusula 8.3.2.1
///   ec. 8-72 `n = 3` -> `A = blk7 = 0`, `MPM = 0` Vertical; con bug `n = 1`
///   tomaría `blk5 = 1` Horizontal!); `MB3` `I_4x4` DC.
pub fn flujo_e14b_mbaff_intra_8x8_regla_n3(entropia: Entropia) -> Vec<u8> {
    const MODOS_MB0: [(u32, u32); 16] = [
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (1, 2),
        (2, 2),
        (0, 1),
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 0),
        (2, 2),
        (2, 2),
    ];
    const MODOS_MB2: [(u32, u32); 4] = [(2, 2), (2, 2), (0, 0), (2, 0)];
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_HIGH, 1, 2, 1));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, false, true),
    );
    let mut c_m4 = [0i32; 16];
    c_m4[0] = -4;
    let mut c_p8 = [0i32; 16];
    c_p8[0] = 8;
    let cero16 = [0i32; 16];
    let c0 = cab_base(TipoCorte::Idr, entropia);
    let rbsp = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c0);
            w.write_bit(true); // Par 0 campo
                               // MB0: I_4x4 cbp=2 (blk4..7)
            w.write_ue(MB_I_NXN);
            w.write_bit(false);
            for &(m, mpm) in &MODOS_MB0 {
                cavlc_intra_pred_mode(&mut w, m, mpm);
            }
            w.write_ue(MODO_CROMA_DC);
            cavlc::write_cbp_intra(&mut w, 2);
            w.write_se(0);
            cavlc::encode_residual_block(&mut w, &c_m4, 16, 0);
            cavlc::encode_residual_block(&mut w, &cero16, 16, 1);
            cavlc::encode_residual_block(&mut w, &cero16, 16, 1);
            cavlc::encode_residual_block(&mut w, &c_p8, 16, 0);
            // MB1: I_4x4 DC cbp=0
            w.write_ue(MB_I_NXN);
            w.write_bit(false);
            for _ in 0..16 {
                cavlc_intra_pred_mode(&mut w, MODO_DC, MODO_DC);
            }
            w.write_ue(MODO_CROMA_DC);
            cavlc::write_cbp_intra(&mut w, 0);
            w.write_bit(false); // Par 1 cuadro
                                // MB2: I_8x8 cbp=0
            w.write_ue(MB_I_NXN);
            w.write_bit(true);
            for &(m, mpm) in &MODOS_MB2 {
                cavlc_intra_pred_mode(&mut w, m, mpm);
            }
            w.write_ue(MODO_CROMA_DC);
            cavlc::write_cbp_intra(&mut w, 0);
            // MB3: I_4x4 DC cbp=0 (blk0 y blk1 bajo blk8_2 modo 0 -> MPM = 0!)
            w.write_ue(MB_I_NXN);
            w.write_bit(false);
            for bi in 0..16 {
                let mpm = if bi < 2 { 0 } else { MODO_DC };
                cavlc_intra_pred_mode(&mut w, MODO_DC, mpm);
            }
            w.write_ue(MODO_CROMA_DC);
            cavlc::write_cbp_intra(&mut w, 0);
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c0);
            let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
            // Par 0 campo
            cabac_mb_field_decoding(&mut c, 0, true);
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 0, false);
            for &(m, mpm) in &MODOS_MB0 {
                cabac_intra_pred_mode(&mut c, m, mpm);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
            cabac_cbp_croma(&mut c, None, None, 2);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_16(
                &mut c,
                &c_m4,
                CTX_LUMA_4X4,
                EstructuraMb::Campo,
                false,
                true,
            );
            cabac_bloque_16(
                &mut c,
                &cero16,
                CTX_LUMA_4X4,
                EstructuraMb::Campo,
                true,
                true,
            );
            cabac_bloque_16(
                &mut c,
                &cero16,
                CTX_LUMA_4X4,
                EstructuraMb::Campo,
                false,
                true,
            );
            cabac_bloque_16(
                &mut c,
                &c_p8,
                CTX_LUMA_4X4,
                EstructuraMb::Campo,
                false,
                false,
            );
            // MB1: I_4x4 DC cbp=0
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 0, false);
            for _ in 0..16 {
                cabac_intra_pred_mode(&mut c, MODO_DC, MODO_DC);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.terminacion_0();
            // Par 1 cuadro (ctx mb_field = 71)
            cabac_mb_field_decoding(&mut c, 1, false);
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 0, true);
            for &(m, mpm) in &MODOS_MB2 {
                cabac_intra_pred_mode(&mut c, m, mpm);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
            // Tabla 6-4: tanto b0 (-1,0) como b2 (-1,8) leen MB0 cuadrante 1 (bit 1 = 1 -> 0b1010)
            cabac_cbp_croma(&mut c, None, Some(0b1010), 0);
            // MB3: I_4x4 DC (top MB2 tiene t8x8=1 -> inc=1; left MB0 cuadrante 3 tiene bit=0)
            cabac_mb_type_i_nxn(&mut c, 0);
            cabac_transform_size_8x8(&mut c, 1, false);
            for bi in 0..16 {
                let mpm = if bi < 2 { 0 } else { MODO_DC };
                cabac_intra_pred_mode(&mut c, MODO_DC, mpm);
            }
            cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_IDR, &rbsp);
    f
}

// ============================================================================
// E15a y E15b — Inter MBAFF: listX[2..5], MVP ×2/÷2, WP explícita >>1 e implícita
// ============================================================================

/// **E15a**: `32×64` (`2×2` pares MBAFF, `num_ref_l0 = 2`):
/// - Par 0 cuadro (`mv=(0,5)` en F1, `mv=(0,-3)` en F0); Par 1 campo (`5/2 = 2` ec. 8-217 y
///   `ref=1` opuesta); Par 2 campo (`-3/2 = -1` truncado hacia cero vs `-2` con `>>1`!);
///   Par 3 cuadro (`ref=1 -> /2=0` ec. 8-220, `mv=2*2=4` ec. 8-219).
pub fn flujo_e15a_mbaff_inter_listx_y_mvp(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 2, 2, 2));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 2, false, 0, false, false),
    );
    let c0 = cab_base(TipoCorte::Idr, entropia);
    let p0 = pares_cuadro_pcm(2, 2, |_, y| (10 + 3 * y) as u8, 128, 128);
    anadir_nal(&mut f, NAL_IDR, &corte_mbaff_i_pcm(&c0, 2, &p0));

    let mut c1 = cab_base(TipoCorte::IRef, entropia);
    c1.frame_num = 1;
    c1.poc_lsb = 2;
    let p1 = pares_cuadro_pcm(2, 2, |_, y| (30 + 3 * y) as u8, 128, 128);
    anadir_nal(&mut f, NAL_CORTE_REF, &corte_mbaff_i_pcm(&c1, 2, &p1));

    let mut c2 = cab_base(TipoCorte::PRef, entropia);
    c2.frame_num = 2;
    c2.poc_lsb = 4;
    let rbsp2 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c2);
            let pares = [
                (false, (0, (0, 5)), (1, (0, -3))),
                (true, (0, (0, 0)), (1, (0, 0))),
                (true, (2, (0, 0)), (2, (0, 0))),
                (false, (0, (0, 0)), (0, (0, 0))),
            ];
            for (campo, (r0, m0), (r1, m1)) in pares {
                w.write_ue(0);
                w.write_bit(campo);
                cavlc_p_l0(&mut w, 2, campo, r0, m0);
                w.write_ue(0);
                cavlc_p_l0(&mut w, 2, campo, r1, m1);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c2);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            // Par 0 cuadro: MB0 ref=0 mvd=(0,5); MB1 ref=1 mvd=(0,-3) (B=MB0 ref=0, |5|>2 -> inc=1)
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_field_decoding(&mut c, 0, false);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 5);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 1);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 1, -3);
            cabac_cbp_croma(&mut c, Some(0), None, 0);
            c.terminacion_0();
            // Par 1 campo (ctx 70): MB2 (A=MB0 frame mvd=5 -> /2=2 <= 2 -> inc 0!); MB3 igual
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_field_decoding(&mut c, 0, true);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, None, Some(0), 0);
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 1);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, None, Some(0), 0);
            c.terminacion_0();
            // Par 2 campo (ctx 70): B=MB1 frame (ref=1 -> inc=2, |mvd=-3|/2 = 1 <= 2 -> inc=0!)
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_field_decoding(&mut c, 0, true);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 2, 2);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), None, 0);
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 2, 2);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), None, 0);
            c.terminacion_0();
            // Par 3 cuadro (ctx 70 + 1(Par2) + 1(Par1) = 72!):
            // MB6: A=MB4 campo (ref=2 > 1 -> condA=1), B=MB3 campo (ref=1 <= 1 -> 0) -> inc=1
            c.decision(ctx::SKIP_P + 2, 0);
            cabac_mb_field_decoding(&mut c, 2, false);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 1, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            // MB7: A=MB4 campo (ref=2 > 1 -> condA=1), B=MB6 cuadro (ref=0 -> condB=0) -> inc=1
            c.decision(ctx::SKIP_P + 2, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 1, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp2);
    f
}

/// Directo temporal AFRM→AFRM con ambas conversiones de la tabla 8-8.
/// Los dos almacenes anteriores tienen lumas 40 y 120. El posterior usa referencias distintas
/// para sus dos mitades. Su campo inferior está más cerca en POC (ecuación 8-182).
pub fn flujo_directo_afrm(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 3, 2, 1));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, true, 2, false, 0, false, false),
    );
    for (tipo, nal, numero, poc, valor) in [
        (TipoCorte::Idr, NAL_IDR, 0, 0, 40),
        (TipoCorte::IRef, NAL_CORTE_REF, 1, 2, 120),
    ] {
        let mut cab = cab_base(tipo, entropia);
        cab.bottom_poc_present = true;
        cab.frame_num = numero;
        cab.poc_lsb = poc;
        let pares = pares_cuadro_pcm(2, 1, |_, _| valor, 128, 128);
        anadir_nal(&mut f, nal, &corte_mbaff_i_pcm(&cab, 2, &pares));
    }
    let mut p = cab_base(TipoCorte::PRef, entropia);
    p.bottom_poc_present = true;
    p.frame_num = 2;
    p.poc_lsb = 8;
    p.delta_poc_bottom = -2;
    anadir_nal(&mut f, NAL_CORTE_REF, &corte_col_afrm(&p));

    let mut b = cab_base(TipoCorte::BNoRef, entropia);
    b.bottom_poc_present = true;
    b.frame_num = 3;
    b.poc_lsb = 4;
    b.num_ref_l0 = Some(2);
    b.num_ref_l1 = Some(1);
    anadir_nal(&mut f, NAL_CORTE_NO_REF, &corte_directo_afrm(&b));
    f
}

fn corte_col_afrm(cab: &ConfigCorte<'_>) -> Vec<u8> {
    // Cuatro campos activos en el par izquierdo, dos cuadros en el derecho.
    let pares = [(true, [0, 2]), (false, [0, 1])];
    match cab.entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for (campo, [sup, inf]) in pares {
                w.write_ue(0);
                w.write_bit(campo);
                cavlc_p_l0(&mut w, 2, campo, sup, (0, 0));
                w.write_ue(0);
                cavlc_p_l0(&mut w, 2, campo, inf, (0, 0));
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            for (par, (campo, indices)) in pares.into_iter().enumerate() {
                for (mitad, indice) in indices.into_iter().enumerate() {
                    let a = (par == 1).then_some(0);
                    let b = (par == 1 && mitad == 1).then_some(0);
                    c.decision(
                        ctx::SKIP_P + usize::from(a.is_some()) + usize::from(b.is_some()),
                        0,
                    );
                    if mitad == 0 {
                        cabac_mb_field_decoding(&mut c, par, campo);
                    }
                    cabac_mb_type_p_l0_16x16(&mut c);
                    cabac_ref_idx(&mut c, 0, indice);
                    cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
                    cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
                    cabac_cbp_croma(&mut c, b, a, 0);
                }
                if par == 0 {
                    c.terminacion_0();
                }
            }
            r.extend(c.terminar());
            r
        }
    }
}

fn corte_directo_afrm(cab: &ConfigCorte<'_>) -> Vec<u8> {
    match cab.entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, cab);
            for campo in [false, true] {
                w.write_ue(0);
                w.write_bit(campo);
                w.write_ue(MB_B_DIRECT);
                cavlc::write_cbp_inter(&mut w, 0);
                w.write_ue(0);
                w.write_ue(MB_B_DIRECT);
                cavlc::write_cbp_inter(&mut w, 0);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(cab);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            for (par, campo) in [false, true].into_iter().enumerate() {
                for mitad in 0..2 {
                    let a = (par == 1).then_some(0);
                    let b = (par == 0 && mitad == 1).then_some(0);
                    c.decision(
                        ctx::SKIP_B + usize::from(a.is_some()) + usize::from(b.is_some()),
                        0,
                    );
                    if mitad == 0 {
                        cabac_mb_field_decoding(&mut c, 0, campo);
                    }
                    cabac_mb_type_b_direct(&mut c, 0);
                    cabac_cbp_croma(&mut c, b, a, 0);
                }
                if par == 0 {
                    c.terminacion_0();
                }
            }
            r.extend(c.terminar());
            r
        }
    }
}

/// **E15b**: `32×32` (`2×1` pares MBAFF, `wp = 1`, `wbp = 2`, `bottom_poc_present = 1`):
/// - `F0` (`POC 0/1`): Top `(40,80,160)`, Bot `(60,80,160)`.
/// - `F1` (`POC 6/7`): Top `(120,104,140)`, Bot `(160,104,140)`.
/// - `F2` (P `POC 12/13`, WP explícita 2 entradas): Par 0 campo (`ref=1 -> 1>>1 = 0`, `ref=3 ->
///   3>>1 = 1`, ecs. 8-284/8-285); Par 1 cuadro (`ref=1` y `ref=0`).
/// - `F3` (B `POC 2/5`, WP implícita): Par 0 campo usa POC de campo (`Bot: w0=22,w1=42 -> 126`)
///   frente a Par 1 cuadro (`w0=43,w1=21 -> 93` en filas impares!).
pub fn flujo_e15b_mbaff_ponderada_explicita_e_implicita(entropia: Entropia) -> Vec<u8> {
    const PESOS_F2: [PesosEntrada; 2] = [
        PesosEntrada {
            log2_wd: 3,
            w_y: 10,
            o_y: -20,
            w_cb: 8,
            o_cb: 0,
            w_cr: 8,
            o_cr: 0,
        },
        PesosEntrada {
            log2_wd: 3,
            w_y: 16,
            o_y: 10,
            w_cb: 12,
            o_cb: -10,
            w_cr: 6,
            o_cr: 20,
        },
    ];
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 3, 2, 1));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, true, 2, true, 2, false, false),
    );
    let mut c0 = cab_base(TipoCorte::Idr, entropia);
    c0.bottom_poc_present = true;
    c0.delta_poc_bottom = 1;
    let p0 = pares_cuadro_pcm(2, 1, |_, y| if y % 2 == 0 { 40 } else { 60 }, 80, 160);
    anadir_nal(&mut f, NAL_IDR, &corte_mbaff_i_pcm(&c0, 2, &p0));

    let mut c1 = cab_base(TipoCorte::IRef, entropia);
    c1.bottom_poc_present = true;
    c1.frame_num = 1;
    c1.poc_lsb = 6;
    c1.delta_poc_bottom = 1;
    let p1 = pares_cuadro_pcm(2, 1, |_, y| if y % 2 == 0 { 120 } else { 160 }, 104, 140);
    anadir_nal(&mut f, NAL_CORTE_REF, &corte_mbaff_i_pcm(&c1, 2, &p1));

    // F2 (P ref, POC 12/13, WP explícita 2 entradas)
    let mut c2 = cab_base(TipoCorte::PRef, entropia);
    c2.bottom_poc_present = true;
    c2.frame_num = 2;
    c2.poc_lsb = 8; // B tiene LSB 2 y no cruza la semivuelta de MaxPicOrderCntLsb = 16.
    c2.delta_poc_bottom = 1;
    c2.pesos_l0_lista = &PESOS_F2;
    let rbsp2 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c2);
            w.write_ue(0);
            w.write_bit(true);
            cavlc_p_l0(&mut w, 2, true, 1, (0, 0));
            w.write_ue(0);
            cavlc_p_l0(&mut w, 2, true, 3, (0, 0));
            w.write_ue(0);
            w.write_bit(false);
            cavlc_p_l0(&mut w, 2, false, 1, (0, 0));
            w.write_ue(0);
            cavlc_p_l0(&mut w, 2, false, 0, (0, 0));
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c2);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            // Par 0 campo: MB0 ref=1, MB1 ref=3
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_field_decoding(&mut c, 0, true);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 1);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 3);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.terminacion_0();
            // Par 1 cuadro (ctx 71): MB2 ref=1 (A=MB0 ref=1 <= 1 -> inc 0), MB3 ref=0 (B=MB2 -> 2)
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_field_decoding(&mut c, 1, false);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 0, 1);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, None, Some(0), 0);
            c.decision(ctx::SKIP_P + 2, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_ref_idx(&mut c, 2, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp2);

    // F3 (B no-ref, POC 2/5, num_ref_l0 = 1, num_ref_l1 = 1, WP implícita)
    let mut c3 = cab_base(TipoCorte::BNoRef, entropia);
    c3.bottom_poc_present = true;
    c3.frame_num = 3;
    c3.poc_lsb = 2;
    c3.delta_poc_bottom = 3;
    c3.direct_spatial = true;
    c3.num_ref_l0 = Some(1);
    c3.num_ref_l1 = Some(1);
    let rbsp3 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c3);
            // Par 0 campo: MB0 y MB1 B_Bi_16x16 (ref_idx L0 y L1 presentes por mb_field != 0!)
            w.write_ue(0);
            w.write_bit(true);
            for i in 0..2 {
                if i > 0 {
                    w.write_ue(0);
                }
                w.write_ue(MB_B_BI_16X16);
                cavlc_ref_idx(&mut w, 0, 2);
                cavlc_ref_idx(&mut w, 0, 2);
                for _ in 0..4 {
                    w.write_se(0);
                }
                cavlc::write_cbp_inter(&mut w, 0);
            }
            // Par 1 cuadro: MB2 y MB3 B_Bi_16x16 (ref_idx omitidos por num_ref == 1 y cuadro)
            w.write_ue(0);
            w.write_bit(false);
            for i in 0..2 {
                if i > 0 {
                    w.write_ue(0);
                }
                w.write_ue(MB_B_BI_16X16);
                for _ in 0..4 {
                    w.write_se(0);
                }
                cavlc::write_cbp_inter(&mut w, 0);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c3);
            let mut c = Codificador::nuevo(PIC_INIT_QP, CABAC_INIT_IDC + 1);
            // Par 0 campo
            c.decision(ctx::SKIP_B, 0);
            cabac_mb_field_decoding(&mut c, 0, true);
            for i in 0..2 {
                if i > 0 {
                    c.decision(ctx::SKIP_B, 0);
                }
                cabac_mb_type_b_bi_16x16(&mut c, 0);
                cabac_ref_idx(&mut c, 0, 0);
                cabac_ref_idx(&mut c, 0, 0);
                for base in [ctx::MVD_X, ctx::MVD_Y, ctx::MVD_X, ctx::MVD_Y] {
                    cabac_mvd_comp(&mut c, base, 0, 0);
                }
                cabac_cbp_croma(&mut c, None, None, 0);
            }
            c.terminacion_0();
            // Par 1 cuadro (ctx mb_field = 71)
            c.decision(ctx::SKIP_B + 1, 0);
            cabac_mb_field_decoding(&mut c, 1, false);
            cabac_mb_type_b_bi_16x16(&mut c, 1);
            for base in [ctx::MVD_X, ctx::MVD_Y, ctx::MVD_X, ctx::MVD_Y] {
                cabac_mvd_comp(&mut c, base, 0, 0);
            }
            cabac_cbp_croma(&mut c, None, Some(0), 0);
            c.decision(ctx::SKIP_B + 2, 0);
            cabac_mb_type_b_bi_16x16(&mut c, 2);
            for base in [ctx::MVD_X, ctx::MVD_Y, ctx::MVD_X, ctx::MVD_Y] {
                cabac_mvd_comp(&mut c, base, 0, 0);
            }
            cabac_cbp_croma(&mut c, Some(0), Some(0), 0);
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_NO_REF, &rbsp3);
    f
}

// ============================================================================
// E16a, E16b y E16c — Desbloqueo MBAFF (dos pasadas, yP croma y borde vertical)
// ============================================================================

/// **E16a**: `16×64` (`1×2` pares MBAFF, `cip = 1`, `QPY = 42`, `deblock_idc = 0`):
/// Par 0 campo `P_L0` (`MB0`: `110,110,146`; `MB1`: `146,146,110`) sobre Par 1 cuadro
/// `I_16x16` DC (`128,128,128`). En `y = 32` y `cy = 16`, dos pasadas `fieldModeInFrameFiltering`
/// con `yEk = 0, 1` y `bS = 3` (cláusula 8.7, `14415-14426`, `14667-14669`).
pub fn flujo_e16a_mbaff_desbloqueo_dos_pasadas(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 1, 1, 2));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, true, false),
    );
    // F0 (IDR sin filtro): Par 0 campo con MB0=(110,110,146) y MB1=(146,146,110); Par 1 neutro
    let c0 = cab_base(TipoCorte::Idr, entropia);
    let p0 = [
        (
            true,
            Pcm420::uniforme(110, 110, 146),
            Pcm420::uniforme(146, 146, 110),
        ),
        (
            false,
            Pcm420::uniforme(128, 128, 128),
            Pcm420::uniforme(128, 128, 128),
        ),
    ];
    anadir_nal(&mut f, NAL_IDR, &corte_mbaff_i_pcm(&c0, 1, &p0));

    // F1 (P, QPY=42, deblock_idc=0): Par 0 campo P_L0 + Par 1 cuadro I_16x16 DC (dc=0 -> 128)
    let mut c1 = cab_base(TipoCorte::PRef, entropia);
    c1.frame_num = 1;
    c1.poc_lsb = 2;
    c1.slice_qp_delta = 16;
    c1.deblock_idc = FILTRO_ACTIVO;
    let cero16 = [0i32; 16];
    let rbsp1 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c1);
            w.write_ue(0);
            w.write_bit(true);
            cavlc_p_l0(&mut w, 1, true, 0, (0, 0));
            w.write_ue(0);
            cavlc_p_l0(&mut w, 1, true, 0, (0, 0));
            w.write_ue(0);
            w.write_bit(false);
            for i in 0..2 {
                if i > 0 {
                    w.write_ue(0);
                }
                w.write_ue(MB_P_I16_DC_0_0);
                w.write_ue(MODO_CROMA_DC);
                w.write_se(0);
                cavlc::encode_residual_block(&mut w, &cero16, 16, 0);
            }
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c1);
            let mut c = Codificador::nuevo(42, CABAC_INIT_IDC + 1);
            // Par 0 campo: MB0 y MB1 P_L0
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_field_decoding(&mut c, 0, true);
            for i in 0..2 {
                if i > 0 {
                    c.decision(ctx::SKIP_P, 0);
                }
                cabac_mb_type_p_l0_16x16(&mut c);
                cabac_ref_idx(&mut c, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
                cabac_cbp_croma(&mut c, None, None, 0);
            }
            c.terminacion_0();
            // Par 1 cuadro (ctx mb_field = 71): MB2 y MB3 I_16x16 DC dc=0
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_field_decoding(&mut c, 1, false);
            for i in 0..2 {
                if i > 0 {
                    c.decision(ctx::SKIP_P + 1, 0);
                }
                cabac_mb_type_p_i16(&mut c, false, 0, MODO_DC);
                cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
                cabac_mb_qp_delta(&mut c, 0, false);
                // A no disp (Intra -> true); B es Inter en MB2 y dc_cbf=0 en MB3 -> false!
                cabac_bloque_16(
                    &mut c,
                    &cero16,
                    CTX_I16_DC,
                    EstructuraMb::Cuadro,
                    true,
                    false,
                );
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp1);
    f
}

/// **E16b**: `16×64` (`1×2` pares MBAFF, `QPY = 42`, `deblock_idc = 0`, todos `P_L0 mv=(0,0)`):
/// Par 0 cuadro (`110,110,146`) sobre Par 1 campo (`140,146,110`). Exige `mixedModeEdgeFlag = 1`
/// -> `bS = 1` en este borde inter sin residuo y
/// `yP = (yI + SubHeightC - 1) / SubHeightC` en 4:2:0 (`14519-14522`). El MB 3 filtra `cy = 17`
/// contra `15` (ecs. 8-444 y 8-445, `14540-14543`).
pub fn flujo_e16b_mbaff_desbloqueo_campo_sobre_cuadro(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 1, 1, 2));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, false, false),
    );
    let c0 = cab_base(TipoCorte::Idr, entropia);
    let p0 = [
        (
            false,
            Pcm420::uniforme(110, 110, 146),
            Pcm420::uniforme(110, 110, 146),
        ),
        (
            false,
            Pcm420::uniforme(140, 146, 110),
            Pcm420::uniforme(140, 146, 110),
        ),
    ];
    anadir_nal(&mut f, NAL_IDR, &corte_mbaff_i_pcm(&c0, 1, &p0));

    let mut c1 = cab_base(TipoCorte::PRef, entropia);
    c1.frame_num = 1;
    c1.poc_lsb = 2;
    c1.slice_qp_delta = 16;
    c1.deblock_idc = FILTRO_ACTIVO;
    let rbsp1 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c1);
            w.write_ue(0);
            w.write_bit(false);
            cavlc_p_l0(&mut w, 1, false, 0, (0, 0));
            w.write_ue(0);
            cavlc_p_l0(&mut w, 1, false, 0, (0, 0));
            w.write_ue(0);
            w.write_bit(true);
            cavlc_p_l0(&mut w, 1, true, 0, (0, 0));
            w.write_ue(0);
            cavlc_p_l0(&mut w, 1, true, 0, (0, 0));
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c1);
            let mut c = Codificador::nuevo(42, CABAC_INIT_IDC + 1);
            // Par 0 cuadro
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_field_decoding(&mut c, 0, false);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, None, None, 0);
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), None, 0);
            c.terminacion_0();
            // Par 1 campo (ctx mb_field = 70): MB2 y MB3 con ref_idx=0 codificado
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_field_decoding(&mut c, 0, true);
            for i in 0..2 {
                if i > 0 {
                    c.decision(ctx::SKIP_P + 1, 0);
                }
                cabac_mb_type_p_l0_16x16(&mut c);
                cabac_ref_idx(&mut c, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
                cabac_cbp_croma(&mut c, Some(0), None, 0);
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp1);
    f
}

/// **E16c**: `32×32` (`2×1` pares MBAFF, `QPY = 42`, `deblock_idc = 0`, regresión
/// borde con segmentos de bS 4 y de bS menor):
/// - Par 0 cuadro: `MB0` Intra `I_16x16` DC (`118`), `MB1` Inter `P_L0` (`118`).
/// - Par 1 campo: `MB2` y `MB3` Inter `P_L0` (`138`).
///
/// En el borde vertical `x = 16` del mismo MB de campo, las filas `0..15` filtran con **`bS = 4`**
/// (5 tomas) y las filas `16..31` con **`bS = 1`** (`mixedModeEdgeFlag = 1`, 3 tomas).
pub fn flujo_e16c_mbaff_desbloqueo_vertical_mixto(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 1, 2, 1));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, false, false),
    );
    let c0 = cab_base(TipoCorte::Idr, entropia);
    let p0 = [
        (
            false,
            Pcm420::uniforme(118, 128, 128),
            Pcm420::uniforme(118, 128, 128),
        ),
        (
            false,
            Pcm420::uniforme(138, 128, 128),
            Pcm420::uniforme(138, 128, 128),
        ),
    ];
    anadir_nal(&mut f, NAL_IDR, &corte_mbaff_i_pcm(&c0, 2, &p0));

    let mut c1 = cab_base(TipoCorte::PRef, entropia);
    c1.frame_num = 1;
    c1.poc_lsb = 2;
    c1.slice_qp_delta = 16;
    c1.deblock_idc = FILTRO_ACTIVO;
    let mut dc_m2 = [0i32; 16];
    dc_m2[0] = -2; // a QPY=42 -> 128 - 10 = 118
    let rbsp1 = match entropia {
        Entropia::Cavlc => {
            let mut w = BitWriter::new();
            escribir_cabecera_corte(&mut w, &c1);
            // Par 0 cuadro: MB0 I_16x16 DC (-2 -> 118), MB1 P_L0 (118)
            w.write_ue(0);
            w.write_bit(false);
            w.write_ue(MB_P_I16_DC_0_0);
            w.write_ue(MODO_CROMA_DC);
            w.write_se(0);
            cavlc::encode_residual_block(&mut w, &dc_m2, 16, 0);
            w.write_ue(0);
            cavlc_p_l0(&mut w, 1, false, 0, (0, 0));
            // Par 1 campo: MB2 y MB3 P_L0 (138)
            w.write_ue(0);
            w.write_bit(true);
            cavlc_p_l0(&mut w, 1, true, 0, (0, 0));
            w.write_ue(0);
            cavlc_p_l0(&mut w, 1, true, 0, (0, 0));
            w.rbsp_trailing_bits();
            w.into_bytes()
        }
        Entropia::Cabac => {
            let mut r = cabecera_corte_cabac(&c1);
            let mut c = Codificador::nuevo(42, CABAC_INIT_IDC + 1);
            // Par 0 cuadro
            c.decision(ctx::SKIP_P, 0);
            cabac_mb_field_decoding(&mut c, 0, false);
            cabac_mb_type_p_i16(&mut c, false, 0, MODO_DC);
            cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
            cabac_mb_qp_delta(&mut c, 0, false);
            cabac_bloque_16(&mut c, &dc_m2, CTX_I16_DC, EstructuraMb::Cuadro, true, true);
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_type_p_l0_16x16(&mut c);
            cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
            cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
            cabac_cbp_croma(&mut c, Some(0), None, 0);
            c.terminacion_0();
            // Par 1 campo (ctx mb_field = 70)
            c.decision(ctx::SKIP_P + 1, 0);
            cabac_mb_field_decoding(&mut c, 0, true);
            for i in 0..2 {
                if i > 0 {
                    c.decision(ctx::SKIP_P + 1, 0);
                }
                cabac_mb_type_p_l0_16x16(&mut c);
                cabac_ref_idx(&mut c, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_X, 0, 0);
                cabac_mvd_comp(&mut c, ctx::MVD_Y, 0, 0);
                cabac_cbp_croma(&mut c, None, Some(0), 0);
            }
            r.extend(c.terminar());
            r
        }
    };
    anadir_nal(&mut f, NAL_CORTE_REF, &rbsp1);
    f
}

// ============================================================================
// R3a y R3b — Robustez MBAFF: first_mb_in_slice en pares y deblock_idc = 2
// ============================================================================

/// **R3a**: `16×32` (`1×1` par MBAFF -> único `first_mb_in_slice` válido es `0`), corte con
/// `first_mb_in_slice = 1` (`CurrMbAddr = 2 >= PicSizeInMbs`, cláusula 7.4.3):
/// debe dar `Truncated`.
pub fn flujo_r3a_mbaff_first_mb_fuera_de_rango(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 0, 1, 1));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, false, false),
    );
    let mut c0 = cab_base(TipoCorte::Idr, entropia);
    c0.first_mb = 1;
    let p0 = [(
        false,
        Pcm420::uniforme(128, 128, 128),
        Pcm420::uniforme(128, 128, 128),
    )];
    anadir_nal(&mut f, NAL_IDR, &corte_mbaff_i_pcm(&c0, 1, &p0));
    f
}

/// **R3c**: `32×64` (`2×2` pares MBAFF de cuadro, sin filtro, CAVLC) en dos cortes: el primero,
/// el par 0 (`I_PCM` de 50); el segundo, los pares 1 y 2 (`I_PCM` de 100) y el 3 (`I_16x16` DC
/// sin residuo, croma DC). El par 3 tiene arriba (par 1) y a la izquierda (par 2) en su corte,
/// pero la esquina (par 0) es de otro corte: no está disponible (cláusula 6.4.1).
pub fn flujo_r3c_mbaff_esquina_de_otro_corte() -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 0, 2, 2));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(Entropia::Cavlc, false, 1, false, 0, false, false),
    );
    let esquina = Pcm420::uniforme(R3C_ESQUINA, 128, 128);
    let vecino = Pcm420::uniforme(R3C_VECINO, 128, 128);
    let cero = [0i32; 16];
    for (first_mb, pares) in [(0u32, 1usize), (1, 3)] {
        let mut cab = cab_base(TipoCorte::Idr, Entropia::Cavlc);
        cab.first_mb = first_mb;
        let mut w = BitWriter::new();
        escribir_cabecera_corte(&mut w, &cab);
        for par in first_mb as usize..first_mb as usize + pares {
            w.write_bit(false); // mb_field_decoding_flag: cuadro
            if par < 3 {
                let pcm = if par == 0 { &esquina } else { &vecino };
                for _ in 0..2 {
                    w.write_ue(MB_I_PCM);
                    escribir_pcm_420_8b(&mut w, &pcm.y, &pcm.cb, &pcm.cr);
                }
            } else {
                // nC del DC: el superior ve dos I_PCM (16 y 16, nC = 16); el inferior, un I_PCM
                // y el superior sin coeficientes (nC = (16 + 0 + 1) >> 1 = 8; cláusula 9.2.1).
                for nc in [16, 8] {
                    w.write_ue(MB_I16_DC_0_0);
                    w.write_ue(MODO_CROMA_DC);
                    w.write_se(0); // mb_qp_delta
                    cavlc::encode_residual_block(&mut w, &cero, 16, nc);
                }
            }
        }
        w.rbsp_trailing_bits();
        anadir_nal(&mut f, NAL_IDR, &w.into_bytes());
    }
    f
}

/// Luma del par 0 de R3c, la esquina del par 3.
pub const R3C_ESQUINA: u8 = 50;
/// Luma de los pares 1 y 2 de R3c, arriba y a la izquierda del par 3.
pub const R3C_VECINO: u8 = 100;

/// **R3b**: `16×64` (`1×2` pares cuadro MBAFF, `QPY = 42`, `disable_deblocking_filter_idc = 2` en
/// dos cortes separados `first_mb_in_slice = 0` y `1`): filtra bordes internos de par `y = 16` y
/// `y = 48` (`bS = 4`) y conserva el borde entre cortes `y = 32` (cláusula 8.7).
pub fn flujo_r3b_mbaff_deblock_idc2_dos_cortes(entropia: Entropia) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 0, 1, 2));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, false, false),
    );
    let mut dc_m2 = [0i32; 16];
    dc_m2[0] = -2; // 128 - 10 = 118
    let mut dc_p4 = [0i32; 16];
    dc_p4[0] = 4; // 118 + 20 = 138
    for first_mb in 0..2u32 {
        let mut cab = cab_base(TipoCorte::Idr, entropia);
        cab.first_mb = first_mb;
        cab.slice_qp_delta = 16;
        cab.deblock_idc = FILTRO_SIN_BORDES_CORTE;
        let rbsp = match entropia {
            Entropia::Cavlc => {
                let mut w = BitWriter::new();
                escribir_cabecera_corte(&mut w, &cab);
                w.write_bit(false);
                for dc in [&dc_m2, &dc_p4] {
                    w.write_ue(MB_I16_DC_0_0);
                    w.write_ue(MODO_CROMA_DC);
                    w.write_se(0);
                    cavlc::encode_residual_block(&mut w, dc, 16, 0);
                }
                w.rbsp_trailing_bits();
                w.into_bytes()
            }
            Entropia::Cabac => {
                let mut r = cabecera_corte_cabac(&cab);
                let mut c = Codificador::nuevo(42, MODELO_I);
                cabac_mb_field_decoding(&mut c, 0, false);
                cabac_mb_type_i16(&mut c, 0, false, 0, MODO_DC);
                cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
                cabac_mb_qp_delta(&mut c, 0, false);
                cabac_bloque_16(&mut c, &dc_m2, CTX_I16_DC, EstructuraMb::Cuadro, true, true);
                cabac_mb_type_i16(&mut c, 1, false, 0, MODO_DC);
                cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
                cabac_mb_qp_delta(&mut c, 0, false);
                cabac_bloque_16(&mut c, &dc_p4, CTX_I16_DC, EstructuraMb::Cuadro, true, true);
                r.extend(c.terminar());
                r
            }
        };
        anadir_nal(&mut f, NAL_IDR, &rbsp);
    }
    f
}

// ============================================================================
// Barreras de la ronda h: QP de un I_PCM y empate de POC en la tabla 8-6
// ============================================================================

/// Cuadro IDR MBAFF de 2×1 pares de cuadro `I_PCM`, con el filtro activo y QP de corte `qp`: los
/// dos macrobloques del par izquierdo llevan las muestras `(Y, Cb, Cr)` de `muestras[0]` y los del
/// derecho las de `muestras[1]`.
pub fn flujo_i_pcm_con_qp_de_corte(
    entropia: Entropia,
    qp: i32,
    muestras: [(u8, u8, u8); 2],
) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &construir_sps_mbaff(PERFIL_MAIN, 1, 2, 1));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, false, 1, false, 0, false, false),
    );
    let mut cab = cab_base(TipoCorte::Idr, entropia);
    cab.deblock_idc = FILTRO_ACTIVO;
    cab.slice_qp_delta = qp - PIC_INIT_QP;
    let pares = muestras.map(|(y, cb, cr)| {
        (
            false,
            Pcm420::uniforme(y, cb, cr),
            Pcm420::uniforme(y, cb, cr),
        )
    });
    anadir_nal(&mut f, NAL_IDR, &corte_mbaff_i_pcm(&cab, 2, &pares));
    f
}

/// `slice_type` P (tabla 7-6, 5: todos los cortes de la imagen son P).
const CORTE_P_TODOS: u32 = 5;
/// `max_num_ref_frames` del flujo del empate: Z, Y y el par de campos C.
const REFS_EMPATE: u32 = 3;
/// Entradas activas de las listas de los campos de C (override en la cabecera).
const REFS_CAMPO_EMPATE: u32 = 4;
/// Luma del almacén Z (IDR) y del Y (I de referencia) del flujo del empate.
pub const LUMA_EMPATE_Z: u8 = 40;
pub const LUMA_EMPATE_Y: u8 = 120;
/// Croma de todos los almacenes del flujo del empate.
pub const CROMA_EMPATE: u8 = 128;
/// `frame_num` de Z, Y, C y B.
const FRAME_NUM_Z: u32 = 0;
const FRAME_NUM_Y: u32 = 1;
const FRAME_NUM_C: u32 = 2;
const FRAME_NUM_B: u32 = 3;
/// `pic_order_cnt_lsb` de Z, Y, el campo superior de C, el inferior de C y B.
const POC_Z: u32 = 0;
const POC_Y: u32 = 4;
const POC_C_SUPERIOR: u32 = 2;
const POC_C_INFERIOR: u32 = 10;
const POC_B: u32 = 6;
/// `ref_idx_l0` del campo superior de C: [Ys, Yi, Zs, Zi] (8.2.4.2.2 y 8.2.4.2.5,
/// y `9410-9425`), el 2 es el superior de Z.
const REF_C_SUPERIOR_A_Z: u32 = 2;
/// `ref_idx_l0` del campo inferior de C: [Yi, Cs, Zi, Ys, Zs] (C entra primero por ser el segundo
/// campo de su par), el 0 es el inferior de Y.
const REF_C_INFERIOR_A_Y: u32 = 0;

/// **Empate de POC** (tabla 8-6 con 8-175 y 8-176), en CAVLC, 16×32:
/// - Z: IDR, cuadro MBAFF `I_PCM` de luma [`LUMA_EMPATE_Z`], POC 0.
/// - Y: I de referencia, cuadro MBAFF `I_PCM` de luma [`LUMA_EMPATE_Y`], POC 4.
/// - C: par de campos P (`field_pic_flag` 1), POC 2 (superior) y 10 (inferior), un `P_L0_16x16`
///   de vector nulo y sin residuo en cada campo: el superior copia el superior de Z y el inferior
///   el inferior de Y.
/// - B: cuadro MBAFF B no de referencia, POC 6, directo temporal, un par de cuadro con dos
///   `B_Direct_16x16`. Con todas las referencias por debajo de 6, RefPicList0 = [Y, C, Z]
///   (8.2.4.2.3, POC 4, 2 y 2 = Min(2, 10), 0) y RefPicList1 sale igual, así que se cambian sus
///   dos primeras: RefPicList1[0] = C. topAbsDiffPOC = |2 − 6| = 4 =
///   bottomAbsDiffPOC = |10 − 6|.
pub fn flujo_directo_empate_de_poc_con_par_de_campos() -> Vec<u8> {
    let entropia = Entropia::Cavlc;
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps_mbaff(PERFIL_MAIN, REFS_EMPATE, 1, 1),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, true, 1, false, 0, false, false),
    );
    for (tipo, nal, numero, poc, valor) in [
        (TipoCorte::Idr, NAL_IDR, FRAME_NUM_Z, POC_Z, LUMA_EMPATE_Z),
        (
            TipoCorte::IRef,
            NAL_CORTE_REF,
            FRAME_NUM_Y,
            POC_Y,
            LUMA_EMPATE_Y,
        ),
    ] {
        let mut cab = cab_base(tipo, entropia);
        cab.bottom_poc_present = true;
        cab.frame_num = numero;
        cab.poc_lsb = poc;
        let pares = pares_cuadro_pcm(1, 1, |_, _| valor, CROMA_EMPATE, CROMA_EMPATE);
        anadir_nal(&mut f, nal, &corte_mbaff_i_pcm(&cab, 1, &pares));
    }
    for (inferior, poc, ref_idx) in [
        (false, POC_C_SUPERIOR, REF_C_SUPERIOR_A_Z),
        (true, POC_C_INFERIOR, REF_C_INFERIOR_A_Y),
    ] {
        anadir_nal(
            &mut f,
            NAL_CORTE_REF,
            &corte_p_de_campo(inferior, poc, ref_idx),
        );
    }
    let mut b = cab_base(TipoCorte::BNoRef, entropia);
    b.bottom_poc_present = true;
    b.frame_num = FRAME_NUM_B;
    b.poc_lsb = POC_B;
    b.num_ref_l0 = Some(REFS_EMPATE);
    b.num_ref_l1 = Some(REFS_EMPATE);
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, &b);
    w.write_ue(0); // mb_skip_run
    w.write_bit(false); // mb_field_decoding_flag: par de cuadro
    for mitad in 0..2 {
        if mitad == 1 {
            w.write_ue(0); // mb_skip_run
        }
        w.write_ue(MB_B_DIRECT);
        cavlc::write_cbp_inter(&mut w, 0);
    }
    w.rbsp_trailing_bits();
    anadir_nal(&mut f, NAL_CORTE_NO_REF, &w.into_bytes());
    f
}

/// Corte P de un campo de C (cláusula 7.3.3, `field_pic_flag` 1: sin `delta_pic_order_cnt_bottom`) con un
/// solo `P_L0_16x16` de vector nulo, sin residuo y con `ref_idx_l0` `ref_idx`.
fn corte_p_de_campo(inferior: bool, poc_lsb: u32, ref_idx: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_P_TODOS);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(FRAME_NUM_C, 4);
    w.write_bit(true); // field_pic_flag
    w.write_bit(inferior); // bottom_field_flag
    w.write_bits(poc_lsb, 4); // pic_order_cnt_lsb
    w.write_bit(true); // num_ref_idx_active_override_flag
    w.write_ue(REFS_CAMPO_EMPATE - 1);
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    w.write_ue(0); // mb_skip_run
    cavlc_p_l0(&mut w, REFS_CAMPO_EMPATE, false, ref_idx, (0, 0));
    w.rbsp_trailing_bits();
    w.into_bytes()
}

// ============================================================================
// Barreras de la ronda i: colZeroFlag en un corte de continuación y la ruta de 16 bits
// ============================================================================

/// `max_num_ref_frames` del flujo de continuación: Z y el par de campos C.
const REFS_CONTINUACION: u32 = 2;
/// Pares (uno por columna de macrobloques) del cuadro B: el de campo del primer corte, el que da
/// el vector y el directo.
pub const PARES_CONTINUACION: usize = 3;
/// Macrobloques de cada campo de C: una fila de [`PARES_CONTINUACION`] macrobloques.
const MBS_CAMPO_CONTINUACION: u32 = PARES_CONTINUACION as u32;
/// Luma de Z en la columna 0 y su aumento por columna: `luma = BASE + PASO · x` (rampa horizontal,
/// para que un desplazamiento horizontal cambie las muestras).
const BASE_RAMPA: u8 = 10;
const PASO_RAMPA: u8 = 4;
/// Luma de los macrobloques `I_PCM` del par de campo del primer corte del cuadro B: el superior
/// lleva el campo superior (filas pares) y el inferior el inferior (filas impares).
pub const LUMA_CAMPO_SUPERIOR: u8 = 60;
pub const LUMA_CAMPO_INFERIOR: u8 = 200;
/// Croma de todos los macrobloques del flujo de continuación.
pub const CROMA_CONTINUACION: u8 = 128;
/// Muestras de luma enteras que se desplaza a la derecha el vector de los `B_L0_16x16`.
pub const DESPLAZAMIENTO_MUESTRAS: usize = 4;
/// El mismo vector en cuartos de muestra de luma (8-223: `xIntL = xAL + (mvLX[0] >> 2) + xL`).
const MV_X_CUARTOS: i32 = 4 * DESPLAZAMIENTO_MUESTRAS as i32;
/// `frame_num` de Z, C y B.
const FRAME_NUM_Z_CONT: u32 = 0;
const FRAME_NUM_C_CONT: u32 = 1;
const FRAME_NUM_B_CONT: u32 = 2;
/// `pic_order_cnt_lsb` de Z, B y los dos campos de C.
const POC_Z_CONT: u32 = 0;
const POC_B_CONT: u32 = 2;
const POC_C_SUPERIOR_CONT: u32 = 4;
const POC_C_INFERIOR_CONT: u32 = 6;
/// Los `mb_type` de 23 a 48 de un corte B son los de la tabla 7-11 más 23.
const DESPLAZAMIENTO_INTRA_B: u32 = 23;
const MB_B_I_PCM: u32 = DESPLAZAMIENTO_INTRA_B + MB_I_PCM;
/// `first_mb_in_slice` del segundo corte del cuadro B: el par 1 (`CurrMbAddr = 2`, 7-34).
const PRIMER_PAR_SEGUNDO_CORTE: u32 = 1;

/// Luma de Z, y de C, que la copia, en la columna `x`.
pub fn luma_rampa(x: usize) -> u8 {
    BASE_RAMPA + PASO_RAMPA * u8::try_from(x).expect("columna de la rampa")
}

/// **colZeroFlag en un corte de continuación tras un par de campo** (cláusula 8.4.1.2.2), en CAVLC, 48×32:
/// - Z: IDR, cuadro MBAFF de tres pares de cuadro `I_PCM` con la luma [`luma_rampa`], POC 0.
/// - C: par de campos P de referencia, POC 4 (superior) y 6 (inferior). Cada campo es una fila de
///   tres `P_Skip`: vector nulo y `refIdxL0` 0 (8-174 y 8.4.1.1: `mbAddrB`
///   no está disponible), con RefPicList0[0] el campo de Z de su paridad (8.2.4.2.5,
///   ). C copia Z.
/// - B: cuadro MBAFF B no de referencia, POC 2, directo espacial, en dos cortes:
///   - el primero es el par 0, un par de **campo** de dos `I_PCM`: el corte acaba en un
///     macrobloque de campo;
///   - el segundo empieza en el par 1, un par de cuadro con dos `B_L0_16x16` de vector
///     ([`MV_X_CUARTOS`], 0), y sigue con el par 2, un par de cuadro con dos `B_Direct_16x16`.
pub fn flujo_directo_espacial_en_corte_de_continuacion() -> Vec<u8> {
    let entropia = Entropia::Cavlc;
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps_mbaff(PERFIL_MAIN, REFS_CONTINUACION, MBS_CAMPO_CONTINUACION, 1),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(entropia, true, 1, false, 0, false, false),
    );
    let mut z = cab_base(TipoCorte::Idr, entropia);
    z.bottom_poc_present = true;
    z.frame_num = FRAME_NUM_Z_CONT;
    z.poc_lsb = POC_Z_CONT;
    let pares = pares_cuadro_pcm(
        PARES_CONTINUACION,
        1,
        |x, _| luma_rampa(x),
        CROMA_CONTINUACION,
        CROMA_CONTINUACION,
    );
    anadir_nal(
        &mut f,
        NAL_IDR,
        &corte_mbaff_i_pcm(&z, PARES_CONTINUACION, &pares),
    );
    for (inferior, poc) in [(false, POC_C_SUPERIOR_CONT), (true, POC_C_INFERIOR_CONT)] {
        anadir_nal(
            &mut f,
            NAL_CORTE_REF,
            &corte_p_de_campo_saltado(inferior, poc),
        );
    }
    let mut b = cab_base(TipoCorte::BNoRef, entropia);
    b.bottom_poc_present = true;
    b.frame_num = FRAME_NUM_B_CONT;
    b.poc_lsb = POC_B_CONT;
    b.direct_spatial = true;
    anadir_nal(&mut f, NAL_CORTE_NO_REF, &corte_b_par_de_campo_i_pcm(&b));
    b.first_mb = PRIMER_PAR_SEGUNDO_CORTE;
    anadir_nal(&mut f, NAL_CORTE_NO_REF, &corte_b_vector_y_directo(&b));
    f
}

/// Primer corte del cuadro B: el par 0 de campo con dos `I_PCM` (`mb_type` 48 en un corte B).
fn corte_b_par_de_campo_i_pcm(cab: &ConfigCorte<'_>) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, cab);
    for (mitad, luma) in [LUMA_CAMPO_SUPERIOR, LUMA_CAMPO_INFERIOR]
        .into_iter()
        .enumerate()
    {
        w.write_ue(0); // mb_skip_run
        if mitad == 0 {
            w.write_bit(true); // mb_field_decoding_flag: par de campo
        }
        w.write_ue(MB_B_I_PCM);
        let pcm = Pcm420::uniforme(luma, CROMA_CONTINUACION, CROMA_CONTINUACION);
        escribir_pcm_420_8b(&mut w, &pcm.y, &pcm.cb, &pcm.cr);
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Segundo corte del cuadro B: el par 1 de cuadro con dos `B_L0_16x16` sin residuo (el superior
/// con mvd ([`MV_X_CUARTOS`], 0) y predictor nulo; el inferior con mvd nulo y predictor el vector
/// del superior, 8-211) y el par 2 de cuadro con dos `B_Direct_16x16` sin residuo. `ref_idx_l0` no
/// se escribe: una sola referencia activa y macrobloque de cuadro (cláusula 7.3.5.1).
fn corte_b_vector_y_directo(cab: &ConfigCorte<'_>) -> Vec<u8> {
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, cab);
    for (mitad, mvd_x) in [MV_X_CUARTOS, 0].into_iter().enumerate() {
        w.write_ue(0); // mb_skip_run
        if mitad == 0 {
            w.write_bit(false); // mb_field_decoding_flag: par de cuadro
        }
        w.write_ue(MB_B_L0_16X16);
        w.write_se(mvd_x);
        w.write_se(0);
        cavlc::write_cbp_inter(&mut w, 0);
    }
    for mitad in 0..2 {
        w.write_ue(0); // mb_skip_run
        if mitad == 0 {
            w.write_bit(false); // mb_field_decoding_flag: par de cuadro
        }
        w.write_ue(MB_B_DIRECT);
        cavlc::write_cbp_inter(&mut w, 0);
    }
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// Corte P de un campo de C (cláusula 7.3.3, `field_pic_flag` 1) con todos sus macrobloques `P_Skip`.
fn corte_p_de_campo_saltado(inferior: bool, poc_lsb: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_P_TODOS);
    w.write_ue(0); // pic_parameter_set_id
    w.write_bits(FRAME_NUM_C_CONT, 4);
    w.write_bit(true); // field_pic_flag
    w.write_bit(inferior); // bottom_field_flag
    w.write_bits(poc_lsb, 4); // pic_order_cnt_lsb
    w.write_bit(false); // num_ref_idx_active_override_flag: una referencia activa
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    w.write_ue(MBS_CAMPO_CONTINUACION); // mb_skip_run: todo el campo
    w.rbsp_trailing_bits();
    w.into_bytes()
}
