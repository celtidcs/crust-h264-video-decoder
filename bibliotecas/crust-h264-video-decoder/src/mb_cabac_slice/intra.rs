//! Macrobloques intra en CABAC, comunes a los tres tipos de corte: `mb_type` del corte I, `I_PCM`,
//! `I_16x16`, `I_4x4` e `I_8x8` (UIT-T H.264 cláusulas 7.3.5, 8.3, 9.3).

use crate::constantes::{indice_nnz_croma, AcCroma, BLOQUES_CROMA_MAX, NNZ_POR_MB};
use alloc::boxed::Box;

use crust_h264_common::cabac_tables::NZC_CACHE;
use crust_h264_common::predict::{nnz_raster_from_z, I16Mode, LUMA_4X4_SCAN_XY};
use crust_h264_common::BitReader;

use super::estado::{CorteCabac, PosicionMb, RejillasCorte, ResultadoMb};
use super::residuo444::ResiduoI16Pasada;
use super::{
    bytes_i_pcm, bytes_i_pcm_444, cond_term_flag, valor_vecino, CATEGORIA_I_16X16, CATEGORIA_I_NXN,
    CATEGORIA_I_PCM, CBP_I_PCM, CTX_TRANSFORM_8X8, MB_TYPE_I_PCM, NNZ_I_PCM, NZC_NO_DISPONIBLE,
};
use crate::cabac::Cabac;
use crate::cabac_residuo::{
    residuo_croma_eng, resolve_ndc, ResidualOut, BIT_CBF_DC_444, COMP_CB_444, COMP_CR_444,
    RP_CHROMA_DC, RP_I16_DC,
};
use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::mb_cabac::{
    intra4x4_pred_mode_eng, parse_cbp_cabac_formato, parse_intra_chroma_pred_mode_cabac,
    parse_mb_qp_delta_cabac, parse_mb_type_i_cabac,
};
use crate::mb_intra::modo_intra_desde_rem;
use crate::sp_mb::NivelesSi;

/// `ctxIdxOffset` del prefijo de `mb_type` en los cortes SI (tabla 9-34).
const CTX_PREFIJO_SI: usize = 0;

impl<M: crate::muestra_dec::MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// `mb_type` de un macrobloque de un corte I (cláusula 9.3.3.1.1.3: el contexto cuenta los vecinos
    /// que no son `I_NxN`).
    ///
    /// # Errors
    /// `MbError::Inconsistent` si la tabla de categorías no cubre un vecino disponible.
    pub(super) fn mb_type_cabac_i(
        corte: &mut CorteCabac<'_, M>,
        pos: PosicionMb,
    ) -> Result<u32, MbError> {
        let CorteCabac { cab, rejillas, .. } = corte;
        let RejillasCorte { cat, .. } = rejillas;
        let PosicionMb { left, top, .. } = pos;

        let li = cond_term_flag(cat, left, |c| c >= CATEGORIA_I_16X16, "cat")?;
        let ti = cond_term_flag(cat, top, |c| c >= CATEGORIA_I_16X16, "cat")?;
        Ok(parse_mb_type_i_cabac(cab, li + ti))
    }

    /// Un macrobloque de un corte SI en CABAC: el prefijo de `mb_type` (cláusula 9.3.2.5, un bin con
    /// `ctxIdxOffset` 0) y, si es SI, el macrobloque entero; si no, el `mb_type` I del sufijo
    /// (`ctxIdxOffset` 3), que decodifica `mb_cabac_intra`.
    ///
    /// # Errors
    /// Los de la decodificación del macrobloque y `MbError::Inconsistent` si una rejilla no cubre
    /// un vecino disponible.
    pub(super) fn mb_cabac_corte_si(
        &mut self,
        corte: &mut CorteCabac<'_, M>,
        pos: PosicionMb,
        qs: u8,
    ) -> Result<ResultadoMb, MbError> {
        let PosicionMb {
            casilla, left, top, ..
        } = pos;
        // cláusula 9.3.3.1.1.3: condTermFlagN es 0 si N no está disponible o es SI (prefijo, offset 0) o
        // es I_NxN (sufijo, offset 3). Un SI no es I_NxN: en el sufijo cuenta 1.
        let es_si = |n: Option<usize>| -> Result<Option<bool>, MbError> {
            n.map(|i| {
                self.mb_si
                    .get(i)
                    .copied()
                    .ok_or(MbError::Inconsistent("mb_si"))
            })
            .transpose()
        };
        let (si_a, si_b) = (es_si(left)?, es_si(top)?);
        let prefijo = usize::from(si_a == Some(false)) + usize::from(si_b == Some(false));
        let si = corte.cab.decode_decision(CTX_PREFIJO_SI + prefijo) == 0;
        if let Some(m) = self.mb_si.get_mut(casilla) {
            *m = si;
        }
        if si {
            return self.mb_cabac_si(corte, pos, qs).map(ResultadoMb::Terminado);
        }
        let RejillasCorte { cat, .. } = &corte.rejillas;
        let li = cond_term_flag(cat, left, |c| c >= CATEGORIA_I_16X16, "cat")?
            | usize::from(si_a == Some(true));
        let ti = cond_term_flag(cat, top, |c| c >= CATEGORIA_I_16X16, "cat")?
            | usize::from(si_b == Some(true));
        Ok(ResultadoMb::Intra(parse_mb_type_i_cabac(
            &mut corte.cab,
            li + ti,
        )))
    }

    /// Un macrobloque SI en CABAC (tabla 7-12: Intra_4x4 de predicción, cláusula 8.6.2). Su sintaxis
    /// es la de un `I_NxN` sin `transform_size_8x8_flag`. Devuelve `end_of_slice_flag`.
    ///
    /// # Errors
    /// Los de la decodificación del macrobloque.
    fn mb_cabac_si(
        &mut self,
        corte: &mut CorteCabac<'_, M>,
        pos: PosicionMb,
        qs: u8,
    ) -> Result<bool, MbError> {
        self.edc_flush()?;
        self.span_flush()?;
        *self
            .mb_kind
            .get_mut(pos.casilla)
            .ok_or(MbError::Inconsistent("mb_kind"))? = crust_h264_common::deblock::MB_KIND_INTRA;
        let cci = cond_term_flag(
            &corte.rejillas.cmode,
            pos.left,
            |c| (1..=3).contains(&c),
            "cmode",
        )? + cond_term_flag(
            &corte.rejillas.cmode,
            pos.top,
            |c| (1..=3).contains(&c),
            "cmode",
        )?;
        self.mb_actual_si = true;
        let hecho = self.intra_nxn(corte, pos, cci, Some(qs));
        self.mb_actual_si = false;
        hecho
    }

    /// Un macrobloque intra de cualquier tipo de corte (`I_PCM`, `I_16x16`, `I_4x4` o `I_8x8`) con su
    /// `mb_type` ya leído y normalizado a la numeración del corte I (cláusula 7.4.5, tabla 7-11).
    /// Devuelve `end_of_slice_flag`.
    ///
    /// # Errors
    /// Los de la decodificación del macrobloque.
    pub(super) fn mb_cabac_intra(
        &mut self,
        corte: &mut CorteCabac<'_, M>,
        pos: PosicionMb,
        mb_type: u32,
    ) -> Result<bool, MbError> {
        let PosicionMb {
            mbx,
            mby,
            left,
            top,
            ..
        } = pos;

        // H-48: the CABAC intra path is INLINED in this loop, not routed through
        // `decode_intra_mb` (which only the CAVLC readers call) — wiring the scope
        // there reported ZERO calls against 480,510 intra-pred calls. All three
        // intra entries (I-slice, P-slice mb_type>3, B-slice bmt>=23) converge
        // here, so this is the one point that sees every intra MB.
        self.edc_flush()?; // intra reconstruction reads neighbour PIXELS
                           // Intra prediction ALSO reads the coded_y/modes_y/inter_y grids a
                           // deferred span still owes (this arm is inline — it never passes
                           // decode_b_mb's flush). Caught by the tempete ARM-DIFF.
        self.span_flush()?;
        // Intra bS is a constant pattern (4 on MB edges, 3 internal) — written
        // here because CABAC inlines I recon and never calls decode_intra_mb.
        *self
            .mb_kind
            .get_mut(mby * self.mb_w + mbx)
            .ok_or(MbError::Inconsistent("mb_kind"))? = crust_h264_common::deblock::MB_KIND_INTRA;
        if mb_type == MB_TYPE_I_PCM {
            return self.intra_pcm(corte, pos);
        }
        // chroma-pred-mode ctxInc from neighbour chroma modes (1..=3).
        let cci = cond_term_flag(
            &corte.rejillas.cmode,
            left,
            |c| (1..=3).contains(&c),
            "cmode",
        )? + cond_term_flag(
            &corte.rejillas.cmode,
            top,
            |c| (1..=3).contains(&c),
            "cmode",
        )?;

        if mb_type != 0 {
            return self.intra_16x16(corte, pos, mb_type, cci);
        }
        self.intra_nxn(corte, pos, cci, None)
    }

    /// `intra_chroma_pred_mode` (cláusula 7.3.5.1), que solo existe con ChromaArrayType 1 o 2; en
    /// monocromo, DC (0), que sobre los planos neutros no cambia nada.
    fn modo_croma_cabac(&self, cab: &mut crate::cabac::Cabac, cci: usize) -> u8 {
        if self.hay_croma() {
            parse_intra_chroma_pred_mode_cabac(cab, cci) as u8
        } else {
            0
        }
    }

    /// `I_PCM` (cláusula 7.3.5): las 384 muestras van en crudo dentro del flujo CABAC, alineadas a byte; el
    /// motor se reinicia tras ellas conservando los contextos (cláusula 9.3.1). Devuelve `end_of_slice_flag`.
    ///
    /// # Errors
    /// Los de la decodificación del macrobloque.
    pub(super) fn intra_pcm(
        &mut self,
        corte: &mut CorteCabac<'_, M>,
        pos: PosicionMb,
    ) -> Result<bool, MbError> {
        let CorteCabac {
            cab,
            last_delta_qp,
            rbsp,
            rejillas,
            ..
        } = corte;
        let RejillasCorte {
            cat,
            mb_cbp,
            cmode,
            mb_nzc,
            cbf_dc,
            nzc_planos,
            ..
        } = rejillas;
        // Las rejillas por macrobloque van por casilla (en MBAFF no es la dirección).
        let PosicionMb {
            casilla: addr,
            mbx,
            mby,
            ..
        } = pos;

        // ---- I_PCM (spec clause 7.3.5): raw byte-aligned sample bytes (384 with 8-bit 4:2:0) inside
        // the CABAC stream. The PCM marker was a terminate bin, so the engine
        // has stopped; DecodeFlush + pcm_alignment_zero_bit put the samples
        // at `pcm_start_byte()`, and the engine re-initialises after them
        // with its CONTEXTS KEPT (clause 9.3.1). All three slice types (I, P via
        // mbt 30, B via bmt 48) reach here as mb_type 25.
        let pcm = cab.pcm_start_byte();
        // BitDepthY y BitDepthC bits por muestra; en monocromo solo hay muestras de luma
        // (MbWidthC = MbHeightC = 0, cláusula 7.3.5).
        let croma = self
            .hay_croma()
            .then(|| (M::bits(self.bits.croma), self.mbhc));
        let end = pcm
            + match self.modo_444.as_ref() {
                Some(m) => bytes_i_pcm_444(m.bits_pcm),
                None => bytes_i_pcm(M::bits(self.bits.luma), croma),
            };
        if end > rbsp.len() {
            return Err(MbError::Truncated);
        }
        let mut pr = BitReader::new(&rbsp[pcm..end]);
        self.decode_ipcm(&mut pr, mbx, mby)?;
        cab.reinit_at(end);
        // Neighbour context (cláusula 7.4.5 + cláusula 9.3.3.1.1.x inferences): intra, QPy
        // unchanged (no mb_qp_delta — its ctxInc resets), CodedBlockPattern
        // luma/chroma inferred 15/2, every coded_block_flag (incl. DC) 1,
        // nnz 16, chroma pred mode 0.
        // PARCHE DE CONFORMIDAD: QPY de un I_PCM para el desbloqueo = 0 (cláusula 8.7.2.2);
        // `cur_qp` (predicción del siguiente) no cambia.
        *self
            .mb_qp
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("mb_qp"))? = crate::qp::qp_prima_de_i_pcm(self.qp_bd);
        *cat.get_mut(addr).ok_or(MbError::Inconsistent("cat"))? = CATEGORIA_I_PCM;
        *cmode.get_mut(addr).ok_or(MbError::Inconsistent("cmode"))? = 0;
        *mb_cbp
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("mb_cbp"))? = CBP_I_PCM;
        *cbf_dc
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("cbf_dc"))? = (1 << RP_I16_DC)
            | (1 << RP_CHROMA_DC)
            | (1 << (RP_CHROMA_DC + 1))
            | (1 << BIT_CBF_DC_444[usize::from(COMP_CB_444)])
            | (1 << BIT_CBF_DC_444[usize::from(COMP_CR_444)]);
        *mb_nzc
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("mb_nzc"))? = [NNZ_I_PCM; NNZ_POR_MB];
        for rejilla in nzc_planos.iter_mut() {
            if let Some(celda) = rejilla.get_mut(addr) {
                *celda = [NNZ_I_PCM; NNZ_POR_MB];
            }
        }
        *last_delta_qp = 0;
        Ok(cab.fin_de_corte())
    }

    /// `I_16x16` (`mb_type` 1..=24): modo de predicción y `coded_block_pattern` salen de `mb_type`;
    /// `cci` es el `ctxIdxInc` de `intra_chroma_pred_mode`. Devuelve `end_of_slice_flag`.
    ///
    /// # Errors
    /// Los de la decodificación del macrobloque.
    #[allow(clippy::unnecessary_lazy_evaluations)]
    // Invariante de rendimiento (filtrado.rs:683): evaluación perezosa para evitar
    // construir en la pila arrays de 1024 y 512 bytes en cada macrobloque.
    pub(super) fn intra_16x16(
        &mut self,
        corte: &mut CorteCabac<'_, M>,
        pos: PosicionMb,
        mb_type: u32,
        cci: usize,
    ) -> Result<bool, MbError> {
        let CorteCabac {
            cab,
            last_delta_qp,
            rejillas,
            ..
        } = corte;
        let RejillasCorte {
            cat,
            mb_cbp,
            cmode,
            mb_nzc,
            cbf_dc,
            nzc_planos,
            ..
        } = rejillas;
        // Las rejillas por macrobloque van por casilla (en MBAFF no es la dirección).
        let PosicionMb {
            casilla: addr,
            mbx,
            mby,
            left,
            top,
            ..
        } = pos;

        // ---- I_16x16 (mb_type 1..=24): pred mode & cbp DERIVED from mb_type;
        // luma DC always coded. Syntax order: intra_chroma_pred_mode, mb_qp_delta,
        // luma DC (Hadamard), luma AC (if cbp_luma), chroma DC/AC. Mirrors the CAVLC
        // decode_i16, driven by the CABAC residual. ----
        let mt = mb_type - 1;
        let pred_mode = I16Mode::from_id(mt % 4);
        let cbp_chroma = (mt % 12) / 4;
        let cbp_luma_15 = mt / 12 == 1;
        if cbp_chroma != 0 && !self.hay_croma() {
            // cláusula 7.4.5: con ChromaArrayType 0, CodedBlockPatternChroma ha de ser 0.
            return Err(MbError::Unsupported(
                "I_16x16 with chroma coefficients in 4:0:0",
            ));
        }
        let chroma_mode = self.modo_croma_cabac(cab, cci);
        *cmode.get_mut(addr).ok_or(MbError::Inconsistent("cmode"))? = chroma_mode as i32;
        *cat.get_mut(addr).ok_or(MbError::Inconsistent("cat"))? = CATEGORIA_I_16X16;
        *mb_cbp
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("mb_cbp"))? =
            ((cbp_chroma as u8) << 4) | if cbp_luma_15 { 15 } else { 0 };
        let mut nzc = self.cache_nzc(mb_nzc, top, left)?;

        let ndc = (
            valor_vecino(cbf_dc, top, "cbf_dc")?,
            valor_vecino(cbf_dc, left, "cbf_dc")?,
        );
        let qpd = parse_mb_qp_delta_cabac(cab, last_delta_qp);
        self.step_qp(qpd)?;
        let qp = self.qp_residuo_luma(self.cur_qp);
        let mut cbfdc = 0u16;
        let nd = resolve_ndc(ndc, true);

        // Luma DC y AC (en 4:4:4, los de Y, Cb y Cr): la pasada reconstruye los de su plano.
        let ResiduoI16Pasada {
            plano: residuo,
            totales_y,
        } = self.residuo_i16_cabac(
            cab,
            nzc_planos,
            pos,
            (&mut nzc, &mut cbfdc),
            nd,
            cbp_luma_15,
        )?;
        // FUSED scan-order DC: un-scan + Hadamard + scale in one kernel (was 32 moves + 253 instrs).
        let recon_dc = self.dc_luma_i16(&residuo.dc_scan, qp);
        let q_blocks = residuo.ac;
        let coded16 = residuo
            .totales
            .iter()
            .enumerate()
            .fold(0u16, |m, (i, &n)| m | (u16::from(n != 0) << i));
        self.guardar_nnz_mb(mbx, mby, &totales_y);
        let (data, mut e, ctx) = cab.view();

        let mut cdc = [[0i32; BLOQUES_CROMA_MAX]; 2];
        let mut cac: Option<AcCroma> = None;
        let mut nnzs = [0u8; NNZ_POR_MB];
        let cac_m = (cbp_chroma == 2).then(|| cac.insert([[[0i32; 16]; BLOQUES_CROMA_MAX]; 2]));
        residuo_croma_eng(
            &mut e,
            data,
            ctx,
            (&mut nzc, &mut cbfdc),
            (true, nd),
            cbp_chroma,
            self.bloques_croma(),
            &mut cdc,
            cac_m,
            &mut nnzs,
        );

        cab.commit(e);
        // Luma recon: 16×16 intra prediction, then per-4×4 (dequant AC + injected DC).
        let (top_ok, left_ok) = self.intra_mb_disponibles(mbx, mby)?;
        self.recon_i16_luma(
            mbx,
            mby,
            pred_mode,
            top_ok,
            left_ok,
            q_blocks.as_ref(),
            coded16,
            &recon_dc,
            qp,
        )?;
        self.recon_chroma_cabac(
            mbx,
            mby,
            chroma_mode,
            &cdc,
            cac.as_ref(),
            &nnzs,
            cbp_chroma,
            top_ok,
            left_ok,
        )?;

        *self
            .mb_qp
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("mb_qp"))? = self.cur_qp;
        *cbf_dc
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("cbf_dc"))? = cbfdc;
        let mut mn = [0u8; NNZ_POR_MB];
        mn[..4].copy_from_slice(&nzc[9..13]);
        mn[4..8].copy_from_slice(&nzc[17..21]);
        mn[8..12].copy_from_slice(&nzc[25..29]);
        mn[12..16].copy_from_slice(&nzc[33..37]);
        for c in 0..2 {
            for blk in 0..self.bloques_croma() {
                let i = indice_nnz_croma(c, blk);
                mn[i] = nzc[NZC_CACHE[i]];
            }
        }
        for v in mn.iter_mut() {
            if *v == NZC_NO_DISPONIBLE {
                *v = 0;
            }
        }
        *mb_nzc
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("mb_nzc"))? = mn;

        Ok(cab.fin_de_corte())
    }

    /// `I_4x4` o `I_8x8` (`mb_type` 0): `transform_size_8x8_flag`, modos de predicción por bloque,
    /// croma, `coded_block_pattern` y residuo; `cci` es el `ctxIdxInc` de `intra_chroma_pred_mode`.
    /// Devuelve `end_of_slice_flag`.
    ///
    /// # Errors
    /// Los de la decodificación del macrobloque.
    pub(super) fn intra_nxn(
        &mut self,
        corte: &mut CorteCabac<'_, M>,
        pos: PosicionMb,
        cci: usize,
        si: Option<u8>,
    ) -> Result<bool, MbError> {
        let CorteCabac {
            cab,
            last_delta_qp,
            rejillas,
            ..
        } = corte;
        let RejillasCorte {
            cat,
            mb_cbp,
            cmode,
            mb_nzc,
            cbf_dc,
            nzc_planos,
            ..
        } = rejillas;
        // Las rejillas por macrobloque van por casilla (en MBAFF no es la dirección).
        let PosicionMb {
            casilla: addr,
            mbx,
            mby,
            left,
            top,
            ..
        } = pos;

        *cat.get_mut(addr).ok_or(MbError::Inconsistent("cat"))? = CATEGORIA_I_NXN;
        let w4 = self.mb_w * 4;
        // H-49: transform_size_8x8_flag. For I_NxN it precedes the intra pred
        // modes (spec clause 7.3.5); ctxIdx = 399 + condTermFlagA + condTermFlagB,
        // each 1 when that neighbour MB carries the flag. Omitting this read is
        // what desynced every High-profile stream.
        let t8 = self.transform_8x8_mode && {
            let a = cond_term_flag(&self.mb_t8x8, left, |f| f, "mb_t8x8")?;
            let b = cond_term_flag(&self.mb_t8x8, top, |f| f, "mb_t8x8")?;
            cab.decode_decision(CTX_TRANSFORM_8X8 + a + b) != 0
        };
        *self
            .mb_t8x8
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("mb_t8x8"))? = t8;
        self.any_t8 |= t8;
        // Hoisted ABOVE the mode loop (it was computed after it) so the
        // per-block mode prediction can use it - see `predict_i4_mode_fast`.
        let (top_ok, left_ok) = self.intra_mb_disponibles(mbx, mby)?;
        // Brick 2.4 + recon: derive & store each intra mode (prev-flag → the
        // neighbour-predicted mode, else rem), exactly as the CAVLC path.
        let (modes, modes8) = self.leer_modos_nxn(cab, (mbx, mby), t8, (top_ok, left_ok))?;
        let chroma_mode = self.modo_croma_cabac(cab, cci);
        *cmode.get_mut(addr).ok_or(MbError::Inconsistent("cmode"))? = chroma_mode as i32;
        let cbp = parse_cbp_cabac_formato(
            cab,
            valor_vecino(mb_cbp, top, "mb_cbp")?,
            self.cbp_izquierdo(mb_cbp, left)?,
            self.hay_croma(),
        );
        *mb_cbp
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("mb_cbp"))? = cbp as u8;
        let (cbp_luma, cbp_chroma) = (cbp & 15, cbp >> 4);

        // Build the padded nzc cache from neighbours (openh264 WelsFillCacheNonZeroCount).
        let mut nzc = self.cache_nzc(mb_nzc, top, left)?;

        // Bricks 2.6 + 2.7: mb_qp_delta + residual (I_4x4 luma 4×4 + chroma DC/AC),
        // storing scan-order coefficients for recon.
        let mut cbfdc = 0u16;
        // Both materialised only when the parse writes them: an I_8x8
        // macroblock never touches luma_scan (it carries luma8), and
        // cbp_chroma < 2 never touches cac.
        // Scratch planes (see `scratch_luma`): zeroed per coded block by the parse.
        let mut luma_scan = self
            .scratch_luma
            .take()
            .unwrap_or_else(|| Box::new([[0i32; 16]; 16]));
        let mut luma8 = self
            .scratch_luma8
            .take()
            .unwrap_or_else(|| Box::new([[0i32; 64]; 4]));
        let mut cdc = [[0i32; BLOQUES_CROMA_MAX]; 2];
        let mut cac = self
            .scratch_cac
            .take()
            .unwrap_or_else(|| Box::new([[[0i32; 16]; BLOQUES_CROMA_MAX]; 2]));
        let mut nnzs = [0u8; NNZ_POR_MB]; // parse-side per-block coeff counts
                                          // Los de Y, para `mb_nzc` y `nnz_y`: en 4:4:4 `nnzs` son los del plano de la pasada.
        let mut nnz_y_z = [0u8; NNZ_POR_MB];
        if cbp == 0 {
            *last_delta_qp = 0;
        }
        if cbp != 0 {
            let ndc = (
                valor_vecino(cbf_dc, top, "cbf_dc")?,
                valor_vecino(cbf_dc, left, "cbf_dc")?,
            );
            let qpd = parse_mb_qp_delta_cabac(cab, last_delta_qp);
            self.step_qp(qpd)?;
            nnz_y_z = self.residuo_mb_cabac::<true>(
                cab,
                (nzc_planos, cat),
                pos,
                (&mut nzc, &mut cbfdc),
                ndc,
                (cbp_luma, cbp_chroma, t8),
                ResidualOut {
                    luma: &mut luma_scan,
                    luma8: &mut luma8,
                    cdc: &mut cdc,
                    cac: &mut cac,
                    nnzs: &mut nnzs,
                },
            )?;
            if t8 {
                // Per-cell nnz for the deblock/neighbour readers: the 8x8 total
                // (0 for an uncoded 8x8) in each of its four 4x4 cells (de Y en 4:4:4).
                for id8 in 0..4usize {
                    let n = nnz_y_z[id8 * 4];
                    let (b8x, b8y) = (id8 % 2, id8 / 2);
                    for sy in 0..2 {
                        for sx in 0..2 {
                            *self
                                .nnz_y
                                .get_mut((mby * 4 + b8y * 2 + sy) * w4 + (mbx * 4 + b8x * 2 + sx))
                                .ok_or(MbError::Inconsistent("nnz_y"))? = n;
                        }
                    }
                }
            }
        }
        *self
            .mb_qp
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("mb_qp"))? = self.cur_qp;
        *cbf_dc
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("cbf_dc"))? = cbfdc;
        // Extract the MB's nzc (raster luma + chroma) for future neighbours.
        let mn = nnz_raster_from_z(&nnz_y_z);
        *mb_nzc
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("mb_nzc"))? = mn;

        // Un SI se reconstruye por cláusula 8.6.2 con QS (sin 8×8: cláusula 8.6 rechaza transform_8x8_mode).
        if let Some(qs) = si {
            // Los bloques sin coeficientes pueden traer restos: solo se limpian los codificados.
            let luma: [[i32; 16]; 16] =
                core::array::from_fn(|b| if nnzs[b] != 0 { luma_scan[b] } else { [0; 16] });
            let ac: AcCroma = core::array::from_fn(|c| {
                core::array::from_fn(|b| {
                    let nnz = nnzs.get(indice_nnz_croma(c, b)).copied().unwrap_or(0);
                    if cbp_chroma == 2 && nnz != 0 {
                        cac[c][b]
                    } else {
                        [0; 16]
                    }
                })
            });
            let niveles = NivelesSi {
                luma: &luma,
                croma_dc: &cdc,
                croma_ac: &ac,
            };
            self.reconstruir_si(
                (mbx, mby),
                &modes,
                chroma_mode,
                niveles,
                (top_ok, left_ok),
                qs,
            )?;
            self.scratch_luma = Some(luma_scan);
            self.scratch_luma8 = Some(luma8);
            self.scratch_cac = Some(cac);
            return Ok(cab.fin_de_corte());
        }
        // ---- Brick 4.3a: recon (I_4x4 luma + chroma) via the CAVLC-proven primitives.
        if t8 {
            self.reconstruir_luma_i8((mbx, mby), modes8, cbp_luma, &luma8, (top_ok, left_ok))?;
        } else {
            // The `t8` guard was INSIDE the loop (breaking on the first
            // iteration) and the `luma_scan` Option was re-resolved on EVERY one
            // of the sixteen blocks. Both are macroblock-invariant.
            self.reconstruir_luma_i4(
                (mbx, mby),
                &modes,
                &luma_scan,
                &nnzs,
                &mn,
                (top_ok, left_ok),
            )?;
        }
        self.recon_chroma_cabac(
            mbx,
            mby,
            chroma_mode,
            &cdc,
            (cbp_chroma == 2).then_some(&*cac),
            &nnzs,
            cbp_chroma,
            top_ok,
            left_ok,
        )?;
        self.scratch_luma = Some(luma_scan);
        self.scratch_luma8 = Some(luma8);
        self.scratch_cac = Some(cac);

        // Brick 2.1: end_of_slice_flag.
        Ok(cab.fin_de_corte())
    }

    /// Modos de predicción de luma de un `I_4x4` (16) o un `I_8x8` (4, repetidos en sus cuatro
    /// celdas 4x4): cada uno es el predicho por los vecinos o el que dé `rem_intra_pred_mode`
    /// (cláusulas 7.3.5.1, 8.3.1.1, 8.3.2.1). Los guarda en `modes_y` y devuelve los 16 en orden de
    /// trama y, con `t8`, los 4 de 8x8. `disponibles` dice si hay vecino de arriba y de la
    /// izquierda para la predicción.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si una celda cae fuera de `modes_y`.
    fn leer_modos_nxn(
        &mut self,
        cab: &mut Cabac<'_>,
        (mbx, mby): (usize, usize),
        t8: bool,
        (top_ok, left_ok): (bool, bool),
    ) -> Result<([u8; 16], [u8; 4]), MbError> {
        let w4 = self.mb_w * 4;
        let mut modes = [2u8; 16]; // raster [lby*4+lbx]
        let mut modes8 = [2u8; 4]; // one per 8×8 when t8
                                   // ONE engine view for all 16 (or 4) pred-mode reads of the macroblock.
        let (data, mut e, ctx) = cab.view();
        if t8 {
            // One mode per 8×8, broadcast to its four 4×4 cells so neighbour
            // mode prediction keeps working unchanged.
            for (b8, modo8) in modes8.iter_mut().enumerate() {
                let (b8x, b8y) = (b8 % 2, b8 / 2);
                let (bx, by) = (mbx * 4 + b8x * 2, mby * 4 + b8y * 2);
                let predicted = if self.mbaff().is_some() {
                    self.modo_predicho_mbaff(bx, by, true)?
                } else {
                    self.predict_i4_mode_fast(bx, by, b8x * 2, b8y * 2, top_ok, left_ok)?
                };
                let rr = intra4x4_pred_mode_eng(&mut e, data, ctx);
                let actual = if rr < 0 {
                    predicted
                } else {
                    modo_intra_desde_rem(predicted, rr as u8)
                };
                *modo8 = actual;
                for dy in 0..2 {
                    for dx in 0..2 {
                        *self
                            .modes_y
                            .get_mut((by + dy) * w4 + (bx + dx))
                            .ok_or(MbError::Inconsistent("modes_y"))? = actual;
                        modes[(b8y * 2 + dy) * 4 + (b8x * 2 + dx)] = actual;
                    }
                }
            }
        } else {
            for &(lbx, lby) in &LUMA_4X4_SCAN_XY {
                let (bx, by) = (mbx * 4 + lbx, mby * 4 + lby);
                let predicted = self.predict_i4_mode_fast(bx, by, lbx, lby, top_ok, left_ok)?;
                let rr = intra4x4_pred_mode_eng(&mut e, data, ctx);
                let actual = if rr < 0 {
                    predicted
                } else {
                    modo_intra_desde_rem(predicted, rr as u8)
                };
                *self
                    .modes_y
                    .get_mut(by * w4 + bx)
                    .ok_or(MbError::Inconsistent("modes_y"))? = actual;
                modes[(lby & 3) * 4 + (lbx & 3)] = actual;
            }
        }
        cab.commit(e);
        Ok((modes, modes8))
    }

    /// Reconstrucción de la luma de un `I_8x8`: predicción de cada bloque 8x8 con su modo y, si
    /// `cbp_luma` lo marca como codificado, su residuo de `luma8` (cláusulas 8.3.2, 8.5.13); marca las
    /// celdas como codificadas en `coded_y`. Usa el QP del macrobloque (`cur_qp`).
    ///
    /// # Errors
    /// Los de la reconstrucción de cada bloque.
    fn reconstruir_luma_i8(
        &mut self,
        (mbx, mby): (usize, usize),
        modes8: [u8; 4],
        cbp_luma: u32,
        luma8: &[[i32; 64]; 4],
        (top_ok, left_ok): (bool, bool),
    ) -> Result<(), MbError> {
        let w4 = self.mb_w * 4;
        let qp = self.qp_residuo_luma(self.cur_qp);
        // I_8x8 recon, reusing the CAVLC-proven primitives verbatim
        // (un_scan_8x8 / inv_quant8 / gather_i8 / intra8x8_pred /
        // add_residual_8x8). Only the ENTROPY half differed.
        for b8 in 0..4usize {
            let (b8x, b8y) = (b8 % 2, b8 / 2);
            let (bx, by) = (mbx * 4 + b8x * 2, mby * 4 + b8y * 2);
            let coded = cbp_luma & (1 << b8) != 0;
            let avail_top = b8y > 0 || top_ok;
            let avail_left = b8x > 0 || left_ok;
            self.recon_i8_block(
                bx,
                by,
                modes8[b8],
                avail_top,
                avail_left,
                coded.then_some(&luma8[b8]),
                qp,
            )?;
            for sy in 0..2 {
                // Row fill: the 2x2 cell block is two contiguous PAIRS.
                self.coded_y[(by + sy) * w4 + bx..][..2].fill(true);
            }
        }
        Ok(())
    }

    /// Reconstrucción de la luma de un `I_4x4`: los 16 bloques en orden de decodificación,
    /// predicción con su modo más residuo de `scans` (cláusulas 8.3.1, 8.5.12); vuelca `mn` (los
    /// coeficientes por celda en orden de trama) a `nnz_y` y marca las celdas en `coded_y`. Usa
    /// el QP del macrobloque (`cur_qp`).
    ///
    /// # Errors
    /// Los de la reconstrucción de cada bloque.
    fn reconstruir_luma_i4(
        &mut self,
        (mbx, mby): (usize, usize),
        modes: &[u8; 16],
        scans: &[[i32; 16]; 16],
        nnzs: &[u8; NNZ_POR_MB],
        mn: &[u8; NNZ_POR_MB],
        (top_ok, left_ok): (bool, bool),
    ) -> Result<(), MbError> {
        let w4 = self.mb_w * 4;
        let qp = self.qp_residuo_luma(self.cur_qp);
        // Residual ladders decided up front (`i4_prepare`), then the serial
        // predict+add walk with the SIMD IDCT+add kernel per coded block.
        let lnnz: [u8; 16] = core::array::from_fn(|i| nnzs[i]);
        let kinds = self.i4_prepare(scans, &lnnz, qp);
        let dq0 = self.dq_const(qp, 0);
        for (blk, &(lbx, lby)) in LUMA_4X4_SCAN_XY.iter().enumerate() {
            let (bx, by) = (mbx * 4 + lbx, mby * 4 + lby);
            let at = lby > 0 || top_ok;
            let al = lbx > 0 || left_ok;
            self.recon_i4_block_res(
                bx,
                by,
                modes[(lby & 3) * 4 + (lbx & 3)],
                at,
                al,
                kinds[blk & 15],
                scans,
                &dq0,
            )?;
        }
        // Per-MB ROW COPIES for nnz_y (from the raster `mn` already built) and
        // coded_y (routing round): sixteen + sixteen checked scattered stores
        // per macroblock -> four + four row operations. Nothing inside this
        // macroblock reads either grid for its own blocks (interior top-right
        // availability is the z-order constant now).
        for ry in 0..4usize {
            let a = (mby * 4 + ry) * w4 + mbx * 4;
            self.nnz_y[a..a + 4].copy_from_slice(&mn[ry * 4..ry * 4 + 4]);
            self.coded_y[a..a + 4].fill(true);
        }
        Ok(())
    }
}
