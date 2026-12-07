//! Reconstrucción de macrobloques intra luma y croma (cláusula 8.3 y cláusula 8.5).

use crate::constantes::{
    indice_nnz_croma, AcCroma, DcCroma, ALTO_CROMA_MB_422, ANCHO_CROMA_MB, BLOQUES_CROMA_MAX,
    MB_CROMA_MUESTRAS_MAX, NNZ_POR_MB,
};
use crust_h264_common::predict::{
    add_residual_8x8, croma_pred_en, intra4x4_pred, intra8x8_pred, luma16x16_pred,
    reconstruct_4x4_dc_into, reconstruct_4x4_scan_into, I16Mode,
};
use crust_h264_common::transform::DequantQp;

use super::I4Res;
use crate::bypass::{
    aplicar_dpcm, dpcm_de_modo_croma, dpcm_de_modo_luma, residuo_4x4, residuo_4x4_con_dc,
    sumar_residuo, Dpcm,
};
use crate::constantes::desescanear_8x8 as un_scan_8x8;
use crate::constantes::{MB_DIM, MB_LUMA_MUESTRAS};
use crate::edc::{ZERO_CAC, ZERO_LUMA_SCAN};
use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::mbaff_intra::FILAS_BLOQUES_CROMA_MAX;

impl<M: crate::muestra_dec::MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Reconstruye un subbloque luma intra 4×4 aplicando la predicción y el residuo pre-procesado.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si las tablas de vecinos no cubren el bloque (ver `gather_i4`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn recon_i4_block_res(
        &mut self,
        bx: usize,
        by: usize,
        mode: u8,
        at: bool,
        al: bool,
        kind: I4Res,
        scans: &[[i32; 16]; 16],
        dq: &DequantQp,
    ) -> Result<(), MbError> {
        let (px, py) = (bx * 4, by * 4);
        let pred = self.prediccion_i4(bx, by, mode, (at, al))?;
        let (r_off, cw) = self.destino_y(px, py);
        match kind {
            I4Res::Zero => {
                let win = &mut self.rec_y[r_off..r_off + 3 * cw + 4];
                for r in 0..4 {
                    win[r * cw..r * cw + 4].copy_from_slice(&pred[r * 4..r * 4 + 4]);
                }
            }
            I4Res::Flat(v) => {
                reconstruct_4x4_dc_into(v, &pred, 0, 4, &mut self.rec_y, r_off, cw, self.bits.luma)
            }
            I4Res::Idx(i) if self.bypass_activo() => {
                let mut r = residuo_4x4(&scans[i as usize & 15]);
                if let Some(dir) = dpcm_de_modo_luma(mode) {
                    aplicar_dpcm(&mut r, 4, 4, dir);
                }
                let bits = self.bits.luma;
                sumar_residuo(
                    (&pred, 0, 4),
                    (&r, 4, 4),
                    (&mut self.rec_y, r_off, cw),
                    bits,
                );
            }
            I4Res::Idx(i) => reconstruct_4x4_scan_into::<_, false>(
                &scans[i as usize & 15],
                dq,
                0,
                &pred,
                0,
                4,
                &mut self.rec_y,
                r_off,
                cw,
                self.bits.luma,
            ),
        }
        Ok(())
    }

    /// Predicción Intra_4x4 (cláusula 8.3.1.2) del bloque 4×4 `(bx, by)` de la rejilla con `mode`. `at` y
    /// `al`: si las muestras de arriba y de la izquierda están disponibles (en MBAFF se recalculan).
    ///
    /// # Errors
    /// Los de [`Self::gather_i4`] y [`Self::gather_i4_mbaff`].
    #[inline]
    pub(crate) fn prediccion_i4(
        &self,
        bx: usize,
        by: usize,
        mode: u8,
        (at, al): (bool, bool),
    ) -> Result<[M; 16], MbError> {
        let (t, l, corner, at, al) = if self.mbaff().is_some() {
            self.gather_i4_mbaff(bx, by)?
        } else {
            let (t, l, corner) = self.gather_i4(bx * 4, by * 4, at, al, bx, by)?;
            (t, l, corner, at, al)
        };
        Ok(intra4x4_pred(mode, at, al, &t, &l, corner, self.bits.luma))
    }

    /// Reconstruye un bloque luma intra 8×8 (High profile).
    ///
    /// # Errors
    /// `MbError::Inconsistent` si las tablas de vecinos no cubren el bloque (ver `gather_i8`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn recon_i8_block(
        &mut self,
        bx: usize,
        by: usize,
        mode: u8,
        avail_top: bool,
        avail_left: bool,
        coeffs: Option<&[i32; 64]>,
        qp: u8,
    ) -> Result<(), MbError> {
        let (px, py) = (bx * 4, by * 4);
        let (t, l, corner, avail_corner, avail_top, avail_left) = if self.mbaff().is_some() {
            self.gather_i8_mbaff(bx, by)?
        } else {
            let (t, l, corner, esquina) = self.gather_i8(px, py, avail_top, avail_left, bx, by)?;
            (t, l, corner, esquina, avail_top, avail_left)
        };
        let pred = intra8x8_pred(
            mode,
            avail_top,
            avail_left,
            avail_corner,
            &t,
            &l,
            corner,
            self.bits.luma,
        );
        match coeffs {
            None => {
                let (base, cw) = self.destino_y(px, py);
                let win = &mut self.rec_y[base..base + 7 * cw + 8];
                for dy in 0..8 {
                    win[dy * cw..dy * cw + 8].copy_from_slice(&pred[dy * 8..dy * 8 + 8]);
                }
            }
            Some(scan8) if self.bypass_activo() => {
                let mut r = un_scan_8x8(scan8);
                if let Some(dir) = dpcm_de_modo_luma(mode) {
                    aplicar_dpcm(&mut r, 8, 8, dir);
                }
                let ((base, cw), bits) = (self.destino_y(px, py), self.bits.luma);
                sumar_residuo((&pred, 0, 8), (&r, 8, 8), (&mut self.rec_y, base, cw), bits);
            }
            Some(scan8) => {
                let raster = un_scan_8x8(scan8);
                let res8 = self.inv_quant8(&raster, qp, 0);
                let predb: [i32; 64] = core::array::from_fn(|i| pred[i].a_i32());
                let recon = add_residual_8x8(&res8, &predb, self.bits.luma);
                let (base, cw) = self.destino_y(px, py);
                let win = &mut self.rec_y[base..base + 7 * cw + 8];
                for dy in 0..8 {
                    win[dy * cw..dy * cw + 8].copy_from_slice(&recon[dy * 8..dy * 8 + 8]);
                }
            }
        }
        Ok(())
    }

    /// Reconstruye un macrobloque luma `I_16x16` completo (predicción + 16 bloques AC + DC Hadamard).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn recon_i16_luma(
        &mut self,
        mbx: usize,
        mby: usize,
        pred_mode: I16Mode,
        top_ok: bool,
        left_ok: bool,
        q_blocks: Option<&[[i32; 16]; 16]>,
        coded: u16,
        recon_dc: &[i32; 16],
        qp: u8,
    ) -> Result<(), MbError> {
        let q_blocks = q_blocks.unwrap_or(&ZERO_LUMA_SCAN);
        let w4 = self.mb_w * 4;
        let (lx, ly) = (mbx * 16, mby * 16);
        let mut t16 = [M::default(); 16];
        let mut l16 = [M::default(); 16];
        let corner = if self.mbaff().is_some() {
            self.vecinos_i16_mbaff((top_ok, left_ok), &mut t16, &mut l16)?
        } else {
            self.vecinos_i16_trama((lx, ly), (top_ok, left_ok), &mut t16, &mut l16)?
        };
        let pred_l = luma16x16_pred(
            pred_mode,
            top_ok,
            left_ok,
            &t16,
            &l16,
            corner,
            self.bits.luma,
        );
        if self.bypass_activo() {
            self.recon_i16_sin_perdidas((lx, ly), &pred_l, pred_mode, q_blocks, coded, recon_dc);
        } else {
            self.recon_i16_con_transformada((lx, ly), &pred_l, q_blocks, coded, recon_dc, qp);
        }
        for by in 0..4 {
            let r = (mby * 4 + by) * w4 + mbx * 4;
            self.modes_y[r..r + 4].fill(2);
            self.coded_y[r..r + 4].fill(true);
        }
        Ok(())
    }

    /// Vecinos de la predicción 16×16 en trama: fila de encima, columna izquierda y esquina.
    fn vecinos_i16_trama(
        &self,
        (lx, ly): (usize, usize),
        (top_ok, left_ok): (bool, bool),
        t16: &mut [M; 16],
        l16: &mut [M; 16],
    ) -> Result<M, MbError> {
        if top_ok {
            t16.copy_from_slice(self.top_y_row(ly, lx, 16));
        }
        if left_ok {
            let (cw, base) = (self.cw, ly * self.cw + lx - 1);
            for (s, &v) in l16.iter_mut().zip(self.rec_y[base..].iter().step_by(cw)) {
                *s = v;
            }
        }
        if top_ok && left_ok {
            self.top_y_px(ly, lx - 1)
        } else {
            Ok(M::default())
        }
    }

    /// Vecinos de la predicción 16×16 en un cuadro MBAFF (tabla 6-4). La esquina solo se lee
    /// si D sirve; sin ella no hay modo plano válido y su valor no se usa.
    fn vecinos_i16_mbaff(
        &self,
        (top_ok, left_ok): (bool, bool),
        t16: &mut [M; 16],
        l16: &mut [M; 16],
    ) -> Result<M, MbError> {
        if top_ok {
            self.fila_luma_mbaff(0, -1, t16)?;
        }
        if left_ok {
            self.columna_luma_mbaff(-1, 0, l16)?;
        }
        if top_ok && left_ok && self.intra_muestra_ok(-1, -1)? {
            self.muestra_luma_mbaff(-1, -1)
        } else {
            Ok(M::default())
        }
    }

    /// Residuo de `Intra_16x16` sin pérdidas (cláusula 8.5.10 y cláusula 8.5.15): `rMb` con los niveles tal cual
    /// (`dc` es ya `dcY = c`), DPCM con los modos vertical y horizontal, y `Clip1Y(predL + rMb)`
    /// (ec. 8-302).
    fn recon_i16_sin_perdidas(
        &mut self,
        (lx, ly): (usize, usize),
        pred_l: &[M],
        pred_mode: I16Mode,
        q_blocks: &[[i32; 16]; 16],
        coded: u16,
        dc: &[i32; 16],
    ) {
        let mut r_mb = [0i32; MB_LUMA_MUESTRAS];
        for by in 0..4 {
            for bx in 0..4 {
                let k = by * 4 + bx;
                let ac = (coded & (1u16 << k) != 0).then_some(&q_blocks[k]);
                let r = residuo_4x4_con_dc(ac, dc[k]);
                for i in 0..4 {
                    let d = (by * 4 + i) * MB_DIM + bx * 4;
                    r_mb[d..d + 4].copy_from_slice(&r[i * 4..i * 4 + 4]);
                }
            }
        }
        if let Some(dir) = dpcm_de_modo_luma(pred_mode as u8) {
            aplicar_dpcm(&mut r_mb, MB_DIM, MB_DIM, dir);
        }
        let ((base, cw), bits) = (self.destino_y(lx, ly), self.bits.luma);
        sumar_residuo(
            (pred_l, 0, MB_DIM),
            (&r_mb, MB_DIM, MB_DIM),
            (&mut self.rec_y, base, cw),
            bits,
        );
    }

    /// Residuo de `Intra_16x16` con transformada: 16 bloques 4×4 con su DC ya escalado.
    fn recon_i16_con_transformada(
        &mut self,
        (lx, ly): (usize, usize),
        pred_l: &[M],
        q_blocks: &[[i32; 16]; 16],
        coded: u16,
        recon_dc: &[i32; 16],
        qp: u8,
    ) {
        let dq0 = self.dq_const(qp, 0);
        for by in 0..4 {
            for bx in 0..4 {
                let p_off = (by * 4) * 16 + bx * 4;
                let (r_off, cw) = self.destino_y(lx + bx * 4, ly + by * 4);
                if coded & (1u16 << ((by & 3) * 4 + (bx & 3))) == 0 {
                    reconstruct_4x4_dc_into(
                        (recon_dc[by * 4 + bx] + 32) >> 6,
                        pred_l,
                        p_off,
                        16,
                        &mut self.rec_y,
                        r_off,
                        cw,
                        self.bits.luma,
                    );
                } else {
                    reconstruct_4x4_scan_into::<_, true>(
                        &q_blocks[(by & 3) * 4 + (bx & 3)],
                        &dq0,
                        recon_dc[by * 4 + bx],
                        pred_l,
                        p_off,
                        16,
                        &mut self.rec_y,
                        r_off,
                        cw,
                        self.bits.luma,
                    );
                }
            }
        }
    }

    /// Reconstruye la croma de un macrobloque intra en los dos planos (Cb y Cr): predicción
    /// (cláusula 8.3.4, 8×8 en 4:2:0 y 8×16 en 4:2:2) y los `bloques_croma` bloques 4×4 de cada uno, con
    /// su `dcC` y, si el bit `blk` de `coded[c]` está puesto, sus coeficientes AC.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn recon_chroma_blocks(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        chroma_mode: u8,
        avail_top: bool,
        avail_left: bool,
        qac: &AcCroma,
        coded: [u8; 2],
        dc: &DcCroma,
        qpc: [u8; 2],
    ) -> Result<(), MbError> {
        let mbhc = self.mbhc;
        let (cx, cy) = (mb_x * ANCHO_CROMA_MB, mb_y * mbhc);
        // `qpc` = [QPc de Cb, QPc de Cr] (cláusula 8.5.8).
        let dqc = [self.dq_const(qpc[0], 1), self.dq_const(qpc[1], 2)];
        let filas_mixtas = self.filas_izquierda_croma()?;
        for c in 0..2 {
            let pred = self.prediccion_croma_intra(
                c,
                (cx, cy),
                chroma_mode,
                (avail_top, avail_left),
                filas_mixtas,
            )?;
            let bits = self.bits.croma;
            if self.bypass_activo() {
                let ac = (&qac[c & 1], coded[c & 1]);
                let dir = dpcm_de_modo_croma(chroma_mode);
                self.croma_sin_perdidas(c, (cx, cy), &pred, ac, &dc[c & 1], dir);
                continue;
            }
            for blk in 0..self.bloques_croma() {
                let (bx, by) = (blk % 2, blk / 2);
                let p_off = (by * 4) * ANCHO_CROMA_MB + bx * 4;
                let (r_off, ccw) = self.destino_c(cx + bx * 4, cy + by * 4);
                let plane = if c == 0 {
                    &mut self.rec_u
                } else {
                    &mut self.rec_v
                };
                let dc_blk = dc[c & 1][blk & (BLOQUES_CROMA_MAX - 1)];
                if coded[c & 1] & (1u8 << blk) == 0 {
                    reconstruct_4x4_dc_into(
                        (dc_blk + 32) >> 6,
                        &pred,
                        p_off,
                        ANCHO_CROMA_MB,
                        plane,
                        r_off,
                        ccw,
                        bits,
                    );
                } else {
                    reconstruct_4x4_scan_into::<_, true>(
                        &qac[c & 1][blk & (BLOQUES_CROMA_MAX - 1)],
                        &dqc[c & 1],
                        dc_blk,
                        &pred,
                        p_off,
                        ANCHO_CROMA_MB,
                        plane,
                        r_off,
                        ccw,
                        bits,
                    );
                }
            }
        }
        Ok(())
    }

    /// Predicción intra de croma (cláusula 8.3.4) del plano `c` del macrobloque cuya esquina de croma es
    /// `(cx, cy)`, con la disponibilidad de arriba y de la izquierda y, en MBAFF con
    /// `constrained_intra_pred_flag`, la de cada fila de bloques de la izquierda.
    ///
    /// # Errors
    /// Los de la lectura de los vecinos.
    #[inline]
    pub(crate) fn prediccion_croma_intra(
        &self,
        c: usize,
        (cx, cy): (usize, usize),
        chroma_mode: u8,
        (avail_top, avail_left): (bool, bool),
        filas_mixtas: Option<[bool; FILAS_BLOQUES_CROMA_MAX]>,
    ) -> Result<[M; MB_CROMA_MUESTRAS_MAX], MbError> {
        let mbhc = self.mbhc;
        let mut ctop = [M::default(); ANCHO_CROMA_MB];
        let mut cleft = [M::default(); ALTO_CROMA_MB_422];
        let mut ccorner = M::default();
        {
            let rec_c = if c == 0 { &self.rec_u } else { &self.rec_v };
            if self.mbaff().is_some() {
                let izquierda = avail_left || filas_mixtas.is_some();
                ccorner = self.vecinos_croma_mbaff(
                    c,
                    (avail_top, izquierda),
                    &mut ctop,
                    &mut cleft[..mbhc],
                )?;
            } else if avail_top {
                ctop.copy_from_slice(self.top_c_row(c, cy, cx, ANCHO_CROMA_MB));
            }
            if avail_left && self.mbaff().is_none() {
                let cbase = cy * self.ccw + cx - 1;
                for (o, &v) in cleft[..mbhc]
                    .iter_mut()
                    .zip(rec_c[cbase..].iter().step_by(self.ccw))
                {
                    *o = v;
                }
            }
            if avail_top && avail_left && self.mbaff().is_none() {
                ccorner = self.top_c_px(c, cy, cx - 1)?;
            }
        }
        let bits = self.bits.croma;
        let mut pred = [M::default(); MB_CROMA_MUESTRAS_MAX];
        croma_pred_en(
            chroma_mode,
            avail_top,
            avail_left,
            &ctop,
            &cleft[..mbhc],
            ccorner,
            bits,
            &mut pred[..ANCHO_CROMA_MB * mbhc],
        );
        if let Some(filas) = filas_mixtas {
            // Solo la DC puede darse con la columna izquierda en parte disponible: cada fila
            // de bloques con su izquierda disponible toma la predicción que la usa.
            let mut con_izquierda = [M::default(); MB_CROMA_MUESTRAS_MAX];
            croma_pred_en(
                chroma_mode,
                avail_top,
                true,
                &ctop,
                &cleft[..mbhc],
                ccorner,
                bits,
                &mut con_izquierda[..ANCHO_CROMA_MB * mbhc],
            );
            let fila_bloques = 4 * ANCHO_CROMA_MB;
            for (k, &f) in filas.iter().enumerate().take(mbhc / 4) {
                if f {
                    let r = k * fila_bloques..(k + 1) * fila_bloques;
                    pred[r.clone()].copy_from_slice(&con_izquierda[r]);
                }
            }
        }
        Ok(pred)
    }

    /// Vecinos de la predicción de croma del plano `c` en un cuadro MBAFF (tabla 6-4 con
    /// `maxW = 8`, `maxH = MbHeightC`). Devuelve la esquina, leída solo si D sirve.
    fn vecinos_croma_mbaff(
        &self,
        c: usize,
        (arriba, izquierda): (bool, bool),
        ctop: &mut [M; ANCHO_CROMA_MB],
        cleft: &mut [M],
    ) -> Result<M, MbError> {
        if arriba {
            for (x, o) in (0..).zip(ctop.iter_mut()) {
                *o = self.muestra_croma_mbaff(c, x, -1)?;
            }
        }
        if izquierda {
            for (y, o) in (0..).zip(cleft.iter_mut()) {
                *o = self.muestra_croma_mbaff(c, -1, y)?;
            }
        }
        if arriba && izquierda && self.intra_muestra_ok(-1, -1)? {
            self.muestra_croma_mbaff(c, -1, -1)
        } else {
            Ok(M::default())
        }
    }

    /// Residuo de croma sin pérdidas de la componente `c` (0 Cb, 1 Cr) del macrobloque con su
    /// esquina en `(cx, cy)` (cláusula 8.5.11 y cláusula 8.5.15): `rMb` de `MbWidthC × MbHeightC` con los niveles
    /// tal cual (`dc` es ya `dcC = c`), DPCM en `dir` (solo intra) y `Clip1C(predC + rMb)`
    /// (ec. 8-308). `pred` va con paso `ANCHO_CROMA_MB`; el bloque `blk` lleva AC si su bit de
    /// `coded` está puesto.
    pub(crate) fn croma_sin_perdidas(
        &mut self,
        c: usize,
        (cx, cy): (usize, usize),
        pred: &[M],
        (ac, coded): (&[[i32; 16]; BLOQUES_CROMA_MAX], u8),
        dc: &[i32; BLOQUES_CROMA_MAX],
        dir: Option<Dpcm>,
    ) {
        let mbhc = self.mbhc;
        let mut r_mb = [0i32; MB_CROMA_MUESTRAS_MAX];
        for blk in 0..self.bloques_croma() {
            let (bx, by) = (blk % 2, blk / 2);
            let blk = blk & (BLOQUES_CROMA_MAX - 1);
            let con_ac = (coded & (1u8 << blk) != 0).then_some(&ac[blk]);
            let r = residuo_4x4_con_dc(con_ac, dc[blk]);
            for i in 0..4 {
                let d = (by * 4 + i) * ANCHO_CROMA_MB + bx * 4;
                r_mb[d..d + 4].copy_from_slice(&r[i * 4..i * 4 + 4]);
            }
        }
        if let Some(dir) = dir {
            aplicar_dpcm(&mut r_mb, ANCHO_CROMA_MB, mbhc, dir);
        }
        let ((base, ccw), bits) = (self.destino_c(cx, cy), self.bits.croma);
        let plano = if c == 0 {
            &mut self.rec_u
        } else {
            &mut self.rec_v
        };
        sumar_residuo(
            (pred, 0, ANCHO_CROMA_MB),
            (&r_mb, ANCHO_CROMA_MB, mbhc),
            (plano, base, ccw),
            bits,
        );
    }

    /// Adaptador CABAC para la reconstrucción de los bloques de croma.
    #[allow(clippy::too_many_arguments, clippy::trivially_copy_pass_by_ref)]
    pub(crate) fn recon_chroma_cabac(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        chroma_mode: u8,
        cdc: &DcCroma,
        cac: Option<&AcCroma>,
        cnnz: &[u8; NNZ_POR_MB],
        cbp_chroma: u32,
        avail_top: bool,
        avail_left: bool,
    ) -> Result<(), MbError> {
        let cac = cac.unwrap_or(&ZERO_CAC);
        // Cb y Cr con su propio QPc (cláusula 8.5.8: second_chroma_qp_index_offset para Cr).
        let qpc = self.chroma_qps_for(self.cur_qp);
        let mut c_recon_dc = [[0i32; BLOQUES_CROMA_MAX]; 2];
        if cbp_chroma != 0 {
            for c in 0..2 {
                c_recon_dc[c] = self.dequant_chroma_dc(&cdc[c], qpc[c], 1 + c);
            }
        }
        let w2 = self.mb_w * 2;
        let mut ccoded = [0u8; 2];
        if cbp_chroma == 2 {
            let filas = self.mbhc / 4;
            for c in 0..2 {
                for blk in 0..self.bloques_croma() {
                    let (bx, by) = (blk % 2, blk / 2);
                    let cnt = cnnz[indice_nnz_croma(c, blk) & (NNZ_POR_MB - 1)];
                    ccoded[c & 1] |= u8::from(cnt != 0) << blk;
                    if let Some(p) =
                        self.nnz_c[c & 1].get_mut((mb_y * filas + by) * w2 + (mb_x * 2 + bx))
                    {
                        *p = cnt;
                    }
                }
            }
        }
        self.recon_chroma_blocks(
            mb_x,
            mb_y,
            chroma_mode,
            avail_top,
            avail_left,
            cac,
            ccoded,
            &c_recon_dc,
            qpc,
        )?;
        Ok(())
    }
}
