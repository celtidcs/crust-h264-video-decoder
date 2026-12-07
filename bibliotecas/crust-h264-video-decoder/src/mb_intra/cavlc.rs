//! Decodificación de sintaxis intra en CAVLC (cláusula 7.3.5).

use crate::constantes::BLOQUES_CROMA_MAX;
use crust_h264_common::cavlc::{
    decode_residual_block_into, read_cbp_intra, read_cbp_intra_no_chroma,
};
use crust_h264_common::predict::{I16Mode, LUMA_4X4_SCAN_XY};
use crust_h264_common::BitReader;

use super::modo_intra_desde_rem;
use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::particiones::Categoria;

/// `TotalCoeff` que cuenta cada bloque 4×4 de un `I_PCM` para el `nC` de sus vecinos (cláusula 9.2.1).
const NNZ_I_PCM: u8 = 16;

/// Residuo de luma de un `I_16x16` en CAVLC: el DC en barrido, los AC de cada bloque en orden de
/// trama y la máscara (en trama) de los bloques con AC.
type ResiduoI16Cavlc = ([i32; 16], [[i32; 16]; 16], u16);

/// Residuo de croma de un macrobloque intra en CAVLC, sin escalar.
pub(crate) struct CromaIntraCavlc {
    /// `ChromaDCLevel` de Cb y Cr (a 0 sin `cbp_chroma`).
    pub(crate) dc: [[i32; BLOQUES_CROMA_MAX]; 2],
    /// `ChromaACLevel` de cada bloque en orden de barrido sin el DC (a 0 si no se codificó).
    pub(crate) ac: crate::constantes::AcCroma,
    /// Bit `blk` de cada componente: el bloque trae coeficientes AC.
    pub(crate) codificados: [u8; 2],
}

/// Cabecera sintáctica compartida por los macrobloques intra en CAVLC.
pub(crate) struct CabeceraIntraCavlc {
    /// Modo de predicción intra para crominancia (`intra_chroma_pred_mode`).
    pub(crate) chroma_mode: u8,
    /// Patrón de bloques codificados para luminancia (máscara de 4 bits).
    pub(crate) cbp_luma: u32,
    /// Patrón de bloques codificados para crominancia (0 = ninguno, 1 = solo DC, 2 = DC y AC).
    pub(crate) cbp_chroma: u32,
    /// Parámetro de cuantización resultante tras aplicar el delta del macrobloque (`QPy`).
    pub(crate) qp: u8,
}

impl<M: crate::muestra_dec::MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Reconstruye un macrobloque `I_PCM` (muestras directas de 8 bits sin predicción ni cuantización).
    pub(crate) fn decode_ipcm(
        &mut self,
        r: &mut BitReader,
        mb_x: usize,
        mb_y: usize,
    ) -> Result<(), MbError> {
        r.align_to_byte()?;
        let (lx, ly) = (mb_x * 16, mb_y * 16);
        // pcm_sample_luma y pcm_sample_chroma: u(v) de BitDepthY y BitDepthC bits (cláusula 7.4.5).
        let (bits_y, bits_c) = (M::bits(self.bits.luma), M::bits(self.bits.croma));
        if let Some(m) = self.modo_444.as_ref() {
            // 4:4:4 (cláusula 7.3.5): 256 muestras de Y y 256 de Cb y de Cr (MbWidthC = MbHeightC = 16), cada
            // plano con su profundidad. La pasada guarda las de su plano en `rec_y`.
            let (plano, bits_pcm) = (m.plano, m.bits_pcm);
            for (p, &bits) in (0u8..).zip(bits_pcm.iter()) {
                for dy in 0..16 {
                    let (base, paso) = self.destino_y(lx, ly);
                    let row = &mut self.rec_y[base + dy * paso..][..16];
                    for px in row.iter_mut() {
                        let v = muestra_pcm(r, bits)?;
                        if p == plano {
                            *px = M::de_i32(v);
                        }
                    }
                }
            }
            self.rellenar_nnz_planos(mb_x, mb_y, NNZ_I_PCM);
        } else {
            for dy in 0..16 {
                let (base, paso) = self.destino_y(lx, ly);
                let row = &mut self.rec_y[base + dy * paso..][..16];
                for px in row.iter_mut() {
                    *px = M::de_i32(muestra_pcm(r, bits_y)?);
                }
            }
        }
        let mbhc = self.mbhc;
        let (cx, cy) = (mb_x * 8, mb_y * mbhc);
        let (base_c, ccw) = self.destino_c(cx, cy);
        // En monocromo no hay `pcm_sample_chroma` (MbWidthC = MbHeightC = 0, cláusula 7.3.5): los planos
        // internos conservan el valor neutro.
        let planos = if self.hay_croma() { 2 } else { 0 };
        for plane in [&mut self.rec_u, &mut self.rec_v].into_iter().take(planos) {
            for dy in 0..mbhc {
                let row = &mut plane[base_c + dy * ccw..][..8];
                for px in row.iter_mut() {
                    *px = M::de_i32(muestra_pcm(r, bits_c)?);
                }
            }
        }
        let (w4, w2) = (self.mb_w * 4, self.mb_w * 2);
        for ry in 0..4 {
            let base = (mb_y * 4 + ry) * w4 + mb_x * 4;
            self.nnz_y[base..][..4].fill(NNZ_I_PCM);
            self.modes_y[base..][..4].fill(2);
            self.coded_y[base..][..4].fill(true);
            self.inter_y[base..][..4].fill(false);
            self.ref_idx_y[base..][..4].fill(-1);
            self.mv_y[base..][..4].fill((0, 0));
        }
        let filas = self.mbhc / 4;
        for c in 0..2 {
            for by in 0..filas {
                self.nnz_c[c][(mb_y * filas + by) * w2 + mb_x * 2..][..2].fill(NNZ_I_PCM);
            }
        }
        Ok(())
    }

    /// `intra_chroma_pred_mode` (cláusula 7.3.5.1), que solo existe con ChromaArrayType 1 o 2. En
    /// monocromo se usa DC (0), que sobre los planos neutros no cambia nada.
    fn leer_modo_croma_cavlc(&self, r: &mut BitReader) -> Result<u8, MbError> {
        if !self.hay_croma() {
            return Ok(0);
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok(r.read_ue()? as u8)
    }

    /// Lee la cabecera intra compartida en CAVLC (`chroma_mode`, `cbp` y actualización de QP).
    pub(crate) fn leer_cabecera_intra_cavlc(
        &mut self,
        r: &mut BitReader,
    ) -> Result<CabeceraIntraCavlc, MbError> {
        let chroma_mode = self.leer_modo_croma_cavlc(r)?;
        let cbp = if self.hay_croma() {
            read_cbp_intra(r)?
        } else {
            read_cbp_intra_no_chroma(r)?
        };
        let cbp_luma = cbp & 15;
        let cbp_chroma = cbp >> 4;
        if cbp != 0 {
            self.step_qp(r.read_se()?)?;
        }
        let qp = self.cur_qp;
        Ok(CabeceraIntraCavlc {
            chroma_mode,
            cbp_luma,
            cbp_chroma,
            qp,
        })
    }

    /// Decodifica un macrobloque CAVLC `I_4x4`.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn decode_i4x4(
        &mut self,
        r: &mut BitReader,
        mb_x: usize,
        mb_y: usize,
    ) -> Result<(), MbError> {
        let w4 = self.mb_w * 4;
        let modes = self.leer_modos_i4x4_cavlc(r, mb_x, mb_y)?;

        let cab = self.leer_cabecera_intra_cavlc(r)?;
        let (chroma_mode, cbp_luma, cbp_chroma, qp) =
            (cab.chroma_mode, cab.cbp_luma, cab.cbp_chroma, cab.qp);

        let (top_mb_avail, left_mb_avail) = self.intra_mb_disponibles(mb_x, mb_y)?;
        // residual_luma de cada plano (Y, y en 4:4:4 también Cb y Cr), cláusula 7.3.5.3.
        // Con partición de datos, el residuo de un I va en la B (categoría 3).
        let (scans, totals) = self.con_categoria(r, Categoria::Intra, cbp_luma != 0, |fd, r| {
            fd.por_planos(|fd, _| fd.leer_residuo_i4x4_cavlc(r, (mb_x, mb_y), cbp_luma))
        })?;
        let qp = self.qp_residuo_luma(qp);
        let kinds = self.i4_prepare(&scans, &totals, qp);
        let dq0 = self.dq_const(qp, 0);
        for (blk, &(lbx, lby)) in LUMA_4X4_SCAN_XY.iter().enumerate() {
            let (bx, by) = (mb_x * 4 + lbx, mb_y * 4 + lby);
            let avail_top = lby > 0 || top_mb_avail;
            let avail_left = lbx > 0 || left_mb_avail;
            self.recon_i4_block_res(
                bx,
                by,
                modes[(lby & 3) * 4 + (lbx & 3)],
                avail_top,
                avail_left,
                kinds[blk & 15],
                &scans,
                &dq0,
            )?;
        }
        for ry in 0..4usize {
            self.coded_y[(mb_y * 4 + ry) * w4 + mb_x * 4..][..4].fill(true);
        }

        self.decode_chroma(r, mb_x, mb_y, cbp_chroma, chroma_mode)
    }

    /// `prev_intra4x4_pred_mode_flag` y `rem_intra4x4_pred_mode` de los 16 bloques (cláusula 7.3.5.1) y
    /// su `Intra4x4PredMode` (cláusula 8.3.1.1), que queda en `modes_y`. Devuelve los modos en orden de
    /// trama del macrobloque.
    ///
    /// # Errors
    /// Los de la lectura del flujo y de [`Self::predict_i4_mode`].
    pub(crate) fn leer_modos_i4x4_cavlc(
        &mut self,
        r: &mut BitReader,
        mb_x: usize,
        mb_y: usize,
    ) -> Result<[u8; 16], MbError> {
        let w4 = self.mb_w * 4;
        let mut modes = [2u8; 16];
        for &(lbx, lby) in &LUMA_4X4_SCAN_XY {
            let (bx, by) = (mb_x * 4 + lbx, mb_y * 4 + lby);
            let predicted = self.predict_i4_mode(bx, by)?;
            let actual = if r.read_bit()? {
                predicted
            } else {
                #[allow(clippy::cast_possible_truncation)]
                let rem = r.read_bits(3)? as u8;
                modo_intra_desde_rem(predicted, rem)
            };
            *self
                .modes_y
                .get_mut(by * w4 + bx)
                .ok_or(MbError::Inconsistent("modes_y"))? = actual;
            modes[(lby & 3) * 4 + (lbx & 3)] = actual;
        }
        Ok(modes)
    }

    /// `residual_luma` de un `I_4x4` en CAVLC: los coeficientes de cada bloque en orden de barrido y
    /// su `TotalCoeff`, que también queda en `nnz_y` para el `nC` de los vecinos (cláusula 9.2.1).
    pub(crate) fn leer_residuo_i4x4_cavlc(
        &mut self,
        r: &mut BitReader,
        (mb_x, mb_y): (usize, usize),
        cbp_luma: u32,
    ) -> Result<([[i32; 16]; 16], [u8; 16]), MbError> {
        self.nnz_cache_load(mb_x, mb_y)?;
        let mut nnz_raster = [0u8; 16];
        let mut scans = [[0i32; 16]; 16];
        let mut totals = [0u8; 16];
        for (blk, &(lbx, lby)) in LUMA_4X4_SCAN_XY.iter().enumerate() {
            let total = if cbp_luma & (1 << (blk / 4)) != 0 {
                let nc = self.nc_pred(lbx, lby);
                self.leer_bloque_cavlc::<16>(r, nc, &mut scans[blk & 15])?
            } else {
                0
            };
            self.nnz_cache_set(lbx, lby, total);
            nnz_raster[(lby & 3) * 4 + (lbx & 3)] = total;
            totals[blk & 15] = total;
        }
        self.guardar_nnz_mb(mb_x, mb_y, &nnz_raster);
        Ok((scans, totals))
    }

    /// Copia el `TotalCoeff` de los 16 bloques 4×4 del macrobloque (en orden de trama) a `nnz_y`.
    pub(crate) fn guardar_nnz_mb(&mut self, mb_x: usize, mb_y: usize, nnz_raster: &[u8; 16]) {
        let w4 = self.mb_w * 4;
        for by in 0..4usize {
            let a = (mb_y * 4 + by) * w4 + mb_x * 4;
            self.nnz_y[a..a + 4].copy_from_slice(&nnz_raster[by * 4..by * 4 + 4]);
        }
    }

    /// `residual_luma` de un `I_8x8` en CAVLC (cláusula 7.3.5.3.1): cada bloque 8×8 llega como cuatro 4×4
    /// intercalados, cada uno con su `nC`. Devuelve los cuatro bloques en el barrido 8×8 y si están
    /// codificados.
    fn leer_residuo_i8x8_cavlc(
        &mut self,
        r: &mut BitReader,
        (mb_x, mb_y): (usize, usize),
        cbp_luma: u32,
    ) -> Result<([[i32; 64]; 4], [bool; 4]), MbError> {
        self.nnz_cache_load(mb_x, mb_y)?;
        let mut nnz_raster = [0u8; 16];
        let mut scans8 = [[0i32; 64]; 4];
        let mut codificados = [false; 4];
        for b8 in 0..4 {
            let (b8x, b8y) = (b8 % 2, b8 / 2);
            codificados[b8] = cbp_luma & (1 << b8) != 0;
            for sub in 0..4 {
                let (sx, sy) = (sub % 2, sub / 2);
                let (cx, cy) = (b8x * 2 + sx, b8y * 2 + sy);
                let total = if codificados[b8] {
                    let nc = self.nc_pred(cx, cy);
                    let mut blk = [0i32; 16];
                    let total = decode_residual_block_into::<16, 16>(r, nc, &mut blk)?;
                    for (k, &v) in blk.iter().enumerate() {
                        scans8[b8][4 * k + sub] = v;
                    }
                    total
                } else {
                    0
                };
                self.nnz_cache_set(cx, cy, total);
                nnz_raster[(cy & 3) * 4 + (cx & 3)] = total;
            }
            // El barrido de campo 8×8 se aplica a la lista de 64 ya intercalada.
            if self.campo && codificados[b8] {
                crate::barrido_campo::a_zigzag_8x8(&mut scans8[b8]);
            }
        }
        self.guardar_nnz_mb(mb_x, mb_y, &nnz_raster);
        Ok((scans8, codificados))
    }

    /// `residual_luma` de un `I_16x16` en CAVLC: el DC (con el `nC` del bloque 0, cláusula 9.2.1) y, con
    /// `CodedBlockPatternLuma` 15, los AC. Devuelve el DC en barrido, los AC por bloque en orden de
    /// trama y qué bloques tienen AC.
    fn leer_residuo_i16_cavlc(
        &mut self,
        r: &mut BitReader,
        (mb_x, mb_y): (usize, usize),
        cbp_luma_15: bool,
    ) -> Result<ResiduoI16Cavlc, MbError> {
        self.nnz_cache_load(mb_x, mb_y)?;
        let nc_dc = self.nc_pred(0, 0);
        let mut dc_scan = [0i32; 16];
        self.leer_bloque_cavlc::<16>(r, nc_dc, &mut dc_scan)?;
        let mut nnz_raster = [0u8; 16];
        let mut q_blocks = [[0i32; 16]; 16];
        for &(bx, by) in &LUMA_4X4_SCAN_XY {
            let total = if cbp_luma_15 {
                let nc = self.nc_pred(bx, by);
                let mut ac = [0i32; 16];
                let t = self.leer_bloque_cavlc::<15>(r, nc, &mut ac)?;
                if t != 0 {
                    q_blocks[(by & 3) * 4 + (bx & 3)] = ac;
                }
                t
            } else {
                0
            };
            self.nnz_cache_set(bx, by, total);
            nnz_raster[(by & 3) * 4 + (bx & 3)] = total;
        }
        let coded16 = nnz_raster
            .iter()
            .enumerate()
            .fold(0u16, |m, (i, &n)| m | ((u16::from(n != 0)) << i));
        self.guardar_nnz_mb(mb_x, mb_y, &nnz_raster);
        Ok((dc_scan, q_blocks, coded16))
    }

    /// Decodifica un macrobloque CAVLC `I_8x8` (High profile).
    #[allow(clippy::too_many_lines)]
    pub(crate) fn decode_i8x8(
        &mut self,
        r: &mut BitReader,
        mb_x: usize,
        mb_y: usize,
    ) -> Result<(), MbError> {
        let w4 = self.mb_w * 4;
        *self
            .mb_t8x8
            .get_mut(mb_y * self.mb_w + mb_x)
            .ok_or(MbError::Inconsistent("mb_t8x8"))? = true;
        self.any_t8 = true;

        let mut modes8 = [2u8; 4];
        for (b8, mode) in modes8.iter_mut().enumerate() {
            let (b8x, b8y) = (b8 % 2, b8 / 2);
            let (bx, by) = (mb_x * 4 + b8x * 2, mb_y * 4 + b8y * 2);
            let predicted = if self.mbaff().is_some() {
                self.modo_predicho_mbaff(bx, by, true)?
            } else {
                self.predict_i4_mode(bx, by)?
            };
            let actual = if r.read_bit()? {
                predicted
            } else {
                #[allow(clippy::cast_possible_truncation)]
                let rem = r.read_bits(3)? as u8;
                modo_intra_desde_rem(predicted, rem)
            };
            *mode = actual;
            for sy in 0..2 {
                self.modes_y[(by + sy) * w4 + bx..][..2].fill(actual);
            }
        }

        let cab = self.leer_cabecera_intra_cavlc(r)?;
        let (chroma_mode, cbp_luma, cbp_chroma, qp) =
            (cab.chroma_mode, cab.cbp_luma, cab.cbp_chroma, cab.qp);

        let (top_mb_avail, left_mb_avail) = self.intra_mb_disponibles(mb_x, mb_y)?;
        // Todo el residual_luma va antes que la reconstrucción: en 4:4:4 le siguen los de Cb y Cr.
        let (scans8, codificados) =
            self.con_categoria(r, Categoria::Intra, cbp_luma != 0, |fd, r| {
                fd.por_planos(|fd, _| fd.leer_residuo_i8x8_cavlc(r, (mb_x, mb_y), cbp_luma))
            })?;
        let qp = self.qp_residuo_luma(qp);
        for (b8, &mode8) in modes8.iter().enumerate() {
            let (b8x, b8y) = (b8 % 2, b8 / 2);
            let (bx, by) = (mb_x * 4 + b8x * 2, mb_y * 4 + b8y * 2);
            let coded8 = codificados[b8];
            let scan8 = &scans8[b8];

            let avail_top = b8y > 0 || top_mb_avail;
            let avail_left = b8x > 0 || left_mb_avail;
            self.recon_i8_block(
                bx,
                by,
                mode8,
                avail_top,
                avail_left,
                coded8.then_some(scan8),
                qp,
            )?;
            for sy in 0..2 {
                // Relleno de filas: el bloque de celdas 2x2 son dos pares contiguos.
                self.coded_y[(by + sy) * w4 + bx..][..2].fill(true);
            }
        }

        self.decode_chroma(r, mb_x, mb_y, cbp_chroma, chroma_mode)
    }

    /// Decodifica un macrobloque CAVLC `I_16x16`.
    pub(crate) fn decode_i16(
        &mut self,
        r: &mut BitReader,
        mb_x: usize,
        mb_y: usize,
        mt: u32,
    ) -> Result<(), MbError> {
        let pred_mode = I16Mode::from_id(mt % 4);
        let cbp_chroma = (mt % 12) / 4;
        let cbp_luma_15 = mt / 12 == 1;
        if cbp_chroma != 0 && !self.hay_croma() {
            // cláusula 7.4.5: con ChromaArrayType 0, CodedBlockPatternChroma ha de ser 0.
            return Err(MbError::Unsupported(
                "I_16x16 with chroma coefficients in 4:0:0",
            ));
        }
        let chroma_mode = self.leer_modo_croma_cavlc(r)?;
        self.step_qp(r.read_se()?)?;
        let qp = self.qp_residuo_luma(self.cur_qp);
        let w4 = self.mb_w * 4;

        // El DC de un I_16x16 siempre está: su residuo siempre va en la B.
        let (dc_scan, q_blocks, coded16) =
            self.con_categoria(r, Categoria::Intra, true, |fd, r| {
                fd.por_planos(|fd, _| fd.leer_residuo_i16_cavlc(r, (mb_x, mb_y), cbp_luma_15))
            })?;
        let recon_dc = self.dc_luma_i16(&dc_scan, qp);

        let (avail_top, avail_left) = self.intra_mb_disponibles(mb_x, mb_y)?;
        self.recon_i16_luma(
            mb_x,
            mb_y,
            pred_mode,
            avail_top,
            avail_left,
            Some(&q_blocks),
            coded16,
            &recon_dc,
            qp,
        )?;
        for lby in 0..4usize {
            let a = (mb_y * 4 + lby) * w4 + mb_x * 4;
            self.modes_y[a..a + 4].fill(2);
        }

        self.decode_chroma(r, mb_x, mb_y, cbp_chroma, chroma_mode)
    }

    /// Decodifica y reconstruye el residuo de croma CAVLC (compartido por `I_4x4` e `I_16x16`).
    pub(crate) fn decode_chroma(
        &mut self,
        r: &mut BitReader,
        mb_x: usize,
        mb_y: usize,
        cbp_chroma: u32,
        chroma_mode: u8,
    ) -> Result<(), MbError> {
        // Cb y Cr con su propio QPc (cláusula 8.5.8: second_chroma_qp_index_offset para Cr).
        let qpc = self.chroma_qps_for(self.cur_qp);
        let (avail_top, avail_left) = self.intra_mb_disponibles(mb_x, mb_y)?;

        let croma = self.con_categoria(r, Categoria::Intra, cbp_chroma != 0, |fd, r| {
            fd.leer_croma_intra_cavlc(r, mb_x, mb_y, cbp_chroma)
        })?;
        let mut c_recon_dc = [[0i32; BLOQUES_CROMA_MAX]; 2];
        if cbp_chroma != 0 {
            for (c, slot) in c_recon_dc.iter_mut().enumerate() {
                *slot = self.dequant_chroma_dc(&croma.dc[c], qpc[c & 1], 1 + c);
            }
        }
        self.recon_chroma_blocks(
            mb_x,
            mb_y,
            chroma_mode,
            avail_top,
            avail_left,
            &croma.ac,
            croma.codificados,
            &c_recon_dc,
            qpc,
        )?;
        Ok(())
    }

    /// Residuo de croma de un macrobloque intra en CAVLC (cláusula 7.3.5.3): `ChromaDCLevel` sin escalar
    /// y, con `cbp_chroma` 2, los `ChromaACLevel` de cada bloque en orden de barrido (sin el DC),
    /// con su recuento en `nnz_c`.
    ///
    /// # Errors
    /// Los de la lectura del flujo.
    pub(crate) fn leer_croma_intra_cavlc(
        &mut self,
        r: &mut BitReader,
        mb_x: usize,
        mb_y: usize,
        cbp_chroma: u32,
    ) -> Result<CromaIntraCavlc, MbError> {
        let mut dc_niveles = [[0i32; BLOQUES_CROMA_MAX]; 2];
        if cbp_chroma != 0 {
            for dc in &mut dc_niveles {
                self.leer_dc_croma_cavlc(r, dc)?;
            }
        }
        let mut c_q_blocks = [[[0i32; 16]; BLOQUES_CROMA_MAX]; 2];
        let mut ccoded = [0u8; 2];
        if cbp_chroma == 2 {
            self.chroma_cache_load(mb_x, mb_y)?;
            let w2 = self.mb_w * 2;
            let filas = self.mbhc / 4;
            for c in 0..2 {
                for blk in 0..self.bloques_croma() {
                    let (bx, by) = (blk % 2, blk / 2);
                    let nc = self.chroma_nc_pred(c, bx, by);
                    let mut ac = [0i32; 16];
                    let total = self.leer_bloque_cavlc::<15>(r, nc, &mut ac)?;
                    self.chroma_nnz_cache_set(c, bx, by, total);
                    if let Some(n) =
                        self.nnz_c[c & 1].get_mut((mb_y * filas + by) * w2 + (mb_x * 2 + bx))
                    {
                        *n = total;
                    }
                    if total != 0 {
                        ccoded[c & 1] |= 1u8 << blk;
                        c_q_blocks[c & 1][blk & (BLOQUES_CROMA_MAX - 1)] = ac;
                    }
                }
            }
        }
        Ok(CromaIntraCavlc {
            dc: dc_niveles,
            ac: c_q_blocks,
            codificados: ccoded,
        })
    }

    /// Decodifica un macrobloque intra según su `mb_type` CAVLC (`I_4x4`, `I_16x16` o `I_PCM`).
    pub(crate) fn decode_intra_mb(
        &mut self,
        r: &mut BitReader,
        mb_x: usize,
        mb_y: usize,
        mb_type: u32,
    ) -> Result<(), MbError> {
        *self
            .mb_kind
            .get_mut(mb_y * self.mb_w + mb_x)
            .ok_or(MbError::Inconsistent("mb_kind"))? = crust_h264_common::deblock::MB_KIND_INTRA;
        if mb_type == 0 {
            if self.transform_8x8_mode && r.read_bit()? {
                self.decode_i8x8(r, mb_x, mb_y)?;
            } else {
                self.decode_i4x4(r, mb_x, mb_y)?;
            }
        } else if (1..=24).contains(&mb_type) {
            self.decode_i16(r, mb_x, mb_y, mb_type - 1)?;
        } else if mb_type == 25 {
            self.edc_flush()?;
            // Las muestras de I_PCM son de categoría 3 (cláusula 7.3.5): con partición, van en la B.
            self.con_categoria(r, Categoria::Intra, true, |fd, r| {
                fd.decode_ipcm(r, mb_x, mb_y)
            })?;
            self.pcm_qp_pending = true; // PARCHE DE CONFORMIDAD
        } else {
            return Err(MbError::Unsupported(
                "only I_4x4 / I_16x16 / I_PCM macroblocks",
            ));
        }
        let w4 = self.mb_w * 4;
        for lby in 0..4usize {
            let a = (mb_y * 4 + lby) * w4 + mb_x * 4;
            self.coded_y[a..a + 4].fill(true);
        }
        Ok(())
    }
}

/// Una muestra de I_PCM de `bits` bits (8 a 14, así que cabe en i32).
///
/// # Errors
/// `MbError::Truncated` si el flujo se acaba.
fn muestra_pcm(r: &mut BitReader, bits: u32) -> Result<i32, MbError> {
    Ok(i32::try_from(r.read_bits(bits)?).unwrap_or(0))
}
