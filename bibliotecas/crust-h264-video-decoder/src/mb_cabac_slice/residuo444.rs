//! Residuo CABAC de un macrobloque con `ChromaArrayType` 3 (ver [`crate::modo444`]).
//!
//! En 4:4:4 cada macrobloque lleva tres `residual_luma` seguidos, de Y, Cb y Cr (cláusula 7.3.5.3), cada uno
//! con sus contextos (tabla 9-34) y con el `coded_block_flag` de sus bloques mirando a los bloques
//! vecinos del mismo plano (cláusula 9.3.3.1.1.9). La pasada del plano `k` los analiza los tres en orden y se
//! queda con el del plano `k`. La caché de vecinos de Y es la de siempre (`mb_nzc`); las de Cb y Cr
//! salen de [`NzcPlanos`].

use alloc::vec::Vec;

use crust_h264_common::predict::nnz_raster_from_z;

use super::estado::PosicionMb;
use super::CATEGORIA_I_PCM;
use crate::cabac::{Cabac, Ctx, Engine as Eng};
use crate::cabac_residuo::{
    parse_i16_residual_cabac, parse_luma_residual_cabac, parse_mb_residual_cabac, resolve_ndc,
    LumaOut, ResidualOut, ResiduoI16, COMPONENTES_444, COMP_CB_444, COMP_CR_444, COMP_LUMA,
    COMP_Y_444, TAM_CACHE_NZC,
};
use crate::constantes::NNZ_POR_MB;
use crate::error::MbError;
use crate::mb16::FrameDecoder;

/// Coeficientes no nulos de cada macrobloque del corte en Cb y en Cr, con el formato de `mb_nzc`
/// (los 16 bloques en orden de trama). Vacías fuera de 4:4:4.
pub(super) type NzcPlanos = [Vec<[u8; NNZ_POR_MB]>; 2];

/// Celdas de la caché de vecinos (disposición de `NZC_CACHE`) con los bloques de la fila de abajo
/// del macrobloque de arriba.
const CACHE_FILA_ARRIBA: core::ops::Range<usize> = 1..5;
/// Celdas de la caché con los bloques de la columna derecha del macrobloque de la izquierda.
const CACHE_COLUMNA_IZQUIERDA: [usize; 4] = [8, 16, 24, 32];

/// Motor aritmético, datos del corte y contextos, tal como los da [`Cabac::view`].
type Vista<'v, 'd> = (&'v mut Eng, &'d [u8], &'v mut Ctx);

/// [`parse_luma_residual_cabac`] con la componente elegida en tiempo de ejecución.
fn luma_de(
    comp: u8,
    vista: Vista<'_, '_>,
    cache: (&mut [u8; TAM_CACHE_NZC], &mut u16),
    vecinos: (bool, (u16, u16)),
    cbp: (u32, bool),
    out: LumaOut<'_>,
) {
    match comp {
        COMP_Y_444 => parse_luma_residual_cabac::<COMP_Y_444>(vista, cache, vecinos, cbp, out),
        COMP_CB_444 => parse_luma_residual_cabac::<COMP_CB_444>(vista, cache, vecinos, cbp, out),
        COMP_CR_444 => parse_luma_residual_cabac::<COMP_CR_444>(vista, cache, vecinos, cbp, out),
        _ => parse_luma_residual_cabac::<COMP_LUMA>(vista, cache, vecinos, cbp, out),
    }
}

/// [`parse_i16_residual_cabac`] con la componente elegida en tiempo de ejecución.
fn i16_de(
    comp: u8,
    vista: Vista<'_, '_>,
    cache: (&mut [u8; TAM_CACHE_NZC], &mut u16),
    nd: (u16, u16),
    cbp_luma_15: bool,
) -> ResiduoI16 {
    match comp {
        COMP_Y_444 => parse_i16_residual_cabac::<COMP_Y_444>(vista, cache, nd, cbp_luma_15),
        COMP_CB_444 => parse_i16_residual_cabac::<COMP_CB_444>(vista, cache, nd, cbp_luma_15),
        COMP_CR_444 => parse_i16_residual_cabac::<COMP_CR_444>(vista, cache, nd, cbp_luma_15),
        _ => parse_i16_residual_cabac::<COMP_LUMA>(vista, cache, nd, cbp_luma_15),
    }
}

/// Lo que el análisis de un `I_16x16` deja para la reconstrucción: el residuo del plano de la
/// pasada y los coeficientes de Y por bloque, en orden de trama, para `nnz_y`.
pub(super) struct ResiduoI16Pasada {
    /// Residuo del plano que reconstruye la pasada (Y fuera de 4:4:4).
    pub(super) plano: ResiduoI16,
    /// Coeficientes AC de Y de cada bloque 4×4 en orden de trama.
    pub(super) totales_y: [u8; 16],
}

impl<M: crate::muestra_dec::MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Rejillas de Cb y Cr para un corte de `total` macrobloques: vacías fuera de 4:4:4.
    pub(super) fn nzc_planos_del_corte(&self, total: usize) -> NzcPlanos {
        if self.modo_444.is_some() {
            [
                alloc::vec![[0u8; NNZ_POR_MB]; total],
                alloc::vec![[0u8; NNZ_POR_MB]; total],
            ]
        } else {
            [Vec::new(), Vec::new()]
        }
    }

    /// Residuo de un macrobloque que no es `I_16x16` (cláusula 7.3.5.3). Fuera de 4:4:4 es
    /// [`parse_mb_residual_cabac`]. En 4:4:4 analiza Y, Cb y Cr, escribe en `o` el plano de la
    /// pasada, guarda en `nzc_planos` los coeficientes de Cb y Cr del macrobloque y en `nnz_y` los
    /// de Y. Devuelve los coeficientes de Y por bloque (`iz`), que son los que se guardan en
    /// `mb_nzc`.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si las rejillas no cubren el macrobloque o sus vecinos.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn residuo_mb_cabac<const INTRA: bool>(
        &mut self,
        cab: &mut Cabac<'_>,
        (nzc_planos, cat): (&mut NzcPlanos, &[u8]),
        pos: PosicionMb,
        (nzc, cbf_dc): (&mut [u8; TAM_CACHE_NZC], &mut u16),
        ndc: (Option<u16>, Option<u16>),
        (cbp_luma, cbp_chroma, t8): (u32, u32, bool),
        o: ResidualOut<'_>,
    ) -> Result<[u8; NNZ_POR_MB], MbError> {
        let ResidualOut {
            luma,
            luma8,
            cdc,
            cac,
            nnzs,
        } = o;
        let Some(plano) = self.plano_444() else {
            parse_mb_residual_cabac::<INTRA>(
                cab,
                nzc,
                cbf_dc,
                ndc,
                cbp_luma,
                cbp_chroma,
                t8,
                self.bloques_croma(),
                ResidualOut {
                    luma: &mut *luma,
                    luma8: &mut *luma8,
                    cdc,
                    cac,
                    nnzs: &mut *nnzs,
                },
            );
            return Ok(*nnzs);
        };
        let nd = resolve_ndc(ndc, INTRA);
        let mut nnz_y = [0u8; NNZ_POR_MB];
        // Destino de los planos que la pasada no reconstruye.
        let (mut luma_otro, mut luma8_otro) = ([[0i32; 16]; 16], [[0i32; 64]; 4]);
        let (data, mut e, ctx) = cab.view();
        for (p, &comp) in COMPONENTES_444.iter().enumerate() {
            let mut cache_plano = self.cache_de_plano(nzc_planos, p, pos)?;
            let cache = cache_plano.as_mut().unwrap_or(&mut *nzc);
            if t8 {
                self.vecinos_sin_8x8(cache, cat, pos)?;
            }
            let mut nnzs_p = [0u8; NNZ_POR_MB];
            let out = if p == usize::from(plano) {
                LumaOut {
                    luma: &mut *luma,
                    luma8: &mut *luma8,
                    nnzs: &mut nnzs_p,
                }
            } else {
                LumaOut {
                    luma: &mut luma_otro,
                    luma8: &mut luma8_otro,
                    nnzs: &mut nnzs_p,
                }
            };
            luma_de(
                comp,
                (&mut e, data, &mut *ctx),
                (cache, &mut *cbf_dc),
                (INTRA, nd),
                (cbp_luma, t8),
                out,
            );
            if p == usize::from(plano) {
                *nnzs = nnzs_p;
            }
            self.guardar_nzc_plano(nzc_planos, p, pos, &nnzs_p, &mut nnz_y)?;
        }
        cab.commit(e);
        Ok(nnz_y)
    }

    /// Residuo de luma de un `I_16x16`: el de Y fuera de 4:4:4, y en 4:4:4 los de Y, Cb y Cr, como
    /// [`Self::residuo_mb_cabac`].
    ///
    /// # Errors
    /// `MbError::Inconsistent` si las rejillas no cubren el macrobloque o sus vecinos.
    pub(super) fn residuo_i16_cabac(
        &mut self,
        cab: &mut Cabac<'_>,
        nzc_planos: &mut NzcPlanos,
        pos: PosicionMb,
        (nzc, cbf_dc): (&mut [u8; TAM_CACHE_NZC], &mut u16),
        nd: (u16, u16),
        cbp_luma_15: bool,
    ) -> Result<ResiduoI16Pasada, MbError> {
        let (data, mut e, ctx) = cab.view();
        let Some(plano) = self.plano_444() else {
            let r = i16_de(
                COMP_LUMA,
                (&mut e, data, ctx),
                (nzc, cbf_dc),
                nd,
                cbp_luma_15,
            );
            cab.commit(e);
            return Ok(ResiduoI16Pasada {
                totales_y: r.totales,
                plano: r,
            });
        };
        let mut elegido = None;
        let mut totales_y = [0u8; 16];
        for (p, &comp) in COMPONENTES_444.iter().enumerate() {
            let mut cache_plano = self.cache_de_plano(nzc_planos, p, pos)?;
            let cache = cache_plano.as_mut().unwrap_or(&mut *nzc);
            let r = i16_de(
                comp,
                (&mut e, data, &mut *ctx),
                (cache, &mut *cbf_dc),
                nd,
                cbp_luma_15,
            );
            // `mb_nzc` y las rejillas de los planos guardan los bloques en orden de trama.
            let mut trama = [0u8; NNZ_POR_MB];
            trama[..16].copy_from_slice(&r.totales);
            if p == 0 {
                totales_y = r.totales;
            }
            self.guardar_nzc_trama(nzc_planos, p, pos, &trama)?;
            if p == usize::from(plano) {
                elegido = Some(r);
            }
        }
        cab.commit(e);
        let plano = elegido.ok_or(MbError::Inconsistent("plano 4:4:4"))?;
        Ok(ResiduoI16Pasada { plano, totales_y })
    }

    /// Con `transform_size_8x8_flag`, el `coded_block_flag` de un bloque 8×8 (`ctxBlockCat` 5,
    /// 9 y 13) solo ve los bloques 8×8 de los macrobloques vecinos (cláusula 9.3.3.1.1.9; JM 19.0,
    /// `cabac.c`, `read_and_store_CBP_block_bit_444`, con `cbp_bits_8x8`): un vecino que no usa la transformada
    /// 8×8 cuenta como «no disponible» con su macrobloque disponible, es decir 0, salvo un `I_PCM`,
    /// que cuenta 1. Pone a 0 en `cache` las celdas de esos vecinos.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si las rejillas no cubren a un vecino disponible.
    fn vecinos_sin_8x8(
        &self,
        cache: &mut [u8; TAM_CACHE_NZC],
        cat: &[u8],
        pos: PosicionMb,
    ) -> Result<(), MbError> {
        let sin_8x8 = |n: usize| -> Result<bool, MbError> {
            let t8 = *self
                .mb_t8x8
                .get(n)
                .ok_or(MbError::Inconsistent("mb_t8x8"))?;
            let pcm = *cat.get(n).ok_or(MbError::Inconsistent("cat"))? == CATEGORIA_I_PCM;
            Ok(!t8 && !pcm)
        };
        if let Some(t) = pos.top {
            if sin_8x8(t)? {
                cache[CACHE_FILA_ARRIBA].fill(0);
            }
        }
        if let Some(l) = pos.left {
            if sin_8x8(l)? {
                for i in CACHE_COLUMNA_IZQUIERDA {
                    cache[i] = 0;
                }
            }
        }
        Ok(())
    }

    /// Caché de vecinos de Cb (`p` 1) o Cr (`p` 2) para el macrobloque `pos`; `None` para Y, que
    /// usa la del llamador.
    fn cache_de_plano(
        &self,
        nzc_planos: &NzcPlanos,
        p: usize,
        pos: PosicionMb,
    ) -> Result<Option<[u8; TAM_CACHE_NZC]>, MbError> {
        let Some(i) = p.checked_sub(1) else {
            return Ok(None);
        };
        let rejilla = nzc_planos
            .get(i)
            .ok_or(MbError::Inconsistent("nzc 4:4:4"))?;
        self.cache_nzc(rejilla, pos.top, pos.left).map(Some)
    }

    /// Guarda los coeficientes por bloque (`iz`) del plano `p` del macrobloque: los de Cb y Cr en
    /// su rejilla y los de Y en `nnz_y` (del llamador) y en la rejilla `nnz_y` del filtro.
    fn guardar_nzc_plano(
        &mut self,
        nzc_planos: &mut NzcPlanos,
        p: usize,
        pos: PosicionMb,
        nnzs: &[u8; NNZ_POR_MB],
        nnz_y: &mut [u8; NNZ_POR_MB],
    ) -> Result<(), MbError> {
        if p == 0 {
            *nnz_y = *nnzs;
        }
        self.guardar_nzc_trama(nzc_planos, p, pos, &nnz_raster_from_z(nnzs))
    }

    /// Guarda los coeficientes de los bloques del plano `p` del macrobloque, ya en orden de trama:
    /// los de Cb y Cr en su rejilla y los de Y en la rejilla `nnz_y` del filtro.
    fn guardar_nzc_trama(
        &mut self,
        nzc_planos: &mut NzcPlanos,
        p: usize,
        pos: PosicionMb,
        trama: &[u8; NNZ_POR_MB],
    ) -> Result<(), MbError> {
        match p.checked_sub(1) {
            Some(i) => {
                *nzc_planos
                    .get_mut(i)
                    .and_then(|r| r.get_mut(pos.casilla))
                    .ok_or(MbError::Inconsistent("nzc 4:4:4"))? = *trama;
            }
            None => {
                let mut luma = [0u8; 16];
                luma.copy_from_slice(&trama[..16]);
                self.guardar_nnz_mb(pos.mbx, pos.mby, &luma);
            }
        }
        Ok(())
    }
}
