//! Decodificación de coeficientes residuales mediante CABAC (UIT-T H.264 cláusula 9.3.2.4 y cláusula 9.3.3).
//!
//! Este módulo implementa la decodificación de entropía de bloques residuales luma y croma:
//! mapas de significancia ([`SIG8X8`], [`LAST8X8`]), banderas de bloque codificado ([`RES_CBF`]),
//! y niveles de coeficientes mediante sufijos UEG0 y bypass.

use crate::cabac::{Ctx, Engine as Eng};
use crate::constantes::{indice_nnz_croma, AcCroma, DcCroma, BLOQUES_CROMA_MAX, NNZ_POR_MB};
use crate::mb_cabac::cabac_eg0_nivel;
use crust_h264_common::cabac_tables::{
    LAST8X8, RES_CBF, RES_MAP, RES_MAXC2, RES_MAXPOS, RES_ONE, SIG8X8,
};
pub use crust_h264_common::cabac_tables::{NZC_CACHE, TAM_CACHE_NZC};
use crust_h264_common::predict::LUMA_4X4_SCAN_XY;

// Índices de propiedades residuales (post GetMbResProperty, CABAC): índice de tabla de contextos.
pub const RP_I16_DC: usize = 1;
pub const RP_I16_AC: usize = 2;
pub const RP_LUMA_4X4: usize = 3;
pub const RP_CHROMA_DC: usize = 7; // U (V=8, mismos desplazamientos)
pub const RP_CHROMA_AC: usize = 9; // U (V=10, mismos desplazamientos)
pub const RP_LUMA_8X8: usize = 6;

/// Componente que se analiza con el proceso de la luma (`residual_luma`, cláusula 7.3.5.3): la luma fuera de
/// 4:4:4, sin `coded_block_flag` en los bloques 8×8 (cláusula 7.3.5.3.3).
pub const COMP_LUMA: u8 = 0;
/// Y con `ChromaArrayType` 3: como [`COMP_LUMA`], pero los bloques 8×8 llevan `coded_block_flag`.
pub const COMP_Y_444: u8 = 1;
/// Cb con `ChromaArrayType` 3 (`ctxBlockCat` 6 a 9).
pub const COMP_CB_444: u8 = 2;
/// Cr con `ChromaArrayType` 3 (`ctxBlockCat` 10 a 13).
pub const COMP_CR_444: u8 = 3;
/// Componentes del 4:4:4 en el orden en que llegan al flujo (Y, Cb y Cr).
pub const COMPONENTES_444: [u8; 3] = [COMP_Y_444, COMP_CB_444, COMP_CR_444];

// `ctxIdxOffset` de cada componente (tabla 9-34, UIT-T H.264 08/2024): los de Y valen para
// `ctxBlockCat` < 5 y 5, los de Cb para 6 a 9 y los de Cr para 10 a 13. Las categorías de un mismo
// grupo se separan con `ctxBlockCatOffset` (tabla 9-40), que es el mismo en los tres.
/// `coded_block_flag` de los bloques 4×4 y DC.
const CTX_CBF: [usize; 4] = [85, 85, 460, 472];
/// `significant_coeff_flag` de los bloques 4×4 y DC (cuadro).
const CTX_SIG: [usize; 4] = [105, 105, 484, 528];
/// `last_significant_coeff_flag` de los bloques 4×4 y DC (cuadro).
const CTX_LAST: [usize; 4] = [166, 166, 572, 616];
/// `coeff_abs_level_minus1` de los bloques 4×4 y DC.
const CTX_ABS: [usize; 4] = [227, 227, 952, 982];
/// `coded_block_flag` de los bloques 8×8 (solo con `ChromaArrayType` 3).
const CTX_CBF_8X8: [usize; 4] = [0, 1012, 1016, 1020];
/// `significant_coeff_flag` de los bloques 8×8 (cuadro).
const CTX_SIG_8X8: [usize; 4] = [402, 402, 660, 718];
/// `last_significant_coeff_flag` de los bloques 8×8 (cuadro).
const CTX_LAST_8X8: [usize; 4] = [417, 417, 690, 748];
/// `coeff_abs_level_minus1` de los bloques 8×8.
const CTX_ABS_8X8: [usize; 4] = [426, 426, 708, 766];
/// Bit de `cbf_dc` que guarda el `coded_block_flag` del DC de `Intra16x16` de Cb y de Cr en 4:4:4
/// (el de Y es [`RP_I16_DC`]); no coinciden con los del DC de croma de 4:2:x (7 y 8), que no
/// existen en 4:4:4, ni con ningún otro.
pub const BIT_CBF_DC_444: [usize; 4] = [RP_I16_DC, RP_I16_DC, 11, 12];

/// Sufijo de nivel de coeficiente UEG0 (`DecodeUEGLevelCabac`): prefijo TU en `c` (<=13) y sufijo bypass EG0.
#[inline]
#[must_use]
pub fn cabac_ueg_level(e: &mut Eng, data: &[u8], ctx: &mut Ctx, c: usize) -> u32 {
    if e.decode_decision(data, ctx, c) == 0 {
        return 0;
    }
    let mut code = 0u32;
    let mut tmp;
    loop {
        tmp = e.decode_decision(data, ctx, c);
        code += 1;
        if tmp == 0 || code == 12 {
            break;
        }
    }
    if tmp != 0 {
        let (v, e2) = cabac_eg0_nivel(*e, data);
        *e = e2;
        code += v + 1;
    }
    code
}

/// Número de coeficientes del DC de croma 4:2:2 (`4 · NumC8x8`, cláusula 7.4.5.3.3).
pub const COEF_DC_CROMA_422: usize = 8;

/// `ctxIdxInc` de `significant_coeff_flag` y `last_significant_coeff_flag` del DC de croma
/// (`ctxBlockCat` 3): `Min(levelListIdx / NumC8x8, 2)`, ec. 9-22 (UIT-T H.264 08/2024,
/// cláusula 9.3.3.1.3), donde `levelListIdx` es la posición en el escaneo. En 4:2:0 `NumC8x8` = 1.
#[inline]
#[must_use]
pub const fn ctx_inc_dc_croma(pos: usize, num_c8x8: usize) -> usize {
    let v = pos / num_c8x8;
    if v < 2 {
        v
    } else {
        2
    }
}

/// Decodifica un bloque residual individual mediante CABAC (UIT-T H.264 cláusula 9.3.3),
/// genérico sobre la categoría CABAC (`RP`) y longitud de bloque (`N` = 4 / 8 / 16 / 64).
/// `N` = 8 solo con [`RP_CHROMA_DC`]: el DC de croma 4:2:2, con `maxNumCoeff` 8 y `NumC8x8` 2.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn residual_block_eng<const RP: usize, const N: usize>(
    e: &mut Eng,
    data: &[u8],
    ctx: &mut Ctx,
    nzc: &mut [u8; TAM_CACHE_NZC],
    cbf_dc: &mut u16,
    iz: usize,
    plane: usize,
    is_intra: bool,
    ndc: (u16, u16),
    out: &mut [i32; N],
) -> u32 {
    residual_block_comp::<COMP_LUMA, RP, N>(
        e, data, ctx, nzc, cbf_dc, iz, plane, is_intra, ndc, out,
    )
}

/// [`residual_block_eng`] para la componente `COMP` ([`COMP_LUMA`] o una de [`COMPONENTES_444`]):
/// `RP` es la categoría de la luma (`ctxBlockCat` 0, 1, 2 o 5) y `COMP` elige los contextos de Y,
/// Cb o Cr (tabla 9-34) y si los bloques 8×8 llevan `coded_block_flag`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline]
pub fn residual_block_comp<const COMP: u8, const RP: usize, const N: usize>(
    e: &mut Eng,
    data: &[u8],
    ctx: &mut Ctx,
    nzc: &mut [u8; TAM_CACHE_NZC],
    cbf_dc: &mut u16,
    iz: usize,
    plane: usize,
    is_intra: bool,
    ndc: (u16, u16),
    out: &mut [i32; N],
) -> u32 {
    const { assert!(N == 4 || N == 8 || N == 16 || N == 64) };
    const { assert!(N != COEF_DC_CROMA_422 || RP == RP_CHROMA_DC) };
    const { assert!(COMP <= COMP_CR_444) };
    let dc422 = N == COEF_DC_CROMA_422;
    let comp = usize::from(COMP);

    // ---- coded_block_flag ----
    let is8 = RP == RP_LUMA_8X8;
    let is_dc = RP == RP_I16_DC || RP == RP_CHROMA_DC;
    let bit = if COMP >= COMP_CB_444 {
        BIT_CBF_DC_444[comp]
    } else {
        RP + plane
    };
    let (mut na, mut nb) = (u8::from(is_intra), u8::from(is_intra));
    let scan = NZC_CACHE[iz.min(NNZ_POR_MB - 1)].clamp(8, TAM_CACHE_NZC - 1);
    if is_dc {
        nb = ((ndc.0 >> bit) & 1) as u8;
        na = ((ndc.1 >> bit) & 1) as u8;
    } else {
        let (nbc, nac) = (nzc[scan - 8], nzc[scan - 1]);
        if nbc != 0xff {
            nb = u8::from(nbc != 0);
        }
        if nac != 0xff {
            na = u8::from(nac != 0);
        }
    }
    let inc = (na + (nb << 1)) as usize;
    if !is8 {
        let cbf = e.decode_decision(data, ctx, CTX_CBF[comp] + RES_CBF[RP] + inc);
        if cbf == 0 {
            if !is_dc {
                nzc[scan] = 0;
            }
            return 0;
        }
        if is_dc {
            *cbf_dc |= 1 << bit;
        }
    } else if COMP != COMP_LUMA && e.decode_decision(data, ctx, CTX_CBF_8X8[comp] + inc) == 0 {
        // Con ChromaArrayType 3 los bloques 8×8 llevan coded_block_flag (cláusula 7.3.5.3.3).
        for k in 0..4 {
            nzc[NZC_CACHE[(iz + k).min(NNZ_POR_MB - 1)].min(TAM_CACHE_NZC - 1)] = 0;
        }
        return 0;
    }

    // ---- significance map ----
    #[allow(clippy::cast_sign_loss)]
    let maxpos = if dc422 {
        COEF_DC_CROMA_422 - 1
    } else {
        RES_MAXPOS[RP] as usize
    };
    debug_assert!(maxpos < N);
    let (map, last) = if is8 {
        (CTX_SIG_8X8[comp], CTX_LAST_8X8[comp])
    } else {
        let m = RES_MAP[RP];
        (CTX_SIG[comp] + m, CTX_LAST[comp] + m)
    };

    let mut sig = 0u64;
    let mut last_hit = false;
    // Tabla 9-43: columna de cuadro o de campo del significant_coeff_flag de los 8×8.
    let sig8 = if e.campo {
        &crate::barrido_campo::SIG8X8_CAMPO
    } else {
        &SIG8X8
    };
    for i in 0..maxpos {
        let (mi, li) = if is8 {
            (
                (sig8[i & 63] & 15) as usize,
                (LAST8X8[i & 63] & 15) as usize,
            )
        } else if dc422 {
            let k = ctx_inc_dc_croma(i, 2);
            (k, k)
        } else {
            (i, i)
        };
        if e.decode_decision(data, ctx, map + mi) != 0 {
            sig |= 1u64 << i;
            if e.decode_decision(data, ctx, last + li) != 0 {
                last_hit = true;
                break;
            }
        }
    }
    if !last_hit {
        sig |= 1u64 << maxpos;
    }
    let coeff_num = sig.count_ones();

    // ---- levels ----
    let one = if is8 {
        CTX_ABS_8X8[comp]
    } else {
        CTX_ABS[comp] + RES_ONE[RP]
    };
    let abs = one + 5;
    #[allow(clippy::cast_sign_loss)]
    let maxc2 = RES_MAXC2[RP] as usize;
    let (mut c1, mut c2) = (1usize, 0usize);
    let mut m = sig;
    while m != 0 {
        let i = 63 - m.leading_zeros() as usize;
        m &= !(1u64 << i);
        #[allow(clippy::cast_possible_wrap)]
        let mut level = 1 + e.decode_decision(data, ctx, one + c1) as i32;
        if level == 2 {
            #[allow(clippy::cast_possible_wrap)]
            {
                level += cabac_ueg_level(e, data, ctx, abs + c2) as i32;
            }
            c2 = (c2 + 1).min(maxc2);
            c1 = 0;
        } else if c1 != 0 {
            c1 = (c1 + 1).min(4);
        }
        if e.decode_bypass_sign() != 0 {
            level = -level;
        }
        out[i & (N - 1)] = level;
    }
    if e.campo {
        reordenar_campo::<RP, N>(out);
    }
    #[allow(clippy::cast_possible_truncation)]
    let cn = coeff_num as u8;
    if is8 {
        for k in 0..4 {
            nzc[NZC_CACHE[(iz + k).min(NNZ_POR_MB - 1)].min(TAM_CACHE_NZC - 1)] = cn;
        }
    } else if !is_dc {
        nzc[scan] = cn;
    }
    coeff_num
}

/// Pasa un bloque recién leído de un macrobloque de campo al orden de zig-zag
/// ([`crate::barrido_campo`]): los 8×8 y los 4×4 completos (DC de `Intra16x16` y luma) con su
/// tabla, los AC con la suya y los DC de croma, que no se barren (cláusula 8.5.11.1), tal cual.
#[inline]
fn reordenar_campo<const RP: usize, const N: usize>(out: &mut [i32; N]) {
    if RP == RP_CHROMA_DC {
        return;
    }
    if let Some(b) = (out as &mut [i32]).first_chunk_mut::<BLOQUE_8X8>() {
        crate::barrido_campo::a_zigzag_8x8(b);
    } else if RP == RP_I16_AC || RP == RP_CHROMA_AC {
        crate::barrido_campo::a_zigzag_ac(out);
    } else if let Some(b) = (out as &mut [i32]).first_chunk_mut::<BLOQUE_4X4>() {
        crate::barrido_campo::a_zigzag_4x4(b);
    }
}

/// Coeficientes de un bloque 8×8 y de un 4×4.
const BLOQUE_8X8: usize = 64;
const BLOQUE_4X4: usize = 16;

/// Destino de escritura para la decodificación de bloques residuales de macrobloque.
pub struct ResidualOut<'a> {
    pub luma: &'a mut [[i32; 16]; 16],
    pub luma8: &'a mut [[i32; 64]; 4],
    pub cdc: &'a mut DcCroma,
    pub cac: &'a mut AcCroma,
    /// Total de coeficientes por bloque indexado por `iz`; debe ser cero al entrar.
    pub nnzs: &'a mut [u8; NNZ_POR_MB],
}

/// Resuelve los indicadores de `coded_block_flags` de vecinos para componentes DC.
#[inline]
#[must_use]
pub fn resolve_ndc(ndc: (Option<u16>, Option<u16>), is_intra: bool) -> (u16, u16) {
    // Vecino no disponible (`None`): condTermFlagN = 1 si el macrobloque actual es intra y 0 si
    // es inter, UIT-T H.264 08/2024, cláusula 9.3.3.1.1.9.
    let d = if is_intra { 0xFFFF } else { 0 };
    (ndc.0.unwrap_or(d), ndc.1.unwrap_or(d))
}

/// Residuo de croma de un macrobloque (cláusula 7.3.5.3): con `cbp_chroma` ≥ 1, el DC de Cb y de Cr
/// (`ctxBlockCat` 3, 4 coeficientes en 4:2:0 y 8 en 4:2:2); con `cbp_chroma` 2, los
/// `bloques_croma` AC de cada componente (`ctxBlockCat` 4), en `cac[c][blk]` (`cac` no se toca
/// si es `None` o si `cbp_chroma` < 2), con su conteo en
/// `nnzs[indice_nnz_croma(c, blk)]`. `bloques_croma` es 4 en 4:2:0 y 8 en 4:2:2.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn residuo_croma_eng(
    e: &mut Eng,
    data: &[u8],
    ctx: &mut Ctx,
    (nzc, cbf_dc): (&mut [u8; TAM_CACHE_NZC], &mut u16),
    (is_intra, nd): (bool, (u16, u16)),
    cbp_chroma: u32,
    bloques_croma: usize,
    cdc: &mut DcCroma,
    cac: Option<&mut AcCroma>,
    nnzs: &mut [u8; NNZ_POR_MB],
) {
    debug_assert!(bloques_croma == 4 || bloques_croma == BLOQUES_CROMA_MAX);
    if cbp_chroma >= 1 {
        *cdc = [[0i32; BLOQUES_CROMA_MAX]; 2];
        for (i, dc) in cdc.iter_mut().enumerate() {
            let iz = indice_nnz_croma(i, 0);
            if bloques_croma == BLOQUES_CROMA_MAX {
                residual_block_eng::<RP_CHROMA_DC, COEF_DC_CROMA_422>(
                    e, data, ctx, nzc, cbf_dc, iz, i, is_intra, nd, dc,
                );
            } else if let Some(dc4) = dc.first_chunk_mut::<4>() {
                residual_block_eng::<RP_CHROMA_DC, 4>(
                    e, data, ctx, nzc, cbf_dc, iz, i, is_intra, nd, dc4,
                );
            }
        }
    }
    if let (2, Some(cac)) = (cbp_chroma, cac) {
        for (i, plano) in cac.iter_mut().enumerate() {
            for (blk, bloque) in plano.iter_mut().enumerate().take(bloques_croma) {
                *bloque = [0i32; 16];
                let iz = indice_nnz_croma(i, blk);
                #[allow(clippy::cast_possible_truncation)]
                let count = residual_block_eng::<RP_CHROMA_AC, 16>(
                    e, data, ctx, nzc, cbf_dc, iz, i, is_intra, nd, bloque,
                ) as u8;
                nnzs[iz & (NNZ_POR_MB - 1)] = count;
            }
        }
    }
}

/// Destino del residuo de luma de un macrobloque (o de una componente en 4:4:4).
pub struct LumaOut<'a> {
    /// Bloques 4×4 en orden de barrido, sin `transform_size_8x8_flag`.
    pub luma: &'a mut [[i32; 16]; 16],
    /// Bloques 8×8 en orden de barrido, con `transform_size_8x8_flag`.
    pub luma8: &'a mut [[i32; 64]; 4],
    /// Coeficientes de cada bloque por `iz` (el de un 8×8 en sus cuatro posiciones).
    pub nnzs: &'a mut [u8; NNZ_POR_MB],
}

/// `residual_luma` de un macrobloque que no es `I_16x16` (cláusula 7.3.5.3) para la componente `COMP`:
/// los bloques 4×4 u 8×8 que marca `cbp_luma`. Solo escribe en `out` los bloques codificados; los
/// demás dejan su cuenta a 0 en `nzc`.
#[inline]
pub fn parse_luma_residual_cabac<const COMP: u8>(
    (e, data, ctx): (&mut Eng, &[u8], &mut Ctx),
    (nzc, cbf_dc): (&mut [u8; TAM_CACHE_NZC], &mut u16),
    (is_intra, nd): (bool, (u16, u16)),
    (cbp_luma, t8): (u32, bool),
    out: LumaOut<'_>,
) {
    for id8 in 0..4usize {
        if cbp_luma & (1 << id8) != 0 {
            if t8 {
                out.luma8[id8] = [0i32; 64];
                #[allow(clippy::cast_possible_truncation)]
                let n = residual_block_comp::<COMP, RP_LUMA_8X8, 64>(
                    e,
                    data,
                    ctx,
                    nzc,
                    cbf_dc,
                    id8 * 4,
                    0,
                    is_intra,
                    nd,
                    &mut out.luma8[id8],
                ) as u8;
                out.nnzs[id8 * 4..id8 * 4 + 4].fill(n);
            } else {
                out.luma[id8 * 4..id8 * 4 + 4].fill([0i32; 16]);
                for id4 in 0..4usize {
                    let iz = id8 * 4 + id4;
                    #[allow(clippy::cast_possible_truncation)]
                    let count = residual_block_comp::<COMP, RP_LUMA_4X4, 16>(
                        e,
                        data,
                        ctx,
                        nzc,
                        cbf_dc,
                        iz,
                        0,
                        is_intra,
                        nd,
                        &mut out.luma[iz],
                    ) as u8;
                    out.nnzs[iz] = count;
                }
            }
        } else {
            for k in 0..4 {
                nzc[NZC_CACHE[(id8 * 4 + k).min(NNZ_POR_MB - 1)].min(TAM_CACHE_NZC - 1)] = 0;
            }
        }
    }
}

/// Residuo de luma de un `I_16x16` (cláusula 7.3.5.3) de la componente `COMP`.
pub struct ResiduoI16 {
    /// `Intra16x16DCLevel` en orden de barrido.
    pub dc_scan: [i32; 16],
    /// `Intra16x16ACLevel` de cada bloque 4×4 en orden de trama, si `CodedBlockPatternLuma` es 15.
    pub ac: Option<[[i32; 16]; 16]>,
    /// Coeficientes AC no nulos de cada bloque 4×4 en orden de trama.
    pub totales: [u8; 16],
}

/// `residual_luma` de un `I_16x16` para la componente `COMP`: el DC y, con `cbp_luma_15`, los 16
/// bloques AC en orden de decodificación (cláusula 7.3.5.3).
#[allow(clippy::unnecessary_lazy_evaluations)]
// Evaluación perezosa a propósito: no construir 1 KB en la pila si no hay AC.
#[inline]
pub fn parse_i16_residual_cabac<const COMP: u8>(
    (e, data, ctx): (&mut Eng, &[u8], &mut Ctx),
    (nzc, cbf_dc): (&mut [u8; TAM_CACHE_NZC], &mut u16),
    nd: (u16, u16),
    cbp_luma_15: bool,
) -> ResiduoI16 {
    let mut r = ResiduoI16 {
        dc_scan: [0i32; 16],
        ac: None,
        totales: [0u8; 16],
    };
    residual_block_comp::<COMP, RP_I16_DC, 16>(
        e,
        data,
        ctx,
        nzc,
        cbf_dc,
        0,
        0,
        true,
        nd,
        &mut r.dc_scan,
    );
    for (iz, &(lbx, lby)) in LUMA_4X4_SCAN_XY.iter().enumerate() {
        let celda = (lby & 3) * 4 + (lbx & 3);
        if cbp_luma_15 {
            let mut ac = [0i32; 16];
            #[allow(clippy::cast_possible_truncation)]
            let t = residual_block_comp::<COMP, RP_I16_AC, 16>(
                e, data, ctx, nzc, cbf_dc, iz, 0, true, nd, &mut ac,
            ) as u8;
            // Se materializa solo si hay AC: un I_16x16 solo con DC no pone a cero 1 KB.
            r.ac.get_or_insert_with(|| [[0i32; 16]; 16])[celda] = ac;
            r.totales[celda] = t;
        } else {
            nzc[NZC_CACHE[iz.min(NNZ_POR_MB - 1)].min(TAM_CACHE_NZC - 1)] = 0;
        }
    }
    r
}

/// Decodifica todo el residuo de un macrobloque no-I16 en una única pasada del motor aritmético.
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
pub fn parse_mb_residual_cabac<const INTRA: bool>(
    cab: &mut crate::cabac::Cabac,
    nzc: &mut [u8; TAM_CACHE_NZC],
    cbf_dc: &mut u16,
    ndc: (Option<u16>, Option<u16>),
    cbp_luma: u32,
    cbp_chroma: u32,
    t8: bool,
    bloques_croma: usize,
    o: ResidualOut,
) {
    let is_intra = INTRA;
    let nd = resolve_ndc(ndc, INTRA);
    let (data, mut e, ctx) = cab.view();
    parse_luma_residual_cabac::<COMP_LUMA>(
        (&mut e, data, ctx),
        (nzc, cbf_dc),
        (is_intra, nd),
        (cbp_luma, t8),
        LumaOut {
            luma: o.luma,
            luma8: o.luma8,
            nnzs: o.nnzs,
        },
    );
    residuo_croma_eng(
        &mut e,
        data,
        ctx,
        (nzc, cbf_dc),
        (is_intra, nd),
        cbp_chroma,
        bloques_croma,
        o.cdc,
        Some(o.cac),
        o.nnzs,
    );
    cab.commit(e);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ec. 9-22: en 4:2:2 (`NumC8x8` 2) las posiciones 0-1 usan el contexto 0, 2-3 el 1 y 4-6 el 2;
    /// en 4:2:0 (`NumC8x8` 1), 0, 1 y 2.
    #[test]
    fn ctx_inc_dc_croma_sigue_9_22() {
        let c422: Vec<usize> = (0..7).map(|i| ctx_inc_dc_croma(i, 2)).collect();
        assert_eq!(c422, [0, 0, 1, 1, 2, 2, 2]);
        let c420: Vec<usize> = (0..3).map(|i| ctx_inc_dc_croma(i, 1)).collect();
        assert_eq!(c420, [0, 1, 2]);
    }

    #[test]
    fn resolve_ndc_intra_usa_mascara_completa_por_defecto() {
        let (a, b) = resolve_ndc((None, None), true);
        assert_eq!(a, 0xFFFF);
        assert_eq!(b, 0xFFFF);

        let (a2, b2) = resolve_ndc((Some(0x12), None), true);
        assert_eq!(a2, 0x12);
        assert_eq!(b2, 0xFFFF);
    }

    #[test]
    fn resolve_ndc_inter_usa_cero_por_defecto() {
        let (a, b) = resolve_ndc((None, None), false);
        assert_eq!(a, 0);
        assert_eq!(b, 0);

        let (a2, b2) = resolve_ndc((None, Some(0x34)), false);
        assert_eq!(a2, 0);
        assert_eq!(b2, 0x34);
    }
}
