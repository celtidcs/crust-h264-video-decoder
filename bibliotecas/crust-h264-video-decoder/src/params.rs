//! SPS/PPS parsing for Constrained Baseline.
//!
//! Parses any conformant Baseline SPS/PPS and **rejects** (never misparses or
//! panics on) profiles and tools outside Constrained Baseline.

use crate::fotograma::ChromaFormat;
use crate::grupos_corte::MapaGrupos;
use crate::DecodeError;
#[allow(unused_imports)]
use alloc::borrow::ToOwned;
#[allow(unused_imports)]
use alloc::boxed::Box;
#[allow(unused_imports)]
use alloc::format;
#[allow(unused_imports)]
use alloc::string::{String, ToString};
#[allow(unused_imports)]
use alloc::vec;
#[allow(unused_imports)]
use alloc::vec::Vec;
use crust_h264_common::muestra::{BITS_MAXIMOS, BITS_MINIMOS};
use crust_h264_common::BitReader;

/// Profiles that carry the High-profile SPS prefix (`chroma_format_idc`,
/// bit-depths, scaling matrices). Decoding their SPS with the Baseline layout
/// would shift every later field — so we reject them up front rather than
/// misparse. (Spec Table A-1 / cláusula 7.3.2.1.1.)
const HIGH_PROFILE_IDCS: &[u8] = &[100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135];

/// Upper bound on the coded frame size, in macroblocks. Above this we reject the
/// SPS rather than attempt a multi-gigabyte allocation from a hostile header.
/// (≈ 4× H.264 Level 5.2's MaxFS of 36 864 MBs — generous but finite.)
const MAX_FRAME_MBS: u64 = 36_864 * 4;

/// Default 4×4 scaling lists in zig-zag order (spec Table 7-3).
pub(crate) const DEFAULT_4X4_INTRA: [u8; 16] = [
    6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
];
pub(crate) const DEFAULT_4X4_INTER: [u8; 16] = [
    10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
];
/// Default 8×8 scaling lists in zig-zag order (spec Table 7-4).
pub(crate) const DEFAULT_8X8_INTRA: [u8; 64] = [
    6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25, 25,
    25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31,
    31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
];
pub(crate) const DEFAULT_8X8_INTER: [u8; 64] = [
    9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22, 22,
    22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27,
    27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
];

/// Listas de escalado 4×4: Y, Cb y Cr intra y luego inter (tabla 7-2, índices 0 a 5).
pub(crate) const NUM_LISTAS_4X4: usize = 6;
/// Listas de escalado 8×8 que se guardan: Y, Cb y Cr, intra e inter intercaladas (tabla 7-2, índices
/// 6 a 11). Con `chroma_format_idc` distinto de 3 solo se transmiten las dos de Y.
pub(crate) const NUM_LISTAS_8X8: usize = 6;
/// Listas 8×8 que se transmiten sin 4:4:4 (Y intra e Y inter).
const NUM_LISTAS_8X8_SIN_444: usize = 2;
/// Distancia de una lista 8×8 a la anterior del mismo tipo (intra o inter): la tabla 7-2 las intercala.
const PASO_RESPALDO_8X8: usize = 2;
/// `chroma_format_idc` de 4:4:4 (tabla 6-1).
pub(crate) const CHROMA_FORMAT_IDC_444: u32 = 3;

/// Número de listas del SPS: `(chroma_format_idc != 3) ? 8 : 12` (cláusula 7.3.2.1.1).
fn num_listas_escalado_sps(chroma_format_idc: u32) -> usize {
    NUM_LISTAS_4X4 + num_listas_8x8(chroma_format_idc)
}

/// Listas 8×8 que transmite un SPS o un PPS con la transformada 8×8 (cláusula 7.3.2.1.1 y cláusula 7.3.2.2).
fn num_listas_8x8(chroma_format_idc: u32) -> usize {
    if chroma_format_idc == CHROMA_FORMAT_IDC_444 {
        NUM_LISTAS_8X8
    } else {
        NUM_LISTAS_8X8_SIN_444
    }
}

/// Lista 4×4 por defecto (tabla 7-3): intra para 0 a 2 e inter para 3 a 5.
fn lista_4x4_por_defecto(i: usize) -> [u8; 16] {
    if i < NUM_LISTAS_4X4 / 2 {
        DEFAULT_4X4_INTRA
    } else {
        DEFAULT_4X4_INTER
    }
}

/// Lista 8×8 por defecto (tabla 7-4): las de índice par (6, 8 y 10 en la tabla 7-2) son intra.
fn lista_8x8_por_defecto(j: usize) -> [u8; 64] {
    if j % PASO_RESPALDO_8X8 == 0 {
        DEFAULT_8X8_INTRA
    } else {
        DEFAULT_8X8_INTER
    }
}

/// Regla de respaldo A para una lista 8×8 ausente (tabla 7-2): la por defecto para Y y, para Cb y Cr,
/// la lista anterior del mismo tipo, dos índices antes.
fn respaldo_8x8_a(listas: &[[u8; 64]; NUM_LISTAS_8X8], j: usize) -> [u8; 64] {
    if j < PASO_RESPALDO_8X8 {
        lista_8x8_por_defecto(j)
    } else {
        listas[j - PASO_RESPALDO_8X8]
    }
}

/// Parses a `scaling_list` of `size` coefficients (spec clause 7.3.2.1.1.1), filling
/// `out` (zig-zag order) and returning `use_default`. Consumes the exact bits so
/// the rest of the SPS/PPS stays aligned even when we ignore the weights.
fn parse_scaling_list(r: &mut BitReader, out: &mut [u8], size: usize) -> Result<bool, DecodeError> {
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    let mut use_default = false;
    for (j, slot) in out.iter_mut().enumerate().take(size) {
        if next_scale != 0 {
            let delta = r.read_se()?;
            next_scale = (last_scale + delta + 256).rem_euclid(256);
            if j == 0 && next_scale == 0 {
                use_default = true;
            }
        }
        let v = if next_scale == 0 {
            last_scale
        } else {
            next_scale
        };
        *slot = v as u8;
        last_scale = v;
    }
    Ok(use_default)
}

/// Parsed sequence parameter set fields the decoder needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sps {
    pub profile_idc: u8,
    pub level_idc: u8,
    pub seq_parameter_set_id: u32,
    pub log2_max_frame_num: u32,
    pub pic_order_cnt_type: u32,
    pub log2_max_pic_order_cnt_lsb: u32,
    /// `delta_pic_order_always_zero_flag` (only meaningful for POC type 1).
    pub delta_pic_order_always_zero: bool,
    /// PARCHE DE CONFORMIDAD: `offset_for_non_ref_pic` (POC tipo 1, cláusula 8.2.1.2).
    pub offset_for_non_ref_pic: i32,
    /// PARCHE DE CONFORMIDAD: `offset_for_top_to_bottom_field` (POC tipo 1).
    pub offset_for_top_to_bottom_field: i32,
    /// PARCHE DE CONFORMIDAD: `offset_for_ref_frame[]`, el ciclo del POC tipo 1.
    pub offset_for_ref_frame: Vec<i32>,
    /// `gaps_in_frame_num_value_allowed_flag`: when set, `frame_num` may skip
    /// values and the decoder must synthesize placeholder reference frames.
    pub gaps_in_frame_num_allowed: bool,
    /// `direct_8x8_inference_flag`: when set, B direct/skip derives one motion per
    /// 8×8 from the co-located corner 4×4 (vs per-4×4).
    pub direct_8x8_inference: bool,
    pub max_num_ref_frames: u32,
    pub pic_width_in_mbs: usize,
    /// `FrameHeightInMbs` (ec. 7-18): alto del **cuadro** en macrobloques. Una imagen de campo
    /// tiene la mitad (`PicHeightInMbs`, ec. 7-17 con `field_pic_flag` 1).
    pub pic_height_in_mbs: usize,
    /// `PicHeightInMapUnits` (`pic_height_in_map_units_minus1 + 1`), la unidad de los mapas de
    /// grupos de cortes (cláusula 8.2.2).
    pub pic_height_in_map_units: usize,
    /// `frame_mbs_only_flag`: 0 si la secuencia puede tener imágenes de campo o MBAFF.
    pub frame_mbs_only: bool,
    /// `mb_adaptive_frame_field_flag` (0 si `frame_mbs_only_flag` es 1).
    pub mb_adaptive_frame_field: bool,
    pub frame_crop_left: u32,
    pub frame_crop_right: u32,
    pub frame_crop_top: u32,
    pub frame_crop_bottom: u32,
    /// `chroma_format_idc`: 0 = monocromo (4:0:0), 1 = 4:2:0 y 2 = 4:2:2 (los que se decodifican).
    pub chroma_format_idc: u32,
    /// `BitDepthY`, 8 + `bit_depth_luma_minus8` (ecuación 7-3).
    pub bit_depth_luma: u8,
    /// `BitDepthC`, 8 + `bit_depth_chroma_minus8` (ecuación 7-5).
    pub bit_depth_chroma: u8,
    /// Sequence scaling lists in zig-zag order (six 4×4, two 8×8); `16`
    /// everywhere = flat (no weighting). High-profile only.
    pub scaling_4x4: [[u8; 16]; 6],
    pub scaling_8x8: [[u8; 64]; NUM_LISTAS_8X8],
    /// Whether custom scaling matrices are active (else flat dequant).
    pub has_scaling: bool,
    /// `qpprime_y_zero_transform_bypass_flag` (High SPS): with QP'Y == 0 the
    /// transform+quant are BYPASSED (lossless residual). The decoder refuses
    /// such macroblocks rather than silently mis-decoding them.
    pub transform_bypass: bool,
    /// `separate_colour_plane_flag` (cláusula 7.4.2.1.1): con 4:4:4, los tres planos de color se codifican
    /// por separado, cada uno como una imagen monocroma con su `colour_plane_id`.
    pub separate_colour_plane: bool,
}

/// `chroma_format_idc` de 4:2:0 (tabla 6-1).
#[cfg(test)]
const CHROMA_FORMAT_IDC_420: u32 = 1;
/// `chroma_format_idc` del monocromo 4:0:0 (tabla 6-1).
const CHROMA_FORMAT_IDC_400: u32 = 0;
/// Mayor `bit_depth_luma_minus8` y `bit_depth_chroma_minus8` (UIT-T H.264 08/2024, cláusula 7.4.2.1.1).
const PROFUNDIDAD_MENOS_8_MAX: u32 = (BITS_MAXIMOS - BITS_MINIMOS) as u32;

/// `BitDepth` = 8 + `bit_depth_*_minus8` (ecuaciones 7-3 y 7-5).
///
/// # Errors
/// `Unsupported` si `bit_depth_*_minus8` pasa de 6 (cláusula 7.4.2.1.1).
fn profundidad_de(menos_8: u32) -> Result<u8, DecodeError> {
    if menos_8 > PROFUNDIDAD_MENOS_8_MAX {
        return Err(DecodeError::Unsupported("invalid bit_depth_minus8"));
    }
    // menos_8 <= 6 tras la comprobación: la suma cabe en u8.
    Ok(BITS_MINIMOS + menos_8 as u8)
}

/// Profundidad de croma que usa el decodificador: con `ChromaArrayType` 0 (4:0:0, o 4:4:4 con los planos
/// de color separados) `BitDepthC` no se usa (UIT-T H.264 08/2024, cláusula 7.4.2.1.1, nota 5), así que vale
/// `BitDepthY`: los tres planos separados se decodifican con la profundidad de la luma. JM 19.0 hace lo mismo al
/// elegir el tamaño de la salida (`ldecod/src/parset.c` 972-975) y la croma neutra que escribe
/// (`ldecod/src/output.c` 662).
fn profundidad_croma_efectiva(chroma_array_type: u32, luma: u8, croma: u8) -> u8 {
    if chroma_array_type == CHROMA_FORMAT_IDC_400 {
        luma
    } else {
        croma
    }
}

/// `(CropUnitX, CropUnitY)` (ecuaciones 7-19 a 7-21): `1 × (2 − frame_mbs_only_flag)` en
/// monocromo y `SubWidthC × SubHeightC · (2 − frame_mbs_only_flag)` en los demás. Con planos de
/// color separados, el submuestreo de 4:4:4 es 1 × 1, igual que el de `ChromaArrayType` 0.
fn unidades_de_recorte(chroma_format_idc: u32, frame_mbs_only: bool) -> (usize, usize) {
    let (x, y) = ChromaFormat::from_idc(chroma_format_idc)
        .and_then(ChromaFormat::subsampling)
        .unwrap_or((1, 1));
    (x, y * campos_por_cuadro(frame_mbs_only))
}

/// `2 − frame_mbs_only_flag` (ec. 7-18 y 7-20): 2 si la secuencia admite campos, 1 si no.
fn campos_por_cuadro(frame_mbs_only: bool) -> usize {
    if frame_mbs_only {
        1
    } else {
        2
    }
}

impl Sps {
    /// Coded luma width/height in samples (MB grid * 16).
    pub fn coded_width(&self) -> usize {
        self.pic_width_in_mbs * 16
    }
    pub fn coded_height(&self) -> usize {
        self.pic_height_in_mbs * 16
    }

    /// Formato de croma (tabla 6-1).
    pub fn chroma_format(&self) -> ChromaFormat {
        ChromaFormat::from_idc(self.chroma_format_idc).unwrap_or(ChromaFormat::Yuv420)
    }

    /// `ChromaArrayType` (cláusula 7.4.2.1.1): 0 con `separate_colour_plane_flag` y, si no,
    /// `chroma_format_idc`.
    pub fn chroma_array_type(&self) -> u8 {
        #[allow(clippy::cast_possible_truncation)]
        {
            tipo_de_croma(self.chroma_format_idc, self.separate_colour_plane) as u8
        }
    }

    /// `BitDepthY` y `BitDepthC`.
    pub(crate) fn profundidades(&self) -> crate::muestra_dec::ProfundidadesSps {
        crate::muestra_dec::ProfundidadesSps {
            luma: self.bit_depth_luma,
            croma: self.bit_depth_chroma,
        }
    }

    /// `2 − frame_mbs_only_flag` (ec. 7-18 y 7-20): campos por cuadro de la secuencia.
    pub(crate) fn campos_por_cuadro(&self) -> usize {
        campos_por_cuadro(self.frame_mbs_only)
    }

    /// `(CropUnitX, CropUnitY)` en muestras de luma del cuadro (ecuaciones 7-19 a 7-21).
    pub fn crop_units(&self) -> (usize, usize) {
        unidades_de_recorte(self.chroma_format_idc, self.frame_mbs_only)
    }

    /// Displayed luma width after cropping.
    pub fn display_width(&self) -> usize {
        self.coded_width()
            - self.crop_units().0 * (self.frame_crop_left + self.frame_crop_right) as usize
    }
    /// Displayed luma height after cropping (frame-only).
    pub fn display_height(&self) -> usize {
        self.coded_height()
            - self.crop_units().1 * (self.frame_crop_top + self.frame_crop_bottom) as usize
    }

    /// Parses an SPS RBSP (emulation bytes already removed). Rejects anything
    /// outside Constrained Baseline cleanly; never panics.
    pub fn parse(rbsp: &[u8]) -> Result<Self, DecodeError> {
        let mut r = BitReader::new(rbsp);
        let profile_idc = r.read_bits(8)? as u8;
        let _constraints = r.read_bits(8)?;
        let level_idc = r.read_bits(8)? as u8;
        let seq_parameter_set_id = r.read_ue()?;
        // High/Main-prefix profiles add chroma_format_idc, bit-depths, and the
        // sequence scaling matrices here (spec clause 7.3.2.1.1, after seq_parameter_set_id).
        // Parse the 4:2:0 / 8-bit subset; reject the rest cleanly.
        let mut chroma_format_idc = 1u32;
        let mut separate_colour_plane = false;
        let mut transform_bypass = false;
        let mut scaling_4x4 = [[16u8; 16]; 6];
        let mut scaling_8x8 = [[16u8; 64]; NUM_LISTAS_8X8];
        let mut has_scaling = false;
        let mut bit_depth_luma = BITS_MINIMOS;
        let mut bit_depth_chroma = BITS_MINIMOS;
        if HIGH_PROFILE_IDCS.contains(&profile_idc) {
            chroma_format_idc = r.read_ue()?;
            if chroma_format_idc > CHROMA_FORMAT_IDC_444 {
                // cláusula 7.4.2.1.1: chroma_format_idc va de 0 a 3.
                return Err(DecodeError::Unsupported("invalid chroma_format_idc"));
            }
            if chroma_format_idc == CHROMA_FORMAT_IDC_444 {
                separate_colour_plane = r.read_bit()?;
            }
            bit_depth_luma = profundidad_de(r.read_ue()?)?;
            bit_depth_chroma = profundidad_de(r.read_ue()?)?;
            transform_bypass = r.read_bit()?;
            if r.read_bit()? {
                // seq_scaling_matrix_present_flag: seis listas 4×4 y dos 8×8, o seis 8×8 con
                // chroma_format_idc 3, con la regla de respaldo A para las ausentes
                // (UIT-T H.264 08/2024, cláusula 7.3.2.1.1, tabla 7-2 y cláusula 7.4.2.1.1).
                has_scaling = true;
                for i in 0..num_listas_escalado_sps(chroma_format_idc) {
                    let present = r.read_bit()?;
                    if i < NUM_LISTAS_4X4 {
                        if present {
                            let dflt = parse_scaling_list(&mut r, &mut scaling_4x4[i], 16)?;
                            if dflt {
                                scaling_4x4[i] = lista_4x4_por_defecto(i);
                            }
                        } else {
                            scaling_4x4[i] = match i {
                                0 | 3 => lista_4x4_por_defecto(i),
                                // Regla de respaldo A (tabla 7-2): la lista anterior.
                                // En esta rama i está en {1, 2, 4, 5}, así que i - 1 está en rango.
                                _ => scaling_4x4[i - 1],
                            };
                        }
                    } else {
                        let j = i - NUM_LISTAS_4X4;
                        if present {
                            if parse_scaling_list(&mut r, &mut scaling_8x8[j], 64)? {
                                scaling_8x8[j] = lista_8x8_por_defecto(j);
                            }
                        } else {
                            scaling_8x8[j] = respaldo_8x8_a(&scaling_8x8, j);
                        }
                    }
                }
            }
        }
        // CBP/Baseline: no chroma_format_idc / scaling-list section.
        // Spec cláusula 7.4.2.1.1: log2_max_frame_num_minus4 ∈ [0,12] → log2_max_frame_num ≤ 16.
        // Reject anything larger: an attacker-inflated value makes MaxFrameNum = 1<<n
        // billions, which would drive the frame-num-gap loop unbounded.
        let log2_max_frame_num = r.read_ue()? + 4;
        if log2_max_frame_num > 16 {
            return Err(DecodeError::Unsupported("invalid log2_max_frame_num"));
        }
        let pic_order_cnt_type = r.read_ue()?;
        let mut log2_max_pic_order_cnt_lsb = 0;
        let mut delta_pic_order_always_zero = false;
        let mut offset_for_non_ref_pic = 0i32;
        let mut offset_for_top_to_bottom_field = 0i32;
        let mut offset_for_ref_frame = Vec::new();
        if pic_order_cnt_type == 0 {
            log2_max_pic_order_cnt_lsb = r.read_ue()? + 4;
            if log2_max_pic_order_cnt_lsb > 16 {
                return Err(DecodeError::Unsupported(
                    "invalid log2_max_pic_order_cnt_lsb",
                ));
            }
        } else if pic_order_cnt_type == 1 {
            // PARCHE DE CONFORMIDAD: el ciclo se conserva para derivar el POC tipo 1
            // según cláusula 8.2.1.2 (antes se aproximaba con frame_num y desordenaba la salida
            // cuando frame_num daba la vuelta).
            delta_pic_order_always_zero = r.read_bit()?;
            offset_for_non_ref_pic = r.read_se()?;
            offset_for_top_to_bottom_field = r.read_se()?;
            let n = r.read_ue()?;
            if n > 255 {
                return Err(DecodeError::Unsupported("oversized poc cycle"));
            }
            for _ in 0..n {
                offset_for_ref_frame.push(r.read_se()?);
            }
        } else if pic_order_cnt_type != 2 {
            return Err(DecodeError::Unsupported("invalid pic_order_cnt_type"));
        }
        let max_num_ref_frames = r.read_ue()?;
        let gaps_in_frame_num_allowed = r.read_bit()?;
        let pic_width_in_mbs = (r.read_ue()? as u64 + 1) as usize;
        let pic_height_in_map_units = (r.read_ue()? as u64 + 1) as usize;
        let frame_mbs_only_flag = r.read_bit()?;
        let mb_adaptive_frame_field_flag = !frame_mbs_only_flag && r.read_bit()?;
        // ec. 7-18: FrameHeightInMbs = (2 − frame_mbs_only_flag) · PicHeightInMapUnits.
        let pic_height_in_mbs = pic_height_in_map_units * campos_por_cuadro(frame_mbs_only_flag);
        // Guard against a hostile SPS demanding a giant allocation.
        if (pic_width_in_mbs as u64) * (pic_height_in_mbs as u64) > MAX_FRAME_MBS {
            return Err(DecodeError::Unsupported("frame too large"));
        }
        let direct_8x8_inference = r.read_bit()?;
        // cláusula 7.4.2.1.1: con frame_mbs_only_flag 0, direct_8x8_inference_flag debe valer 1.
        if !frame_mbs_only_flag && !direct_8x8_inference {
            return Err(DecodeError::Unsupported(
                "direct_8x8_inference_flag 0 with frame_mbs_only_flag 0",
            ));
        }
        let cropping = r.read_bit()?;
        let (mut cl, mut cr, mut ct, mut cb) = (0, 0, 0, 0);
        if cropping {
            cl = r.read_ue()?;
            cr = r.read_ue()?;
            ct = r.read_ue()?;
            cb = r.read_ue()?;
            // Reject crop windows that exceed the coded frame (would underflow
            // the display-size subtraction in into_frame / display_*).
            // PARCHE DE ROBUSTEZ: sumas en u64; en u32 un flujo hostil podía dar la
            // vuelta (overflow-checks desactivado en release) y saltarse esta barrera.
            let ancho = (pic_width_in_mbs as u64) * 16;
            let alto = (pic_height_in_mbs as u64) * 16;
            let (ux, uy) = unidades_de_recorte(chroma_format_idc, frame_mbs_only_flag);
            if (u64::from(cl) + u64::from(cr)) * ux as u64 >= ancho
                || (u64::from(ct) + u64::from(cb)) * uy as u64 >= alto
            {
                return Err(DecodeError::Unsupported("crop exceeds frame"));
            }
        }
        // vui_parameters_present_flag and trailing bits ignored.
        Ok(Self {
            profile_idc,
            level_idc,
            seq_parameter_set_id,
            log2_max_frame_num,
            pic_order_cnt_type,
            log2_max_pic_order_cnt_lsb,
            delta_pic_order_always_zero,
            offset_for_non_ref_pic,
            offset_for_top_to_bottom_field,
            offset_for_ref_frame,
            gaps_in_frame_num_allowed,
            direct_8x8_inference,
            max_num_ref_frames,
            pic_width_in_mbs,
            pic_height_in_mbs,
            pic_height_in_map_units,
            frame_mbs_only: frame_mbs_only_flag,
            mb_adaptive_frame_field: mb_adaptive_frame_field_flag,
            frame_crop_left: cl,
            frame_crop_right: cr,
            frame_crop_top: ct,
            frame_crop_bottom: cb,
            chroma_format_idc,
            bit_depth_luma,
            bit_depth_chroma: profundidad_croma_efectiva(
                tipo_de_croma(chroma_format_idc, separate_colour_plane),
                bit_depth_luma,
                bit_depth_chroma,
            ),
            scaling_4x4,
            scaling_8x8,
            has_scaling,
            transform_bypass,
            separate_colour_plane,
        })
    }
}

/// `ChromaArrayType` (cláusula 7.4.2.1.1): 0 con los planos de color separados y, si no, `chroma_format_idc`.
fn tipo_de_croma(chroma_format_idc: u32, separate_colour_plane: bool) -> u32 {
    if separate_colour_plane {
        u32::from(crate::constantes::CHROMA_ARRAY_TYPE_MONOCROMO)
    } else {
        chroma_format_idc
    }
}

/// Parsed picture parameter set fields the decoder needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pps {
    pub pic_parameter_set_id: u32,
    pub seq_parameter_set_id: u32,
    pub entropy_coding_mode_flag: bool,
    /// `bottom_field_pic_order_in_frame_present_flag` (a.k.a. pic_order_present):
    /// when set, slice headers carry an extra `delta_pic_order_cnt` value.
    pub bottom_field_pic_order_present: bool,
    pub num_ref_idx_l0_default: u32,
    pub num_ref_idx_l1_default: u32,
    pub weighted_pred: bool,
    pub weighted_bipred_idc: u8,
    pub pic_init_qp: i32,
    /// `26 + pic_init_qs_minus26` (cláusula 7.4.2.2): base de `QSY` en los cortes SP y SI (ec. 7-33).
    pub pic_init_qs: i32,
    /// Signed offset applied when mapping luma QP to chroma QP (clause 8.5.8).
    pub chroma_qp_index_offset: i32,
    pub deblocking_filter_control_present_flag: bool,
    pub constrained_intra_pred_flag: bool,
    pub redundant_pic_cnt_present_flag: bool,
    /// `transform_8x8_mode_flag` (High PPS extension): when set, macroblocks may
    /// signal `transform_size_8x8_flag` to use the 8×8 transform.
    pub transform_8x8_mode_flag: bool,
    /// `second_chroma_qp_index_offset` (High PPS extension) — the Cr QP offset;
    /// defaults to `chroma_qp_index_offset` (the Cb offset) when absent.
    pub second_chroma_qp_index_offset: i32,
    /// `pic_scaling_matrix_present_flag`: per-picture scaling lists overriding
    /// the SPS ones (fall-back rule B). When false the SPS lists apply.
    pub pic_scaling_matrix_present: bool,
    /// Parsed PPS scaling lists (zig-zag order) and per-list present flags. Only
    /// meaningful when `pic_scaling_matrix_present`; absent lists resolve against
    /// the SPS at slice time.
    pub scaling_4x4: [[u8; 16]; 6],
    pub scaling_8x8: [[u8; 64]; NUM_LISTAS_8X8],
    pub scaling_present_4x4: [bool; 6],
    pub scaling_present_8x8: [bool; NUM_LISTAS_8X8],
    /// Reparto de los macrobloques en grupos de cortes (FMO, cláusula 7.3.2.2); [`MapaGrupos::Unico`]
    /// cuando `num_slice_groups_minus1` es 0.
    pub(crate) grupos_corte: MapaGrupos,
}

impl Pps {
    /// Parses a PPS RBSP, incluida la descripción de FMO (cláusula 7.3.2.2); never panics.
    ///
    /// `chroma_format_idc_de_sps` da el `chroma_format_idc` del SPS con el identificador que cite el
    /// PPS: con 4:4:4 el PPS transmite seis listas de escalado 8×8 en lugar de dos (cláusula 7.3.2.2). Si ese
    /// SPS no se conoce todavía, debe devolver 1 (4:2:0), que es lo que se supone.
    pub fn parse(
        rbsp: &[u8],
        chroma_format_idc_de_sps: impl Fn(u32) -> u32,
    ) -> Result<Self, DecodeError> {
        let mut r = BitReader::new(rbsp);
        let pic_parameter_set_id = r.read_ue()?;
        let seq_parameter_set_id = r.read_ue()?;
        let entropy_coding_mode_flag = r.read_bit()?;
        let bottom_field_pic_order_present = r.read_bit()?;
        let num_slice_groups_minus1 = r.read_ue()?;
        // FMO: descripción del mapa de grupos de cortes (cláusula 7.3.2.2), validada al leerla.
        let grupos_corte = MapaGrupos::leer(&mut r, num_slice_groups_minus1)?;
        let num_ref_idx_l0_default = r.read_ue()? + 1;
        let num_ref_idx_l1_default = r.read_ue()? + 1;
        let weighted_pred = r.read_bit()?;
        let weighted_bipred_idc = r.read_bits(2)? as u8;
        let pic_init_qp = crate::constantes::QP_BASE_PPS + r.read_se()?;
        let pic_init_qs = crate::constantes::QP_BASE_PPS + r.read_se()?;
        let chroma_qp_index_offset = r.read_se()?;
        let deblocking_filter_control_present_flag = r.read_bit()?;
        let constrained_intra_pred_flag = r.read_bit()?;
        let redundant_pic_cnt_present_flag = r.read_bit()?;
        // High-profile PPS extension (present iff there is more RBSP data).
        let mut transform_8x8_mode_flag = false;
        let mut second_chroma_qp_index_offset = chroma_qp_index_offset;
        let mut pic_scaling_matrix_present = false;
        let mut scaling_4x4 = [[16u8; 16]; 6];
        let mut scaling_8x8 = [[16u8; 64]; NUM_LISTAS_8X8];
        let mut scaling_present_4x4 = [false; 6];
        let mut scaling_present_8x8 = [false; NUM_LISTAS_8X8];
        if r.more_rbsp_data() {
            transform_8x8_mode_flag = r.read_bit()?;
            if r.read_bit()? {
                // pic_scaling_matrix_present_flag: 6 4×4 lists + (2 8×8 when the
                // 8×8 transform is enabled, for 4:2:0). Absent lists resolve via
                // fall-back rule B against the SPS at slice time.
                pic_scaling_matrix_present = true;
                // 6 + ((chroma_format_idc != 3) ? 2 : 6) * transform_8x8_mode_flag (cláusula 7.3.2.2).
                let n = NUM_LISTAS_4X4
                    + if transform_8x8_mode_flag {
                        num_listas_8x8(chroma_format_idc_de_sps(seq_parameter_set_id))
                    } else {
                        0
                    };
                for i in 0..n {
                    let present = r.read_bit()?;
                    if i < NUM_LISTAS_4X4 {
                        scaling_present_4x4[i] = present;
                        if present && parse_scaling_list(&mut r, &mut scaling_4x4[i], 16)? {
                            scaling_4x4[i] = lista_4x4_por_defecto(i);
                        }
                    } else {
                        let j = i - NUM_LISTAS_4X4;
                        scaling_present_8x8[j] = present;
                        if present && parse_scaling_list(&mut r, &mut scaling_8x8[j], 64)? {
                            scaling_8x8[j] = lista_8x8_por_defecto(j);
                        }
                    }
                }
            }
            second_chroma_qp_index_offset = r.read_se()?;
        }
        Ok(Self {
            pic_parameter_set_id,
            seq_parameter_set_id,
            entropy_coding_mode_flag,
            bottom_field_pic_order_present,
            num_ref_idx_l0_default,
            num_ref_idx_l1_default,
            weighted_pred,
            weighted_bipred_idc,
            pic_init_qp,
            pic_init_qs,
            chroma_qp_index_offset,
            deblocking_filter_control_present_flag,
            constrained_intra_pred_flag,
            redundant_pic_cnt_present_flag,
            transform_8x8_mode_flag,
            second_chroma_qp_index_offset,
            pic_scaling_matrix_present,
            scaling_4x4,
            scaling_8x8,
            scaling_present_4x4,
            scaling_present_8x8,
            grupos_corte,
        })
    }
}

/// Alta profundidad (a) y (h): profundidades del SPS.
#[cfg(test)]
mod profundidad_tests {
    use super::*;

    #[test]
    fn bit_depth_minus8_va_de_0_a_6() {
        assert_eq!(profundidad_de(0), Ok(8));
        assert_eq!(profundidad_de(2), Ok(10));
        assert_eq!(profundidad_de(6), Ok(14));
        assert_eq!(
            profundidad_de(7),
            Err(DecodeError::Unsupported("invalid bit_depth_minus8"))
        );
        assert!(profundidad_de(u32::MAX).is_err());
    }

    #[test]
    fn en_monocromo_la_croma_sigue_a_la_luma() {
        assert_eq!(profundidad_croma_efectiva(CHROMA_FORMAT_IDC_400, 8, 10), 8);
        assert_eq!(profundidad_croma_efectiva(CHROMA_FORMAT_IDC_400, 10, 8), 10);
        assert_eq!(profundidad_croma_efectiva(CHROMA_FORMAT_IDC_420, 9, 10), 10);
    }
}

#[cfg(test)]
mod campos_tests {
    //! SPS con `frame_mbs_only_flag` 0 (UIT-T H.264, cláusula 7.3.2.1.1 y cláusula 7.4.2.1.1, ec. 7-18 a 7-21).
    use super::*;
    use crust_h264_common::BitWriter;

    /// SPS Main 4:2:0 de 2 × 3 unidades de mapa, con recorte inferior de 1 unidad.
    fn sps(frame_mbs_only: bool, mbaff: bool, direct_8x8: bool) -> Result<Sps, DecodeError> {
        let mut w = BitWriter::new();
        w.write_bits(77, 8); // Main
        w.write_bits(0, 8);
        w.write_bits(30, 8);
        w.write_ue(0); // sps_id
        w.write_ue(0); // log2_max_frame_num_minus4
        w.write_ue(2); // pic_order_cnt_type
        w.write_ue(1); // max_num_ref_frames
        w.write_bit(false); // gaps
        w.write_ue(1); // pic_width_in_mbs_minus1 -> 2
        w.write_ue(2); // pic_height_in_map_units_minus1 -> 3
        w.write_bit(frame_mbs_only);
        if !frame_mbs_only {
            w.write_bit(mbaff);
        }
        w.write_bit(direct_8x8);
        w.write_bit(true); // frame_cropping_flag
        w.write_ue(0);
        w.write_ue(0);
        w.write_ue(0);
        w.write_ue(1); // frame_crop_bottom_offset
        w.write_bit(false); // vui
        w.rbsp_trailing_bits();
        Sps::parse(&w.into_bytes())
    }

    #[test]
    fn con_campos_el_cuadro_tiene_el_doble_de_unidades_de_mapa() {
        // ec. 7-18: FrameHeightInMbs = (2 − frame_mbs_only_flag) · PicHeightInMapUnits.
        let s = sps(false, false, true).expect("SPS con campos");
        assert_eq!((s.pic_height_in_map_units, s.pic_height_in_mbs), (3, 6));
        assert!(!s.frame_mbs_only && !s.mb_adaptive_frame_field);
        let p = sps(true, false, true).expect("SPS de cuadros");
        assert_eq!((p.pic_height_in_map_units, p.pic_height_in_mbs), (3, 3));
    }

    #[test]
    fn con_campos_la_unidad_vertical_de_recorte_se_duplica() {
        // ec. 7-21 en 4:2:0: CropUnitY = SubHeightC · (2 − frame_mbs_only_flag) = 2 · 2.
        assert_eq!(
            sps(false, false, true).expect("campos").crop_units(),
            (2, 4)
        );
        assert_eq!(
            sps(true, false, true).expect("cuadros").crop_units(),
            (2, 2)
        );
        // ec. 7-19 y 7-20 en monocromo: CropUnitY = 2 − frame_mbs_only_flag.
        assert_eq!(unidades_de_recorte(CHROMA_FORMAT_IDC_400, false), (1, 2));
        assert_eq!(unidades_de_recorte(CHROMA_FORMAT_IDC_400, true), (1, 1));
    }

    #[test]
    fn mbaff_se_acepta_y_se_anota() {
        // cláusula 7.4.2.1.1: mb_adaptive_frame_field_flag solo se lee con frame_mbs_only_flag 0.
        assert!(
            sps(false, true, true)
                .expect("MBAFF")
                .mb_adaptive_frame_field
        );
        assert!(
            !sps(false, false, true)
                .expect("PAFF")
                .mb_adaptive_frame_field
        );
        assert!(
            !sps(true, true, true)
                .expect("cuadros")
                .mb_adaptive_frame_field
        );
    }

    #[test]
    fn campos_sin_direct_8x8_inference_se_rechazan() {
        // cláusula 7.4.2.1.1: con frame_mbs_only_flag 0, direct_8x8_inference_flag debe valer 1.
        assert_eq!(
            sps(false, false, false).map(|_| ()),
            Err(DecodeError::Unsupported(
                "direct_8x8_inference_flag 0 with frame_mbs_only_flag 0"
            ))
        );
        assert!(sps(true, false, false).is_ok());
    }
}
