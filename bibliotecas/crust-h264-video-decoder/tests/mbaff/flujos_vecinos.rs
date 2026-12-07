//! Flujos sintéticos MBAFF con la columna izquierda en un par de otro modo (UIT-T H.264
//! 08/2024, tabla 6-4): la DC de croma con la izquierda disponible solo en parte (cláusula 8.3.4) y los
//! contextos de `coded_block_flag` de cada fila de bloques (cláusula 9.3.3.1.1.9).
//!
//! Los dos casos se escriben en 4:2:0 y en 4:2:2: en 4:2:2 la croma tiene cuatro filas de bloques
//! 4×4 (`MbHeightC` = 16, tabla 6-1) y la tabla 6-4 reparte dos en cada macrobloque del par
//! izquierdo.

use super::entropia::{
    cabac_intra_chroma_pred_mode, cabac_mb_field_decoding, cabac_mb_qp_delta, cabac_mb_type_i16,
    ctx, Codificador, MODELO_I,
};
use super::flujos::{
    anadir_nal, cab_base, cabecera_corte_cabac, construir_pps_mbaff, construir_sps_mbaff_croma,
    escribir_cabecera_corte, Entropia, TipoCorte, CROMA_420, CROMA_422, MB_I_PCM, MB_P_I_NXN,
    MB_P_I_PCM, MB_P_L0_16X16, MODO_CROMA_DC, NAL_CORTE_REF, NAL_IDR, NAL_PPS, NAL_SPS,
    PERFIL_HIGH_422, PERFIL_MAIN, PIC_INIT_QP,
};
use crust_h264_common::cavlc;
use crust_h264_common::BitWriter;

/// Lado de un macrobloque de luma y ancho de su croma en 4:2:0 y 4:2:2 (tabla 6-1).
pub const LADO_LUMA: usize = 16;
pub const ANCHO_CROMA: usize = 8;
/// Lado de un bloque 4×4.
pub const LADO_BLOQUE: usize = 4;
/// Valor de una muestra sin vecinos de 8 bits: `1 << (BitDepth - 1)` (8-135 y otras).
pub const SIN_VECINOS: u8 = 128;

/// Formato de croma de un flujo: `chroma_format_idc`, `profile_idc` que lo admite con MBAFF y
/// `MbHeightC` (tabla 6-1).
#[derive(Clone, Copy, Debug)]
pub struct FormatoCroma {
    pub idc: u32,
    pub perfil: u32,
    pub alto_mb: usize,
}

/// 4:2:0 en Main (cláusula A.2.2): `MbHeightC` = 8.
pub const F420: FormatoCroma = FormatoCroma {
    idc: CROMA_420,
    perfil: PERFIL_MAIN,
    alto_mb: 8,
};

/// 4:2:2 en High 4:2:2 (cláusula A.2.6): `MbHeightC` = 16.
pub const F422: FormatoCroma = FormatoCroma {
    idc: CROMA_422,
    perfil: PERFIL_HIGH_422,
    alto_mb: 16,
};

impl FormatoCroma {
    /// Muestras de cada plano de croma de un macrobloque.
    fn muestras_croma(self) -> usize {
        ANCHO_CROMA * self.alto_mb
    }

    /// Filas de bloques 4×4 de croma de un macrobloque.
    pub fn filas_bloques(self) -> usize {
        self.alto_mb / LADO_BLOQUE
    }
}

/// Muestras de un `I_PCM` de 8 bits.
struct Pcm {
    y: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
}

impl Pcm {
    fn uniforme(formato: FormatoCroma, (y, cb, cr): (u8, u8, u8)) -> Self {
        Self {
            y: vec![y; LADO_LUMA * LADO_LUMA],
            cb: vec![cb; formato.muestras_croma()],
            cr: vec![cr; formato.muestras_croma()],
        }
    }

    /// Luma uniforme y croma por filas: `(Cb, Cr)` de cada fila.
    fn croma_por_filas(formato: FormatoCroma, y: u8, croma: impl Fn(usize) -> (u8, u8)) -> Self {
        let filas = |plano: fn((u8, u8)) -> u8| {
            (0..formato.muestras_croma())
                .map(|i| plano(croma(i / ANCHO_CROMA)))
                .collect()
        };
        Self {
            y: vec![y; LADO_LUMA * LADO_LUMA],
            cb: filas(|c| c.0),
            cr: filas(|c| c.1),
        }
    }

    /// `pcm_alignment_zero_bit` y las muestras (cláusula 7.3.5).
    fn escribir(&self, w: &mut BitWriter) {
        w.align_zero();
        w.write_aligned_bytes(&self.y);
        w.write_aligned_bytes(&self.cb);
        w.write_aligned_bytes(&self.cr);
    }
}

// ============================================================================
// H3: DC de croma con la columna izquierda en parte disponible
// ============================================================================

/// `(Y, Cb, Cr)` uniformes de F0 (IDR): el MB superior del par 0, el inferior y el par 1.
pub const H3_F0_MB0: (u8, u8, u8) = (50, 128, 128);
pub const H3_F0_MB1: (u8, u8, u8) = (70, 100, 150);
pub const H3_F0_PAR1: (u8, u8, u8) = (128, 128, 128);
/// Luma del `I_PCM` superior del par 0 en F1.
pub const H3_F1_LUMA_MB0: u8 = 90;

/// Croma `(Cb, Cr)` de la fila `fila` del `I_PCM` superior del par 0 en F1: rampas de paso 10
/// para que cada fila de bloques y cada campo den una DC distinta.
#[must_use]
pub fn h3_croma_mb0(fila: usize) -> (u8, u8) {
    /// Cb de la fila 0, Cr de la fila 0 y paso entre filas.
    const CB_0: usize = 30;
    const CR_0: usize = 230;
    const PASO: usize = 10;
    let a_u8 = |v: usize| u8::try_from(v).expect("croma de 8 bits");
    (a_u8(CB_0 + PASO * fila), a_u8(CR_0 - PASO * fila))
}

/// **H3** (`32×32`, 2 × 1 pares, CAVLC, `constrained_intra_pred_flag` 1, sin filtro):
/// - F0 (IDR): todo `I_PCM` en pares de cuadro, con [`H3_F0_MB0`], [`H3_F0_MB1`] y
///   [`H3_F0_PAR1`].
/// - F1 (P): par 0 de cuadro con el superior `I_PCM` (luma [`H3_F1_LUMA_MB0`], croma
///   [`h3_croma_mb0`]) y el inferior `P_L0_16x16` de vector cero (inter: copia F0); par 1 de campo
///   con dos `I_4x4` en DC, croma DC y sin residuo.
#[must_use]
pub fn flujo_h3_dc_croma_izquierda_mixta(formato: FormatoCroma) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps_mbaff_croma(formato.perfil, formato.idc, 1, 2, 1),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(Entropia::Cavlc, false, 1, false, 0, true, false),
    );

    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, &cab_base(TipoCorte::Idr, Entropia::Cavlc));
    for (sup, inf) in [(H3_F0_MB0, H3_F0_MB1), (H3_F0_PAR1, H3_F0_PAR1)] {
        w.write_bit(false); // mb_field_decoding_flag: par de cuadro
        for mb in [sup, inf] {
            w.write_ue(MB_I_PCM);
            Pcm::uniforme(formato, mb).escribir(&mut w);
        }
    }
    w.rbsp_trailing_bits();
    anadir_nal(&mut f, NAL_IDR, &w.into_bytes());

    let mut c1 = cab_base(TipoCorte::PRef, Entropia::Cavlc);
    c1.frame_num = 1;
    c1.poc_lsb = 2;
    let mut w = BitWriter::new();
    escribir_cabecera_corte(&mut w, &c1);
    w.write_ue(0); // mb_skip_run
    w.write_bit(false); // par 0 de cuadro
    w.write_ue(MB_P_I_PCM);
    Pcm::croma_por_filas(formato, H3_F1_LUMA_MB0, h3_croma_mb0).escribir(&mut w);
    w.write_ue(0);
    w.write_ue(MB_P_L0_16X16); // una referencia y MB de cuadro: sin ref_idx_l0
    w.write_se(0); // mvd_l0 x
    w.write_se(0); // mvd_l0 y
    cavlc::write_cbp_inter(&mut w, 0);
    for superior in [true, false] {
        w.write_ue(0);
        if superior {
            w.write_bit(true); // par 1 de campo
        }
        w.write_ue(MB_P_I_NXN);
        // Todos los modos predichos son DC: A es el I_PCM (2, cláusula 8.3.1.1) o el P (inter con
        // CIP) o está dentro del MB; B no está disponible.
        for _ in 0..16 {
            w.write_bit(true); // prev_intra4x4_pred_mode_flag
        }
        w.write_ue(MODO_CROMA_DC);
        cavlc::write_cbp_intra(&mut w, 0);
    }
    w.rbsp_trailing_bits();
    anadir_nal(&mut f, NAL_CORTE_REF, &w.into_bytes());
    f
}

// ============================================================================
// H4: contextos de coded_block_flag con la izquierda en un par de otro modo
// ============================================================================

/// Modo de cada par de **H4**, de izquierda a derecha (`true` = campo): cuadro, campo, cuadro.
/// El par 1 tiene a su izquierda un par de cuadro y el par 2, uno de campo.
pub const H4_PARES_CAMPO: [bool; 3] = [false, true, false];
/// Macrobloques de **H4** (dos por par).
pub const H4_MBS: usize = 2 * H4_PARES_CAMPO.len();

/// Si el bloque 4×4 de luma `(bx, by)` del macrobloque `mb` lleva coeficiente en **H4**: un
/// patrón fijo que reparte bloques con y sin coeficiente, distinto en cada fila de bloques y en
/// cada macrobloque.
#[must_use]
pub fn h4_luma_codificado(mb: usize, (bx, by): (usize, usize)) -> bool {
    (mb * 5 + bx * 3 + by * 7) % 4 < 2
}

/// Lo mismo para el bloque 4×4 de croma `(bx, by)` de la componente `comp` (0 Cb, 1 Cr).
#[must_use]
pub fn h4_croma_codificado(mb: usize, comp: usize, (bx, by): (usize, usize)) -> bool {
    (mb * 3 + comp * 5 + bx * 2 + by * 7) % 4 < 2
}

/// Fila de la imagen de la fila `k` del macrobloque `mb` de una fila de pares MBAFF con
/// `alto_mb` filas por macrobloque: el de cuadro ocupa las filas seguidas de su mitad del par y
/// el de campo, las de su paridad (cláusula 6.4.1 y 8-129).
#[must_use]
pub fn h4_fila_imagen(mb: usize, k: usize, alto_mb: usize) -> usize {
    let inferior = mb % 2;
    if H4_PARES_CAMPO[mb / 2] {
        2 * k + inferior
    } else {
        alto_mb * inferior + k
    }
}

/// Macrobloque del par `par` y fila dentro de él que contienen la fila `y` de la imagen (la
/// inversa de [`h4_fila_imagen`]).
fn h4_mb_de_fila(par: usize, y: usize, alto_mb: usize) -> (usize, usize) {
    if H4_PARES_CAMPO[par] {
        (2 * par + y % 2, y / 2)
    } else {
        (2 * par + y / alto_mb, y % alto_mb)
    }
}

/// `ctxIdxBlockCatOffset` y bases de una categoría de bloque (tabla 9-40;
/// `ctxIdxOffset` de la tabla 9-34: 85 para `coded_block_flag` y 227 para
/// `coeff_abs_level_minus1`).
struct Categoria {
    cbf: usize,
    mapa: usize,
    nivel: usize,
}

/// `ctxIdxOffset` de `coded_block_flag` con `ctxBlockCat` < 5 (tabla 9-34).
const CTX_CBF: usize = 85;
/// `Intra16x16DCLevel` (`ctxBlockCat` 0).
const CAT_DC_I16: usize = CTX_CBF;
/// `Intra16x16ACLevel` (`ctxBlockCat` 1).
const CAT_AC_I16: Categoria = Categoria {
    cbf: CTX_CBF + 4,
    mapa: 15,
    nivel: ctx::ONE_BASE + 10,
};
/// `ChromaDCLevel` (`ctxBlockCat` 3).
const CAT_DC_CROMA: usize = CTX_CBF + 12;
/// `ChromaACLevel` (`ctxBlockCat` 4).
const CAT_AC_CROMA: Categoria = Categoria {
    cbf: CTX_CBF + 16,
    mapa: 47,
    nivel: ctx::ONE_BASE + 39,
};
/// `ctxIdxInc` del primer `coeff_abs_level_minus1` de un bloque: `numDecodAbsLevelGt1` = 0 y
/// `numDecodAbsLevelEq1` = 0 dan Min(4, 1 + 0) = 1 (cláusula 9.3.3.1.3).
const INC_PRIMER_NIVEL: usize = 1;
/// `Intra_16x16_DC` (`Intra16x16PredMode` 2, tabla 8-4) y `CodedBlockPatternChroma` 2.
const I16_MODO_DC: u32 = 2;
const CBP_CROMA_AC: u32 = 2;

/// Bloque de 15 coeficientes de **H4**: `coded_block_flag` con `ctxIdxInc` `inc` y, si lleva
/// coeficiente, un solo nivel +1 en la primera posición del barrido (significant y last en el
/// índice 0, `coeff_abs_level_minus1` 0 y signo positivo, cláusula 7.3.5.3.3 y cláusula 9.3.3.1.3). Los
/// macrobloques de campo usan los bancos de significación de campo (tabla 9-34).
fn h4_bloque(c: &mut Codificador, cat: &Categoria, inc: usize, codificado: bool, campo: bool) {
    c.decision(cat.cbf + inc, u8::from(codificado));
    if !codificado {
        return;
    }
    let (sig, last) = if campo {
        (ctx::SIG_CAMPO, ctx::LAST_CAMPO)
    } else {
        (ctx::SIG_CUADRO, ctx::LAST_CUADRO)
    };
    c.decision(sig + cat.mapa, 1);
    c.decision(last + cat.mapa, 1);
    c.decision(cat.nivel + INC_PRIMER_NIVEL, 0);
    c.bypass(0); // coeff_sign_flag
}

/// Bloque `(bx, by)` del índice `luma4x4BlkIdx` `i` (cláusula 6.4.3, inversa de 6-38): el 8×8 `i / 4`
/// y, dentro de él, el 4×4 `i % 4`, los dos en orden de trama.
fn bloque_luma4x4(i: usize) -> (usize, usize) {
    let (b8, b4) = (i / 4, i % 4);
    ((b8 % 2) * 2 + b4 % 2, (b8 / 2) * 2 + b4 / 2)
}

/// `condTermFlagN` de un bloque 4×4 (cláusula 9.3.3.1.1.9) en **H4**, donde todos
/// los macrobloques son `I_16x16` con `CodedBlockPatternLuma` 15 y `CodedBlockPatternChroma` 2:
/// el vecino no disponible da 1 (el actual es intra) y el disponible, su `coded_block_flag`.
fn cond(vecino: Option<bool>) -> usize {
    usize::from(vecino.unwrap_or(true))
}

/// `coded_block_flag` del vecino A del bloque `(bx, by)` del macrobloque `mb`, con bloques de
/// `alto_mb / 4` filas (cláusula 6.4.11.4 y cláusula 6.4.11.5 con la tabla 6-4). La muestra `(-1, 4·by)` de la
/// tabla 6-4 cae siempre en la misma fila de la imagen que la fila `4·by` del macrobloque: por
/// ejemplo, con el actual de campo superior y el par izquierdo de cuadro, yN < maxH/2 va a
/// mbAddrA, fila 2·yN, e yN >= maxH/2 a mbAddrA + 1, fila 2·yN - maxH; las dos son la fila 2·yN
/// del par. Así se busca el macrobloque y la fila del par izquierdo con [`h4_mb_de_fila`].
fn vecino_a(
    codificado: impl Fn(usize, (usize, usize)) -> bool,
    mb: usize,
    (bx, by): (usize, usize),
    (columnas, alto_mb): (usize, usize),
) -> Option<bool> {
    if bx > 0 {
        return Some(codificado(mb, (bx - 1, by)));
    }
    let par = mb / 2;
    if par == 0 {
        return None;
    }
    let y = h4_fila_imagen(mb, by * LADO_BLOQUE, alto_mb);
    let (mb_a, y_m) = h4_mb_de_fila(par - 1, y, alto_mb);
    Some(codificado(mb_a, (columnas - 1, y_m / LADO_BLOQUE)))
}

/// `coded_block_flag` del vecino B: dentro del macrobloque, o el superior del mismo par si el
/// actual es el inferior de un par de cuadro (tabla 6-4: CurrMbAddr - 1, yM = yN). Los demás
/// tienen B en el par de encima, que no existe en una sola fila de pares.
fn vecino_b(
    codificado: impl Fn(usize, (usize, usize)) -> bool,
    mb: usize,
    (bx, by): (usize, usize),
    filas: usize,
) -> Option<bool> {
    if by > 0 {
        return Some(codificado(mb, (bx, by - 1)));
    }
    let inferior_de_cuadro = mb % 2 == 1 && !H4_PARES_CAMPO[mb / 2];
    inferior_de_cuadro.then(|| codificado(mb - 1, (bx, filas - 1)))
}

/// **H4** (`48×32`, 3 × 1 pares [`H4_PARES_CAMPO`], CABAC, IDR sin filtro, QP 26): todos los
/// macrobloques `I_16x16` DC con croma DC, `CodedBlockPatternLuma` 15 y `CodedBlockPatternChroma`
/// 2, sin niveles DC; cada bloque AC de luma y de croma lleva un nivel +1 en la primera posición
/// del barrido si [`h4_luma_codificado`] o [`h4_croma_codificado`] lo dicen. Cada
/// `coded_block_flag` se codifica con el `ctxIdxInc` de cláusula 9.3.3.1.1.9: si el decodificador tomara
/// otro vecino A, leería otros contextos y perdería la sincronía.
#[must_use]
pub fn flujo_h4_cbf_vecinos_mbaff(formato: FormatoCroma) -> Vec<u8> {
    let mut f = Vec::new();
    let ancho = u32::try_from(H4_PARES_CAMPO.len()).expect("ancho");
    anadir_nal(
        &mut f,
        NAL_SPS,
        &construir_sps_mbaff_croma(formato.perfil, formato.idc, 1, ancho, 1),
    );
    anadir_nal(
        &mut f,
        NAL_PPS,
        &construir_pps_mbaff(Entropia::Cabac, false, 1, false, 0, false, false),
    );
    let cab = cab_base(TipoCorte::Idr, Entropia::Cabac);
    let mut r = cabecera_corte_cabac(&cab);
    let mut c = Codificador::nuevo(PIC_INIT_QP, MODELO_I);
    let filas_c = formato.filas_bloques();
    for mb in 0..H4_MBS {
        let (par, inferior) = (mb / 2, mb % 2 == 1);
        let campo = H4_PARES_CAMPO[par];
        // Vecinos de macrobloque (cláusula 6.4.11.1 con la tabla 6-4): A existe si hay par a la
        // izquierda; B solo para el inferior de un par de cuadro.
        let a_disp = par > 0;
        let b_disp = inferior && !campo;
        if !inferior {
            if mb > 0 {
                c.terminacion_0(); // end_of_slice_flag tras el inferior del par anterior
            }
            // cláusula 9.3.3.1.1.2: condTermFlagA = 1 si el par izquierdo es de campo.
            let inc = usize::from(a_disp && H4_PARES_CAMPO[par - 1]);
            cabac_mb_field_decoding(&mut c, inc, campo);
        }
        // cláusula 9.3.3.1.1.3: cada vecino disponible que no es I_NxN suma 1.
        let inc_tipo = usize::from(a_disp) + usize::from(b_disp);
        cabac_mb_type_i16(&mut c, inc_tipo, true, CBP_CROMA_AC, I16_MODO_DC);
        // cláusula 9.3.3.1.1.8: los vecinos tienen intra_chroma_pred_mode 0.
        cabac_intra_chroma_pred_mode(&mut c, 0, MODO_CROMA_DC);
        cabac_mb_qp_delta(&mut c, 0, false);
        // DC de luma y de croma sin niveles: condTermFlagN es 1 sin vecino (actual intra) y 0
        // con él (su bloque DC no tiene coeficientes).
        let inc_dc = usize::from(!a_disp) + 2 * usize::from(!b_disp);
        c.decision(CAT_DC_I16 + inc_dc, 0);
        for i in 0..16 {
            let blk = bloque_luma4x4(i);
            let inc = cond(vecino_a(h4_luma_codificado, mb, blk, (4, LADO_LUMA)))
                + 2 * cond(vecino_b(h4_luma_codificado, mb, blk, 4));
            h4_bloque(&mut c, &CAT_AC_I16, inc, h4_luma_codificado(mb, blk), campo);
        }
        for _ in 0..2 {
            c.decision(CAT_DC_CROMA + inc_dc, 0);
        }
        for comp in 0..2 {
            let cod = |m: usize, b: (usize, usize)| h4_croma_codificado(m, comp, b);
            for i in 0..2 * filas_c {
                let blk = (i % 2, i / 2);
                let inc = cond(vecino_a(cod, mb, blk, (2, formato.alto_mb)))
                    + 2 * cond(vecino_b(cod, mb, blk, filas_c));
                h4_bloque(&mut c, &CAT_AC_CROMA, inc, cod(mb, blk), campo);
            }
        }
    }
    r.extend(c.terminar());
    anadir_nal(&mut f, NAL_IDR, &r);
    f
}

/// Planos de una imagen de 8 bits, en orden de trama.
pub struct Planos {
    pub y: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
}

/// Residuo de un bloque 4×4 con un solo nivel +1 en la primera posición del barrido, con QP 26
/// y el DC (`c00`) a 0, a lo largo de la dirección de su frecuencia. El nivel cae en `c01` con el
/// barrido en zigzag (macrobloque de cuadro) y en `c10` con el de campo (tabla 8-13,
/// ). `LevelScale4x4(2, 0, 1)` = 16 · 16 = 256 (8-313 a 8-315) y
/// `d = 256 << (26/6 - 4)` = 256 (8-336). La transformada inversa de 8.5.12.2 da 256, 128,
/// −128, −256 en la fila (o columna) del coeficiente y lo repite en la otra dirección, y
/// `r = (h + 32) >> 6` (8-354) da 4, 2, −2, −4: con zigzag por columnas, con campo por filas.
const RESIDUO_PRIMER_AC: [i32; LADO_BLOQUE] = [4, 2, -2, -4];
/// Máximo de una muestra de 8 bits (Clip1, `(1 << BitDepth) - 1`).
const MAXIMO_8_BITS: i32 = 255;

/// Suma de las muestras `posiciones` de `plano`.
fn suma(plano: &[u8], posiciones: impl Iterator<Item = usize>) -> i32 {
    posiciones.map(|p| i32::from(plano[p])).sum()
}

/// DC de croma del bloque 4×4 `(bx, by)` (cláusula 8.3.4.1) con las sumas de
/// sus cuatro muestras de arriba y de la izquierda, si están disponibles.
fn dc_croma((bx, by): (usize, usize), arriba: Option<i32>, izquierda: Option<i32>) -> i32 {
    let solo = |s: i32| (s + 2) >> 2;
    let ninguno = i32::from(SIN_VECINOS);
    match (bx > 0, by > 0) {
        // xO > 0, yO = 0: arriba, si no la izquierda (8-136 a 8-138).
        (true, false) => arriba.or(izquierda).map_or(ninguno, solo),
        // xO = 0, yO > 0: la izquierda, si no arriba (8-139 a 8-141).
        (false, true) => izquierda.or(arriba).map_or(ninguno, solo),
        // (0, 0) o los dos mayores que 0 (8-132 a 8-135).
        _ => match (arriba, izquierda) {
            (Some(t), Some(l)) => (t + l + 4) >> 3,
            (None, Some(s)) | (Some(s), None) => solo(s),
            (None, None) => ninguno,
        },
    }
}

/// DC de `Intra_16x16` (cláusula 8.3.3.3, 8-118 a 8-121) con las sumas de las 16
/// muestras de arriba y de la izquierda, si están disponibles.
fn dc_luma_16(arriba: Option<i32>, izquierda: Option<i32>) -> i32 {
    match (arriba, izquierda) {
        (Some(t), Some(l)) => (t + l + 16) >> 5,
        (None, Some(s)) | (Some(s), None) => (s + 8) >> 4,
        (None, None) => i32::from(SIN_VECINOS),
    }
}

/// Muestra reconstruida: predicción más residuo, recortada a 8 bits (8.5.14).
fn reconstruir(pred: i32, residuo: i32) -> u8 {
    u8::try_from((pred + residuo).clamp(0, MAXIMO_8_BITS)).expect("8 bits")
}

/// Un plano de una fila de pares de **H4**: muestras, ancho y filas por macrobloque.
struct PlanoH4<'a> {
    muestras: &'a mut [u8],
    ancho: usize,
    alto_mb: usize,
    ancho_mb: usize,
}

impl PlanoH4<'_> {
    /// Reconstruye el macrobloque `mb` del plano con la predicción DC por bloques que da
    /// `predecir(bloque, arriba, izquierda)` y el residuo de [`RESIDUO_PRIMER_AC`] en los bloques
    /// en que `codificado` lo diga. `bloque_dc` es el lado del bloque de la predicción: 16 en
    /// luma (`Intra_16x16`) y 4 en croma. Arriba solo hay vecino en el inferior de un par de
    /// cuadro (el superior del par, la fila de encima en la imagen); a la izquierda, en los
    /// pares que no son el primero, en la misma fila de la imagen (ver [`vecino_a`]).
    fn reconstruir_mb(
        &mut self,
        mb: usize,
        bloque_dc: usize,
        predecir: impl Fn((usize, usize), Option<i32>, Option<i32>) -> i32,
        codificado: impl Fn((usize, usize)) -> bool,
    ) {
        let (par, inferior) = (mb / 2, mb % 2 == 1);
        let campo = H4_PARES_CAMPO[par];
        let (ancho, alto_mb, ancho_mb) = (self.ancho, self.alto_mb, self.ancho_mb);
        let x0 = par * ancho_mb;
        let fila = |k: usize| h4_fila_imagen(mb, k, alto_mb);
        let mut pred = vec![0i32; ancho_mb * alto_mb];
        for by in 0..alto_mb / bloque_dc {
            for bx in 0..ancho_mb / bloque_dc {
                let (xb, yb) = (x0 + bx * bloque_dc, by * bloque_dc);
                let arriba = (inferior && !campo).then(|| {
                    let y = fila(0) - 1;
                    suma(self.muestras, (xb..xb + bloque_dc).map(|x| y * ancho + x))
                });
                let izquierda = (par > 0).then(|| {
                    let filas = (yb..yb + bloque_dc).map(|k| fila(k) * ancho + x0 - 1);
                    suma(self.muestras, filas)
                });
                let v = predecir((bx, by), arriba, izquierda);
                for k in yb..yb + bloque_dc {
                    for x in bx * bloque_dc..(bx + 1) * bloque_dc {
                        pred[k * ancho_mb + x] = v;
                    }
                }
            }
        }
        for k in 0..alto_mb {
            for x in 0..ancho_mb {
                let blk = (x / LADO_BLOQUE, k / LADO_BLOQUE);
                let residuo = if codificado(blk) {
                    RESIDUO_PRIMER_AC[if campo { k } else { x } % LADO_BLOQUE]
                } else {
                    0
                };
                self.muestras[fila(k) * ancho + x0 + x] =
                    reconstruir(pred[k * ancho_mb + x], residuo);
            }
        }
    }
}

/// Imagen que debe decodificarse de [`flujo_h4_cbf_vecinos_mbaff`], calculada con las ecuaciones
/// de la norma macrobloque a macrobloque en orden de decodificación: DC de `Intra_16x16` y DC de
/// croma con los vecinos ya reconstruidos, más el residuo de cada bloque con coeficiente.
#[must_use]
pub fn h4_imagen_esperada(formato: FormatoCroma) -> Planos {
    let pares = H4_PARES_CAMPO.len();
    let (ancho, ancho_c) = (LADO_LUMA * pares, ANCHO_CROMA * pares);
    let mut img = Planos {
        y: vec![0; ancho * 2 * LADO_LUMA],
        cb: vec![0; ancho_c * 2 * formato.alto_mb],
        cr: vec![0; ancho_c * 2 * formato.alto_mb],
    };
    for mb in 0..H4_MBS {
        PlanoH4 {
            muestras: &mut img.y,
            ancho,
            alto_mb: LADO_LUMA,
            ancho_mb: LADO_LUMA,
        }
        .reconstruir_mb(
            mb,
            LADO_LUMA,
            |_, t, l| dc_luma_16(t, l),
            |b| h4_luma_codificado(mb, b),
        );
        for (comp, muestras) in [&mut img.cb, &mut img.cr].into_iter().enumerate() {
            PlanoH4 {
                muestras,
                ancho: ancho_c,
                alto_mb: formato.alto_mb,
                ancho_mb: ANCHO_CROMA,
            }
            .reconstruir_mb(mb, LADO_BLOQUE, dc_croma, |b| {
                h4_croma_codificado(mb, comp, b)
            });
        }
    }
    img
}
