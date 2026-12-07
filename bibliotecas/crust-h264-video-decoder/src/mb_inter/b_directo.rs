//! Predicción directa espacial y temporal de los B (cláusula 8.4.1.2).

use super::b_mc::factor_escala_distancia;
use crate::almacen::Estructura;
use crate::dpb::{Coubicado, IdImagen, RefFrame};
use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::mb_inter::{MovimientoBi, RegionB};
use crust_h264_common::inter::{predict_mv, MvNeighbor};

/// Bloques 4×4 por lado de un macrobloque (16 / 4), para pasar de bloque a macrobloque.
const BLOQUES_POR_MB_LADO: usize = 4;

/// Cómo se pasa de un bloque 4×4 de la imagen actual a su bloque coubicado en `colPic` sin MBAFF
/// (cláusula 8.4.1.2.1, tabla 8-8, columnas `mbAddrCol`, `yM` y `vertMvScale`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModoCol {
    /// Las dos imágenes tienen la misma estructura (FLD con FLD o FRM con FRM): el mismo bloque,
    /// `One_To_One`.
    Igual,
    /// Campo actual y cuadro coubicado (FLD con FRM): `mbAddrCol1` (8-177) con
    /// `yM = (2 · yCol) % 16`, que es la fila de bloques del cuadro `2 · by`; `Frm_To_Fld`.
    CampoDeCuadro,
    /// Cuadro actual y campo coubicado (FRM con FLD): `mbAddrCol4` (8-180) con
    /// `yM = 8 · ((CurrMbAddr / PicWidthInMbs) % 2) + 4 · (yCol / 8)`, que es la fila de bloques
    /// del campo `by / 2`; `Fld_To_Frm`.
    CuadroDeCampo,
}

impl ModoCol {
    /// Fila de bloques 4×4 coubicada de la fila `by` de la imagen actual.
    #[inline]
    pub(crate) fn fila(self, by: usize) -> usize {
        match self {
            Self::Igual => by,
            Self::CampoDeCuadro => 2 * by,
            Self::CuadroDeCampo => by / 2,
        }
    }

    /// `mvCol[1]` en unidades de la imagen actual para el directo temporal (8-193 y 8-194). El
    /// espacial lo usa sin escalar (cláusula 8.4.1.2.2, nota 2).
    #[inline]
    fn mv_vertical(self, mvy: i32) -> i32 {
        match self {
            Self::Igual => mvy,
            Self::CampoDeCuadro => mvy / 2,
            Self::CuadroDeCampo => mvy * 2,
        }
    }
}

/// `refIdxCol`, `mvCol` e imagen referida del bloque coubicado (cláusula 8.4.1.2.1): los de la lista 0
/// si la usa y si no los de la lista 1; en un bloque intra, `-1`, `(0, 0)` y ninguna.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BloqueCol {
    pub(crate) ref_idx: i32,
    pub(crate) mv: (i32, i32),
    pub(crate) imagen: Option<IdImagen>,
}

/// Dirección del macrobloque que ocupa la casilla `(mb_x, mb_y)` de la imagen coubicada: la que
/// `IdentidadesCol` compara con el primer macrobloque de cada corte. Las rejillas de `col` van por
/// casilla; sin MBAFF, casilla y dirección coinciden.
fn direccion_col(col: &RefFrame, mb_x: usize, mb_y: usize) -> Option<usize> {
    let ancho = col.w4 / BLOQUES_POR_MB_LADO;
    Some(col.ref_col.direccion(mb_x, mb_y, ancho))
}

/// La imagen a la que apunta `refIdx` en un macrobloque de campo de un cuadro MBAFF (cláusula 8.4.2.1):
/// el campo del cuadro `refIdx >> 1` de su lista (`cuadro`), de la paridad del macrobloque (la
/// `mitad` de su par: 0 superior) si `refIdx` es par y de la opuesta si es impar.
pub(crate) fn campo_referido_mbaff(cuadro: IdImagen, mitad: usize, ref_idx: i32) -> IdImagen {
    let superior = (mitad % 2 == 0) == (ref_idx % 2 == 0);
    IdImagen {
        estructura: if superior {
            Estructura::Superior
        } else {
            Estructura::Inferior
        },
        ..cuadro
    }
}

/// El bloque `(bx, by)` (en bloques 4×4 de `col`) de la imagen coubicada, o `None` si cae fuera
/// de sus rejillas.
fn bloque_de(col: &RefFrame, bx: usize, by: usize) -> Option<BloqueCol> {
    let idx = by.checked_mul(col.w4)?.checked_add(bx)?;
    let (ref_idx, mv) = movimiento_de(col, idx)?;
    let imagen = if ref_idx >= 0 {
        // Las listas que valen son las del corte del macrobloque de ese bloque.
        let (mb_x, mb_y) = (bx / BLOQUES_POR_MB_LADO, by / BLOQUES_POR_MB_LADO);
        let mb = direccion_col(col, mb_x, mb_y)?;
        let lista0 = *col.ref_idx.get(idx)? >= 0;
        match col.ref_col.mb_de_campo(mb_x, mb_y) {
            // Un MB de campo de un cuadro MBAFF indexa los campos de las listas de su corte.
            Some(true) => col
                .ref_col
                .imagen(mb, lista0, ref_idx >> 1)
                .map(|c| campo_referido_mbaff(c, mb_y, ref_idx)),
            _ => col.ref_col.imagen(mb, lista0, ref_idx),
        }
    } else {
        None
    };
    Some(BloqueCol {
        ref_idx,
        mv,
        imagen,
    })
}

/// `refIdxCol` y `mvCol` del bloque `idx` de las rejillas de `col` (cláusula 8.4.1.2.1), sin la imagen
/// referida: lo único que mira `colZeroFlag`. `(-1, (0, 0))` en un bloque intra.
#[inline]
fn movimiento_de(col: &RefFrame, idx: usize) -> Option<(i32, (i32, i32))> {
    let r0 = *col.ref_idx.get(idx)?;
    if r0 >= 0 {
        return Some((r0, *col.mv.get(idx)?));
    }
    let r1 = *col.ref_idx1.get(idx)?;
    if r1 >= 0 {
        return Some((r1, *col.mv1.get(idx)?));
    }
    Some((-1, (0, 0)))
}

impl<M: crate::muestra_dec::MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// `colPic` (tabla 8-6, sin MBAFF) y el paso de bloque actual a bloque coubicado:
    /// - un campo cuyo `RefPicList1[0]` es un campo de un cuadro decodificado lee el cuadro;
    /// - un cuadro cuyo `RefPicList1[0]` es un par de campos decodificados lee el campo de POC
    ///   más cercano al actual: el superior solo si está estrictamente más cerca, el inferior si
    ///   empatan (8-175 y 8-176, tabla 8-6: `topAbsDiffPOC >= bottomAbsDiffPOC`);
    /// - en los demás casos, `RefPicList1[0]`.
    pub(crate) fn elegir_col(&self) -> (Option<crate::Ref>, ModoCol) {
        let Some(r1) = self.refs1.first() else {
            return (None, ModoCol::Igual);
        };
        match (&r1.col, self.es_imagen_de_campo()) {
            (Coubicado::DelCuadro(cuadro), true) => (Some(cuadro.clone()), ModoCol::CampoDeCuadro),
            (Coubicado::DeLosCampos([sup, inf]), false) => {
                let dist = |c: &crate::Ref| (i64::from(c.poc) - i64::from(self.cur_poc)).abs();
                let campo = if dist(sup) < dist(inf) { sup } else { inf };
                (Some(campo.clone()), ModoCol::CuadroDeCampo)
            }
            _ => (Some(r1.clone()), ModoCol::Igual),
        }
    }

    /// El bloque coubicado del bloque 4×4 `(bx, by)` de la imagen actual (coordenadas absolutas,
    /// ya con [`Self::col_block`]), o `None` sin imagen coubicada con movimiento o fuera de ella.
    #[inline]
    pub(crate) fn bloque_col(&self, bx: usize, by: usize) -> Option<(BloqueCol, ModoCol)> {
        let col = self.col_pic.as_ref()?;
        if col.w4 == 0 {
            return None;
        }
        let (fila, modo) = self.fila_col(col, bx, by);
        Some((bloque_de(col, bx, fila)?, modo))
    }

    /// Fila de bloques de `col` coubicada con la fila `by` de la imagen actual, y su
    /// `vertMvScale` (tabla 8-8). En un cuadro MBAFF, `col_base` y `col_y4` son los del
    /// macrobloque en curso (ver `preparar_col_mbaff`); fuera, 0.
    #[inline]
    fn fila_col(&self, col: &RefFrame, bx: usize, by: usize) -> (usize, ModoCol) {
        let fila = self.col_base + self.modo_col.fila(by - self.col_y4);
        if self.modo_col == ModoCol::CampoDeCuadro
            && self.mbaff().is_none()
            && col.ref_col.es_mbaff()
        {
            return self.fila_col_campo_de_mbaff(col, bx, by);
        }
        (fila, self.modo_col)
    }

    /// [`Self::fila_col`] de un campo cuya imagen coubicada es un cuadro MBAFF (tabla 8-8, FLD con
    /// AFRM, `mbAddrX = 2 · CurrMbAddr`): si el par coubicado es de cuadro, `mbAddrCol2` con
    /// `yM = (2 · yCol) % 16` y `Frm_To_Fld`, como con un cuadro sin MBAFF; si es de campo,
    /// `mbAddrCol3 = 2 · CurrMbAddr + bottom_field_flag` con `yM = yCol` y `One_To_One`.
    #[cold]
    fn fila_col_campo_de_mbaff(&self, col: &RefFrame, bx: usize, by: usize) -> (usize, ModoCol) {
        let (fila_mb, j) = (by / BLOQUES_POR_MB_LADO, by % BLOQUES_POR_MB_LADO);
        let superior = 2 * fila_mb;
        if col.ref_col.mb_de_campo(bx / BLOQUES_POR_MB_LADO, superior) == Some(true) {
            let mitad = usize::from(self.estructura == Estructura::Inferior);
            return (BLOQUES_POR_MB_LADO * (superior + mitad) + j, ModoCol::Igual);
        }
        (ModoCol::CampoDeCuadro.fila(by), ModoCol::CampoDeCuadro)
    }

    /// `colZeroFlag` for the 4×4 block at absolute block coords `(bx, by)`: true
    /// when `RefPicList1[0]` is a short-term picture whose co-located block uses
    /// reference 0 with a near-zero motion vector (spec clause 8.4.1.2.2).
    /// Co-located 4x4 block coords for the current block's `(bx4, by4)` within the
    /// macroblock, per spec 8.4.1.2.1. Under `direct_8x8_inference_flag` every 4x4
    /// in an 8x8 takes that 8x8's OUTER CORNER (`luma4x4BlkIdx = 5 * mbPartIdx`,
    /// i.e. (0,0) (3,0) (0,3) (3,3)); otherwise motion is genuinely per-4x4.
    ///
    /// 8.4.1.2.1 is SHARED by both direct modes, so spatial and temporal must map
    /// identically. They did not: temporal mapped the corner and spatial read the
    /// block's own coords, which is invisible while every 4x4 in the co-located 8x8
    /// carries the same motion -- true of every stream until sub-8x8 P partitions
    /// (x264 `--partitions p4x4`) make them differ. Hence one function.
    #[inline]
    pub(crate) fn col_block(&self, bx4: usize, by4: usize) -> (usize, usize) {
        if self.direct_8x8_inference {
            ((bx4 / 2) * 3, (by4 / 2) * 3)
        } else {
            (bx4, by4)
        }
    }

    pub(crate) fn col_zero(&self, bx: usize, by: usize) -> bool {
        // `col_ok` (set_b_context): RefPicList1[0] de corto plazo y una imagen coubicada con
        // rejillas de movimiento. `mvCol` va sin escalar (cláusula 8.4.1.2.2, nota 2).
        if !self.col_ok {
            return false;
        }
        let Some(col) = self.col_pic.as_ref() else {
            return false;
        };
        // `col_ok` garantiza `w4 != 0`.
        let idx = self.fila_col(col, bx, by).0 * col.w4 + bx;
        movimiento_de(col, idx).is_some_and(|(r, mv)| r == 0 && mv.0.abs() <= 1 && mv.1.abs() <= 1)
    }

    /// Spatial direct prediction for a region (whole MB or an 8×8): derives the
    /// per-list reference indices and base MVs, then motion-compensates each 4×4
    /// sub-block (applying `colZeroFlag`) and commits the motion (spec clause 8.4.1.2.2).
    pub(crate) fn decode_b_direct(
        &mut self,
        region: RegionB,
        pred_y: &mut [M; 256],
        c_pred: &mut crate::constantes::PredCroma<M>,
    ) -> Result<(), MbError> {
        let RegionB {
            mb_x,
            mb_y,
            px,
            py,
            rw,
            rh,
        } = region;
        if !self.direct_spatial {
            return self.decode_b_direct_temporal(
                RegionB {
                    mb_x,
                    mb_y,
                    px,
                    py,
                    rw,
                    rh,
                },
                pred_y,
                c_pred,
            );
        }
        let (n0, n1) = self.b_direct_nbrs(mb_x, mb_y)?;
        self.decode_b_direct_n(
            RegionB {
                mb_x,
                mb_y,
                px,
                py,
                rw,
                rh,
            },
            pred_y,
            c_pred,
            (n0, n1),
        )?;
        Ok(())
    }

    /// Spec clause 8.4.1.2.2: the spatial-direct reference indices (min positive over
    /// the three neighbors, per list) and the predicted MVs. `direct_zero` is
    /// the both-lists-unavailable case, which forces ref 0 / mv (0,0). Shared
    /// by `decode_b_direct_n` and the B_Skip zero-bi fast path — ONE derivation,
    /// no drift.
    #[inline]
    pub(crate) fn b_direct_refs_mvs(
        n0: &[MvNeighbor; 3],
        n1: &[MvNeighbor; 3],
    ) -> (i32, i32, (i32, i32), (i32, i32), bool) {
        let min_pos = |a: i32, b: i32| {
            if a < 0 {
                b
            } else if b < 0 {
                a
            } else {
                a.min(b)
            }
        };
        let rid = |n: &[MvNeighbor; 3]| min_pos(min_pos(n[0].ref_idx, n[1].ref_idx), n[2].ref_idx);
        let (mut refi0, mut refi1) = (rid(n0), rid(n1));
        let direct_zero = refi0 < 0 && refi1 < 0;
        if direct_zero {
            refi0 = 0;
            refi1 = 0;
        }
        let mv0 = if refi0 >= 0 && !direct_zero {
            predict_mv(n0[0], n0[1], n0[2], refi0)
        } else {
            (0, 0)
        };
        let mv1 = if refi1 >= 0 && !direct_zero {
            predict_mv(n1[0], n1[1], n1[2], refi1)
        } else {
            (0, 0)
        };
        (refi0, refi1, mv0, mv1, direct_zero)
    }

    /// Predicción directa espacial de `region` con los vecinos A/B/C de las dos listas ya
    /// recogidos: deriva referencias y vectores (cláusula 8.4.1.2.2) y compensa con `b_direct_region`.
    ///
    /// # Errors
    /// Los de la compensación de la región.
    pub(crate) fn decode_b_direct_n(
        &mut self,
        region: RegionB,
        pred_y: &mut [M; 256],
        c_pred: &mut crate::constantes::PredCroma<M>,
        (n0, n1): ([MvNeighbor; 3], [MvNeighbor; 3]),
    ) -> Result<(), MbError> {
        let RegionB {
            mb_x,
            mb_y,
            px,
            py,
            rw,
            rh,
        } = region;
        // H-48: DERIVATION-ONLY scope, dropped before the MC loop below. DecBDirect
        // wraps this function whole and therefore INCLUDES the `b_mc` calls it makes,
        // so its 1460 ns/call was never "MV derivation is slow" — that read was wrong.
        // This guard is what separates the two.
        let derived = Self::b_direct_refs_mvs(&n0, &n1);
        self.b_direct_region(
            RegionB {
                mb_x,
                mb_y,
                px,
                py,
                rw,
                rh,
            },
            pred_y,
            c_pred,
            derived,
        )?;
        Ok(())
    }

    /// The post-derivation half of spatial direct: czg probing (gated), region
    /// coalescing, MC + motion commit. Split out so B_8x8 direct subs derive
    /// ONCE per MB (the A/B/C neighbours and the rid/median result are
    /// MB-level; only czg varies per 8x8).
    pub(crate) fn b_direct_region(
        &mut self,
        region: RegionB,
        pred_y: &mut [M; 256],
        c_pred: &mut crate::constantes::PredCroma<M>,
        derived: (i32, i32, (i32, i32), (i32, i32), bool),
    ) -> Result<(), MbError> {
        let RegionB {
            mb_x,
            mb_y,
            px,
            py,
            rw,
            rh,
        } = region;
        let (refi0, refi1, mv0, mv1, direct_zero) = derived;
        // Per 4×4 sub-block: colZeroFlag zeroes the ref-0 motion vector. cz is the
        // ONLY per-block variable (two possible (m0,m1) values for the region), and
        // the MC filters + bi-blend are per-output-pixel — so sub-blocks with equal
        // cz coalesce into one wider `b_mc`, BIT-IDENTICAL. A 16×16 direct MB paid
        // 16 bi-pred b_mc calls (~96 MC kernel entries) before this; typically 1 now.
        let (bx0, by0, bw, bh) = (px / 4, py / 4, rw / 4, rh / 4);
        // MASKED at every use below. The loop bounds are the region's `bw`/`bh` in
        // 4x4 units, which are always <= 4 for a macroblock but are RUNTIME values,
        // so none of the eight indexes into this fixed 4x4 grid was provable.
        let mut czg = [[false; 4]; 4]; // region-local, [dy][dx]
                                       // colZeroFlag can only change a list whose ref is 0 AND whose predicted
                                       // MV is nonzero (it zeroes MVs; zeroing (0,0) is a no-op). When neither
                                       // list qualifies, skip the probing entirely: czg stays false, the
                                       // region is uniform, and the m values are identical — the only change
                                       // is FEWER b_mc calls where the old czg would have split rects with
                                       // equal values (tiles of the same math, byte-identical).
        let cz_matters = (refi0 == 0 && mv0 != (0, 0)) || (refi1 == 0 && mv1 != (0, 0));
        // Uniformity is KNOWN after the probe fill — when every probe agreed,
        // the 16-bool coalesce scan and its recursion are skipped outright.
        let mut cz_mixed = false;
        if cz_matters && !direct_zero && self.direct_8x8_inference {
            // Under direct_8x8_inference every 4×4 in an 8×8 shares one colZeroFlag
            // (col_block collapses to the MB-corner). Probe once per 8×8 — same
            // czg, fewer wait_motion_ready / meta locks on the live-ref path.
            let mut oy = 0usize;
            while oy < bh {
                let h = (bh - oy).min(2);
                let mut ox = 0usize;
                while ox < bw {
                    let w = (bw - ox).min(2);
                    let (colx, coly) = self.col_block(bx0 + ox, by0 + oy);
                    let cz = self.col_zero(mb_x * 4 + colx, mb_y * 4 + coly);
                    cz_mixed |= cz != czg[0][0] && !(ox == 0 && oy == 0);
                    for dy in oy..oy + h {
                        for dx in ox..ox + w {
                            czg[dy & 3][dx & 3] = cz;
                        }
                    }
                    ox += w;
                }
                oy += h;
            }
        } else if cz_matters && !direct_zero {
            for dy in 0..bh {
                for dx in 0..bw {
                    let (colx, coly) = self.col_block(bx0 + dx, by0 + dy);
                    let cz = self.col_zero(mb_x * 4 + colx, mb_y * 4 + coly);
                    cz_mixed |= cz != czg[0][0] && !(dx == 0 && dy == 0);
                    czg[dy & 3][dx & 3] = cz;
                }
            }
        }
        let mut rects: [(usize, usize, usize, usize); 16] = [(0, 0, 0, 0); 16];
        let mut n = 0usize;
        if !cz_mixed {
            rects[0] = (0, 0, bw, bh);
            n = 1;
        } else {
            let uniform = |x: usize, y: usize, w: usize, h: usize| -> bool {
                let t = czg[y & 3][x & 3];
                (y..y + h).all(|dy| (x..x + w).all(|dx| czg[dy & 3][dx & 3] == t))
            };
            Self::coalesce_region(0, 0, bw, bh, &uniform, &mut |x, y, w, h| {
                rects[n & 15] = (x, y, w, h);
                n += 1;
            });
        }
        for &(x, y, w, h) in &rects[..n] {
            let cz = czg[y & 3][x & 3];
            let m0 = if refi0 == 0 && cz { (0, 0) } else { mv0 };
            let m1 = if refi1 == 0 && cz { (0, 0) } else { mv1 };
            let (lx, ly, lw, lh) = ((bx0 + x) * 4, (by0 + y) * 4, w * 4, h * 4);
            self.b_mc(
                RegionB {
                    mb_x,
                    mb_y,
                    px: lx,
                    py: ly,
                    rw: lw,
                    rh: lh,
                },
                MovimientoBi {
                    refi0,
                    mv0: m0,
                    refi1,
                    mv1: m1,
                },
                pred_y,
                c_pred,
            )?;

            self.b_set_motion(
                RegionB {
                    mb_x,
                    mb_y,
                    px: lx,
                    py: ly,
                    rw: lw,
                    rh: lh,
                },
                MovimientoBi {
                    refi0,
                    mv0: m0,
                    refi1,
                    mv1: m1,
                },
            );
        }
        Ok(())
    }

    /// Temporal direct prediction for a region (spec clause 8.4.1.2.3): for each 4×4
    /// (or per-8×8 corner under `direct_8x8_inference`), take the co-located
    /// List-0 motion from `RefPicList1[0]`, map its reference into the current
    /// List-0 by POC, and scale the motion vector by the POC distances.
    pub(crate) fn decode_b_direct_temporal(
        &mut self,
        region: RegionB,
        pred_y: &mut [M; 256],
        c_pred: &mut crate::constantes::PredCroma<M>,
    ) -> Result<(), MbError> {
        let RegionB {
            mb_x,
            mb_y,
            px,
            py,
            rw,
            rh,
        } = region;
        let poc1 = self
            .refs1
            .first()
            .ok_or(MbError::Inconsistent("refs1"))?
            .pic_poc();
        let infer = self.direct_8x8_inference;
        // Under direct_8x8_inference every 4×4 in an 8×8 takes the same MB-corner
        // co-located motion, so motion-compensate the whole 8×8 in one call — this
        // hits the width-8 MC asm and pays the per-call tile/blend setup 4× less.
        // Without inference, motion is genuinely per-4×4. Bit-identical either way
        // (MC of an 8×8 with one MV == four 4×4 MCs with that same MV).
        let step = if infer { 8 } else { 4 };
        let mut sy = py;
        while sy < py + rh {
            let mut sx = px;
            while sx < px + rw {
                // Co-located 4×4 (the 8×8's MB-corner under inference) — shared with
                // the spatial path's colZeroFlag, which must map identically.
                let (colx, coly) = self.col_block(sx / 4, sy / 4);
                // Sin rejillas de movimiento (imagen coubicada sin B posibles), como intra.
                let (col, modo_col) = match self.col_pic.as_ref() {
                    Some(c) if c.w4 == 0 => (
                        BloqueCol {
                            ref_idx: -1,
                            mv: (0, 0),
                            imagen: None,
                        },
                        self.modo_col,
                    ),
                    Some(_) => self
                        .bloque_col(mb_x * 4 + colx, mb_y * 4 + coly)
                        .ok_or(MbError::Inconsistent("col"))?,
                    None => return Err(MbError::Inconsistent("refs1")),
                };
                // MapColToList0 (cláusula 8.4.1.2.3): el menor índice de la lista actual que apunta a
                // refPicCol, a su campo de la paridad actual (Frm_To_Fld) o al cuadro que lo
                // contiene (Fld_To_Frm). «RefPicList0 shall contain» esa imagen.
                let (refi0, mvc) = match col.imagen {
                    None => (0, (0, 0)),
                    Some(imagen) => {
                        let buscada = match modo_col {
                            ModoCol::Igual => imagen,
                            ModoCol::CampoDeCuadro => IdImagen {
                                estructura: self.estructura,
                                ..imagen
                            },
                            ModoCol::CuadroDeCampo => IdImagen {
                                estructura: Estructura::Cuadro,
                                ..imagen
                            },
                        };
                        let r = self
                            .refs
                            .iter()
                            .position(|f| f.id_imagen() == buscada)
                            .ok_or(MbError::Inconsistent("refPicCol"))?;
                        (r, (col.mv.0, modo_col.mv_vertical(col.mv.1)))
                    }
                };
                let r0 = self.refs.get(refi0).ok_or(MbError::Inconsistent("refs"))?;
                let refi0 = i32::try_from(refi0).map_err(|_| MbError::Inconsistent("refs"))?;
                let poc0 = r0.pic_poc();
                let escala = factor_escala_distancia(self.cur_poc, poc0, poc1);
                let (mv0, mv1) = match escala {
                    Some(dsf) if !r0.long_term => {
                        let m0 = ((dsf * mvc.0 + 128) >> 8, (dsf * mvc.1 + 128) >> 8);
                        (m0, (m0.0 - mvc.0, m0.1 - mvc.1))
                    }
                    _ => (mvc, (0, 0)),
                };
                self.b_mc_or_record(
                    RegionB {
                        mb_x,
                        mb_y,
                        px: sx,
                        py: sy,
                        rw: step,
                        rh: step,
                    },
                    MovimientoBi {
                        refi0,
                        mv0,
                        refi1: 0,
                        mv1,
                    },
                    pred_y,
                    c_pred,
                )?;
                self.b_set_motion(
                    RegionB {
                        mb_x,
                        mb_y,
                        px: sx,
                        py: sy,
                        rw: step,
                        rh: step,
                    },
                    MovimientoBi {
                        refi0,
                        mv0,
                        refi1: 0,
                        mv1,
                    },
                );
                sx += step;
            }
            sy += step;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_fila_coubicada_sigue_la_tabla_8_8() {
        // FLD con FRM (8-177, yM = (2 · yCol) % 16): en el macrobloque de campo 3, yCol 0, 4, 8 y 12
        // caen en las filas de bloques del cuadro 24, 26, 28 y 30.
        for (y_col, fila) in [(0, 24), (4, 26), (8, 28), (12, 30)] {
            assert_eq!(ModoCol::CampoDeCuadro.fila(3 * 4 + y_col / 4), fila);
        }
        // FRM con FLD (8-180): en los macrobloques de cuadro 6 y 7, yCol 0 y 12 caen en las filas
        // del campo 2 · mb_y + yCol / 8.
        for mb_y in [6usize, 7] {
            for y_col in [0usize, 12] {
                assert_eq!(
                    ModoCol::CuadroDeCampo.fila(mb_y * 4 + y_col / 4),
                    2 * mb_y + y_col / 8
                );
            }
        }
        assert_eq!(ModoCol::Igual.fila(13), 13);
    }

    #[test]
    fn el_vector_vertical_coubicado_se_escala_como_8_193_y_8_194() {
        assert_eq!(ModoCol::CampoDeCuadro.mv_vertical(-7), -3); // división que trunca hacia 0
        assert_eq!(ModoCol::CampoDeCuadro.mv_vertical(7), 3);
        assert_eq!(ModoCol::CuadroDeCampo.mv_vertical(-7), -14);
        assert_eq!(ModoCol::Igual.mv_vertical(-7), -7);
    }

    /// Referencia vacía con el POC y el coubicado dados.
    /// Tabla 8-8, FLD con AFRM: `mbAddrX = 2 · CurrMbAddr`. Par de campo:
    /// `mbAddrCol3 = 2 · CurrMbAddr + bottom_field_flag`, `yM = yCol`, `One_To_One`. Par de
    /// cuadro: `mbAddrCol2`, `yM = (2 · yCol) % 16`, `Frm_To_Fld`.
    #[test]
    fn un_campo_con_un_cuadro_mbaff_coubicado_lee_su_mb_de_campo_o_el_de_cuadro() {
        use crate::mb16::{GridPool, ParametrosCuadro, Profundidades};
        let mut p = ParametrosCuadro::para_prueba(26, 0);
        (p.mb_w, p.mb_h) = (1, 2);
        let mut fd: FrameDecoder =
            FrameDecoder::with_pool(p, GridPool::default(), Profundidades::OCHO);
        fd.set_campo(true);
        fd.modo_col = ModoCol::CampoDeCuadro;
        let col = RefFrame {
            w4: 4,
            ref_col: crate::corte::IdentidadesCol::de_cortes(alloc::vec![(
                0,
                alloc::vec![],
                alloc::vec![]
            )])
            .con_pares_mbaff(1, alloc::vec![true, false]),
            ..RefFrame::default()
        };
        // Fila de MB 0 del campo inferior: par 0, de campo → casilla 1, misma fila de bloques.
        assert_eq!(fd.fila_col(&col, 0, 2), (4 + 2, ModoCol::Igual));
        // Fila de MB 1: par 1, de cuadro → 2 · by.
        assert_eq!(fd.fila_col(&col, 0, 5), (10, ModoCol::CampoDeCuadro));
    }

    /// cláusula 8.4.2.1: en un MB de campo, refIdx par es el campo de su paridad y el impar, el opuesto.
    #[test]
    fn un_mb_de_campo_coubicado_apunta_al_campo_de_su_refidx() {
        let cuadro = IdImagen {
            id_almacen: 7,
            estructura: Estructura::Cuadro,
        };
        let e = |mitad, r| campo_referido_mbaff(cuadro, mitad, r).estructura;
        assert_eq!(e(0, 0), Estructura::Superior);
        assert_eq!(e(0, 1), Estructura::Inferior);
        assert_eq!(e(1, 0), Estructura::Inferior);
        assert_eq!(e(1, 3), Estructura::Superior);
        assert_eq!(campo_referido_mbaff(cuadro, 1, 3).id_almacen, 7);
    }

    fn con_col(poc: i32, col: Coubicado) -> crate::Ref {
        alloc::sync::Arc::new(RefFrame {
            poc,
            col,
            ..RefFrame::default()
        })
    }

    /// Decodificador B de 1×1 macrobloques con `RefPicList1[0] = r1` y el POC actual dado.
    fn con_lista1(r1: crate::Ref, cur_poc: i32, campo: bool) -> FrameDecoder {
        let mut fd = FrameDecoder::new(1, 1, 26, 0, alloc::vec![r1.clone()], 1, false, false, true);
        if campo {
            fd.set_campo(false);
        }
        fd.set_b_context(alloc::vec![r1], 1, true, cur_poc, 0, true);
        fd
    }

    #[test]
    fn colpic_de_un_par_es_el_campo_mas_cercano_y_el_inferior_si_empatan() {
        let (sup, inf) = (
            con_col(10, Coubicado::Propio),
            con_col(12, Coubicado::Propio),
        );
        let par = con_col(10, Coubicado::DeLosCampos([sup.clone(), inf.clone()]));
        // Tabla 8-6: cuadro actual y RefPicList1[0] par de campos.
        for (cur_poc, esperado) in [(9, &sup), (11, &inf), (13, &inf)] {
            let (col, modo) = con_lista1(par.clone(), cur_poc, false).elegir_col();
            assert_eq!(modo, ModoCol::CuadroDeCampo);
            assert!(
                col.is_some_and(|c| alloc::sync::Arc::ptr_eq(&c, esperado)),
                "POC actual {cur_poc}"
            );
        }
        // Un campo actual con RefPicList1[0] campo de un par lee ese campo, como siempre.
        let (col, modo) = con_lista1(sup.clone(), 11, true).elegir_col();
        assert_eq!(modo, ModoCol::Igual);
        assert!(col.is_some_and(|c| alloc::sync::Arc::ptr_eq(&c, &sup)));
    }

    #[test]
    fn colpic_de_un_campo_de_cuadro_es_el_cuadro() {
        let cuadro = con_col(10, Coubicado::Propio);
        let campo = con_col(10, Coubicado::DelCuadro(cuadro.clone()));
        let (col, modo) = con_lista1(campo.clone(), 11, true).elegir_col();
        assert_eq!(modo, ModoCol::CampoDeCuadro);
        assert!(col.is_some_and(|c| alloc::sync::Arc::ptr_eq(&c, &cuadro)));
        // Un cuadro actual nunca tiene un campo de cuadro en sus listas; si lo tuviera, lo lee tal cual.
        let (col, modo) = con_lista1(campo.clone(), 11, false).elegir_col();
        assert_eq!(modo, ModoCol::Igual);
        assert!(col.is_some_and(|c| alloc::sync::Arc::ptr_eq(&c, &campo)));
    }

    #[test]
    fn la_imagen_del_bloque_coubicado_sale_de_las_listas_del_corte_de_su_macrobloque() {
        // Imagen coubicada de 2 × 1 macrobloques (8 × 4 bloques) con dos cortes: el 0 es el
        // macrobloque 0 y el 1 empieza en el macrobloque 1. Los dos usan el índice 0 de la lista
        // 0, que en cada corte es una imagen distinta.
        let solo = |n| IdImagen {
            id_almacen: n,
            estructura: Estructura::Cuadro,
        };
        let w4 = 8;
        let col = RefFrame {
            w4,
            ref_idx: alloc::vec![0; w4 * 4],
            mv: alloc::vec![(0, 0); w4 * 4],
            ref_idx1: alloc::vec![-1; w4 * 4],
            mv1: alloc::vec![(0, 0); w4 * 4],
            ref_col: crate::corte::IdentidadesCol::de_cortes(alloc::vec![
                (0, alloc::vec![solo(7)], alloc::vec![]),
                (1, alloc::vec![solo(8)], alloc::vec![]),
            ]),
            ..RefFrame::default()
        };
        let imagen = |bx, by| bloque_de(&col, bx, by).and_then(|b| b.imagen);
        // El bloque (1, 3) es del macrobloque 0 y el (4, 3), del 1.
        assert_eq!(imagen(1, 3), Some(solo(7)));
        assert_eq!(imagen(3, 0), Some(solo(7)));
        assert_eq!(imagen(4, 3), Some(solo(8)));
    }

    #[test]
    fn el_bloque_coubicado_usa_la_lista_1_si_no_usa_la_0() {
        let solo = |n| IdImagen {
            id_almacen: n,
            estructura: Estructura::Cuadro,
        };
        let id = |n| Some(solo(n));
        let col = RefFrame {
            w4: 3,
            ref_idx: alloc::vec![0, -1, -1],
            mv: alloc::vec![(1, 2), (9, 9), (9, 9)],
            ref_idx1: alloc::vec![-1, 2, -1],
            mv1: alloc::vec![(9, 9), (-3, 4), (9, 9)],
            // Índice 0 de la lista 0 → almacén 5; índice 2 de la lista 1 → almacén 6.
            ref_col: crate::corte::IdentidadesCol::de_cortes(alloc::vec![(
                0,
                alloc::vec![solo(5)],
                alloc::vec![solo(1), solo(1), solo(6)],
            )]),
            ..RefFrame::default()
        };
        assert_eq!(
            bloque_de(&col, 0, 0),
            Some(BloqueCol {
                ref_idx: 0,
                mv: (1, 2),
                imagen: id(5)
            })
        );
        // cláusula 8.4.1.2.1: predFlagL0Col 0 y predFlagL1Col 1 → la lista 1.
        assert_eq!(
            bloque_de(&col, 1, 0),
            Some(BloqueCol {
                ref_idx: 2,
                mv: (-3, 4),
                imagen: id(6)
            })
        );
        assert_eq!(
            bloque_de(&col, 2, 0),
            Some(BloqueCol {
                ref_idx: -1,
                mv: (0, 0),
                imagen: None
            })
        );
        assert_eq!(bloque_de(&col, 0, 1), None);
    }
}
