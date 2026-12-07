//! Búfer de imágenes decodificadas (DPB) y marcado de referencias (`dec_ref_pic_marking`, UIT-T H.264 cláusula 8.2.5).
//!
//! Define el fotograma de referencia con bordes rellenados ([`RefFrame`]), las operaciones de
//! gestión de memoria [`Mmco`] (cláusula 7.4.3.3) y las rutinas del [`Decoder`] para relleno de huecos
//! en `frame_num` (cláusula 8.2.5.2), ventana deslizante, marcado adaptativo y reciclaje de planos.

use alloc::sync::Arc;
use alloc::vec::Vec;
use crust_h264_common::BitReader;

use crate::almacen::{Almacen, Estructura};
use crate::constantes::{MAX_OPERACIONES_MMCO, MAX_PLANOS_POOL};
use crate::error::DecodeError;
use crate::muestra_dec::{MuestraDec, PlanosRef};
use crate::params::Sps;
use crate::Decoder;

// La API del DPB con campos; la llama la decodificación de imágenes de campo desde lib.rs.
#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use crate::dpb_campos::conexion::{ContextoListas, ImagenCerrada, RefsImagen};

/// A reference picture: deblocked reconstruction at coded resolution.
/// Stored now (4a); read by motion compensation in 4b.
/// Shared handle to a reference picture. The DPB and every per-slice reference
/// list hold `Arc`s: list construction used to DEEP-CLONE each entry's planes +
/// motion grids per slice (H-32 found ~600 KB+/slice of pure memcpy on B
/// streams); an `Arc` clone is a refcount bump reading the same bytes, so the
/// change is byte-identical by construction. `Arc::make_mut` covers the one
/// mutation site (MMCO long-term marking).
pub(crate) type Ref = Arc<RefFrame>;

/// Contador atómico monotónico para asignar identificadores únicos de imagen (`pic_id`).
static NEXT_PIC_ID: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(1);

/// Devuelve un nuevo identificador único de imagen para distinguir referencias en el filtro de bordes (cláusula 8.7.2.1).
pub(crate) fn next_pic_id() -> u32 {
    NEXT_PIC_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed)
}

/// Luma / chroma pad of every [`RefFrame`] plane. Luma 16 serves MVs overshooting
/// the picture by up to ~14 px in place (chroma: half that, matching); wilder MVs
/// take `mc_*_padded`'s clamped-halo fallback — correct, just slower.
pub(crate) const LPAD: usize = 16;

/// Margen de relleno de borde en croma (8 píxeles por lado para 4:2:0).
pub(crate) const CPAD: usize = 8;

/// Tope de seguridad para el tamaño del DPB tras marcado adaptativo.
pub(crate) const TOPE_SEGURIDAD_DPB: usize = 16;

/// Fotograma de referencia reconstruido y filtrado, con planos rellenados en los bordes.
#[derive(Debug, Default, Clone)]
pub(crate) struct RefFrame {
    /// EDGE-PADDED planes (openh264 `ExpandPicture`): built ONCE per reference
    /// frame so motion compensation reads them in place — the per-MC-call
    /// clamped-tile extraction (~400 B copied per call, ~100 MB/clip on real
    /// streams) dies with this. Luma pad [`LPAD`], chroma pad [`CPAD`]; strides
    /// via [`RefFrame::lstride`]/[`RefFrame::cstride`]. Y, Cb y Cr, de 8 o de 16 bits.
    pub planos: PlanosRef,
    pub cw: usize,
    pub ch: usize,
    /// Filas de los planos de croma sin acolchar: `ch / 2` en 4:2:0 (y en monocromo, con planos
    /// neutros) y `ch` en 4:2:2 (`SubHeightC` 1, tabla 6-1).
    pub cch: usize,
    /// `frame_num` of the picture, for PicNum-based reference-list reordering.
    pub frame_num: u32,
    /// `PicOrderCnt` of the picture, for B-slice reference-list ordering.
    pub poc: i32,
    /// Per-4×4-block List-0 motion field (motion vector + reference index, `-1`
    /// for intra), and the block-grid width. Read as the *co-located* picture's
    /// motion for B-slice direct prediction (`colZeroFlag`, temporal direct).
    pub mv: Vec<(i32, i32)>,
    pub ref_idx: Vec<i32>,
    /// Per-4×4-block **List-1** motion. Needed because the co-located motion
    /// derivation (spec clause 8.4.1.2.1) falls back to List-1 when the co-located block
    /// has no List-0 prediction (`predFlagL0Col == 0`). A co-located picture only
    /// contains L1-only blocks when it is itself a B picture — which is precisely
    /// what b-pyramid produces, so this stayed unexercised until B-references
    /// appeared.
    pub mv1: Vec<(i32, i32)>,
    pub ref_idx1: Vec<i32>,
    /// Imagen a la que apunta cada bloque 4×4: la de su lista 0 si la usa y si no la de su lista
    /// 1 (`refIdxCol` y `mvCol` de cláusula 8.4.1.2.1); `None` en los bloques intra. Es lo que el directo
    /// temporal busca en la lista actual (`MapColToList0`, cláusula 8.4.1.2.3): el índice de la imagen
    /// coubicada no significa nada en la lista actual.
    pub ref_col: crate::corte::IdentidadesCol,
    pub w4: usize,
    /// Long-term reference state. Long-term refs sit after short-term ones in
    /// `RefPicList0` (ordered by `long_term_idx` ascending) and survive the
    /// sliding window until explicitly unmarked (spec clause 8.2.4).
    pub long_term: bool,
    pub long_term_idx: u32,
    /// Marca si este fotograma es un marcador "non-existing" generado por hueco en `frame_num`
    /// (UIT-T H.264 cláusula 8.2.5.2). Con `pic_order_cnt_type == 0` se excluye de listas B (cláusula 8.2.4.2.3).
    pub non_existing: bool,
    /// Globally unique, monotonically increasing identity distinguishing
    /// distinct pictures in the DPB for in-loop deblocking filter strength
    /// derivation (ITU-T Rec. H.264 cláusula 8.7.2.1).
    pub pic_id: u32,
    /// Estructura de esta referencia: un cuadro o uno de sus campos (cláusula 8.4.1.4, tabla 8-10, para el
    /// vector de croma; cláusula 8.4.1.2.3 para el directo temporal).
    // Lo conecta la decodificación de imágenes de campo; hasta entonces solo lo usan las pruebas.
    #[cfg_attr(not(test), allow(dead_code))]
    pub estructura: Estructura,
    /// Identidad del almacén (cuadro o par de campos) al que pertenece: igual para el cuadro y sus
    /// dos campos, distinta entre almacenes (`MapColToList0`, cláusula 8.4.1.2.3). Con dos campos del
    /// mismo par, el POC no basta: con `pic_order_cnt_type` 2 es el mismo en los dos.
    #[cfg_attr(not(test), allow(dead_code))]
    pub id_almacen: u32,
    /// Dónde está el movimiento de esta referencia como imagen coubicada del directo
    /// (cláusula 8.4.1.2.1, tabla 8-6): en ella misma, en el cuadro del que se sacó o en sus dos campos.
    pub col: Coubicado,
}

/// Identidad de una imagen de referencia: su almacén y su estructura. Dos referencias son la misma
/// imagen si coinciden las dos cosas; el cuadro y los campos de un almacén son imágenes distintas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IdImagen {
    /// [`RefFrame::id_almacen`].
    pub id_almacen: u32,
    /// [`RefFrame::estructura`].
    pub estructura: Estructura,
}

/// Movimiento de una referencia como `colPic` (cláusula 8.4.1.2.1, tablas 8-6 y 8-8). La tabla busca el
/// macrobloque coubicado en la imagen **tal como se decodificó**, así que una referencia que se
/// construyó a partir de otra apunta a ella.
#[derive(Debug, Default, Clone)]
pub(crate) enum Coubicado {
    /// Se decodificó con esta estructura: su movimiento es `mv`, `ref_idx` y compañía.
    #[default]
    Propio,
    /// Campo sacado de un cuadro decodificado: su movimiento es el del cuadro (FLD con FRM).
    DelCuadro(Ref),
    /// Cuadro hecho de dos campos decodificados (superior, inferior): FRM con FLD.
    DeLosCampos([Ref; 2]),
}

impl RefFrame {
    /// Plano de luma con bordes rellenados, listo para la compensación de movimiento.
    #[inline]
    pub(crate) fn plano_luma<M: MuestraDec>(&self) -> &[M] {
        M::planos_ref(&self.planos).map_or(&[], |p| &p[0])
    }

    /// Plano de croma con bordes rellenados: `plano == 0` es Cb y cualquier otro valor, Cr.
    #[inline]
    pub(crate) fn plano_croma<M: MuestraDec>(&self, plano: usize) -> &[M] {
        M::planos_ref(&self.planos).map_or(&[], |p| if plano == 0 { &p[1] } else { &p[2] })
    }

    /// Identidad de esta referencia (ver [`IdImagen`]).
    #[inline]
    pub(crate) fn id_imagen(&self) -> IdImagen {
        IdImagen {
            id_almacen: self.id_almacen,
            estructura: self.estructura,
        }
    }

    #[inline]
    pub(crate) fn fn_num(&self) -> u32 {
        self.frame_num
    }

    #[inline]
    pub(crate) fn pic_poc(&self) -> i32 {
        self.poc
    }

    #[inline]
    pub(crate) fn pic_id(&self) -> u32 {
        self.pic_id
    }

    #[inline]
    pub(crate) fn is_non_existing(&self) -> bool {
        self.non_existing
    }

    #[inline]
    pub(crate) fn is_long_term(&self) -> bool {
        self.long_term
    }

    #[inline]
    pub(crate) fn lt_idx(&self) -> u32 {
        self.long_term_idx
    }

    /// Paso de fila (*stride*) del plano de luma con bordes rellenados.
    #[must_use]
    #[inline]
    pub fn lstride(&self) -> usize {
        self.cw + 2 * LPAD
    }

    /// Paso de fila (*stride*) de cada plano de croma con bordes rellenados.
    #[must_use]
    #[inline]
    pub fn cstride(&self) -> usize {
        self.cw / 2 + 2 * CPAD
    }

    /// Rows in the PADDED luma plane. Four call sites recovered this as
    /// `plane.len() / lstride()` -- an integer DIVIDE by a runtime value, per
    /// P_Skip macroblock and per B-skip validity test, to recompute a constant
    /// property of the frame. The plane is allocated `(cw + 2*LPAD) *
    /// (ch + 2*LPAD)` and the stride is the first factor, so the row count is
    /// the second one, exactly.
    #[must_use]
    #[inline]
    pub fn lrows(&self) -> usize {
        self.ch + 2 * LPAD
    }

    /// Rows in either PADDED chroma plane (`(cw/2 + 2*CPAD) * (cch + 2*CPAD)`).
    #[must_use]
    #[inline]
    pub fn crows(&self) -> usize {
        self.cch + 2 * CPAD
    }
}

/// Filas del plano de croma de una imagen de `ch` filas de luma: `ch` en 4:2:2 (`SubHeightC` 1)
/// y `ch / 2` en los demás formatos (tabla 6-1; en monocromo los planos son neutros).
#[must_use]
pub(crate) fn alto_plano_croma(chroma_array_type: u8, ch: usize) -> usize {
    if chroma_array_type == crate::constantes::CHROMA_ARRAY_TYPE_422 {
        ch
    } else {
        ch / 2
    }
}

/// A memory-management control operation (`dec_ref_pic_marking`, spec clause 7.4.3.3).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Mmco {
    /// 1: mark a short-term reference (by PicNum) as unused.
    Unref(u32),
    /// 2: mark a long-term reference (by LongTermPicNum) as unused.
    UnrefLong(u32),
    /// 3: assign a short-term reference (by PicNum) a LongTermFrameIdx.
    AssignLong(u32, u32),
    /// 4: drop long-term references with idx ≥ max_long_term_frame_idx_plus1.
    MaxLong(u32),
    /// 5: empty the DPB (and reset the current picture's frame_num to 0).
    Reset,
    /// 6: mark the current picture long-term with this LongTermFrameIdx.
    CurrentLong(u32),
}

/// Lee la sintaxis `dec_ref_pic_marking` (UIT-T H.264 cláusula 7.3.3.3) para imágenes de referencia (`nal_ref_idc != 0`).
pub(crate) fn leer_marcado_referencia(
    r: &mut BitReader,
    is_idr: bool,
    mmco_ops: &mut Vec<Mmco>,
) -> Result<bool, DecodeError> {
    if is_idr {
        let _no_output_of_prior_pics = r.read_bit()?;
        let idr_long_term = r.read_bit()?; // long_term_reference_flag
        return Ok(idr_long_term);
    }
    if r.read_bit()? {
        // adaptive_ref_pic_marking_mode_flag
        loop {
            let op = r.read_ue()?;
            match op {
                0 => break,
                1 => mmco_ops.push(Mmco::Unref(r.read_ue()?)),
                2 => mmco_ops.push(Mmco::UnrefLong(r.read_ue()?)),
                3 => {
                    let diff = r.read_ue()?;
                    let idx = r.read_ue()?;
                    mmco_ops.push(Mmco::AssignLong(diff, idx));
                }
                4 => mmco_ops.push(Mmco::MaxLong(r.read_ue()?)),
                5 => mmco_ops.push(Mmco::Reset),
                6 => mmco_ops.push(Mmco::CurrentLong(r.read_ue()?)),
                _ => return Err(DecodeError::Unsupported("invalid MMCO")),
            }
            if mmco_ops.len() > MAX_OPERACIONES_MMCO {
                return Err(DecodeError::Truncated);
            }
        }
    }
    Ok(false)
}

impl Decoder {
    /// Cuadros de referencia del DPB, del almacén más reciente al más antiguo (solo para las
    /// pruebas, que comprueban el estado del DPB sin depender de su representación).
    #[cfg(test)]
    pub(crate) fn referencias(&self) -> impl Iterator<Item = &Ref> {
        self.almacenes.iter().map(Almacen::cuadro)
    }

    /// Moves the padded planes of retired (DPB-evicted) reference frames into
    /// the recycle pool. Called after the current picture's `FrameDecoder` is
    /// consumed, at which point a retired frame's `Arc` is normally unique; a
    /// frame something still holds (it shouldn't) is simply dropped un-recycled.
    pub(crate) fn reclaim_retired(&mut self) {
        for arc in self.retired.drain(..) {
            if let Ok(rf) = Arc::try_unwrap(arc) {
                self.plane_pool.guardar(rf.planos);
            }
        }
        // Bound the pool: 6 pictures' worth of planes (3 each) covers any
        // realistic ref churn; beyond that we'd just be hoarding memory.
        self.plane_pool.limitar(MAX_PLANOS_POOL);
    }

    /// Inserts "non-existing" short-term reference frames for each `frame_num`
    /// skipped since the previous reference picture (spec clause 8.2.5.2). Their samples
    /// are unspecified (a conformant stream never references them); we use mid-grey
    /// so any accidental reference is benign. They occupy DPB slots and advance the
    /// sliding window, keeping PicNum/ref-list derivation correct.
    pub(crate) fn insert_frame_num_gaps(
        &mut self,
        frame_num: u32,
        max_fn: u32,
        max_refs: usize,
        w: usize,
        h: usize,
        sps: &Sps,
    ) {
        // UIT-T H.264 cláusula 8.2.5.2 (Guarda G): se invoca solo si frame_num != PrevRefFrameNum
        // y frame_num != (PrevRefFrameNum + 1) % MaxFrameNum.
        if max_fn == 0 || frame_num == self.prev_ref_frame_num {
            return;
        }
        let start = (self.prev_ref_frame_num + 1) % max_fn;
        let gap = (frame_num + max_fn - start) % max_fn;
        if gap == 0 {
            return;
        }
        // Criterio F: derivación secuencial de POC para los inexistentes (cláusula 8.2.5.2).
        // En el DPB solo se materializan los últimos n = min(gap, cap) <= 16 fotogramas
        // para prevenir ataques DoS de memoria.
        // Derivación de cota: como gap < max_fn, la secuencia de inexistentes contiene a lo
        // sumo una vuelta sobre 0. Si la vuelta ocurre en el tramo omitido (skip_count fotogramas),
        // el primer fotograma superviviente u = (start + skip_count) % max_fn cumple u < prev_frame_num,
        // por lo que compute_poc detecta la vuelta e incrementa prev_frame_num_offset de manera idéntica.
        // Si ocurre en el tramo superviviente, se detecta igualmente al alcanzar 0.
        // Por tanto, basta evaluar compute_poc únicamente en los n fotogramas supervivientes (n <= 16).
        // El coste se reduce de O(gap * cycle) a O(min(gap, cap) * cycle) <= 16 * 255 = 4080 sumas.
        let cap = max_refs.max(1);
        let n = (gap as usize).min(cap);
        let skip_count = (gap as usize).saturating_sub(n);
        let mut surviving = Vec::with_capacity(n);
        let mut u = (start + skip_count as u32) % max_fn;
        for _ in 0..n {
            let poc = if sps.pic_order_cnt_type != 0 {
                self.poc.compute_poc(sps, false, 1, u, 0, (0, 0))
            } else {
                0
            };
            surviving.push((u, poc));
            u = (u + 1) % max_fn;
        }

        let (cw, ch) = (w, h);
        let cch = alto_plano_croma(sps.chroma_array_type(), ch);
        for (fn_val, poc_val) in surviving {
            let id = next_pic_id();
            self.almacenes.insert(
                0,
                Almacen::de_cuadro(Arc::new(RefFrame {
                    // Uniform grey: the padded plane of a uniform plane is itself.
                    // En las pasadas 4:4:4 de Cb y Cr, el gris de su profundidad (`BitDepthC`).
                    planos: PlanosRef::neutros(
                        crate::profundidades_de_la_pasada(sps, self.plano_color),
                        self.usa_16_bits(sps),
                        (cw + 2 * LPAD) * (ch + 2 * LPAD),
                        (cw / 2 + 2 * CPAD) * (cch + 2 * CPAD),
                    ),
                    cw,
                    ch,
                    cch,
                    frame_num: fn_val,
                    poc: poc_val,
                    mv: Vec::new(),
                    ref_idx: Vec::new(),
                    mv1: Vec::new(),
                    ref_idx1: Vec::new(),
                    ref_col: crate::corte::IdentidadesCol::default(),
                    w4: 0,
                    long_term: false,
                    long_term_idx: 0,
                    non_existing: true,
                    pic_id: id,
                    estructura: Estructura::Cuadro,
                    id_almacen: id,
                    col: Coubicado::Propio,
                })),
            );
            while self.almacenes.len() > cap {
                if let Some(pos) = self
                    .almacenes
                    .iter()
                    .rposition(|a| !cuadro_de(a).is_some_and(RefFrame::is_long_term))
                {
                    self.almacenes.remove(pos);
                } else {
                    break;
                }
            }
        }
        self.prev_ref_frame_num = (frame_num + max_fn - 1) % max_fn;
    }

    /// Inserts the just-decoded picture into the DPB and marks references
    /// (spec clause 8.2.5). With no MMCO commands this is the sliding window (evict the
    /// oldest short-term reference past capacity); with MMCO it is adaptive
    /// marking, including long-term assignment.
    ///
    /// Takes `reference` BY VALUE and MOVES it into the DPB (the caller's local is
    /// dropped right after) — the old `&mut` + `insert(0, reference.clone())` cloned
    /// all three planes (~1.35 MB/frame) a second time, on top of `as_reference`'s
    /// necessary clone. Returns the picture's final `frame_num` (0 after MMCO 5) for
    /// the caller's gap-detection tracking, since `reference` is gone after the move.
    pub(crate) fn apply_ref_marking(
        &mut self,
        mut reference: RefFrame,
        ops: &[Mmco],
        frame_num: u32,
        log2_max_frame_num: u32,
        max_refs: usize,
    ) -> u32 {
        let max = 1i64 << log2_max_frame_num;
        let curr = i64::from(frame_num);
        let pic_num = |rf: &RefFrame| -> i64 {
            let f = i64::from(rf.frame_num);
            if f > curr {
                f - max
            } else {
                f
            }
        };

        if ops.is_empty() {
            // Sliding window: insert the current (short-term) picture, then evict
            // the oldest short-term reference while over capacity (long-term refs
            // are retained).
            let out_fn = reference.frame_num;
            self.almacenes
                .insert(0, Almacen::de_cuadro(Arc::new(reference)));
            while self.almacenes.len() > max_refs {
                if let Some(pos) = self
                    .almacenes
                    .iter()
                    .rposition(|a| !cuadro_de(a).is_some_and(|c| c.long_term))
                {
                    // Park the evicted frame; its planes are reclaimed on the
                    // next picture boundary (see `reclaim_retired`).
                    let evicted = self.almacenes.remove(pos);
                    self.retired.extend(evicted.en_refs());
                } else {
                    break;
                }
            }
            return out_fn;
        }

        // Adaptive marking (MMCO), applied in order.
        for &op in ops {
            match op {
                Mmco::Unref(diff) => {
                    let target = curr - (i64::from(diff) + 1);
                    self.almacenes.retain(|a| {
                        cuadro_de(a).map_or(true, |c| c.long_term || pic_num(c) != target)
                    });
                }
                Mmco::UnrefLong(ltpn) => {
                    self.almacenes.retain(|a| !es_largo_con(a, ltpn));
                }
                Mmco::AssignLong(diff, idx) => {
                    let target = curr - (i64::from(diff) + 1);
                    self.almacenes.retain(|a| !es_largo_con(a, idx));
                    for c in self.almacenes.iter_mut().filter_map(Almacen::cuadro_mut) {
                        if !c.long_term && pic_num(c) == target {
                            // Rare op; make_mut only copies if a slice still holds it.
                            let r = Arc::make_mut(c);
                            r.long_term = true;
                            r.long_term_idx = idx;
                        }
                    }
                }
                Mmco::MaxLong(max_plus1) => {
                    self.almacenes.retain(|a| {
                        !cuadro_de(a)
                            .is_some_and(|c| c.long_term && c.long_term_idx + 1 > max_plus1)
                    });
                }
                Mmco::Reset => {
                    self.almacenes.clear();
                    reference.frame_num = 0;
                }
                Mmco::CurrentLong(idx) => {
                    self.almacenes.retain(|a| !es_largo_con(a, idx));
                    reference.long_term = true;
                    reference.long_term_idx = idx;
                }
            }
        }
        let out_fn = reference.frame_num;
        self.almacenes
            .insert(0, Almacen::de_cuadro(Arc::new(reference)));
        // Safety net so a malformed marking stream can't grow the DPB unbounded.
        let cap = max_refs.max(TOPE_SEGURIDAD_DPB);
        if self.almacenes.len() > cap {
            self.almacenes.truncate(cap);
        }
        out_fn
    }
}

/// El cuadro de un almacén de una secuencia sin campos (siempre presente en ella).
fn cuadro_de(a: &Almacen) -> Option<&RefFrame> {
    a.ref_de(Estructura::Cuadro).map(|r| &**r)
}

/// Cierto si el cuadro del almacén es de largo plazo con `LongTermFrameIdx` igual a `idx`.
fn es_largo_con(a: &Almacen, idx: u32) -> bool {
    cuadro_de(a).is_some_and(|c| c.long_term && c.long_term_idx == idx)
}
