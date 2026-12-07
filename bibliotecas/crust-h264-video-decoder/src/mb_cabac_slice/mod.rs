//! Decodificación de los cortes CABAC (UIT-T H.264 cláusulas 7.3.4, 7.3.5 y cláusula 9.3).
//!
//! `FrameDecoder::decode_slice_data_cabac` registra el corte y recorre sus macrobloques en
//! `decode_slice_cabac_inner`, que prepara el estado del corte (`estado`), reparte cada
//! macrobloque y avanza. Cada tipo de macrobloque vive en su módulo: `p` (`P_Skip` y P inter),
//! `b` (`B_Skip`, directo, `B_8x8` y particiones) e `intra` (`I_PCM`, `I_16x16`, `I_4x4` e `I_8x8`,
//! comunes a los tres tipos de corte). Aquí quedan también lo que comparten (`ctxIdxInc` de los
//! vecinos y caché de coeficientes) y la media de bits por macrobloque que usa el reparto
//! entre caminos de decodificación (`note_slice_density`).

use crate::cabac_residuo::{NZC_CACHE, TAM_CACHE_NZC};
use crate::constantes::{indice_nnz_croma, ANCHO_CROMA_MB, NNZ_POR_MB};
use crate::error::MbError;
use crate::mb16::FrameDecoder;

pub use estado::ArranqueCorte;

/// `ctxIdxOffset` de `mb_skip_flag` en los cortes P (UIT-T H.264, tabla 9-34).
const CTX_MB_SKIP_P: usize = 11;
/// `ctxIdxOffset` de `mb_skip_flag` en los cortes B (tabla 9-34).
const CTX_MB_SKIP_B: usize = 24;
/// `ctxIdxOffset` del prefijo de `mb_type` en los cortes B (tabla 9-34).
const CTX_MB_TYPE_B: usize = 27;
/// `ctxIdxOffset` de `transform_size_8x8_flag` (tabla 9-34).
const CTX_TRANSFORM_8X8: usize = 399;
/// Primer `mb_type` intra de un corte P (tabla 7-13: 5 = `I_NxN` en la numeración del corte I).
const MB_TYPE_P_PRIMER_INTRA: u32 = 5;
/// `mb_type` de `I_PCM` en la numeración del corte I (tabla 7-11).
const MB_TYPE_I_PCM: u32 = 25;
/// Muestras de luma de un `I_PCM`: 16 × 16 (cláusula 7.3.5).
const MUESTRAS_I_PCM_LUMA: usize = 256;
/// Bits de un byte.
const BITS_POR_BYTE: usize = 8;

/// Bytes de muestras de un `I_PCM` (cláusula 7.3.5): 256 `pcm_sample_luma` de `BitDepthY` bits y, si hay
/// croma, `croma = (BitDepthC, MbHeightC)`: `2 · MbWidthC · MbHeightC` `pcm_sample_chroma` de
/// `BitDepthC` bits (128 en 4:2:0, 256 en 4:2:2). Son siempre bytes enteros (múltiplos de 8).
fn bytes_i_pcm(bits_luma: u32, croma: Option<(u32, usize)>) -> usize {
    let bits = MUESTRAS_I_PCM_LUMA * bits_luma as usize
        + croma.map_or(0, |(b, alto)| 2 * ANCHO_CROMA_MB * alto * b as usize);
    bits / BITS_POR_BYTE
}

#[cfg(test)]
mod bytes_i_pcm_tests {
    use super::bytes_i_pcm;

    /// Alta profundidad (f′): los bytes de un `I_PCM` siguen a las profundidades (cláusula 7.3.5).
    #[test]
    fn los_bytes_de_i_pcm_siguen_a_la_profundidad() {
        assert_eq!(bytes_i_pcm(8, Some((8, 8))), 384);
        assert_eq!(bytes_i_pcm(8, None), 256);
        assert_eq!(bytes_i_pcm(10, Some((10, 8))), 480);
        assert_eq!(bytes_i_pcm(9, Some((10, 8))), 288 + 160);
        assert_eq!(bytes_i_pcm(14, None), 448);
        // 4:2:2 (criterio i): 256 muestras de croma, RawMbBits de la ec. 7-7.
        assert_eq!(bytes_i_pcm(8, Some((8, 16))), 512);
        assert_eq!(bytes_i_pcm(10, Some((10, 16))), 640);
    }
}
/// Bytes de muestras de un `I_PCM` con `ChromaArrayType` 3 (cláusula 7.3.5): 256 muestras de cada plano,
/// cada una con la profundidad de su plano (`bits`: Y, Cb y Cr).
fn bytes_i_pcm_444(bits: [u32; 3]) -> usize {
    bits.iter()
        .map(|&b| MUESTRAS_I_PCM_LUMA * b as usize)
        .sum::<usize>()
        / BITS_POR_BYTE
}

/// `coded_block_pattern` que se infiere para un `I_PCM`: croma 2 y luma 15 (cláusula 7.4.5).
const CBP_I_PCM: u8 = (2 << 4) | 15;
/// Coeficientes no nulos que se infieren en cada bloque de un `I_PCM` (cláusula 9.3.3.1.1.9).
const NNZ_I_PCM: u8 = 16;
/// Categorías intra de la rejilla `cat` (vecinos del `ctxIdxInc` de `mb_type` I, cláusula 9.3.3.1.1.3).
const CATEGORIA_I_NXN: u8 = 0;
/// Categoría de un `I_16x16`; con `I_PCM` son las que cuentan como «no `I_NxN`».
const CATEGORIA_I_16X16: u8 = 2;
/// Categoría de un `I_PCM`.
const CATEGORIA_I_PCM: u8 = 25;
/// Valor de la caché de coeficientes para un bloque no disponible (vecino fuera del corte).
const NZC_NO_DISPONIBLE: u8 = 0xff;
/// Peso de la densidad anterior en la media exponencial de bits por macrobloque: tres cuartos
/// del valor anterior y un cuarto del corte nuevo, para que un corte atípico no cambie el modo.
const PESO_DENSIDAD_ANTERIOR: f64 = 0.75;

mod b;
mod estado;
mod intra;
mod mbaff;
mod p;
mod residuo444;

use estado::{CorteCabac, PosicionMb, RejillasCorte, ResultadoMb};

/// `condTermFlagN` de un macrobloque vecino (UIT-T H.264 08/2024, cláusula 9.3.3.1.1): 0 si el vecino no
/// está disponible (`None`); si lo está, 1 cuando su valor en `tabla` cumple la condición de la
/// cláusula del elemento sintáctico (`cumple`) y 0 si no.
///
/// # Errors
/// `MbError::Inconsistent(nombre)` si `tabla` no cubre la dirección de un vecino disponible.
#[inline]
fn cond_term_flag<T: Copy>(
    tabla: &[T],
    vecino: Option<usize>,
    cumple: impl Fn(T) -> bool,
    nombre: &'static str,
) -> Result<usize, MbError> {
    Ok(valor_vecino(tabla, vecino, nombre)?.map_or(0, |v| usize::from(cumple(v))))
}

/// Valor de `tabla` para un macrobloque vecino: `Ok(None)` si el vecino no está disponible y
/// `Ok(Some(valor))` si lo está.
///
/// # Errors
/// `MbError::Inconsistent(nombre)` si `tabla` no cubre la dirección de un vecino disponible: eso
/// no es «no disponible» y no se trata como tal.
#[inline]
fn valor_vecino<T: Copy>(
    tabla: &[T],
    vecino: Option<usize>,
    nombre: &'static str,
) -> Result<Option<T>, MbError> {
    vecino
        .map(|n| tabla.get(n).copied().ok_or(MbError::Inconsistent(nombre)))
        .transpose()
}

/// Bit de `coded_block_pattern` del bloque 8×8 de la fila `y_w / 8` y la columna derecha.
const fn bit_cbp_derecho(y_w: usize) -> usize {
    (y_w / 8) * 2 + 1
}

impl<M: crate::muestra_dec::MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// `coded_block_pattern` del vecino A tal como lo lee [`parse_cbp_cabac_formato`]: los bits 1
    /// y 3 son los de los bloques 8×8 de A de los bloques 0 y 2 del macrobloque en curso, y los de
    /// croma, los del macrobloque A (cláusula 9.3.3.1.1.4). En trama son los del macrobloque `left`. En
    /// MBAFF cada bloque 8×8 de A sale de su muestra `(-1, 0)` o `(-1, 8)` por la tabla 6-4, que
    /// en un par mixto cae en otro macrobloque o en otra fila.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si `mb_cbp` no cubre el vecino.
    fn cbp_izquierdo(&self, mb_cbp: &[u8], left: Option<usize>) -> Result<Option<u8>, MbError> {
        let Some(v) = self.mbaff().map(|e| &e.vecinos) else {
            return valor_vecino(mb_cbp, left, "mb_cbp");
        };
        let de = |n: Option<crate::mbaff_estado::Vecino>| {
            n.map(|n| {
                let c = mb_cbp
                    .get(self.idx_mb(n.mb_x, n.mb_y))
                    .copied()
                    .ok_or(MbError::Inconsistent("mb_cbp"))?;
                Ok::<_, MbError>((c, (c >> bit_cbp_derecho(n.y_w)) & 1))
            })
            .transpose()
        };
        let (Some((c0, b0)), Some((_, b8))) = (de(v.a[0])?, de(v.a[8])?) else {
            return Ok(None);
        };
        Ok(Some((c0 & 0xF0) | (b0 << 1) | (b8 << 3)))
    }
}

/// Caché de coeficientes no nulos de un macrobloque y sus vecinos A (izquierda) y B (arriba), con
/// la disposición de [`NZC_CACHE`]: las posiciones de los bloques vecinos de los macrobloques
/// disponibles llevan sus valores y el resto `NZC_NO_DISPONIBLE`. De ella salen los `ctxIdxInc` de
/// `coded_block_flag` (cláusula 9.3.3.1.1.9). El vecino de arriba de los bloques de croma de la primera
/// fila es la última fila de croma del macrobloque B (bloques 2-3 en 4:2:0 y 6-7 en 4:2:2,
/// cláusula 6.4.11.5 con `MbHeightC`); `bloques_croma` es 4 en 4:2:0 y 8 en 4:2:2.
///
/// # Errors
/// `MbError::Inconsistent` si `mb_nzc` no cubre un vecino disponible.
#[inline]
fn cache_nzc_vecinos(
    mb_nzc: &[[u8; NNZ_POR_MB]],
    top: Option<usize>,
    left: Option<usize>,
    bloques_croma: usize,
) -> Result<[u8; TAM_CACHE_NZC], MbError> {
    let mut nzc = [NZC_NO_DISPONIBLE; TAM_CACHE_NZC];
    // Primer bloque de la última fila de croma del vecino de arriba (2 en 4:2:0, 6 en 4:2:2).
    let ultima_fila = bloques_croma.saturating_sub(2);
    if let Some(t) = top {
        let tnz = mb_nzc.get(t).ok_or(MbError::Inconsistent("mb_nzc"))?;
        nzc[1..5].copy_from_slice(&tnz[12..16]);
        for c in 0..2 {
            let arriba = NZC_CACHE[indice_nnz_croma(c, 0)] - 8;
            nzc[arriba] = tnz[indice_nnz_croma(c, ultima_fila)];
            nzc[arriba + 1] = tnz[indice_nnz_croma(c, ultima_fila + 1)];
        }
    }
    if let Some(l) = left {
        let lnz = mb_nzc.get(l).ok_or(MbError::Inconsistent("mb_nzc"))?;
        (nzc[8], nzc[16], nzc[24], nzc[32]) = (lnz[3], lnz[7], lnz[11], lnz[15]);
        for c in 0..2 {
            for blk in (0..bloques_croma).step_by(2) {
                nzc[NZC_CACHE[indice_nnz_croma(c, blk)] - 1] = lnz[indice_nnz_croma(c, blk + 1)];
            }
        }
    }
    Ok(nzc)
}

impl<M: crate::muestra_dec::MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// [`cache_nzc_vecinos`] del macrobloque en curso. En MBAFF, la columna A de cada fila de
    /// bloques (luma y croma) sale de su muestra `(-1, y)` por la tabla 6-4: en un par mixto,
    /// filas distintas caen en macrobloques o filas distintos del par izquierdo.
    ///
    /// # Errors
    /// Los de [`cache_nzc_vecinos`] y si `mb_nzc` no cubre un vecino.
    fn cache_nzc(
        &self,
        mb_nzc: &[[u8; NNZ_POR_MB]],
        top: Option<usize>,
        left: Option<usize>,
    ) -> Result<[u8; TAM_CACHE_NZC], MbError> {
        let bloques_croma = self.bloques_croma();
        let mut nzc = cache_nzc_vecinos(mb_nzc, top, left, bloques_croma)?;
        let Some(v) = self.mbaff().map(|e| &e.vecinos) else {
            return Ok(nzc);
        };
        if left.is_none() {
            return Ok(nzc);
        }
        let de = |n: crate::mbaff_estado::Vecino| {
            mb_nzc
                .get(self.idx_mb(n.mb_x, n.mb_y))
                .ok_or(MbError::Inconsistent("mb_nzc"))
        };
        for fila in 0..4 {
            if let Some(n) = v.a[fila * 4] {
                nzc[8 * (fila + 1)] = de(n)?[(n.y_w / 4) * 4 + 3];
            }
        }
        for c in 0..2 {
            for blk in (0..bloques_croma).step_by(2) {
                if let Some(n) = v.a_c[(blk / 2) * 4] {
                    let fuente = indice_nnz_croma(c, (n.y_w / 4) * 2 + 1);
                    nzc[NZC_CACHE[indice_nnz_croma(c, blk)] - 1] = de(n)?[fuente];
                }
            }
        }
        Ok(nzc)
    }

    /// CABAC slice-data decode (docs/cabac-decode-plan.md), brought up brick by brick
    /// against the instrumented openh264 oracle. Phase 1: verify engine init; the
    /// syntax layer (Phase 2+) is WIP. `filtro` son los parámetros del filtro de desbloqueo de
    /// este corte, que quedan registrados con él.
    ///
    /// # Errors
    /// Los de la decodificación de los macrobloques del corte.
    pub fn decode_slice_data_cabac(
        &mut self,
        arranque: ArranqueCorte<'_>,
    ) -> Result<usize, MbError> {
        let first_mb = arranque.first_mb;
        let filtro = arranque.filtro;
        let bytes = arranque.rbsp.len().saturating_sub(arranque.start_byte);
        self.registrar_corte(first_mb, filtro);
        let r = self.decode_slice_cabac_inner(arranque);
        self.note_slice_density(bytes, first_mb, &r);
        r
    }

    /// Feed the D12 dispatch its density signal from a slice just decoded.
    /// Exponentially smoothed so one atypical slice cannot flip the arm, and
    /// only ever read on the NEXT slice — the current one is already committed.
    fn note_slice_density(&mut self, bytes: usize, first_mb: usize, r: &Result<usize, MbError>) {
        let Ok(end) = r else { return };
        let mbs = end.saturating_sub(first_mb);
        if mbs == 0 {
            return;
        }
        let bpm = (bytes * 8) as f64 / mbs as f64;
        self.bits_per_mb = if self.bits_per_mb == 0.0 {
            bpm
        } else {
            PESO_DENSIDAD_ANTERIOR * self.bits_per_mb + (1.0 - PESO_DENSIDAD_ANTERIOR) * bpm
        };
    }

    /// Recorre los macrobloques de un corte CABAC desde `first_mb` hasta `end_of_slice_flag` o
    /// el final de la imagen, y devuelve la dirección siguiente. Cada tipo de macrobloque se
    /// decodifica en su módulo (`p`, `b`, `intra`); aquí solo se prepara el corte, se reparte
    /// cada macrobloque y se avanza.
    ///
    /// # Errors
    /// `MbError::Truncated` si el corte empieza fuera de la imagen, y los de cada macrobloque.
    fn decode_slice_cabac_inner(&mut self, arranque: ArranqueCorte<'_>) -> Result<usize, MbError> {
        let ArranqueCorte {
            rbsp,
            start_byte,
            slice_qp,
            cabac_init_idc,
            is_i,
            is_p,
            first_mb,
            filtro: _,
        } = arranque;
        // En 4:4:4 la reconstrucción no se difiere: las pasadas de Cb y Cr conservan en `nnz_y` los
        // recuentos de Y (ver `modo444`), que los trabajos diferidos reescribirían.
        // Ni las pasadas 4:4:4 ni el bypass (que lee `cur_qp` al reconstruir) se difieren.
        self.edc_active = self.modo_444.is_none() && !self.transform_bypass && self.sp.is_none();
        // Los contextos se inician con Clip3(0, 51, SliceQPY) (cláusula 9.3.1.1); `slice_qp` es QP′Y.
        let slice_qpy = crate::qp::slice_qpy_de_cabac(slice_qp, self.qp_bd);
        let cab = crate::cabac::Cabac::con_estructura(
            rbsp,
            start_byte,
            slice_qpy,
            cabac_init_idc,
            is_i,
            self.campo,
        );
        let (range, _offset) = cab.dbg_state();
        debug_assert_eq!(
            range,
            crate::constantes::CABAC_RANGO_INICIAL,
            "CABAC init range"
        );

        let mbw = self.mb_w;
        let total = self.mb_w * self.mb_h;
        let rejillas = RejillasCorte::tomar(self, total);
        // Multi-slice availability (spec clause 6.4.x): a macroblock before this
        // slice's first_mb is NOT available — for pixel-domain prediction
        // (`nbr_in_slice`, like the CAVLC twin sets) AND for every CABAC ctx
        // neighbour below. The per-slice ctx arrays' defaults are not the
        // "unavailable" value (cat 255 reads as available-I16, mb_cbp 0 as
        // all-zero-cbp, mb_t8x8 is a frame grid…), so the `left`/`top`
        // options themselves are gated on slice membership — one gate that
        // every downstream ctxIdxInc read inherits. Confirmed against ffmpeg
        // on an x264 `--slices 4` stream, which desynced without this.
        self.slice_first_mb = first_mb;
        let mut addr = first_mb;

        // A new slice's first MBs may read grids a previous slice's deferred
        // spans still owe (P-after-B in one picture included).
        self.span_flush()?;
        // `mbw` is `pic_width_in_mbs_minus1 + 1` from the SPS. It cannot be 0 in
        // a conformant stream, but it is a runtime value, so this div+rem pair
        // carried a divide-by-zero panic reachable from a MALFORMED header --
        // on the untrusted-input path, at slice entry. `.max(1)` retires both
        // checks and cannot change a conformant decode.
        let mbw_nz = mbw.max(1);
        let (mut mbx, mut mby) = (addr % mbw_nz, addr / mbw_nz);
        // Slice-invariant B properties, formerly re-derived per macroblock.
        if self.is_b {
            self.edc_flush()?; // drain anything a preceding P slice queued
        }
        let mut corte = CorteCabac {
            cab,
            rejillas,
            last_delta_qp: 0,
            rbsp,
            b_refs_ok: !self.refs.is_empty() && !self.refs1.is_empty(),
            // Reused across macroblocks: MC overwrites every byte it reads back (all
            // B layouts cover the full macroblock), so the per-MB 384-byte zero-init
            // these used to pay was dead. Byte-identity is the guard.
            pred_y: [M::default(); 256],
            c_pred: [[M::default(); crate::constantes::MB_CROMA_MUESTRAS_MAX]; 2],
        };
        // BOUND the entropy-coded loop (fuzzer-surfaced): a mutated stream can
        // never produce decode_terminate and the engine zero-fills forever. The
        // bound needs checking ONCE at entry — every in-loop path that advances
        // `addr` already breaks on `addr >= total` before continuing.
        if addr >= total {
            return Err(MbError::Truncated);
        }
        if self.mbaff().is_some() {
            // MBAFF: el recorrido por pares no difiere trabajos.
            self.edc_active = false;
            let siguiente = self.recorrer_cabac_mbaff(&mut corte, first_mb, is_p)?;
            corte.rejillas.devolver(self);
            return Ok(siguiente);
        }
        loop {
            // A REAL check, not `debug_assert`: it states `addr < total` once per
            // macroblock for everything below. (Until an earlier speed change the grids were also
            // reborrowed as slices of length `total` here so that `[addr]` needed no
            // bounds check; every grid access is now `get`/`get_mut`, and removing the
            // reborrows measured 0.99–1.01 on the CABAC speed set.)
            if addr >= total {
                break;
            }
            // Carried coordinates: one compare-and-wrap replaces the per-MB
            // div+mod pair (and row_hook's own division).
            if mbx == mbw {
                mbx = 0;
                mby += 1;
            }
            // En una imagen no lineal (FMO o ASO) el desbloqueo no puede ir intercalado por filas:
            // las de arriba pueden no estar completas. Se hace entero al cerrar la imagen.
            if self.es_no_lineal() {
                self.marcar_mb(addr)?;
            } else {
                self.row_hook_at(addr, mby)?;
            }
            // Vecinos A y B disponibles: decodificados y del mismo corte (cláusula 6.4.1), por su casilla.
            let pos = PosicionMb {
                addr,
                casilla: self.idx_mb(mbx, mby),
                mbx,
                mby,
                left: self.mb_a(mbx, mby),
                top: self.mb_b(mbx, mby),
            };
            // P y B decodifican aquí sus macrobloques inter; un intra de cualquier corte
            // converge en `mb_cabac_intra` con su `mb_type` en la numeración del corte I.
            let resultado = if is_p {
                self.mb_cabac_p(&mut corte, pos)?
            } else if self.is_b {
                self.mb_cabac_b(&mut corte, pos)?
            } else if let Some(qs) = self.sp.filter(|s| s.es_si).map(|s| s.qs) {
                self.mb_cabac_corte_si(&mut corte, pos, qs)?
            } else {
                ResultadoMb::Intra(Self::mb_type_cabac_i(&mut corte, pos)?)
            };
            let fin_de_corte = match resultado {
                ResultadoMb::Terminado(fin) => fin,
                ResultadoMb::Intra(mb_type) => self.mb_cabac_intra(&mut corte, pos, mb_type)?,
            };
            // Un nivel que pasa del máximo de la norma no se trunca: el corte se rechaza.
            if corte.cab.nivel_desbordado() {
                return Err(MbError::Unsupported(
                    "coeff_abs_level_minus1 fuera de rango",
                ));
            }
            // NextMbAddress (cláusula 8.2.2, ecuación 8-16): sin FMO, el siguiente en orden de barrido.
            let siguiente = self.siguiente_mb(addr);
            if siguiente == addr + 1 {
                mbx += 1;
            } else {
                (mbx, mby) = self.casilla_de(siguiente);
            }
            addr = siguiente;
            if fin_de_corte || addr >= total {
                break;
            }
        }
        self.edc_flush()?; // slice end: no job crosses a slice boundary
                           // Return the pooled slice scratch (an error exit forfeits it — the
                           // next slice then refills fresh allocations, correctness unchanged).
        corte.rejillas.devolver(self);
        Ok(addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// cláusula 9.3.3.1.1.4 con la tabla 6-4: MB de cuadro (8) con el par izquierdo de campo. A de su
    /// bloque 8×8 número 2 es la muestra (-1, 8): el MB de campo superior, yM = 4, su bloque 1.
    #[test]
    fn el_cbp_izquierdo_mbaff_toma_cada_bloque_8x8_de_la_tabla_6_4() {
        use crate::pares_mbaff::ModoPar::{Campo, Cuadro};
        let fd =
            crate::mbaff_intra::tests::cuadro_con_pares([Cuadro, Cuadro, Cuadro, Campo, Cuadro]);
        let mut mb_cbp = vec![0u8; 12];
        mb_cbp[fd.idx_mb(0, 2)] = 0x22;
        mb_cbp[fd.idx_mb(0, 3)] = 0x08;
        assert_eq!(fd.cbp_izquierdo(&mb_cbp, fd.mb_a(1, 2)), Ok(Some(0x2A)));
        mb_cbp[fd.idx_mb(0, 2)] = 0x20;
        assert_eq!(fd.cbp_izquierdo(&mb_cbp, fd.mb_a(1, 2)), Ok(Some(0x20)));
    }

    /// condTermFlagN: 0 sin vecino o con la bandera puesta, 1 si el vecino está y no la tiene
    /// (cláusula 9.3.3.1.1.1); una dirección fuera de la tabla es incoherencia, no un 0 inventado.
    #[test]
    fn cond_term_flag_sigue_la_norma_y_rechaza_indices_fuera_de_rango() {
        let banderas = [true, false];
        let no_puesta = |b: bool| !b;
        assert_eq!(cond_term_flag(&banderas, None, no_puesta, "t"), Ok(0));
        assert_eq!(cond_term_flag(&banderas, Some(0), no_puesta, "t"), Ok(0));
        assert_eq!(cond_term_flag(&banderas, Some(1), no_puesta, "t"), Ok(1));
        assert_eq!(
            cond_term_flag(&banderas, Some(2), no_puesta, "t"),
            Err(MbError::Inconsistent("t"))
        );
    }

    /// `valor_vecino` distingue «sin vecino» (`Ok(None)`) de «tabla que no cubre al vecino».
    #[test]
    fn valor_vecino_no_confunde_indice_ausente_con_vecino_no_disponible() {
        let tabla = [7u8, 9];
        assert_eq!(valor_vecino(&tabla, None, "t"), Ok(None));
        assert_eq!(valor_vecino(&tabla, Some(1), "t"), Ok(Some(9)));
        assert_eq!(
            valor_vecino(&tabla, Some(2), "t"),
            Err(MbError::Inconsistent("t"))
        );
    }

    #[test]
    fn note_slice_density_calcula_suavizado_exponencial() {
        let mut fd = FrameDecoder::new(1, 1, 26, 0, alloc::vec::Vec::new(), 0, false, false, false);
        assert_eq!(fd.bits_per_mb, 0.0);
        fd.note_slice_density(100, 0, &Ok(10));
        // 100 bytes = 800 bits / 10 mbs = 80.0
        assert_eq!(fd.bits_per_mb, 80.0);
        fd.note_slice_density(200, 0, &Ok(10));
        // 0.75 * 80.0 + 0.25 * (1600 / 10) = 60.0 + 40.0 = 100.0
        assert_eq!(fd.bits_per_mb, 100.0);
    }

    #[test]
    fn note_slice_density_ignora_error() {
        let mut fd = FrameDecoder::new(1, 1, 26, 0, alloc::vec::Vec::new(), 0, false, false, false);
        fd.note_slice_density(100, 0, &Err(MbError::Truncated));
        assert_eq!(fd.bits_per_mb, 0.0);
    }
}
