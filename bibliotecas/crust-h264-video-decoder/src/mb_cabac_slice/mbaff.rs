//! Recorrido CABAC de un corte de un cuadro MBAFF, par a par (UIT-T H.264, cláusulas 7.3.4, 7.4.4 y
//! cláusula 9.3.3.1.1.1–2).
//!
//! En cada par: `mb_skip_flag` del superior; si se salta, el del inferior por anticipado y, si
//! este no se salta, su `mb_field_decoding_flag`; si no, la bandera del superior. Con eso se fija
//! el modo del par antes de reconstruir su primer macrobloque. `end_of_slice_flag` solo va tras el
//! inferior. Los contextos de las dos banderas salen de [`crate::mbaff_contextos`] y el orden de
//! lectura de [`crate::mbaff_lectura`].

use super::estado::{CorteCabac, PosicionMb, ResultadoMb};
use super::{CTX_MB_SKIP_B, CTX_MB_SKIP_P};
use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::mbaff_contextos::{ctx_modo_par, ctx_salto_mb};
use crate::mbaff_lectura::{
    lectura_tras_superior, lee_fin_de_corte_cabac, InferiorAnticipado, LecturaPar, SaltoMb,
};
use crate::muestra_dec::MuestraDec;
use crate::pares_mbaff::{MitadPar, ModoPar, MB_POR_PAR};

/// `ctxIdxOffset` de `mb_field_decoding_flag` (tabla 9-34).
const CTX_MB_FIELD: usize = 70;

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Recorre los pares de un corte CABAC MBAFF desde `first_mb` (dirección par) hasta
    /// `end_of_slice_flag` o el final del cuadro. Devuelve la dirección siguiente.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si el corte no empieza en un superior, y los de cada macrobloque.
    pub(super) fn recorrer_cabac_mbaff(
        &mut self,
        corte: &mut CorteCabac<'_, M>,
        first_mb: usize,
        is_p: bool,
    ) -> Result<usize, MbError> {
        let total = self.mb_w * self.mb_h;
        let inter = is_p || self.is_b;
        let mut addr = first_mb;
        while addr < total {
            if addr % MB_POR_PAR != 0 {
                return Err(MbError::Inconsistent("par MBAFF partido"));
            }
            let (superior, inferior) = (addr, addr + 1);
            let salto_superior = if inter {
                self.salto_cabac_mbaff(corte, superior, None)?
            } else {
                SaltoMb::Codificado
            };
            let mut salto_anticipado = None;
            match lectura_tras_superior(salto_superior) {
                LecturaPar::ModoSuperior => {
                    let modo = self.bandera_campo_cabac(corte, superior)?;
                    self.fijar_modo_par(superior, modo)?;
                }
                LecturaPar::AnticiparInferior => {
                    let leido = match self.salto_cabac_mbaff(corte, inferior, None)? {
                        SaltoMb::Saltado => InferiorAnticipado::Saltado,
                        SaltoMb::Codificado => InferiorAnticipado::Codificado(
                            self.bandera_campo_cabac(corte, superior)?,
                        ),
                    };
                    let par = leido.resolver(self.modo_inferido_par(superior)?);
                    self.fijar_modo_par(superior, par.modo())?;
                    salto_anticipado = Some(par.tomar_salto_inferior());
                }
            }
            self.mb_cabac_mbaff(corte, superior, salto_superior, is_p)?;
            let salto_inferior = match salto_anticipado {
                Some(salto) => salto,
                None if inter => {
                    let modo = self.modo_par_mbaff(superior)?;
                    self.salto_cabac_mbaff(corte, inferior, Some(modo))?
                }
                None => SaltoMb::Codificado,
            };
            let fin = self.mb_cabac_mbaff(corte, inferior, salto_inferior, is_p)?;
            addr = self.siguiente_mb(inferior);
            if fin {
                break;
            }
        }
        Ok(addr)
    }

    /// Modo ya fijado del par de `addr`.
    ///
    /// # Errors
    /// `MbError::Inconsistent` fuera de un cuadro MBAFF o si el par aún no tiene modo.
    fn modo_par_mbaff(&self, addr: usize) -> Result<ModoPar, MbError> {
        self.mbaff()
            .and_then(|e| e.mapa.modo_de_mb(addr))
            .ok_or(MbError::Inconsistent("modo del par MBAFF sin fijar"))
    }

    /// Decodifica `mb_skip_flag` del macrobloque `addr` con el contexto de pares (9-7). Con
    /// `modo` `None` el par aún no tiene bandera y el contexto infiere su modo (cláusula 7.4.4). Un
    /// macrobloque saltado queda anotado en las rejillas del corte en el momento, porque el
    /// inferior de su par puede consultarlo antes de reconstruirlo.
    ///
    /// # Errors
    /// `MbError::Inconsistent` fuera de un cuadro MBAFF o con una dirección fuera del cuadro.
    fn salto_cabac_mbaff(
        &mut self,
        corte: &mut CorteCabac<'_, M>,
        addr: usize,
        modo: Option<ModoPar>,
    ) -> Result<SaltoMb, MbError> {
        let e = self.mbaff().ok_or(MbError::Inconsistent("cuadro MBAFF"))?;
        let superior_propio = addr - addr % MB_POR_PAR;
        let mb_skip = &corte.rejillas.mb_skip;
        let inc = ctx_salto_mb(
            e.geometria,
            addr,
            modo,
            |superior| {
                self.mb_en_corte(superior)
                    .then(|| e.mapa.modo_de_mb(superior))
                    .flatten()
            },
            |vecino| {
                // El superior del mismo par ya tiene su bandera de salto, aunque aún no se haya
                // reconstruido.
                if !(self.mb_en_corte(vecino) || (vecino == superior_propio && vecino != addr)) {
                    return None;
                }
                let (x, y) = e.geometria.casilla(vecino)?;
                let saltado = *mb_skip.get(self.idx_mb(x, y))?;
                Some(if saltado {
                    SaltoMb::Saltado
                } else {
                    SaltoMb::Codificado
                })
            },
        )
        .ok_or(MbError::Inconsistent("dirección MBAFF"))?;
        let base = if self.is_b {
            CTX_MB_SKIP_B
        } else {
            CTX_MB_SKIP_P
        };
        if corte.cab.decode_decision(base + inc) == 0 {
            return Ok(SaltoMb::Codificado);
        }
        let (mb_x, mb_y) = self.casilla_de(addr);
        let casilla = self.idx_mb(mb_x, mb_y);
        let rejillas = &mut corte.rejillas;
        *rejillas
            .mb_skip
            .get_mut(casilla)
            .ok_or(MbError::Inconsistent("mb_skip"))? = true;
        if self.is_b {
            *rejillas
                .mb_direct
                .get_mut(casilla)
                .ok_or(MbError::Inconsistent("mb_direct"))? = true;
        }
        // Un salto no lleva `mb_qp_delta`: el contexto del siguiente vuelve a cero (cláusula 9.3.3.1.1.5).
        corte.last_delta_qp = 0;
        Ok(SaltoMb::Saltado)
    }

    /// Decodifica `mb_field_decoding_flag` del par de `superior` (cláusula 9.3.3.1.1.2, 9-8).
    ///
    /// # Errors
    /// `MbError::Inconsistent` fuera de un cuadro MBAFF.
    fn bandera_campo_cabac(
        &mut self,
        corte: &mut CorteCabac<'_, M>,
        superior: usize,
    ) -> Result<ModoPar, MbError> {
        let e = self.mbaff().ok_or(MbError::Inconsistent("cuadro MBAFF"))?;
        let inc = ctx_modo_par(e.geometria, superior, |vecino| {
            self.mb_en_corte(vecino)
                .then(|| e.mapa.modo_de_mb(vecino))
                .flatten()
        });
        Ok(if corte.cab.decode_decision(CTX_MB_FIELD + inc) != 0 {
            ModoPar::Campo
        } else {
            ModoPar::Cuadro
        })
    }

    /// Decodifica o reconstruye el macrobloque `addr`, cuyo par ya tiene modo, según su
    /// `mb_skip_flag` ya leído. Devuelve `end_of_slice_flag`, que solo lleva el inferior.
    ///
    /// # Errors
    /// Los de la decodificación del macrobloque.
    fn mb_cabac_mbaff(
        &mut self,
        corte: &mut CorteCabac<'_, M>,
        addr: usize,
        salto: SaltoMb,
        is_p: bool,
    ) -> Result<bool, MbError> {
        let mitad = if addr % MB_POR_PAR == 0 {
            MitadPar::Superior
        } else {
            MitadPar::Inferior
        };
        corte
            .cab
            .omitir_fin_de_corte(!lee_fin_de_corte_cabac(mitad));
        if salto == SaltoMb::Saltado {
            self.saltar_mb_mbaff(addr)?;
            return Ok(corte.cab.fin_de_corte());
        }
        let (mbx, mby) = self.empezar_mb_mbaff(addr)?;
        corte.cab.fijar_campo_mb(self.campo);
        let pos = PosicionMb {
            addr,
            casilla: self.idx_mb(mbx, mby),
            mbx,
            mby,
            left: self.mb_a(mbx, mby),
            top: self.mb_b(mbx, mby),
        };
        let resultado = if is_p {
            self.mb_cabac_p_codificado(corte, pos)?
        } else if self.is_b {
            self.mb_cabac_b_codificado(corte, pos)?
        } else if let Some(qs) = self.sp.filter(|s| s.es_si).map(|s| s.qs) {
            self.mb_cabac_corte_si(corte, pos, qs)?
        } else {
            ResultadoMb::Intra(Self::mb_type_cabac_i(corte, pos)?)
        };
        let fin = match resultado {
            ResultadoMb::Terminado(fin) => fin,
            ResultadoMb::Intra(mb_type) => self.mb_cabac_intra(corte, pos, mb_type)?,
        };
        if corte.cab.nivel_desbordado() {
            return Err(MbError::Unsupported(
                "coeff_abs_level_minus1 fuera de rango",
            ));
        }
        Ok(fin)
    }
}

/// Casillas A de la caché `CACHE30` para las filas de bloques 0 a 3, y casillas B para las
/// columnas 0 a 3 (las mismas que llenan p.rs y b.rs fuera de MBAFF).
const CACHE_A: [usize; 4] = [6, 12, 18, 24];
const CACHE_B: [usize; 4] = [1, 2, 3, 4];
/// Bloques 4×4 por lado de macrobloque y filas de luma por bloque.
const BLOQUES_LADO: usize = 4;

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Llena las casillas A y B de la caché de vecinos de `ref_idx_lX` y `mvd_lX` de una lista
    /// en un cuadro MBAFF (cláusula 9.3.3.1.1.6 y cláusula 9.3.3.1.1.7):
    /// - el vecino de cada fila sale de la tabla 6-4 (`VecinosMb`), no de la rejilla en trama;
    /// - `ref_idx` se guarda ya como 0 o 1 según `refIdxZeroFlagN` (9-12 y 9-13), y −1 si no
    ///   predice de la lista;
    /// - el componente vertical de `mvd`, como su magnitud en las unidades del MB actual (9-15 a
    ///   9-17).
    ///
    /// Los lectores de la caché solo miran `ref > 0`, `ref >= 0` y la magnitud del `mvd`.
    pub(super) fn llenar_cache_mbaff(
        &self,
        mb_ref: &[[i8; 16]],
        mb_mvd: &[[[i16; 2]; 16]],
        refc: &mut [i8; 30],
        mvdc: &mut [[i16; 2]; 30],
    ) {
        use crate::mbaff_contextos::{abs_mvd_comp, ref_idx_cero, ComponenteMvd};
        let Some(e) = self.mbaff() else {
            return;
        };
        let v = &e.vecinos;
        let modo = |(x, y): (usize, usize)| e.modo_casilla(x, y, self.mb_w);
        let Some(actual) = modo(v.casilla) else {
            return;
        };
        let mut poner = |ci: usize, n: crate::mbaff_estado::Vecino, columna: usize| {
            let (Some(vecino), Some(rr), Some(mm)) = (
                modo((n.mb_x, n.mb_y)),
                mb_ref.get(self.idx_mb(n.mb_x, n.mb_y)),
                mb_mvd.get(self.idx_mb(n.mb_x, n.mb_y)),
            ) else {
                return;
            };
            let bi = (n.y_w / BLOQUES_LADO) * BLOQUES_LADO + columna;
            let r = rr[bi];
            refc[ci] = if r < 0 {
                r
            } else {
                i8::from(!ref_idx_cero(actual, vecino, r))
            };
            let [mx, my] = mm[bi];
            let vertical = abs_mvd_comp(actual, vecino, ComponenteMvd::Vertical, my);
            mvdc[ci] = [mx, i16::try_from(vertical).unwrap_or(i16::MAX)];
        };
        for (fila, &ci) in CACHE_A.iter().enumerate() {
            if let Some(n) = v.a[fila * BLOQUES_LADO] {
                poner(ci, n, BLOQUES_LADO - 1);
            }
        }
        if let Some(n) = v.b {
            for (columna, &ci) in CACHE_B.iter().enumerate() {
                poner(ci, n, columna);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::corte::FiltroCorte;
    use crate::mb16::{FrameDecoder, GridPool, ParametrosCuadro, Profundidades};
    use crate::pares_mbaff::ModoPar::{Campo, Cuadro};
    use alloc::vec;
    use alloc::vec::Vec;

    /// cláusula 9.3.3.1.1.6 (9-12 y 9-13) y cláusula 9.3.3.1.1.7 (9-15 a 9-17), con los vecinos de la tabla 6-4.
    /// Cuadro de 3×4 MB: el par izquierdo (3) es de campo y el de encima (1), de cuadro. El MB en
    /// curso, 8 (casilla (1, 2)), es de cuadro: su A de las filas de luma 0, 4, 8 y 12 cae en el
    /// superior izquierdo (yN par) con yM = yN >> 1, filas de bloque 0, 0, 1 y 1.
    #[test]
    fn la_cache_mbaff_lee_los_vecinos_de_la_tabla_6_4_en_unidades_del_mb_actual() {
        let mut p = ParametrosCuadro::para_prueba(26, 0);
        (p.mb_w, p.mb_h) = (3, 4);
        let mut fd: FrameDecoder<u8, true> =
            FrameDecoder::with_pool(p, GridPool::default(), Profundidades::OCHO);
        fd.iniciar_no_lineal(Vec::new()).unwrap();
        fd.iniciar_mbaff().unwrap();
        fd.registrar_corte(0, FiltroCorte::POR_DEFECTO);
        let mapa = &mut fd.mbaff_mut().unwrap().mapa;
        for (par, modo) in [Cuadro, Cuadro, Cuadro, Campo, Cuadro]
            .into_iter()
            .enumerate()
        {
            mapa.fijar_modo(2 * par, modo).unwrap();
        }
        for addr in 0..8 {
            fd.marcar_mb(addr).unwrap();
        }
        fd.preparar_mb_mbaff(8).unwrap();
        let mut mb_ref = vec![[-1i8; 16]; 12];
        let mut mb_mvd = vec![[[0i16; 2]; 16]; 12];
        // Superior izquierdo, casilla (0, 2): bloque (fila 0, col 3) con refIdx 1 de campo, que es
        // «cero» para un MB de cuadro (9-13: refIdx > 1), y (fila 1, col 3) con refIdx 3.
        let izq = fd.idx_mb(0, 2);
        (mb_ref[izq][3], mb_ref[izq][7]) = (1, 3);
        mb_mvd[izq][3] = [-4, -5];
        // Encima, casilla (1, 1), de cuadro como el actual: sin cambios.
        let arriba = fd.idx_mb(1, 1);
        mb_ref[arriba][12..16].copy_from_slice(&[0, 1, 2, -1]);
        mb_mvd[arriba][13] = [7, -9];
        let (mut refc, mut mvdc) = ([-1i8; 30], [[0i16; 2]; 30]);
        fd.llenar_cache_mbaff(&mb_ref, &mb_mvd, &mut refc, &mut mvdc);
        assert_eq!([refc[6], refc[12], refc[18], refc[24]], [0, 0, 1, 1]);
        // 9-15: vecino de campo y actual de cuadro, la magnitud vertical se dobla.
        assert_eq!((mvdc[6], mvdc[12]), ([-4, 10], [-4, 10]));
        assert_eq!([refc[1], refc[2], refc[3], refc[4]], [0, 1, 1, -1]);
        assert_eq!(mvdc[2], [7, 9]);
    }
}
