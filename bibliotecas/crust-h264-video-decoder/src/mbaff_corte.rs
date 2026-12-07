//! Recorrido de los cortes de un cuadro MBAFF, par a par (UIT-T H.264, cláusula 7.3.4 y cláusula 7.4.4).
//!
//! Los macrobloques se recorren en orden de direcciones: el superior y luego el inferior de cada
//! par. Antes de reconstruir el primero de un par se fija su modo, cuadro o campo, que comparten
//! los dos. Este recorrido no usa las rutas rápidas del barrido en trama (decisión del diseño de MBAFF):
//! ni tiras de saltos por segmentos de fila, ni trabajos diferidos, ni desbloqueo intercalado. El
//! cuadro MBAFF se decodifica en modo no lineal y se filtra entero al cerrarlo.

use crust_h264_common::BitReader;

use crate::dpb_campos::Paridad;
use crate::mb16::FrameDecoder;
use crate::mbaff_lectura::lee_modo_cavlc;
use crate::mbaff_listas::Vista;
use crate::muestra_dec::MuestraDec;
use crate::pares_mbaff::{MitadPar, ModoPar, MB_POR_PAR};
use crate::MbError;

/// Mitad del par de la dirección `addr` (cláusula 6.4.10: el superior tiene dirección par).
fn mitad_de(addr: usize) -> MitadPar {
    if addr % MB_POR_PAR == 0 {
        MitadPar::Superior
    } else {
        MitadPar::Inferior
    }
}

/// Dirección del macrobloque superior del par de `addr`.
fn superior_de(addr: usize) -> usize {
    addr - addr % MB_POR_PAR
}

/// `mb_field_decoding_flag` (cláusula 7.4.4): 1 es un par de campo.
fn modo_de_bandera(campo: bool) -> ModoPar {
    if campo {
        ModoPar::Campo
    } else {
        ModoPar::Cuadro
    }
}

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Fija el modo del par de `addr`.
    ///
    /// # Errors
    /// Los de [`crate::pares_mbaff::MapaParesMbaff::fijar_modo`], y `MbError::Inconsistent` fuera
    /// de un cuadro MBAFF.
    pub(crate) fn fijar_modo_par(&mut self, addr: usize, modo: ModoPar) -> Result<(), MbError> {
        self.mbaff_mut()
            .ok_or(MbError::Inconsistent("cuadro MBAFF"))?
            .mapa
            .fijar_modo(superior_de(addr), modo)
    }

    /// Modo inferido de un par cuyos dos macrobloques se saltan (cláusula 7.4.4): el del par izquierdo,
    /// si no el del de arriba, del mismo corte; si no, cuadro.
    ///
    /// # Errors
    /// `MbError::Inconsistent` fuera de un cuadro MBAFF o con una dirección fuera del cuadro.
    pub(crate) fn modo_inferido_par(&self, addr: usize) -> Result<ModoPar, MbError> {
        let e = self.mbaff().ok_or(MbError::Inconsistent("cuadro MBAFF"))?;
        e.geometria
            .inferir_modo(addr, |superior| {
                self.mb_en_corte(superior)
                    .then(|| e.mapa.modo_de_mb(superior))
                    .flatten()
            })
            .ok_or(MbError::Inconsistent("dirección MBAFF"))
    }

    /// Empieza el macrobloque `addr`: lo anota en el corte, resuelve sus vecinos y devuelve su
    /// casilla.
    ///
    /// # Errors
    /// Los de [`Self::marcar_mb`] y [`Self::preparar_mb_mbaff`].
    pub(crate) fn empezar_mb_mbaff(&mut self, addr: usize) -> Result<(usize, usize), MbError> {
        self.marcar_mb(addr)?;
        self.preparar_mb_mbaff(addr)?;
        self.activar_vista_mbaff(self.vista_de_mb(addr)?);
        let casilla = self.casilla_de(addr);
        if self.is_b {
            self.preparar_col_mbaff(casilla);
        }
        Ok(casilla)
    }

    /// La vista del macrobloque `addr`, cuyo par ya tiene modo: un macrobloque de campo ve los
    /// campos de su paridad, el superior del par el superior (cláusula 8.4.2.1); uno de cuadro, los
    /// cuadros.
    ///
    /// # Errors
    /// `MbError::Inconsistent` fuera de un cuadro MBAFF o si el par no tiene modo.
    fn vista_de_mb(&self, addr: usize) -> Result<Vista, MbError> {
        let modo = self
            .mbaff()
            .and_then(|e| e.mapa.modo_de_mb(addr))
            .ok_or(MbError::Inconsistent("modo del par MBAFF sin fijar"))?;
        Ok(match modo {
            ModoPar::Cuadro => Vista::Cuadro,
            ModoPar::Campo if addr % MB_POR_PAR == 0 => Vista::Campo(Paridad::Superior),
            ModoPar::Campo => Vista::Campo(Paridad::Inferior),
        })
    }

    /// Guarda el QP del macrobloque `(mb_x, mb_y)` para el desbloqueo.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si `mb_qp` no cubre la casilla.
    fn guardar_qp_mbaff(&mut self, mb_x: usize, mb_y: usize, qp: u8) -> Result<(), MbError> {
        let i = self.idx_mb(mb_x, mb_y);
        *self
            .mb_qp
            .get_mut(i)
            .ok_or(MbError::Inconsistent("mb_qp"))? = qp;
        Ok(())
    }

    /// Reconstruye el macrobloque saltado `addr` (`P_Skip` o `B_Skip`), cuyo par ya tiene modo.
    /// Hereda el QP en curso.
    ///
    /// # Errors
    /// Los de empezar el macrobloque y los de la reconstrucción del salto.
    pub(crate) fn saltar_mb_mbaff(&mut self, addr: usize) -> Result<(), MbError> {
        let (mb_x, mb_y) = self.empezar_mb_mbaff(addr)?;
        if self.is_b {
            self.decode_b_skip(mb_x, mb_y)?;
        } else {
            self.decode_p_skip(mb_x, mb_y)?;
        }
        self.guardar_qp_mbaff(mb_x, mb_y, self.cur_qp)
    }

    /// Salta el superior `superior` de un par cuyo inferior también se salta: los dos toman el
    /// modo inferido.
    ///
    /// # Errors
    /// Los de inferir y fijar el modo, y los de [`Self::saltar_mb_mbaff`].
    fn saltar_superior_inferido(&mut self, superior: usize) -> Result<(), MbError> {
        let modo = self.modo_inferido_par(superior)?;
        self.fijar_modo_par(superior, modo)?;
        self.saltar_mb_mbaff(superior)
    }

    /// Recorre un corte CAVLC de un cuadro MBAFF desde `first_mb` (ya en direcciones de
    /// macrobloque, `first_mb_in_slice × 2`) hasta el final de sus datos (cláusula 7.3.4). Devuelve la
    /// dirección siguiente al último macrobloque.
    ///
    /// La bandera de campo va delante del primer macrobloque codificado de cada par: en el
    /// superior, o en el inferior si el superior se saltó (`lee_modo_cavlc`). Un superior saltado
    /// espera a esa bandera para reconstruirse; si el inferior también se salta, el par toma el
    /// modo inferido.
    ///
    /// # Errors
    /// `MbError::Truncated` si una tira de saltos pasa del final del cuadro;
    /// `MbError::Inconsistent` si un superior saltado no va seguido de su inferior; y los de
    /// cada macrobloque.
    pub(crate) fn decode_slice_cavlc_mbaff(
        &mut self,
        r: &mut BitReader,
        is_p: bool,
        first_mb: usize,
    ) -> Result<usize, MbError> {
        let total = self.mb_w * self.mb_h;
        self.slice_first_mb = first_mb;
        // D4: sin trabajos diferidos.
        self.edc_active = false;
        let mut addr = first_mb;
        while addr < total {
            let mut tira = 0;
            let mut superior_pendiente = None;
            if is_p || self.is_b {
                tira = r.read_ue()?;
                for _ in 0..tira {
                    if addr >= total {
                        return Err(MbError::Truncated);
                    }
                    match mitad_de(addr) {
                        MitadPar::Superior => superior_pendiente = Some(addr),
                        MitadPar::Inferior => {
                            if let Some(superior) = superior_pendiente.take() {
                                self.saltar_superior_inferido(superior)?;
                            }
                            self.saltar_mb_mbaff(addr)?;
                        }
                    }
                    addr = self.siguiente_mb(addr);
                }
                // Una tira que acaba el corte: un superior pendiente no tiene inferior codificado.
                if addr >= total || (tira > 0 && !r.more_rbsp_data()) {
                    if let Some(superior) = superior_pendiente {
                        self.saltar_superior_inferido(superior)?;
                    }
                    break;
                }
            }
            if lee_modo_cavlc(mitad_de(addr), tira) {
                let modo = modo_de_bandera(r.read_bit()?);
                self.fijar_modo_par(addr, modo)?;
            }
            if let Some(superior) = superior_pendiente {
                if superior + 1 != addr {
                    return Err(MbError::Inconsistent("par MBAFF partido"));
                }
                self.saltar_mb_mbaff(superior)?;
            }
            let (mb_x, mb_y) = self.empezar_mb_mbaff(addr)?;
            if self.is_b {
                self.decode_b_mb(r, mb_x, mb_y)?;
            } else {
                self.decode_mb(r, mb_x, mb_y, is_p)?;
            }
            // PARCHE DE CONFORMIDAD: un I_PCM se filtra con QPY = 0 (cláusula 8.7.2.2).
            let qp = if core::mem::take(&mut self.pcm_qp_pending) {
                crate::qp::qp_prima_de_i_pcm(self.qp_bd)
            } else {
                self.cur_qp
            };
            self.guardar_qp_mbaff(mb_x, mb_y, qp)?;
            addr = self.siguiente_mb(addr);
            if !r.more_rbsp_data() {
                break;
            }
        }
        Ok(addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_mitad_y_el_superior_salen_de_la_paridad_de_la_direccion() {
        assert_eq!(mitad_de(6), MitadPar::Superior);
        assert_eq!(mitad_de(7), MitadPar::Inferior);
        assert_eq!((superior_de(6), superior_de(7)), (6, 6));
        assert_eq!(modo_de_bandera(true), ModoPar::Campo);
    }
}
