//! Desbloqueo de un cuadro MBAFF (F7 del diseño de 1.1): las rejillas del decodificador como
//! fuente del filtro literal de `crust_h264_common::deblock::mbaff` (cláusula 8.7 con `MbaffFrameFlag` 1).
//!
//! Las rejillas van por casilla: el macrobloque `addr` de un cuadro MBAFF ocupa la casilla
//! `(par % ancho, 2 · (par / ancho) + addr % 2)`, y sus bloques 4×4 son los suyos (en un MB de
//! campo, filas de su campo), que es lo que el filtro espera.

use crust_h264_common::deblock::mbaff::{
    filtrar_cuadro_mbaff, FuenteMbaff, MbMbaff, ModoFiltroCorte, MovimientoBloque, PlanosMbaff,
};
use crust_h264_common::FueraDeRango;

use crate::corte::{DatosCorte, IdcFiltro};
use crate::dpb::IdImagen;
use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::mb_inter::b_directo::campo_referido_mbaff;
use crate::muestra_dec::MuestraDec;
use crate::pares_mbaff::{ModoPar, MB_POR_PAR};

/// Bloques 4×4 por lado de un macrobloque.
const BLOQUES_LADO: usize = 4;

/// Las rejillas de un cuadro MBAFF ya decodificado, con la rejilla de QP del plano que se filtra.
struct Fuente<'a, M: MuestraDec, const MBAFF: bool> {
    fd: &'a FrameDecoder<M, MBAFF>,
    qp: &'a [u8],
}

/// Casilla del macrobloque `addr` de un cuadro MBAFF de `mb_w` macrobloques de ancho (cláusula 6.4.10).
fn casilla(addr: usize, mb_w: usize) -> (usize, usize) {
    let par = addr / MB_POR_PAR;
    let ancho = mb_w.max(1);
    (par % ancho, MB_POR_PAR * (par / ancho) + addr % MB_POR_PAR)
}

/// Índice en las rejillas de bloques del bloque 4×4 `bloque` (`x + 4 · y`) del macrobloque `addr`.
fn indice_bloque(addr: usize, bloque: usize, mb_w: usize) -> usize {
    let (x, y) = casilla(addr, mb_w);
    let w4 = mb_w * BLOQUES_LADO;
    (BLOQUES_LADO * y + bloque / BLOQUES_LADO) * w4 + BLOQUES_LADO * x + bloque % BLOQUES_LADO
}

/// Bloques 4×4 del bloque de transformada de luma que contiene `bloque`: él solo, o con
/// `transform_size_8x8_flag` los cuatro de su 8×8.
fn bloques_de_transformada(bloque: usize, t8: bool) -> ([usize; 4], usize) {
    if !t8 {
        return ([bloque; 4], 1);
    }
    let esquina = ((bloque / BLOQUES_LADO) & !1) * BLOQUES_LADO + ((bloque % BLOQUES_LADO) & !1);
    (
        [
            esquina,
            esquina + 1,
            esquina + BLOQUES_LADO,
            esquina + BLOQUES_LADO + 1,
        ],
        4,
    )
}

/// Imagen a la que apunta `ref_idx` (negativo: ninguna) en un macrobloque con las listas de
/// cuadros `ids` de su corte: el cuadro, o en un MB de campo el campo de cláusula 8.4.2.1. `None` si el
/// índice se sale de la lista.
fn imagen_referida(
    ids: &[IdImagen],
    ref_idx: i32,
    campo: bool,
    mitad: usize,
) -> Option<Option<IdImagen>> {
    let Ok(r) = usize::try_from(ref_idx) else {
        return Some(None);
    };
    let id = if campo {
        ids.get(r >> 1)
            .map(|c| campo_referido_mbaff(*c, mitad, ref_idx))
    } else {
        ids.get(r).copied()
    };
    id.map(Some)
}

impl<M: MuestraDec, const MBAFF: bool> Fuente<'_, M, MBAFF> {
    /// Índice en las rejillas de macrobloque.
    fn indice_mb(&self, addr: usize) -> usize {
        let (x, y) = casilla(addr, self.fd.mb_w);
        y * self.fd.mb_w + x
    }

    fn indice_bloque(&self, addr: usize, bloque: usize) -> usize {
        indice_bloque(addr, bloque, self.fd.mb_w)
    }

    fn es_campo(&self, addr: usize) -> bool {
        self.fd
            .mbaff()
            .is_some_and(|e| e.mapa.modo_de_mb(addr) == Some(ModoPar::Campo))
    }

    fn corte(&self, addr: usize) -> Result<Option<(usize, &DatosCorte)>, FueraDeRango> {
        let Ok(c) = self.fd.cortes.corte_de(addr) else {
            return Ok(None);
        };
        let datos = self.fd.cortes.get(c).ok_or(FueraDeRango("corte MBAFF"))?;
        Ok(Some((c, datos)))
    }
}

impl<M: MuestraDec, const MBAFF: bool> FuenteMbaff for Fuente<'_, M, MBAFF> {
    type Id = IdImagen;

    fn mb(&self, addr: usize) -> Result<Option<MbMbaff>, FueraDeRango> {
        let Some((c, datos)) = self.corte(addr)? else {
            return Ok(None);
        };
        let idx = self.indice_mb(addr);
        let inter = self
            .fd
            .inter_y
            .get(self.indice_bloque(addr, 0))
            .ok_or(FueraDeRango("inter_y MBAFF"))?;
        Ok(Some(MbMbaff {
            campo: self.es_campo(addr),
            // cláusula 8.7.2.1: un macrobloque de un corte SP o SI da el mismo bS que uno intra.
            intra: !inter || datos.sp_si,
            t8: *self.fd.mb_t8x8.get(idx).ok_or(FueraDeRango("t8 MBAFF"))?,
            qp_prima: *self.qp.get(idx).ok_or(FueraDeRango("qp MBAFF"))?,
            corte: u32::try_from(c).map_err(|_| FueraDeRango("corte MBAFF"))?,
            filtro: match datos.filtro.idc {
                IdcFiltro::Activo => ModoFiltroCorte::Activo,
                IdcFiltro::Desactivado => ModoFiltroCorte::Desactivado,
                IdcFiltro::SinBordesEntreCortes => ModoFiltroCorte::SinBordesEntreCortes,
            },
            desplazamientos: datos.filtro.desplazamientos,
        }))
    }

    fn coeficientes(&self, addr: usize, bloque: usize) -> Result<bool, FueraDeRango> {
        let t8 = *self
            .fd
            .mb_t8x8
            .get(self.indice_mb(addr))
            .ok_or(FueraDeRango("t8 MBAFF"))?;
        let (bloques, n) = bloques_de_transformada(bloque, t8);
        for &b in &bloques[..n] {
            let n = self
                .fd
                .nnz_y
                .get(self.indice_bloque(addr, b))
                .ok_or(FueraDeRango("nnz MBAFF"))?;
            if *n > 0 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn movimiento(
        &self,
        addr: usize,
        bloque: usize,
    ) -> Result<MovimientoBloque<IdImagen>, FueraDeRango> {
        const FUERA: FueraDeRango = FueraDeRango("movimiento MBAFF");
        let Some((_, datos)) = self.corte(addr)? else {
            return Err(FUERA);
        };
        let i = self.indice_bloque(addr, bloque);
        let (campo, mitad) = (self.es_campo(addr), addr % MB_POR_PAR);
        let imagen = |ids: &[IdImagen], r: i32| imagen_referida(ids, r, campo, mitad).ok_or(FUERA);
        let fd = self.fd;
        let r0 = *fd.ref_idx_y.get(i).ok_or(FUERA)?;
        let mv0 = *fd.mv_y.get(i).ok_or(FUERA)?;
        // Solo un corte B tiene lista 1: la rejilla puede guardar la de otro corte.
        let (r1, mv1) = if datos.ids1.is_empty() {
            (-1, (0, 0))
        } else {
            (
                *fd.ref_idx1.get(i).ok_or(FUERA)?,
                *fd.mv1.get(i).ok_or(FUERA)?,
            )
        };
        Ok(MovimientoBloque {
            refs: [imagen(&datos.ids0, r0)?, imagen(&datos.ids1, r1)?],
            mv: [mv0, mv1],
        })
    }
}

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Filtro de desbloqueo de un cuadro MBAFF entero, al cerrarlo (cláusula 8.7).
    ///
    /// # Errors
    /// `MbError::Inconsistent` si las rejillas o los planos no cubren el cuadro.
    pub(crate) fn deblock_mbaff(&mut self) -> Result<(), MbError> {
        let qp_plano = self.qp_filtro_del_plano();
        let desplazamientos = self.desplazamientos_qp_croma();
        let alto_croma = self.alto_croma_filtro();
        let mut y = core::mem::take(&mut self.rec_y);
        let mut u = core::mem::take(&mut self.rec_u);
        let mut v = core::mem::take(&mut self.rec_v);
        let resultado = {
            let fuente = Fuente {
                fd: self,
                qp: qp_plano.as_deref().unwrap_or(&self.mb_qp),
            };
            let planos = PlanosMbaff {
                y: &mut y,
                u: &mut u,
                v: &mut v,
                mb_w: self.mb_w,
                mb_h: self.mb_h,
                alto_croma,
                profundidades: self.bits,
            };
            filtrar_cuadro_mbaff(planos, &fuente, desplazamientos)
        };
        self.rec_y = y;
        self.rec_u = u;
        self.rec_v = v;
        Ok(resultado?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::almacen::Estructura;

    /// cláusula 6.4.10: dirección 2 · par + mitad; los pares van en orden de trama.
    #[test]
    fn la_casilla_y_el_bloque_de_cada_direccion_mbaff() {
        assert_eq!(casilla(0, 3), (0, 0));
        assert_eq!(casilla(1, 3), (0, 1));
        assert_eq!(casilla(5, 3), (2, 1));
        assert_eq!(casilla(6, 3), (0, 2));
        // MB 5 (casilla (2, 1)), bloque (1, 2): fila de bloques 4 + 2, columna 8 + 1; w4 = 12.
        assert_eq!(indice_bloque(5, 1 + 4 * 2, 3), 6 * 12 + 9);
    }

    #[test]
    fn el_bloque_de_transformada_8x8_reune_sus_cuatro_4x4() {
        assert_eq!(bloques_de_transformada(9, false).1, 1);
        assert_eq!(bloques_de_transformada(9, false).0[0], 9);
        // El 4×4 (1, 2) está en el 8×8 de abajo a la izquierda: 8, 9, 12 y 13.
        assert_eq!(bloques_de_transformada(9, true), ([8, 9, 12, 13], 4));
        assert_eq!(bloques_de_transformada(15, true), ([10, 11, 14, 15], 4));
    }

    #[test]
    fn la_referencia_de_un_mb_de_campo_es_un_campo_de_su_cuadro() {
        let cuadro = |n| IdImagen {
            id_almacen: n,
            estructura: Estructura::Cuadro,
        };
        let ids = [cuadro(4), cuadro(9)];
        assert_eq!(imagen_referida(&ids, -1, true, 0), Some(None));
        assert_eq!(imagen_referida(&ids, 1, false, 0), Some(Some(cuadro(9))));
        assert_eq!(imagen_referida(&ids, 2, false, 0), None);
        // MB inferior de campo, refIdx 3: cuadro 1, paridad opuesta (superior).
        let campo = imagen_referida(&ids, 3, true, 1).flatten().unwrap();
        assert_eq!(
            (campo.id_almacen, campo.estructura),
            (9, Estructura::Superior)
        );
        assert_eq!(imagen_referida(&ids, 4, true, 1), None);
    }
}
