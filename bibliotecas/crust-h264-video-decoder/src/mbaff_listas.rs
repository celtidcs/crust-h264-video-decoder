//! Referencias de los macrobloques de campo de un cuadro MBAFF (UIT-T H.264, cláusula 8.4.2.1).
//!
//! Un macrobloque de campo predice desde campos, no desde cuadros: para `refIdxLX`, el cuadro
//! (o par de campos) es `RefPicListX[refIdxLX >> 1]`, y el campo es el de la misma paridad que
//! el macrobloque si `refIdxLX % 2 == 0` y el de la paridad opuesta si no. Las listas de campo
//! se construyen una vez por corte, una por paridad, con `2 · n` entradas. Al empezar cada
//! macrobloque, la lista activa del decodificador se intercambia (`mem::swap`, sin copias) con la
//! de su vista: cuadro, campo superior o campo inferior.
//!
//! Con la vista cambian también el POC del macrobloque (el del campo de su paridad, para los
//! pesos implícitos de cláusula 8.4.2.3.1) y `campo`/`estructura` (barrido de campo, contextos CABAC de
//! campo y tabla 8-10).

use alloc::vec::Vec;

use crate::almacen::Estructura;
use crate::dpb_campos::Paridad;
use crate::error::DecodeError;
use crate::mb16::FrameDecoder;
use crate::mb_inter::b_directo::ModoCol;
use crate::muestra_dec::MuestraDec;
use crate::pares_mbaff::MB_POR_PAR;
use crate::Ref;

/// Listas que ve el macrobloque en curso.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Vista {
    /// Macrobloque de cuadro: las listas del corte.
    #[default]
    Cuadro,
    /// Macrobloque de campo de esa paridad: las listas de campos.
    Campo(Paridad),
}

impl Vista {
    /// Índice en [`ListasMbaff::poc`]: 0 cuadro, 1 superior y 2 inferior.
    const fn indice(self) -> usize {
        match self {
            Self::Cuadro => 0,
            Self::Campo(p) => 1 + p.indice(),
        }
    }

    /// La estructura de la imagen que predice el macrobloque.
    const fn estructura(self) -> Estructura {
        match self {
            Self::Cuadro => Estructura::Cuadro,
            Self::Campo(Paridad::Superior) => Estructura::Superior,
            Self::Campo(Paridad::Inferior) => Estructura::Inferior,
        }
    }
}

/// Listas de campos del corte en curso de un cuadro MBAFF, y la vista activa.
#[derive(Debug, Default)]
pub(crate) struct ListasMbaff {
    /// `[paridad][lista]`. Mientras una vista de campo está activa, su par de listas está en el
    /// decodificador y aquí quedan las del cuadro.
    campos: [[Vec<Ref>; 2]; 2],
    /// POC de cada vista: el del cuadro y los de sus campos superior e inferior (cláusula 8.2.1).
    poc: [i32; 3],
    /// La vista cuyas listas están en el decodificador.
    activa: Vista,
    /// `RefPicList1[0]` como imagen coubicada del directo (tabla 8-6).
    col: ColMbaff,
}

/// `RefPicList1[0]` de un corte B de un cuadro MBAFF, tal como lo usa la tabla 8-6. `sup_mas_cerca`
/// es `topAbsDiffPOC < bottomAbsDiffPOC` (8-175 y 8-176), con el POC del cuadro actual.
#[derive(Debug, Default)]
enum ColMbaff {
    /// Sin lista 1 (corte P o I).
    #[default]
    Sin,
    /// Un cuadro decodificado (un cuadro MBAFF: sus pares pueden ser de campo).
    Cuadro { cuadro: Ref, sup_mas_cerca: bool },
    /// Un par complementario de campos decodificados (superior, inferior).
    Campos {
        campos: [Ref; 2],
        sup_mas_cerca: bool,
    },
}

/// Imagen coubicada de un macrobloque de un cuadro MBAFF y cómo se pasa de sus filas de bloques a
/// las de esa imagen (tablas 8-6 y 8-8): fila coubicada `base + modo.fila(by - 4 · mb_y)`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ColDeMb {
    /// Índice de [`Paridad`] del campo elegido, o `None` si es el cuadro.
    pub(crate) campo: Option<usize>,
    pub(crate) modo: ModoCol,
    pub(crate) base: usize,
}

/// [`ColDeMb`] del macrobloque de la casilla `(mb_x, mb_y)`, de campo si `mb_campo`, cuando
/// `RefPicList1[0]` es un cuadro (`x_campo`: si su par coubicado es de campo,
/// `fieldDecodingFlagX`) o un par de campos (`x_campo` es `None`). Tabla 8-8, filas AFRM:
/// - cuadro y par X de cuadro, o campo y par X de campo: `CurrMbAddr`, `yM = yCol`, `One_To_One`;
/// - MB de cuadro y par X de campo: `mbAddrCol6` (8-182), del campo más cercano, con
///   `yM = 8 · (CurrMbAddr % 2) + 4 · (yCol / 8)`, `Fld_To_Frm`;
/// - MB de campo y par X de cuadro: `mbAddrCol7` (8-183), `yM = (2 · yCol) % 16`, `Frm_To_Fld`;
/// - con un par de campos: `mbAddrCol5` (8-181), el campo más cercano con `Fld_To_Frm` en un MB
///   de cuadro y el de su paridad con `One_To_One` en uno de campo.
pub(crate) fn col_de_mb(
    (mb_y, mb_campo): (usize, bool),
    x_campo: Option<bool>,
    sup_mas_cerca: bool,
) -> ColDeMb {
    const B: usize = 4;
    let (fila_par, mitad) = (mb_y / MB_POR_PAR, mb_y % MB_POR_PAR);
    let cercano = usize::from(!sup_mas_cerca);
    match (x_campo, mb_campo) {
        (Some(x), actual) if x == actual => ColDeMb {
            campo: None,
            modo: ModoCol::Igual,
            base: B * mb_y,
        },
        (Some(_), false) => ColDeMb {
            campo: None,
            modo: ModoCol::CuadroDeCampo,
            base: B * (MB_POR_PAR * fila_par + cercano) + 2 * mitad,
        },
        (Some(_), true) => ColDeMb {
            campo: None,
            modo: ModoCol::CampoDeCuadro,
            base: 2 * B * fila_par,
        },
        (None, false) => ColDeMb {
            campo: Some(cercano),
            modo: ModoCol::CuadroDeCampo,
            base: B * fila_par + 2 * mitad,
        },
        (None, true) => ColDeMb {
            campo: Some(mitad),
            modo: ModoCol::Igual,
            base: B * fila_par,
        },
    }
}

impl ListasMbaff {
    /// Listas de un corte. `campos_de` da los campos (superior, inferior) de un cuadro de las
    /// listas; `poc` son los de [`Self::poc`].
    ///
    /// # Errors
    /// `Inconsistent` si a un cuadro de las listas le falta alguno de sus campos de referencia.
    pub(crate) fn nuevas(
        listas: [&[Ref]; 2],
        poc: [i32; 3],
        campos_de: impl Fn(&Ref) -> Option<[Ref; 2]>,
    ) -> Result<Self, DecodeError> {
        let mut campos: [[Vec<Ref>; 2]; 2] = Default::default();
        for paridad in Paridad::TODAS {
            for (lista, cuadros) in listas.iter().enumerate() {
                campos[paridad.indice()][lista] = lista_de_campos(cuadros, paridad, &campos_de)?;
            }
        }
        Ok(Self {
            campos,
            poc,
            activa: Vista::Cuadro,
            col: ColMbaff::Sin,
        })
    }
}

/// La lista de campos de los macrobloques de campo de paridad `paridad` (cláusula 8.4.2.1): por cada
/// cuadro, primero su campo de la misma paridad (`refIdx` par) y después el opuesto (impar).
///
/// # Errors
/// `Inconsistent` si a un cuadro le falta alguno de sus campos de referencia.
pub(crate) fn lista_de_campos(
    cuadros: &[Ref],
    paridad: Paridad,
    campos_de: impl Fn(&Ref) -> Option<[Ref; 2]>,
) -> Result<Vec<Ref>, DecodeError> {
    let mut lista = Vec::with_capacity(2 * cuadros.len());
    for cuadro in cuadros {
        let campos = campos_de(cuadro).ok_or(DecodeError::Inconsistent(
            "campos de un cuadro de referencia MBAFF",
        ))?;
        lista.push(campos[paridad.indice()].clone());
        lista.push(campos[paridad.opuesta().indice()].clone());
    }
    Ok(lista)
}

impl crate::Decoder {
    /// Las listas de campos de un corte de un cuadro MBAFF a partir de sus listas de cuadros. Los
    /// campos de cada cuadro salen de su almacén del DPB; `orden` son los POC de los campos del
    /// cuadro actual y `poc`, el suyo.
    ///
    /// # Errors
    /// `Inconsistent` si a un cuadro le falta algún campo o el cuadro actual algún POC.
    pub(crate) fn listas_mbaff(
        &self,
        listas: [&[Ref]; 2],
        orden: crate::poc::OrdenCampos,
        poc: i32,
    ) -> Result<ListasMbaff, DecodeError> {
        let (Some(sup), Some(inf)) = (orden.superior, orden.inferior) else {
            return Err(DecodeError::Inconsistent(
                "POC de los campos del cuadro MBAFF",
            ));
        };
        ListasMbaff::nuevas(listas, [poc, sup, inf], |cuadro| {
            let almacen = self
                .almacenes
                .iter()
                .find(|a| a.id() == cuadro.id_almacen)?;
            Some([
                almacen.ref_de(Estructura::Superior)?.clone(),
                almacen.ref_de(Estructura::Inferior)?.clone(),
            ])
        })
    }
}

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Fija las listas de campos del corte que empieza, después de `begin_slice` y
    /// `set_b_context`: la vista activa vuelve a ser la del cuadro, que es la que acaban de poner.
    pub(crate) fn fijar_listas_mbaff(&mut self, mut listas: ListasMbaff) {
        listas.col = self.col_mbaff(&listas);
        if let Some(e) = self.mbaff_mut() {
            e.listas = listas;
        }
        self.campo = false;
        self.estructura = Estructura::Cuadro;
    }

    /// `RefPicList1[0]` del corte como imagen coubicada (tabla 8-6), con la lista 1 de cuadros
    /// que acaba de poner `set_b_context`.
    fn col_mbaff(&self, listas: &ListasMbaff) -> ColMbaff {
        let Some(r1) = self.refs1.first() else {
            return ColMbaff::Sin;
        };
        let dist = |poc: i32| (i64::from(poc) - i64::from(listas.poc[0])).abs();
        match &r1.col {
            crate::dpb::Coubicado::DeLosCampos([sup, inf]) => ColMbaff::Campos {
                sup_mas_cerca: dist(sup.poc) < dist(inf.poc),
                campos: [sup.clone(), inf.clone()],
            },
            _ => {
                // Los campos de RefPicList1[0] son el primero de cada lista 1 de campos.
                let primero = |p: Paridad| listas.campos[p.indice()][1].first().map(|c| c.poc);
                let (sup, inf) = (primero(Paridad::Superior), primero(Paridad::Inferior));
                ColMbaff::Cuadro {
                    cuadro: r1.clone(),
                    sup_mas_cerca: dist(sup.unwrap_or(r1.poc)) < dist(inf.unwrap_or(r1.poc)),
                }
            }
        }
    }

    /// Fija la imagen coubicada del macrobloque B de la casilla `(mb_x, mb_y)`, ya con su vista
    /// activa (`campo`), y su paso de filas (F6 del diseño de 1.1; tablas 8-6 y 8-8).
    pub(crate) fn preparar_col_mbaff(&mut self, (mb_x, mb_y): (usize, usize)) {
        let Some(e) = self.mbaff() else {
            return;
        };
        let (col_pic, c) = match &e.listas.col {
            ColMbaff::Sin => (None, None),
            ColMbaff::Cuadro {
                cuadro,
                sup_mas_cerca,
            } => {
                let x = cuadro.ref_col.mb_de_campo(mb_x, mb_y).unwrap_or(false);
                let c = col_de_mb((mb_y, self.campo), Some(x), *sup_mas_cerca);
                (Some(cuadro.clone()), Some(c))
            }
            ColMbaff::Campos {
                campos,
                sup_mas_cerca,
            } => {
                let c = col_de_mb((mb_y, self.campo), None, *sup_mas_cerca);
                (c.campo.and_then(|i| campos.get(i)).cloned(), Some(c))
            }
        };
        self.col_pic = col_pic;
        if let Some(c) = c {
            self.modo_col = c.modo;
            self.col_base = c.base;
            self.col_y4 = 4 * mb_y;
        }
    }

    /// Activa la vista del macrobloque en curso: intercambia las listas, el POC y
    /// `campo`/`estructura` (F0 y F1 del diseño de 1.1). No hace nada fuera de MBAFF.
    pub(crate) fn activar_vista_mbaff(&mut self, vista: Vista) {
        // El campo y no `mbaff_mut`: el préstamo ha de dejar libres `refs` y `refs1`.
        let Some(e) = self.estado_mbaff.as_deref_mut().filter(|_| MBAFF) else {
            return;
        };
        let l = &mut e.listas;
        if l.activa != vista {
            // Un intercambio se deshace repitiéndolo: primero vuelven las listas del cuadro.
            for v in [l.activa, vista] {
                if let Vista::Campo(p) = v {
                    let [c0, c1] = &mut l.campos[p.indice()];
                    core::mem::swap(&mut self.refs, c0);
                    core::mem::swap(&mut self.refs1, c1);
                }
            }
            l.activa = vista;
            self.cur_poc = l.poc[vista.indice()];
            self.iw00 = None;
        }
        self.campo = vista != Vista::Cuadro;
        self.estructura = vista.estructura();
    }

    /// `refIdxLXWP` de la ponderación explícita (8-284 y 8-285): `refIdxLX >> 1` en un
    /// macrobloque de campo de un cuadro MBAFF; `refIdxLX` en cualquier otro.
    #[inline]
    pub(crate) fn ref_idx_wp(&self, ref_idx: usize) -> usize {
        if self.campo && self.mbaff().is_some() {
            ref_idx >> 1
        } else {
            ref_idx
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dpb::RefFrame;
    use alloc::sync::Arc;

    /// Referencia de prueba que se reconoce por su POC.
    fn r(poc: i32) -> Ref {
        Arc::new(RefFrame {
            poc,
            ..RefFrame::default()
        })
    }

    /// Campos de prueba: el cuadro `p` tiene los campos `10p` (superior) y `10p + 1` (inferior).
    fn campos(c: &Ref) -> Option<[Ref; 2]> {
        (c.poc >= 0).then(|| [r(10 * c.poc), r(10 * c.poc + 1)])
    }

    fn pocs(l: &[Ref]) -> Vec<i32> {
        l.iter().map(|x| x.poc).collect()
    }

    /// cláusula 8.4.2.1 («RefPicList[refIdx >> 1]» y la paridad por `refIdx % 2`): con los
    /// cuadros 1 y 2, el superior ve sup1, inf1, sup2, inf2 y el inferior inf1, sup1, inf2, sup2.
    #[test]
    fn la_lista_de_campos_alterna_la_paridad_del_mb_y_la_opuesta() {
        let cuadros = [r(1), r(2)];
        let sup = lista_de_campos(&cuadros, Paridad::Superior, campos).unwrap();
        let inf = lista_de_campos(&cuadros, Paridad::Inferior, campos).unwrap();
        assert_eq!(pocs(&sup), [10, 11, 20, 21]);
        assert_eq!(pocs(&inf), [11, 10, 21, 20]);
    }

    /// Tabla 8-8, filas AFRM, para el MB inferior (casilla fila 3, par 1)
    /// y la fila de bloques j = 3 (yCol = 12, la esquina de `direct_8x8_inference`).
    #[test]
    fn el_coubicado_de_un_mb_mbaff_sigue_la_tabla_8_8() {
        let c = |actual_campo, x, sup| col_de_mb((3, actual_campo), x, sup);
        let fila = |d: &ColDeMb, j: usize| d.base + d.modo.fila(j);
        // Mismo modo: CurrMbAddr, yM = yCol: casilla 3, fila 3 → 4·3 + 3.
        let d = c(false, Some(false), true);
        assert_eq!((d.modo, fila(&d, 3)), (ModoCol::Igual, 15));
        assert_eq!(fila(&c(true, Some(true), true), 3), 15);
        // Cuadro con par X de campo: mbAddrCol6 (8-182) → superior si está más cerca;
        // yM = 8 · 1 + 4 · (12 / 8) = 12 → fila 3 del MB de la casilla 2 (o 3).
        let d = c(false, Some(true), true);
        assert_eq!((d.modo, fila(&d, 3)), (ModoCol::CuadroDeCampo, 4 * 2 + 3));
        assert_eq!(fila(&c(false, Some(true), false), 3), 4 * 3 + 3);
        // Campo con par X de cuadro: mbAddrCol7 (8-183) = 2 · (Curr / 2) + yCol / 8 → casilla 3;
        // yM = (2 · 12) % 16 = 8 → fila 2.
        let d = c(true, Some(false), true);
        assert_eq!((d.modo, fila(&d, 3)), (ModoCol::CampoDeCuadro, 4 * 3 + 2));
        // Con yCol = 4: casilla 2, yM = 8 → fila 2.
        assert_eq!(fila(&d, 1), 4 * 2 + 2);
        // Par de campos: mbAddrCol5 (8-181) = par 1 del campo. Cuadro: el más cercano con
        // yM = 12 → fila 4 + 3; campo: el de su paridad (inferior) con yM = yCol.
        let d = c(false, None, false);
        assert_eq!(
            (d.campo, d.modo, fila(&d, 3)),
            (Some(1), ModoCol::CuadroDeCampo, 7)
        );
        let d = c(true, None, true);
        assert_eq!((d.campo, d.modo, fila(&d, 3)), (Some(1), ModoCol::Igual, 7));
    }

    /// Tabla 8-6 (cuadro decodificado: colPic es RefPicList1[0]) y 8-8 (AFRM, par X de campo):
    /// un MB de cuadro lee el MB del campo más cercano (8-175, 8-176 y 8-182).
    #[test]
    fn el_mb_de_cuadro_con_el_par_coubicado_de_campo_lee_el_campo_mas_cercano() {
        use crate::mb16::{GridPool, ParametrosCuadro, Profundidades};
        let mut p = ParametrosCuadro::para_prueba(26, 0);
        (p.mb_w, p.mb_h) = (1, 2);
        let mut fd: FrameDecoder<u8, true> =
            FrameDecoder::with_pool(p, GridPool::default(), Profundidades::OCHO);
        fd.iniciar_mbaff().unwrap();
        let ids = crate::corte::IdentidadesCol::de_cortes(alloc::vec![(0, Vec::new(), Vec::new())])
            .con_pares_mbaff(1, alloc::vec![true]);
        let r1 = Arc::new(RefFrame {
            poc: 30,
            w4: 4,
            ref_col: ids,
            ..RefFrame::default()
        });
        fd.begin_slice(26, alloc::vec![r(1)], 1);
        fd.set_b_context(alloc::vec![r1], 1, false, 7, 0, true);
        // Campos de RefPicList1[0]: POC 300 (superior) y 301; el actual, 7: el superior.
        let listas = ListasMbaff::nuevas([&fd.refs, &fd.refs1], [7, 70, 71], campos).unwrap();
        fd.fijar_listas_mbaff(listas);
        fd.activar_vista_mbaff(Vista::Cuadro);
        fd.preparar_col_mbaff((0, 1));
        assert_eq!(fd.modo_col, ModoCol::CuadroDeCampo);
        assert_eq!((fd.col_base, fd.col_y4), (2, 4));
        assert_eq!(fd.col_pic.as_ref().map(|c| c.poc), Some(30));
    }

    #[test]
    fn un_cuadro_sin_campos_se_rechaza() {
        assert!(lista_de_campos(&[r(1), r(-1)], Paridad::Superior, campos).is_err());
    }

    #[test]
    fn la_vista_intercambia_listas_poc_y_estructura_y_vuelve_al_cuadro() {
        use crate::mb16::{GridPool, ParametrosCuadro, Profundidades};
        let mut p = ParametrosCuadro::para_prueba(26, 0);
        (p.mb_w, p.mb_h) = (1, 2);
        let mut fd: FrameDecoder<u8, true> =
            FrameDecoder::with_pool(p, GridPool::default(), Profundidades::OCHO);
        fd.iniciar_mbaff().unwrap();
        fd.begin_slice(26, alloc::vec![r(1), r(2)], 2);
        fd.set_b_context(alloc::vec![r(3)], 1, true, 7, 0, true);
        let listas = ListasMbaff::nuevas([&fd.refs, &fd.refs1], [7, 70, 71], campos).unwrap();
        fd.fijar_listas_mbaff(listas);
        fd.activar_vista_mbaff(Vista::Campo(Paridad::Inferior));
        assert_eq!(pocs(&fd.refs), [11, 10, 21, 20]);
        assert_eq!(pocs(&fd.refs1), [31, 30]);
        assert_eq!((fd.cur_poc, fd.campo), (71, true));
        assert_eq!(fd.estructura, Estructura::Inferior);
        assert_eq!(fd.ref_idx_wp(3), 1);
        fd.activar_vista_mbaff(Vista::Campo(Paridad::Superior));
        assert_eq!(pocs(&fd.refs), [10, 11, 20, 21]);
        assert_eq!(fd.cur_poc, 70);
        fd.activar_vista_mbaff(Vista::Cuadro);
        assert_eq!(pocs(&fd.refs), [1, 2]);
        assert_eq!(pocs(&fd.refs1), [3]);
        assert_eq!((fd.cur_poc, fd.campo), (7, false));
        assert_eq!(fd.ref_idx_wp(3), 3);
    }
}
