//! Almacén del búfer de imágenes decodificadas (UIT-T H.264 08/2024, cláusula 8.2.4 y cláusula 8.2.5).
//!
//! La norma razona sobre *frames* y *complementary field pairs*: un cuadro o un par de campos con
//! el mismo `frame_num` que ocupan una sola posición del DPB. [`Almacen`] es esa posición.
//!
//! - Con `frame_mbs_only_flag` igual a 1 guarda un único cuadro, y su marcado de referencia vive en
//!   el propio [`Ref`] (`long_term`, `long_term_idx`): es el camino de siempre (`dpb.rs`).
//! - Con campos (`frame_mbs_only_flag` 0) guarda además las referencias de cada campo y su
//!   [`EstadoAlmacen`], que es la fuente de verdad del marcado; las marcas de los [`Ref`] se
//!   copian de él con [`Almacen::sincronizar_refs`] para la decodificación de macrobloques.

// Los almacenes con campos los conecta la decodificación de imágenes de campo; hasta entonces
// solo los usan las pruebas.
#![cfg_attr(not(test), allow(dead_code))]

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::dpb::Ref;
use crate::dpb_campos::{ConEstado, EstadoAlmacen, Marca, Paridad};

/// Estructura de una imagen o de una referencia (UIT-T H.264 08/2024, cláusula 3.52 y cláusula 7.4.3,
/// `field_pic_flag` y `bottom_field_flag`): un cuadro, o uno de sus dos campos.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Estructura {
    /// Cuadro (`field_pic_flag` 0), también el de un SPS con `frame_mbs_only_flag` 1.
    #[default]
    Cuadro,
    /// Campo superior (`field_pic_flag` 1, `bottom_field_flag` 0): las filas pares del cuadro.
    Superior,
    /// Campo inferior (`field_pic_flag` 1, `bottom_field_flag` 1): las filas impares del cuadro.
    Inferior,
}

/// Una posición del DPB: un cuadro, un par complementario de campos o un campo suelto.
///
/// Invariantes:
/// - un almacén de solo cuadros (`con_campos` falso) tiene siempre `cuadro`;
/// - en uno con campos, la marca de cada campo de `estado` coincide con `long_term` y
///   `long_term_idx` de su `Ref` de campo, y las del cuadro con la de sus dos campos
///   (largo plazo solo si los dos lo son con el mismo índice).
#[derive(Debug, Clone)]
pub(crate) struct Almacen {
    /// El cuadro: decodificado como tal, o el entrelazado de los dos campos de un par.
    cuadro: Option<Ref>,
    /// Las referencias de cada campo, por [`Paridad::indice`].
    campos: [Option<Ref>; 2],
    /// Marca, orden y `frame_num` de cada campo (solo con campos).
    estado: EstadoAlmacen,
    /// El marcado vive en `estado` (secuencia con `frame_mbs_only_flag` 0).
    con_campos: bool,
    /// Identidad del almacén (`RefFrame::id_almacen` de todas sus referencias).
    id: u32,
}

impl Almacen {
    /// Almacén de un cuadro de una secuencia sin campos (`frame_mbs_only_flag` 1), o de un
    /// inexistente de esa secuencia (cláusula 8.2.5.2): el marcado vive en el propio cuadro.
    #[must_use]
    pub(crate) fn de_cuadro(cuadro: Ref) -> Self {
        let id = cuadro.id_almacen;
        Self {
            cuadro: Some(cuadro),
            campos: [None, None],
            estado: EstadoAlmacen::default(),
            con_campos: false,
            id,
        }
    }

    /// Almacén de una secuencia con campos: un cuadro con sus dos campos, o un primer campo. Las
    /// referencias reciben el `id_almacen` `id` y las marcas de `estado`.
    #[must_use]
    pub(crate) fn con_campos(
        id: u32,
        cuadro: Option<Ref>,
        campos: [Option<Ref>; 2],
        estado: EstadoAlmacen,
    ) -> Self {
        let mut a = Self {
            cuadro,
            campos,
            estado,
            con_campos: true,
            id,
        };
        a.sincronizar_refs();
        a
    }

    /// La referencia de la estructura pedida, si el almacén la tiene.
    #[must_use]
    pub(crate) fn ref_de(&self, e: Estructura) -> Option<&Ref> {
        match Paridad::de(e) {
            None => self.cuadro.as_ref(),
            Some(p) => self.campos[p.indice()].as_ref(),
        }
    }

    /// El cuadro de una secuencia sin campos (solo pruebas: en ellas el almacén lo tiene siempre).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn cuadro(&self) -> &Ref {
        self.cuadro.as_ref().expect("almacén sin cuadro")
    }

    /// El cuadro que entra en las listas de una imagen de cuadro: siempre en una secuencia sin
    /// campos; con campos, solo si sus dos campos están marcados igual (NOTE de cláusula 8.2.4.2.1,
    /// ).
    #[must_use]
    pub(crate) fn cuadro_para_listas(&self) -> Option<&Ref> {
        if self.con_campos && !self.estado.apto_para_cuadro() {
            return None;
        }
        self.cuadro.as_ref()
    }

    /// Cierto si el marcado vive en el estado (secuencia con campos).
    #[must_use]
    pub(crate) const fn tiene_campos(&self) -> bool {
        self.con_campos
    }

    /// Identidad del almacén.
    #[must_use]
    pub(crate) const fn id(&self) -> u32 {
        self.id
    }

    /// Acceso mutable al cuadro de una secuencia sin campos, para el marcado de largo plazo de las
    /// MMCO (cláusula 8.2.5.4.3), que lo modifica con `Arc::make_mut`.
    pub(crate) fn cuadro_mut(&mut self) -> Option<&mut Ref> {
        self.cuadro.as_mut()
    }

    /// Pone la referencia de un campo y su estado (segundo campo de un par).
    pub(crate) fn poner_campo(&mut self, p: Paridad, campo: Ref, marca: Marca, orden: Option<i32>) {
        self.campos[p.indice()] = Some(campo);
        self.estado.marca[p.indice()] = marca;
        self.estado.orden[p.indice()] = orden;
        self.sincronizar_refs();
    }

    /// Pone el cuadro de un par ya completo.
    pub(crate) fn poner_cuadro(&mut self, cuadro: Ref) {
        self.cuadro = Some(cuadro);
        self.sincronizar_refs();
    }

    /// Copia el marcado de `estado` y el `id_almacen` a las referencias (con `Arc::make_mut`, que
    /// solo copia si una lista de corte aún retiene el `Ref`).
    pub(crate) fn sincronizar_refs(&mut self) {
        if !self.con_campos {
            return;
        }
        let id = self.id;
        for p in Paridad::TODAS {
            let marca = self.estado.marca_de(p);
            if let Some(r) = self.campos[p.indice()].as_mut() {
                ajustar(r, marca.largo(), id);
            }
        }
        let largo_cuadro = match self.estado.marca {
            [Marca::Largo(a), Marca::Largo(b)] if a == b => Some(a),
            _ => None,
        };
        if let Some(r) = self.cuadro.as_mut() {
            ajustar(r, largo_cuadro, id);
        }
    }

    /// Cierto si el almacén ya no tiene ningún campo de referencia (con campos) y debe salir del
    /// DPB.
    #[must_use]
    pub(crate) fn sin_referencias(&self) -> bool {
        self.con_campos && !self.estado.tiene_referencia()
    }

    /// Consume el almacén y devuelve sus referencias, para reciclar sus planos al retirarlo.
    #[must_use]
    pub(crate) fn en_refs(self) -> Vec<Ref> {
        let [s, i] = self.campos;
        self.cuadro.into_iter().chain(s).chain(i).collect()
    }
}

/// Pone en `r` la marca de largo plazo y el `id_almacen`, sin copiar si ya coinciden.
fn ajustar(r: &mut Ref, largo: Option<u32>, id: u32) {
    let (lt, idx) = (largo.is_some(), largo.unwrap_or(0));
    if r.long_term != lt || r.long_term_idx != idx || r.id_almacen != id {
        let m = Arc::make_mut(r);
        m.long_term = lt;
        m.long_term_idx = idx;
        m.id_almacen = id;
    }
}

impl ConEstado for Almacen {
    fn estado(&self) -> &EstadoAlmacen {
        &self.estado
    }
    fn estado_mut(&mut self) -> &mut EstadoAlmacen {
        &mut self.estado
    }
}
