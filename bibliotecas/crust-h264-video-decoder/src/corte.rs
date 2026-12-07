//! Datos de cada corte (*slice*) de la imagen que se decodifica, en un único registro.
//!
//! El desbloqueo de una fila de macrobloques puede ejecutarse cuando la decodificación ya ha
//! entrado en un corte posterior, así que todo lo que el filtro necesita de un corte (su primer
//! macrobloque, sus mapas de referencias y sus parámetros de filtro) se guarda junto y se
//! consulta por el corte dueño de cada macrobloque, nunca por el corte en curso (robustez y filtro por corte).

use alloc::sync::Arc;
use alloc::vec::Vec;

use crust_h264_common::deblock::DesplazamientosFiltro;

use crate::error::MbError;

/// `disable_deblocking_filter_idc` de un corte (UIT-T H.264, cláusula 7.4.3 y cláusula 8.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdcFiltro {
    /// 0: se filtran todos los bordes de los macrobloques del corte.
    Activo,
    /// 1: no se filtra ningún borde de los macrobloques del corte.
    Desactivado,
    /// 2: se filtran, salvo los bordes con un macrobloque de otro corte.
    SinBordesEntreCortes,
}

impl IdcFiltro {
    /// Interpreta el valor leído de la cabecera del corte; `None` si no es 0, 1 ni 2.
    #[must_use]
    pub fn desde_sintaxis(valor: u32) -> Option<Self> {
        match valor {
            0 => Some(Self::Activo),
            1 => Some(Self::Desactivado),
            2 => Some(Self::SinBordesEntreCortes),
            _ => None,
        }
    }
}

/// Parámetros del filtro de desbloqueo de un corte. Según cláusula 8.7 y cláusula 8.7.2 rigen todos los bordes
/// de los macrobloques del corte (los bordes izquierdo, superior e internos, donde está `q0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FiltroCorte {
    /// Qué bordes se filtran.
    pub idc: IdcFiltro,
    /// `FilterOffsetA`/`FilterOffsetB`. Con [`IdcFiltro::Desactivado`] no hay bordes que
    /// filtrar y valen 0, como infiere la norma cuando no se transmiten.
    pub desplazamientos: DesplazamientosFiltro,
}

impl FiltroCorte {
    /// El filtro que se infiere cuando el PPS no transmite su control (cláusula 7.4.3): activo y sin
    /// desplazamientos.
    pub const POR_DEFECTO: Self = Self {
        idc: IdcFiltro::Activo,
        desplazamientos: DesplazamientosFiltro::CERO,
    };
}

/// Lo que el desbloqueo necesita de un corte ya empezado.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatosCorte {
    /// Dirección del primer macrobloque del corte (`first_mb_in_slice`).
    pub primer_mb: usize,
    /// Parámetros del filtro del corte.
    pub filtro: FiltroCorte,
    /// Mapa índice de referencia de la lista 0 → identidad de imagen, con las listas del corte.
    pub poc0: Vec<i32>,
    /// Lo mismo para la lista 1 (vacío fuera de los cortes B).
    pub poc1: Vec<i32>,
    /// Identidad de la imagen de cada índice de la lista 0 del corte, para el directo temporal de
    /// las imágenes que usen esta como coubicada.
    pub(crate) ids0: Vec<crate::dpb::IdImagen>,
    /// Lo mismo para la lista 1.
    pub(crate) ids1: Vec<crate::dpb::IdImagen>,
    /// Corte SP o SI: sus macrobloques cuentan como intra para el filtro (cláusula 8.7.2.1).
    pub(crate) sp_si: bool,
}

/// Índice del corte dueño de `addr` en `cortes` (contiguos en orden de barrido, con su primer
/// macrobloque en orden ascendente). Función libre para poder usarla mientras otros campos del
/// decodificador están prestados.
///
/// # Errors
/// `MbError::Inconsistent` si `addr` es anterior al primer corte (o no hay cortes): una imagen
/// aceptada empieza siempre en el macrobloque 0.
pub(crate) fn corte_de(cortes: &[DatosCorte], addr: usize) -> Result<usize, MbError> {
    match cortes.binary_search_by(|c| c.primer_mb.cmp(&addr)) {
        Ok(i) => Ok(i),
        Err(i) => i.checked_sub(1).ok_or(MbError::Inconsistent("cortes")),
    }
}

/// Marca de macrobloque aún sin decodificar en el mapa de [`CortesImagen`].
const SIN_CORTE: u32 = u32::MAX;

/// Los cortes de una imagen y el corte al que pertenece cada macrobloque.
///
/// En una imagen **lineal** (cortes contiguos que llegan en orden de barrido, el caso de casi
/// todos los flujos) el dueño de un macrobloque se deduce del `primer_mb` de cada corte con
/// [`corte_de`]. Con grupos de cortes (FMO, UIT-T H.264 cláusula 8.2.2) o con cortes fuera de orden
/// (ASO, cláusula 7.4.1.2.4) esa deducción deja de valer: la imagen pasa a **no lineal** y desde ese
/// momento se lleva el corte de cada macrobloque en un mapa, que se rellena al decodificarlo.
///
/// Invariantes: en modo no lineal el mapa tiene un elemento por macrobloque de la imagen;
/// cada elemento es [`SIN_CORTE`] o el índice de un corte de `lista`, y `decodificados` es el
/// número de elementos distintos de [`SIN_CORTE`]. Un macrobloque no se marca dos veces.
#[derive(Debug, Default)]
pub(crate) struct CortesImagen {
    /// Los cortes en orden de decodificación.
    lista: Vec<DatosCorte>,
    /// Si la imagen es no lineal (y `por_mb` es el mapa de dueños).
    no_lineal: bool,
    /// Corte de cada macrobloque (solo en modo no lineal).
    por_mb: Vec<u32>,
    /// Macrobloques marcados en `por_mb` (solo en modo no lineal).
    decodificados: usize,
}

impl CortesImagen {
    /// Añade un corte que empieza; los macrobloques que se marquen desde ahora son suyos.
    pub(crate) fn registrar(&mut self, datos: DatosCorte) {
        self.lista.push(datos);
    }

    /// Datos del corte `i` (en orden de decodificación).
    #[must_use]
    pub(crate) fn get(&self, i: usize) -> Option<&DatosCorte> {
        self.lista.get(i)
    }

    /// Si la imagen se decodifica en modo no lineal (FMO o ASO).
    #[must_use]
    pub(crate) fn es_no_lineal(&self) -> bool {
        self.no_lineal
    }

    /// Pasa la imagen, de `total` macrobloques, a modo no lineal. Los cortes ya registrados se
    /// decodificaron en modo lineal: contiguos, desde el macrobloque 0 y hasta `fin_lineal`
    /// (excluido), así que el mapa de dueños se rellena con sus rangos. Si ya era no lineal no
    /// hace nada.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si los cortes registrados no cubren rangos válidos de la imagen.
    pub(crate) fn pasar_a_no_lineal(
        &mut self,
        total: usize,
        fin_lineal: usize,
    ) -> Result<(), MbError> {
        if self.no_lineal {
            return Ok(());
        }
        let mut por_mb = alloc::vec![SIN_CORTE; total];
        let mut decodificados = 0;
        for (i, corte) in self.lista.iter().enumerate() {
            let fin = self.lista.get(i + 1).map_or(fin_lineal, |s| s.primer_mb);
            let indice = u32::try_from(i).map_err(|_| MbError::Inconsistent("cortes"))?;
            por_mb
                .get_mut(corte.primer_mb..fin)
                .ok_or(MbError::Inconsistent("cortes"))?
                .fill(indice);
            decodificados += fin - corte.primer_mb;
        }
        self.por_mb = por_mb;
        self.decodificados = decodificados;
        self.no_lineal = true;
        Ok(())
    }

    /// Marca el macrobloque `addr` como del último corte registrado (modo no lineal).
    ///
    /// # Errors
    /// - `MbError::Unsupported` si `addr` ya estaba decodificado: cada macrobloque de una imagen
    ///   está en un solo corte (cláusula 7.4.3, `first_mb_in_slice`; cláusula 8.2.2).
    /// - `MbError::Inconsistent` si no hay corte registrado, la imagen no es no lineal o `addr`
    ///   cae fuera de ella.
    pub(crate) fn marcar(&mut self, addr: usize) -> Result<(), MbError> {
        let actual = self.indice_actual()?;
        let celda = self
            .por_mb
            .get_mut(addr)
            .ok_or(MbError::Inconsistent("cortes"))?;
        if *celda != SIN_CORTE {
            return Err(MbError::Unsupported(
                "macroblock coded twice in one picture",
            ));
        }
        *celda = actual;
        self.decodificados += 1;
        Ok(())
    }

    /// Si el macrobloque `addr` está ya decodificado y es del corte en curso (modo no lineal).
    /// Es la disponibilidad de cláusula 6.4.1 para un vecino de dirección conocida.
    #[must_use]
    pub(crate) fn en_corte_actual(&self, addr: usize) -> bool {
        match self.indice_actual() {
            Ok(actual) => self.por_mb.get(addr) == Some(&actual),
            Err(_) => false,
        }
    }

    /// Macrobloques decodificados de la imagen (modo no lineal).
    #[must_use]
    pub(crate) fn decodificados(&self) -> usize {
        self.decodificados
    }

    /// Índice del corte dueño de `addr`, en los dos modos.
    ///
    /// # Errors
    /// `MbError::Inconsistent` si `addr` no tiene dueño (anterior al primer corte en modo lineal;
    /// sin decodificar o fuera de la imagen en modo no lineal).
    pub(crate) fn corte_de(&self, addr: usize) -> Result<usize, MbError> {
        if !self.no_lineal {
            return corte_de(&self.lista, addr);
        }
        match self.por_mb.get(addr) {
            Some(&c) if c != SIN_CORTE => Ok(c as usize),
            _ => Err(MbError::Inconsistent("cortes")),
        }
    }

    /// Índice del último corte registrado, como se guarda en el mapa.
    fn indice_actual(&self) -> Result<u32, MbError> {
        self.lista
            .len()
            .checked_sub(1)
            .and_then(|i| u32::try_from(i).ok())
            .ok_or(MbError::Inconsistent("cortes"))
    }

    /// Las identidades de las listas de cada corte, para que el directo temporal resuelva a qué
    /// imagen apunta un bloque de esta imagen cuando sea la coubicada ([`IdentidadesCol`]).
    #[must_use]
    pub(crate) fn identidades_col(&self) -> IdentidadesCol {
        IdentidadesCol(Some(Arc::new(TablaIdentidades {
            cortes: self
                .lista
                .iter()
                .map(|c| IdentidadesCorte {
                    primer_mb: c.primer_mb,
                    ids0: c.ids0.clone(),
                    ids1: c.ids1.clone(),
                })
                .collect(),
            no_lineal: self.no_lineal,
            por_mb: if self.no_lineal {
                self.por_mb.clone()
            } else {
                Vec::new()
            },
            pares_mbaff: None,
        })))
    }
}

/// Identidad de la imagen de cada índice de las listas 0 y 1 de cada corte de una imagen ya
/// decodificada. El directo temporal la consulta cuando esa imagen es la coubicada: busca en
/// su lista actual la imagen a la que apunta el bloque coubicado (`MapColToList0`, cláusula 8.4.1.2.3),
/// porque el índice del bloque coubicado solo significa algo en las listas de su propio corte.
///
/// Se resuelve al leer, no bloque a bloque al cerrar la imagen: ese recorrido costaba en todas
/// las imágenes de referencia de un flujo con imágenes B, también en las que ningún directo
/// temporal lee. Se comparte con `Arc` entre la imagen y sus vistas de campo.
#[derive(Clone, Debug, Default)]
pub(crate) struct IdentidadesCol(Option<Arc<TablaIdentidades>>);

/// Ver [`IdentidadesCol`].
#[derive(Debug)]
struct TablaIdentidades {
    /// Los cortes en orden de decodificación.
    cortes: Vec<IdentidadesCorte>,
    /// Si la imagen se decodificó en modo no lineal (FMO o ASO), con `por_mb` como mapa de dueños.
    no_lineal: bool,
    /// Corte de cada macrobloque, solo en modo no lineal ([`SIN_CORTE`] si no tiene).
    por_mb: Vec<u32>,
    /// En un cuadro MBAFF, su ancho en macrobloques y si cada par (en orden de pares) es de
    /// campo: `fieldDecodingFlagX` de la tabla 8-8, y el paso de casilla a dirección.
    pares_mbaff: Option<(usize, Vec<bool>)>,
}

/// Primer macrobloque y listas de un corte, en [`IdentidadesCol`].
#[derive(Debug)]
struct IdentidadesCorte {
    primer_mb: usize,
    ids0: Vec<crate::dpb::IdImagen>,
    ids1: Vec<crate::dpb::IdImagen>,
}

impl IdentidadesCol {
    /// Identidades de una imagen lineal con los cortes `(primer_mb, lista 0, lista 1)`.
    #[cfg(test)]
    pub(crate) fn de_cortes(
        cortes: Vec<(usize, Vec<crate::dpb::IdImagen>, Vec<crate::dpb::IdImagen>)>,
    ) -> Self {
        Self(Some(Arc::new(TablaIdentidades {
            cortes: cortes
                .into_iter()
                .map(|(primer_mb, ids0, ids1)| IdentidadesCorte {
                    primer_mb,
                    ids0,
                    ids1,
                })
                .collect(),
            no_lineal: false,
            por_mb: Vec::new(),
            pares_mbaff: None,
        })))
    }

    /// Las mismas identidades de un cuadro MBAFF de `ancho_mb` macrobloques de ancho, con el
    /// modo de cada par (`true`, de campo). Se llama al crearlas, antes de compartirlas.
    #[must_use]
    pub(crate) fn con_pares_mbaff(mut self, ancho_mb: usize, pares: Vec<bool>) -> Self {
        if let Some(tabla) = self.0.as_mut().and_then(Arc::get_mut) {
            tabla.pares_mbaff = Some((ancho_mb, pares));
        }
        self
    }

    /// Si la imagen se decodificó como cuadro MBAFF.
    #[inline]
    #[must_use]
    pub(crate) fn es_mbaff(&self) -> bool {
        self.0.as_deref().is_some_and(|t| t.pares_mbaff.is_some())
    }

    /// Si el macrobloque de la casilla `(mb_x, mb_y)` de un cuadro MBAFF es de campo
    /// (`fieldDecodingFlagX`, tabla 8-8); `None` si la imagen no es un cuadro MBAFF.
    #[must_use]
    pub(crate) fn mb_de_campo(&self, mb_x: usize, mb_y: usize) -> Option<bool> {
        let (ancho, pares) = self.0.as_deref()?.pares_mbaff.as_ref()?;
        pares.get((mb_y / 2) * ancho + mb_x).copied()
    }

    /// Dirección del macrobloque de la casilla `(mb_x, mb_y)` de una imagen de `ancho_mb`
    /// macrobloques de ancho: en un cuadro MBAFF, `2 · par + mitad` (cláusula 6.4.10); si no, la casilla.
    #[must_use]
    pub(crate) fn direccion(&self, mb_x: usize, mb_y: usize, ancho_mb: usize) -> usize {
        if self.es_mbaff() {
            2 * ((mb_y / 2) * ancho_mb + mb_x) + mb_y % 2
        } else {
            mb_y * ancho_mb + mb_x
        }
    }

    /// La imagen del índice `ref_idx` de la lista 0 (`lista0`) o 1 del corte del macrobloque
    /// `mb`, o `None` si el macrobloque no tiene corte o el índice no está en su lista.
    #[must_use]
    pub(crate) fn imagen(
        &self,
        mb: usize,
        lista0: bool,
        ref_idx: i32,
    ) -> Option<crate::dpb::IdImagen> {
        let tabla = self.0.as_deref()?;
        let corte = if tabla.no_lineal {
            match *tabla.por_mb.get(mb)? {
                SIN_CORTE => return None,
                c => tabla.cortes.get(usize::try_from(c).ok()?)?,
            }
        } else {
            // El mismo criterio que `corte_de`: el último corte que empieza en `mb` o antes.
            let i = tabla.cortes.partition_point(|c| c.primer_mb <= mb);
            tabla.cortes.get(i.checked_sub(1)?)?
        };
        let lista = if lista0 { &corte.ids0 } else { &corte.ids1 };
        lista.get(usize::try_from(ref_idx).ok()?).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corte(primer_mb: usize) -> DatosCorte {
        DatosCorte {
            primer_mb,
            filtro: FiltroCorte::POR_DEFECTO,
            poc0: Vec::new(),
            poc1: Vec::new(),
            ids0: Vec::new(),
            ids1: Vec::new(),
            sp_si: false,
        }
    }

    #[test]
    fn idc_solo_admite_los_tres_valores_de_la_norma() {
        assert_eq!(IdcFiltro::desde_sintaxis(0), Some(IdcFiltro::Activo));
        assert_eq!(IdcFiltro::desde_sintaxis(1), Some(IdcFiltro::Desactivado));
        assert_eq!(
            IdcFiltro::desde_sintaxis(2),
            Some(IdcFiltro::SinBordesEntreCortes)
        );
        assert_eq!(IdcFiltro::desde_sintaxis(3), None);
    }

    #[test]
    fn cada_macrobloque_pertenece_al_ultimo_corte_que_empieza_antes() {
        let cortes = [corte(0), corte(20), corte(40)];
        assert_eq!(corte_de(&cortes, 0), Ok(0));
        assert_eq!(corte_de(&cortes, 19), Ok(0));
        assert_eq!(corte_de(&cortes, 20), Ok(1));
        assert_eq!(corte_de(&cortes, 63), Ok(2));
        assert_eq!(
            corte_de(&[corte(5)], 4),
            Err(MbError::Inconsistent("cortes"))
        );
        assert_eq!(corte_de(&[], 0), Err(MbError::Inconsistent("cortes")));
    }

    #[test]
    fn modo_no_lineal_lleva_el_dueno_de_cada_macrobloque() {
        // Dos cortes lineales (0..3 y 3..5) y luego un corte fuera de orden que salta.
        let mut cortes = CortesImagen::default();
        cortes.registrar(corte(0));
        cortes.registrar(corte(3));
        assert!(!cortes.es_no_lineal());
        assert_eq!(cortes.corte_de(4), Ok(1));
        assert_eq!(cortes.pasar_a_no_lineal(8, 5), Ok(()));
        assert!(cortes.es_no_lineal());
        assert_eq!(cortes.decodificados(), 5);
        assert_eq!(cortes.corte_de(2), Ok(0));
        assert_eq!(cortes.corte_de(4), Ok(1));
        assert_eq!(cortes.corte_de(5), Err(MbError::Inconsistent("cortes")));
        cortes.registrar(corte(7));
        assert_eq!(cortes.marcar(7), Ok(()));
        assert_eq!(cortes.corte_de(7), Ok(2));
        assert!(cortes.en_corte_actual(7));
        assert!(!cortes.en_corte_actual(4), "de otro corte: no disponible");
        assert!(!cortes.en_corte_actual(6), "sin decodificar: no disponible");
        assert_eq!(cortes.decodificados(), 6);
    }

    /// Cada índice resuelve a la identidad de su posición en la lista `0` o `1` de un corte.
    fn con_listas(primer_mb: usize, base: u32) -> DatosCorte {
        let ids = |desde: u32| {
            (desde..desde + 2)
                .map(|id_almacen| crate::dpb::IdImagen {
                    id_almacen,
                    estructura: crate::almacen::Estructura::Cuadro,
                })
                .collect()
        };
        DatosCorte {
            ids0: ids(base),
            ids1: ids(base + 10),
            ..corte(primer_mb)
        }
    }

    #[test]
    fn un_cuadro_mbaff_coubicado_guarda_el_modo_de_cada_par_y_sus_direcciones() {
        let mut cortes = CortesImagen::default();
        cortes.registrar(con_listas(0, 100));
        let ids = cortes.identidades_col();
        assert!(!ids.es_mbaff());
        assert_eq!(ids.mb_de_campo(0, 0), None);
        assert_eq!(ids.direccion(1, 3, 3), 10);
        // 3 MB de ancho, pares 0..3 de cuadro, campo, cuadro, ... (cláusula 6.4.10: dirección
        // 2 · par + mitad).
        let ids = cortes
            .identidades_col()
            .con_pares_mbaff(3, alloc::vec![false, true, false, true, false, false]);
        assert!(ids.es_mbaff());
        assert_eq!(ids.mb_de_campo(1, 0), Some(true));
        assert_eq!(ids.mb_de_campo(1, 1), Some(true));
        assert_eq!(ids.mb_de_campo(0, 3), Some(true));
        assert_eq!(ids.mb_de_campo(2, 3), Some(false));
        assert_eq!(ids.direccion(1, 3, 3), 9);
        assert_eq!(ids.direccion(2, 2, 3), 10);
    }

    #[test]
    fn las_identidades_coubicadas_usan_las_listas_del_corte_de_cada_macrobloque() {
        let almacen =
            |ids: &IdentidadesCol, mb, lista0, r| ids.imagen(mb, lista0, r).map(|i| i.id_almacen);
        // Lineal: el corte 0 cubre 0..3 y el 1 desde el 3.
        let mut cortes = CortesImagen::default();
        cortes.registrar(con_listas(0, 100));
        cortes.registrar(con_listas(3, 200));
        let ids = cortes.identidades_col();
        assert_eq!(almacen(&ids, 2, true, 1), Some(101));
        assert_eq!(almacen(&ids, 3, true, 0), Some(200));
        assert_eq!(almacen(&ids, 9, false, 1), Some(211));
        // Índice fuera de la lista o negativo: ninguna imagen.
        assert_eq!(almacen(&ids, 0, true, 2), None);
        assert_eq!(almacen(&ids, 0, true, -1), None);
        // No lineal: el corte 2 empieza en el 7 y deja sin decodificar el 5 y el 6.
        assert_eq!(cortes.pasar_a_no_lineal(8, 5), Ok(()));
        cortes.registrar(con_listas(7, 300));
        assert_eq!(cortes.marcar(7), Ok(()));
        let ids = cortes.identidades_col();
        assert_eq!(almacen(&ids, 4, true, 0), Some(200));
        assert_eq!(almacen(&ids, 6, true, 0), None, "sin corte");
        assert_eq!(almacen(&ids, 7, false, 0), Some(310));
        assert_eq!(almacen(&ids, 8, true, 0), None, "fuera de la imagen");
        // Sin tabla (imagen sin movimiento guardado): ninguna imagen.
        assert_eq!(almacen(&IdentidadesCol::default(), 0, true, 0), None);
    }

    #[test]
    fn un_macrobloque_no_se_decodifica_dos_veces() {
        let mut cortes = CortesImagen::default();
        assert_eq!(cortes.pasar_a_no_lineal(4, 0), Ok(()));
        assert_eq!(cortes.marcar(0), Err(MbError::Inconsistent("cortes")));
        cortes.registrar(corte(1));
        assert_eq!(cortes.marcar(1), Ok(()));
        cortes.registrar(corte(0));
        assert_eq!(
            cortes.marcar(1),
            Err(MbError::Unsupported(
                "macroblock coded twice in one picture"
            ))
        );
        assert_eq!(cortes.marcar(4), Err(MbError::Inconsistent("cortes")));
        assert_eq!(cortes.decodificados(), 1);
    }
}
