//! Conexión del DPB con campos al decodificador (la interfaz con la decodificación de imágenes de
//! campo está en `lib.rs`).
//!
//! - [`Decoder::guardar_referencia`]: entrada de una imagen de referencia cerrada y marcado
//!   (cláusula 8.2.5). Sin campos delega en el camino de siempre (`apply_ref_marking`).
//! - [`Decoder::listas_del_corte`]: listas iniciales y modificadas de un corte (cláusula 8.2.4). Sin campos
//!   delega en `build_ref_list_p` y `build_ref_list_b`.
//! - [`Decoder::completar_par`]: el cuadro entrelazado de un par recién completado.
//! - [`Decoder::insertar_huecos_con_campos`]: huecos de `frame_num` con campos (cláusula 8.2.5.2).

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::{
    lista_p_de_campo, listas_b_de_campo, mmco1_en_campo, mmco1_en_cuadro, mmco2_en_campo,
    mmco2_en_cuadro, mmco3_en_campo, mmco3_en_cuadro, mmco4, mmco5, mmco6_en_campo,
    mmco6_en_cuadro, modificar_lista_de_campos, segundo_campo_de_par_corto, ventana_deslizante,
    CampoActual, CampoElegido, ConEstado, EstadoAlmacen, Marca, Paridad,
};
use crate::almacen::{Almacen, Estructura};
use crate::dpb::{
    alto_plano_croma, next_pic_id, Mmco, Ref, RefFrame, CPAD, LPAD, TOPE_SEGURIDAD_DPB,
};
use crate::error::DecodeError;
use crate::listas_ref::{build_ref_list_b, build_ref_list_p, ContextoListaB};
use crate::muestra_dec::PlanosRef;
use crate::params::Sps;
use crate::Decoder;

/// Referencias de una imagen de referencia cerrada.
#[derive(Debug)]
pub(crate) enum RefsImagen {
    /// Imagen de cuadro; `campos` (superior, inferior) solo con `frame_mbs_only_flag` 0.
    Cuadro {
        /// El cuadro.
        cuadro: Ref,
        /// Sus dos campos, para las imágenes de campo posteriores.
        campos: Option<[Ref; 2]>,
    },
    /// Imagen de campo.
    Campo(Ref),
}

/// Una imagen de referencia cerrada, lista para entrar en el DPB.
#[derive(Debug)]
pub(crate) struct ImagenCerrada<'a> {
    /// Cuadro o campo.
    pub estructura: Estructura,
    /// Sus referencias. El `Ref` llega con `frame_num` y `poc` puestos; el marcado de largo plazo
    /// lo pone el DPB. Su `id_almacen`, si no es 0, es la identidad del almacén nuevo (así el DPB
    /// no reescribe el `Ref`, que quien llama puede retener, ni clona sus planos); con 0 la
    /// asigna el DPB. El segundo campo de un par toma la del primero.
    pub refs: RefsImagen,
    /// `frame_num` de la cabecera.
    pub frame_num: u32,
    /// `TopFieldOrderCnt`, si la imagen tiene campo superior.
    pub poc_superior: Option<i32>,
    /// `BottomFieldOrderCnt`, si la imagen tiene campo inferior.
    pub poc_inferior: Option<i32>,
    /// Imagen IDR.
    pub idr: bool,
    /// `long_term_reference_flag` de una IDR.
    pub idr_long_term: bool,
    /// Operaciones `memory_management_control_operation` leídas.
    pub mmco: &'a [Mmco],
    /// `max_num_ref_frames`.
    pub max_refs: usize,
    /// `log2_max_frame_num_minus4 + 4`.
    pub log2_max_frame_num: u32,
    /// El campo forma par complementario con el anterior en orden de decodificación (cláusula 3.36 y
    /// cláusula 3.37; lo decide quien ve todas las imágenes, también las que no son de referencia).
    pub forma_par: bool,
}

/// Parámetros de las listas de referencias de un corte P o B.
#[derive(Debug)]
pub(crate) struct ContextoListas<'a> {
    /// Estructura de la imagen actual.
    pub estructura: Estructura,
    /// `frame_num` de la cabecera.
    pub frame_num: u32,
    /// `MaxFrameNum`.
    pub max_frame_num: u32,
    /// `PicOrderCnt( CurrPic )` (ec. 8-1: el del campo, o el mínimo en un cuadro).
    pub poc: i32,
    /// Corte B (dos listas); si no, corte P (una lista).
    pub es_b: bool,
    /// `num_ref_idx_l0_active_minus1 + 1`.
    pub num0: usize,
    /// `num_ref_idx_l1_active_minus1 + 1`.
    pub num1: usize,
    /// Modificaciones de la lista 0.
    pub mods0: &'a [(u32, u32)],
    /// Modificaciones de la lista 1.
    pub mods1: &'a [(u32, u32)],
    /// `pic_order_cnt_type`.
    pub pic_order_cnt_type: u32,
}

impl Decoder {
    /// Listas de referencias del corte (cláusula 8.2.4): cuadros en una imagen de cuadro (con campos, solo
    /// los almacenes con sus dos campos marcados igual) y campos en una imagen de campo.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Truncated`] si una modificación nombra una referencia que no está marcada.
    pub(crate) fn listas_del_corte(
        &self,
        c: &ContextoListas<'_>,
    ) -> Result<(Vec<Ref>, Vec<Ref>), DecodeError> {
        let Some(paridad) = Paridad::de(c.estructura) else {
            return if c.es_b {
                build_ref_list_b(
                    &self.almacenes,
                    &ContextoListaB {
                        curr_poc: c.poc,
                        curr_frame_num: c.frame_num,
                        max_frame_num: c.max_frame_num,
                        num0: c.num0,
                        num1: c.num1,
                        mods0: c.mods0,
                        mods1: c.mods1,
                        pic_order_cnt_type: c.pic_order_cnt_type,
                    },
                )
            } else {
                let l0 = build_ref_list_p(
                    &self.almacenes,
                    c.frame_num,
                    c.max_frame_num,
                    c.num0,
                    c.mods0,
                )?;
                Ok((l0, Vec::new()))
            };
        };
        let actual = CampoActual {
            paridad,
            frame_num: c.frame_num,
            max_frame_num: c.max_frame_num,
            poc: c.poc,
        };
        let dpb = &self.almacenes;
        let terminar = |inicial: Vec<CampoElegido>, num: usize, mods: &[(u32, u32)]| {
            let lista = modificar_lista_de_campos(inicial, dpb, &actual, num, mods)?;
            refs_de_campos(dpb, &lista)
        };
        if c.es_b {
            let (i0, i1) = listas_b_de_campo(dpb, &actual, c.pic_order_cnt_type == 0);
            Ok((
                terminar(i0, c.num0, c.mods0)?,
                terminar(i1, c.num1, c.mods1)?,
            ))
        } else {
            let i0 = lista_p_de_campo(dpb, &actual);
            Ok((terminar(i0, c.num0, c.mods0)?, Vec::new()))
        }
    }

    /// Guarda una imagen de referencia cerrada y aplica el marcado (cláusula 8.2.5). Devuelve su
    /// `frame_num` final (0 tras MMCO 5), que es el siguiente `PrevRefFrameNum`.
    pub(crate) fn guardar_referencia(&mut self, img: ImagenCerrada<'_>) -> u32 {
        let ImagenCerrada {
            estructura,
            refs,
            frame_num,
            poc_superior,
            poc_inferior,
            idr,
            idr_long_term,
            mmco,
            max_refs,
            log2_max_frame_num,
            forma_par,
        } = img;
        if let RefsImagen::Cuadro {
            cuadro,
            campos: None,
        } = refs
        {
            // Sin campos: el camino de siempre (lib.rs, antes de que existieran los campos).
            if idr {
                self.almacenes.clear();
            }
            let mut rf = Arc::try_unwrap(cuadro).unwrap_or_else(|a| (*a).clone());
            rf.frame_num = frame_num;
            if idr_long_term {
                rf.long_term = true;
                rf.long_term_idx = 0;
            }
            return self.apply_ref_marking(rf, mmco, frame_num, log2_max_frame_num, max_refs);
        }
        let max_frame_num = 1u32 << log2_max_frame_num;
        let paridad = Paridad::de(estructura);
        if idr {
            self.retirar(|_| true);
        }
        let destino = paridad.and_then(|p| self.almacen_del_primer_campo(p, frame_num, forma_par));
        let primero_corto = paridad.is_some_and(|p| {
            segundo_campo_de_par_corto(destino.map(|i| self.almacenes[i].estado()), p)
        });
        let mut marca = if idr && idr_long_term {
            Marca::Largo(0)
        } else {
            Marca::Corto
        };
        let mut frame_num_final = frame_num;
        if !idr {
            if mmco.is_empty() {
                if !primero_corto {
                    ventana_deslizante(&mut self.almacenes, max_refs, frame_num, max_frame_num);
                }
            } else {
                for &op in mmco {
                    let operacion = OperacionMarcado {
                        paridad,
                        frame_num,
                        max_frame_num,
                        destino,
                    };
                    match operacion.aplicar(&mut self.almacenes, op) {
                        Efecto::Ninguno => {}
                        Efecto::ActualLargo(idx) => marca = Marca::Largo(idx),
                        Efecto::Reinicio => frame_num_final = 0,
                    }
                }
            }
        }
        let orden = [poc_superior, poc_inferior];
        let de_cuadro = EstadoAlmacen {
            frame_num: frame_num_final,
            marca: [marca; 2],
            orden,
            inexistente: false,
        };
        match (refs, paridad) {
            (RefsImagen::Campo(r), Some(p)) => {
                if let Some(i) = destino {
                    self.almacenes[i].poner_campo(p, r, marca, orden[p.indice()]);
                } else {
                    let mut estado = EstadoAlmacen {
                        frame_num: frame_num_final,
                        ..EstadoAlmacen::default()
                    };
                    estado.marca[p.indice()] = marca;
                    estado.orden[p.indice()] = orden[p.indice()];
                    let mut campos = [None, None];
                    let id = id_nuevo(&r);
                    campos[p.indice()] = Some(r);
                    let a = Almacen::con_campos(id, None, campos, estado);
                    self.almacenes.insert(0, a);
                }
            }
            // La decodificación de campos no construye un `Campo` con estructura de cuadro; se guarda como cuadro.
            (RefsImagen::Campo(cuadro), None) => {
                let a =
                    Almacen::con_campos(id_nuevo(&cuadro), Some(cuadro), [None, None], de_cuadro);
                self.almacenes.insert(0, a);
            }
            (RefsImagen::Cuadro { cuadro, campos }, _) => {
                let [s, i] = campos.map_or([None, None], |[s, i]| [Some(s), Some(i)]);
                let a = Almacen::con_campos(id_nuevo(&cuadro), Some(cuadro), [s, i], de_cuadro);
                self.almacenes.insert(0, a);
            }
        }
        for a in &mut self.almacenes {
            a.sincronizar_refs();
        }
        self.retirar(Almacen::sin_referencias);
        let tope = max_refs.max(TOPE_SEGURIDAD_DPB);
        while self.almacenes.len() > tope {
            if let Some(a) = self.almacenes.pop() {
                self.retired.extend(a.en_refs());
            }
        }
        frame_num_final
    }

    /// Pone el cuadro entrelazado de un par recién completado en el almacén más reciente (el del
    /// segundo campo que se acaba de guardar) y le escribe su `id_almacen`. Sin un almacén de campos
    /// abierto no hace nada.
    pub(crate) fn completar_par(&mut self, cuadro: Ref) {
        if let Some(a) = self
            .almacenes
            .first_mut()
            .filter(|a| a.tiene_campos() && a.ref_de(Estructura::Cuadro).is_none())
        {
            a.poner_cuadro(cuadro);
        }
    }

    /// `id_almacen` del almacén más reciente (el del campo o cuadro que se acaba de guardar).
    #[must_use]
    pub(crate) fn id_almacen_reciente(&self) -> Option<u32> {
        self.almacenes.first().map(Almacen::id)
    }

    /// Huecos de `frame_num` en una secuencia con campos (cláusula 8.2.5.2): cuadros «non-existing» con sus
    /// dos campos, de corto plazo, cada uno tras la ventana deslizante. Como en el camino sin campos
    /// solo se materializan los últimos `Max(max_num_ref_frames, 1)`, que son los únicos que
    /// pueden sobrevivir a la ventana; el POC avanza igual (véase `insert_frame_num_gaps`).
    pub(crate) fn insertar_huecos_con_campos(
        &mut self,
        frame_num: u32,
        max_frame_num: u32,
        max_refs: usize,
        dimensiones: (usize, usize),
        sps: &Sps,
    ) {
        if max_frame_num == 0 || frame_num == self.prev_ref_frame_num {
            return;
        }
        let inicio = (self.prev_ref_frame_num + 1) % max_frame_num;
        let hueco = (frame_num + max_frame_num - inicio) % max_frame_num;
        if hueco == 0 {
            return;
        }
        let tope = max_refs.max(1);
        let n = (hueco as usize).min(tope);
        let saltados = (hueco as usize).saturating_sub(n) as u32;
        let mut u = (inicio + saltados) % max_frame_num;
        for _ in 0..n {
            let orden = if sps.pic_order_cnt_type == 0 {
                [Some(0), Some(0)]
            } else {
                let o =
                    self.poc
                        .compute_orden_campos(sps, false, 1, u, 0, (0, 0), Estructura::Cuadro);
                [o.superior, o.inferior]
            };
            ventana_deslizante(&mut self.almacenes, max_refs, u, max_frame_num);
            let id = next_pic_id();
            let inexistente = |estructura| {
                self.referencia_inexistente(sps, dimensiones, estructura, u, &orden, id)
            };
            let campos = [
                Some(inexistente(Estructura::Superior)),
                Some(inexistente(Estructura::Inferior)),
            ];
            let cuadro = Some(inexistente(Estructura::Cuadro));
            let estado = EstadoAlmacen {
                frame_num: u,
                marca: [Marca::Corto; 2],
                orden,
                inexistente: true,
            };
            self.almacenes
                .insert(0, Almacen::con_campos(id, cuadro, campos, estado));
            self.retirar(Almacen::sin_referencias);
            u = (u + 1) % max_frame_num;
        }
        self.prev_ref_frame_num = (frame_num + max_frame_num - 1) % max_frame_num;
    }

    /// Una referencia «non-existing» gris (sus muestras no se especifican; un flujo conforme no
    /// las usa) de la estructura pedida, con planos de cuadro o de campo (medio alto).
    fn referencia_inexistente(
        &self,
        sps: &Sps,
        (ancho, alto): (usize, usize),
        estructura: Estructura,
        frame_num: u32,
        orden: &[Option<i32>; 2],
        id: u32,
    ) -> Ref {
        let (filas, poc) = match Paridad::de(estructura) {
            None => (alto, orden[0].into_iter().chain(orden[1]).min()),
            Some(p) => (alto / 2, orden[p.indice()]),
        };
        let cch = alto_plano_croma(sps.chroma_array_type(), filas);
        Arc::new(RefFrame {
            planos: PlanosRef::neutros(
                crate::profundidades_de_la_pasada(sps, self.plano_color),
                self.usa_16_bits(sps),
                (ancho + 2 * LPAD) * (filas + 2 * LPAD),
                (ancho / 2 + 2 * CPAD) * (cch + 2 * CPAD),
            ),
            cw: ancho,
            ch: filas,
            cch,
            frame_num,
            poc: poc.unwrap_or(0),
            non_existing: true,
            pic_id: next_pic_id(),
            estructura,
            id_almacen: id,
            ..RefFrame::default()
        })
    }

    /// Índice del almacén más reciente si el campo actual de paridad `p` forma par con su único
    /// campo (paridad contraria, mismo `frame_num` y sin cuadro todavía).
    fn almacen_del_primer_campo(
        &self,
        p: Paridad,
        frame_num: u32,
        forma_par: bool,
    ) -> Option<usize> {
        let a = self.almacenes.first()?;
        let abierto = a.tiene_campos()
            && a.ref_de(p.estructura()).is_none()
            && a.ref_de(p.opuesta().estructura()).is_some()
            && a.ref_de(Estructura::Cuadro).is_none()
            && a.estado().frame_num == frame_num;
        (forma_par && abierto).then_some(0)
    }

    /// Saca del DPB los almacenes que cumplen `fuera` y deja sus planos para reciclar.
    fn retirar(&mut self, fuera: impl Fn(&Almacen) -> bool) {
        let mut i = 0;
        while i < self.almacenes.len() {
            if fuera(&self.almacenes[i]) {
                let a = self.almacenes.remove(i);
                self.retired.extend(a.en_refs());
            } else {
                i += 1;
            }
        }
    }
}

/// Identidad de un almacén nuevo: la que trae su `Ref`, o una nueva si trae 0.
fn id_nuevo(r: &Ref) -> u32 {
    if r.id_almacen == 0 {
        next_pic_id()
    } else {
        r.id_almacen
    }
}

/// Las `Ref` de una lista de campos.
fn refs_de_campos(dpb: &[Almacen], lista: &[CampoElegido]) -> Result<Vec<Ref>, DecodeError> {
    lista
        .iter()
        .map(|c| {
            dpb.get(c.almacen)
                .and_then(|a| a.ref_de(c.paridad.estructura()))
                .cloned()
        })
        .collect::<Option<Vec<Ref>>>()
        .ok_or(DecodeError::Truncated)
}

/// Lo que una MMCO cambia en la imagen actual.
enum Efecto {
    /// Nada.
    Ninguno,
    /// MMCO 6: la imagen actual pasa a largo plazo con ese índice.
    ActualLargo(u32),
    /// MMCO 5: la imagen actual pasa a tener `frame_num` 0.
    Reinicio,
}

/// Datos de la imagen actual para aplicar sus MMCO (cláusula 8.2.5.4).
struct OperacionMarcado {
    /// Paridad de una imagen de campo; `None` en un cuadro.
    paridad: Option<Paridad>,
    /// `frame_num` de la imagen actual.
    frame_num: u32,
    /// `MaxFrameNum`.
    max_frame_num: u32,
    /// Almacén del primer campo del par actual, si la imagen es su segundo campo.
    destino: Option<usize>,
}

impl OperacionMarcado {
    /// Aplica una MMCO sobre los campos o sobre los cuadros según la imagen actual.
    fn aplicar(&self, dpb: &mut [Almacen], op: Mmco) -> Efecto {
        let campo = self.paridad.map(|paridad| CampoActual {
            paridad,
            frame_num: self.frame_num,
            max_frame_num: self.max_frame_num,
            poc: 0,
        });
        let (f, m) = (self.frame_num, self.max_frame_num);
        match (op, campo) {
            (Mmco::Unref(d), Some(c)) => mmco1_en_campo(dpb, &c, d),
            (Mmco::Unref(d), None) => mmco1_en_cuadro(dpb, f, m, d),
            (Mmco::UnrefLong(n), Some(c)) => mmco2_en_campo(dpb, &c, n),
            (Mmco::UnrefLong(n), None) => mmco2_en_cuadro(dpb, n),
            (Mmco::AssignLong(d, idx), Some(c)) => mmco3_en_campo(dpb, &c, d, idx),
            (Mmco::AssignLong(d, idx), None) => mmco3_en_cuadro(dpb, f, m, d, idx),
            (Mmco::MaxLong(n), _) => mmco4(dpb, n),
            (Mmco::Reset, _) => {
                mmco5(dpb);
                return Efecto::Reinicio;
            }
            (Mmco::CurrentLong(idx), Some(c)) => {
                mmco6_en_campo(dpb, self.destino, c.paridad, idx);
                return Efecto::ActualLargo(idx);
            }
            (Mmco::CurrentLong(idx), None) => {
                mmco6_en_cuadro(dpb, idx);
                return Efecto::ActualLargo(idx);
            }
        }
        Efecto::Ninguno
    }
}

#[cfg(test)]
mod tests;
