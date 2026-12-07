//! Referencias con campos: números de imagen, listas iniciales, modificación de listas, marcado y
//! emparejamiento (UIT-T H.264 08/2024, cláusulas 3.36, 3.37, 8.2.4 y cláusula 8.2.5).
//!
//! Lógica pura sobre el estado de cada almacén del DPB ([`EstadoAlmacen`]: `frame_num`, marca y
//! orden de cada campo), sin planos: decide qué campo de qué almacén entra en cada lista y qué
//! marcas cambian. El DPB real aplica esas decisiones a sus referencias. Con
//! `frame_mbs_only_flag` igual a 1 no se usa: el camino de cuadros sigue en `listas_ref.rs` y
//! `dpb.rs`.

// Lo conecta la decodificación de imágenes de campo; hasta entonces solo lo usan las pruebas.
#![cfg_attr(not(test), allow(dead_code))]

use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::almacen::Estructura;
use crate::error::DecodeError;

/// Paridad de un campo (cláusula 3.52 y cláusula 3.157): superior (filas pares) o inferior (filas impares).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Paridad {
    /// Campo superior (`bottom_field_flag` 0).
    Superior,
    /// Campo inferior (`bottom_field_flag` 1).
    Inferior,
}

impl Paridad {
    /// Las dos paridades, en el orden de los índices de [`EstadoAlmacen::marca`].
    pub(crate) const TODAS: [Self; 2] = [Self::Superior, Self::Inferior];

    /// Índice de la paridad en las tablas por campo: 0 superior y 1 inferior.
    #[must_use]
    pub(crate) const fn indice(self) -> usize {
        match self {
            Self::Superior => 0,
            Self::Inferior => 1,
        }
    }

    /// La paridad contraria.
    #[must_use]
    pub(crate) const fn opuesta(self) -> Self {
        match self {
            Self::Superior => Self::Inferior,
            Self::Inferior => Self::Superior,
        }
    }

    /// La paridad de una imagen de campo; `None` para un cuadro.
    #[must_use]
    pub(crate) const fn de(estructura: Estructura) -> Option<Self> {
        match estructura {
            Estructura::Cuadro => None,
            Estructura::Superior => Some(Self::Superior),
            Estructura::Inferior => Some(Self::Inferior),
        }
    }

    /// La estructura de una imagen de campo con esta paridad.
    #[must_use]
    pub(crate) const fn estructura(self) -> Estructura {
        match self {
            Self::Superior => Estructura::Superior,
            Self::Inferior => Estructura::Inferior,
        }
    }
}

/// Marca de referencia de un campo (cláusula 8.2.5): sin usar, de corto plazo o de largo plazo con su
/// `LongTermFrameIdx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Marca {
    /// «unused for reference» (o campo no decodificado).
    #[default]
    NoRef,
    /// «used for short-term reference».
    Corto,
    /// «used for long-term reference», con su `LongTermFrameIdx`.
    Largo(u32),
}

impl Marca {
    /// Cierto si es de corto plazo.
    #[must_use]
    pub(crate) const fn es_corto(self) -> bool {
        matches!(self, Self::Corto)
    }

    /// `LongTermFrameIdx` si es de largo plazo.
    #[must_use]
    pub(crate) const fn largo(self) -> Option<u32> {
        match self {
            Self::Largo(idx) => Some(idx),
            Self::NoRef | Self::Corto => None,
        }
    }

    /// Cierto si es de referencia (corto o largo plazo).
    #[must_use]
    pub(crate) const fn es_referencia(self) -> bool {
        !matches!(self, Self::NoRef)
    }
}

/// Estado de un almacén del DPB para las decisiones de lista y de marcado.
///
/// Invariante: un campo no decodificado tiene marca [`Marca::NoRef`] y orden `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct EstadoAlmacen {
    /// `frame_num` del cuadro o del par.
    pub(crate) frame_num: u32,
    /// Marca de cada campo, por [`Paridad::indice`].
    pub(crate) marca: [Marca; 2],
    /// `TopFieldOrderCnt` y `BottomFieldOrderCnt`, si el campo se decodificó.
    pub(crate) orden: [Option<i32>; 2],
    /// Cuadro «non-existing» de un hueco en `frame_num` (cláusula 8.2.5.2).
    pub(crate) inexistente: bool,
}

impl EstadoAlmacen {
    /// Marca del campo de paridad `p`.
    #[must_use]
    pub(crate) const fn marca_de(&self, p: Paridad) -> Marca {
        self.marca[p.indice()]
    }

    /// Cierto si algún campo es de referencia (cuenta para la ventana deslizante, cláusula 8.2.5.3).
    #[must_use]
    pub(crate) fn tiene_referencia(&self) -> bool {
        self.marca.iter().any(|m| m.es_referencia())
    }

    /// `PicOrderCnt` del almacén como entrada de lista (ec. 8-1): el mínimo de sus campos
    /// decodificados (cuadro o par) o el del único campo.
    #[must_use]
    pub(crate) fn pic_order_cnt(&self) -> Option<i32> {
        match self.orden {
            [Some(s), Some(i)] => Some(s.min(i)),
            [Some(o), None] | [None, Some(o)] => Some(o),
            [None, None] => None,
        }
    }

    /// El menor `LongTermFrameIdx` de sus campos de largo plazo.
    #[must_use]
    fn largo_menor(&self) -> Option<u32> {
        self.marca.iter().filter_map(|m| m.largo()).min()
    }

    /// Cierto si sirve como referencia de una imagen de cuadro (NOTE de cláusula 8.2.4.2.1):
    /// los dos campos marcados, los dos de corto plazo o los dos de largo plazo.
    #[must_use]
    pub(crate) fn apto_para_cuadro(&self) -> bool {
        match self.marca {
            [Marca::Corto, Marca::Corto] => true,
            [Marca::Largo(a), Marca::Largo(b)] => a == b,
            _ => false,
        }
    }
}

/// Acceso al [`EstadoAlmacen`] de una posición del DPB (el almacén real o, en las pruebas, el
/// estado solo).
pub(crate) trait ConEstado {
    /// El estado del almacén.
    fn estado(&self) -> &EstadoAlmacen;
    /// El estado del almacén, para cambiar sus marcas.
    fn estado_mut(&mut self) -> &mut EstadoAlmacen;
}

impl ConEstado for EstadoAlmacen {
    fn estado(&self) -> &EstadoAlmacen {
        self
    }
    fn estado_mut(&mut self) -> &mut EstadoAlmacen {
        self
    }
}

/// Un campo de un almacén del DPB: entrada de una lista de referencias de campo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CampoElegido {
    /// Índice del almacén en el DPB.
    pub(crate) almacen: usize,
    /// Paridad del campo.
    pub(crate) paridad: Paridad,
}

/// La imagen de campo que se decodifica: su paridad, su `frame_num`, `MaxFrameNum` y su
/// `PicOrderCnt`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CampoActual {
    /// Paridad del campo actual.
    pub(crate) paridad: Paridad,
    /// `frame_num` del corte actual.
    pub(crate) frame_num: u32,
    /// `MaxFrameNum` (cláusula 7.4.2.1.1).
    pub(crate) max_frame_num: u32,
    /// `PicOrderCnt( CurrPic )` (ec. 8-1).
    pub(crate) poc: i32,
}

impl CampoActual {
    /// `FrameNumWrap` de un almacén (ec. 8-27): `FrameNum − MaxFrameNum` si supera al actual.
    #[must_use]
    pub(crate) fn frame_num_wrap(&self, e: &EstadoAlmacen) -> i64 {
        frame_num_wrap(e.frame_num, self.frame_num, self.max_frame_num)
    }

    /// `PicNum` del campo `p` de un almacén de corto plazo (ec. 8-30 y 8-31).
    #[must_use]
    pub(crate) fn pic_num(&self, e: &EstadoAlmacen, p: Paridad) -> i64 {
        pic_num_de_campo(self.frame_num_wrap(e), p == self.paridad)
    }

    /// `CurrPicNum` de un campo (cláusula 7.4.3): `2 · frame_num + 1`.
    #[must_use]
    pub(crate) fn curr_pic_num(&self) -> i64 {
        2 * i64::from(self.frame_num) + 1
    }

    /// `MaxPicNum` de un campo (cláusula 7.4.3): `2 · MaxFrameNum`.
    #[must_use]
    pub(crate) fn max_pic_num(&self) -> i64 {
        2 * i64::from(self.max_frame_num)
    }
}

/// `FrameNumWrap` (ec. 8-27): `FrameNum − MaxFrameNum` si `FrameNum` supera el `frame_num` actual.
#[must_use]
pub(crate) fn frame_num_wrap(frame_num: u32, actual: u32, max_frame_num: u32) -> i64 {
    let f = i64::from(frame_num);
    if frame_num > actual {
        f - i64::from(max_frame_num)
    } else {
        f
    }
}

/// `PicNum` de un campo de corto plazo (ec. 8-30 y 8-31): `2 · FrameNumWrap + 1` con la misma
/// paridad que el campo actual y `2 · FrameNumWrap` con la contraria.
#[must_use]
pub(crate) fn pic_num_de_campo(frame_num_wrap: i64, misma_paridad: bool) -> i64 {
    2 * frame_num_wrap + i64::from(misma_paridad)
}

/// `LongTermPicNum` de un campo de largo plazo (ec. 8-32 y 8-33).
#[must_use]
pub(crate) fn long_term_pic_num_de_campo(long_term_frame_idx: u32, misma_paridad: bool) -> i64 {
    2 * i64::from(long_term_frame_idx) + i64::from(misma_paridad)
}

/// Alternancia de paridades de cláusula 8.2.4.2.5 sobre una lista ordenada de
/// almacenes: empieza por la paridad `inicial`, salta los campos que no cumplen `valido` y, cuando
/// una paridad se agota, sigue con los campos que queden de la otra, en orden.
pub(crate) fn alternar_paridades<T: ConEstado>(
    orden: &[usize],
    dpb: &[T],
    inicial: Paridad,
    valido: impl Fn(Marca) -> bool,
) -> Vec<CampoElegido> {
    let de_paridad = |p: Paridad| -> Vec<CampoElegido> {
        orden
            .iter()
            .filter(|&&i| dpb.get(i).is_some_and(|a| valido(a.estado().marca_de(p))))
            .map(|&almacen| CampoElegido {
                almacen,
                paridad: p,
            })
            .collect()
    };
    let (mut mismas, mut otras) = (
        de_paridad(inicial).into_iter(),
        de_paridad(inicial.opuesta()).into_iter(),
    );
    let mut lista = Vec::with_capacity(2 * orden.len());
    loop {
        let (a, b) = (mismas.next(), otras.next());
        if a.is_none() && b.is_none() {
            return lista;
        }
        lista.extend(a);
        lista.extend(b);
    }
}

/// Índices de los almacenes con algún campo de largo plazo, por `LongTermFrameIdx` ascendente.
fn largos_por_indice<T: ConEstado>(dpb: &[T]) -> Vec<usize> {
    let mut largos: Vec<usize> = (0..dpb.len())
        .filter(|&i| dpb[i].estado().largo_menor().is_some())
        .collect();
    largos.sort_by_key(|&i| dpb[i].estado().largo_menor());
    largos
}

/// Lista inicial P de una imagen de campo (cláusula 8.2.4.2.2 y cláusula 8.2.4.2.5):
/// almacenes con algún campo de corto plazo por `FrameNumWrap` descendente (el del par actual
/// incluido, si su primer campo es de referencia), luego los de largo plazo por `LongTermFrameIdx`,
/// cada grupo con la alternancia de paridades.
pub(crate) fn lista_p_de_campo<T: ConEstado>(dpb: &[T], actual: &CampoActual) -> Vec<CampoElegido> {
    let mut cortos: Vec<usize> = (0..dpb.len())
        .filter(|&i| dpb[i].estado().marca.iter().any(|m| m.es_corto()))
        .collect();
    cortos.sort_by_key(|&i| Reverse(actual.frame_num_wrap(dpb[i].estado())));
    let mut lista = alternar_paridades(&cortos, dpb, actual.paridad, Marca::es_corto);
    lista.extend(alternar_paridades(
        &largos_por_indice(dpb),
        dpb,
        actual.paridad,
        |m| m.largo().is_some(),
    ));
    lista
}

/// Listas iniciales B de una imagen de campo (cláusula 8.2.4.2.4 y cláusula 8.2.4.2.5).
///
/// - `refFrameList0ShortTerm`: entradas de corto plazo con `PicOrderCnt ≤` el actual, en orden
///   descendente, y luego las demás en ascendente; `refFrameList1ShortTerm`, las de `PicOrderCnt >`
///   el actual en ascendente y luego las demás en descendente. `PicOrderCnt` de una entrada, ec. 8-1.
/// - Con `pic_order_cnt_type` 0 (`excluir_inexistentes`) no entran los «non-existing».
/// - Largo plazo por `LongTermFrameIdx`; alternancia de paridades; si la lista 1 tiene más de una
///   entrada y es igual a la lista 0, se intercambian sus dos primeras.
pub(crate) fn listas_b_de_campo<T: ConEstado>(
    dpb: &[T],
    actual: &CampoActual,
    excluir_inexistentes: bool,
) -> (Vec<CampoElegido>, Vec<CampoElegido>) {
    let cortos: Vec<(usize, i32)> = (0..dpb.len())
        .filter_map(|i| {
            let e = dpb[i].estado();
            let candidato =
                e.marca.iter().any(|m| m.es_corto()) && !(excluir_inexistentes && e.inexistente);
            candidato
                .then_some(())
                .and(e.pic_order_cnt().map(|poc| (i, poc)))
        })
        .collect();
    let mut anteriores: Vec<(usize, i32)> = cortos
        .iter()
        .copied()
        .filter(|&(_, poc)| poc <= actual.poc)
        .collect();
    let mut posteriores: Vec<(usize, i32)> = cortos
        .iter()
        .copied()
        .filter(|&(_, poc)| poc > actual.poc)
        .collect();
    anteriores.sort_by_key(|&(_, poc)| Reverse(poc));
    posteriores.sort_by_key(|&(_, poc)| poc);
    let indices = |v: &[(usize, i32)], w: &[(usize, i32)]| -> Vec<usize> {
        v.iter().chain(w.iter()).map(|&(i, _)| i).collect()
    };
    let largos = largos_por_indice(dpb);
    let construir = |orden_cortos: &[usize]| -> Vec<CampoElegido> {
        let mut lista = alternar_paridades(orden_cortos, dpb, actual.paridad, Marca::es_corto);
        lista.extend(alternar_paridades(&largos, dpb, actual.paridad, |m| {
            m.largo().is_some()
        }));
        lista
    };
    let lista0 = construir(&indices(&anteriores, &posteriores));
    let mut lista1 = construir(&indices(&posteriores, &anteriores));
    if lista1.len() > 1 && lista1 == lista0 {
        lista1.swap(0, 1);
    }
    (lista0, lista1)
}

/// Código de `modification_of_pic_nums_idc` que resta a `picNumPred` (cláusula 7.4.3.1).
const IDC_RESTA: u32 = 0;
/// Código de `modification_of_pic_nums_idc` de largo plazo (cláusula 7.4.3.1).
const IDC_LARGO_PLAZO: u32 = 2;

/// El campo de corto plazo con `PicNum` igual a `pic_num`, si lo hay.
fn campo_por_pic_num<T: ConEstado>(
    dpb: &[T],
    actual: &CampoActual,
    pic_num: i64,
) -> Option<CampoElegido> {
    dpb.iter().enumerate().find_map(|(almacen, a)| {
        let e = a.estado();
        Paridad::TODAS
            .into_iter()
            .find(|&p| e.marca_de(p).es_corto() && actual.pic_num(e, p) == pic_num)
            .map(|paridad| CampoElegido { almacen, paridad })
    })
}

/// El campo de largo plazo con `LongTermPicNum` igual a `long_term_pic_num`, si lo hay.
fn campo_por_long_term_pic_num<T: ConEstado>(
    dpb: &[T],
    actual: &CampoActual,
    long_term_pic_num: i64,
) -> Option<CampoElegido> {
    dpb.iter().enumerate().find_map(|(almacen, a)| {
        let e = a.estado();
        Paridad::TODAS
            .into_iter()
            .find(|&p| {
                e.marca_de(p).largo().is_some_and(|idx| {
                    long_term_pic_num_de_campo(idx, p == actual.paridad) == long_term_pic_num
                })
            })
            .map(|paridad| CampoElegido { almacen, paridad })
    })
}

/// Modificación de una lista inicial de campos (cláusula 8.2.4.3) con
/// `MaxPicNum = 2 · MaxFrameNum` y `CurrPicNum = 2 · frame_num + 1`, y recorte a `num_activas`.
///
/// `mods` son los pares (`modification_of_pic_nums_idc`, valor) ya leídos, sin el 3 final.
///
/// # Errors
///
/// [`DecodeError::Truncated`] si una modificación nombra un campo que no está marcado.
pub(crate) fn modificar_lista_de_campos<T: ConEstado>(
    inicial: Vec<CampoElegido>,
    dpb: &[T],
    actual: &CampoActual,
    num_activas: usize,
    mods: &[(u32, u32)],
) -> Result<Vec<CampoElegido>, DecodeError> {
    let tope = num_activas.max(1);
    let mut lista = inicial;
    let (curr, max) = (actual.curr_pic_num(), actual.max_pic_num());
    let mut pred = curr;
    for (ref_idx, &(idc, valor)) in mods.iter().enumerate() {
        if ref_idx >= tope {
            break;
        }
        let elegido = if idc == IDC_LARGO_PLAZO {
            campo_por_long_term_pic_num(dpb, actual, i64::from(valor))
        } else {
            // Ec. 8-34 a 8-36: picNumNoWrap desde picNumPred y picNum con la vuelta de CurrPicNum.
            let diferencia = i64::from(valor) + 1;
            let sin_vuelta = if idc == IDC_RESTA {
                (pred - diferencia).rem_euclid(max)
            } else {
                (pred + diferencia).rem_euclid(max)
            };
            pred = sin_vuelta;
            let pic_num = if sin_vuelta > curr {
                sin_vuelta - max
            } else {
                sin_vuelta
            };
            campo_por_pic_num(dpb, actual, pic_num)
        }
        .ok_or(DecodeError::Truncated)?;
        // Ec. 8-37 y 8-38: el elegido pasa a la posición ref_idx y se quita su repetición posterior.
        lista.insert(ref_idx.min(lista.len()), elegido);
        if let Some(rep) = lista
            .iter()
            .enumerate()
            .skip(ref_idx + 1)
            .find(|&(_, c)| *c == elegido)
            .map(|(i, _)| i)
        {
            lista.remove(rep);
        }
    }
    lista.truncate(tope);
    Ok(lista)
}

/// Ventana deslizante con campos (cláusula 8.2.5.3): si los almacenes con algún campo
/// de referencia llegan a `Max(max_num_ref_frames, 1)`, desmarca los dos campos del almacén de
/// corto plazo con menor `FrameNumWrap`. Devuelve su índice, si desmarcó alguno.
///
/// No se aplica al segundo campo de un par cuyo primer campo es de corto plazo:
/// eso lo decide [`segundo_campo_de_par_corto`] antes.
pub(crate) fn ventana_deslizante<T: ConEstado>(
    dpb: &mut [T],
    max_num_ref_frames: usize,
    frame_num: u32,
    max_frame_num: u32,
) -> Option<usize> {
    let con_referencia = dpb.iter().filter(|a| a.estado().tiene_referencia()).count();
    if con_referencia < max_num_ref_frames.max(1) {
        return None;
    }
    // Un almacén con un campo de corto plazo y el otro de largo plazo no es «de corto plazo»: JM 19.0
    // (`ldecod/src/mbuffer.c:1659`, `is_reference && !is_long_term`) no lo elige.
    let victima = (0..dpb.len())
        .filter(|&i| {
            let e = dpb[i].estado();
            e.marca.iter().any(|m| m.es_corto()) && e.largo_menor().is_none()
        })
        .min_by_key(|&i| frame_num_wrap(dpb[i].estado().frame_num, frame_num, max_frame_num))?;
    dpb[victima].estado_mut().marca = [Marca::NoRef; 2];
    Some(victima)
}

/// Cierto si el campo actual es el segundo de un par complementario de referencia cuyo primer
/// campo es de corto plazo: entonces el actual queda de corto plazo sin
/// ventana deslizante.
#[must_use]
pub(crate) fn segundo_campo_de_par_corto(primero: Option<&EstadoAlmacen>, actual: Paridad) -> bool {
    primero.is_some_and(|e| e.marca_de(actual.opuesta()).es_corto())
}

/// MMCO 1 en un campo (cláusula 8.2.5.4.1): desmarca el campo de corto plazo con
/// `PicNum = CurrPicNum − (difference_of_pic_nums_minus1 + 1)`; el otro campo no cambia.
pub(crate) fn mmco1_en_campo<T: ConEstado>(
    dpb: &mut [T],
    actual: &CampoActual,
    diferencia_menos1: u32,
) {
    let pic_num_x = actual.curr_pic_num() - (i64::from(diferencia_menos1) + 1);
    if let Some(c) = campo_por_pic_num(dpb, actual, pic_num_x) {
        dpb[c.almacen].estado_mut().marca[c.paridad.indice()] = Marca::NoRef;
    }
}

/// MMCO 2 en un campo (cláusula 8.2.5.4.2): desmarca el campo de largo plazo con ese
/// `LongTermPicNum`; el otro campo no cambia.
pub(crate) fn mmco2_en_campo<T: ConEstado>(
    dpb: &mut [T],
    actual: &CampoActual,
    long_term_pic_num: u32,
) {
    if let Some(c) = campo_por_long_term_pic_num(dpb, actual, i64::from(long_term_pic_num)) {
        dpb[c.almacen].estado_mut().marca[c.paridad.indice()] = Marca::NoRef;
    }
}

/// Desmarca todo campo de largo plazo con `LongTermFrameIdx` igual a `idx` que no sea el campo
/// complementario `respetado` (cláusula 8.2.5.4.3 y cláusula 8.2.5.4.6: el otro campo del mismo par conserva el
/// índice).
fn liberar_indice_largo<T: ConEstado>(dpb: &mut [T], idx: u32, respetado: Option<CampoElegido>) {
    for (almacen, a) in dpb.iter_mut().enumerate() {
        for p in Paridad::TODAS {
            let es_respetado = respetado.is_some_and(|r| r.almacen == almacen && r.paridad == p);
            let m = &mut a.estado_mut().marca[p.indice()];
            if *m == Marca::Largo(idx) && !es_respetado {
                *m = Marca::NoRef;
            }
        }
    }
}

/// MMCO 3 en un campo (cláusula 8.2.5.4.3): el campo de corto plazo con `picNumX`
/// pasa a largo plazo con `LongTermFrameIdx`; antes se libera ese índice en cualquier otro campo,
/// salvo en el campo complementario del mismo par.
pub(crate) fn mmco3_en_campo<T: ConEstado>(
    dpb: &mut [T],
    actual: &CampoActual,
    diferencia_menos1: u32,
    long_term_frame_idx: u32,
) {
    let pic_num_x = actual.curr_pic_num() - (i64::from(diferencia_menos1) + 1);
    let Some(c) = campo_por_pic_num(dpb, actual, pic_num_x) else {
        return;
    };
    let complementario = CampoElegido {
        almacen: c.almacen,
        paridad: c.paridad.opuesta(),
    };
    liberar_indice_largo(dpb, long_term_frame_idx, Some(complementario));
    dpb[c.almacen].estado_mut().marca[c.paridad.indice()] = Marca::Largo(long_term_frame_idx);
}

/// MMCO 4 (cláusula 8.2.5.4.4): desmarca los campos de largo plazo con
/// `LongTermFrameIdx > max_long_term_frame_idx_plus1 − 1`.
pub(crate) fn mmco4<T: ConEstado>(dpb: &mut [T], max_long_term_frame_idx_plus1: u32) {
    for a in dpb.iter_mut() {
        for m in &mut a.estado_mut().marca {
            if m.largo()
                .is_some_and(|idx| idx + 1 > max_long_term_frame_idx_plus1)
            {
                *m = Marca::NoRef;
            }
        }
    }
}

/// MMCO 5 (cláusula 8.2.5.4.5): desmarca todas las referencias.
pub(crate) fn mmco5<T: ConEstado>(dpb: &mut [T]) {
    for a in dpb.iter_mut() {
        a.estado_mut().marca = [Marca::NoRef; 2];
    }
}

/// MMCO 6 en un campo (cláusula 8.2.5.4.6): libera `LongTermFrameIdx` en cualquier otro
/// campo salvo el primer campo del par actual (`par_actual`, si el actual es su segundo campo); el
/// llamador marca después el campo actual con [`Marca::Largo`].
pub(crate) fn mmco6_en_campo<T: ConEstado>(
    dpb: &mut [T],
    par_actual: Option<usize>,
    actual: Paridad,
    long_term_frame_idx: u32,
) {
    let primer_campo = par_actual.map(|almacen| CampoElegido {
        almacen,
        paridad: actual.opuesta(),
    });
    liberar_indice_largo(dpb, long_term_frame_idx, primer_campo);
}

/// El almacén con los dos campos de corto plazo cuyo `PicNum` de cuadro (ec. 8-28, igual a
/// `FrameNumWrap`) vale `pic_num`.
fn cuadro_corto_por_pic_num<T: ConEstado>(
    dpb: &[T],
    frame_num: u32,
    max_frame_num: u32,
    pic_num: i64,
) -> Option<usize> {
    dpb.iter().position(|a| {
        let e = a.estado();
        e.marca == [Marca::Corto; 2]
            && frame_num_wrap(e.frame_num, frame_num, max_frame_num) == pic_num
    })
}

/// MMCO 1 en una imagen de cuadro (cláusula 8.2.5.4.1): desmarca el cuadro o par
/// de corto plazo con `PicNum = frame_num − (difference_of_pic_nums_minus1 + 1)` y sus dos campos.
pub(crate) fn mmco1_en_cuadro<T: ConEstado>(
    dpb: &mut [T],
    frame_num: u32,
    max_frame_num: u32,
    diferencia_menos1: u32,
) {
    let pic_num_x = i64::from(frame_num) - (i64::from(diferencia_menos1) + 1);
    if let Some(i) = cuadro_corto_por_pic_num(dpb, frame_num, max_frame_num, pic_num_x) {
        dpb[i].estado_mut().marca = [Marca::NoRef; 2];
    }
}

/// MMCO 2 en una imagen de cuadro (cláusula 8.2.5.4.2): desmarca el cuadro o par de
/// largo plazo con `LongTermPicNum` (ec. 8-29, igual a `LongTermFrameIdx`) y sus dos campos.
pub(crate) fn mmco2_en_cuadro<T: ConEstado>(dpb: &mut [T], long_term_pic_num: u32) {
    for a in dpb.iter_mut() {
        if a.estado().marca == [Marca::Largo(long_term_pic_num); 2] {
            a.estado_mut().marca = [Marca::NoRef; 2];
        }
    }
}

/// MMCO 3 en una imagen de cuadro (cláusula 8.2.5.4.3): libera `LongTermFrameIdx`
/// en cualquier campo y pasa a largo plazo los dos campos del cuadro con `picNumX`.
pub(crate) fn mmco3_en_cuadro<T: ConEstado>(
    dpb: &mut [T],
    frame_num: u32,
    max_frame_num: u32,
    diferencia_menos1: u32,
    long_term_frame_idx: u32,
) {
    let pic_num_x = i64::from(frame_num) - (i64::from(diferencia_menos1) + 1);
    let Some(i) = cuadro_corto_por_pic_num(dpb, frame_num, max_frame_num, pic_num_x) else {
        return;
    };
    liberar_indice_largo(dpb, long_term_frame_idx, None);
    dpb[i].estado_mut().marca = [Marca::Largo(long_term_frame_idx); 2];
}

/// MMCO 6 en una imagen de cuadro (cláusula 8.2.5.4.6): libera `LongTermFrameIdx` en
/// cualquier campo; el llamador marca después el cuadro actual.
pub(crate) fn mmco6_en_cuadro<T: ConEstado>(dpb: &mut [T], long_term_frame_idx: u32) {
    liberar_indice_largo(dpb, long_term_frame_idx, None);
}

/// Lo que importa de un campo decodificado para saber si forma par con el anterior.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DatosCampo {
    /// Paridad del campo.
    pub(crate) paridad: Paridad,
    /// `frame_num` de su cabecera.
    pub(crate) frame_num: u32,
    /// `nal_ref_idc` distinto de 0.
    pub(crate) referencia: bool,
    /// Imagen IDR (`nal_unit_type` 5).
    pub(crate) idr: bool,
    /// Lleva `memory_management_control_operation` 5.
    pub(crate) mmco5: bool,
}

/// Cierto si `segundo`, que sigue a `primero` en orden de decodificación (unidades de acceso
/// consecutivas) y siendo `primero` un campo aún sin pareja, forma con él un par complementario
/// (cláusula 3.36 y cláusula 3.37):
/// - de referencia: los dos de referencia, el mismo `frame_num`, y el segundo ni IDR ni con MMCO 5;
/// - de no referencia: los dos de no referencia y el mismo `frame_num`.
///
/// En los dos casos se exige paridad opuesta (cláusula 7.4.3; JM 19.0, `ldecod/src/mbuffer.c`,
/// `store_picture_in_dpb`, solo empareja un superior con un inferior y al revés).
#[must_use]
pub(crate) fn forman_par(primero: &DatosCampo, segundo: &DatosCampo) -> bool {
    let misma_imagen =
        segundo.paridad == primero.paridad.opuesta() && segundo.frame_num == primero.frame_num;
    let de_referencia = primero.referencia && segundo.referencia && !segundo.idr && !segundo.mmco5;
    let de_no_referencia = !primero.referencia && !segundo.referencia;
    misma_imagen && (de_referencia || de_no_referencia)
}

/// Conexión con el decodificador: `ContextoListas`, `ImagenCerrada`, `RefsImagen` y los métodos
/// del DPB con campos.
pub(crate) mod conexion;

#[cfg(test)]
mod tests;
