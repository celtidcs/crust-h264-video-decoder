//! Grupos de cortes (FMO): descripción del mapa en el PPS y su derivación.
//!
//! Este módulo hace tres cosas y ninguna más:
//! - lee la parte de FMO del PPS, la que sigue a `num_slice_groups_minus1` (UIT-T H.264, cláusula 7.3.2.2),
//!   y valida sus rangos (cláusula 7.4.2.2 y Anexo A);
//! - deriva el mapa de unidades a grupos `mapUnitToSliceGroupMap` (cláusula 8.2.2.1 a cláusula 8.2.2.7);
//! - da `NextMbAddress` (cláusula 8.2.2, ecuación 8-16) sobre ese mapa.
//!
//! Es lógica pura: no lee macrobloques ni guarda estado de imagen. Solo cubre imágenes de cuadro,
//! en las que una unidad del mapa es un macrobloque (cláusula 8.2.2.8, ecuación 8-24).
//!
//! Fuente: Rec. UIT-T H.264 (08/2024), <https://www.itu.int/rec/T-REC-H.264-202408-S>.

use crate::DecodeError;
use alloc::vec;
use alloc::vec::Vec;
use crust_h264_common::BitReader;

/// Máximo de `num_slice_groups_minus1`: de 0 a 7 en los perfiles que admiten FMO (Anexo A, cláusula A.2.1
/// Baseline y cláusula A.2.3 Extended). Acota además la memoria que puede pedir un PPS hostil.
pub(crate) const MAX_NUM_SLICE_GROUPS_MINUS1: u32 = 7;

/// `slice_group_map_type` de los grupos entrelazados (cláusula 7.4.2.2).
const TIPO_ENTRELAZADO: u32 = 0;
/// `slice_group_map_type` de los grupos dispersos (cláusula 7.4.2.2).
const TIPO_DISPERSO: u32 = 1;
/// `slice_group_map_type` de los rectángulos de primer plano con grupo sobrante (cláusula 7.4.2.2).
const TIPO_PRIMER_PLANO: u32 = 2;
/// `slice_group_map_type` de la caja que crece desde el centro (cláusula 7.4.2.2, tabla 8-1).
const TIPO_CAJA: u32 = 3;
/// `slice_group_map_type` del barrido en orden de trama (cláusula 7.4.2.2, tabla 8-1).
const TIPO_BARRIDO: u32 = 4;
/// `slice_group_map_type` de la cortina por columnas (cláusula 7.4.2.2, tabla 8-1).
const TIPO_CORTINA: u32 = 5;
/// `slice_group_map_type` del mapa explícito (cláusula 7.4.2.2).
const TIPO_EXPLICITO: u32 = 6;

/// Forma de crecimiento de los tipos cambiantes 3, 4 y 5 (tabla 8-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FormaCambiante {
    /// Tipo 3: caja que crece en espiral desde el centro (cláusula 8.2.2.4).
    Caja,
    /// Tipo 4: barrido en orden de trama (cláusula 8.2.2.5).
    Barrido,
    /// Tipo 5: cortina que avanza por columnas (cláusula 8.2.2.6).
    Cortina,
}

/// Descripción del reparto de macrobloques en grupos de cortes que trae un PPS.
///
/// Invariantes que garantiza [`MapaGrupos::leer`]: como mucho
/// `MAX_NUM_SLICE_GROUPS_MINUS1 + 1` grupos; todos los tramos y la tasa son al menos 1; cada
/// identificador explícito es menor que el número de grupos. Lo que depende del tamaño de la
/// imagen (que llega en el SPS) se valida en [`MapaGrupos::mapa_unidades`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MapaGrupos {
    /// Un solo grupo (`num_slice_groups_minus1 == 0`): no hay FMO.
    Unico,
    /// Tipo 0: cada grupo ocupa `tramos[g]` unidades seguidas, por turnos (cláusula 8.2.2.1).
    Entrelazado {
        /// `run_length_minus1[g] + 1` de cada grupo, en orden.
        tramos: Vec<u32>,
    },
    /// Tipo 1: reparto disperso en damero (cláusula 8.2.2.2).
    Disperso {
        /// Número de grupos (`num_slice_groups_minus1 + 1`).
        grupos: u32,
    },
    /// Tipo 2: rectángulos de primer plano y un último grupo con lo que sobra (cláusula 8.2.2.3).
    PrimerPlano {
        /// `(top_left[g], bottom_right[g])` de los grupos 0 a `num_slice_groups_minus1 - 1`.
        rectangulos: Vec<(u32, u32)>,
    },
    /// Tipos 3, 4 y 5: dos grupos cuyo tamaño cambia en cada imagen con
    /// `slice_group_change_cycle` (cláusula 8.2.2.4 a cláusula 8.2.2.6).
    Cambiante {
        /// Forma de crecimiento del grupo 0.
        forma: FormaCambiante,
        /// `slice_group_change_direction_flag` (0 o 1): sentido de crecimiento (tabla 8-1).
        sentido: u32,
        /// `SliceGroupChangeRate` (ecuación 7-25), al menos 1.
        tasa: u32,
    },
    /// Tipo 6: grupo de cada unidad del mapa, explícito (cláusula 8.2.2.7).
    Explicito {
        /// `slice_group_id[i]` de cada unidad, en orden de trama.
        ids: Vec<u8>,
    },
}

impl MapaGrupos {
    /// Lee la sintaxis de FMO del PPS que sigue a `num_slice_groups_minus1` (cláusula 7.3.2.2).
    ///
    /// `num_slice_groups_minus1` es el valor ya leído. Con 0 no lee nada y devuelve
    /// [`MapaGrupos::Unico`].
    ///
    /// # Errores
    /// - [`DecodeError::Truncated`] si el PPS se acaba antes de tiempo.
    /// - [`DecodeError::Unsupported`] si un valor está fuera del rango que permite la norma: más de
    ///   ocho grupos, tipo mayor que 6, tipos 3 a 5 con más de dos grupos (cláusula 7.4.2.2), un tramo o una
    ///   tasa que no caben en 32 bits, o un identificador explícito mayor que
    ///   `num_slice_groups_minus1`.
    pub(crate) fn leer(
        r: &mut BitReader,
        num_slice_groups_minus1: u32,
    ) -> Result<Self, DecodeError> {
        if num_slice_groups_minus1 == 0 {
            return Ok(Self::Unico);
        }
        if num_slice_groups_minus1 > MAX_NUM_SLICE_GROUPS_MINUS1 {
            return Err(DecodeError::Unsupported("num_slice_groups_minus1 > 7"));
        }
        let grupos = num_slice_groups_minus1 + 1;
        match r.read_ue()? {
            TIPO_ENTRELAZADO => {
                let tramos = (0..grupos)
                    .map(|_| leer_mas_uno(r))
                    .collect::<Result<Vec<u32>, DecodeError>>()?;
                Ok(Self::Entrelazado { tramos })
            }
            TIPO_DISPERSO => Ok(Self::Disperso { grupos }),
            TIPO_PRIMER_PLANO => {
                let rectangulos = (0..num_slice_groups_minus1)
                    .map(|_| -> Result<(u32, u32), DecodeError> {
                        Ok((r.read_ue()?, r.read_ue()?))
                    })
                    .collect::<Result<Vec<(u32, u32)>, DecodeError>>()?;
                Ok(Self::PrimerPlano { rectangulos })
            }
            tipo @ (TIPO_CAJA | TIPO_BARRIDO | TIPO_CORTINA) => {
                if grupos != 2 {
                    return Err(DecodeError::Unsupported(
                        "slice_group_map_type 3-5 with more than two slice groups",
                    ));
                }
                let forma = match tipo {
                    TIPO_CAJA => FormaCambiante::Caja,
                    TIPO_BARRIDO => FormaCambiante::Barrido,
                    _ => FormaCambiante::Cortina,
                };
                let sentido = u32::from(r.read_bit()?);
                let tasa = leer_mas_uno(r)?;
                Ok(Self::Cambiante {
                    forma,
                    sentido,
                    tasa,
                })
            }
            TIPO_EXPLICITO => Ok(Self::Explicito {
                ids: leer_ids_explicitos(r, grupos)?,
            }),
            _ => Err(DecodeError::Unsupported("slice_group_map_type > 6")),
        }
    }

    /// Bits de `slice_group_change_cycle` en la cabecera de corte, o `None` si el mapa no es de
    /// los tipos 3 a 5 y la cabecera no lo lleva (cláusula 7.3.3).
    ///
    /// Ecuación 7-37: `Ceil(Log2(PicSizeInMapUnits ÷ SliceGroupChangeRate + 1))`, con división
    /// exacta. Se calcula como `Ceil(Log2(Ceil(PicSizeInMapUnits / SliceGroupChangeRate) + 1))`,
    /// que da lo mismo en enteros: no hay potencia de 2 entre `x + 1` y `Ceil(x) + 1`.
    #[must_use]
    pub(crate) fn bits_ciclo(&self, unidades: u32) -> Option<u32> {
        match self {
            Self::Cambiante { tasa, .. } => {
                Some(techo_log2(unidades.div_ceil(*tasa).saturating_add(1)))
            }
            _ => None,
        }
    }

    /// Deriva `mapUnitToSliceGroupMap` de una imagen de `ancho` × `alto` unidades (cláusula 8.2.2).
    ///
    /// `ciclo` es `slice_group_change_cycle` (solo cuenta en los tipos 3 a 5). En imágenes de
    /// cuadro la unidad del mapa es el macrobloque, así que el resultado es también
    /// `MbToSliceGroupMap` (ecuación 8-24).
    ///
    /// # Errores
    /// [`DecodeError::Unsupported`] si el PPS no cuadra con el tamaño de la imagen (cláusula 7.4.2.2 y
    /// cláusula 7.4.3): un tramo mayor que la imagen, un rectángulo fuera de ella o con las esquinas
    /// cruzadas, una tasa mayor que la imagen, un ciclo mayor que
    /// `Ceil(PicSizeInMapUnits ÷ SliceGroupChangeRate)` o un mapa explícito de otro tamaño; y si
    /// la imagen está vacía.
    pub(crate) fn mapa_unidades(
        &self,
        ancho: u32,
        alto: u32,
        ciclo: u32,
    ) -> Result<Vec<u8>, DecodeError> {
        let unidades =
            ancho
                .checked_mul(alto)
                .filter(|&u| u > 0)
                .ok_or(DecodeError::Unsupported(
                    "empty picture for slice group map",
                ))?;
        match self {
            Self::Unico => Ok(vec![0; unidades as usize]),
            Self::Entrelazado { tramos } => mapa_entrelazado(tramos, unidades),
            Self::Disperso { grupos } => Ok(mapa_disperso(*grupos, ancho, unidades)),
            Self::PrimerPlano { rectangulos } => mapa_primer_plano(rectangulos, ancho, unidades),
            Self::Cambiante {
                forma,
                sentido,
                tasa,
            } => {
                let en_grupo_cero = unidades_grupo_cero(*tasa, unidades, ciclo)?;
                Ok(match forma {
                    FormaCambiante::Caja => mapa_caja(*sentido, ancho, alto, en_grupo_cero),
                    FormaCambiante::Barrido => mapa_barrido(*sentido, unidades, en_grupo_cero),
                    FormaCambiante::Cortina => mapa_cortina(*sentido, ancho, alto, en_grupo_cero),
                })
            }
            Self::Explicito { ids } => {
                if ids.len() != unidades as usize {
                    return Err(DecodeError::Unsupported(
                        "pic_size_in_map_units_minus1 does not match the picture",
                    ));
                }
                Ok(ids.clone())
            }
        }
    }
}

/// Cuántos macrobloques cubre cada unidad de mapa de grupos de cortes (cláusula 8.2.2.8).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UnidadMapa {
    /// Con `frame_mbs_only_flag` 1 o en una imagen de campo, cada unidad es un macrobloque (8-24).
    Macrobloque,
    /// En un cuadro MBAFF, cada unidad es un par de macrobloques, de direcciones consecutivas
    /// (8-25).
    ParMbaff,
    /// En un cuadro sin MBAFF de una secuencia con campos, cada unidad cubre dos macrobloques en
    /// vertical, de filas consecutivas (8-26).
    ParVertical,
}

/// `MbToSliceGroupMap` a partir de `mapUnitToSliceGroupMap` (cláusula 8.2.2.8, ecuaciones 8-24 a 8-26).
pub(crate) fn mapa_de_macrobloques(unidades: Vec<u8>, ancho: usize, unidad: UnidadMapa) -> Vec<u8> {
    match unidad {
        UnidadMapa::ParVertical if ancho != 0 => (0..unidades.len() * 2)
            .map(|i| unidades[(i / (2 * ancho)) * ancho + (i % ancho)])
            .collect(),
        UnidadMapa::ParMbaff => (0..unidades.len() * 2).map(|i| unidades[i / 2]).collect(),
        _ => unidades,
    }
}

/// `NextMbAddress(n)` (cláusula 8.2.2, ecuación 8-16): la dirección del siguiente macrobloque de `mapa`
/// que está en el mismo grupo que `n`, o `mapa.len()` (`PicSizeInMbs`) si no queda ninguno.
#[must_use]
pub(crate) fn siguiente_mb(mapa: &[u8], n: usize) -> usize {
    let Some(&grupo) = mapa.get(n) else {
        return mapa.len();
    };
    mapa.iter()
        .skip(n + 1)
        .position(|&g| g == grupo)
        .map_or(mapa.len(), |p| n + 1 + p)
}

/// Lee un `ue(v)` que la sintaxis codifica «menos uno» y le suma 1. Un valor que no cabe en
/// 32 bits no es un tamaño válido de ninguna imagen: se rechaza.
fn leer_mas_uno(r: &mut BitReader) -> Result<u32, DecodeError> {
    r.read_ue()?
        .checked_add(1)
        .ok_or(DecodeError::Unsupported("slice group size out of range"))
}

/// Lee `pic_size_in_map_units_minus1` y los `slice_group_id[i]` del tipo 6 (cláusula 7.3.2.2). Cada
/// identificador ocupa `Ceil(Log2(num_slice_groups_minus1 + 1))` bits (cláusula 7.4.2.2) y no puede pasar
/// de `num_slice_groups_minus1`. La lista crece a medida que se lee, así que un tamaño hostil
/// acaba en [`DecodeError::Truncated`] cuando se agota el PPS, sin reservar memoria antes.
fn leer_ids_explicitos(r: &mut BitReader, grupos: u32) -> Result<Vec<u8>, DecodeError> {
    let unidades = leer_mas_uno(r)?;
    let bits = techo_log2(grupos);
    let mut ids = Vec::new();
    for _ in 0..unidades {
        let id = r.read_bits(bits)?;
        if id >= grupos {
            return Err(DecodeError::Unsupported(
                "slice_group_id > num_slice_groups_minus1",
            ));
        }
        // `grupos` ≤ MAX_NUM_SLICE_GROUPS_MINUS1 + 1, así que `id` cabe en un byte.
        ids.push(u8::try_from(id).map_err(|_| DecodeError::Inconsistent("slice_group_id"))?);
    }
    Ok(ids)
}

/// `Ceil(Log2(v))` para `v ≥ 1`: el menor `b` con `2^b ≥ v`.
fn techo_log2(v: u32) -> u32 {
    u32::BITS - v.saturating_sub(1).leading_zeros()
}

/// Longitud de una lista acotada por `MAX_NUM_SLICE_GROUPS_MINUS1`, como `u32`.
fn longitud_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Grupo como byte. Los grupos están acotados por `MAX_NUM_SLICE_GROUPS_MINUS1 + 1`.
fn grupo_u8(g: u32) -> u8 {
    u8::try_from(g).unwrap_or(u8::MAX)
}

/// `MapUnitsInSliceGroup0` (ecuación 7-36), tras comprobar la tasa (cláusula 7.4.2.2: como mucho
/// `PicSizeInMapUnits`) y el ciclo (cláusula 7.4.3: como mucho
/// `Ceil(PicSizeInMapUnits ÷ SliceGroupChangeRate)`).
fn unidades_grupo_cero(tasa: u32, unidades: u32, ciclo: u32) -> Result<u32, DecodeError> {
    if tasa > unidades {
        return Err(DecodeError::Unsupported(
            "slice_group_change_rate_minus1 out of range",
        ));
    }
    if ciclo > unidades.div_ceil(tasa) {
        return Err(DecodeError::Unsupported(
            "slice_group_change_cycle out of range",
        ));
    }
    Ok(ciclo.saturating_mul(tasa).min(unidades))
}

/// Tipo 0, ecuación 8-17: los grupos se turnan, cada uno con su tramo, hasta llenar la imagen.
fn mapa_entrelazado(tramos: &[u32], unidades: u32) -> Result<Vec<u8>, DecodeError> {
    if tramos.iter().any(|&t| t > unidades) {
        return Err(DecodeError::Unsupported("run_length_minus1 out of range"));
    }
    let total = unidades as usize;
    let mut mapa = vec![0u8; total];
    let mut i = 0usize;
    while i < total {
        for (g, &tramo) in tramos.iter().enumerate() {
            if i >= total {
                break;
            }
            let fin = (i + tramo as usize).min(total);
            mapa[i..fin].fill(grupo_u8(longitud_u32(g)));
            i += tramo as usize;
        }
    }
    Ok(mapa)
}

/// Tipo 1, ecuación 8-18.
fn mapa_disperso(grupos: u32, ancho: u32, unidades: u32) -> Vec<u8> {
    (0..unidades)
        .map(|i| grupo_u8(((i % ancho) + (((i / ancho) * grupos) / 2)) % grupos))
        .collect()
}

/// Tipo 2, ecuación 8-19: todo empieza en el último grupo y cada rectángulo, del último al
/// primero, se queda con lo suyo; así el grupo de número menor gana donde se solapan.
fn mapa_primer_plano(
    rectangulos: &[(u32, u32)],
    ancho: u32,
    unidades: u32,
) -> Result<Vec<u8>, DecodeError> {
    for &(arriba_izquierda, abajo_derecha) in rectangulos {
        if arriba_izquierda > abajo_derecha
            || abajo_derecha >= unidades
            || arriba_izquierda % ancho > abajo_derecha % ancho
        {
            return Err(DecodeError::Unsupported(
                "top_left / bottom_right out of range",
            ));
        }
    }
    let sobrante = grupo_u8(longitud_u32(rectangulos.len()));
    let mut mapa = vec![sobrante; unidades as usize];
    for (g, &(arriba_izquierda, abajo_derecha)) in rectangulos.iter().enumerate().rev() {
        let (y0, x0) = (arriba_izquierda / ancho, arriba_izquierda % ancho);
        let (y1, x1) = (abajo_derecha / ancho, abajo_derecha % ancho);
        for y in y0..=y1 {
            let fila = (y * ancho) as usize;
            mapa[fila + x0 as usize..=fila + x1 as usize].fill(grupo_u8(longitud_u32(g)));
        }
    }
    Ok(mapa)
}

/// Tipo 3, ecuación 8-20: el grupo 0 crece en espiral desde el centro, en el sentido de las
/// agujas del reloj con `sentido` 0 y al revés con 1, hasta tener `en_grupo_cero` unidades.
///
/// Termina porque `en_grupo_cero ≤ ancho · alto` y la espiral, que solo se para en los bordes,
/// acaba pasando por todas las unidades de la imagen.
fn mapa_caja(sentido: u32, ancho: u32, alto: u32, en_grupo_cero: u32) -> Vec<u8> {
    let (ancho, alto, f) = (i64::from(ancho), i64::from(alto), i64::from(sentido));
    let mut mapa = vec![1u8; (ancho * alto) as usize];
    let (mut x, mut y) = ((ancho - f) / 2, (alto - f) / 2);
    let (mut izquierda, mut arriba, mut derecha, mut abajo) = (x, y, x, y);
    let (mut dx, mut dy) = (f - 1, f);
    let mut k = 0u32;
    while k < en_grupo_cero {
        let celda = &mut mapa[(y * ancho + x) as usize];
        let vacia = *celda == 1;
        if vacia {
            *celda = 0;
        }
        if dx == -1 && x == izquierda {
            izquierda = (izquierda - 1).max(0);
            x = izquierda;
            (dx, dy) = (0, 2 * f - 1);
        } else if dx == 1 && x == derecha {
            derecha = (derecha + 1).min(ancho - 1);
            x = derecha;
            (dx, dy) = (0, 1 - 2 * f);
        } else if dy == -1 && y == arriba {
            arriba = (arriba - 1).max(0);
            y = arriba;
            (dx, dy) = (1 - 2 * f, 0);
        } else if dy == 1 && y == abajo {
            abajo = (abajo + 1).min(alto - 1);
            y = abajo;
            (dx, dy) = (2 * f - 1, 0);
        } else {
            (x, y) = (x + dx, y + dy);
        }
        k += u32::from(vacia);
    }
    mapa
}

/// `sizeOfUpperLeftGroup` (ecuación 8-14) de los tipos 4 y 5.
fn tamano_grupo_superior_izquierdo(sentido: u32, unidades: u32, en_grupo_cero: u32) -> u32 {
    if sentido == 1 {
        unidades - en_grupo_cero
    } else {
        en_grupo_cero
    }
}

/// Tipo 4, ecuación 8-21: las primeras unidades en orden de trama van a un grupo y el resto al
/// otro.
fn mapa_barrido(sentido: u32, unidades: u32, en_grupo_cero: u32) -> Vec<u8> {
    let primeras = tamano_grupo_superior_izquierdo(sentido, unidades, en_grupo_cero);
    (0..unidades)
        .map(|i| grupo_u8(if i < primeras { sentido } else { 1 - sentido }))
        .collect()
}

/// Tipo 5, ecuación 8-22: como el tipo 4, pero recorriendo la imagen por columnas.
fn mapa_cortina(sentido: u32, ancho: u32, alto: u32, en_grupo_cero: u32) -> Vec<u8> {
    let primeras = tamano_grupo_superior_izquierdo(sentido, ancho * alto, en_grupo_cero);
    let mut mapa = vec![0u8; (ancho * alto) as usize];
    let mut k = 0u32;
    for j in 0..ancho {
        for i in 0..alto {
            let grupo = if k < primeras { sentido } else { 1 - sentido };
            mapa[(i * ancho + j) as usize] = grupo_u8(grupo);
            k += 1;
        }
    }
    mapa
}

#[cfg(test)]
mod tests {
    //! Mapas calculados a mano con las ecuaciones de cláusula 8.2.2, uno por tipo, y los rechazos de
    //! valores fuera de rango.
    use super::*;
    use crust_h264_common::BitWriter;

    /// PPS mínimo con solo la parte de FMO: escribe con `escribir` y devuelve los bytes, ya con
    /// los bits de cola de RBSP.
    fn bits(escribir: impl FnOnce(&mut BitWriter)) -> Vec<u8> {
        let mut w = BitWriter::new();
        escribir(&mut w);
        w.rbsp_trailing_bits();
        w.into_bytes()
    }

    fn leer(datos: &[u8], num_slice_groups_minus1: u32) -> Result<MapaGrupos, DecodeError> {
        MapaGrupos::leer(&mut BitReader::new(datos), num_slice_groups_minus1)
    }

    #[test]
    fn un_solo_grupo_no_lee_nada() {
        let datos = bits(|w| w.write_ue(5));
        let mut r = BitReader::new(&datos);
        assert_eq!(MapaGrupos::leer(&mut r, 0), Ok(MapaGrupos::Unico));
        assert_eq!(r.read_ue(), Ok(5), "no debe consumir bits");
    }

    #[test]
    fn lee_los_siete_tipos() {
        let entrelazado = bits(|w| {
            w.write_ue(0);
            w.write_ue(1);
            w.write_ue(0);
        });
        assert_eq!(
            leer(&entrelazado, 1),
            Ok(MapaGrupos::Entrelazado { tramos: vec![2, 1] })
        );
        assert_eq!(
            leer(&bits(|w| w.write_ue(1)), 2),
            Ok(MapaGrupos::Disperso { grupos: 3 })
        );
        let primer_plano = bits(|w| {
            w.write_ue(2);
            for v in [5, 6, 0, 9] {
                w.write_ue(v);
            }
        });
        assert_eq!(
            leer(&primer_plano, 2),
            Ok(MapaGrupos::PrimerPlano {
                rectangulos: vec![(5, 6), (0, 9)]
            })
        );
        for (tipo, forma) in [
            (3, FormaCambiante::Caja),
            (4, FormaCambiante::Barrido),
            (5, FormaCambiante::Cortina),
        ] {
            let cambiante = bits(|w| {
                w.write_ue(tipo);
                w.write_bit(true);
                w.write_ue(2);
            });
            assert_eq!(
                leer(&cambiante, 1),
                Ok(MapaGrupos::Cambiante {
                    forma,
                    sentido: 1,
                    tasa: 3
                })
            );
        }
        // Tipo 6 con 3 grupos: cada id ocupa Ceil(Log2(3)) = 2 bits.
        let explicito = bits(|w| {
            w.write_ue(6);
            w.write_ue(3);
            for id in [2, 0, 1, 2] {
                w.write_bits(id, 2);
            }
        });
        assert_eq!(
            leer(&explicito, 2),
            Ok(MapaGrupos::Explicito {
                ids: vec![2, 0, 1, 2]
            })
        );
    }

    #[test]
    fn rechaza_valores_fuera_de_rango() {
        assert!(matches!(
            leer(&bits(|w| w.write_ue(1)), 8),
            Err(DecodeError::Unsupported(_))
        ));
        assert!(matches!(
            leer(&bits(|w| w.write_ue(7)), 1),
            Err(DecodeError::Unsupported(_))
        ));
        let caja_con_tres = bits(|w| {
            w.write_ue(3);
            w.write_bit(false);
            w.write_ue(0);
        });
        assert!(matches!(
            leer(&caja_con_tres, 2),
            Err(DecodeError::Unsupported(_))
        ));
        let id_excesivo = bits(|w| {
            w.write_ue(6);
            w.write_ue(0);
            w.write_bits(3, 2);
        });
        assert!(matches!(
            leer(&id_excesivo, 2),
            Err(DecodeError::Unsupported(_))
        ));
        let corto = bits(|w| {
            w.write_ue(6);
            w.write_ue(1000);
        });
        assert_eq!(leer(&corto, 1), Err(DecodeError::Truncated));
    }

    #[test]
    fn entrelazado_ecuacion_8_17() {
        let m = MapaGrupos::Entrelazado { tramos: vec![2, 1] };
        assert_eq!(m.mapa_unidades(4, 2, 0), Ok(vec![0, 0, 1, 0, 0, 1, 0, 0]));
        let largo = MapaGrupos::Entrelazado { tramos: vec![9, 1] };
        assert!(largo.mapa_unidades(4, 2, 0).is_err());
    }

    #[test]
    fn disperso_ecuacion_8_18() {
        let dos = MapaGrupos::Disperso { grupos: 2 };
        assert_eq!(dos.mapa_unidades(4, 2, 0), Ok(vec![0, 1, 0, 1, 1, 0, 1, 0]));
        let tres = MapaGrupos::Disperso { grupos: 3 };
        assert_eq!(
            tres.mapa_unidades(3, 3, 0),
            Ok(vec![0, 1, 2, 1, 2, 0, 0, 1, 2])
        );
    }

    #[test]
    fn primer_plano_ecuacion_8_19() {
        let m = MapaGrupos::PrimerPlano {
            rectangulos: vec![(5, 6), (0, 9)],
        };
        #[rustfmt::skip]
        let esperado = vec![
            1, 1, 2, 2,
            1, 0, 0, 2,
            1, 1, 2, 2,
        ];
        assert_eq!(m.mapa_unidades(4, 3, 0), Ok(esperado));
        for malo in [(6, 5), (0, 12), (3, 4)] {
            let m = MapaGrupos::PrimerPlano {
                rectangulos: vec![malo],
            };
            assert!(m.mapa_unidades(4, 3, 0).is_err(), "{malo:?}");
        }
    }

    #[test]
    fn caja_en_los_dos_sentidos_ecuacion_8_20() {
        let horario = MapaGrupos::Cambiante {
            forma: FormaCambiante::Caja,
            sentido: 0,
            tasa: 1,
        };
        // Centro, izquierda, arriba y derecha: (1,1), (0,1), (0,0), (1,0).
        #[rustfmt::skip]
        let cuatro = vec![
            0, 0, 1,
            0, 0, 1,
            1, 1, 1,
        ];
        assert_eq!(horario.mapa_unidades(3, 3, 4), Ok(cuatro));
        assert_eq!(horario.mapa_unidades(3, 3, 9), Ok(vec![0; 9]));
        let antihorario = MapaGrupos::Cambiante {
            forma: FormaCambiante::Caja,
            sentido: 1,
            tasa: 1,
        };
        // Centro, abajo, derecha y arriba: (1,1), (1,2), (2,2), (2,1).
        #[rustfmt::skip]
        let cuatro = vec![
            1, 1, 1,
            1, 0, 0,
            1, 0, 0,
        ];
        assert_eq!(antihorario.mapa_unidades(3, 3, 4), Ok(cuatro));
        assert_eq!(antihorario.mapa_unidades(3, 3, 0), Ok(vec![1; 9]));
    }

    #[test]
    fn barrido_ecuacion_8_21() {
        let normal = MapaGrupos::Cambiante {
            forma: FormaCambiante::Barrido,
            sentido: 0,
            tasa: 3,
        };
        assert_eq!(
            normal.mapa_unidades(4, 2, 1),
            Ok(vec![0, 0, 0, 1, 1, 1, 1, 1])
        );
        let inverso = MapaGrupos::Cambiante {
            forma: FormaCambiante::Barrido,
            sentido: 1,
            tasa: 3,
        };
        assert_eq!(
            inverso.mapa_unidades(4, 2, 1),
            Ok(vec![1, 1, 1, 1, 1, 0, 0, 0])
        );
        // Ciclo 3 con tasa 3 pide 9 unidades: se recorta a las 8 de la imagen (ecuación 7-36).
        assert_eq!(normal.mapa_unidades(4, 2, 3), Ok(vec![0; 8]));
        // Ciclo 4 > Ceil(8 / 3) = 3: fuera de rango (cláusula 7.4.3).
        assert!(normal.mapa_unidades(4, 2, 4).is_err());
    }

    #[test]
    fn cortina_ecuacion_8_22() {
        let normal = MapaGrupos::Cambiante {
            forma: FormaCambiante::Cortina,
            sentido: 0,
            tasa: 3,
        };
        assert_eq!(
            normal.mapa_unidades(4, 2, 1),
            Ok(vec![0, 0, 1, 1, 0, 1, 1, 1])
        );
        let inverso = MapaGrupos::Cambiante {
            forma: FormaCambiante::Cortina,
            sentido: 1,
            tasa: 3,
        };
        assert_eq!(
            inverso.mapa_unidades(4, 2, 1),
            Ok(vec![1, 1, 1, 0, 1, 1, 0, 0])
        );
    }

    #[test]
    fn explicito_ecuacion_8_23() {
        let m = MapaGrupos::Explicito {
            ids: vec![1, 0, 0, 1],
        };
        assert_eq!(m.mapa_unidades(2, 2, 0), Ok(vec![1, 0, 0, 1]));
        assert!(m.mapa_unidades(3, 2, 0).is_err());
    }

    #[test]
    fn tasa_mayor_que_la_imagen_se_rechaza() {
        let m = MapaGrupos::Cambiante {
            forma: FormaCambiante::Barrido,
            sentido: 0,
            tasa: 9,
        };
        assert!(m.mapa_unidades(4, 2, 0).is_err());
    }

    #[test]
    fn bits_del_ciclo_ecuacion_7_37() {
        let con_tasa = |tasa| MapaGrupos::Cambiante {
            forma: FormaCambiante::Caja,
            sentido: 0,
            tasa,
        };
        assert_eq!(con_tasa(1).bits_ciclo(99), Some(7));
        assert_eq!(con_tasa(2).bits_ciclo(99), Some(6));
        assert_eq!(con_tasa(99).bits_ciclo(99), Some(1));
        assert_eq!(con_tasa(1).bits_ciclo(396), Some(9));
        // «÷» es división sin truncar (cláusula 5.1): Ceil(Log2(6 ÷ 4 + 1)) = Ceil(Log2 2,5) = 2; con la
        // división entera truncada saldría Ceil(Log2 2) = 1.
        assert_eq!(con_tasa(4).bits_ciclo(6), Some(2));
        assert_eq!(MapaGrupos::Disperso { grupos: 2 }.bits_ciclo(99), None);
    }

    #[test]
    fn siguiente_macrobloque_ecuacion_8_16() {
        let mapa = [0, 0, 1, 0, 0, 1, 0, 0];
        assert_eq!(siguiente_mb(&mapa, 0), 1);
        assert_eq!(siguiente_mb(&mapa, 1), 3);
        assert_eq!(siguiente_mb(&mapa, 2), 5);
        assert_eq!(siguiente_mb(&mapa, 5), 8);
        assert_eq!(siguiente_mb(&mapa, 7), 8);
        assert_eq!(siguiente_mb(&mapa, 8), 8);
    }

    #[test]
    fn un_cuadro_con_campos_repite_cada_fila_de_unidades_en_dos_filas_de_macrobloques() {
        // cláusula 8.2.2.8, ec. 8-26: MbToSliceGroupMap[i] =
        // mapUnitToSliceGroupMap[(i / (2·PicWidthInMbs))·PicWidthInMbs + i % PicWidthInMbs].
        let unidades = vec![0, 1, 2, 3, 4, 5]; // 3 de ancho × 2 filas de unidades
        assert_eq!(
            mapa_de_macrobloques(unidades.clone(), 3, UnidadMapa::ParVertical),
            vec![0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5]
        );
        // 8-24: con frame_mbs_only_flag 1 o en una imagen de campo, el mapa no cambia.
        assert_eq!(
            mapa_de_macrobloques(unidades.clone(), 3, UnidadMapa::Macrobloque),
            unidades
        );
    }

    #[test]
    fn un_cuadro_mbaff_da_cada_unidad_a_las_dos_direcciones_de_su_par() {
        // cláusula 8.2.2.8, ec. 8-25: MbToSliceGroupMap[i] = mapUnitToSliceGroupMap[i / 2].
        let unidades = vec![0, 1, 2, 3, 4, 5];
        assert_eq!(
            mapa_de_macrobloques(unidades, 3, UnidadMapa::ParMbaff),
            vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
        );
    }
}
