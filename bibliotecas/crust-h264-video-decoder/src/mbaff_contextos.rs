//! Derivación de contextos CABAC en pares MBAFF (UIT-T H.264 cláusula 9.3.3.1.1).

use crate::mbaff_lectura::SaltoMb;
use crate::pares_mbaff::{GeometriaMbaff, ModoPar, PlanoMb, PosicionPar};

// Tabla 6-2: diferencia luma para los vecinos A y B del MB.
const VECINOS_MB: [(i32, i32); 2] = [(-1, 0), (0, -1)];
// Ecuaciones 9-14, 9-15 y 9-16.
const PESO_REFERENCIA_B: usize = 2;
const FACTOR_MVD_CAMPO: u32 = 2;
// Límites de la suma de magnitudes, cláusula 9.3.3.1.1.7.
const UMBRAL_MVD_BAJO: u32 = 2;
const UMBRAL_MVD_ALTO: u32 = 32;

/// Componente del MVD cuya magnitud se usa en el contexto.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ComponenteMvd {
    /// La magnitud horizontal usa las mismas unidades en ambos modos.
    Horizontal,
    /// La magnitud vertical se expresa en unidades del modo del MB actual.
    Vertical,
}

/// Devuelve `ctxIdxInc` de `mb_field_decoding_flag` (9-8).
/// El callback devuelve el modo definitivo (leído o inferido) de cada par disponible del corte.
pub fn ctx_modo_par(
    geometria: GeometriaMbaff,
    mb: usize,
    modo_del_corte: impl Fn(usize) -> Option<ModoPar>,
) -> usize {
    [PosicionPar::Izquierda, PosicionPar::Arriba]
        .into_iter()
        .filter(|&posicion| {
            geometria
                .superior_vecino(mb, posicion)
                .and_then(&modo_del_corte)
                == Some(ModoPar::Campo)
        })
        .count()
}

/// Devuelve `ctxIdxInc` de `mb_skip_flag` (9-7) o `None` si la dirección es inválida.
/// Cuando falta el modo actual lo infiere para esta consulta. El callback de salto solo devuelve
/// indicadores de MB disponibles, incluido el superior del mismo par si ya se leyó su indicador.
pub fn ctx_salto_mb(
    geometria: GeometriaMbaff,
    mb: usize,
    modo_actual: Option<ModoPar>,
    modo_del_corte: impl Fn(usize) -> Option<ModoPar>,
    salto_disponible: impl Fn(usize) -> Option<SaltoMb>,
) -> Option<usize> {
    geometria.casilla(mb)?;
    let modo = modo_actual.or_else(|| geometria.inferir_modo(mb, &modo_del_corte))?;
    Some(
        VECINOS_MB
            .into_iter()
            .filter(|&xy| {
                geometria
                    .vecino(mb, modo, PlanoMb::Completo, xy, &modo_del_corte)
                    .and_then(|v| salto_disponible(v.direccion()))
                    == Some(SaltoMb::Codificado)
            })
            .count(),
    )
}

/// Deriva `refIdxZeroFlagN` (9-12 y 9-13) para un índice de referencia del vecino.
pub fn ref_idx_cero(actual: ModoPar, vecino: ModoPar, indice: i8) -> bool {
    let limite = i8::from((actual, vecino) == (ModoPar::Cuadro, ModoPar::Campo));
    indice <= limite
}

/// Combina las contribuciones de A y B a `ref_idx_lX` (9-14).
/// El llamador representa con `None` un vecino no disponible, saltado, intra o sin predicción
/// aplicable para la lista consultada.
pub fn ctx_ref_idx(actual: ModoPar, a: Option<(ModoPar, i8)>, b: Option<(ModoPar, i8)>) -> usize {
    let contribucion = |vecino: Option<(ModoPar, i8)>| {
        usize::from(vecino.is_some_and(|(modo, indice)| !ref_idx_cero(actual, modo, indice)))
    };
    contribucion(a) + PESO_REFERENCIA_B * contribucion(b)
}

/// Devuelve la magnitud de un MVD vecino disponible en las unidades del MB actual (9-15 a 9-17).
/// El llamador usa cero para vecinos sin MVD aplicable en la lista consultada.
pub fn abs_mvd_comp(actual: ModoPar, vecino: ModoPar, componente: ComponenteMvd, mvd: i16) -> u32 {
    let magnitud = u32::from(mvd.unsigned_abs());
    match (componente, actual, vecino) {
        (ComponenteMvd::Vertical, ModoPar::Cuadro, ModoPar::Campo) => magnitud * FACTOR_MVD_CAMPO,
        (ComponenteMvd::Vertical, ModoPar::Campo, ModoPar::Cuadro) => magnitud / FACTOR_MVD_CAMPO,
        _ => magnitud,
    }
}

/// Devuelve `ctxIdxInc` de MVD al combinar dos magnitudes vecinas ya escaladas.
pub fn ctx_mvd(magnitud_a: u32, magnitud_b: u32) -> usize {
    let suma = magnitud_a.saturating_add(magnitud_b);
    usize::from(suma > UMBRAL_MVD_BAJO) + usize::from(suma > UMBRAL_MVD_ALTO)
}

#[cfg(test)]
#[path = "mbaff_contextos_pruebas.rs"]
mod pruebas;
