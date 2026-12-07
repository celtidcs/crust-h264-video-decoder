//! Decisiones de lectura de un par MBAFF (UIT-T H.264 cláusulas 7.3.4, 7.4.4 y 7.4.5).

use crate::pares_mbaff::{MitadPar, ModoPar, MB_POR_PAR};
use crate::MbError;

/// Convierte `first_mb_in_slice` en dirección de MB para `MbaffFrameFlag = 1` (cláusula 7.3.4).
/// Devuelve `Truncated` si desborda o si la dirección queda fuera de `total_mb`.
pub fn primera_direccion(primer_par: usize, total_mb: usize) -> Result<usize, MbError> {
    primer_par
        .checked_mul(MB_POR_PAR)
        .filter(|&direccion| direccion < total_mb)
        .ok_or(MbError::Truncated)
}

/// Indica si corresponde leer `end_of_slice_flag` después de este MB en CABAC MBAFF.
pub fn lee_fin_de_corte_cabac(mitad: MitadPar) -> bool {
    mitad == MitadPar::Inferior
}

/// Indica si el MB codificado alcanzado tras seguir `NextMbAddress` lleva la bandera CAVLC.
/// Una racha positiva conserva `prevMbSkipped`, aunque haya atravesado varios pares.
pub fn lee_modo_cavlc(mitad: MitadPar, mb_skip_run: u32) -> bool {
    mitad == MitadPar::Superior || mb_skip_run != 0
}

/// Indica si el MB tiene sintaxis propia de macrobloque.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SaltoMb {
    /// Se lee la capa de macrobloque.
    Codificado,
    /// El salto procede de `mb_skip_flag` o de un `mb_skip_run` de CAVLC.
    Saltado,
}

/// Próxima lectura después de determinar el salto del MB superior.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LecturaPar {
    /// El MB superior tiene la bandera de modo del par.
    ModoSuperior,
    /// Se necesita el resultado del inferior para fijar el modo antes de reconstruir el superior.
    AnticiparInferior,
}

/// Decide si leer la bandera superior o examinar primero el indicador del inferior.
pub fn lectura_tras_superior(superior: SaltoMb) -> LecturaPar {
    match superior {
        SaltoMb::Codificado => LecturaPar::ModoSuperior,
        SaltoMb::Saltado => LecturaPar::AnticiparInferior,
    }
}

/// Devuelve qué MB lleva la bandera cuando se conocen los dos saltos.
/// Un par completamente saltado devuelve `None` y toma su modo inferido.
pub fn lado_de_bandera(superior: SaltoMb, inferior: SaltoMb) -> Option<MitadPar> {
    match (superior, inferior) {
        (SaltoMb::Codificado, _) => Some(MitadPar::Superior),
        (SaltoMb::Saltado, SaltoMb::Codificado) => Some(MitadPar::Inferior),
        (SaltoMb::Saltado, SaltoMb::Saltado) => None,
    }
}

/// Sintaxis anticipada del inferior cuando el superior es saltado.
pub enum InferiorAnticipado {
    /// El inferior también es saltado y el par infiere su modo.
    Saltado,
    /// El inferior trae la bandera que fija el modo de todo el par.
    Codificado(ModoPar),
}

impl InferiorAnticipado {
    /// Fija el modo para reconstruir el superior y conserva el indicador ya leído del inferior.
    pub fn resolver(self, inferido: ModoPar) -> ParAnticipado {
        let (modo, salto_inferior) = match self {
            Self::Saltado => (inferido, SaltoMb::Saltado),
            Self::Codificado(modo) => (modo, SaltoMb::Codificado),
        };
        ParAnticipado {
            modo,
            salto_inferior,
        }
    }
}

/// Modo definitivo y salto del inferior, disponibles antes de reconstruir el superior saltado.
pub struct ParAnticipado {
    modo: ModoPar,
    salto_inferior: SaltoMb,
}

impl ParAnticipado {
    /// Devuelve el modo definitivo para reconstruir ambas mitades.
    pub fn modo(&self) -> ModoPar {
        self.modo
    }

    /// Consume la lectura anticipada al llegar al inferior y entrega el salto ya leído.
    pub fn tomar_salto_inferior(self) -> SaltoMb {
        self.salto_inferior
    }
}

/// Devuelve `QP′Y` anterior para la ecuación 7-39, en la representación de `FrameDecoder`.
/// `anterior` recoge el QP de la secuencia del corte tras el MB anterior, incluso si fue saltado.
/// `None` representa el primer MB del corte. Un inferior sin superior previo devuelve error.
pub fn qp_previo(mitad: MitadPar, qp_corte: u8, anterior: Option<u8>) -> Result<u8, MbError> {
    match (mitad, anterior) {
        (_, Some(qp)) => Ok(qp),
        (MitadPar::Superior, None) => Ok(qp_corte),
        (MitadPar::Inferior, None) => Err(MbError::Inconsistent("QP previo del par MBAFF")),
    }
}

#[cfg(test)]
#[path = "mbaff_lectura_pruebas.rs"]
mod pruebas;
