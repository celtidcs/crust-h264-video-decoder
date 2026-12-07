//! 4:4:4 con los planos de color separados (`separate_colour_plane_flag` = 1).
//!
//! Cada corte lleva un `colour_plane_id` (0 = Y, 1 = Cb, 2 = Cr) y cada plano se decodifica como una
//! imagen monocroma independiente, con el proceso de la luma y sin dependencias entre planos: sus
//! propios modos, vectores, referencias (el mismo plano de la imagen de referencia), parámetros de
//! corte y filtro de desbloqueo (UIT-T H.264 08/2024, cláusula 7.4.2.1.1 nota 4, cláusula 7.4.3 nota 2 y cláusula 8.7).
//! Por eso cada plano tiene aquí su propio [`Decoder`]: el principal decodifica el plano 0 y dos
//! decodificadores más, los de Cb y Cr. Las imágenes de los tres salen en el mismo orden (comparten
//! `frame_num`, POC y marcado de referencias, cláusula 7.4.1.2.4) y se juntan en un fotograma 4:4:4.

use alloc::boxed::Box;
use alloc::collections::VecDeque;

use crate::error::DecodeError;
use crate::fotograma::{ChromaFormat, DecodedFrame, Frame};
use crate::Decoder;
use crust_h264_common::BitReader;

/// Número de planos de color (`colour_plane_id` 0, 1 y 2, cláusula 7.4.3).
pub(crate) const NUM_PLANOS_COLOR: usize = 3;
/// Bits de `colour_plane_id` en la cabecera de corte (`u(2)`, cláusula 7.3.3).
pub(crate) const BITS_COLOUR_PLANE_ID: u32 = 2;
/// `ChromaArrayType` de la croma 4:4:4 codificada como la luma (cláusula 7.4.2.1.1).
pub(crate) const CHROMA_ARRAY_TYPE_444: u8 = 3;

/// Una imagen de un plano ya terminada, con los datos de orden que [`Decoder::decode_stream`] lee
/// del decodificador cuando sale.
pub(crate) struct ImagenPlano {
    fotograma: DecodedFrame,
    poc: i32,
    mmco5: bool,
    frame_num: u32,
}

/// Los decodificadores de Cb y Cr y las imágenes de cada plano que esperan a las de los otros dos.
pub(crate) struct PlanosSeparados {
    /// Decodificadores de los planos 1 (Cb) y 2 (Cr).
    croma: [Decoder; NUM_PLANOS_COLOR - 1],
    /// Imágenes terminadas de cada plano, en orden de decodificación.
    colas: [VecDeque<ImagenPlano>; NUM_PLANOS_COLOR],
}

impl PlanosSeparados {
    /// Crea los decodificadores de Cb y Cr con los conjuntos de parámetros que ya conoce `principal`.
    pub(crate) fn nuevos(principal: &Decoder) -> Box<Self> {
        let crear = |plano: u8| {
            let mut d = if principal.muestras_16 {
                Decoder::con_muestras_de_16_bits()
            } else {
                Decoder::new()
            };
            d.sps.clone_from(&principal.sps);
            d.pps.clone_from(&principal.pps);
            d.plano_color = plano;
            d
        };
        Box::new(Self {
            croma: [crear(1), crear(2)],
            colas: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
        })
    }

    /// El decodificador del plano `plano` (1 o 2).
    pub(crate) fn decodificador(&mut self, plano: u8) -> &mut Decoder {
        &mut self.croma[usize::from(plano) - 1]
    }

    /// Todos los decodificadores de croma, para darles los SPS y PPS nuevos.
    pub(crate) fn decodificadores(&mut self) -> &mut [Decoder] {
        &mut self.croma
    }

    /// Guarda la imagen que acaba de terminar `plano`, decodificada por `dec`.
    pub(crate) fn guardar(&mut self, plano: u8, fotograma: DecodedFrame, dec: &Decoder) {
        self.guardar_con(
            plano,
            fotograma,
            dec.last_poc,
            dec.last_has_mmco5,
            dec.last_frame_num,
        );
    }

    /// Guarda la imagen que acaba de terminar `plano` con sus datos de orden.
    pub(crate) fn guardar_con(
        &mut self,
        plano: u8,
        fotograma: DecodedFrame,
        poc: i32,
        mmco5: bool,
        frame_num: u32,
    ) {
        self.colas[usize::from(plano)].push_back(ImagenPlano {
            fotograma,
            poc,
            mmco5,
            frame_num,
        });
    }

    /// Si los tres planos tienen una imagen terminada, las junta en un fotograma 4:4:4. Devuelve
    /// también los datos de orden del plano 0.
    pub(crate) fn sacar(&mut self) -> Result<Option<(DecodedFrame, i32, bool, u32)>, DecodeError> {
        if self.colas.iter().any(VecDeque::is_empty) {
            return Ok(None);
        }
        let [y, u, v] = &mut self.colas;
        let (Some(y), Some(u), Some(v)) = (y.pop_front(), u.pop_front(), v.pop_front()) else {
            return Ok(None);
        };
        let fotograma = juntar(y.fotograma, u.fotograma, v.fotograma)?;
        Ok(Some((fotograma, y.poc, y.mmco5, y.frame_num)))
    }

    /// No queda ninguna imagen de un plano esperando a las de los otros ni ninguna a medias.
    pub(crate) fn vacios(&self) -> bool {
        self.colas.iter().all(VecDeque::is_empty) && self.croma.iter().all(|d| !d.imagen_a_medias())
    }
}

/// A qué decodificadores va un corte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reparto {
    /// Al principal: 4:0:0, 4:2:0 o 4:2:2.
    Principal,
    /// Al de su plano, `colour_plane_id` (4:4:4 con los planos separados).
    Plano(u8),
    /// A los tres, que reconstruyen cada uno un plano (`ChromaArrayType` 3, ver [`crate::modo444`]).
    TresPlanos,
}

/// Reparto de un corte: lee el principio de su cabecera (cláusula 7.3.3) hasta `colour_plane_id` si su SPS
/// separa los planos de color.
///
/// # Errors
/// Los de la lectura, [`DecodeError::MissingParameterSet`] si el PPS o el SPS no existen y
/// `Unsupported("invalid colour_plane_id")` con el valor 3, que la norma no permite.
pub(crate) fn reparto_del_corte(dec: &Decoder, rbsp: &[u8]) -> Result<Reparto, DecodeError> {
    let mut r = BitReader::new(rbsp);
    let _first_mb_in_slice = r.read_ue()?;
    let _slice_type = r.read_ue()?;
    let pps = dec
        .pps
        .get(&r.read_ue()?)
        .ok_or(DecodeError::MissingParameterSet)?;
    let sps = dec
        .sps
        .get(&pps.seq_parameter_set_id)
        .ok_or(DecodeError::MissingParameterSet)?;
    if !sps.separate_colour_plane {
        return Ok(if sps.chroma_array_type() == CHROMA_ARRAY_TYPE_444 {
            Reparto::TresPlanos
        } else {
            Reparto::Principal
        });
    }
    let plano = r.read_bits(BITS_COLOUR_PLANE_ID)?;
    if plano as usize >= NUM_PLANOS_COLOR {
        return Err(DecodeError::Unsupported("invalid colour_plane_id"));
    }
    #[allow(clippy::cast_possible_truncation)]
    Ok(Reparto::Plano(plano as u8))
}

/// Junta las imágenes monocromas de los tres planos en un fotograma 4:4:4.
fn juntar(y: DecodedFrame, u: DecodedFrame, v: DecodedFrame) -> Result<DecodedFrame, DecodeError> {
    match (y, u, v) {
        (DecodedFrame::Bits8(y), DecodedFrame::Bits8(u), DecodedFrame::Bits8(v)) => {
            juntar_planos(y, u, v).map(DecodedFrame::Bits8)
        }
        (DecodedFrame::Bits16(y), DecodedFrame::Bits16(u), DecodedFrame::Bits16(v)) => {
            juntar_planos(y, u, v).map(DecodedFrame::Bits16)
        }
        _ => Err(DecodeError::Unsupported(
            "colour planes with different sample types",
        )),
    }
}

/// Los tres planos deben medir lo mismo, porque comparten SPS y recorte, y Cb y Cr tener la misma
/// profundidad. La de la croma es la de Cb: `BitDepthC` con `ChromaArrayType` 3 y `BitDepthY` con
/// los planos separados (nota 5 de cláusula 7.4.2.1.1), que es la que trae su decodificador.
fn juntar_planos<M>(y: Frame<M>, u: Frame<M>, v: Frame<M>) -> Result<Frame<M>, DecodeError> {
    let medida = |f: &Frame<M>| (f.width, f.height);
    if medida(&u) != medida(&y) || medida(&v) != medida(&y) {
        return Err(DecodeError::Unsupported(
            "colour planes with different sizes",
        ));
    }
    if u.bit_depth_luma != v.bit_depth_luma {
        return Err(DecodeError::Unsupported(
            "chroma planes with different bit depths",
        ));
    }
    Ok(Frame {
        width: y.width,
        height: y.height,
        chroma_format: ChromaFormat::Yuv444,
        bit_depth_luma: y.bit_depth_luma,
        bit_depth_chroma: u.bit_depth_luma,
        y: y.y,
        u: u.y,
        v: v.y,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn plano(valor: u8) -> Frame<u8> {
        Frame {
            width: 2,
            height: 1,
            chroma_format: ChromaFormat::Monochrome,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            y: vec![valor; 2],
            u: vec![],
            v: vec![],
        }
    }

    #[test]
    fn juntar_pone_cada_plano_en_su_sitio() {
        let f = juntar_planos(plano(1), plano(2), plano(3)).expect("misma medida");
        assert_eq!((f.y, f.u, f.v), (vec![1, 1], vec![2, 2], vec![3, 3]));
        assert_eq!(f.chroma_format, ChromaFormat::Yuv444);
    }

    #[test]
    fn juntar_rechaza_planos_de_otra_medida() {
        let mut u = plano(2);
        u.width = 1;
        u.y = vec![2];
        assert!(juntar_planos(plano(1), u, plano(3)).is_err());
    }
}
