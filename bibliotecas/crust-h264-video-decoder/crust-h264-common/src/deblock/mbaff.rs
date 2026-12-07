//! Filtro de desbloqueo de un cuadro MBAFF (UIT-T H.264 08/2024, cláusula 8.7 con `MbaffFrameFlag` 1).
//!
//! Va escrito como la norma, muestra a muestra: para cada borde de cada macrobloque, en orden de
//! direcciones, se sitúan las ocho muestras `p3..p0 | q0..q3` con las ecuaciones 8-442 a 8-445
//! (`dy = 1 + fieldModeInFrameFilteringFlag`), se busca el macrobloque y el bloque que contiene cada
//! muestra según el modo de su par, y con ellos se derivan `bS` (cláusula 8.7.2.1, con
//! `mixedModeEdgeFlag`), `qPav` y los umbrales (cláusula 8.7.2.2) antes de filtrar (cláusula 8.7.2.3 y cláusula 8.7.2.4).
//! No hay atajos por macrobloque: en un cuadro MBAFF los dos lados de un borde pueden estar en
//! macrobloques de modos distintos y cambiar de fila en fila.

use super::{
    AltoCromaMb, DesplazamientosFiltro, DesplazamientosQpCroma, Profundidades, ALPHA, BETA, TC0,
};
use crate::muestra::Muestra;
use crate::rango::FueraDeRango;

/// Lado de un macrobloque de luma.
const LADO_MB: usize = 16;
/// Lado de un bloque 4×4: la unidad de `bS` (cláusula 8.7.2.1).
const LADO_BLOQUE: usize = 4;
/// Bloques 4×4 por fila de un macrobloque de luma.
const BLOQUES_POR_FILA: usize = LADO_MB / LADO_BLOQUE;
/// Macrobloques de un par.
const MB_POR_PAR: usize = 2;
/// Bordes internos de un macrobloque de luma (xE o yE); con `transform_size_8x8_flag`, solo el 8.
const BORDES_INTERNOS_LUMA: [usize; 3] = [4, 8, 12];
/// El borde interno de luma que queda con la transformada 8×8.
const BORDE_8X8: usize = 8;
/// Bordes internos verticales de croma con `ChromaArrayType` 1 o 2 (cláusula 8.7, paso e.ii.(1)).
const BORDES_VERTICALES_CROMA: [usize; 1] = [4];
/// Bordes internos horizontales de croma en 4:2:0 (paso e.iv.(1)).
const BORDES_HORIZONTALES_420: [usize; 1] = [4];
/// Bordes internos horizontales de croma en 4:2:2 (pasos e.iv.(1) a (3)).
const BORDES_HORIZONTALES_422: [usize; 3] = [4, 8, 12];
/// `bS` mayor (borde de macrobloque con intra).
const BS_INTRA_BORDE: u8 = 4;
/// `bS` de intra en el resto de casos.
const BS_INTRA: u8 = 3;
/// `bS` por coeficientes.
const BS_COEFICIENTES: u8 = 2;
/// `bS` por movimiento o por borde mixto.
const BS_MOVIMIENTO: u8 = 1;
/// Diferencia de vector que da `bS` 1, en cuartos de muestra de cuadro (cláusula 8.7.2.1).
const LIMITE_MV: u32 = 4;
/// El mismo límite en vertical para un macrobloque de campo: 4 cuartos de cuadro son 2 de campo
/// (cláusula 8.7.2.1, NOTE 3).
const LIMITE_MV_CAMPO: u32 = 2;
/// Mayor `indexA` e `indexB` (8-454 y 8-455).
const INDICE_MAXIMO: i32 = 51;
/// Muestras a cada lado de un borde que se leen (`p3..p0`, `q0..q3`).
const MUESTRAS_POR_LADO: usize = 4;
/// Desplazamiento `j` de cada muestra leída respecto del borde: `p3..p0` y `q0..q3`.
const DESPLAZAMIENTOS: [isize; 2 * MUESTRAS_POR_LADO] = [-4, -3, -2, -1, 0, 1, 2, 3];
/// Campos de un cuadro.
const CAMPOS: usize = 2;

/// Qué bordes filtra un macrobloque según `disable_deblocking_filter_idc` de su corte (cláusula 7.4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModoFiltroCorte {
    /// 0: todos los bordes.
    Activo,
    /// 1: ninguno.
    Desactivado,
    /// 2: ninguno de los que dan a otro corte.
    SinBordesEntreCortes,
}

/// Lo que el filtro necesita de un macrobloque de un cuadro MBAFF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MbMbaff {
    /// `mb_field_decoding_flag`.
    pub campo: bool,
    /// Predicción intra, o macrobloque de un corte SP o SI: los dos casos dan el mismo `bS`.
    pub intra: bool,
    /// `transform_size_8x8_flag`.
    pub t8: bool,
    /// QP′ de la rejilla del filtro: QP′Y, o QP′C en las pasadas 4:4:4 de Cb y Cr. Un `I_PCM` trae
    /// el de QPY 0.
    pub qp_prima: u8,
    /// Corte al que pertenece.
    pub corte: u32,
    /// `disable_deblocking_filter_idc` de su corte.
    pub filtro: ModoFiltroCorte,
    /// `FilterOffsetA` y `FilterOffsetB` de su corte.
    pub desplazamientos: DesplazamientosFiltro,
}

/// Movimiento de un bloque 4×4 para `bS`: la imagen de referencia de cada lista, `None` si no la
/// usa, y su vector, con la componente vertical en las unidades de su macrobloque (de campo en uno
/// de campo). La identidad de una imagen distingue un campo de su cuadro.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MovimientoBloque<I> {
    pub refs: [Option<I>; 2],
    pub mv: [(i32, i32); 2],
}

/// Datos de un cuadro MBAFF por dirección de macrobloque (cláusula 6.4.10: `2 · par + mitad`).
pub trait FuenteMbaff {
    /// Identidad de una imagen de referencia.
    type Id: Copy + PartialEq;

    /// El macrobloque `addr`, o `None` si no se decodificó.
    ///
    /// # Errors
    /// `FueraDeRango` si sus datos no están donde deberían.
    fn mb(&self, addr: usize) -> Result<Option<MbMbaff>, FueraDeRango>;

    /// Si el bloque de transformada de luma que contiene el bloque 4×4 `bloque` (en barrido de
    /// trama dentro del macrobloque: `x + 4 · y`) tiene coeficientes distintos de cero; con
    /// `transform_size_8x8_flag`, el bloque 8×8.
    ///
    /// # Errors
    /// `FueraDeRango` si la rejilla no lo cubre.
    fn coeficientes(&self, addr: usize, bloque: usize) -> Result<bool, FueraDeRango>;

    /// El movimiento del bloque 4×4 `bloque` del macrobloque `addr`, que es inter.
    ///
    /// # Errors
    /// `FueraDeRango` si la rejilla o las listas de su corte no lo cubren.
    fn movimiento(
        &self,
        addr: usize,
        bloque: usize,
    ) -> Result<MovimientoBloque<Self::Id>, FueraDeRango>;
}

/// Planos de un cuadro MBAFF y su forma, sin relleno: la luma tiene `16 · mb_w` muestras por fila.
pub struct PlanosMbaff<'a, M: Muestra> {
    pub y: &'a mut [M],
    /// Cb y Cr; vacíos si no hay croma que filtrar (en las pasadas 4:4:4, la croma es otra pasada).
    pub u: &'a mut [M],
    pub v: &'a mut [M],
    /// Ancho en macrobloques.
    pub mb_w: usize,
    /// Alto en macrobloques (par).
    pub mb_h: usize,
    pub alto_croma: AltoCromaMb,
    pub profundidades: Profundidades<M>,
}

/// Componente que se filtra.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Componente {
    /// La luma, o el plano de una pasada 4:4:4 (que se filtra como la luma, cláusula 8.7.2.2, 8-450).
    Luma,
    /// Cb (0) o Cr (1) con `ChromaArrayType` 1 o 2.
    Croma(usize),
}

/// Forma de un plano: macrobloque de `ancho × alto` muestras y `SubWidthC`, `SubHeightC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FormaPlano {
    ancho: usize,
    alto: usize,
    sub: (usize, usize),
}

const FORMA_LUMA: FormaPlano = FormaPlano {
    ancho: LADO_MB,
    alto: LADO_MB,
    sub: (1, 1),
};

/// Macrobloque y posición dentro de él de la muestra `(x, y)` de un plano de forma `forma`, según
/// el modo del par que la contiene (cláusula 6.4.1 al revés): en un par de campo, las filas alternan entre
/// los dos macrobloques; en uno de cuadro, la mitad de arriba es del superior. `None` si la
/// muestra cae en un par no decodificado.
fn mb_de_muestra<F: FuenteMbaff>(
    fuente: &F,
    mb_w: usize,
    forma: FormaPlano,
    (x, y): (usize, usize),
) -> Result<Option<(usize, usize, usize)>, FueraDeRango> {
    let alto_par = MB_POR_PAR * forma.alto;
    let par = (y / alto_par) * mb_w + x / forma.ancho;
    let superior = MB_POR_PAR * par;
    let Some(mb) = fuente.mb(superior)? else {
        return Ok(None);
    };
    let fila = y % alto_par;
    let (mitad, ym) = if mb.campo {
        (fila % MB_POR_PAR, fila / MB_POR_PAR)
    } else {
        (fila / forma.alto, fila % forma.alto)
    };
    Ok(Some((superior + mitad, x % forma.ancho, ym)))
}

/// Si los movimientos de dos bloques dan `bS` 1 sin borde mixto (cláusula 8.7.2.1): distintas imágenes de
/// referencia o número de vectores, o un vector que se aleja 4 cuartos de cuadro o más (`limite_v`
/// en vertical, en las unidades del macrobloque).
fn movimiento_distinto<I: Copy + PartialEq>(
    p: &MovimientoBloque<I>,
    q: &MovimientoBloque<I>,
    limite_v: u32,
) -> bool {
    let lejos = |a: (i32, i32), b: (i32, i32)| {
        a.0.abs_diff(b.0) >= LIMITE_MV || a.1.abs_diff(b.1) >= limite_v
    };
    match (p.refs, q.refs) {
        ([Some(p0), Some(p1)], [Some(q0), Some(q1)]) => {
            let directo = p0 == q0 && p1 == q1;
            let cruzado = p0 == q1 && p1 == q0;
            if !directo && !cruzado {
                return true;
            }
            let rectos = lejos(p.mv[0], q.mv[0]) || lejos(p.mv[1], q.mv[1]);
            let cruzados = lejos(p.mv[0], q.mv[1]) || lejos(p.mv[1], q.mv[0]);
            if p0 != p1 {
                // Dos imágenes distintas: cada vector con el de su misma imagen.
                if directo {
                    rectos
                } else {
                    cruzados
                }
            } else {
                // Las dos de la misma imagen: deben fallar los dos emparejamientos.
                rectos && cruzados
            }
        }
        ([Some(_), Some(_)], _) | (_, [Some(_), Some(_)]) => true,
        (pr, qr) => {
            let uno = |r: [Option<I>; 2], m: [(i32, i32); 2]| match r {
                [Some(i), None] => Some((i, m[0])),
                [None, Some(i)] => Some((i, m[1])),
                _ => None,
            };
            match (uno(pr, p.mv), uno(qr, q.mv)) {
                (Some((ip, mp)), Some((iq, mq))) => ip != iq || lejos(mp, mq),
                (None, None) => false,
                _ => true,
            }
        }
    }
}

/// Umbrales de un conjunto de muestras (cláusula 8.7.2.2 y 8-461/8-462).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Umbrales {
    bs: u8,
    alfa: i32,
    beta: i32,
    tc0: i32,
}

/// [`Umbrales`] de `qPav`, los desplazamientos del corte de `q0` y la escala de la profundidad
/// (`1 << (BitDepth − 8)`).
fn umbrales(bs: u8, qp_av: i32, d: DesplazamientosFiltro, escala: i32) -> Option<Umbrales> {
    let indice_a = usize::try_from((qp_av + d.a()).clamp(0, INDICE_MAXIMO)).ok()?;
    let indice_b = usize::try_from((qp_av + d.b()).clamp(0, INDICE_MAXIMO)).ok()?;
    let tc0 = match bs {
        1..=3 => TC0.get(indice_a)?.get(usize::from(bs) - 1).copied()? * escala,
        _ => 0,
    };
    Some(Umbrales {
        bs,
        alfa: ALPHA.get(indice_a).copied()? * escala,
        beta: BETA.get(indice_b).copied()? * escala,
        tc0,
    })
}

/// cláusula 8.7.2 tras los umbrales: filtra `p` y `q` (índice 0 junto al borde) y devuelve `p0..p2` y
/// `q0..q2`. `estilo_croma` es `chromaStyleFilteringFlag`; `recortar`, Clip1 de la componente.
fn filtrar_muestras(
    p: [i32; MUESTRAS_POR_LADO],
    q: [i32; MUESTRAS_POR_LADO],
    u: Umbrales,
    estilo_croma: bool,
    recortar: impl Fn(i32) -> i32,
) -> Option<([i32; 3], [i32; 3])> {
    let [p0, p1, p2, p3] = p;
    let [q0, q1, q2, q3] = q;
    // 8-460.
    if u.bs == 0
        || (p0 - q0).abs() >= u.alfa
        || (p1 - p0).abs() >= u.beta
        || (q1 - q0).abs() >= u.beta
    {
        return None;
    }
    let (ap, aq) = ((p2 - p0).abs(), (q2 - q0).abs());
    if u.bs < BS_INTRA_BORDE {
        // cláusula 8.7.2.3.
        let tc = if estilo_croma {
            u.tc0 + 1
        } else {
            u.tc0 + i32::from(ap < u.beta) + i32::from(aq < u.beta)
        };
        let delta = (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3;
        let delta = delta.clamp(-tc, tc);
        let mut np = [recortar(p0 + delta), p1, p2];
        let mut nq = [recortar(q0 - delta), q1, q2];
        if !estilo_croma && ap < u.beta {
            np[1] = p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-u.tc0, u.tc0);
        }
        if !estilo_croma && aq < u.beta {
            nq[1] = q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-u.tc0, u.tc0);
        }
        return Some((np, nq));
    }
    // cláusula 8.7.2.4.
    let cerca = (p0 - q0).abs() < (u.alfa >> 2) + 2;
    let np = if !estilo_croma && ap < u.beta && cerca {
        [
            (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3,
            (p2 + p1 + p0 + q0 + 2) >> 2,
            (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3,
        ]
    } else {
        [(2 * p1 + p0 + q1 + 2) >> 2, p1, p2]
    };
    let nq = if !estilo_croma && aq < u.beta && cerca {
        [
            (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3,
            (p0 + q0 + q1 + q2 + 2) >> 2,
            (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3,
        ]
    } else {
        [(2 * q1 + q0 + p1 + 2) >> 2, q1, q2]
    };
    Some((np, nq))
}

/// Lo que comparten todos los bordes de un cuadro.
struct Contexto<'a, F> {
    fuente: &'a F,
    mb_w: usize,
    qp: DesplazamientosQpCroma,
}

/// Un borde que filtrar: `(xE, yE)` de 8.7.1 con `e` como coordenada fija.
#[derive(Clone, Copy, Debug)]
struct Borde {
    vertical: bool,
    /// `fieldModeInFrameFilteringFlag`.
    campo: bool,
    e: usize,
}

impl<F: FuenteMbaff> Contexto<'_, F> {
    /// `bS` del conjunto cuyas muestras `p0` y `q0` de luma están en `p` y `q` (cláusula 8.7.2.1); `None`
    /// si alguna cae en un macrobloque no decodificado.
    fn bs(
        &self,
        p: (usize, usize),
        q: (usize, usize),
        vertical: bool,
    ) -> Result<Option<u8>, FueraDeRango> {
        let f = self.fuente;
        let (Some((ap, xp, yp)), Some((aq, xq, yq))) = (
            mb_de_muestra(f, self.mb_w, FORMA_LUMA, p)?,
            mb_de_muestra(f, self.mb_w, FORMA_LUMA, q)?,
        ) else {
            return Ok(None);
        };
        let (Some(mp), Some(mq)) = (f.mb(ap)?, f.mb(aq)?) else {
            return Ok(None);
        };
        let borde_mb = ap != aq;
        let mixto = ap / MB_POR_PAR != aq / MB_POR_PAR && mp.campo != mq.campo;
        let intra = mp.intra || mq.intra;
        if borde_mb && intra && ((!mp.campo && !mq.campo) || vertical) {
            return Ok(Some(BS_INTRA_BORDE));
        }
        if intra && (!mixto || !vertical) {
            return Ok(Some(BS_INTRA));
        }
        let bloque = |x: usize, y: usize| x / LADO_BLOQUE + BLOQUES_POR_FILA * (y / LADO_BLOQUE);
        let (bp, bq) = (bloque(xp, yp), bloque(xq, yq));
        if f.coeficientes(ap, bp)? || f.coeficientes(aq, bq)? {
            return Ok(Some(BS_COEFICIENTES));
        }
        if mixto {
            return Ok(Some(BS_MOVIMIENTO));
        }
        // Sin borde mixto los dos macrobloques tienen el mismo modo.
        let limite_v = if mq.campo { LIMITE_MV_CAMPO } else { LIMITE_MV };
        let distinto =
            movimiento_distinto(&f.movimiento(ap, bp)?, &f.movimiento(aq, bq)?, limite_v);
        Ok(Some(if distinto { BS_MOVIMIENTO } else { 0 }))
    }

    /// `qPz` del macrobloque `mb` para la componente (cláusula 8.7.2): QPY o QPC.
    fn qp(&self, mb: &MbMbaff, componente: Componente) -> i32 {
        let qp_y = i32::from(mb.qp_prima) - self.qp.qp_bd_luma;
        match componente {
            Componente::Luma => qp_y,
            Componente::Croma(c) => {
                let desplazamiento = if c == 0 { self.qp.cb } else { self.qp.cr };
                crate::predict::qp_croma_de_qpi(
                    (qp_y + desplazamiento).clamp(-self.qp.qp_bd_croma, INDICE_MAXIMO),
                )
            }
        }
    }

    /// Filtra un borde del macrobloque `mb` (8.7.1), cuya esquina en el plano es `origen`
    /// (`xP`, `yP`).
    #[allow(clippy::too_many_arguments)]
    fn filtrar_borde<M: Muestra>(
        &self,
        plano: &mut [M],
        forma: FormaPlano,
        componente: Componente,
        bits: M::Bits,
        mb: &MbMbaff,
        origen: (usize, usize),
        borde: Borde,
    ) -> Result<(), FueraDeRango> {
        const FUERA: FueraDeRango = FueraDeRango("muestra del filtro MBAFF");
        let ancho_plano = self.mb_w * forma.ancho;
        let dy = 1 + usize::from(borde.campo);
        let n = if borde.vertical {
            forma.alto
        } else {
            forma.ancho
        };
        let escala = M::escala(bits);
        let estilo_croma = componente != Componente::Luma;
        for k in 0..n {
            let (xe, ye) = if borde.vertical {
                (borde.e, k)
            } else {
                (k, borde.e)
            };
            // Posición de la muestra j-ésima: q_j con j ≥ 0 y p_(−j−1) con j < 0 (8-442 a 8-445).
            let pos = |j: isize| -> Option<(usize, usize)> {
                if borde.vertical {
                    Some(((origen.0 + xe).checked_add_signed(j)?, origen.1 + dy * ye))
                } else {
                    let filas = isize::try_from(ye).ok()?.checked_add(j)?;
                    let y = origen
                        .1
                        .checked_add_signed(filas.checked_mul(isize::try_from(dy).ok()?)?)?
                        .checked_sub(ye % 2)?;
                    Some((origen.0 + xe, y))
                }
            };
            let (q0, p0) = (pos(0).ok_or(FUERA)?, pos(-1).ok_or(FUERA)?);
            // bS de la muestra de luma del mismo campo (cláusula 8.7.2): en croma, la fila de campo de
            // q0 pasa a la de luma con SubHeightC y vuelve al cuadro con su paridad.
            let (lq, lp) = match componente {
                Componente::Luma => (q0, p0),
                Componente::Croma(_) => {
                    let (sw, sh) = forma.sub;
                    let lq = (sw * q0.0, CAMPOS * sh * (q0.1 / CAMPOS) + q0.1 % CAMPOS);
                    let lp = if borde.vertical {
                        (lq.0.checked_sub(1).ok_or(FUERA)?, lq.1)
                    } else {
                        (lq.0, lq.1.checked_sub(dy).ok_or(FUERA)?)
                    };
                    (lq, lp)
                }
            };
            let Some(bs) = self.bs(lp, lq, borde.vertical)? else {
                continue;
            };
            if bs == 0 {
                continue;
            }
            let Some((ap, _, _)) = mb_de_muestra(self.fuente, self.mb_w, forma, p0)? else {
                continue;
            };
            let Some(mp) = self.fuente.mb(ap)? else {
                continue;
            };
            let qp_av = (self.qp(&mp, componente) + self.qp(mb, componente) + 1) >> 1;
            let u = umbrales(bs, qp_av, mb.desplazamientos, escala).ok_or(FUERA)?;
            let mut idx = [0usize; 2 * MUESTRAS_POR_LADO];
            for (i, &j) in DESPLAZAMIENTOS.iter().enumerate() {
                let (x, y) = pos(j).ok_or(FUERA)?;
                if x >= ancho_plano {
                    return Err(FUERA);
                }
                idx[i] = y * ancho_plano + x;
            }
            let leer = |i: usize| plano.get(idx[i]).map(|m| m.a_i32()).ok_or(FUERA);
            let p = [leer(3)?, leer(2)?, leer(1)?, leer(0)?];
            let q = [leer(4)?, leer(5)?, leer(6)?, leer(7)?];
            let recortar = |v: i32| M::recortar(v, bits).a_i32();
            if let Some((np, nq)) = filtrar_muestras(p, q, u, estilo_croma, recortar) {
                for i in 0..3 {
                    *plano.get_mut(idx[3 - i]).ok_or(FUERA)? = M::recortar(np[i], bits);
                    *plano.get_mut(idx[4 + i]).ok_or(FUERA)? = M::recortar(nq[i], bits);
                }
            }
        }
        Ok(())
    }

    /// Si el macrobloque del par `par_vecino` está disponible para `mb` al filtrar (cláusula 6.4.11.1):
    /// decodificado y, con `disable_deblocking_filter_idc` 2, del mismo corte.
    fn vecino_disponible(&self, mb: &MbMbaff, par_vecino: usize) -> Result<bool, FueraDeRango> {
        Ok(match self.fuente.mb(MB_POR_PAR * par_vecino)? {
            None => false,
            Some(v) => mb.filtro != ModoFiltroCorte::SinBordesEntreCortes || v.corte == mb.corte,
        })
    }
}

/// Aplica el filtro de desbloqueo a un cuadro MBAFF entero (cláusula 8.7), macrobloque a macrobloque en
/// orden de direcciones: la luma (bordes verticales y luego horizontales) y después Cb y Cr.
///
/// # Errors
/// `FueraDeRango` si los planos o la fuente no cubren el cuadro.
pub fn filtrar_cuadro_mbaff<M: Muestra, F: FuenteMbaff>(
    planos: PlanosMbaff<'_, M>,
    fuente: &F,
    qp: DesplazamientosQpCroma,
) -> Result<(), FueraDeRango> {
    let PlanosMbaff {
        y,
        u,
        v,
        mb_w,
        mb_h,
        alto_croma,
        profundidades,
    } = planos;
    let cx = Contexto { fuente, mb_w, qp };
    let croma = FormaPlano {
        ancho: LADO_MB / 2,
        alto: alto_croma.filas(),
        sub: (2, LADO_MB / alto_croma.filas()),
    };
    let bordes_h_croma: &[usize] = match alto_croma {
        AltoCromaMb::Ocho => &BORDES_HORIZONTALES_420,
        AltoCromaMb::Dieciseis => &BORDES_HORIZONTALES_422,
    };
    for addr in 0..mb_w * mb_h {
        let Some(mb) = fuente.mb(addr)? else {
            continue;
        };
        if mb.filtro == ModoFiltroCorte::Desactivado {
            continue;
        }
        let par = addr / MB_POR_PAR;
        let mitad = addr % MB_POR_PAR;
        let (x_par, fila_par) = (par % mb_w, par / mb_w);
        // cláusula 6.4.1 en MBAFF: el MB de campo empieza en la fila de su paridad.
        let xi = x_par * LADO_MB;
        let yi = fila_par * MB_POR_PAR * LADO_MB + if mb.campo { mitad } else { mitad * LADO_MB };
        let izquierdo = x_par != 0 && cx.vecino_disponible(&mb, par - 1)?;
        let superior = if mitad == 1 && !mb.campo {
            // Su vecino de encima es el superior de su par.
            true
        } else {
            fila_par != 0 && cx.vecino_disponible(&mb, par - mb_w)?
        };
        // 8.7 paso 3.c: un MB superior de cuadro bajo un par de campo filtra su borde de arriba
        // dos veces en modo campo, con yE 0 y 1.
        let doble = superior
            && mitad == 0
            && !mb.campo
            && fuente
                .mb(addr + 1 - MB_POR_PAR * mb_w)?
                .is_some_and(|m| m.campo);
        let arriba = [Borde {
            vertical: false,
            campo: mb.campo,
            e: 0,
        }];
        let dobles = [
            Borde {
                vertical: false,
                campo: true,
                e: 0,
            },
            Borde {
                vertical: false,
                campo: true,
                e: 1,
            },
        ];
        let bordes_superiores: &[Borde] = match (superior, doble) {
            (false, _) => &[],
            (true, true) => &dobles,
            (true, false) => &arriba,
        };
        let internos_luma = BORDES_INTERNOS_LUMA
            .into_iter()
            .filter(|&e| !mb.t8 || e == BORDE_8X8);
        // Luma.
        let mut bordes: alloc::vec::Vec<Borde> = alloc::vec::Vec::with_capacity(8);
        if izquierdo {
            bordes.push(Borde {
                vertical: true,
                campo: mb.campo,
                e: 0,
            });
        }
        bordes.extend(internos_luma.clone().map(|e| Borde {
            vertical: true,
            campo: mb.campo,
            e,
        }));
        bordes.extend_from_slice(bordes_superiores);
        bordes.extend(internos_luma.map(|e| Borde {
            vertical: false,
            campo: mb.campo,
            e,
        }));
        for &b in &bordes {
            cx.filtrar_borde(
                &mut *y,
                FORMA_LUMA,
                Componente::Luma,
                profundidades.luma,
                &mb,
                (xi, yi),
                b,
            )?;
        }
        // Croma.
        if u.is_empty() || v.is_empty() {
            continue;
        }
        bordes.clear();
        if izquierdo {
            bordes.push(Borde {
                vertical: true,
                campo: mb.campo,
                e: 0,
            });
        }
        bordes.extend(BORDES_VERTICALES_CROMA.map(|e| Borde {
            vertical: true,
            campo: mb.campo,
            e,
        }));
        bordes.extend_from_slice(bordes_superiores);
        bordes.extend(bordes_h_croma.iter().map(|&e| Borde {
            vertical: false,
            campo: mb.campo,
            e,
        }));
        let origen = (xi / croma.sub.0, yi.div_ceil(croma.sub.1));
        for (c, plano) in [&mut *u, &mut *v].into_iter().enumerate() {
            for &b in &bordes {
                cx.filtrar_borde(
                    plano,
                    croma,
                    Componente::Croma(c),
                    profundidades.croma,
                    &mb,
                    origen,
                    b,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests/mbaff_tests.rs"]
mod tests;
