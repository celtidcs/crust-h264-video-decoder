//! Partición de datos (UIT-T H.264 08/2024, cláusulas 7.3.2.9, 7.4.2.9 y cláusula 8.2.3).
//!
//! Con la partición, los datos de un corte van en tres NAL: la A (tipo 2) lleva la cabecera, un
//! `slice_id` y los elementos de categoría 2; la B (tipo 3), el residuo de los macrobloques I y SI
//! (categoría 3, `I_PCM` incluido), y la C (tipo 4), el de los P y B (categoría 4). B y C solo
//! existen si A tiene elementos de su categoría, y llevan el `slice_id` de su A.
//!
//! El decodificador procesa el corte como si no estuviera partido: lee cada elemento de la
//! partición que le toca. Para eso:
//! - [`ColaDp`] retiene los VCL de la imagen desde la primera A hasta que acaba, porque B y C
//!   llegan después de su A y, con cortes fuera de orden, otros cortes pueden ir entre ellas. La
//!   imagen acaba con el primer VCL de otra imagen (cláusula 7.4.1.2.4: otra [`ClaveImagen`]), con una
//!   NAL que empieza otra unidad de acceso ([`cierra_la_cola`]), con un SPS o un PPS que cambia el
//!   que usa la imagen ([`cambia_lo_retenido`]) o con el fin del flujo. El relleno, las NAL sin
//!   especificar y los SPS y PPS que no cambian nada pueden ir entre sus VCL y no la cierran;
//! - [`ParticionesDp`] acompaña a la A mientras se decodifica: al leer el primer residuo de una
//!   categoría, busca su B o C por `slice_id` y cambia de lector ([`FrameDecoder::con_categoria`]).
//!
//! La búsqueda es perezosa a propósito: si dos imágenes repiten `slice_id`, una A que no lee
//! residuo de una categoría no puede quedarse con la partición de la imagen siguiente.
//!
//! Una A que pide residuo de una partición ausente no es conforme (cláusula 7.4.2.9.2 y cláusula 7.4.2.9.3): la
//! lectura se queda sin datos y el corte se rechaza, sin ocultación. Las B y C que no reclama
//! ninguna A (las de una imagen redundante, que se descarta con su A) se tiran al vaciar la cola.

use alloc::vec::Vec;

use crate::cabecera_corte::ClaveImagen;
use crate::error::MbError;
use crate::mb16::FrameDecoder;
use crate::muestra_dec::MuestraDec;
use crate::DecodeError;
use crust_h264_common::BitReader;

/// `nal_unit_type` de la partición A (tabla 7-1).
pub(crate) const NAL_PARTICION_A: u8 = 2;
/// `nal_unit_type` de la partición B (tabla 7-1).
pub(crate) const NAL_PARTICION_B: u8 = 3;
/// `nal_unit_type` de la partición C (tabla 7-1).
pub(crate) const NAL_PARTICION_C: u8 = 4;
/// `nal_unit_type` de un SEI (tabla 7-1).
const NAL_SEI: u8 = 6;
/// `nal_unit_type` de un delimitador de unidad de acceso (tabla 7-1).
const NAL_AUD: u8 = 9;
/// `nal_unit_type` del fin de secuencia (tabla 7-1).
const NAL_FIN_DE_SECUENCIA: u8 = 10;
/// `nal_unit_type` del fin de flujo (tabla 7-1).
const NAL_FIN_DE_FLUJO: u8 = 11;
/// Primer y último `nal_unit_type` del intervalo 14 a 18 que, tras el último VCL de una imagen
/// primaria, empieza otra unidad de acceso (cláusula 7.4.1.2.3).
const NAL_INICIO_DE_UNIDAD: core::ops::RangeInclusive<u8> = 14..=18;

/// Una NAL que no es corte ni partición cierra la imagen que retiene la cola.
///
/// La cierran las que, tras el último VCL de la imagen primaria, empiezan otra unidad de acceso
/// y no pueden ir entre sus VCL (cláusula 7.4.1.2.3): el delimitador
/// (9), el SEI (6) y los tipos 14 a 18; y el fin de secuencia (10) y de flujo (11), que siguen a
/// la imagen primaria (5636-5639). No la cierran el relleno (12) ni los tipos sin especificar (0
/// y 24 a 31), que pueden ir tras el primer VCL (5641-5642, 5789-5793), ni los demás tipos, que
/// este decodificador no usa. El SPS (7) y el PPS (8) pueden ir antes del último VCL (NOTE 2,
/// 5644-5646): los decide [`cambia_lo_retenido`].
pub(crate) fn cierra_la_cola(nal_unit_type: u8) -> bool {
    matches!(
        nal_unit_type,
        NAL_SEI | NAL_AUD | NAL_FIN_DE_SECUENCIA | NAL_FIN_DE_FLUJO
    ) || NAL_INICIO_DE_UNIDAD.contains(&nal_unit_type)
}

/// Un SPS o un PPS con identificador `id` y contenido `nuevo` cierra la imagen retenida: si
/// sustituye por otro distinto (`vigente`) el que usa la imagen (`id_en_uso`). Uno con otro
/// identificador o con el mismo contenido puede ir dentro de la imagen y no cambia sus cortes.
/// Uno que cambia el activo solo puede ir entre dos imágenes (cláusula 7.4.1.2.1 y
/// 5508-5512): la retenida se decodifica antes, con los parámetros que tenía. Si no se sabe cuál
/// usa (`id_en_uso` es `None`: su cabecera no se pudo leer), se cierra por prudencia.
pub(crate) fn cambia_lo_retenido<T: PartialEq>(
    id_en_uso: Option<u32>,
    id: u32,
    vigente: Option<&T>,
    nuevo: &T,
) -> bool {
    match id_en_uso {
        None => true,
        Some(en_uso) => en_uso == id && vigente != Some(nuevo),
    }
}

/// Categoría de un residuo en la partición de datos (columna C de las tablas de cláusula 7.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Categoria {
    /// 3: residuo e `I_PCM` de los macrobloques I y SI; va en la partición B.
    Intra,
    /// 4: residuo de los macrobloques P y B; va en la partición C.
    Inter,
}

/// Un VCL retenido en la cola, en su orden de llegada.
pub(crate) enum VclEnCola {
    /// Un corte sin partir (tipo 1 o 5).
    Corte {
        /// RBSP del corte.
        rbsp: Vec<u8>,
        /// `nal_unit_type` 5.
        idr: bool,
        /// `nal_ref_idc`.
        ref_idc: u8,
    },
    /// Una partición A.
    ParticionA {
        /// RBSP de la partición.
        rbsp: Vec<u8>,
        /// `nal_ref_idc`.
        ref_idc: u8,
    },
}

/// Una partición B o C aún sin reclamar.
pub(crate) struct ParticionBc {
    /// Categoría de su residuo.
    categoria: Categoria,
    /// Su RBSP, desde `slice_id`.
    rbsp: Vec<u8>,
}

/// VCL retenidos desde la primera partición A de la unidad de acceso.
#[derive(Default)]
pub(crate) struct ColaDp {
    /// Cortes y particiones A, en orden de llegada.
    pub(crate) vcl: Vec<VclEnCola>,
    /// Particiones B y C sin reclamar, en orden de llegada.
    pub(crate) bc: Vec<ParticionBc>,
    /// El corte que se está decodificando es una partición A.
    pub(crate) a_en_curso: bool,
    /// Clave de la imagen retenida (cláusula 7.4.1.2.4): un VCL con otra empieza otra imagen. `None` si
    /// la cabecera de su primer VCL no se pudo leer.
    pub(crate) clave: Option<ClaveImagen>,
}

impl ColaDp {
    /// Hay VCL retenidos: los cortes siguientes de la unidad esperan su turno.
    pub(crate) fn activa(&self) -> bool {
        !self.vcl.is_empty()
    }

    /// Guarda una partición B (`nal_unit_type` 3) o C (4).
    pub(crate) fn guardar_bc(&mut self, nal_unit_type: u8, rbsp: Vec<u8>) {
        let categoria = if nal_unit_type == NAL_PARTICION_B {
            Categoria::Intra
        } else {
            Categoria::Inter
        };
        self.bc.push(ParticionBc { categoria, rbsp });
    }
}

/// Lector de una partición B o C: sus datos y el bit por el que va.
#[derive(Default)]
struct LectorDp {
    datos: Vec<u8>,
    bit: usize,
}

/// Particiones de la A que se decodifica: su `slice_id`, su `colour_plane_id` si el SPS lleva
/// planos de color separados, las B y C sin reclamar y, una vez encontradas, sus lectores.
pub(crate) struct ParticionesDp {
    /// `slice_id` de la A.
    slice_id: u32,
    /// `colour_plane_id` (0..=2) cuando `separate_colour_plane_flag` es 1; `None` en caso contrario.
    plano_color: Option<u8>,
    /// `redundant_pic_cnt_present_flag` del PPS: las cabeceras de B y C lo llevan.
    con_redundant_pic_cnt: bool,
    /// B y C sin reclamar. Al acabar el corte vuelven a la cola sin las reclamadas.
    pendientes: Vec<ParticionBc>,
    /// Lector de la B, si ya se buscó (vacío si no estaba).
    b: Option<LectorDp>,
    /// Lector de la C, si ya se buscó (vacío si no estaba).
    c: Option<LectorDp>,
}

impl ParticionesDp {
    /// Las particiones de la A con `slice_id`, con las B y C que aún no reclamó nadie.
    pub(crate) fn nuevas(
        slice_id: u32,
        plano_color: Option<u8>,
        con_redundant_pic_cnt: bool,
        pendientes: Vec<ParticionBc>,
    ) -> Self {
        Self {
            slice_id,
            plano_color,
            con_redundant_pic_cnt,
            pendientes,
            b: None,
            c: None,
        }
    }

    /// Devuelve las B y C que este corte no reclamó.
    pub(crate) fn sin_reclamar(self) -> Vec<ParticionBc> {
        self.pendientes
    }

    /// Busca la primera B o C de `categoria` con este `slice_id`, este `colour_plane_id` (si hay
    /// planos separados) y `redundant_pic_cnt` 0, la saca de las pendientes y devuelve su lector,
    /// colocado tras su cabecera. Sin ella, un lector vacío: cualquier lectura falla.
    fn buscar(&mut self, categoria: Categoria) -> Result<LectorDp, MbError> {
        let planos_separados = self.plano_color.is_some();
        for (i, p) in self.pendientes.iter().enumerate() {
            if p.categoria != categoria {
                continue;
            }
            let (id, plano, redundante, bit) =
                cabecera_bc(&p.rbsp, planos_separados, self.con_redundant_pic_cnt)?;
            if id == self.slice_id && plano == self.plano_color && redundante == 0 {
                let p = self.pendientes.remove(i);
                return Ok(LectorDp { datos: p.rbsp, bit });
            }
        }
        Ok(LectorDp::default())
    }
}

/// Cabecera de una partición B o C (cláusula 7.3.2.9.2 y cláusula 7.3.2.9.3): `slice_id`,
/// `colour_plane_id` (`u(2)`) si `separate_colour_plane_flag` es 1 y `redundant_pic_cnt` si el PPS
/// lo lleva. Devuelve `(slice_id, colour_plane_id, redundant_pic_cnt, bit del primer elemento)`.
///
/// # Errors
/// `MbError::Truncated` si la cabecera no cabe, o `MbError::Unsupported` si `colour_plane_id >= 3`.
fn cabecera_bc(
    rbsp: &[u8],
    planos_separados: bool,
    con_redundant_pic_cnt: bool,
) -> Result<(u32, Option<u8>, u32, usize), MbError> {
    let mut r = BitReader::new(rbsp);
    let id = r.read_ue()?;
    let plano = if planos_separados {
        let p = r.read_bits(2)? as u8;
        if p >= 3 {
            return Err(MbError::Unsupported("colour_plane_id fuera de rango"));
        }
        Some(p)
    } else {
        None
    };
    let redundante = if con_redundant_pic_cnt {
        r.read_ue()?
    } else {
        0
    };
    Ok((id, plano, redundante, r.bit_pos()))
}

/// Comprueba que la partición de datos se puede decodificar: solo CAVLC. Ningún perfil del anexo A
/// permite CABAC con NAL 2 a 4, y la cláusula 9.3.1 no especifica cómo se inicia o reinicia el
/// motor aritmético en B y C. Con CAVLC sí se aceptan planos de color separados (cláusulas
/// 7.3.2.9.2 y 7.3.2.9.3).
///
/// # Errors
/// `DecodeError::Unsupported` con CABAC.
pub(crate) fn comprobar_particion(cabac: bool) -> Result<(), DecodeError> {
    if cabac {
        return Err(DecodeError::Unsupported("data partitioning with CABAC"));
    }
    Ok(())
}

impl<M: MuestraDec, const MBAFF: bool> FrameDecoder<M, MBAFF> {
    /// Ejecuta `leer` con el lector de la partición de `categoria` si el corte está partido; si
    /// no, con `r`. `hay_residuo` dice si el macrobloque trae elementos de esa categoría: sin
    /// ellos no se reclama la partición y `leer` recibe un lector vacío, que no debe tocar.
    ///
    /// Con `constrained_intra_pred_flag`, mientras se lee el residuo de un macrobloque intra en
    /// un corte partido, los vecinos inter no cuentan para `nC` (cláusula 9.2.1, paso 5 de la norma,
    /// UIT-T H.264): así la partición B se decodifica sin la C.
    ///
    /// # Errors
    /// Los de `leer` y los de la cabecera de la partición.
    pub(crate) fn con_categoria<R>(
        &mut self,
        r: &mut BitReader,
        categoria: Categoria,
        hay_residuo: bool,
        leer: impl FnOnce(&mut Self, &mut BitReader) -> Result<R, MbError>,
    ) -> Result<R, MbError> {
        let Some(dp) = self.dp.as_mut() else {
            return leer(self, r);
        };
        let lector = if hay_residuo {
            let ranura = match categoria {
                Categoria::Intra => &mut dp.b,
                Categoria::Inter => &mut dp.c,
            };
            match ranura.take() {
                Some(l) => l,
                None => dp.buscar(categoria)?,
            }
        } else {
            LectorDp::default()
        };
        let mut rb = BitReader::new(&lector.datos);
        rb.skip_bits(u32::try_from(lector.bit).map_err(|_| MbError::Truncated)?)?;
        self.nc_sin_inter = categoria == Categoria::Intra && self.constrained_intra;
        let resultado = leer(self, &mut rb);
        self.nc_sin_inter = false;
        let bit = rb.bit_pos();
        if hay_residuo {
            if let Some(dp) = self.dp.as_mut() {
                let ranura = match categoria {
                    Categoria::Intra => &mut dp.b,
                    Categoria::Inter => &mut dp.c,
                };
                *ranura = Some(LectorDp {
                    datos: lector.datos,
                    bit,
                });
            }
        }
        resultado
    }

    /// Si el bloque 4×4 de luma `idx` de un vecino no cuenta para `nC` por la regla de la
    /// partición de datos (ver [`Self::con_categoria`]): el vecino es inter.
    #[inline]
    pub(crate) fn nc_vecino_excluido(&self, idx: usize) -> bool {
        self.nc_sin_inter && self.inter_y.get(idx).copied().unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crust_h264_common::bit_writer::BitWriter;

    fn particion(id: u32, redundante: Option<u32>, cola: &[bool]) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.write_ue(id);
        if let Some(n) = redundante {
            w.write_ue(n);
        }
        for &b in cola {
            w.write_bit(b);
        }
        w.rbsp_trailing_bits();
        w.into_bytes()
    }

    #[test]
    fn la_cabecera_de_b_y_c_da_su_slice_id_y_donde_empiezan_los_datos() {
        assert_eq!(
            cabecera_bc(&particion(5, None, &[]), false, false),
            Ok((5, None, 0, 5))
        );
        assert_eq!(
            cabecera_bc(&particion(0, Some(2), &[]), false, true),
            Ok((0, None, 2, 4))
        );
    }

    #[test]
    fn se_reclama_la_primera_particion_de_su_categoria_y_slice_id() {
        let pendientes = alloc::vec![
            ParticionBc {
                categoria: Categoria::Inter,
                rbsp: particion(1, None, &[true])
            },
            ParticionBc {
                categoria: Categoria::Intra,
                rbsp: particion(2, None, &[])
            },
            ParticionBc {
                categoria: Categoria::Intra,
                rbsp: particion(1, None, &[false])
            },
            ParticionBc {
                categoria: Categoria::Intra,
                rbsp: particion(1, None, &[true])
            },
        ];
        let mut dp = ParticionesDp::nuevas(1, None, false, pendientes);
        let l = dp.buscar(Categoria::Intra).expect("cabecera");
        let mut r = BitReader::new(&l.datos);
        r.skip_bits(u32::try_from(l.bit).expect("bit"))
            .expect("salto");
        assert_eq!(r.read_bit(), Ok(false), "la primera B con slice_id 1");
        let resto = dp.sin_reclamar();
        assert_eq!(resto.len(), 3);
    }

    #[test]
    fn sin_su_particion_el_lector_esta_vacio() {
        let pendientes = alloc::vec![ParticionBc {
            categoria: Categoria::Intra,
            rbsp: particion(3, Some(1), &[]),
        }];
        // La única B es de una imagen redundante: no sirve a la primaria.
        let mut dp = ParticionesDp::nuevas(3, None, true, pendientes);
        let l = dp.buscar(Categoria::Intra).expect("cabecera");
        assert!(l.datos.is_empty());
        assert!(BitReader::new(&l.datos).read_bit().is_err());
    }

    #[test]
    fn solo_las_nal_que_empiezan_otra_unidad_cierran_la_cola() {
        for t in [6, 9, 10, 11, 14, 15, 16, 17, 18] {
            assert!(cierra_la_cola(t), "nal_unit_type {t}");
        }
        // Relleno, sin especificar, SPS, PPS (los decide cambia_lo_retenido), extensión del SPS,
        // corte auxiliar y los de las extensiones.
        for t in [0, 7, 8, 12, 13, 19, 20, 21, 22, 23, 24, 29, 31] {
            assert!(!cierra_la_cola(t), "nal_unit_type {t}");
        }
    }

    #[test]
    fn un_conjunto_de_parametros_cierra_la_cola_si_cambia_el_que_usa() {
        // El que usa la imagen, con otro contenido: la cierra.
        assert!(cambia_lo_retenido(Some(0), 0, Some(&1), &2));
        // El mismo contenido, otro identificador o uno nuevo: no.
        assert!(!cambia_lo_retenido(Some(0), 0, Some(&1), &1));
        assert!(!cambia_lo_retenido(Some(0), 3, Some(&1), &2));
        assert!(!cambia_lo_retenido(Some(0), 3, None, &2));
        // Sin saber cuál usa: la cierra.
        assert!(cambia_lo_retenido(None, 0, Some(&1), &1));
    }

    #[test]
    fn la_particion_con_cabac_se_rechaza() {
        assert!(comprobar_particion(false).is_ok());
        assert!(comprobar_particion(true).is_err());
    }
}
