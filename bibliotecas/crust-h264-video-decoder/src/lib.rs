//! Pure-Rust H.264 decoder — Baseline, Extended, Main and High profiles, 8 to 14 bits,
//! 4:2:0, 4:2:2, 4:4:4 and monochrome, progressive and interlaced (PAFF and MBAFF), CAVLC and CABAC.
//!
//! Validated **bit-exact against Cisco's `h264dec`** on 35 of 35 clean streams
//! from openh264's conformance corpus; the CABAC paths were brought up
//! symbol-by-symbol against an instrumented openh264 oracle and are gated
//! **pixel-exact vs ffmpeg**. The reconstruction path is shared with the encoder
//! (via `rusty_h264-common`, from which `crust-h264-common` derives), so the two halves agree bit-for-bit by
//! construction.
//!
//! Decodes: full intra (`I_16x16`/`I_4x4`/`I_8x8`/`I_PCM`), inter
//! (`P_Skip`/16×16/16×8/8×16/`P_8x8`) with quarter-pel motion compensation,
//! B-slices (temporal + spatial direct, implicit + explicit weighted
//! prediction), the 8×8 transform and 8×8 intra prediction, scaling matrices,
//! in-loop deblocking, and a multi-reference DPB with POC reordering and MMCO.
//! CABAC covers I, P and B slices incl. High-profile 8×8 residual and `I_PCM`.
//! Pictures may be 4:2:0, 4:2:2, 4:4:4 or monochrome (4:0:0); each one comes out as a [`DecodedFrame`]
//! that says its chroma format and bit depth, with empty chroma planes in monochrome.
//!
//! This crate is `#![forbid(unsafe_code)]` and is **fuzzed to never panic or
//! hang** on malformed input — errors surface as [`DecodeError`].
//!
//! [`Decoder::decode_stream`] is the one-call entry point (frames in display
//! order); [`Decoder::decode`] is the streaming form (one picture per access
//! unit, in decode order — pair it with [`Decoder::last_poc`]).

extern crate alloc;

mod almacen;
mod barrido_campo;
mod bypass;
mod cabac;
pub mod cabac_residuo;
mod cabecera_corte;
mod campos;
pub mod constantes;
pub mod corte;
pub(crate) mod dpb;
mod dpb_campos;
pub mod edc;
pub mod error;
mod fotograma;
mod grupos_corte;
mod imagen_campo;
mod listas_ref;
mod mb16;
// Primer paso de MBAFF: los contextos MBAFF de `ref_idx` y `mvd` (9-12 a 9-16) se conectan en el segundo;
// `lado_de_bandera`, `qp_previo`, `ubicacion` e `y_m` no tienen todavía consumidor.
pub mod mb_cabac;
pub mod mb_cabac_slice;
pub mod mb_cavlc;
pub mod mb_deblock;
pub mod mb_dequant;
pub mod mb_inter;
pub mod mb_intra;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "ctx_ref_idx y ctx_mvd: la caché CABAC guarda los vecinos ya escalados"
    )
)]
mod mbaff_contextos;
mod mbaff_corte;
mod mbaff_estado;
mod mbaff_filtro;
mod mbaff_intra;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "lado_de_bandera y qp_previo sin consumidor")
)]
mod mbaff_lectura;
mod mbaff_listas;
mod modo444;
mod muestra_dec;
mod paralelo;
mod params;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "ubicacion e y_m aun sin consumidor en MBAFF")
)]
mod pares_mbaff;
pub mod particion;
mod particiones;
mod planos;
mod poc;
pub mod ponderacion;
pub mod pool;
mod qp;
pub mod recorte;
pub mod reordenacion;
mod sp_mb;
mod vecindad;

pub use cabecera_corte::{au_is_idr, split_access_units};
pub(crate) use dpb::{next_pic_id, Ref, RefFrame, CPAD, LPAD};
pub use error::{DecodeError, MbError};
pub use fotograma::{ChromaFormat, DecodedFrame, Frame};
pub use params::{Pps, Sps};
pub use particion::b_inter_shape;
pub use ponderacion::{ParametrosPonderacion, RegionParticion, WeightTable};
pub use pool::GridPool;
pub use recorte::{DimensionesFotograma, Recorte};
pub use reordenacion::{capacidad_dpb, OrdenPresentacionH264, ReordenacionH264, MAX_IMAGENES_DPB};

pub mod cabac_test {
    pub use crate::cabac::Cabac;
    pub use crate::mb_cabac::parse_cbp_cabac;
    pub use crate::mb_cabac::parse_mb_qp_delta_cabac;
    pub use crate::mb_cabac::parse_mb_type_b;
    pub use crate::mb_cabac::parse_ref_idx_cabac;
    pub use crate::particion::b_inter_shape;
}

use cabecera_corte::{
    flush_gop, leer_filtro_corte, parse_pred_weight_table, resolve_scaling, ClaveImagen,
};
use constantes::{CHROMA_ARRAY_TYPE_MONOCROMO, MB_DIM};
use corte::FiltroCorte;
use crust_h264_common::nal::{emulation_unprevent, split_annex_b};
use crust_h264_common::{BitReader, NalUnitType};
use dpb::{leer_marcado_referencia, Mmco};
use listas_ref::parse_ref_pic_list_modification;
use mb16::{FrameDecoder, ParametrosCuadro, Profundidades};
use muestra_dec::{MuestraDec, ReservaPlanos};
use poc::PocState;

/// Desplazamiento en bits del campo `nal_ref_idc` en el primer octeto NAL (UIT-T H.264 cláusula 7.3.1).
const DESPLAZAMIENTO_NAL_REF_IDC: u8 = 5;

/// Máscara de 2 bits para extraer `nal_ref_idc` (UIT-T H.264 cláusula 7.3.1).
const MASCARA_NAL_REF_IDC: u8 = 3;

/// `chroma_format_idc` que se supone al leer un PPS cuyo SPS aún no ha llegado: 4:2:0 (tabla 6-1).
const CHROMA_FORMAT_IDC_SIN_SPS: u32 = 1;

/// Valor máximo de `cabac_init_idc` en cortes P/B (UIT-T H.264 cláusula 7.4.3).
const MAX_CABAC_INIT_IDC: u32 = 2;

/// `weighted_bipred_idc` de la predicción ponderada explícita en cortes B, con tabla de pesos en
/// la cabecera (UIT-T H.264 cláusula 7.4.2.2 y cláusula 8.4.2.3).
const WEIGHTED_BIPRED_EXPLICITO: u8 = 1;

/// Identificador `profile_idc` del perfil Baseline / Constrained Baseline (UIT-T H.264 Anexo A.2.1).
const PERFIL_IDC_BASELINE: u8 = 66;

/// Mayor `slice_type` (tabla 7-6).
const SLICE_TYPE_MAX: u32 = 9;
/// Tipos de corte distintos (tabla 7-6): `slice_type % 5`.
const TIPOS_DE_CORTE: u32 = 5;
/// `slice_type % 5` de un corte P (tabla 7-6).
const TIPO_P: u32 = 0;
/// `slice_type % 5` de un corte B (tabla 7-6).
const TIPO_B: u32 = 1;
/// `slice_type % 5` de un corte I (tabla 7-6).
const TIPO_I: u32 = 2;
/// `slice_type % 5` de un corte SP (tabla 7-6).
const TIPO_SP: u32 = 3;
/// `slice_type % 5` de un corte SI (tabla 7-6).
const TIPO_SI: u32 = 4;
/// La cláusula 8.6 define la reconstrucción de los cortes SP y SI para luma 4×4 y croma 4:2:0
/// (cuatro bloques de croma y un DC 2×2 por componente), o monocromo 4:0:0 (sin croma), sin listas
/// de escalado, sin transformada 8×8 y sin modo sin pérdidas. Se admite también profundidad mayor
/// de 8 bits usando `QS′Y = QSY + QpBdOffsetY`. Cualquier otra combinación carece de ecuaciones
/// normativas y se rechaza.
///
/// # Errors
/// `DecodeError::Unsupported` si el SPS o el PPS salen de ese marco.
fn comprobar_formato_sp(sps: &Sps, pps: &Pps) -> Result<(), DecodeError> {
    let croma = sps.chroma_array_type();
    let dentro = (croma == constantes::CHROMA_ARRAY_TYPE_420
        || croma == constantes::CHROMA_ARRAY_TYPE_MONOCROMO)
        && !sps.has_scaling
        && !pps.pic_scaling_matrix_present
        && !pps.transform_8x8_mode_flag
        && !sps.transform_bypass;
    if dentro {
        Ok(())
    } else {
        Err(DecodeError::Unsupported(
            "SP/SI slices outside 4:2:0 8-bit 4x4 (Extended profile)",
        ))
    }
}

/// La imagen en curso con el tipo de muestra de su secuencia (ver [`muestra_dec`]) y, aparte, el
/// cuadro MBAFF: su decodificador lleva `MBAFF = true` (ver [`FrameDecoder`]), y los demás no
/// pagan sus ramas.
enum Cuadro {
    /// `BitDepthY` y `BitDepthC` de 8 bits.
    Ocho(FrameDecoder<u8>),
    /// Alguna profundidad de más de 8 bits.
    Altos(FrameDecoder<u16>),
    /// Cuadro MBAFF de 8 bits.
    OchoMbaff(FrameDecoder<u8, true>),
    /// Cuadro MBAFF con alguna profundidad de más de 8 bits.
    AltosMbaff(FrameDecoder<u16, true>),
}

/// Ejecuta `$e` con `$f` ligado al [`FrameDecoder`] de la imagen, sea cual sea su muestra.
macro_rules! en_cuadro {
    ($cuadro:expr, $f:ident => $e:expr) => {
        match $cuadro {
            Cuadro::Ocho($f) => $e,
            Cuadro::Altos($f) => $e,
            Cuadro::OchoMbaff($f) => $e,
            Cuadro::AltosMbaff($f) => $e,
        }
    };
}

impl Cuadro {
    /// Las muestras de la imagen son de 16 bits.
    fn es_de_16_bits(&self) -> bool {
        matches!(self, Self::Altos(_) | Self::AltosMbaff(_))
    }
}

/// Crea el decodificador de una imagen con muestras `M`, de un cuadro MBAFF si `MBAFF`.
///
/// # Errors
/// `Unsupported` si alguna profundidad no cabe en `M`.
fn nuevo_cuadro<M: MuestraDec, const MBAFF: bool>(
    params: ParametrosCuadro,
    pool: GridPool,
    profundidades: muestra_dec::ProfundidadesSps,
) -> Result<FrameDecoder<M, MBAFF>, DecodeError> {
    let bits = |b: u8| M::profundidad(b).ok_or(DecodeError::Unsupported("bit depth"));
    let bits = Profundidades {
        luma: bits(profundidades.luma)?,
        croma: bits(profundidades.croma)?,
    };
    Ok(FrameDecoder::with_pool(params, pool, bits))
}

/// Profundidades con que reconstruye la imagen el decodificador del plano `plano`: las del SPS,
/// salvo en las pasadas 4:4:4 de Cb y Cr (ver [`modo444`]), cuya «luma» tiene `BitDepthC`.
pub(crate) fn profundidades_de_la_pasada(sps: &Sps, plano: u8) -> muestra_dec::ProfundidadesSps {
    let p = sps.profundidades();
    if sps.chroma_array_type() == planos::CHROMA_ARRAY_TYPE_444 && plano > 0 {
        muestra_dec::ProfundidadesSps {
            luma: p.croma,
            croma: p.croma,
        }
    } else {
        p
    }
}

/// Pesos de la predicción ponderada con que reconstruye el decodificador del plano `plano`: los de
/// su componente con `ChromaArrayType` 3 (ver [`WeightTable::del_plano_444`]).
fn pesos_de_la_pasada(sps: &Sps, pesos: WeightTable, plano: u8) -> WeightTable {
    if sps.chroma_array_type() == planos::CHROMA_ARRAY_TYPE_444 {
        pesos.del_plano_444(plano)
    } else {
        pesos
    }
}

/// A picture being assembled from one or more slices (spec allows a picture to
/// be split into multiple slices). Finalized — deblocked, output, and entered
/// into the DPB — once all its macroblocks are decoded.
struct PendingPic {
    fd: Cuadro,
    /// Identidad de la imagen (cláusula 7.4.1.2.4), para reconocer sus cortes.
    clave: ClaveImagen,
    frame_num: u32,
    poc: i32,
    /// Cuadro, campo superior o campo inferior.
    estructura: almacen::Estructura,
    /// `TopFieldOrderCnt` y `BottomFieldOrderCnt` de la imagen (los de su estructura).
    orden: poc::OrdenCampos,
    /// La secuencia admite campos (`frame_mbs_only_flag` 0): un cuadro de referencia da también
    /// sus dos campos de referencia.
    con_campos: bool,
    /// Imagen IDR.
    idr: bool,
    /// Datos del campo para emparejarlo (solo en un campo).
    datos_campo: Option<dpb_campos::DatosCampo>,
    /// El campo es el segundo de un par complementario con el campo pendiente de salida.
    forma_par: bool,
    poc_type: u32,
    next_mb: usize,
    total_mb: usize,
    slice_count: u16,
    /// PARCHE DE ROBUSTEZ: recorte completo (izquierda, derecha, arriba, abajo).
    crop: mb16::Recorte,
    max_refs: usize,
    log2_max_frame_num: u32,
    /// `false` for a non-reference picture (nal_ref_idc == 0): output it but do
    /// not enter it into the DPB.
    is_reference: bool,
    idr_long_term: bool,
    mmco_ops: Vec<Mmco>,
}

/// A Constrained Baseline H.264 decoder. Holds the most recent parameter sets
/// and the previous decoded picture (the inter reference) across calls.
#[derive(Default)]
pub struct Decoder {
    /// Active parameter sets, keyed by id — a stream may carry several and switch
    /// between them per slice (spec clause 7.3.2.1/.2).
    // 11.11: Arc'd so the per-slice "clone to end the map borrow" is a
    // refcount bump, not a struct copy (scaling lists included).
    pub(crate) sps: alloc::collections::BTreeMap<u32, alloc::sync::Arc<Sps>>,
    pub(crate) pps: alloc::collections::BTreeMap<u32, alloc::sync::Arc<Pps>>,
    /// Búfer de imágenes decodificadas (DPB), del almacén más reciente al más antiguo (cláusula 8.2.4 y
    /// cláusula 8.2.5). Las listas de referencias de cada corte se construyen sobre él.
    pub(crate) almacenes: Vec<almacen::Almacen>,
    /// The picture currently being assembled from its slices, if any.
    cur: Option<PendingPic>,
    /// Picture-order-count state (spec clause 8.2.1). Tracks the previous reference
    /// picture's MSB/LSB (type 0) and frame-num offset (types 1/2) so display
    /// order can be recovered — needed once B-pictures (out-of-order) land.
    pub(crate) poc: PocState,
    /// `PicOrderCnt` of the most recently returned picture (display-order key).
    pub(crate) last_poc: i32,
    pub(crate) last_has_mmco5: bool,
    pub(crate) last_frame_num: u32,
    /// `frame_num` of the previous short-term reference picture, for detecting
    /// gaps in `frame_num` (spec clause 8.2.5.2).
    pub(crate) prev_ref_frame_num: u32,
    /// Per-picture grid allocations, handed from the finished picture to the next
    /// one instead of being freed and re-allocated. See `mb16::GridPool`.
    grid_pool: GridPool,
    /// 11.11: slice-header scratch (reorder lists + MMCO ops), recycled.
    sc_reorder0: Vec<(u32, u32)>,
    sc_reorder1: Vec<(u32, u32)>,
    sc_mmco: Vec<Mmco>,
    /// Recycled padded-plane buffers from evicted reference frames, drawn by
    /// `as_reference_pooled`. Bounded (see `reclaim_retired`).
    pub(crate) plane_pool: ReservaPlanos,
    /// Reconstruye también con `u16` las secuencias de 8 bits (ver
    /// [`Decoder::con_muestras_de_16_bits`]).
    muestras_16: bool,
    /// Reference frames evicted from the DPB whose planes have not been
    /// reclaimed yet. Reclamation must wait until the evicting picture's
    /// `FrameDecoder` is consumed — while it lives it still holds `Arc` clones
    /// of its ref lists, so `Arc::try_unwrap` would fail at eviction time.
    pub(crate) retired: Vec<Ref>,
    /// `colour_plane_id` de los cortes que decodifica: 0, salvo en los decodificadores de Cb y Cr de
    /// [`planos::PlanosSeparados`]. Elige sus listas de escalado (cláusula 8.5.9: `iYCbCr = colour_plane_id`).
    pub(crate) plano_color: u8,
    /// Con 4:4:4 y los planos de color separados, los decodificadores de Cb y Cr y las imágenes que
    /// esperan a juntarse; se crean con el primer corte de un plano de croma.
    planos: Option<alloc::boxed::Box<planos::PlanosSeparados>>,
    /// Primer campo decodificado de un posible par, a la espera del segundo para salir.
    campo_pendiente: Option<CampoPendiente>,
    /// Imágenes listas para salir que aún no se han devuelto, en orden de decodificación. Una
    /// unidad de acceso puede dejar dos: un campo sin pareja y la imagen que lo sigue.
    salidas: alloc::collections::VecDeque<Salida>,
    /// VCL retenidos por la partición de datos hasta que acaba la unidad de acceso.
    dp_cola: particiones::ColaDp,
    /// Error de la imagen retenida que decodificó [`Decoder::vaciar`], que no puede devolverlo:
    /// lo devuelve la llamada siguiente a [`Decoder::decode`] o a [`Decoder::terminar_flujo`].
    error_dp_pendiente: Option<DecodeError>,
    /// Número de hilos para [`Decoder::decode_stream`]: `0` significa automático (paralelismo
    /// disponible en la máquina), `1` fuerza el modo monohilo de referencia.
    hilos: usize,
}

/// Un primer campo a la espera de su pareja.
struct CampoPendiente {
    /// Sus muestras sin recorte.
    salida: imagen_campo::CampoDeSalida,
    /// Lo que decide si el siguiente campo forma par con él.
    datos: dpb_campos::DatosCampo,
    /// Su referencia, si es de referencia: con la del segundo campo da el cuadro del par.
    referencia: Option<Ref>,
    /// Su `PicOrderCnt` y su `frame_num`.
    poc: i32,
    frame_num: u32,
    /// Recorte del cuadro de salida.
    crop: mb16::Recorte,
}

/// Una imagen de salida con los datos que devuelven `last_poc`, `last_has_mmco5` y
/// `last_frame_num`.
struct Salida {
    fotograma: DecodedFrame,
    poc: i32,
    mmco5: bool,
    frame_num: u32,
}

impl Decoder {
    /// Creates a decoder with no parameter sets yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Crea un decodificador que ejecuta [`Decoder::decode_stream`] en un solo hilo (modo de
    /// referencia).
    #[must_use]
    pub fn monohilo() -> Self {
        Self::new().con_hilos(1)
    }

    /// Fija el número de hilos que emplea [`Decoder::decode_stream`]: `0` usa el paralelismo
    /// disponible en el sistema, `1` fuerza la decodificación en un solo hilo.
    #[must_use]
    pub fn con_hilos(mut self, hilos: usize) -> Self {
        self.hilos = hilos;
        self
    }

    /// Número efectivo de hilos para [`Decoder::decode_stream`].
    pub(crate) fn hilos_efectivos(&self) -> usize {
        if self.hilos == 0 {
            std::thread::available_parallelism().map_or(1, core::num::NonZeroUsize::get)
        } else {
            self.hilos
        }
    }

    /// El decodificador no tiene estado previo acumulado: seguro para repartir GOPs independientes.
    pub(crate) fn esta_limpio_para_paralelo(&self) -> bool {
        self.sps.is_empty()
            && self.pps.is_empty()
            && self.almacenes.is_empty()
            && self.sin_pendientes_para_no_ref()
    }

    /// No hay imagen a medias, campo pendiente, particiones retenidas ni planos separados activos.
    pub(crate) fn sin_pendientes_para_no_ref(&self) -> bool {
        self.cur.is_none()
            && self.campo_pendiente.is_none()
            && !self.dp_cola.activa()
            && self.dp_cola.bc.is_empty()
            && self.salidas.is_empty()
            && self.planos.is_none()
            && self.error_dp_pendiente.is_none()
    }

    /// Carga una instantánea de solo lectura del DPB y parámetros en un trabajador reutilizable.
    pub(crate) fn cargar_instantanea_no_ref(
        &mut self,
        sps: alloc::collections::BTreeMap<u32, alloc::sync::Arc<Sps>>,
        pps: alloc::collections::BTreeMap<u32, alloc::sync::Arc<Pps>>,
        almacenes: Vec<almacen::Almacen>,
        poc: PocState,
        prev_ref_frame_num: u32,
    ) {
        self.sps = sps;
        self.pps = pps;
        self.almacenes = almacenes;
        self.poc = poc;
        self.prev_ref_frame_num = prev_ref_frame_num;
        self.cur = None;
        self.campo_pendiente = None;
        self.salidas.clear();
        self.dp_cola.vcl.clear();
        self.dp_cola.bc.clear();
        self.dp_cola.a_en_curso = false;
        self.dp_cola.clave = None;
        self.error_dp_pendiente = None;
    }

    /// Suelta las referencias del DPB del trabajador tras decodificar una imagen no-referencia,
    /// conservando su `grid_pool` para reutilizar memoria en el siguiente trabajo.
    pub(crate) fn limpiar_instantanea_no_ref(&mut self) {
        self.almacenes.clear();
        self.retired.clear();
        self.sps.clear();
        self.pps.clear();
        self.cur = None;
        self.salidas.clear();
    }

    /// La secuencia `sps` se reconstruye con muestras `u16`: si alguna profundidad pasa de 8 bits o
    /// si el decodificador se creó con [`Decoder::con_muestras_de_16_bits`].
    pub(crate) fn usa_16_bits(&self, sps: &Sps) -> bool {
        self.muestras_16 || sps.profundidades().usa_16_bits()
    }

    /// Un decodificador que reconstruye con muestras de 16 bits también las secuencias de 8, y
    /// las devuelve como [`DecodedFrame::Bits16`] con `bit_depth_luma` y `bit_depth_chroma` 8.
    ///
    /// Sirve para comprobar que la ruta de más de 8 bits da las mismas muestras que la de 8 sobre
    /// todo flujo de 8 bits. Es más lento que [`Decoder::new`].
    #[must_use]
    pub fn con_muestras_de_16_bits() -> Self {
        Self {
            muestras_16: true,
            ..Self::default()
        }
    }

    /// Decodes a complete Annex-B access unit, returning the reconstructed,
    /// cropped frame if the access unit contained a coded picture.
    ///
    /// Con vídeo entrelazado, el primer campo de un par no sale hasta que llega el segundo (`None`),
    /// y una unidad puede dejar dos imágenes: las demás las da [`Decoder::otra_salida`]. Antes de
    /// una unidad IDR y al acabar el flujo hay que llamar a [`Decoder::vaciar`].
    ///
    /// # Errors
    /// Returns [`DecodeError`] if the bitstream is malformed, truncated, or uses an unsupported feature.
    ///
    /// Una imagen partida (módulo interno `particiones`) se decodifica cuando acaba, en la llamada que trae
    /// la NAL que la cierra. Si falla, esa NAL y el resto de la unidad se procesan igual y la
    /// llamada devuelve el error de la imagen retenida (el primero, si hay más). Las imágenes que
    /// deje la unidad salen después por [`Decoder::otra_salida`]. Si [`Decoder::vaciar`]
    /// decodificó una imagen retenida que falló, esta llamada devuelve también ese error, que va
    /// antes que los demás, después de procesar la unidad.
    pub fn decode(&mut self, annex_b: &[u8]) -> Result<Option<DecodedFrame>, DecodeError> {
        // The Annex-B scan and the RBSP unescape are each a FULL byte-wise pass over
        // the stream, and neither was timed — they landed in the unnamed residue that
        // the anatomy measured at 23-30% of decode outside the MB bodies.
        let nals = split_annex_b(annex_b);
        let mut error_retenido = self.error_dp_pendiente.take();
        for nal in nals {
            if let Err(e) = self.procesar_nal(nal, &mut error_retenido) {
                return Err(error_retenido.unwrap_or(e));
            }
        }
        match error_retenido {
            Some(e) => Err(e),
            None => Ok(self.otra_salida()),
        }
    }

    /// Procesa una NAL de [`Decoder::decode`] (una vacía no hace nada). El error de una imagen
    /// retenida que esta NAL cierra no la detiene: va a `error_retenido` (ver
    /// [`Decoder::cerrar_cola_dp`]).
    ///
    /// # Errors
    /// Los de la propia NAL.
    fn procesar_nal(
        &mut self,
        nal: &[u8],
        error_retenido: &mut Option<DecodeError>,
    ) -> Result<(), DecodeError> {
        let Some((&cabecera, carga)) = nal.split_first() else {
            return Ok(());
        };
        let nal_type = NalUnitType::from_id(cabecera);
        let rbsp = emulation_unprevent(carga);
        let nal_ref_idc = (cabecera >> DESPLAZAMIENTO_NAL_REF_IDC) & MASCARA_NAL_REF_IDC;
        // Partición de datos (cláusula 7.3.2.9): desde la primera A, los VCL de la imagen se retienen
        // (también entre llamadas: con ASO, la B y la C pueden ir en otra unidad que su A)
        // hasta que acaba la imagen (ver `particiones`).
        let es_corte = matches!(nal_type, NalUnitType::IdrSlice | NalUnitType::NonIdrSlice);
        let dp = match nal_type {
            NalUnitType::Other(t @ particiones::NAL_PARTICION_A..=particiones::NAL_PARTICION_C) => {
                Some(t)
            }
            _ => None,
        };
        let es_a = dp == Some(particiones::NAL_PARTICION_A);
        if es_a || (es_corte && self.dp_cola.activa()) {
            let clave = self.clave_de_imagen(&rbsp, nal_type == NalUnitType::IdrSlice, nal_ref_idc);
            if self.dp_cola.activa() && clave != self.dp_cola.clave {
                self.cerrar_cola_dp(error_retenido);
            }
            if dp.is_some() || self.dp_cola.activa() {
                if !self.dp_cola.activa() {
                    self.dp_cola.clave = clave;
                }
                self.dp_cola.vcl.push(if dp.is_some() {
                    particiones::VclEnCola::ParticionA {
                        rbsp: rbsp.into_owned(),
                        ref_idc: nal_ref_idc,
                    }
                } else {
                    particiones::VclEnCola::Corte {
                        rbsp: rbsp.into_owned(),
                        idr: nal_type == NalUnitType::IdrSlice,
                        ref_idc: nal_ref_idc,
                    }
                });
                return Ok(());
            }
        } else if let Some(t) = dp {
            // B o C: sin una A retenida no tienen a quién servir y se tiran.
            if self.dp_cola.activa() {
                self.dp_cola.guardar_bc(t, rbsp.into_owned());
            }
            return Ok(());
        } else if self.dp_cola.activa() && particiones::cierra_la_cola(nal_type.id()) {
            self.cerrar_cola_dp(error_retenido);
        }
        match nal_type {
            NalUnitType::Sps => {
                let s = alloc::sync::Arc::new(Sps::parse(&rbsp)?);
                if self.dp_cola.activa() && self.sps_cambia_lo_retenido(&s) {
                    self.cerrar_cola_dp(error_retenido);
                }
                if let Some(p) = &mut self.planos {
                    for d in p.decodificadores() {
                        d.sps.insert(s.seq_parameter_set_id, s.clone());
                    }
                }
                self.sps.insert(s.seq_parameter_set_id, s);
            }
            NalUnitType::Pps => {
                let sps = &self.sps;
                let p = Pps::parse(&rbsp, |id| {
                    sps.get(&id)
                        .map_or(CHROMA_FORMAT_IDC_SIN_SPS, |s| s.chroma_format_idc)
                })?;
                let p = alloc::sync::Arc::new(p);
                if self.dp_cola.activa() && self.pps_cambia_lo_retenido(&p) {
                    self.cerrar_cola_dp(error_retenido);
                }
                if let Some(planos) = &mut self.planos {
                    for d in planos.decodificadores() {
                        d.pps.insert(p.pic_parameter_set_id, p.clone());
                    }
                }
                self.pps.insert(p.pic_parameter_set_id, p);
            }
            NalUnitType::IdrSlice | NalUnitType::NonIdrSlice => {
                let is_idr = nal_type == NalUnitType::IdrSlice;
                self.procesar_corte(&rbsp, is_idr, nal_ref_idc)?;
            }
            _ => {} // SEI, AUD, etc. ignored
        }
        Ok(())
    }

    /// Clave de imagen (cláusula 7.4.1.2.4) de un corte o una partición A, para saber si empieza otra
    /// imagen. `None` si la cabecera no se puede leer: el corte fallará al decodificarse, con su
    /// error.
    fn clave_de_imagen(&self, rbsp: &[u8], idr: bool, nal_ref_idc: u8) -> Option<ClaveImagen> {
        let mut r = BitReader::new(rbsp);
        r.read_ue().ok()?; // first_mb_in_slice
        r.read_ue().ok()?; // slice_type
        let pps = self.pps.get(&r.read_ue().ok()?)?;
        let sps = self.sps.get(&pps.seq_parameter_set_id)?;
        ClaveImagen::leer(&mut r, sps, pps, idr, nal_ref_idc).ok()
    }

    /// El SPS `s` cambia el que usa la imagen retenida (ver [`particiones::cambia_lo_retenido`]).
    fn sps_cambia_lo_retenido(&self, s: &Sps) -> bool {
        let en_uso = self
            .dp_cola
            .clave
            .and_then(|c| self.pps.get(&c.pic_parameter_set_id))
            .map(|p| p.seq_parameter_set_id);
        let id = s.seq_parameter_set_id;
        particiones::cambia_lo_retenido(en_uso, id, self.sps.get(&id).map(|v| &**v), s)
    }

    /// El PPS `p` cambia el que usa la imagen retenida (ver [`particiones::cambia_lo_retenido`]).
    fn pps_cambia_lo_retenido(&self, p: &Pps) -> bool {
        let en_uso = self.dp_cola.clave.map(|c| c.pic_parameter_set_id);
        let id = p.pic_parameter_set_id;
        particiones::cambia_lo_retenido(en_uso, id, self.pps.get(&id).map(|v| &**v), p)
    }

    /// Decodifica la imagen retenida por la partición de datos, que acaba de cerrarse. Su error
    /// no detiene la NAL que la cerró ni el resto de la unidad: se guarda en `error` (si no hay
    /// ya uno) y lo devuelve [`Decoder::decode`] al final.
    fn cerrar_cola_dp(&mut self, error: &mut Option<DecodeError>) {
        if let Err(e) = self.vaciar_cola_dp() {
            error.get_or_insert(e);
        }
    }

    /// Decodifica un corte y pone en la cola de salida la imagen que complete.
    fn procesar_corte(
        &mut self,
        rbsp: &[u8],
        is_idr: bool,
        nal_ref_idc: u8,
    ) -> Result<(), DecodeError> {
        if let Some(f) = self.decodificar_corte_de_su_plano(rbsp, is_idr, nal_ref_idc)? {
            self.salidas.push_back(Salida {
                fotograma: f,
                poc: self.last_poc,
                mmco5: self.last_has_mmco5,
                frame_num: self.last_frame_num,
            });
        }
        Ok(())
    }

    /// Decodifica en orden los VCL retenidos por la partición de datos (ver [`particiones`]) y
    /// tira las B y C que no reclamó ninguna A: las de una imagen redundante, que se descarta.
    ///
    /// # Errors
    /// Los de la decodificación de cada corte. La cola queda vacía también tras un error.
    fn vaciar_cola_dp(&mut self) -> Result<(), DecodeError> {
        let vcl = core::mem::take(&mut self.dp_cola.vcl);
        let mut resultado = Ok(());
        for v in vcl {
            if resultado.is_err() {
                break;
            }
            resultado = match v {
                particiones::VclEnCola::Corte { rbsp, idr, ref_idc } => {
                    self.procesar_corte(&rbsp, idr, ref_idc)
                }
                particiones::VclEnCola::ParticionA { rbsp, ref_idc } => {
                    self.dp_cola.a_en_curso = true;
                    let r = self.procesar_corte(&rbsp, false, ref_idc);
                    self.dp_cola.a_en_curso = false;
                    r
                }
            };
        }
        self.dp_cola.bc.clear();
        self.dp_cola.clave = None;
        resultado
    }

    /// La siguiente imagen lista que [`Decoder::decode`] no devolvió, si la hay.
    ///
    /// Una unidad de acceso deja dos imágenes cuando un campo se queda sin pareja y le sigue un
    /// cuadro. `decode` devuelve la primera; esta, la segunda. Tras cada `decode`, quien decodifica
    /// unidad a unidad la llama hasta que devuelve `None`. `last_poc`, `last_has_mmco5` y
    /// `last_frame_num` pasan a ser los de la imagen devuelta.
    pub fn otra_salida(&mut self) -> Option<DecodedFrame> {
        let s = self.salidas.pop_front()?;
        self.last_poc = s.poc;
        self.last_has_mmco5 = s.mmco5;
        self.last_frame_num = s.frame_num;
        Some(s.fotograma)
    }

    /// Como [`Decoder::otra_salida`], y además saca el campo que espera pareja como un campo sin
    /// pareja: el cuadro de salida con la otra mitad gris (cláusula C.4.5; JM `write_unpaired_field`).
    ///
    /// Se llama al acabar el flujo y antes de una unidad de acceso IDR, que nunca empareja con
    /// el campo anterior.
    ///
    /// Antes decodifica la imagen partida que retenía la partición de datos (módulo interno
    /// `particiones`): un IDR siempre empieza otra imagen (cláusula 7.4.1.2.4), así que esa imagen es
    /// de la GOP anterior y sale aquí, no con el IDR. Si falla, el error lo devuelve la llamada
    /// siguiente a [`Decoder::decode`] o a [`Decoder::terminar_flujo`].
    pub fn vaciar(&mut self) -> Option<DecodedFrame> {
        let mut error = self.error_dp_pendiente.take();
        self.cerrar_cola_dp(&mut error);
        self.error_dp_pendiente = error;
        self.soltar_campo_pendiente();
        self.otra_salida()
    }

    /// Saca a la cola de salida el campo pendiente como campo sin pareja.
    fn soltar_campo_pendiente(&mut self) {
        if let Some(p) = self.campo_pendiente.take() {
            self.salidas.push_back(Salida {
                fotograma: imagen_campo::cuadro_de_campo_suelto(p.salida, p.crop),
                poc: p.poc,
                mmco5: p.datos.mmco5,
                frame_num: p.frame_num,
            });
        }
    }

    /// Decodes a complete Annex-B byte stream and returns every picture in
    /// **display order** (`PicOrderCnt` within each GOP; an IDR ends a GOP).
    ///
    /// This is the convenient whole-stream entry point — it handles access-unit
    /// splitting, multi-slice picture assembly, and B-picture reordering — versus
    /// the lower-level per-access-unit [`Decoder::decode`], which returns pictures
    /// in decode order.
    ///
    /// # Errors
    /// Returns [`DecodeError`] if any access unit in the stream fails to decode.
    pub fn decode_stream(&mut self, annex_b: &[u8]) -> Result<Vec<DecodedFrame>, DecodeError> {
        if self.hilos_efectivos() <= 1 {
            self.decode_stream_monohilo(annex_b)
        } else {
            paralelo::decodificar_flujo_paralelo(self, annex_b)
        }
    }

    /// Recorrido monohilo de referencia de [`Decoder::decode_stream`].
    pub(crate) fn decode_stream_monohilo(
        &mut self,
        annex_b: &[u8],
    ) -> Result<Vec<DecodedFrame>, DecodeError> {
        let mut out = Vec::new();
        let mut gop: Vec<(i32, DecodedFrame)> = Vec::new();
        for au in split_access_units(annex_b) {
            if au_is_idr(au) {
                // Una imagen partida retenida es de la GOP anterior: un IDR siempre empieza otra
                // imagen (cláusula 7.4.1.2.4, IdrPicFlag), así que se decodifica ya y sale con su GOP, y
                // no detrás del IDR.
                self.vaciar_cola_dp()?;
                // Un campo sin pareja antes del IDR sale con su GOP.
                while let Some(frame) = self.vaciar() {
                    gop.push((self.last_poc, frame));
                }
                flush_gop(&mut gop, &mut out); // emit the prior GOP before the IDR
            }
            let mut siguiente = self.decode(au)?;
            while let Some(frame) = siguiente {
                gop.push((self.last_poc, frame));
                if self.last_has_mmco5 {
                    flush_gop(&mut gop, &mut out);
                }
                siguiente = self.otra_salida();
            }
        }
        self.terminar_flujo()?;
        while let Some(frame) = self.vaciar() {
            gop.push((self.last_poc, frame));
        }
        flush_gop(&mut gop, &mut out);
        Ok(out)
    }

    /// Comprueba, al acabar el flujo, que no queda una imagen a medias. Con cortes fuera de
    /// orden (ASO) una imagen solo se cierra cuando tiene todos sus macrobloques, así que una
    /// imagen a la que le faltan cortes no sale nunca: aquí se anuncia en vez de perderse en
    /// silencio. [`Decoder::decode_stream`] la llama sola; quien decodifique unidad a unidad
    /// con [`Decoder::decode`] debe llamarla tras la última.
    ///
    /// Antes decodifica lo que retenía la partición de datos (módulo interno `particiones`): sus imágenes
    /// salen después por [`Decoder::vaciar`].
    ///
    /// # Errors
    /// Los de esa decodificación, y [`DecodeError::Truncated`] si la última imagen empezada no
    /// recibió todos sus macrobloques. Antes que ninguno, el de una imagen retenida que decodificó
    /// [`Decoder::vaciar`] si ninguna llamada a [`Decoder::decode`] lo ha devuelto aún.
    pub fn terminar_flujo(&mut self) -> Result<(), DecodeError> {
        let pendiente = self.error_dp_pendiente.take();
        let vaciado = self.vaciar_cola_dp();
        if let Some(e) = pendiente {
            return Err(e);
        }
        vaciado?;
        if self.imagen_a_medias() {
            return Err(DecodeError::Truncated);
        }
        Ok(())
    }

    /// Queda una imagen empezada sin todos sus macrobloques.
    pub(crate) fn imagen_a_medias(&self) -> bool {
        self.cur.is_some() || self.planos.as_ref().is_some_and(|p| !p.vacios())
    }

    /// The `PicOrderCnt` of the most recently returned picture. Pictures are
    /// returned in decode order; sorting them by this value yields display order
    /// (the only difference is reordered B-pictures).
    #[must_use]
    pub fn last_poc(&self) -> i32 {
        self.last_poc
    }

    #[must_use]
    pub fn last_has_mmco5(&self) -> bool {
        self.last_has_mmco5
    }

    #[must_use]
    pub fn last_frame_num(&self) -> u32 {
        self.last_frame_num
    }

    /// Decodifica un corte con el decodificador de su plano de color. Sin planos separados es
    /// [`Decoder::decode_slice`]. Con ellos, la imagen que termine un plano espera a las de los otros
    /// dos y sale como un fotograma 4:4:4 cuando están las tres; `last_poc`, `last_has_mmco5` y
    /// `last_frame_num` pasan a ser entonces los del plano 0.
    fn decodificar_corte_de_su_plano(
        &mut self,
        rbsp: &[u8],
        is_idr: bool,
        nal_ref_idc: u8,
    ) -> Result<Option<DecodedFrame>, DecodeError> {
        let reparto = planos::reparto_del_corte(self, rbsp)?;
        if reparto == planos::Reparto::Principal {
            return self.decode_slice(rbsp, is_idr, nal_ref_idc);
        }
        let mut grupo = match self.planos.take() {
            Some(g) => g,
            None => planos::PlanosSeparados::nuevos(self),
        };
        let resultado = match reparto {
            planos::Reparto::Plano(plano) => {
                self.decodificar_en_plano(&mut grupo, plano, rbsp, is_idr, nal_ref_idc)
            }
            _ => self.decodificar_en_los_tres(&mut grupo, rbsp, is_idr, nal_ref_idc),
        };
        self.planos = Some(grupo);
        resultado
    }

    /// Con `ChromaArrayType` 3, decodifica el corte en los tres decodificadores (ver [`modo444`]).
    /// El fotograma sale, si sale, con el del último plano.
    fn decodificar_en_los_tres(
        &mut self,
        grupo: &mut planos::PlanosSeparados,
        rbsp: &[u8],
        is_idr: bool,
        nal_ref_idc: u8,
    ) -> Result<Option<DecodedFrame>, DecodeError> {
        let mut salida = None;
        for plano in 0..modo444::PLANOS_444 {
            if let Some(f) = self.decodificar_en_plano(grupo, plano, rbsp, is_idr, nal_ref_idc)? {
                salida = Some(f);
            }
        }
        Ok(salida)
    }

    /// Decodifica el corte en el plano `plano` y saca el fotograma 4:4:4 si ya están los tres planos.
    fn decodificar_en_plano(
        &mut self,
        grupo: &mut planos::PlanosSeparados,
        plano: u8,
        rbsp: &[u8],
        is_idr: bool,
        nal_ref_idc: u8,
    ) -> Result<Option<DecodedFrame>, DecodeError> {
        if plano == 0 {
            if let Some(f) = self.decode_slice(rbsp, is_idr, nal_ref_idc)? {
                grupo.guardar(0, f, self);
            }
        } else {
            let a_en_curso = self.dp_cola.a_en_curso;
            let bc = core::mem::take(&mut self.dp_cola.bc);
            let dec = grupo.decodificador(plano);
            dec.dp_cola.a_en_curso = a_en_curso;
            dec.dp_cola.bc = bc;
            let res = dec.decode_slice(rbsp, is_idr, nal_ref_idc);
            let bc_restante = core::mem::take(&mut dec.dp_cola.bc);
            dec.dp_cola.a_en_curso = false;
            self.dp_cola.bc = bc_restante;
            if let Some(f) = res? {
                // `guardar` lee los datos de orden del decodificador del plano.
                let dec: &Decoder = grupo.decodificador(plano);
                let (poc, mmco5, frame_num) =
                    (dec.last_poc, dec.last_has_mmco5, dec.last_frame_num);
                grupo.guardar_con(plano, f, poc, mmco5, frame_num);
            }
        }
        Ok(grupo.sacar()?.map(|(f, poc, mmco5, frame_num)| {
            self.last_poc = poc;
            self.last_has_mmco5 = mmco5;
            self.last_frame_num = frame_num;
            f
        }))
    }

    fn decode_slice(
        &mut self,
        rbsp: &[u8],
        is_idr: bool,
        nal_ref_idc: u8,
    ) -> Result<Option<DecodedFrame>, DecodeError> {
        let mut r = BitReader::new(rbsp);
        // --- slice_header ---
        let first_mb_in_slice = r.read_ue()? as usize;
        let slice_type = r.read_ue()?;
        if slice_type > SLICE_TYPE_MAX {
            return Err(DecodeError::Unsupported("invalid slice_type"));
        }
        // Tabla 7-6: los valores 5..9 repiten los 0..4. Un corte SP se analiza como un P y uno SI
        // como un I (cláusulas 7.3.3, 7.3.4); lo que cambia es su reconstrucción (cláusula 8.6).
        let tipo = slice_type % TIPOS_DE_CORTE;
        let is_sp = tipo == TIPO_SP;
        let is_si = tipo == TIPO_SI;
        let is_p = tipo == TIPO_P || is_sp;
        let is_b = tipo == TIPO_B;
        let is_i = tipo == TIPO_I || is_si;
        // Resolve the parameter sets this slice references (by id).
        let pic_parameter_set_id = r.read_ue()?;
        let pps = self
            .pps
            .get(&pic_parameter_set_id)
            .cloned()
            .ok_or(DecodeError::MissingParameterSet)?;
        let sps = self
            .sps
            .get(&pps.seq_parameter_set_id)
            .cloned()
            .ok_or(DecodeError::MissingParameterSet)?;
        let sps = &sps;
        let pps = &pps;
        // CABAC (entropy_coding_mode_flag=1) has an entirely different slice-data parse
        // (docs/cabac-decode-plan.md). I-slice CABAC is being brought up; the CABAC MB
        // loop gates P/B until Phase 3. `cabac_init_idc` (P/B only) is read below.
        let cabac = pps.entropy_coding_mode_flag;
        // De colour_plane_id (ya lo leyó `planos::reparto_del_corte` para elegir el decodificador)
        // a delta_pic_order_cnt[1] (cláusula 7.3.3): lo que identifica la imagen (cláusula 7.4.1.2.4).
        let clave = ClaveImagen::leer(&mut r, sps, pps, is_idr, nal_ref_idc)?;
        let ClaveImagen {
            frame_num,
            campo: field_pic,
            inferior: bottom_field,
            pic_order_cnt_lsb: poc_lsb,
            delta_poc_bottom,
            delta_poc_0,
            ..
        } = clave;
        // MbaffFrameFlag (7-27): cuadro de una secuencia con pares adaptativos cuadro/campo.
        let mbaff = sps.mb_adaptive_frame_field && !field_pic;
        let estructura = match (field_pic, bottom_field) {
            (false, _) => almacen::Estructura::Cuadro,
            (true, false) => almacen::Estructura::Superior,
            (true, true) => almacen::Estructura::Inferior,
        };
        // redundant_pic_cnt: a non-zero value marks a *redundant* coded picture
        // (an alternative representation of the primary picture). A primary
        // decoder discards it (UIT-T H.264 clause 3, def. 3.132, p. 13; cláusula 7.4.3) WITHOUT any normative effect
        // on DPB or POC state. Must be checked before gap synthesis or POC derivation.
        if pps.redundant_pic_cnt_present_flag {
            let redundant_pic_cnt = r.read_ue()?;
            if redundant_pic_cnt != 0 {
                return Ok(None);
            }
        }

        // Un corte empieza imagen nueva si no hay ninguna en curso: la anterior se cierra en cuanto
        // tiene todos sus macrobloques. Con cortes fuera de orden (ASO, cláusula 7.4.1.2.4) el primero
        // puede no empezar en el macrobloque 0. Un corte de otra imagen mientras la actual sigue
        // incompleta se rechaza más abajo, al comparar las claves.
        let nueva_imagen = self.cur.is_none();
        // Synthesize placeholder short-term references for any gap in frame_num
        // (spec clause 8.2.5.2) so the DPB / PicNum mapping stays correct and POC state advances.
        if nueva_imagen && !is_idr && sps.gaps_in_frame_num_allowed {
            let (ancho, alto) = (
                sps.pic_width_in_mbs * MB_DIM,
                sps.pic_height_in_mbs * MB_DIM,
            );
            let (max_fn, max_refs) = (
                1u32 << sps.log2_max_frame_num,
                sps.max_num_ref_frames.max(1) as usize,
            );
            if sps.frame_mbs_only {
                self.insert_frame_num_gaps(frame_num, max_fn, max_refs, ancho, alto, sps);
            } else {
                self.insertar_huecos_con_campos(frame_num, max_fn, max_refs, (ancho, alto), sps);
            }
        }

        // PicOrderCnt is determined by the first slice of the picture; later
        // slices share it (and must not re-advance the POC state).
        let orden = if nueva_imagen {
            self.poc.compute_orden_campos(
                sps,
                is_idr,
                nal_ref_idc,
                frame_num,
                poc_lsb,
                (delta_poc_0, delta_poc_bottom),
                estructura,
            )
        } else {
            // Corte que sigue la imagen en curso (que existe: `nueva_imagen` es falso).
            self.cur.as_ref().map_or(
                poc::OrdenCampos {
                    superior: None,
                    inferior: None,
                },
                |p| p.orden,
            )
        };
        // PicOrderCnt (ec. 8-1): el del campo, o el menor de los dos en un cuadro.
        let pic_poc = orden.pic_order_cnt();
        // B slices choose direct-mode derivation here (spec clause 7.3.3).
        let direct_spatial = if is_b { r.read_bit()? } else { true };
        let mut num_ref_idx_l0 = pps.num_ref_idx_l0_default as usize;
        let mut num_ref_idx_l1 = pps.num_ref_idx_l1_default as usize;
        let mut reorder_l0: Vec<(u32, u32)> = core::mem::take(&mut self.sc_reorder0);
        reorder_l0.clear();
        let mut reorder_l1: Vec<(u32, u32)> = core::mem::take(&mut self.sc_reorder1);
        reorder_l1.clear();
        if is_p || is_b {
            // num_ref_idx_active_override_flag
            if r.read_bit()? {
                num_ref_idx_l0 = (r.read_ue()? + 1) as usize;
                if is_b {
                    num_ref_idx_l1 = (r.read_ue()? + 1) as usize;
                }
            }
            // ref_pic_list_modification_flag_l0
            if r.read_bit()? {
                parse_ref_pic_list_modification(&mut r, &mut reorder_l0)?;
            }
            if is_b && r.read_bit()? {
                // ref_pic_list_modification_flag_l1
                parse_ref_pic_list_modification(&mut r, &mut reorder_l1)?;
            }
        }
        // Explicit weighted prediction carries a pred_weight_table() here (UIT-T H.264
        // clause 7.3.3.2): P with weighted_pred_flag (list 0 only) and B with
        // weighted_bipred_idc == 1 (lists 0 and 1, clause 8.4.2.3). Implicit bipred
        // (idc 2) carries no table.
        let hay_croma = sps.chroma_array_type() != CHROMA_ARRAY_TYPE_MONOCROMO;
        let weights = if is_p && pps.weighted_pred {
            Some(parse_pred_weight_table(
                &mut r,
                num_ref_idx_l0,
                0,
                false,
                hay_croma,
                sps.profundidades(),
            )?)
        } else if is_b && pps.weighted_bipred_idc == WEIGHTED_BIPRED_EXPLICITO {
            Some(parse_pred_weight_table(
                &mut r,
                num_ref_idx_l0,
                num_ref_idx_l1,
                true,
                hay_croma,
                sps.profundidades(),
            )?)
        } else {
            None
        };
        // dec_ref_pic_marking (spec clause 7.3.3.3) — present only for reference
        // pictures (nal_ref_idc != 0). Reading it for a non-reference slice would
        // desync the rest of the header.
        let mut mmco_ops: Vec<Mmco> = core::mem::take(&mut self.sc_mmco);
        mmco_ops.clear();
        let idr_long_term = if nal_ref_idc == 0 {
            // non-reference picture: no marking syntax
            false
        } else {
            leer_marcado_referencia(&mut r, is_idr, &mut mmco_ops)?
        };
        // cabac_init_idc (spec clause 7.3.3) — CABAC context-model preset, P/B slices only.
        // Spec range [0,2]; a larger (corrupt) value would index the 4-model context-init
        // table out of bounds, so reject it here.
        let cabac_init_idc = if cabac && !is_i {
            let v = r.read_ue()?;
            if v > MAX_CABAC_INIT_IDC {
                return Err(DecodeError::Unsupported("invalid cabac_init_idc"));
            }
            v
        } else {
            0
        };
        let slice_qp_delta = r.read_se()?;
        // sp_for_switch_flag y slice_qs_delta (cláusulas 7.3.3, 7.4.3).
        let profundidades_sps = sps.profundidades();
        let qp_bd_sps =
            qp::QpBdOffset::de_profundidades(profundidades_sps.luma, profundidades_sps.croma);
        let corte_sp = if is_sp || is_si {
            let conmutacion = is_sp && r.read_bit()?;
            let qs = pps.pic_init_qs + r.read_se()?;
            comprobar_formato_sp(sps, pps)?;
            let qsy = u8::try_from(qs)
                .ok()
                .filter(|&q| q <= constantes::QP_MAX)
                .ok_or(DecodeError::Unsupported("QSY out of range"))?;
            let qs_prima = qsy
                .checked_add(qp_bd_sps.luma)
                .ok_or(DecodeError::Unsupported("QSY out of range"))?;
            Some(sp_mb::CorteSp {
                qs: qs_prima,
                modo: if conmutacion || is_si {
                    crust_h264_common::sp::ModoSp::Conmutacion
                } else {
                    crust_h264_common::sp::ModoSp::Primario
                },
                es_si: is_si,
            })
        } else {
            None
        };
        // When deblocking_filter_control_present_flag is 0 the slice carries no
        // disable_deblocking_filter_idc and it is inferred 0 — i.e. the in-loop
        // filter is ON by default (spec clause 7.4.3). (Our own encoder always signals
        // the control explicitly, so this default was previously untested.)
        let filtro = if pps.deblocking_filter_control_present_flag {
            leer_filtro_corte(&mut r)?
        } else {
            FiltroCorte::POR_DEFECTO
        };
        // slice_group_change_cycle (cláusula 7.3.3): solo con grupos de cortes de los tipos 3 a 5, con
        // Ceil(Log2(PicSizeInMapUnits ÷ SliceGroupChangeRate + 1)) bits (ecuación 7-37).
        // PicSizeInMapUnits (ec. 7-16): el ciclo de los grupos cambiantes cuenta unidades de
        // mapa, que en un cuadro de una secuencia con campos son pares de macrobloques.
        let unidades_mapa = u32::try_from(sps.pic_width_in_mbs * sps.pic_height_in_map_units)
            .map_err(|_| DecodeError::Inconsistent("PicSizeInMapUnits"))?;
        let ciclo_grupos = match pps.grupos_corte.bits_ciclo(unidades_mapa) {
            Some(bits) => r.read_bits(bits)?,
            None => 0,
        };
        // Partición A (cláusula 7.3.2.9.1): slice_id sigue a la cabecera. Sus B y C se reclaman al leer
        // el primer residuo de su categoría.
        let particiones_dp = if self.dp_cola.a_en_curso {
            particiones::comprobar_particion(cabac)?;
            let slice_id = r.read_ue()?;
            let plano_dp = sps.separate_colour_plane.then_some(self.plano_color);
            Some(particiones::ParticionesDp::nuevas(
                slice_id,
                plano_dp,
                pps.redundant_pic_cnt_present_flag,
                core::mem::take(&mut self.dp_cola.bc),
            ))
        } else {
            None
        };
        // QP′Y del corte (ver `qp`): con 8 bits es SliceQPY.
        let slice_qp = qp::qp_prima_de_corte(pps.pic_init_qp, slice_qp_delta, qp_bd_sps);

        // Build the reference list(s) for this slice. P uses RefPicList0 only;
        // B uses RefPicList0 and RefPicList1 (POC-ordered).
        let max_fn = 1u32 << sps.log2_max_frame_num;
        let (ref_list0, ref_list1) = if is_p || is_b {
            self.listas_del_corte(&dpb::ContextoListas {
                estructura,
                frame_num,
                max_frame_num: max_fn,
                poc: pic_poc,
                es_b: is_b,
                num0: num_ref_idx_l0,
                num1: num_ref_idx_l1,
                mods0: &reorder_l0,
                mods1: &reorder_l1,
                pic_order_cnt_type: sps.pic_order_cnt_type,
            })?
        } else {
            (Vec::new(), Vec::new())
        };
        // Un cuadro MBAFF lleva además las listas de campos de sus macrobloques de campo (cláusula 8.4.2.1).
        let listas_mbaff = if mbaff {
            Some(self.listas_mbaff([&ref_list0, &ref_list1], orden, pic_poc)?)
        } else {
            None
        };
        // Return the reorder scratch: capacity survives to the next slice.
        self.sc_reorder0 = reorder_l0;
        self.sc_reorder1 = reorder_l1;
        // --- picture assembly ---
        // Sin imagen en curso, el corte empieza una nueva; si no, sigue la que está en vuelo.
        // An IDR clears the DPB at its first slice.
        // Filas de macrobloques de la imagen (ec. 7-17): la mitad de las del cuadro en un campo.
        let mb_h = if field_pic {
            sps.pic_height_in_mbs / 2
        } else {
            sps.pic_height_in_mbs
        };
        if nueva_imagen {
            // Un campo forma par solo con el campo inmediatamente anterior (cláusula 3.30). Si la imagen
            // nueva no lo completa, ese campo sale ya, sin pareja.
            let datos_campo = field_pic.then(|| dpb_campos::DatosCampo {
                paridad: if bottom_field {
                    dpb_campos::Paridad::Inferior
                } else {
                    dpb_campos::Paridad::Superior
                },
                frame_num,
                referencia: nal_ref_idc != 0,
                idr: is_idr,
                mmco5: mmco_ops.iter().any(|&op| matches!(op, Mmco::Reset)),
            });
            let forma_par = match (&self.campo_pendiente, &datos_campo) {
                (Some(p), Some(d)) => dpb_campos::forman_par(&p.datos, d),
                _ => false,
            };
            if !forma_par {
                self.soltar_campo_pendiente();
            }
            if is_idr {
                self.almacenes.clear();
            }
            // H-49: the CABAC macroblock loop never decodes `transform_size_8x8_flag`
            // — both reads of it sit on the CAVLC `BitReader`, and `decode_i8x8` only
            // accepts one. A PPS with `transform_8x8_mode_flag` set therefore desyncs
            // the arithmetic decoder within a few macroblocks, and the failure surfaces
            // as a bogus `CABAC I_PCM` far from its cause (the mb_type parse lands on
            // 25 out of garbage). Fail fast and accurately instead: a wrong error that
            // points at the wrong feature costs more than a missing feature does.
            let params = ParametrosCuadro {
                mb_w: sps.pic_width_in_mbs,
                mb_h,
                qp: slice_qp,
                chroma_qp_offset: pps.chroma_qp_index_offset,
                chroma_qp_offset_cr: pps.second_chroma_qp_index_offset,
                refs: ref_list0,
                num_ref_active: num_ref_idx_l0,
                constrained_intra: pps.constrained_intra_pred_flag,
                transform_8x8_mode: pps.transform_8x8_mode_flag,
                b_possible: sps.profile_idc != PERFIL_IDC_BASELINE, // b_possible: Baseline/Constrained Baseline (66) forbid B
            };
            let profundidades = profundidades_de_la_pasada(sps, self.plano_color);
            let pool = core::mem::take(&mut self.grid_pool);
            let usa_16 = self.usa_16_bits(sps);
            comprobar_referencias(usa_16, &params.refs)?;
            comprobar_referencias(usa_16, &ref_list1)?;
            let mut fd = match (usa_16, mbaff) {
                (true, false) => Cuadro::Altos(nuevo_cuadro(params, pool, profundidades)?),
                (false, false) => Cuadro::Ocho(nuevo_cuadro(params, pool, profundidades)?),
                (true, true) => Cuadro::AltosMbaff(nuevo_cuadro(params, pool, profundidades)?),
                (false, true) => Cuadro::OchoMbaff(nuevo_cuadro(params, pool, profundidades)?),
            };
            en_cuadro!(&mut fd, fd => {
                if field_pic {
                    fd.set_campo(bottom_field);
                }
                if is_b {
                    fd.set_b_context(
                        ref_list1,
                        num_ref_idx_l1,
                        direct_spatial,
                        pic_poc,
                        pps.weighted_bipred_idc,
                        sps.direct_8x8_inference,
                    );
                }
                if sps.has_scaling || pps.pic_scaling_matrix_present {
                    let (s4, s8) = resolve_scaling(sps, pps, self.plano_color);
                    fd.set_scaling(s4, s8);
                }
                fd.set_transform_bypass(sps.transform_bypass);
                if sps.chroma_array_type() == planos::CHROMA_ARRAY_TYPE_444 {
                    // Cada pasada reconstruye su plano como una imagen monocroma (ver `modo444`).
                    fd.set_chroma_array_type(CHROMA_ARRAY_TYPE_MONOCROMO);
                    let p = sps.profundidades();
                    fd.set_modo_444(
                        self.plano_color,
                        qp::QpBdOffset::de_profundidades(p.luma, p.croma),
                        [u32::from(p.luma), u32::from(p.croma), u32::from(p.croma)],
                    );
                } else {
                    fd.set_chroma_array_type(sps.chroma_array_type());
                }
                if let Some(w) = weights {
                    fd.set_weights(pesos_de_la_pasada(sps, w, self.plano_color));
                }
            });
            // Imagen no lineal (UIT-T H.264, cláusula 8.2.2 y cláusula 7.4.1.2.4): con grupos de cortes (FMO) los
            // macrobloques de un corte no son contiguos, y si el primer corte no empieza en el 0
            // los cortes llegan fuera de orden (ASO). En los dos casos se lleva el dueño de cada
            // macrobloque y el desbloqueo espera al final de la imagen.
            if !matches!(pps.grupos_corte, grupos_corte::MapaGrupos::Unico) {
                let mapa = pps.grupos_corte.mapa_unidades(
                    u32::try_from(sps.pic_width_in_mbs)
                        .map_err(|_| DecodeError::Inconsistent("pic_width_in_mbs"))?,
                    u32::try_from(sps.pic_height_in_map_units)
                        .map_err(|_| DecodeError::Inconsistent("pic_height_in_map_units"))?,
                    ciclo_grupos,
                )?;
                // cláusula 8.2.2.8: un cuadro de una secuencia con campos tiene dos macrobloques por
                // unidad de mapa, un par MBAFF (8-25) o dos filas (8-26).
                let unidad = if sps.frame_mbs_only || field_pic {
                    grupos_corte::UnidadMapa::Macrobloque
                } else if sps.mb_adaptive_frame_field {
                    grupos_corte::UnidadMapa::ParMbaff
                } else {
                    grupos_corte::UnidadMapa::ParVertical
                };
                let mapa = grupos_corte::mapa_de_macrobloques(mapa, sps.pic_width_in_mbs, unidad);
                en_cuadro!(&mut fd, fd => fd.iniciar_no_lineal(mapa))?;
            } else if first_mb_in_slice != 0 || mbaff {
                // Un cuadro MBAFF recorre sus macrobloques por pares: tampoco admite el
                // desbloqueo intercalado por filas.
                en_cuadro!(&mut fd, fd => fd.iniciar_no_lineal(Vec::new()))?;
            }
            if mbaff {
                en_cuadro!(&mut fd, fd => fd.iniciar_mbaff())?;
            }
            if let Some(l) = listas_mbaff {
                en_cuadro!(&mut fd, fd => fd.fijar_listas_mbaff(l));
            }
            self.cur = Some(PendingPic {
                fd,
                clave,
                frame_num,
                poc: pic_poc,
                estructura,
                orden,
                con_campos: !sps.frame_mbs_only,
                idr: is_idr,
                datos_campo,
                forma_par,
                poc_type: sps.pic_order_cnt_type,
                next_mb: 0,
                total_mb: sps.pic_width_in_mbs * mb_h,
                slice_count: 0,
                crop: mb16::Recorte {
                    izquierda: sps.frame_crop_left as usize,
                    derecha: sps.frame_crop_right as usize,
                    // `Recorte` multiplica por SubHeightC; el factor de campo de
                    // CropUnitY (ec. 7-20 y 7-21) va aquí.
                    arriba: sps.frame_crop_top as usize * sps.campos_por_cuadro(),
                    abajo: sps.frame_crop_bottom as usize * sps.campos_por_cuadro(),
                },
                max_refs: sps.max_num_ref_frames.max(1) as usize,
                log2_max_frame_num: sps.log2_max_frame_num,
                is_reference: nal_ref_idc != 0,
                idr_long_term,
                mmco_ops,
            });
        } else {
            // Continuation slice: reset the per-slice QP + reference list.
            let pic = self.cur.as_mut().ok_or(DecodeError::Inconsistent("cur"))?;
            // Un corte de otra imagen (cláusula 7.4.1.2.4) mientras esta sigue incompleta: la imagen en
            // curso perdió cortes. Tirarla en silencio es como se escondió el defecto del
            // ref_idx de los cortes B que faltaba (la imagen nunca entraba en el DPB y el fallo
            // salía cientos de macrobloques después como «truncated»): una imagen incompleta
            // tiene que anunciarse.
            if pic.clave != clave {
                return Err(DecodeError::Truncated);
            }
            // Un corte que no empieza donde acabó el anterior: cortes fuera de orden (ASO).
            comprobar_referencias(pic.fd.es_de_16_bits(), &ref_list0)?;
            comprobar_referencias(pic.fd.es_de_16_bits(), &ref_list1)?;
            let (next_mb, poc) = (pic.next_mb, pic.poc);
            en_cuadro!(&mut pic.fd, fd => {
                if !fd.es_no_lineal() && first_mb_in_slice != next_mb {
                    fd.pasar_a_no_lineal(next_mb)?;
                }
                // Robustez: el trabajo diferido del corte anterior se completa con SU estado.
                fd.cerrar_corte()?;
                fd.begin_slice(slice_qp, ref_list0, num_ref_idx_l0);
                if is_b {
                    fd.set_b_context(
                        ref_list1,
                        num_ref_idx_l1,
                        direct_spatial,
                        poc,
                        pps.weighted_bipred_idc,
                        sps.direct_8x8_inference,
                    );
                }
                if sps.has_scaling || pps.pic_scaling_matrix_present {
                    let (s4, s8) = resolve_scaling(sps, pps, self.plano_color);
                    fd.set_scaling(s4, s8);
                }
                fd.set_transform_bypass(sps.transform_bypass);
                if let Some(w) = weights {
                    fd.set_weights(pesos_de_la_pasada(sps, w, self.plano_color));
                }
                if let Some(l) = listas_mbaff {
                    fd.fijar_listas_mbaff(l);
                }
            });
            // Latest slice's marking parameters win at finalization.
            pic.idr_long_term |= idr_long_term;
            // PARCHE DE CONFORMIDAD: todos los cortes de una imagen llevan el mismo
            // dec_ref_pic_marking (H.264 cláusula 7.4.3.3); acumularlos repetía cada MMCO una vez
            // por corte y un MMCO 3 repetido borraba la referencia a largo plazo recién creada.
            pic.mmco_ops.clear();
            pic.mmco_ops.extend(mmco_ops);
        }

        let pic = self.cur.as_mut().ok_or(DecodeError::Truncated)?;
        // Con MBAFF, `first_mb_in_slice` cuenta pares (cláusula 7.4.3): la dirección es el doble.
        let first = if mbaff {
            mbaff_lectura::primera_direccion(first_mb_in_slice, pic.total_mb)?
        } else {
            first_mb_in_slice.min(pic.total_mb)
        };
        en_cuadro!(&mut pic.fd, fd => fd.fijar_sp(corte_sp));
        let next = if cabac {
            // cabac_alignment_one_bit → the slice data is byte-aligned from here.
            r.align_to_byte().map_err(|_| DecodeError::Truncated)?;
            let (data, start) = (r.data(), r.bit_pos() / 8);
            let arranque = crate::mb_cabac_slice::ArranqueCorte {
                rbsp: data,
                start_byte: start,
                slice_qp,
                cabac_init_idc,
                is_i,
                is_p,
                first_mb: first,
                filtro,
            };
            en_cuadro!(&mut pic.fd, fd => fd.decode_slice_data_cabac(arranque))
        } else {
            let (resultado, sin_reclamar) = en_cuadro!(&mut pic.fd, fd => {
                fd.dp = particiones_dp;
                let resultado = fd.decode_slice_data(&mut r, is_p, first, filtro);
                (resultado, fd.dp.take().map(particiones::ParticionesDp::sin_reclamar))
            });
            if let Some(resto) = sin_reclamar {
                self.dp_cola.bc = resto;
            }
            resultado
        }?;
        pic.next_mb = next;
        pic.slice_count += 1;

        // Imagen completa: en modo lineal, cuando el corte llega al final; en el no lineal,
        // cuando están todos sus macrobloques (cada uno se decodifica una sola vez).
        let no_lineal = en_cuadro!(&pic.fd, fd => fd.es_no_lineal()
            .then(|| fd.mbs_decodificados_no_lineal()));
        let completa = match no_lineal {
            Some(decodificados) => decodificados >= pic.total_mb,
            None => pic.next_mb >= pic.total_mb,
        };
        if !completa {
            return Ok(None); // picture not yet complete
        }

        // --- finalize the completed picture ---
        let pic = self.cur.take().ok_or(DecodeError::Truncated)?;
        self.finalizar_imagen(pic)
    }

    /// Finaliza una imagen completada: vaciado diferido, filtro desbloqueante, marcado DPB y reciclaje.
    fn finalizar_imagen(&mut self, pic: PendingPic) -> Result<Option<DecodedFrame>, DecodeError> {
        let PendingPic {
            fd,
            frame_num,
            poc,
            estructura,
            orden,
            con_campos,
            idr,
            datos_campo,
            forma_par,
            poc_type,
            crop,
            max_refs,
            log2_max_frame_num,
            is_reference,
            idr_long_term,
            mmco_ops,
            ..
        } = pic;
        let has_mmco5 = mmco_ops.iter().any(|&op| matches!(op, Mmco::Reset));
        let display_poc = poc;
        if has_mmco5 {
            self.poc.apply_mmco5(poc_type, poc);
            self.prev_ref_frame_num = 0;
        }
        self.last_poc = display_poc;
        self.last_has_mmco5 = has_mmco5;
        self.last_frame_num = frame_num;
        let marcado = MarcadoImagen {
            frame_num,
            poc,
            estructura,
            orden,
            con_campos,
            idr,
            datos_campo,
            forma_par,
            crop,
            max_refs,
            log2_max_frame_num,
            is_reference,
            idr_long_term,
            mmco_ops,
        };
        en_cuadro!(fd, fd => self.cerrar_cuadro(fd, marcado))
    }

    /// Cierra el decodificador de una imagen completa: vaciado diferido, filtro, entrada en el
    /// DPB, recorte de salida y reciclaje.
    fn cerrar_cuadro<M: MuestraDec, const MBAFF: bool>(
        &mut self,
        mut fd: FrameDecoder<M, MBAFF>,
        marcado: MarcadoImagen,
    ) -> Result<Option<DecodedFrame>, DecodeError> {
        let MarcadoImagen {
            frame_num,
            poc,
            estructura,
            orden,
            con_campos,
            idr,
            datos_campo,
            forma_par,
            crop,
            max_refs,
            log2_max_frame_num,
            is_reference,
            idr_long_term,
            mmco_ops,
        } = marcado;
        // PARCHE DE CONFORMIDAD: el vaciado no puede depender de que haya filtro.
        fd.flush_deferred()?;
        // Siempre: los macrobloques de un corte sin filtro tienen todos sus bS a 0 (filtro por corte).
        fd.deblock()?;
        // The necessary DPB plane clone (rec_y/u/v → RefFrame) — measured as its own
        // stage, OUTSIDE the Finalize scope so the two don't double-count.
        let reference = if is_reference {
            Some(fd.as_reference_pooled(&mut self.plane_pool))
        } else {
            None
        };
        let mut referencia_campo = None;
        if let Some(mut reference) = reference {
            reference.frame_num = frame_num;
            reference.poc = poc;
            reference.estructura = estructura;
            // El segundo campo de un par va al almacén del primero: la misma identidad. Las demás
            // imágenes estrenan almacén con la suya (`as_reference_pooled`: su `pic_id`).
            if let Some(primero) = self
                .campo_pendiente
                .as_ref()
                .filter(|_| forma_par)
                .and_then(|p| p.referencia.as_ref())
            {
                reference.id_almacen = primero.id_almacen;
            }
            if idr_long_term {
                reference.long_term = true;
                reference.long_term_idx = 0;
            }
            let reference = alloc::sync::Arc::new(reference);
            let refs = match estructura {
                almacen::Estructura::Cuadro => dpb::RefsImagen::Cuadro {
                    campos: if con_campos {
                        Some(imagen_campo::campos_de_cuadro(&reference, orden)?)
                    } else {
                        None
                    },
                    cuadro: reference,
                },
                _ => {
                    referencia_campo = Some(reference.clone());
                    dpb::RefsImagen::Campo(reference)
                }
            };
            self.prev_ref_frame_num = self.guardar_referencia(dpb::ImagenCerrada {
                estructura,
                refs,
                frame_num,
                poc_superior: orden.superior,
                poc_inferior: orden.inferior,
                idr,
                idr_long_term,
                mmco: &mmco_ops,
                max_refs,
                log2_max_frame_num,
                forma_par,
            });
            // Segundo campo de un par de referencia: el cuadro del par, para las imágenes de
            // cuadro que lo usen como referencia.
            let primero = self
                .campo_pendiente
                .as_ref()
                .filter(|_| forma_par)
                .and_then(|p| p.referencia.clone());
            if let (Some(primero), Some(segundo)) = (primero, referencia_campo.as_ref()) {
                let cuadro = imagen_campo::cuadro_del_par(&primero, segundo)?;
                self.completar_par(alloc::sync::Arc::new(cuadro));
            }
        }
        self.sc_mmco = mmco_ops; // scratch back (capacity survives)
        let salida = match datos_campo {
            // Un cuadro sale ya, recortado.
            None => {
                let (frame, pool) = fd.into_frame_recycle(crop);
                self.grid_pool = pool;
                Some(M::a_fotograma(frame))
            }
            // Un campo sale con su pareja; el primero espera.
            Some(datos) => {
                let (frame, pool) = fd.into_frame_recycle(mb16::Recorte::default());
                self.grid_pool = pool;
                let actual = imagen_campo::CampoDeSalida {
                    fotograma: M::a_fotograma(frame),
                    inferior: estructura == almacen::Estructura::Inferior,
                };
                match self.campo_pendiente.take().filter(|_| forma_par) {
                    Some(primero) => {
                        // PicOrderCnt del cuadro de salida (ec. 8-1): el menor de los dos.
                        self.last_poc = primero.poc.min(poc);
                        self.last_has_mmco5 |= primero.datos.mmco5;
                        Some(imagen_campo::cuadro_de_salida(
                            primero.salida,
                            actual,
                            crop,
                        )?)
                    }
                    None => {
                        self.campo_pendiente = Some(CampoPendiente {
                            salida: actual,
                            datos,
                            referencia: referencia_campo,
                            poc,
                            frame_num,
                            crop,
                        });
                        None
                    }
                }
            }
        };
        self.reclaim_retired();
        Ok(salida)
    }
}

/// Lo que el cierre de una imagen necesita además de su decodificador.
struct MarcadoImagen {
    frame_num: u32,
    poc: i32,
    estructura: almacen::Estructura,
    orden: poc::OrdenCampos,
    con_campos: bool,
    idr: bool,
    datos_campo: Option<dpb_campos::DatosCampo>,
    forma_par: bool,
    crop: mb16::Recorte,
    max_refs: usize,
    log2_max_frame_num: u32,
    is_reference: bool,
    idr_long_term: bool,
    mmco_ops: Vec<Mmco>,
}

/// Las referencias de un corte tienen el tipo de muestra de la imagen (`u16` si `usa_16`).
///
/// Solo un flujo que cambia de profundidad sin un IDR (que vacía el DPB) puede romperlo
/// (cláusula 7.4.2.1.1: el SPS activo solo cambia en un IDR).
///
/// # Errors
/// `Inconsistent` si alguna referencia tiene otro tipo de muestra.
fn comprobar_referencias(usa_16: bool, refs: &[Ref]) -> Result<(), DecodeError> {
    if refs.iter().any(|r| r.planos.son_de_16_bits() != usa_16) {
        return Err(DecodeError::Inconsistent("profundidad de las referencias"));
    }
    Ok(())
}

/// Barrera de caja blanca del monocromo: la croma interna se queda neutra.
#[cfg(test)]
#[path = "monocromo_tests.rs"]
mod monocromo_tests;

/// Barrera de la separación por tipos del cuadro MBAFF (`FrameDecoder<M, MBAFF>`).
#[cfg(test)]
#[path = "mbaff_monomorfico_tests.rs"]
mod mbaff_monomorfico_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listas_ref::{build_ref_list_b, ContextoListaB};
    use crate::muestra_dec::PlanosRef;
    use crust_h264_common::NalUnit;

    /// Planos de 8 bits con la luma `luma` y sin croma.
    fn solo_luma(luma: Vec<u8>) -> PlanosRef {
        PlanosRef::Ocho([luma, Vec::new(), Vec::new()])
    }

    fn ref_at(poc: i32, fnum: u32) -> Ref {
        alloc::sync::Arc::new(RefFrame {
            planos: PlanosRef::default(),
            cw: 0,
            ch: 0,
            cch: 0,
            frame_num: fnum,
            poc,
            mv: Vec::new(),
            ref_idx: Vec::new(),
            mv1: Vec::new(),
            ref_idx1: Vec::new(),
            ref_col: corte::IdentidadesCol::default(),
            w4: 0,
            long_term: false,
            long_term_idx: 0,
            non_existing: false,
            pic_id: next_pic_id(),
            estructura: crate::almacen::Estructura::Cuadro,
            id_almacen: 0,
            col: crate::dpb::Coubicado::Propio,
        })
    }

    #[test]
    fn b_ref_lists_ordered_by_poc() {
        // Current POC 4; DPB has past (0,2) and future (6,8) references.
        let dpb: Vec<crate::almacen::Almacen> =
            [ref_at(8, 4), ref_at(6, 3), ref_at(2, 1), ref_at(0, 0)]
                .into_iter()
                .map(crate::almacen::Almacen::de_cuadro)
                .collect();
        let (l0, l1) = build_ref_list_b(
            &dpb,
            &ContextoListaB {
                curr_poc: 4,
                curr_frame_num: 5,
                max_frame_num: 16,
                num0: 4,
                num1: 4,
                mods0: &[],
                mods1: &[],
                pic_order_cnt_type: 0,
            },
        )
        .unwrap();
        // List0: nearer past first (desc), then nearer future (asc).
        assert_eq!(
            l0.iter().map(|r| r.poc).collect::<Vec<_>>(),
            vec![2, 0, 6, 8]
        );
        // List1: nearer future first (asc), then nearer past (desc).
        assert_eq!(
            l1.iter().map(|r| r.poc).collect::<Vec<_>>(),
            vec![6, 8, 2, 0]
        );
    }

    #[test]
    fn b_ref_list1_swap_when_equal() {
        // Only past references -> List0 and List1 initialize identically, so
        // List1's first two entries are swapped (spec clause 8.2.4.2.3).
        let dpb: Vec<crate::almacen::Almacen> = [ref_at(4, 2), ref_at(2, 1), ref_at(0, 0)]
            .into_iter()
            .map(crate::almacen::Almacen::de_cuadro)
            .collect();
        let (l0, l1) = build_ref_list_b(
            &dpb,
            &ContextoListaB {
                curr_poc: 6,
                curr_frame_num: 3,
                max_frame_num: 16,
                num0: 3,
                num1: 3,
                mods0: &[],
                mods1: &[],
                pic_order_cnt_type: 0,
            },
        )
        .unwrap();
        assert_eq!(l0.iter().map(|r| r.poc).collect::<Vec<_>>(), vec![4, 2, 0]);
        assert_eq!(l1.iter().map(|r| r.poc).collect::<Vec<_>>(), vec![2, 4, 0]);
    }

    /// Los inexistentes tienen el tipo de muestra con el que se decodifican las imágenes que los
    /// usan: con la ruta de 16 bits forzada, de 16 aunque la secuencia sea de 8 (barrera de la ruta u16:
    /// MR3_TANDBERG_B a MR5_TANDBERG_C se rechazaban por «profundidad de las referencias»).
    #[test]
    fn los_inexistentes_siguen_al_tipo_de_muestra_del_decodificador() {
        let sps = sps_prueba(0, 8, None);
        for (mut d, de_16) in [
            (Decoder::new(), false),
            (Decoder::con_muestras_de_16_bits(), true),
        ] {
            d.prev_ref_frame_num = 2;
            d.insert_frame_num_gaps(5, 16, 8, 16, 16, &sps);
            assert_eq!(d.almacenes.len(), 2);
            assert!(d.referencias().all(|r| r.planos.son_de_16_bits() == de_16));
        }
        let mut d = Decoder::con_muestras_de_16_bits();
        d.prev_ref_frame_num = 2;
        d.insert_frame_num_gaps(5, 16, 8, 16, 16, &sps);
        assert!(d
            .referencias()
            .all(|r| r.plano_luma::<u16>().iter().all(|&m| m == 128)));
    }

    /// Una referencia con otro tipo de muestra que la imagen se rechaza (cláusula 7.4.2.1.1: la
    /// profundidad solo cambia en un IDR, que vacía el DPB).
    #[test]
    fn se_rechaza_una_referencia_de_otro_tipo_de_muestra() {
        let ocho = ref_at(0, 0);
        let altos = alloc::sync::Arc::new(RefFrame {
            planos: PlanosRef::Altos([Vec::new(), Vec::new(), Vec::new()]),
            ..(*ocho).clone()
        });
        assert_eq!(
            comprobar_referencias(false, core::slice::from_ref(&ocho)),
            Ok(())
        );
        assert_eq!(
            comprobar_referencias(true, core::slice::from_ref(&altos)),
            Ok(())
        );
        let rechazo = Err(DecodeError::Inconsistent("profundidad de las referencias"));
        assert_eq!(
            comprobar_referencias(true, &[altos.clone(), ocho.clone()]),
            rechazo
        );
        assert_eq!(comprobar_referencias(false, &[altos]), rechazo);
    }

    #[test]
    fn frame_num_gaps_insert_placeholders() {
        let mut d = Decoder::new();
        d.prev_ref_frame_num = 2;
        let sps = sps_prueba(0, 8, None);
        // frame_num jumps 2 -> 5: placeholders for the skipped 3 and 4.
        d.insert_frame_num_gaps(5, 16, 8, 16, 16, &sps);
        let fns: Vec<u32> = d.referencias().map(|r| r.frame_num).collect();
        assert_eq!(fns, vec![4, 3], "most-recent placeholder at the front");
        assert_eq!(d.prev_ref_frame_num, 4);
        assert!(
            d.referencias()
                .all(|r| r.plano_luma::<u8>().iter().all(|&p| p == 128)),
            "grey fill"
        );
    }

    #[test]
    fn frame_num_gaps_wrap_and_noop() {
        // Wrap across MaxFrameNum: prev 14, frame_num 1 (max 16) -> fill 15, 0.
        let mut d = Decoder::new();
        d.prev_ref_frame_num = 14;
        let sps = sps_prueba(0, 8, None);
        d.insert_frame_num_gaps(1, 16, 8, 16, 16, &sps);
        assert_eq!(
            d.referencias().map(|r| r.frame_num).collect::<Vec<_>>(),
            vec![0, 15]
        );
        // No gap (consecutive) inserts nothing.
        let mut d = Decoder::new();
        d.prev_ref_frame_num = 3;
        d.insert_frame_num_gaps(4, 16, 8, 16, 16, &sps);
        assert!(d.almacenes.is_empty());
    }

    #[test]
    fn missing_param_sets_errors() {
        let mut d = Decoder::new();
        // A lone (fake) IDR slice header: first_mb_in_slice=0, slice_type=7 (I),
        // pic_parameter_set_id=0 — then the PPS lookup fails (none stored).
        let nal = crust_h264_common::NalUnit::new(3, NalUnitType::IdrSlice, vec![0x88, 0x80]);
        let err = d.decode(&nal.to_annex_b()).unwrap_err();
        assert_eq!(err, DecodeError::MissingParameterSet);
    }

    fn dpb_con_hueco() -> Decoder {
        let mut d = Decoder::new();
        d.prev_ref_frame_num = 2;
        d.almacenes = vec![
            crate::almacen::Almacen::de_cuadro(ref_at(6, 2)),
            crate::almacen::Almacen::de_cuadro(ref_at(2, 1)),
        ];
        let sps = sps_prueba(0, 8, None);
        d.insert_frame_num_gaps(5, 16, 8, 16, 16, &sps);
        d
    }

    fn lista0_tipo(d: &Decoder, pic_order_cnt_type: u32) -> Vec<i32> {
        let (l0, _) = build_ref_list_b(
            &d.almacenes,
            &ContextoListaB {
                curr_poc: 4,
                curr_frame_num: 5,
                max_frame_num: 16,
                num0: 4,
                num1: 4,
                mods0: &[],
                mods1: &[],
                pic_order_cnt_type,
            },
        )
        .unwrap();
        l0.iter().map(|r| r.poc).collect()
    }

    /// Control sin hueco: L0 ordenada por cercanía a curr_poc 4 -> [2, 6].
    #[test]
    fn repro_control_sin_hueco() {
        let mut d = Decoder::new();
        d.almacenes = vec![
            crate::almacen::Almacen::de_cuadro(ref_at(6, 2)),
            crate::almacen::Almacen::de_cuadro(ref_at(2, 1)),
        ];
        assert_eq!(lista0_tipo(&d, 0), vec![2, 6]);
    }

    /// cláusula 8.2.4.2.3: con tipo 0 los inexistentes no entran en las listas B.
    #[test]
    fn repro_tipo0_inexistentes_fuera_de_lista_b() {
        assert_eq!(lista0_tipo(&dpb_con_hueco(), 0), vec![2, 6]);
    }

    fn sps_prueba(poc_type: u32, max_refs: u32, ciclo: Option<&[i32]>) -> Sps {
        let mut w = crust_h264_common::bit_writer::BitWriter::new();
        w.write_bits(77, 8); // Perfil Main (permite B)
        w.write_bits(0, 8);
        w.write_bits(30, 8);
        w.write_ue(0); // sps_id
        w.write_ue(0); // log2_max_frame_num_minus4 -> log2 = 4 (MaxFrameNum = 16)
        w.write_ue(poc_type);
        match poc_type {
            0 => w.write_ue(2), // log2_max_pic_order_cnt_lsb_minus4 -> 6 (MaxPicOrderCntLsb = 64)
            1 => {
                let c = ciclo.unwrap_or(&[4]);
                w.write_bit(false); // delta_pic_order_always_zero_flag = 0
                w.write_se(0); // offset_for_non_ref_pic
                w.write_se(0); // offset_for_top_to_bottom_field
                w.write_ue(c.len() as u32);
                for &o in c {
                    w.write_se(o);
                }
            }
            _ => {}
        }
        w.write_ue(max_refs); // max_num_ref_frames
        w.write_bit(true); // gaps_in_frame_num_value_allowed_flag = 1
        w.write_ue(0); // pic_width_in_mbs_minus1 -> 16 px
        w.write_ue(0); // pic_height_in_map_units_minus1 -> 16 px
        w.write_bit(true); // frame_mbs_only_flag
        w.write_bit(true); // direct_8x8_inference_flag
        w.write_bit(false); // frame_cropping_flag
        w.write_bit(false); // vui_parameters_present_flag
        w.rbsp_trailing_bits();
        Sps::parse(&w.into_bytes()).expect("SPS de prueba válido")
    }

    fn sps_annex_b(poc_type: u32, max_refs: u32, ciclo: Option<&[i32]>) -> (Sps, Vec<u8>) {
        let mut w = crust_h264_common::bit_writer::BitWriter::new();
        w.write_bits(77, 8); // Perfil Main
        w.write_bits(0, 8);
        w.write_bits(30, 8);
        w.write_ue(0);
        w.write_ue(0);
        w.write_ue(poc_type);
        match poc_type {
            0 => w.write_ue(2),
            1 => {
                let c = ciclo.unwrap_or(&[4]);
                w.write_bit(false);
                w.write_se(0);
                w.write_se(0);
                w.write_ue(c.len() as u32);
                for &o in c {
                    w.write_se(o);
                }
            }
            _ => {}
        }
        w.write_ue(max_refs);
        w.write_bit(true);
        w.write_ue(0);
        w.write_ue(0);
        w.write_bit(true);
        w.write_bit(true);
        w.write_bit(false);
        w.write_bit(false);
        w.rbsp_trailing_bits();
        let rbsp = w.into_bytes();
        let sps = Sps::parse(&rbsp).expect("SPS parse");
        let nal = NalUnit::new(3, NalUnitType::Sps, rbsp);
        (sps, nal.to_annex_b())
    }

    fn pps_annex_b(sps_id: u32, pps_id: u32) -> Vec<u8> {
        let mut w = crust_h264_common::bit_writer::BitWriter::new();
        w.write_ue(pps_id);
        w.write_ue(sps_id);
        w.write_bit(false); // entropy_coding_mode_flag = 0 (CAVLC)
        w.write_bit(false); // bottom_field_pic_order_present = 0
        w.write_ue(0); // num_slice_groups_minus1 = 0
        w.write_ue(3); // num_ref_idx_l0_default_active_minus1 = 3 (4 activas)
        w.write_ue(3); // num_ref_idx_l1_default_active_minus1 = 3 (4 activas)
        w.write_bit(false); // weighted_pred = 0
        w.write_bits(0, 2); // weighted_bipred_idc = 0
        w.write_se(0); // pic_init_qp = 26
        w.write_se(0); // pic_init_qs = 26
        w.write_se(0); // chroma_qp_index_offset = 0
        w.write_bit(false); // deblocking_filter_control = 0
        w.write_bit(false); // constrained_intra_pred = 0
        w.write_bit(true); // redundant_pic_cnt_present_flag = true
        w.rbsp_trailing_bits();
        let nal = NalUnit::new(3, NalUnitType::Pps, w.into_bytes());
        nal.to_annex_b()
    }

    fn slice_idr_annex_b(poc_type: u32, poc_lsb: u32, delta_poc0: i32, luma_byte: u8) -> Vec<u8> {
        let mut w = crust_h264_common::bit_writer::BitWriter::new();
        w.write_ue(0); // first_mb_in_slice = 0
        w.write_ue(7); // slice_type = 7 (I)
        w.write_ue(0); // pps_id = 0
        w.write_bits(0, 4); // frame_num = 0
        w.write_ue(0); // idr_pic_id = 0
        if poc_type == 0 {
            w.write_bits(poc_lsb, 6);
        } else if poc_type == 1 {
            w.write_se(delta_poc0);
        }
        w.write_ue(0); // redundant_pic_cnt = 0
        w.write_bit(false); // no_output_of_prior_pics_flag
        w.write_bit(false); // long_term_reference_flag
        w.write_se(0); // slice_qp_delta = 0
                       // Macrobloque I_PCM (mb_type = 25)
        w.write_ue(25);
        w.align_zero();
        for _ in 0..256 {
            w.write_bits(u32::from(luma_byte), 8);
        }
        for _ in 0..128 {
            w.write_bits(128, 8);
        }
        w.rbsp_trailing_bits();
        let nal = NalUnit::new(3, NalUnitType::IdrSlice, w.into_bytes());
        nal.to_annex_b()
    }

    fn slice_p_annex_b(
        frame_num: u32,
        poc_type: u32,
        poc_lsb: u32,
        delta_poc0: i32,
        redundant_cnt: u32,
        luma_byte: u8,
    ) -> Vec<u8> {
        let mut w = crust_h264_common::bit_writer::BitWriter::new();
        w.write_ue(0); // first_mb = 0
        w.write_ue(0); // slice_type = 0 (P)
        w.write_ue(0); // pps_id = 0
        w.write_bits(frame_num, 4);
        if poc_type == 0 {
            w.write_bits(poc_lsb, 6);
        } else if poc_type == 1 {
            w.write_se(delta_poc0);
        }
        w.write_ue(redundant_cnt); // redundant_pic_cnt
        if redundant_cnt == 0 {
            w.write_bit(false); // num_ref_idx_active_override_flag = 0
            w.write_bit(false); // ref_pic_list_modification_flag_l0 = 0
            w.write_bit(false); // adaptive_ref_pic_marking_mode_flag = 0
            w.write_se(0); // slice_qp_delta = 0
                           // mb_skip_run = 0
            w.write_ue(0);
            // Macrobloque I_PCM en corte P (mb_type = 30 = 5 + 25)
            w.write_ue(30);
            w.align_zero();
            for _ in 0..256 {
                w.write_bits(u32::from(luma_byte), 8);
            }
            for _ in 0..128 {
                w.write_bits(128, 8);
            }
        }
        w.rbsp_trailing_bits();
        let nal = NalUnit::new(3, NalUnitType::NonIdrSlice, w.into_bytes());
        nal.to_annex_b()
    }

    fn slice_b_annex_b(
        frame_num: u32,
        poc_type: u32,
        poc_lsb: u32,
        delta_poc0: i32,
        ref_idx_l0: u32,
    ) -> Vec<u8> {
        let mut w = crust_h264_common::bit_writer::BitWriter::new();
        w.write_ue(0); // first_mb = 0
        w.write_ue(1); // slice_type = 1 (B)
        w.write_ue(0); // pps_id = 0
        w.write_bits(frame_num, 4);
        if poc_type == 0 {
            w.write_bits(poc_lsb, 6);
        } else if poc_type == 1 {
            w.write_se(delta_poc0);
        }
        w.write_ue(0); // redundant_pic_cnt = 0
        w.write_bit(true); // direct_spatial_mv_pred_flag = 1
        w.write_bit(false); // num_ref_idx_active_override_flag = 0
        w.write_bit(false); // ref_pic_list_modification_flag_l0 = 0
        w.write_bit(false); // ref_pic_list_modification_flag_l1 = 0
        w.write_se(0); // slice_qp_delta = 0

        // mb_skip_run = 0
        w.write_ue(0);
        // Macrobloque B_L0_16x16 (mb_type = 1)
        w.write_ue(1);
        w.write_ue(ref_idx_l0);
        w.write_se(0); // mvd l0 x
        w.write_se(0); // mvd l0 y
        w.write_ue(0); // cbp = 0
        w.rbsp_trailing_bits();

        let nal = NalUnit::new(0, NalUnitType::NonIdrSlice, w.into_bytes());
        nal.to_annex_b()
    }

    /// cláusula 8.2.5.2: con tipo 2 el POC de los inexistentes se deriva: frame_num 3 -> 6, 4 -> 8.
    #[test]
    fn repro_tipo2_poc_de_inexistentes() {
        let mut d = Decoder::new();
        d.prev_ref_frame_num = 2;
        d.almacenes = vec![
            crate::almacen::Almacen::de_cuadro(ref_at(6, 2)),
            crate::almacen::Almacen::de_cuadro(ref_at(2, 1)),
        ];
        let sps = sps_prueba(2, 8, None);
        d.insert_frame_num_gaps(5, 16, 8, 16, 16, &sps);
        let pocs: Vec<i32> = d.referencias().map(|r| r.poc).collect();
        assert_eq!(pocs, vec![8, 6, 6, 2]);
    }

    /// cláusula 8.2.5.2 Guarda G: si frame_num == prev_ref_frame_num en flujo no conforme,
    /// no debe procesarse un falso hueco de MaxFrameNum - 1.
    #[test]
    fn g_flujo_no_conforme_guarda_fn_igual_prev_ref_fn() {
        let mut d = Decoder::new();
        d.prev_ref_frame_num = 5;
        let sps = sps_prueba(0, 8, None);
        d.insert_frame_num_gaps(5, 16, 8, 16, 16, &sps);
        assert!(d.almacenes.is_empty());
    }

    /// Criterio F: cuando el hueco supera max_refs (gap = 8 > max_refs = 2),
    /// solo sobreviven los 2 más recientes en DPB (POC 36 y 34), y el estado POC
    /// avanza correctamente (curr_poc = 38).
    #[test]
    fn f_hueco_mayor_que_max_refs_con_vuelta_no_materializada() {
        let mut d = Decoder::new();
        let sps = sps_prueba(2, 2, None);
        d.poc.compute_poc(&sps, true, 1, 0, 0, (0, 0));
        d.prev_ref_frame_num = 10;
        d.poc.compute_poc(&sps, false, 1, 10, 0, (0, 0));
        // Salto 10 -> 3: gap = 8. Sobreviven fn 1 y 2 con POC 34 y 36.
        d.insert_frame_num_gaps(3, 16, 2, 16, 16, &sps);
        assert_eq!(d.almacenes.len(), 2);
        assert_eq!(d.almacenes[0].cuadro().frame_num, 2);
        assert_eq!(d.almacenes[0].cuadro().poc, 36);
        assert_eq!(d.almacenes[1].cuadro().frame_num, 1);
        assert_eq!(d.almacenes[1].cuadro().poc, 34);
        let curr_poc = d.poc.compute_poc(&sps, false, 1, 3, 0, (0, 0));
        assert_eq!(curr_poc, 38);
    }

    /// Criterio E (Tipo 0): con pic_order_cnt_type == 0, los inexistentes se filtran de L0.
    /// Para curr_poc = 2, L0[1] apunta a la imagen con luma 192 (sin filtro daría 64).
    #[test]
    fn e_oraculo_sintetico_tipo0() {
        let mut d = Decoder::new();
        let sps = sps_prueba(0, 8, None);
        d.prev_ref_frame_num = 0;
        let mut p0 = (*ref_at(0, 0)).clone();
        p0.planos = solo_luma(vec![64; (16 + 2 * LPAD) * (16 + 2 * LPAD)]);
        d.almacenes
            .push(crate::almacen::Almacen::de_cuadro(alloc::sync::Arc::new(
                p0,
            )));

        d.insert_frame_num_gaps(2, 16, 8, 16, 16, &sps);

        let mut p1 = (*ref_at(4, 2)).clone();
        p1.planos = solo_luma(vec![192; (16 + 2 * LPAD) * (16 + 2 * LPAD)]);
        d.almacenes.insert(
            0,
            crate::almacen::Almacen::de_cuadro(alloc::sync::Arc::new(p1)),
        );

        let (l0, _) = build_ref_list_b(
            &d.almacenes,
            &ContextoListaB {
                curr_poc: 2,
                curr_frame_num: 3,
                max_frame_num: 16,
                num0: 2,
                num1: 2,
                mods0: &[],
                mods1: &[],
                pic_order_cnt_type: 0,
            },
        )
        .unwrap();

        assert_eq!(l0.len(), 2);
        assert_eq!(l0[1].plano_luma::<u8>()[LPAD * (16 + 2 * LPAD) + LPAD], 192);
    }

    /// Criterio E (Tipo 1): con pic_order_cnt_type == 1, los inexistentes derivan POC.
    /// Para curr_poc = 2, L0[0] apunta a P0 con luma 64 (si el inexistente tuviese POC 0 daría 128).
    #[test]
    fn e_oraculo_sintetico_tipo1() {
        let mut d = Decoder::new();
        let sps = sps_prueba(1, 8, Some(&[4]));
        d.poc.compute_poc(&sps, true, 1, 0, 0, (0, 0));
        let mut p0 = (*ref_at(0, 0)).clone();
        p0.planos = solo_luma(vec![64; (16 + 2 * LPAD) * (16 + 2 * LPAD)]);
        d.almacenes
            .push(crate::almacen::Almacen::de_cuadro(alloc::sync::Arc::new(
                p0,
            )));
        d.prev_ref_frame_num = 0;

        d.insert_frame_num_gaps(2, 16, 8, 16, 16, &sps);

        let p1_poc = d.poc.compute_poc(&sps, false, 1, 2, 0, (0, 0));
        assert_eq!(p1_poc, 8);
        let mut p1 = (*ref_at(8, 2)).clone();
        p1.planos = solo_luma(vec![192; (16 + 2 * LPAD) * (16 + 2 * LPAD)]);
        d.almacenes.insert(
            0,
            crate::almacen::Almacen::de_cuadro(alloc::sync::Arc::new(p1)),
        );

        let (l0, _) = build_ref_list_b(
            &d.almacenes,
            &ContextoListaB {
                curr_poc: 2,
                curr_frame_num: 3,
                max_frame_num: 16,
                num0: 3,
                num1: 3,
                mods0: &[],
                mods1: &[],
                pic_order_cnt_type: 1,
            },
        )
        .unwrap();

        assert_eq!(l0[0].plano_luma::<u8>()[LPAD * (16 + 2 * LPAD) + LPAD], 64);
    }

    /// El avance de estado de los huecos debe ocurrir antes de derivar
    /// el `PicOrderCnt` del fotograma actual (cláusula 8.2.5.2).
    #[test]
    fn huecos_procesados_antes_de_compute_poc_en_imagen_actual() {
        let mut d = Decoder::new();
        let (_, sps_nal) = sps_annex_b(1, 4, Some(&[2]));
        let pps_nal = pps_annex_b(0, 0);
        d.decode(&sps_nal).unwrap();
        d.decode(&pps_nal).unwrap();

        // IDR fn 0 -> POC 0
        let idr = slice_idr_annex_b(1, 0, 0, 64);
        d.decode(&idr).unwrap();

        // P fn 3 (huecos en 1 y 2):
        // Con el orden correcto, los huecos 1 y 2 avanzan el estado antes de procesar fn 3.
        // fn 3 se procesa con prev_fn = 2, avanzando el estado a prev_fn = 3.
        let p3 = slice_p_annex_b(3, 1, 0, 0, 0, 192);
        d.decode(&p3).unwrap();
        assert_eq!(d.last_poc(), 6);

        // Si los huecos se insertasen después de compute_poc,
        // el estado de la siguiente imagen quedaría corrompido.
        let p4 = slice_p_annex_b(4, 1, 0, 0, 0, 192);
        d.decode(&p4).unwrap();
        assert_eq!(d.last_poc(), 8);
    }

    /// Con tipo 0, los inexistentes NO deben llamar a `compute_poc`
    /// ni tocar `prev_poc_msb` ni `prev_poc_lsb`.
    #[test]
    fn tipo0_hueco_no_invoca_compute_poc_para_preservar_msb_lsb() {
        let mut d = Decoder::new();
        let sps = sps_prueba(0, 4, None);
        // IDR fn 0, poc_lsb = 0 -> POC 0
        d.poc.compute_poc(&sps, true, 3, 0, 0, (0, 0));
        // Ref 1 con poc_lsb = 4 -> POC 4, dejando prev_lsb = 4
        d.poc.compute_poc(&sps, false, 3, 1, 4, (0, 0));
        d.prev_ref_frame_num = 1;

        // Salto a fn 3: hueco en fn 2. Con tipo 0 NO debe invocar compute_poc
        d.insert_frame_num_gaps(3, 16, 4, 16, 16, &sps);

        // Imagen real fn 3 con poc_lsb = 34:
        // Como el hueco no tocó prev_lsb (que sigue en 4), 34 - 4 = 30 < 32 -> POC 34.
        // Si el hueco hubiese invocado compute_poc con lsb 0,
        // prev_lsb habría pasado a 0, y para fn 3 (34 - 0 = 34 > 32) restaría 64,
        // derivando POC -30 erróneo.
        let curr_poc = d.poc.compute_poc(&sps, false, 3, 3, 34, (0, 0));
        assert_eq!(curr_poc, 34);
    }

    /// Un corte redundante no debe alterar las referencias del DPB ni el estado de `PicOrderCnt`
    /// (UIT-T H.264 definición 3.132, pág. 13 de la norma, PDF pág. 37, y cláusula 7.4.3).
    #[test]
    fn corte_redundante_no_avanza_poc_ni_dpb() {
        let mut d = Decoder::new();
        let (_, sps_nal) = sps_annex_b(2, 4, None);
        let pps_nal = pps_annex_b(0, 0);
        d.decode(&sps_nal).unwrap();
        d.decode(&pps_nal).unwrap();

        // 1. Primaria IDR fn 0 -> POC 0
        let idr = slice_idr_annex_b(2, 0, 0, 64);
        let f0 = d.decode(&idr).unwrap();
        assert!(f0.is_some());
        assert_eq!(d.almacenes.len(), 1);
        assert_eq!(d.prev_ref_frame_num, 0);
        assert_eq!(d.last_poc(), 0);

        // 2. Corte redundante con redundant_pic_cnt = 1 y frame_num = 2 (con hueco)
        let red = slice_p_annex_b(2, 2, 0, 0, 1, 200);
        let res = d.decode(&red).unwrap();
        assert!(res.is_none());
        assert_eq!(
            d.almacenes.len(),
            1,
            "el corte redundante no debe insertar huecos en el DPB"
        );
        assert_eq!(
            d.prev_ref_frame_num, 0,
            "el corte redundante no debe alterar prev_ref_frame_num"
        );

        // 3. Imagen primaria posterior fn 1:
        // Como el corte redundante no debió ejecutar compute_poc ni avanzar prev_frame_num,
        // prev_frame_num sigue en 0. Para fn 1 (1 >= 0), no hay vuelta: POC = 2*(0+1) = 2.
        // Si el corte redundante hubiese ejecutado compute_poc con fn 2,
        // prev_frame_num habría pasado a 2, por lo que para fn 1 (1 < 2) se detectaría vuelta
        // sumando 16 a offset y derivando POC = 2*(16+1) = 34 != 2.
        let p1 = slice_p_annex_b(1, 2, 0, 0, 0, 100);
        let f1 = d.decode(&p1).unwrap();
        assert!(f1.is_some());
        assert_eq!(d.last_poc(), 2);
    }

    /// Con tipo 0, los inexistentes deben filtrarse también de `greater`
    /// para que no entren en List 1 (cláusula 8.2.4.2.3).
    #[test]
    fn tipo0_inexistentes_excluidos_de_greater_y_l1() {
        let mut d = Decoder::new();
        let sps = sps_prueba(0, 4, None);
        d.prev_ref_frame_num = 0;

        // Inexistente fn 1 sintetizado en DPB con POC 0
        d.insert_frame_num_gaps(2, 16, 4, 16, 16, &sps);

        // Añadir una referencia válida con POC negativo (-4)
        let mut p_neg = (*ref_at(0, 0)).clone();
        p_neg.poc = -4;
        d.almacenes
            .push(crate::almacen::Almacen::de_cuadro(alloc::sync::Arc::new(
                p_neg,
            )));

        // Para una imagen B con curr_poc = -2:
        // El inexistente tiene POC 0 > curr_poc (-2) -> entraría en `greater`.
        // En List 1, `greater` va al principio.
        // Con el filtro activo en `greater`, el inexistente se excluye de `greater` y List 1
        // solo contiene la referencia válida.
        // Sin el filtro en `greater`, el inexistente entraría en `greater`
        // y aparecería en List 1 en el índice 0 con POC 0.
        let (_, l1) = build_ref_list_b(
            &d.almacenes,
            &ContextoListaB {
                curr_poc: -2,
                curr_frame_num: 3,
                max_frame_num: 16,
                num0: 2,
                num1: 2,
                mods0: &[],
                mods1: &[],
                pic_order_cnt_type: 0,
            },
        )
        .unwrap();

        assert_eq!(l1.len(), 1);
        assert_eq!(l1[0].poc, -4);
        assert!(!l1[0].is_non_existing());
    }

    /// Con tipo 0, los inexistentes deben filtrarse de `long` de forma defensiva (cláusula 8.2.4.2.3).
    #[test]
    fn tipo0_inexistentes_excluidos_de_long_si_estuviesen_marcados() {
        let mut d = Decoder::new();
        let sps = sps_prueba(0, 4, None);
        d.prev_ref_frame_num = 0;
        d.insert_frame_num_gaps(2, 16, 4, 16, 16, &sps);
        // Forzar marcaje long_term en el inexistente para verificar el filtro unificado en long
        let mut ne_long = (**d.almacenes[0].cuadro()).clone();
        ne_long.long_term = true;
        ne_long.long_term_idx = 0;
        d.almacenes[0] = crate::almacen::Almacen::de_cuadro(alloc::sync::Arc::new(ne_long));

        // Añadir una referencia válida a largo plazo
        let mut ref_valida = (*ref_at(0, 0)).clone();
        ref_valida.long_term = true;
        ref_valida.long_term_idx = 1;
        d.almacenes
            .push(crate::almacen::Almacen::de_cuadro(alloc::sync::Arc::new(
                ref_valida,
            )));

        let (l0, l1) = build_ref_list_b(
            &d.almacenes,
            &ContextoListaB {
                curr_poc: 0,
                curr_frame_num: 3,
                max_frame_num: 16,
                num0: 2,
                num1: 2,
                mods0: &[],
                mods1: &[],
                pic_order_cnt_type: 0,
            },
        )
        .unwrap();

        assert_eq!(l0.len(), 1);
        assert!(!l0[0].is_non_existing());
        assert_eq!(l1.len(), 1);
        assert!(!l1[0].is_non_existing());
    }

    /// Criterio E extremo a extremo (Tipo 0): decodificación completa mediante `Decoder::decode`
    /// con flujo Annex-B sintético. El corte B decodifica un macrobloque con referencia
    /// a List0[1] (imagen primaria P con luma 192), comprobando que el inexistente fn 1
    /// fue filtrado (sin el filtro daría luma 128 del inexistente).
    #[test]
    fn e_oraculo_end_to_end_tipo0() {
        let mut d = Decoder::new();
        let (_, sps_nal) = sps_annex_b(0, 4, None);
        let pps_nal = pps_annex_b(0, 0);
        d.decode(&sps_nal).unwrap();
        d.decode(&pps_nal).unwrap();

        // 1. IDR fn 0, poc_lsb = 0 -> POC 0. Luma = 64.
        let idr = slice_idr_annex_b(0, 0, 0, 64);
        let f0 = d.decode(&idr).unwrap();
        assert!(f0.is_some());
        assert_eq!(d.last_poc(), 0);

        // 2. P fn 2 (gap en fn 1 sintetiza inexistente con POC 0 y luma 128)
        // P tiene poc_lsb = 4 -> POC 4. Luma = 192.
        let p_slice = slice_p_annex_b(2, 0, 4, 0, 0, 192);
        let f1 = d.decode(&p_slice).unwrap();
        assert!(f1.is_some());
        assert_eq!(d.last_poc(), 4);

        // 3. B fn 3, poc_lsb = 2 -> POC 2.
        // List0 con tipo 0 filtra el inexistente fn 1:
        // less (poc < 2): [fn 0 (poc 0, luma 64)]
        // greater (poc > 2): [fn 2 (poc 4, luma 192)]
        // List0 = [fn 0, fn 2]
        // Pedimos ref_idx_l0 = 1 -> referencia fn 2 con luma 192.
        let b_slice = slice_b_annex_b(3, 0, 2, 0, 1);
        let fb = d.decode(&b_slice).unwrap();
        assert!(fb.is_some());
        assert_eq!(d.last_poc(), 2);
        let luma_pixel = fb.unwrap().into_bits8().expect("8 bits").y[0];
        assert_eq!(luma_pixel, 192);
    }

    /// Criterio E extremo a extremo (Tipo 1, caso cerrado acordado):
    /// SPS ciclo [4], offset_for_non_ref_pic = 0, delta_pic_order_always_zero_flag = 0.
    /// Pic 0: IDR fn 0, POC 0, luma 64.
    /// Hueco en fn 1: inexistente con POC 4 derivado (luma 128).
    /// Pic 1: P fn 2, delta_poc0 = 0 -> POC 8, luma 192.
    /// Corte B: fn 3, no-ref, delta_poc0 = -6 -> curr_poc = 8 - 6 = 2.
    /// Macrobloque B con ref_idx_l0 = 0.
    /// List0 = [P0 (poc 0, luma 64), NE (poc 4, luma 128), P1 (poc 8, luma 192)].
    /// ref_idx_l0 = 0 -> P0 (luma 64).
    /// Si el inexistente tuviese POC 0, aparecería en List0[0] dando luma 128.
    #[test]
    fn e_oraculo_end_to_end_tipo1_acordado() {
        let mut d = Decoder::new();
        let (_, sps_nal) = sps_annex_b(1, 4, Some(&[4]));
        let pps_nal = pps_annex_b(0, 0);
        d.decode(&sps_nal).unwrap();
        d.decode(&pps_nal).unwrap();

        // 1. IDR fn 0 -> POC 0. Luma = 64.
        let idr = slice_idr_annex_b(1, 0, 0, 64);
        let f0 = d.decode(&idr).unwrap();
        assert!(f0.is_some());
        assert_eq!(d.last_poc(), 0);

        // 2. P fn 2 (gap en fn 1: POC 4 derivado, luma 128)
        // P fn 2: delta_poc0 = 0 -> POC 8. Luma = 192.
        let p_slice = slice_p_annex_b(2, 1, 0, 0, 0, 192);
        let f1 = d.decode(&p_slice).unwrap();
        assert!(f1.is_some());
        assert_eq!(d.last_poc(), 8);

        // 3. B fn 3: delta_poc0 = -6 -> curr_poc = 2.
        // List0[0] = fn 0 (poc 0, luma 64).
        // ref_idx_l0 = 0 -> selecciona luma 64.
        let b_slice = slice_b_annex_b(3, 1, 0, -6, 0);
        let fb = d.decode(&b_slice).unwrap();
        assert!(fb.is_some());
        assert_eq!(d.last_poc(), 2);
        let luma_pixel = fb.unwrap().into_bits8().expect("8 bits").y[0];
        assert_eq!(luma_pixel, 64);
    }

    /// Criterio E extremo a extremo (Tipo 1, caso con delta en P):
    /// El inexistente fn 1 deriva su POC con `compute_poc` (POC 4) y entra en List0.
    /// El corte B selecciona ref_idx_l0 = 1 (fn 2 con luma 192).
    #[test]
    fn e_oraculo_end_to_end_tipo1() {
        let mut d = Decoder::new();
        let (_, sps_nal) = sps_annex_b(1, 4, Some(&[4]));
        let pps_nal = pps_annex_b(0, 0);
        d.decode(&sps_nal).unwrap();
        d.decode(&pps_nal).unwrap();

        // 1. IDR fn 0 -> POC 0. Luma = 64.
        let idr = slice_idr_annex_b(1, 0, 0, 64);
        let f0 = d.decode(&idr).unwrap();
        assert!(f0.is_some());
        assert_eq!(d.last_poc(), 0);

        // 2. P fn 2 (gap en fn 1: abs 1 -> esperado 4 -> poc 4, luma 128)
        // P fn 2: abs 2 -> esperado 8. delta_poc_0 = -6 -> POC = 8 - 6 = 2. Luma = 192.
        let p_slice = slice_p_annex_b(2, 1, 0, -6, 0, 192);
        let f1 = d.decode(&p_slice).unwrap();
        assert!(f1.is_some());
        assert_eq!(d.last_poc(), 2);

        // 3. B slice fn 3: abs 3 - 1 = 2 -> esperado 8. delta_poc_0 = -2 -> POC = 8 - 2 = 6.
        // curr_poc = 6.
        // En tipo 1 los inexistentes derivan POC (fn 1 tiene POC 4) y entran en List0.
        // less (poc < 6, orden descendente): [fn 1 (poc 4, luma 128), fn 2 (poc 2, luma 192), fn 0 (poc 0, luma 64)].
        // List0[0] = fn 1 (poc 4, luma 128).
        // List0[1] = fn 2 (poc 2, luma 192).
        // ref_idx_l0 = 1 -> referencia fn 2 con luma 192.
        let b_slice = slice_b_annex_b(3, 1, 0, -2, 1);
        let fb = d.decode(&b_slice).unwrap();
        assert!(fb.is_some());
        assert_eq!(d.last_poc(), 6);
        let luma_pixel = fb.unwrap().into_bits8().expect("8 bits").y[0];
        assert_eq!(luma_pixel, 192);
    }
}
