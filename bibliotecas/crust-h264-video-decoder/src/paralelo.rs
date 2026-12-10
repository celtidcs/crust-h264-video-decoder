//! Decodificación en paralelo de flujos H.264 sin `unsafe` y con salida bit a bit idéntica al modo
//! de un hilo.
//!
//! La planificación pura ([`planificar_gops`] y [`es_no_ref_descargable`]) está separada de la
//! ejecución con hilos (`std::thread::scope`) para probar las decisiones sin crear hilos ni tocar
//! entrada/salida:
//! - **Nivel 1 (entre GOPs):** si el flujo tiene varios GOPs separados por unidades IDR y el
//!   decodificador parte vacío, cada GOP se decodifica en su propio hilo con los conjuntos SPS/PPS
//!   vigentes al inicio de ese GOP.
//! - **Nivel 2 (fotogramas no-referencia dentro de un GOP):** en un GOP con `hilos > 1`, el hilo
//!   principal decodifica las imágenes de referencia (`I`, `P`, `B-ref`) y descarga de forma
//!   asíncrona los fotogramas no-referencia (`nal_ref_idc == 0`, progresivos, `pic_order_cnt_type`
//!   0 y sin huecos de `frame_num`) a un grupo acotado de trabajadores que comparten los
//!   `Arc<RefFrame>` inmutables del DPB y reutilizan su propio `GridPool`.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::sync::{Condvar, Mutex};

use crust_h264_common::nal::{emulation_unprevent, split_annex_b};
use crust_h264_common::BitReader;

use crate::almacen::Almacen;
use crate::error::DecodeError;
use crate::params::{Pps, Sps};
use crate::poc::PocState;
use crate::{au_is_idr, flush_gop, split_access_units, DecodedFrame, Decoder};

/// Máscara de `nal_unit_type` en el primer byte de una NAL (cláusula 7.3.1).
const MASCARA_TIPO_NAL: u8 = 0x1f;
/// Desplazamiento de `nal_ref_idc` en el primer byte de una NAL (cláusula 7.3.1).
const DESPLAZAMIENTO_REF_IDC: u8 = 5;
/// Máscara de `nal_ref_idc` (2 bits).
const MASCARA_REF_IDC: u8 = 0x03;
/// `nal_unit_type` de corte codificado de imagen no IDR (tabla 7-1).
const NAL_CORTE_NO_IDR: u8 = 1;
/// `nal_unit_type` de particiones de datos A, B y C (tabla 7-1).
const NAL_DP_A: u8 = 2;
const NAL_DP_B: u8 = 3;
const NAL_DP_C: u8 = 4;
/// `nal_unit_type` de corte IDR (tabla 7-1).
const NAL_IDR: u8 = 5;
/// `nal_unit_type` de SPS y PPS (tabla 7-1).
const NAL_SPS: u8 = 7;
const NAL_PPS: u8 = 8;
/// `nal_unit_type` de fin de secuencia y fin de flujo (tabla 7-1).
const NAL_FIN_SECUENCIA: u8 = 10;
const NAL_FIN_FLUJO: u8 = 11;
/// Bytes iniciales de la carga de una NAL que bastan para leer `first_mb_in_slice`, `slice_type`,
/// `pps_id` y `frame_num` sin desescapar todo el corte.
const PREFIJO_CABECERA_BYTES: usize = 32;
/// Código de inicio Annex-B de 4 bytes para empaquetar parámetros previos de un GOP.
const CODIGO_INICIO_ANNEX_B: [u8; 4] = [0, 0, 0, 1];
/// Límite de trabajos no-referencia en vuelo por trabajador para acotar la memoria pico.
const TRABAJOS_EN_VUELO_POR_HILO: usize = 2;

/// Plan puro de un GOP independiente para decodificación paralela de Nivel 1.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PlanGop<'a> {
    /// Flujo Annex-B con los SPS/PPS vistos en GOPs anteriores que deben cargarse antes del GOP.
    pub(crate) parametros_previos: Vec<u8>,
    /// Unidades de acceso que componen este GOP, en orden de decodificación.
    pub(crate) unidades: Vec<&'a [u8]>,
}

/// Devuelve `first_mb_in_slice` de la primera NAL VCL de `au`, o `None` si no hay VCL o no se
/// puede leer su cabecera.
#[must_use]
fn primer_mb_de_au(au: &[u8]) -> Option<u32> {
    for nal in split_annex_b(au) {
        let Some((&cab, carga)) = nal.split_first() else {
            continue;
        };
        let tipo = cab & MASCARA_TIPO_NAL;
        if matches!(tipo, NAL_CORTE_NO_IDR | NAL_IDR | NAL_DP_A) {
            let prefijo = emulation_unprevent(&carga[..carga.len().min(PREFIJO_CABECERA_BYTES)]);
            let mut r = BitReader::new(&prefijo);
            return r.read_ue().ok();
        }
    }
    None
}

/// Divide la secuencia de unidades de acceso en GOPs independientes en cada frontera IDR
/// (`au_is_idr` con `first_mb_in_slice == 0`, sin partir imágenes IDR multicorte), arrastrando en
/// `parametros_previos` los SPS y PPS aparecidos antes de cada GOP.
///
/// Función pura: no crea hilos ni toca el decodificador.
#[must_use]
pub(crate) fn planificar_gops<'a>(unidades: &[&'a [u8]]) -> Vec<PlanGop<'a>> {
    let mut gops: Vec<PlanGop<'a>> = Vec::new();
    let mut params_acumulados: Vec<u8> = Vec::new();
    let mut actual: Vec<&'a [u8]> = Vec::new();
    let mut params_del_actual: Vec<u8> = Vec::new();

    for (idx, &au) in unidades.iter().enumerate() {
        let abre_nuevo_gop = au_is_idr(au)
            && !actual.is_empty()
            && primer_mb_de_au(au) == Some(0)
            && !(idx > 0
                && au_is_idr(unidades[idx - 1])
                && primer_mb_de_au(unidades[idx - 1]) != Some(0));
        if abre_nuevo_gop {
            gops.push(PlanGop {
                parametros_previos: params_del_actual,
                unidades: core::mem::take(&mut actual),
            });
            params_del_actual = params_acumulados.clone();
        }
        acumular_parametros(au, &mut params_acumulados);
        actual.push(au);
    }
    if !actual.is_empty() {
        gops.push(PlanGop {
            parametros_previos: params_del_actual,
            unidades: actual,
        });
    }
    gops
}

/// Copia las NAL de SPS (7) y PPS (8) presentes en `au` al búfer Annex-B `destino`.
fn acumular_parametros(au: &[u8], destino: &mut Vec<u8>) {
    for nal in split_annex_b(au) {
        let Some(&cab) = nal.first() else {
            continue;
        };
        let tipo = cab & MASCARA_TIPO_NAL;
        if tipo == NAL_SPS || tipo == NAL_PPS {
            destino.extend_from_slice(&CODIGO_INICIO_ANNEX_B);
            destino.extend_from_slice(nal);
        }
    }
}

/// Decide de forma pura si la unidad de acceso `au` es un fotograma no-referencia progresivo
/// (`nal_ref_idc == 0`, `pic_order_cnt_type == 0`, sin huecos de `frame_num` ni cambio de SPS/PPS)
/// cuya decodificación no muta el DPB ni `PocState` del decodificador principal.
#[must_use]
pub(crate) fn es_no_ref_descargable(
    au: &[u8],
    sps_mapa: &BTreeMap<u32, Arc<Sps>>,
    pps_mapa: &BTreeMap<u32, Arc<Pps>>,
    prev_ref_frame_num: u32,
) -> bool {
    let mut primer_vcl: Option<&[u8]> = None;
    for nal in split_annex_b(au) {
        let Some((&cab, carga)) = nal.split_first() else {
            continue;
        };
        let tipo = cab & MASCARA_TIPO_NAL;
        let ref_idc = (cab >> DESPLAZAMIENTO_REF_IDC) & MASCARA_REF_IDC;
        match tipo {
            NAL_SPS | NAL_PPS | NAL_IDR | NAL_DP_A | NAL_DP_B | NAL_DP_C | NAL_FIN_SECUENCIA
            | NAL_FIN_FLUJO => {
                return false;
            }
            NAL_CORTE_NO_IDR => {
                if ref_idc != 0 {
                    return false;
                }
                if primer_vcl.is_none() {
                    primer_vcl = Some(carga);
                }
            }
            _ => {}
        }
    }
    let Some(carga) = primer_vcl else {
        return false;
    };
    let prefijo = emulation_unprevent(&carga[..carga.len().min(PREFIJO_CABECERA_BYTES)]);
    let mut r = BitReader::new(&prefijo);
    let Ok(first_mb) = r.read_ue() else {
        return false;
    };
    if first_mb != 0 {
        return false;
    }
    if r.read_ue().is_err() {
        return false;
    }
    let Ok(pps_id) = r.read_ue() else {
        return false;
    };
    let Some(pps) = pps_mapa.get(&pps_id) else {
        return false;
    };
    if pps.redundant_pic_cnt_present_flag {
        return false;
    }
    let Some(sps) = sps_mapa.get(&pps.seq_parameter_set_id) else {
        return false;
    };
    if !sps.frame_mbs_only || sps.separate_colour_plane || sps.pic_order_cnt_type != 0 {
        return false;
    }
    let Ok(frame_num) = r.read_bits(sps.log2_max_frame_num) else {
        return false;
    };
    if sps.gaps_in_frame_num_allowed {
        let max_fn = 1u32 << sps.log2_max_frame_num;
        let siguiente = (prev_ref_frame_num + 1) & (max_fn - 1);
        if frame_num != prev_ref_frame_num && frame_num != siguiente {
            return false;
        }
    }
    true
}

/// Instantánea ligera del estado de solo lectura necesario para decodificar una unidad no-referencia
/// en un hilo trabajador sin copiar píxeles (solo incrementa contadores de `Arc`).
struct TrabajoNoRef<'a> {
    indice: usize,
    indice_au: usize,
    au: &'a [u8],
    sps: BTreeMap<u32, Arc<Sps>>,
    pps: BTreeMap<u32, Arc<Pps>>,
    almacenes: Vec<Almacen>,
    poc: PocState,
    prev_ref_frame_num: u32,
}

/// Resultado de una unidad decodificada (en el hilo principal o en un trabajador).
enum SalidaTrabajo {
    /// Fotogramas completos listos para el GOP.
    Listo(Vec<(i32, DecodedFrame)>),
    /// El trabajador dejó una imagen a medias (`cur.is_some()`): el coordinador repite `unidades[k]`
    /// en orden para conservar el mismo estado y precedencia de errores que el modo monohilo.
    Incompleto(usize),
}

type ResultadoUnidad = Result<SalidaTrabajo, DecodeError>;

/// Cola compartida entre el hilo coordinador y los trabajadores del GOP.
struct ColaTrabajos<'a> {
    pendientes: VecDeque<TrabajoNoRef<'a>>,
    en_vuelo: usize,
    cerrada: bool,
}

/// Punto de entrada paralelo de [`Decoder::decode_stream`].
///
/// # Errors
/// Devuelve el primer [`DecodeError`] en orden exacto de decodificación.
pub(crate) fn decodificar_flujo_paralelo(
    decoder: &mut Decoder,
    annex_b: &[u8],
) -> Result<Vec<DecodedFrame>, DecodeError> {
    let hilos = decoder.hilos_efectivos();
    if hilos <= 1 {
        return decoder.decode_stream_monohilo(annex_b);
    }
    let unidades = split_access_units(annex_b);
    if unidades.is_empty() {
        return decoder.decode_stream_monohilo(annex_b);
    }
    // Nivel 1: varios GOPs independientes cuando el decodificador parte limpio.
    if decoder.esta_limpio_para_paralelo() {
        let gops = planificar_gops(&unidades);
        if gops.len() >= 2 {
            return decodificar_gops_en_paralelo(decoder, annex_b, &gops, hilos);
        }
    }
    // Nivel 2: un solo GOP (o decodificador con estado previo) con descarga asíncrona de no-ref.
    decodificar_unidades_con_no_ref(decoder, &unidades, hilos, true)
}

/// Resultado de decodificar un GOP independiente en Nivel 1.
enum SalidaGop {
    /// GOP completo, sin imagen a medias al final.
    Completo(Vec<DecodedFrame>),
    /// El GOP terminó con una imagen a medias (`cur.is_some()`): solo ocurre en flujos corruptos
    /// o truncados; se repite el flujo en monohilo para preservar la precedencia exacta de errores.
    ConPendiente,
}

/// Decodifica varios GOPs en paralelo repartiendo hilos entre ellos y manteniendo el orden exacto
/// de salida y de errores.
fn decodificar_gops_en_paralelo(
    decoder: &mut Decoder,
    annex_b: &[u8],
    gops: &[PlanGop<'_>],
    hilos: usize,
) -> Result<Vec<DecodedFrame>, DecodeError> {
    let muestras_16 = decoder.muestras_16;
    let hilos_por_gop = (hilos / gops.len()).max(1);
    let max_concurrentes = hilos.min(gops.len());
    let mut resultados: Vec<Result<SalidaGop, DecodeError>> = Vec::with_capacity(gops.len());

    // Procesar en tandas de hasta `max_concurrentes` GOPs simultáneos para acotar la RAM pico.
    let ultimo_gop = gops.len().saturating_sub(1);
    for (inicio_tanda, tanda) in gops.chunks(max_concurrentes).enumerate() {
        let base_idx = inicio_tanda * max_concurrentes;
        let mut parciales: Vec<Result<SalidaGop, DecodeError>> = std::thread::scope(|s| {
            let mut manejadores = Vec::with_capacity(tanda.len());
            for (desp, gop) in tanda.iter().enumerate() {
                let es_ultimo = base_idx + desp == ultimo_gop;
                manejadores.push(s.spawn(move || {
                    let mut dec = if muestras_16 {
                        Decoder::con_muestras_de_16_bits().con_hilos(hilos_por_gop)
                    } else {
                        Decoder::new().con_hilos(hilos_por_gop)
                    };
                    if !gop.parametros_previos.is_empty() {
                        let _ = dec.decode(&gop.parametros_previos)?;
                    }
                    let frames = if hilos_por_gop > 1 {
                        decodificar_unidades_con_no_ref(
                            &mut dec,
                            &gop.unidades,
                            hilos_por_gop,
                            es_ultimo,
                        )?
                    } else {
                        decodificar_unidades_monohilo(&mut dec, &gop.unidades, es_ultimo)?
                    };
                    if !es_ultimo && !dec.sin_pendientes_para_no_ref() {
                        Ok(SalidaGop::ConPendiente)
                    } else {
                        Ok(SalidaGop::Completo(frames))
                    }
                }));
            }
            manejadores
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or(Err(DecodeError::Inconsistent("worker thread panicked")))
                })
                .collect()
        });
        resultados.append(&mut parciales);
    }

    let mut salida = Vec::new();
    for res in resultados {
        match res? {
            SalidaGop::Completo(frames) => salida.extend(frames),
            SalidaGop::ConPendiente => return decoder.decode_stream_monohilo(annex_b),
        }
    }
    Ok(salida)
}

/// Recorrido monohilo sobre una lista ya troceada de unidades de acceso.
fn decodificar_unidades_monohilo(
    decoder: &mut Decoder,
    unidades: &[&[u8]],
    es_fin_de_flujo: bool,
) -> Result<Vec<DecodedFrame>, DecodeError> {
    let mut out = Vec::new();
    let mut gop: Vec<(i32, DecodedFrame)> = Vec::new();
    for &au in unidades {
        if au_is_idr(au) {
            decoder.vaciar_cola_dp()?;
            while let Some(frame) = decoder.vaciar() {
                gop.push((decoder.last_poc, frame));
            }
            flush_gop(&mut gop, &mut out);
        }
        let mut siguiente = decoder.decode(au)?;
        while let Some(frame) = siguiente {
            gop.push((decoder.last_poc, frame));
            if decoder.last_has_mmco5 {
                flush_gop(&mut gop, &mut out);
            }
            siguiente = decoder.otra_salida();
        }
    }
    if es_fin_de_flujo {
        decoder.terminar_flujo()?;
    } else {
        decoder.vaciar_cola_dp()?;
    }
    while let Some(frame) = decoder.vaciar() {
        gop.push((decoder.last_poc, frame));
    }
    flush_gop(&mut gop, &mut out);
    Ok(out)
}

/// Decodifica las unidades de acceso de un GOP descargando de forma asíncrona los fotogramas
/// no-referencia elegibles en un grupo de `hilos - 1` trabajadores.
fn decodificar_unidades_con_no_ref(
    decoder: &mut Decoder,
    unidades: &[&[u8]],
    hilos: usize,
    es_fin_de_flujo: bool,
) -> Result<Vec<DecodedFrame>, DecodeError> {
    let n_trabajadores = hilos.saturating_sub(1).max(1);
    let max_en_vuelo = n_trabajadores * TRABAJOS_EN_VUELO_POR_HILO;
    let muestras_16 = decoder.muestras_16;

    let cola = Arc::new((
        Mutex::new(ColaTrabajos {
            pendientes: VecDeque::new(),
            en_vuelo: 0,
            cerrada: false,
        }),
        Condvar::new(),
    ));
    let (tx_res, rx_res) = std::sync::mpsc::channel::<(usize, ResultadoUnidad)>();

    let mut out: Vec<DecodedFrame> = Vec::new();
    let mut gop: Vec<(i32, DecodedFrame)> = Vec::new();
    // Ranuras de resultados del segmento actual (entre fronteras IDR / MMCO 5) en orden exacto de
    // decodificación: `None` indica un trabajo no-ref aún en vuelo.
    let mut ranuras: Vec<Option<ResultadoUnidad>> = Vec::new();
    let mut pendientes_recoger: usize = 0;

    let resultado_global: Result<(), DecodeError> = std::thread::scope(|s| {
        for _ in 0..n_trabajadores {
            let cola_h = Arc::clone(&cola);
            let tx_h = tx_res.clone();
            s.spawn(move || {
                let mut trabajador = if muestras_16 {
                    Decoder::con_muestras_de_16_bits().con_hilos(1)
                } else {
                    Decoder::monohilo()
                };
                loop {
                    let trabajo = {
                        let (lock, cv) = &*cola_h;
                        let Ok(mut guardia) = lock.lock() else {
                            return;
                        };
                        loop {
                            if let Some(t) = guardia.pendientes.pop_front() {
                                break Some(t);
                            }
                            if guardia.cerrada {
                                break None;
                            }
                            guardia = match cv.wait(guardia) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                    };
                    let Some(trabajo) = trabajo else {
                        break;
                    };
                    let res = ejecutar_trabajo_no_ref(
                        &mut trabajador,
                        trabajo.indice_au,
                        trabajo.au,
                        trabajo.sps,
                        trabajo.pps,
                        trabajo.almacenes,
                        trabajo.poc,
                        trabajo.prev_ref_frame_num,
                    );
                    let _ = tx_h.send((trabajo.indice, res));
                    let (lock, cv) = &*cola_h;
                    if let Ok(mut guardia) = lock.lock() {
                        guardia.en_vuelo = guardia.en_vuelo.saturating_sub(1);
                        cv.notify_all();
                    }
                }
            });
        }
        drop(tx_res);

        let drenar_segmento = |decoder: &mut Decoder,
                               ranuras: &mut Vec<Option<ResultadoUnidad>>,
                               pendientes: &mut usize,
                               gop: &mut Vec<(i32, DecodedFrame)>|
         -> Result<(), DecodeError> {
            while *pendientes > 0 {
                let (idx, res) = rx_res
                    .recv()
                    .map_err(|_| DecodeError::Inconsistent("worker channel closed"))?;
                if let Some(slot) = ranuras.get_mut(idx) {
                    *slot = Some(res);
                }
                *pendientes -= 1;
            }
            for res in ranuras.drain(..).flatten() {
                match res? {
                    SalidaTrabajo::Listo(pares) => {
                        for par in pares {
                            gop.push(par);
                        }
                    }
                    SalidaTrabajo::Incompleto(idx_au) => {
                        let mut sig = decoder.decode(unidades[idx_au])?;
                        while let Some(frame) = sig {
                            gop.push((decoder.last_poc, frame));
                            sig = decoder.otra_salida();
                        }
                    }
                }
            }
            Ok(())
        };

        let res_bucle: Result<(), DecodeError> = (|| {
            for (k, &au) in unidades.iter().enumerate() {
                if au_is_idr(au) {
                    drenar_segmento(decoder, &mut ranuras, &mut pendientes_recoger, &mut gop)?;
                    decoder.vaciar_cola_dp()?;
                    while let Some(frame) = decoder.vaciar() {
                        gop.push((decoder.last_poc, frame));
                    }
                    flush_gop(&mut gop, &mut out);
                }

                let siguiente_no_continua = unidades.get(k + 1).map_or(true, |sig| {
                    au_is_idr(sig) || primer_mb_de_au(sig) == Some(0)
                });
                if siguiente_no_continua
                    && decoder.sin_pendientes_para_no_ref()
                    && es_no_ref_descargable(
                        au,
                        &decoder.sps,
                        &decoder.pps,
                        decoder.prev_ref_frame_num,
                    )
                {
                    // Recoger resultados ya listos sin bloquear para mantener baja la latencia.
                    while let Ok((idx, res)) = rx_res.try_recv() {
                        if let Some(slot) = ranuras.get_mut(idx) {
                            *slot = Some(res);
                        }
                        pendientes_recoger -= 1;
                    }
                    // Contrapresión: esperar si hay demasiados trabajos en vuelo.
                    {
                        let (lock, cv) = &*cola;
                        let mut guardia = lock
                            .lock()
                            .map_err(|_| DecodeError::Inconsistent("worker mutex poisoned"))?;
                        while guardia.en_vuelo >= max_en_vuelo {
                            guardia = cv.wait(guardia).map_err(|_| {
                                DecodeError::Inconsistent("worker condvar poisoned")
                            })?;
                        }
                        let indice = ranuras.len();
                        ranuras.push(None);
                        pendientes_recoger += 1;
                        guardia.en_vuelo += 1;
                        guardia.pendientes.push_back(TrabajoNoRef {
                            indice,
                            indice_au: k,
                            au,
                            sps: decoder.sps.clone(),
                            pps: decoder.pps.clone(),
                            almacenes: decoder.almacenes.clone(),
                            poc: decoder.poc.clone(),
                            prev_ref_frame_num: decoder.prev_ref_frame_num,
                        });
                        cv.notify_one();
                    }
                    continue;
                }

                // Unidad de referencia, parámetros o no descargable: decodificar en el hilo principal.
                let mut frames_au = Vec::new();
                let mut siguiente = match decoder.decode(au) {
                    Ok(f) => f,
                    Err(e) => {
                        ranuras.push(Some(Err(e)));
                        return drenar_segmento(
                            decoder,
                            &mut ranuras,
                            &mut pendientes_recoger,
                            &mut gop,
                        );
                    }
                };
                let mut hubo_mmco5 = false;
                while let Some(frame) = siguiente {
                    frames_au.push((decoder.last_poc, frame));
                    if decoder.last_has_mmco5 {
                        hubo_mmco5 = true;
                    }
                    siguiente = decoder.otra_salida();
                }
                ranuras.push(Some(Ok(SalidaTrabajo::Listo(frames_au))));
                if hubo_mmco5 {
                    drenar_segmento(decoder, &mut ranuras, &mut pendientes_recoger, &mut gop)?;
                    flush_gop(&mut gop, &mut out);
                }
            }
            drenar_segmento(decoder, &mut ranuras, &mut pendientes_recoger, &mut gop)
        })();

        // Cerrar la cola SIEMPRE antes de salir de `std::thread::scope` (incluso ante error) para
        // despertar a los trabajadores y evitar cualquier interbloqueo.
        {
            let (lock, cv) = &*cola;
            if let Ok(mut guardia) = lock.lock() {
                guardia.pendientes.clear();
                guardia.cerrada = true;
                cv.notify_all();
            }
        }
        res_bucle
    });

    resultado_global?;
    if es_fin_de_flujo {
        decoder.terminar_flujo()?;
    } else {
        decoder.vaciar_cola_dp()?;
    }
    while let Some(frame) = decoder.vaciar() {
        gop.push((decoder.last_poc, frame));
    }
    flush_gop(&mut gop, &mut out);
    Ok(out)
}

/// Ejecuta la decodificación de una unidad no-referencia en un trabajador reutilizable y libera
/// las referencias del DPB al terminar para permitir reciclar planos en el coordinador.
#[allow(clippy::too_many_arguments)]
fn ejecutar_trabajo_no_ref(
    trabajador: &mut Decoder,
    indice_au: usize,
    au: &[u8],
    sps: BTreeMap<u32, Arc<Sps>>,
    pps: BTreeMap<u32, Arc<Pps>>,
    almacenes: Vec<Almacen>,
    poc: PocState,
    prev_ref_frame_num: u32,
) -> ResultadoUnidad {
    trabajador.cargar_instantanea_no_ref(sps, pps, almacenes, poc, prev_ref_frame_num);
    let mut frames = Vec::new();
    let res = (|| -> Result<bool, DecodeError> {
        let mut siguiente = trabajador.decode(au)?;
        while let Some(frame) = siguiente {
            frames.push((trabajador.last_poc, frame));
            siguiente = trabajador.otra_salida();
        }
        Ok(!trabajador.sin_pendientes_para_no_ref())
    })();
    trabajador.limpiar_instantanea_no_ref();
    let incompleto = res?;
    if incompleto {
        Ok(SalidaTrabajo::Incompleto(indice_au))
    } else {
        Ok(SalidaTrabajo::Listo(frames))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nal_annex_b(ref_idc: u8, tipo: u8, cuerpo: &[u8]) -> Vec<u8> {
        let mut v = vec![0, 0, 0, 1, ((ref_idc & 3) << 5) | (tipo & 0x1f)];
        v.extend_from_slice(cuerpo);
        v
    }

    #[test]
    fn planificar_gops_divide_en_idr_y_arrastra_parametros() {
        let mut au0 = nal_annex_b(3, NAL_SPS, &[1, 2]);
        au0.extend_from_slice(&nal_annex_b(3, NAL_PPS, &[3, 4]));
        au0.extend_from_slice(&nal_annex_b(3, NAL_IDR, &[0x88]));
        let au1 = nal_annex_b(2, NAL_CORTE_NO_IDR, &[0x9a]);
        let au2 = nal_annex_b(3, NAL_IDR, &[0x88]);
        let au3 = nal_annex_b(0, NAL_CORTE_NO_IDR, &[0x9e]);

        let unidades: Vec<&[u8]> = vec![&au0, &au1, &au2, &au3];
        let gops = planificar_gops(&unidades);
        assert_eq!(gops.len(), 2);
        assert!(gops[0].parametros_previos.is_empty());
        assert_eq!(gops[0].unidades.len(), 2);
        assert_eq!(gops[1].unidades.len(), 2);
        // El segundo GOP hereda SPS y PPS del primero.
        let nals_p = split_annex_b(&gops[1].parametros_previos);
        assert_eq!(nals_p.len(), 2);
        assert_eq!(nals_p[0][0] & MASCARA_TIPO_NAL, NAL_SPS);
        assert_eq!(nals_p[1][0] & MASCARA_TIPO_NAL, NAL_PPS);
    }

    #[test]
    fn es_no_ref_descargable_rechaza_idr_ref_y_parametros() {
        let sps = BTreeMap::new();
        let pps = BTreeMap::new();
        assert!(!es_no_ref_descargable(
            &nal_annex_b(3, NAL_IDR, &[0]),
            &sps,
            &pps,
            0
        ));
        assert!(!es_no_ref_descargable(
            &nal_annex_b(2, NAL_CORTE_NO_IDR, &[0]),
            &sps,
            &pps,
            0
        ));
        assert!(!es_no_ref_descargable(
            &nal_annex_b(3, NAL_SPS, &[0]),
            &sps,
            &pps,
            0
        ));
    }
}
