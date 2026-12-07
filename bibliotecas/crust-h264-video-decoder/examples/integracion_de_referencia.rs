//! Integración de referencia de crust-h264-video-decoder: la forma única de conectar el
//! decodificador en un programa.
//!
//! El módulo `decodificacion_h264` es el que los programas copian tal cual. Es el único que llama
//! a `Decoder`, `split_access_units`, `au_is_idr` y `OrdenPresentacionH264`; el resto del programa
//! solo ve los fotogramas (`DecodedFrame`) y los errores (`DecodeError`).
//!
//! Al ejecutarlo con `cargo run --example integracion_de_referencia -- <flujo.264>` decodifica el
//! flujo Annex B de ese archivo unidad a unidad, como haría un reproductor, y escribe una línea por
//! fotograma, en orden de presentación, con su tamaño, su formato de croma y su profundidad, después
//! de una línea con los fotogramas que da el flujo decodificado entero. Sin
//! argumento decodifica un flujo de prueba pequeño que lleva incrustado. Si la decodificación
//! falla, escribe el error y termina con código 1.

/// El único módulo que conecta el decodificador. Se copia tal cual en el programa.
mod decodificacion_h264 {
    use crust_h264_video_decoder::{
        au_is_idr, split_access_units, DecodeError, DecodedFrame, Decoder, OrdenPresentacionH264,
    };

    /// `level_idc` que se usa cuando el programa no conoce el nivel del flujo: el 5.1, que admite
    /// el búfer de imágenes más grande a cualquier tamaño (UIT-T H.264, tabla A-1). Con un nivel
    /// menor que el del flujo, las imágenes salen antes de tiempo y pueden salir desordenadas.
    pub const NIVEL_POR_DEFECTO: u8 = 51;

    /// Decodifica un flujo Annex B entero, que ya está en memoria, y devuelve sus fotogramas en
    /// orden de presentación.
    ///
    /// # Errors
    /// El [`DecodeError`] de la primera unidad de acceso que no se puede decodificar, o
    /// [`DecodeError::Truncated`] si la última imagen se queda sin todos sus macrobloques.
    pub fn decodificar_flujo(flujo: &[u8]) -> Result<Vec<DecodedFrame>, DecodeError> {
        Decoder::new().decode_stream(flujo)
    }

    /// Decodifica un flujo Annex B unidad de acceso a unidad de acceso, como un reproductor que lo
    /// recibe poco a poco, y entrega cada fotograma a `presentar` en orden de presentación. Como
    /// mucho retiene las imágenes que caben en el búfer del nivel `nivel` (`level_idc`).
    ///
    /// Sigue los pasos que exige el decodificador: antes de una unidad IDR saca el campo que
    /// esperaba pareja (`vaciar`), tras cada unidad recoge todas sus imágenes (`otra_salida`) y al
    /// acabar llama a `terminar_flujo` y vacía lo pendiente.
    ///
    /// # Errors
    /// El [`DecodeError`] de la primera unidad que falla o el de `terminar_flujo`. Los fotogramas
    /// entregados antes del error ya han llegado a `presentar`.
    pub fn decodificar_por_unidades<F>(
        flujo: &[u8],
        nivel: u8,
        mut presentar: F,
    ) -> Result<(), DecodeError>
    where
        F: FnMut(DecodedFrame),
    {
        let mut decodificador = Decoder::new();
        let mut orden = OrdenPresentacionH264::new(nivel);
        for unidad in split_access_units(flujo) {
            let es_idr = au_is_idr(unidad);
            if es_idr {
                sacar_pendientes(&mut decodificador, &mut orden, &mut presentar);
            }
            orden
                .empezar_unidad(es_idr)
                .into_iter()
                .for_each(&mut presentar);
            let mut siguiente = decodificador.decode(unidad)?;
            while let Some(imagen) = siguiente {
                entrar(&decodificador, &mut orden, imagen, &mut presentar);
                siguiente = decodificador.otra_salida();
            }
        }
        decodificador.terminar_flujo()?;
        sacar_pendientes(&mut decodificador, &mut orden, &mut presentar);
        orden.vaciar().into_iter().for_each(presentar);
        Ok(())
    }

    /// Saca las imágenes que el decodificador aún retenía (un campo sin pareja, una imagen
    /// partida) y las pasa por el orden de presentación.
    fn sacar_pendientes<F: FnMut(DecodedFrame)>(
        decodificador: &mut Decoder,
        orden: &mut OrdenPresentacionH264<DecodedFrame>,
        presentar: &mut F,
    ) {
        while let Some(imagen) = decodificador.vaciar() {
            entrar(decodificador, orden, imagen, presentar);
        }
    }

    /// Mete una imagen recién decodificada en el orden de presentación, con el POC y la MMCO 5 que
    /// el decodificador da para ella, y presenta las que ya pueden salir.
    fn entrar<F: FnMut(DecodedFrame)>(
        decodificador: &Decoder,
        orden: &mut OrdenPresentacionH264<DecodedFrame>,
        imagen: DecodedFrame,
        presentar: &mut F,
    ) {
        let tamano = (imagen.width(), imagen.height());
        let listas = orden.entrar(
            imagen,
            tamano,
            decodificador.last_poc(),
            decodificador.last_has_mmco5(),
        );
        listas.into_iter().for_each(presentar);
    }
}

use crust_h264_video_decoder::DecodedFrame;
use std::process::ExitCode;

/// Flujo de prueba que se decodifica cuando no se da ningún archivo: 48×32, intra, 8 bits.
const FLUJO_DE_MUESTRA: &[u8] = include_bytes!("../tests/datos/fuzz_seeds/intra_48x32_qp26.264");

/// Línea que describe un fotograma: tamaño, formato de croma y profundidades.
fn describir(numero: usize, fotograma: &DecodedFrame) -> String {
    let (luma, croma) = fotograma.bit_depths();
    format!(
        "fotograma {numero}: {}x{}, {:?}, {luma} y {croma} bits",
        fotograma.width(),
        fotograma.height(),
        fotograma.chroma_format()
    )
}

fn main() -> ExitCode {
    let leido = std::env::args().nth(1).map(std::fs::read);
    let flujo = match leido {
        Some(Ok(bytes)) => bytes,
        Some(Err(error)) => {
            eprintln!("no se puede leer el flujo: {error}");
            return ExitCode::FAILURE;
        }
        None => FLUJO_DE_MUESTRA.to_vec(),
    };
    // Primero el flujo entero, que da todas las imágenes de una vez; después, unidad a unidad.
    match decodificacion_h264::decodificar_flujo(&flujo) {
        Ok(fotogramas) => println!("flujo entero: {} fotogramas", fotogramas.len()),
        Err(error) => {
            eprintln!("la decodificación falló: {error}");
            return ExitCode::FAILURE;
        }
    }
    let mut numero = 0;
    let resultado = decodificacion_h264::decodificar_por_unidades(
        &flujo,
        decodificacion_h264::NIVEL_POR_DEFECTO,
        |fotograma| {
            println!("{}", describir(numero, &fotograma));
            numero += 1;
        },
    );
    match resultado {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("la decodificación falló: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Las pruebas mínimas que todo programa que usa la biblioteca repite (N10 de la norma), con los
/// flujos de prueba de la propia biblioteca y sin tocar el disco ni la red.
#[cfg(test)]
mod pruebas {
    use super::decodificacion_h264::{
        decodificar_flujo, decodificar_por_unidades, NIVEL_POR_DEFECTO,
    };
    use crust_h264_video_decoder::{ChromaFormat, DecodedFrame};

    /// Flujos de prueba con imágenes intra, P y B, en CAVLC y en CABAC, y con varios cortes por
    /// imagen y listas reordenadas.
    const FLUJOS: [&[u8]; 6] = [
        include_bytes!("../tests/datos/fuzz_seeds/intra_48x32_qp26.264"),
        include_bytes!("../tests/datos/fuzz_seeds/inter_48x48_qp26.264"),
        include_bytes!("../tests/datos/fuzz_seeds/cabac_p.264"),
        include_bytes!("../tests/datos/fuzz_seeds/cabac_b.264"),
        include_bytes!("../tests/datos/cortes_data/mslice_reorden.264"),
        include_bytes!("../tests/datos/cortes_data/mslice_reorden_cabac.264"),
    ];

    /// Menor `level_idc` de la norma (el nivel 1b): el búfer de presentación más pequeño.
    const NIVEL_MINIMO: u8 = 9;

    /// Una NAL de corte IDR sin SPS ni PPS delante: ningún decodificador puede interpretarla.
    const CORTE_SIN_PARAMETROS: [u8; 8] = [0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00];

    /// Los fotogramas de `flujo` decodificados unidad a unidad, con el nivel `nivel`.
    fn por_unidades(flujo: &[u8], nivel: u8) -> Vec<DecodedFrame> {
        let mut fotogramas = Vec::new();
        let resultado = decodificar_por_unidades(flujo, nivel, |f| fotogramas.push(f));
        assert_eq!(resultado, Ok(()), "el flujo de prueba se decodifica");
        fotogramas
    }

    /// N10.1: un flujo completo da todos sus fotogramas, con su tamaño, su formato y su
    /// profundidad.
    #[test]
    fn n10_1_un_flujo_completo_da_sus_fotogramas() {
        let fotogramas = decodificar_flujo(FLUJOS[0]).expect("el flujo de prueba se decodifica");
        assert!(!fotogramas.is_empty());
        for fotograma in &fotogramas {
            assert_eq!((fotograma.width(), fotograma.height()), (48, 32));
            assert_eq!(fotograma.chroma_format(), ChromaFormat::Yuv420);
            assert_eq!(fotograma.bit_depths(), (8, 8));
        }
    }

    /// N10.2: decodificar unidad a unidad da los mismos fotogramas, en el mismo orden, que
    /// decodificar el flujo entero.
    #[test]
    fn n10_2_por_unidades_da_lo_mismo_que_el_flujo_entero() {
        for (indice, flujo) in FLUJOS.iter().enumerate() {
            let entero = decodificar_flujo(flujo).expect("el flujo de prueba se decodifica");
            let por_partes = por_unidades(flujo, NIVEL_POR_DEFECTO);
            assert_eq!(por_partes, entero, "flujo {indice}");
        }
    }

    /// N10.3: un flujo que no se puede decodificar da un error, nunca un pánico ni un resultado
    /// vacío que lo oculte.
    #[test]
    fn n10_3_un_flujo_invalido_da_error_sin_panico() {
        assert!(decodificar_flujo(&CORTE_SIN_PARAMETROS).is_err());
        let mut presentados = 0;
        let resultado = decodificar_por_unidades(&CORTE_SIN_PARAMETROS, NIVEL_POR_DEFECTO, |_| {
            presentados += 1;
        });
        assert!(resultado.is_err());
        assert_eq!(presentados, 0);
    }

    /// N10.4: un flujo vacío no da fotogramas ni errores.
    #[test]
    fn n10_4_un_flujo_vacio_no_da_fotogramas() {
        assert_eq!(decodificar_flujo(&[]), Ok(Vec::new()));
        assert!(por_unidades(&[], NIVEL_POR_DEFECTO).is_empty());
    }

    /// N10.5: con el búfer de presentación más pequeño no se pierde ninguna imagen: solo salen
    /// antes.
    #[test]
    fn n10_5_un_nivel_pequeno_no_pierde_imagenes() {
        for (indice, flujo) in FLUJOS.iter().enumerate() {
            let entero = decodificar_flujo(flujo).expect("el flujo de prueba se decodifica");
            let pequeno = por_unidades(flujo, NIVEL_MINIMO);
            assert_eq!(pequeno.len(), entero.len(), "flujo {indice}");
        }
    }
}
