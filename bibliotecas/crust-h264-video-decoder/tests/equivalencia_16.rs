//! Barrera de la ruta u16: la ruta de muestras `u16` da las mismas muestras que la de `u8` con 8 bits.
//!
//! Cada flujo de prueba del paquete (`tests/datos/fuzz_seeds`, `tests/datos/cabac_data` y
//! `tests/datos/cortes_data`: intra, P y B, CAVLC y CABAC, `I_PCM`, varios cortes y el filtro de
//! desbloqueo con sus desplazamientos) se decodifica con [`Decoder::new`] y con
//! [`Decoder::con_muestras_de_16_bits`]. Las dos salidas tienen que coincidir imagen a imagen y
//! muestra a muestra, con la misma geometría, formato y profundidad, y los errores tienen que ser
//! los mismos.

use crust_h264_video_decoder::{DecodeError, DecodedFrame, Decoder, Frame};
use std::path::{Path, PathBuf};

/// Carpetas de flujos de prueba, relativas a la raíz del paquete.
const CARPETAS: [&str; 3] = [
    "tests/datos/fuzz_seeds",
    "tests/datos/cabac_data",
    "tests/datos/cortes_data",
];
/// Extensión de los flujos Annex B.
const EXTENSION: &str = "264";
/// Mínimo de flujos que tiene que encontrar la prueba (17 + 3 + 5 cuando se escribió): si faltan, la
/// barrera no está midiendo lo que dice.
const FLUJOS_MINIMOS: usize = 25;
/// Profundidad de las muestras de todos esos flujos.
const OCHO_BITS: u8 = 8;

fn raiz() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn flujos() -> Vec<PathBuf> {
    let mut rutas: Vec<PathBuf> = CARPETAS
        .iter()
        .flat_map(|c| std::fs::read_dir(raiz().join(c)).expect("carpeta de flujos"))
        .map(|e| e.expect("entrada").path())
        .filter(|p| p.extension().is_some_and(|e| e == EXTENSION))
        .collect();
    rutas.sort();
    rutas
}

fn de_8(f: DecodedFrame) -> Frame<u8> {
    f.into_bits8().expect("la ruta u8 devuelve Bits8")
}

fn de_16(f: DecodedFrame) -> Frame<u16> {
    match f {
        DecodedFrame::Bits16(f) => f,
        DecodedFrame::Bits8(_) => panic!("la ruta u16 devuelve Bits16"),
    }
}

fn iguales(ruta: &Path, n: usize, a: &Frame<u8>, b: &Frame<u16>) {
    let donde = format!("{} imagen {n}", ruta.display());
    assert_eq!((a.width, a.height), (b.width, b.height), "{donde}: tamaño");
    assert_eq!(a.chroma_format, b.chroma_format, "{donde}: formato");
    assert_eq!(
        (a.bit_depth_luma, a.bit_depth_chroma),
        (OCHO_BITS, OCHO_BITS),
        "{donde}"
    );
    assert_eq!(
        (b.bit_depth_luma, b.bit_depth_chroma),
        (OCHO_BITS, OCHO_BITS),
        "{donde}"
    );
    for (nombre, p8, p16) in [("y", &a.y, &b.y), ("u", &a.u, &b.u), ("v", &a.v, &b.v)] {
        assert_eq!(p8.len(), p16.len(), "{donde}: tamaño de {nombre}");
        if let Some(i) = p8
            .iter()
            .zip(p16.iter())
            .position(|(&m8, &m16)| u16::from(m8) != m16)
        {
            panic!(
                "{donde}: {nombre}[{i}] = {} con u8 y {} con u16",
                p8[i], p16[i]
            );
        }
    }
}

type Salida = Result<Vec<DecodedFrame>, DecodeError>;

#[test]
fn las_dos_rutas_dan_las_mismas_muestras_con_8_bits() {
    let rutas = flujos();
    assert!(
        rutas.len() >= FLUJOS_MINIMOS,
        "solo {} flujos de prueba",
        rutas.len()
    );
    let mut imagenes = 0;
    for ruta in &rutas {
        let datos = std::fs::read(ruta).expect("leer flujo");
        let a: Salida = Decoder::new().decode_stream(&datos);
        let b: Salida = Decoder::con_muestras_de_16_bits().decode_stream(&datos);
        match (a, b) {
            (Ok(a), Ok(b)) => {
                assert_eq!(a.len(), b.len(), "{}: imágenes", ruta.display());
                for (n, (a, b)) in a.into_iter().zip(b).enumerate() {
                    iguales(ruta, n, &de_8(a), &de_16(b));
                    imagenes += 1;
                }
            }
            (Err(a), Err(b)) => assert_eq!(a, b, "{}: error", ruta.display()),
            (a, b) => panic!(
                "{}: u8 {:?} y u16 {:?}",
                ruta.display(),
                a.map(|v| v.len()),
                b.map(|v| v.len())
            ),
        }
    }
    assert!(
        imagenes > rutas.len(),
        "solo {imagenes} imágenes comparadas"
    );
}
