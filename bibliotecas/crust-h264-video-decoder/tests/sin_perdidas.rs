//! Barreras del criterio A de 4:4:4: macrobloques sin pérdidas (`TransformBypassModeFlag`) con
//! `ChromaArrayType` 0, 1 y 2, que High 4:4:4 Predictive permite (UIT-T H.264 08/2024, A.2.7) y que
//! ningún flujo de la UIT cubre.
//!
//! Los seis flujos de `tests/sin_perdidas/` los generó JM 19.0 `lencod` (H.264.2, el codificador de
//! referencia de la UIT) con `ProfileIDC = 244`, `LosslessCoding = 1` y QP 0 en las imágenes I, P y
//! B (`qpprime_y_zero_transform_bypass_flag = 1` y QP′Y = 0 en 8 bits). Son 8 fotogramas de 96×64
//! en orden I-B-P-B-P, con `IntraPeriod = 4` y `Transform8x8Mode = 1`, en 4:0:0, 4:2:0 y 4:2:2 y en
//! CAVLC y CABAC. JM `ldecod` los decodifica idénticos a la entrada. La orden exacta y los
//! registros se obtuvieron con JM 19.0 en Linux.
//!
//! Al ser sin pérdidas, lo esperado es la entrada del codificador, que estas pruebas regeneran con
//! el mismo procedimiento que `lote-d3/gen_yuv.py`: no hace falta ningún YUV de referencia.
//! Ejercitan el DPCM de luma y croma (cláusula 8.5.15 y cláusula 8.5.4 paso 3), `dcY = c` y `dcC = c` (8-319 y
//! 8-323) y el orden del DC 4:2:2 (8-305), además de P y B sin pérdidas.

use crust_h264_video_decoder::{ChromaFormat, Decoder, Frame};

/// Ancho de los flujos en muestras de luma.
const ANCHO: usize = 96;
/// Alto de los flujos en muestras de luma.
const ALTO: usize = 64;
/// Fotogramas de cada flujo.
const FOTOGRAMAS: usize = 8;

/// Generador congruencial de `gen_yuv.py`: `s = (s · 1103515245 + 12345) mod 2^31`, salida `s >> 16`.
struct Ruido(u32);

impl Ruido {
    const SEMILLA: u32 = 12345;
    const MULTIPLICADOR: u32 = 1_103_515_245;
    const INCREMENTO: u32 = 12345;
    const MASCARA: u32 = 0x7FFF_FFFF;
    /// Amplitud del ruido sumado a cada muestra (0 a 4).
    const AMPLITUD: u32 = 5;

    fn siguiente(&mut self) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(Self::MULTIPLICADOR)
            .wrapping_add(Self::INCREMENTO)
            & Self::MASCARA;
        i64::from((self.0 >> 16) % Self::AMPLITUD)
    }
}

/// Un plano de entrada de `ancho × alto` del fotograma `t`, con la constante `k` del plano (1 para
/// Y, 2 para Cb y 3 para Cr): franjas verticales arriba a la izquierda, franjas horizontales arriba
/// a la derecha y un gradiente abajo, todo desplazado `t` muestras hacia la derecha y hacia abajo.
fn plano(ancho: usize, alto: usize, t: i64, k: i64, ruido: &mut Ruido) -> Vec<u8> {
    let mut datos = Vec::with_capacity(ancho * alto);
    for y in 0..alto {
        for x in 0..ancho {
            #[allow(clippy::cast_possible_wrap)]
            let (xs, ys) = (x as i64 - t, y as i64 - t);
            let base = if y < alto / 2 && x < ancho / 2 {
                40 + (xs * k * 7).rem_euclid(160)
            } else if y < alto / 2 {
                40 + (ys * k * 5).rem_euclid(160)
            } else {
                30 + (xs * 2 + ys * 3 * k).rem_euclid(150)
            };
            let v = (base + ruido.siguiente()).clamp(0, i64::from(u8::MAX));
            datos.push(u8::try_from(v).expect("muestra de 8 bits"));
        }
    }
    datos
}

/// Planos de entrada `(Y, Cb, Cr)` de cada fotograma; en 4:0:0, Cb y Cr vacíos.
fn entrada(formato: ChromaFormat) -> Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let mut ruido = Ruido(Ruido::SEMILLA);
    (0..FOTOGRAMAS)
        .map(|t| {
            #[allow(clippy::cast_possible_wrap)]
            let t = t as i64;
            let y = plano(ANCHO, ALTO, t, 1, &mut ruido);
            match formato.subsampling() {
                Some((sw, sh)) => {
                    let cb = plano(ANCHO / sw, ALTO / sh, t, 2, &mut ruido);
                    let cr = plano(ANCHO / sw, ALTO / sh, t, 3, &mut ruido);
                    (y, cb, cr)
                }
                None => (y, Vec::new(), Vec::new()),
            }
        })
        .collect()
}

/// Decodifica `flujo` por la ruta de 8 bits y por la de 16, y exige que cada fotograma sea
/// exactamente la entrada del codificador.
fn exigir_sin_perdidas(flujo: &[u8], formato: ChromaFormat) {
    let esperado = entrada(formato);
    let f8: Vec<Frame<u8>> = Decoder::new()
        .decode_stream(flujo)
        .expect("decodificar flujo sin pérdidas")
        .into_iter()
        .map(|img| img.as_bits8().expect("fotograma de 8 bits").clone())
        .collect();
    let f16: Vec<Frame<u16>> = Decoder::con_muestras_de_16_bits()
        .decode_stream(flujo)
        .expect("decodificar flujo sin pérdidas por la ruta de 16 bits")
        .into_iter()
        .map(|img| img.as_bits16().expect("fotograma de 16 bits").clone())
        .collect();
    assert_eq!(f8.len(), FOTOGRAMAS, "fotogramas de 8 bits");
    assert_eq!(f16.len(), FOTOGRAMAS, "fotogramas de 16 bits");
    for (t, ((a, b), (y, cb, cr))) in f8.iter().zip(&f16).zip(&esperado).enumerate() {
        assert_eq!(a.chroma_format, formato, "formato del fotograma {t}");
        assert_eq!(
            (a.width, a.height),
            (ANCHO, ALTO),
            "tamaño del fotograma {t}"
        );
        assert!(a.y == *y, "luma del fotograma {t} distinta de la entrada");
        if formato != ChromaFormat::Monochrome {
            assert!(a.u == *cb, "Cb del fotograma {t} distinta de la entrada");
            assert!(a.v == *cr, "Cr del fotograma {t} distinta de la entrada");
        }
        let ancho16: Vec<u16> = a.y.iter().copied().map(u16::from).collect();
        assert!(b.y == ancho16, "luma u8/u16 del fotograma {t}");
        let (u16s, v16s): (Vec<u16>, Vec<u16>) = (
            a.u.iter().copied().map(u16::from).collect(),
            a.v.iter().copied().map(u16::from).collect(),
        );
        assert!(b.u == u16s && b.v == v16s, "croma u8/u16 del fotograma {t}");
    }
}

#[test]
fn sin_perdidas_400_cavlc() {
    exigir_sin_perdidas(
        include_bytes!("sin_perdidas/f0-e0.264"),
        ChromaFormat::Monochrome,
    );
}

#[test]
fn sin_perdidas_400_cabac() {
    exigir_sin_perdidas(
        include_bytes!("sin_perdidas/f0-e1.264"),
        ChromaFormat::Monochrome,
    );
}

#[test]
fn sin_perdidas_420_cavlc() {
    exigir_sin_perdidas(
        include_bytes!("sin_perdidas/f1-e0.264"),
        ChromaFormat::Yuv420,
    );
}

#[test]
fn sin_perdidas_420_cabac() {
    exigir_sin_perdidas(
        include_bytes!("sin_perdidas/f1-e1.264"),
        ChromaFormat::Yuv420,
    );
}

#[test]
fn sin_perdidas_422_cavlc() {
    exigir_sin_perdidas(
        include_bytes!("sin_perdidas/f2-e0.264"),
        ChromaFormat::Yuv422,
    );
}

#[test]
fn sin_perdidas_422_cabac() {
    exigir_sin_perdidas(
        include_bytes!("sin_perdidas/f2-e1.264"),
        ChromaFormat::Yuv422,
    );
}
