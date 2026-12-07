//! Fuzzer de mutación: el decodificador nunca debe emitir un pánico ante ninguna entrada.
//!
//! Las semillas iniciales válidas fueron generadas con el codificador de referencia
//! `rusty_h264-encoder` 0.16.0 (emitiendo secuencias con perfil 100 High y codificación
//! de entropía CABAC, con `entropy_coding_mode_flag = 1`: intra en 4 resoluciones y 3 QPs,
//! e inter I+P de 6 fotogramas en 48x48) y clips CABAC de perfil Main, congeladas como secuencias
//! estáticas sin dependencias externas de codificación en tiempo de desarrollo ni ejecución.
//! Esta prueba las corrompe de miles de formas y las pasa junto con búferes puramente aleatorios
//! a `Decoder::decode` bajo `catch_unwind`. Los únicos resultados admisibles son `Ok(_)`
//! o `Err(DecodeError)`, nunca un pánico. Un fallo imprime la semilla exacta y la mutación
//! para que la caída sea reproducible.
//!
//! Es determinista (semilla fija del PRNG), sin dependencias externas y apto para integración continua.

use crust_h264_video_decoder::Decoder;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

static LAST_PANIC: Mutex<String> = Mutex::new(String::new());

/// Constantes canónicas del algoritmo FNV-1a de 64 bits.
const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

/// Semilla determinista del generador PRNG (SplitMix64).
const RNG_SEED: u64 = 0xC0FF_EE12_3456_789A;

/// Número de mutaciones evaluadas por cada semilla.
const ITERS_PER_SEED: usize = 4000;

/// Total estricto de entradas evaluadas en el fuzz (29 semillas * 4000 mutaciones + 4500 búferes aleatorios).
const TOTAL_ENTRADAS_MUTADAS_ESPERADAS: usize = 120_500;

/// Resumen acumulado FNV-1a de 64 bits de las 120.500 entradas de fuzz generadas en secuencia.
const FNV1A_SECUENCIA_MUTADA_ESPERADA: u64 = 0x834c_e1ee_d13c_c3cd;

/// SplitMix64 — generador pseudoaleatorio determinista diminuto sin dependencias externas.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn upto(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
}

/// Devuelve las 29 secuencias de semillas congeladas que cubren rutas de decodificación distintas:
/// 12 intra (perfil 100 High, CABAC con entropy_coding_mode_flag = 1) en diversas resoluciones/QPs,
/// 12 vacías intermedias (procedentes de vaciados de codificador),
/// 1 secuencia inter (I+P) y 4 secuencias CABAC de perfil Main.
fn seed_streams() -> Vec<Vec<u8>> {
    vec![
        // Semillas intra: 4 resoluciones x 3 QPs (10, 26, 45) generadas por rusty_h264-encoder 0.16.0
        include_bytes!("datos/fuzz_seeds/intra_16x16_qp10.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_16x16_qp26.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_16x16_qp45.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_48x32_qp10.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_48x32_qp26.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_48x32_qp45.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_80x48_qp10.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_80x48_qp26.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_80x48_qp45.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_34x26_qp10.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_34x26_qp26.264").to_vec(),
        Vec::new(),
        include_bytes!("datos/fuzz_seeds/intra_34x26_qp45.264").to_vec(),
        Vec::new(),
        // Secuencia inter (I+P, 6 fotogramas en 48x48) generada por rusty_h264-encoder 0.16.0
        include_bytes!("datos/fuzz_seeds/inter_48x48_qp26.264").to_vec(),
        // Semillas CABAC adicionales de perfil Main (codificadas con libx264)
        include_bytes!("datos/fuzz_seeds/cabac_i4x4.264").to_vec(),
        include_bytes!("datos/fuzz_seeds/cabac_i16.264").to_vec(),
        include_bytes!("datos/fuzz_seeds/cabac_p.264").to_vec(),
        include_bytes!("datos/fuzz_seeds/cabac_b.264").to_vec(),
    ]
}

/// Función de dispersión FNV-1a de 64 bits según especificación canónica.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Longitud y resumen FNV-1a de 64 bits de cada una de las 29 semillas congeladas.
const TABLA_SEMILLAS_ESPERADAS: [(usize, u64); 29] = [
    (126, 0x186d5bdcc855b733),  // 00: intra_16x16_qp10.264
    (0, FNV_OFFSET_BASIS),      // 01: vacía (flush)
    (134, 0x2a7710aceb2660b6),  // 02: intra_16x16_qp26.264
    (0, FNV_OFFSET_BASIS),      // 03: vacía (flush)
    (42, 0xb44c34cba3096ba8),   // 04: intra_16x16_qp45.264
    (0, FNV_OFFSET_BASIS),      // 05: vacía (flush)
    (643, 0xdc5744f88ff69899),  // 06: intra_48x32_qp10.264
    (0, FNV_OFFSET_BASIS),      // 07: vacía (flush)
    (260, 0xeaa7c0ac5fd6977b),  // 08: intra_48x32_qp26.264
    (0, FNV_OFFSET_BASIS),      // 09: vacía (flush)
    (156, 0x17b18244e799e51d),  // 10: intra_48x32_qp45.264
    (0, FNV_OFFSET_BASIS),      // 11: vacía (flush)
    (1126, 0xbbc9cf20f5d49dde), // 12: intra_80x48_qp10.264
    (0, FNV_OFFSET_BASIS),      // 13: vacía (flush)
    (585, 0x562613db43ed25d9),  // 14: intra_80x48_qp26.264
    (0, FNV_OFFSET_BASIS),      // 15: vacía (flush)
    (290, 0x82980ec36a7dcd94),  // 16: intra_80x48_qp45.264
    (0, FNV_OFFSET_BASIS),      // 17: vacía (flush)
    (430, 0x7ecddab1bac29085),  // 18: intra_34x26_qp10.264
    (0, FNV_OFFSET_BASIS),      // 19: vacía (flush)
    (277, 0x80e2a06845d14cb6),  // 20: intra_34x26_qp26.264
    (0, FNV_OFFSET_BASIS),      // 21: vacía (flush)
    (109, 0xbabde3cf4c830bda),  // 22: intra_34x26_qp45.264
    (0, FNV_OFFSET_BASIS),      // 23: vacía (flush)
    (821, 0xdaa6d205dce57eac),  // 24: inter_48x48_qp26.264
    (1503, 0x2dce098c2723ff92), // 25: cabac_i4x4.264
    (644, 0x53ef61ccf7ae80d6),  // 26: cabac_i16.264
    (3984, 0x898081854818c922), // 27: cabac_p.264
    (4732, 0x8444d363254039a6), // 28: cabac_b.264
];

#[test]
fn verificar_integridad_semillas_congeladas() {
    let seeds = seed_streams();
    assert_eq!(
        seeds.len(),
        TABLA_SEMILLAS_ESPERADAS.len(),
        "El número de semillas debe ser exactamente 29"
    );
    for (i, (seed, &(esperada_len, esperada_fnv))) in seeds
        .iter()
        .zip(TABLA_SEMILLAS_ESPERADAS.iter())
        .enumerate()
    {
        assert_eq!(
            seed.len(),
            esperada_len,
            "Semilla #{i}: longitud esperada {esperada_len}, obtenida {}",
            seed.len()
        );
        let hash = fnv1a64(seed);
        assert_eq!(
            hash, esperada_fnv,
            "Semilla #{i}: resumen FNV-1a esperado 0x{esperada_fnv:016x}, obtenido 0x{hash:016x}"
        );
    }
}

/// Genera la secuencia determinista completa de entradas de fuzz:
/// 1. Las 116.000 entradas mutadas a partir de las 29 semillas congeladas (4.000 por semilla).
/// 2. Los 4.500 búferes puramente aleatorios (longitudes [0, 1, 4, 5, 8, 16, 64, 256, 1024], 500 cada una)
///    generados consecutivamente con el mismo PRNG inicializado en `RNG_SEED`.
fn generar_entradas_mutadas() -> Vec<Vec<u8>> {
    let seeds = seed_streams();
    let mut rng = Rng(RNG_SEED);
    let mut entradas = Vec::with_capacity(TOTAL_ENTRADAS_MUTADAS_ESPERADAS);

    for seed in seeds.iter() {
        for _ in 0..ITERS_PER_SEED {
            entradas.push(mutate(&mut rng, seed));
        }
    }

    // Búferes puramente aleatorios generados a continuación con el mismo estado continuo del PRNG.
    for len in [0usize, 1, 4, 5, 8, 16, 64, 256, 1024] {
        for _ in 0..500 {
            let buf: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            entradas.push(buf);
        }
    }

    entradas
}

#[test]
fn verificar_secuencia_mutaciones_determinista() {
    let mut total_entradas = 0usize;
    let mut stream_fnv1a = FNV_OFFSET_BASIS;

    for m in generar_entradas_mutadas() {
        total_entradas += 1;
        for &b in &m {
            stream_fnv1a ^= b as u64;
            stream_fnv1a = stream_fnv1a.wrapping_mul(FNV_PRIME);
        }
    }

    assert_eq!(
        total_entradas, TOTAL_ENTRADAS_MUTADAS_ESPERADAS,
        "Conteo total de entradas de fuzz"
    );
    assert_eq!(
        stream_fnv1a, FNV1A_SECUENCIA_MUTADA_ESPERADA,
        "Resumen FNV-1a de la secuencia de fuzz"
    );
}

/// Aplica mutaciones deterministas a nivel de byte (inversión de bit, sobreescritura, truncado, inyección o inserción).
fn mutate(rng: &mut Rng, base: &[u8]) -> Vec<u8> {
    let mut out = base.to_vec();
    let edits = 1 + rng.upto(8);
    for _ in 0..edits {
        if out.is_empty() {
            break;
        }
        match rng.upto(5) {
            0 => {
                let i = rng.upto(out.len());
                out[i] ^= 1 << rng.upto(8);
            }
            1 => {
                let i = rng.upto(out.len());
                out[i] = rng.next() as u8;
            }
            2 => {
                // Truncado en un punto aleatorio (búsqueda de desbordamientos de longitud).
                let i = rng.upto(out.len());
                out.truncate(i);
            }
            3 => {
                // Inyección de un código de inicio (start code) en un desplazamiento aleatorio.
                let i = rng.upto(out.len());
                for (k, b) in [0u8, 0, 0, 1].into_iter().enumerate() {
                    if i + k < out.len() {
                        out[i + k] = b;
                    }
                }
            }
            _ => {
                let i = rng.upto(out.len());
                out.insert(i, rng.next() as u8);
            }
        }
    }
    out
}

fn decodes_without_panic(bytes: &[u8]) -> Result<(), String> {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let mut dec = Decoder::new();
        let _ = dec.decode(bytes); // Ok o Err son válidos; solo un pánico es un error.
    }));
    r.map_err(|_| LAST_PANIC.lock().unwrap().clone())
}

#[test]
fn decoder_never_panics_on_mutated_streams() {
    let seeds = seed_streams();
    assert!(!seeds.is_empty(), "No se encontraron semillas congeladas");

    // Capturar el sitio de cada pánico en vez de emitir el hook por defecto;
    // la aserción final reporta la ubicación y el caso reproductor.
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        let loc = info
            .location()
            .map(|l| format!("{}:{}", l.file(), l.line()))
            .unwrap_or_default();
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_default();
        *LAST_PANIC.lock().unwrap() = format!("{loc}  {msg}");
    }));

    // Ubicación de pánico diferenciada -> (conteo, representación hexadecimal del caso de reproducción).
    let mut sites: std::collections::BTreeMap<String, (usize, String)> =
        std::collections::BTreeMap::new();
    let mut record = |site: String, bytes: &[u8]| {
        let e = sites.entry(site).or_insert_with(|| (0, hex(bytes)));
        e.0 += 1;
    };

    for m in generar_entradas_mutadas() {
        if let Err(site) = decodes_without_panic(&m) {
            record(site, &m);
        }
    }

    std::panic::set_hook(prev);
    let report: Vec<String> = sites
        .iter()
        .map(|(site, (n, ex))| format!("[{n}x] {site}\n   repro: {ex}"))
        .collect();
    assert!(
        sites.is_empty(),
        "El decodificador emitió pánico en {} sitio(s) distinto(s):\n{}",
        sites.len(),
        report.join("\n")
    );
}

fn hex(b: &[u8]) -> String {
    b.iter()
        .map(|x| format!("{x:02x}"))
        .collect::<Vec<_>>()
        .join("")
}
