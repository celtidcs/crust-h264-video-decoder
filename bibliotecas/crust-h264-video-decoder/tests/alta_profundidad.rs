//! Barreras sintéticas de alta profundidad, de 9 a 14 bits (UIT-T H.264 08/2024).
//!
//! La batería oficial de conformidad de 10 bits solo recorre 4:2:0 simétrico 10/10 con QP fijo
//! (`QPY` 21/24), sin `I_PCM`, sin `mb_qp_delta`, sin ponderación explícita y sin escapes largos.
//! Estas barreras cubren cada pieza de los criterios (b), (d), (e), (f), (f'), (g), (h), (i),
//! (i') y (l), además de la puerta del bypass (añadido 1), `o0 + o1` impar (añadido 2) y `QP′ > 51`
//! hasta 87 a 14 bits (añadido 3), en CAVLC y en CABAC, comparando todas las muestras contra los
//! valores derivados directamente de la norma UIT-T H.264 (08/2024).

#[path = "comun/cabac.rs"]
mod cabac;
#[path = "alta_profundidad/flujos.rs"]
mod flujos;

use cabac::{Codificador, MODELO_I};
use crust_h264_video_decoder::cabac_test::Cabac;
use crust_h264_video_decoder::{ChromaFormat, DecodeError, Decoder, Frame};
use flujos::{
    Entropia, EscaladoSps, LADO_MB_CROMA, LADO_MB_LUMA, NIVEL_CABAC_GRANDE, NIVEL_CABAC_PREFIJO_21,
    NIVEL_CAVLC_LP16, NIVEL_CAVLC_LP18, NIVEL_CAVLC_LP25, NIVEL_CAVLC_SOBRE_COTA,
    NIVEL_MINIMO_CONFORME,
};

/// Motivo de rechazo de alta profundidad (`params.rs`) antes de admitirla.
const RECHAZO_ALTA_PROFUNDIDAD: &str = "bit depth > 8";

/// Decodifica un flujo de alta profundidad y extrae todos los fotogramas como [`Frame<u16>`].
fn decodificar_16(flujo: &[u8]) -> Vec<Frame<u16>> {
    Decoder::new()
        .decode_stream(flujo)
        .expect("decodificar flujo de alta profundidad")
        .into_iter()
        .map(|img| {
            img.as_bits16()
                .expect("se esperaba DecodedFrame::Bits16")
                .clone()
        })
        .collect()
}

/// Comprueba dimensiones, formato, profundidades y cada muestra de los tres planos de `img`.
fn exigir_muestras_420(
    img: &Frame<u16>,
    ancho_mbs: usize,
    bits_luma: u8,
    bits_croma: u8,
    y_esp: impl Fn(usize, usize) -> u16,
    u_esp: impl Fn(usize, usize) -> u16,
    v_esp: impl Fn(usize, usize) -> u16,
) {
    assert_eq!(img.chroma_format, ChromaFormat::Yuv420);
    assert_eq!(
        (img.bit_depth_luma, img.bit_depth_chroma),
        (bits_luma, bits_croma)
    );
    assert_eq!(
        (img.width, img.height),
        (ancho_mbs * LADO_MB_LUMA, LADO_MB_LUMA)
    );
    assert!(img.is_valid());
    for y in 0..img.height {
        for x in 0..img.width {
            assert_eq!(img.y[y * img.width + x], y_esp(x, y), "luma ({x}, {y})");
        }
    }
    let cw = img.chroma_width();
    let ch = img.chroma_height();
    for y in 0..ch {
        for x in 0..cw {
            assert_eq!(img.u[y * cw + x], u_esp(x, y), "Cb ({x}, {y})");
            assert_eq!(img.v[y * cw + x], v_esp(x, y), "Cr ({x}, {y})");
        }
    }
}

// ============================================================================
// 0. Ida y vuelta de `Codificador::bypass` (cláusula 9.3.4.4)
// ============================================================================

#[test]
fn cabac_bypass_ida_y_vuelta_mezclado_con_decisiones_y_terminacion() {
    /// Secuencia de bins equiprobables que incluye rachas largas de 0 y 1 para ejercer el acarreo
    /// (`bitsOutstanding`, figura 9-10).
    const BYPASS_A: [u8; 19] = [1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0];
    const BYPASS_B: [u8; 18] = [0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1];
    const DECISIONES_A: [(usize, u8); 5] = [(3, 0), (60, 1), (62, 0), (88, 1), (228, 1)];
    const DECISIONES_B: [(usize, u8); 4] = [(232, 1), (232, 1), (232, 0), (64, 0)];
    const QP_PRUEBA: i32 = 26;

    let mut enc = Codificador::nuevo(QP_PRUEBA, MODELO_I);
    for &(ctx_idx, bin) in &DECISIONES_A {
        enc.decision(ctx_idx, bin);
    }
    for &bin in &BYPASS_A {
        enc.bypass(bin);
    }
    enc.terminacion_0();
    for &(ctx_idx, bin) in &DECISIONES_B {
        enc.decision(ctx_idx, bin);
    }
    for &bin in &BYPASS_B {
        enc.bypass(bin);
    }
    let bytes = enc.terminar();

    let mut dec = Cabac::new(&bytes, 0, QP_PRUEBA, 0, true);
    for &(ctx_idx, bin) in &DECISIONES_A {
        assert_eq!(dec.decode_decision(ctx_idx), u32::from(bin));
    }
    for &bin in &BYPASS_A {
        assert_eq!(dec.decode_bypass(), u32::from(bin));
    }
    assert!(!dec.decode_terminate());
    for &(ctx_idx, bin) in &DECISIONES_B {
        assert_eq!(dec.decode_decision(ctx_idx), u32::from(bin));
    }
    for &bin in &BYPASS_B {
        assert_eq!(dec.decode_bypass(), u32::from(bin));
    }
    assert!(dec.decode_terminate());
}

// ============================================================================
// 1. I_PCM con profundidades asimétricas 9/10 y 10/9 (CAVLC y CABAC; criterio f/f')
// ============================================================================

fn comprobar_barrera_ipcm(bits_luma: u8, bits_croma: u8, entropia: Entropia) {
    let flujo = flujos::flujo_barrera_ipcm(bits_luma, bits_croma, entropia);
    let salida = decodificar_16(&flujo);
    assert_eq!(salida.len(), 1);
    let (y0, u0, v0) = flujos::muestras_ipcm_asimetricas(bits_luma, bits_croma);
    // MB 1 es I_16x16 DC sin vecino superior: ec. 8-119 y ec. 8-133/137/139
    // reproducen la columna derecha de MB 0.
    let borde_y = y0[LADO_MB_LUMA - 1];
    let borde_u = u0[LADO_MB_CROMA - 1];
    let borde_v = v0[LADO_MB_CROMA - 1];
    exigir_muestras_420(
        &salida[0],
        2,
        bits_luma,
        bits_croma,
        |x, y| {
            if x < LADO_MB_LUMA {
                y0[y * LADO_MB_LUMA + x]
            } else {
                borde_y
            }
        },
        |x, y| {
            if x < LADO_MB_CROMA {
                u0[y * LADO_MB_CROMA + x]
            } else {
                borde_u
            }
        },
        |x, y| {
            if x < LADO_MB_CROMA {
                v0[y * LADO_MB_CROMA + x]
            } else {
                borde_v
            }
        },
    );
}

#[test]
fn barrera_1_ipcm_luma_9_croma_10_cavlc() {
    comprobar_barrera_ipcm(9, 10, Entropia::Cavlc);
}

#[test]
fn barrera_1_ipcm_luma_10_croma_9_cavlc() {
    comprobar_barrera_ipcm(10, 9, Entropia::Cavlc);
}

#[test]
fn barrera_1_ipcm_luma_9_croma_10_cabac_y_reinicio_de_motor() {
    comprobar_barrera_ipcm(9, 10, Entropia::Cabac);
}

#[test]
fn barrera_1_ipcm_luma_10_croma_9_cabac_y_reinicio_de_motor() {
    comprobar_barrera_ipcm(10, 9, Entropia::Cabac);
}

// ============================================================================
// 1b. I_PCM con filtro de desbloqueo activo a 10 bits: qPp = 0, no QP′Y = 0
// ============================================================================

fn comprobar_barrera_ipcm_desbloqueo(entropia: Entropia) {
    // 10/10 bits (QpBdOffsetY = QpBdOffsetC = 12), MB 0 I_PCM = 500, MB 1 I_16x16_2_1_0 con
    // QPY = 40 (QP′Y = 52 -> dcY = 1024 -> r = 16 -> previa 516; ec. 8-320/8-354
    // ), cqp1 = cqp2 = +1 (qPI = 41 -> QPC = 36, tabla 8-15
    // -> QP′C = 48 -> dcC = 1280 -> r = 20 -> previa 520; ec. 8-326 13389).
    // Luma borde x = 16 (bS = 4, cláusula 8.7.2.1):
    //   - cláusula 8.7.2: qPp = 0 (QPY = 0, no -12 ni +12) -> qPav = (0+40+1)>>1 = 20
    //     -> α′ = 7*4 = 28, β′ = 3*4 = 12, (α′>>2)+2 = 9 (tabla 8-16).
    //   - Salto 16: 9 <= 16 < 28 -> bS = 4 débil (ec. 8-480/8-487):
    //     p0′ (x=15) = (1500+516+2)>>2 = 504, q0′ (x=16) = (1548+500+2)>>2 = 512.
    //   - Con bug qPp = -12: qPav = 14 -> α′ = 0 (sin filtrar: 500 | 516).
    //   - Con bug qPp = +12: qPav = 26 -> α′ = 60, (α′>>2)+2 = 17 > 16 (fuerte: 502..514).
    //   - Borde interno x = 20 (bS = 3): p2 = x[17] = 516, p1 = p0 = q0 = 516 -> sin cambios.
    // Croma borde x = 8 (bS = 4, chromaStyleFilteringFlag = 1, ec. 8-450):
    //   - cláusula 8.7.2 + cláusula 8.5.8 (13158): qPp = QPC(QPY=0) = 0+1 = 1 ->
    //     qPav = (1+36+1)>>1 = 19 -> α′ = 6*4 = 24, β′ = 12; salto 20 < 24 ->
    //     p0′ (x=7) = (1500+520+2)>>2 = 505, q0′ (x=8) = (1560+500+2)>>2 = 515.
    //   - Con bug qPp = QPC(-12) = -11 (qPav = 13 -> α′ = 0) o sin cqp_off (qPav = 18 -> α′ = 20,
    //     20 !< 20): sin filtrar (500 | 520). Bordes internos de croma y horizontales: sin cambios.
    let salida = decodificar_16(&flujos::flujo_barrera_ipcm_con_desbloqueo(entropia));
    assert_eq!(salida.len(), 1);
    let croma_esp = |x: usize, _: usize| match x {
        0..=6 => 500,
        7 => 505,
        8 => 515,
        _ => 520,
    };
    exigir_muestras_420(
        &salida[0],
        2,
        10,
        10,
        |x, _| match x {
            0..=14 => 500,
            15 => 504,
            16 => 512,
            _ => 516,
        },
        croma_esp,
        croma_esp,
    );
}

#[test]
fn barrera_1b_ipcm_con_desbloqueo_10_bits_cavlc() {
    comprobar_barrera_ipcm_desbloqueo(Entropia::Cavlc);
}

#[test]
fn barrera_1b_ipcm_con_desbloqueo_10_bits_cabac() {
    comprobar_barrera_ipcm_desbloqueo(Entropia::Cabac);
}

// ============================================================================
// 2. SliceQPY negativo y mb_qp_delta cruzando la vuelta de ec. 7-39 (CAVLC y CABAC)
// ============================================================================

fn comprobar_barrera_qp_extremo(entropia: Entropia) {
    // 10/10 bits (QpBdOffsetY = 12, ec. 7-4).
    // MB 0: SliceQPY = -12 -> QP′Y = 0 (ec. 7-40), c00 = 64 -> dcY = (64*160+32)>>6
    //       = 160 (ec. 8-322), r = (160+32)>>6 = 3 (ec. 8-354) -> 515.
    // MB 1: mb_qp_delta = -6 -> (-12 - 6 + 76) % 64 - 12 = 46 (ec. 7-39), QP′Y = 58,
    //       c00 = 1 -> dcY = (1*256)<<3 = 2048 (ec. 8-321), r = 32 -> 515 + 32 = 547.
    const ESPERADA_Y: [u16; 2] = [515, 547];
    const NEUTRO_10: u16 = 512;

    let salida = decodificar_16(&flujos::flujo_barrera_qp_negativo_extremo(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_420(
        &salida[0],
        2,
        10,
        10,
        |x, _| ESPERADA_Y[x / LADO_MB_LUMA],
        |_, _| NEUTRO_10,
        |_, _| NEUTRO_10,
    );
}

fn comprobar_barrera_qp_intermedio_doble_vuelta(entropia: Entropia) {
    // MB 0: SliceQPY = -6 -> QP′Y = 6, c00 = 64 -> dcY = 320, r = 5 -> 512 + 5 = 517.
    // MB 1: mb_qp_delta = -20 -> vuelta abajo a QPY = 38, QP′Y = 50, c00 = 2 -> dcY = 1664, r = 26
    //       -> 517 + 26 = 543.
    // MB 2: mb_qp_delta = +20 -> vuelta arriba a QPY = -6, QP′Y = 6, c00 = 64 -> r = 5
    //       -> 543 + 5 = 548.
    const ESPERADA_Y: [u16; 3] = [517, 543, 548];
    const NEUTRO_10: u16 = 512;

    let salida =
        decodificar_16(&flujos::flujo_barrera_qp_negativo_intermedio_y_doble_vuelta(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_420(
        &salida[0],
        3,
        10,
        10,
        |x, _| ESPERADA_Y[x / LADO_MB_LUMA],
        |_, _| NEUTRO_10,
        |_, _| NEUTRO_10,
    );
}

#[test]
fn barrera_2_slice_qpy_menos_offset_y_vuelta_cavlc() {
    comprobar_barrera_qp_extremo(Entropia::Cavlc);
}

#[test]
fn barrera_2_slice_qpy_menos_offset_y_vuelta_cabac() {
    comprobar_barrera_qp_extremo(Entropia::Cabac);
}

#[test]
fn barrera_2_slice_qpy_negativo_intermedio_y_doble_vuelta_cavlc() {
    comprobar_barrera_qp_intermedio_doble_vuelta(Entropia::Cavlc);
}

#[test]
fn barrera_2_slice_qpy_negativo_intermedio_y_doble_vuelta_cabac() {
    comprobar_barrera_qp_intermedio_doble_vuelta(Entropia::Cabac);
}

// ============================================================================
// 3. Croma con qPI negativo y QP′ > 51 (hasta 87) a 14 bits (CAVLC y CABAC)
// ============================================================================

fn comprobar_barrera_croma_y_qp_87(entropia: Entropia) {
    // 14/14 bits (QpBdOffset = 36, neutro = 8192, cqp1 = -12, cqp2 = -6, SliceQPY = -18).
    // MB 0: QPY = -18 -> luma 8192; Cb qPI = -30 -> QP′C = 6 -> dcC = ((64*160)<<1)>>5 = 640 ->
    //       r = 10 -> 8202; Cr qPI = -24 -> QP′C = 12 -> dcC = 1280 -> r = 20 -> 8212
    //       (cláusula 8.5.8 ec. 8-311/8-312; cláusula 8.5.11.2 ec. 8-326).
    // MB 1: mb_qp_delta = -19 -> vuelta ec. 7-39 a QPY = 51 -> QP′Y = 87 -> dcY = (1*224)<<8 =
    //       57344 -> r = 896 -> 8192 + 896 = 9088;
    //       Cb qPI = 39 -> QPC = 35 (tabla 8-15) -> QP′C = 71 -> dcC = 18432
    //       -> r = 288 -> 8202 + 288 = 8490;
    //       Cr qPI = 45 -> QPC = 38 -> QP′C = 74 -> dcC = 26624 -> r = 416 -> 8212 + 416 = 8628.
    const ESPERADA_Y: [u16; 2] = [8_192, 9_088];
    const ESPERADA_U: [u16; 2] = [8_202, 8_490];
    const ESPERADA_V: [u16; 2] = [8_212, 8_628];

    let salida = decodificar_16(&flujos::flujo_barrera_croma_qpi_neg_y_qp_prima_87(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_420(
        &salida[0],
        2,
        14,
        14,
        |x, _| ESPERADA_Y[x / LADO_MB_LUMA],
        |x, _| ESPERADA_U[x / LADO_MB_CROMA],
        |x, _| ESPERADA_V[x / LADO_MB_CROMA],
    );
}

#[test]
fn barrera_3_croma_qpi_negativo_y_qp_prima_87_a_14_bits_cavlc() {
    comprobar_barrera_croma_y_qp_87(Entropia::Cavlc);
}

#[test]
fn barrera_3_croma_qpi_negativo_y_qp_prima_87_a_14_bits_cabac() {
    comprobar_barrera_croma_y_qp_87(Entropia::Cabac);
}

// ============================================================================
// 4. Ponderación explícita P y B a 9/10 bits con o0 + o1 impar (CAVLC y CABAC)
// ============================================================================

fn comprobar_barrera_ponderacion(entropia: Entropia) {
    // Orden de salida (POC 0, 2, 4): [IDR, B, P]. Luma 9 bits (escala 2), croma 10 bits (escala 4).
    // P (cláusula 8.4.2.3.2 ec. 8-274; cláusula 8.4.3 ec. 8-291/8-296):
    //   Y: ((100*5 + 2) >> 2) + 7*2 = 125 + 14 = 139
    //   Cb: ((200*3 + 2) >> 2) + 9*4 = 150 + 36 = 186
    //   Cr: ((300*6 + 2) >> 2) + (-5)*4 = 450 - 20 = 430
    // B (cláusula 8.4.2.3.2 ec. 8-276; ec. 8-291/292/296/297 escalados ANTES):
    //   Y (o0=3, o1=2 -> 6, 4): ((100*4 + 139*4 + 4) >> 3) + ((6 + 4 + 1) >> 1) = 120 + 5 = 125
    //   Cb (o0=5, o1=2 -> 20, 8): ((200*4 + 186*4 + 4) >> 3) + ((20 + 8 + 1) >> 1) = 193 + 14 = 207
    //   Cr (o0=-3, o1=2 -> -12, 8): ((300*4 + 430*4 + 4) >> 3) + ((-12 + 8 + 1) >> 1) = 365 - 2 = 363
    const ESPERADA: [(u16, u16, u16); 3] = [(100, 200, 300), (125, 207, 363), (139, 186, 430)];

    let salida = decodificar_16(&flujos::flujo_barrera_ponderacion_explicita(entropia));
    assert_eq!(salida.len(), 3);
    for (img, &(ey, eu, ev)) in salida.iter().zip(&ESPERADA) {
        exigir_muestras_420(img, 1, 9, 10, |_, _| ey, |_, _| eu, |_, _| ev);
    }
}

#[test]
fn barrera_4_ponderacion_explicita_p_y_b_o0_mas_o1_impar_cavlc() {
    comprobar_barrera_ponderacion(Entropia::Cavlc);
}

#[test]
fn barrera_4_ponderacion_explicita_p_y_b_o0_mas_o1_impar_cabac() {
    comprobar_barrera_ponderacion(Entropia::Cabac);
}

// ============================================================================
// 5. Desbloqueo activo a 10 bits: bS = 4 intra y bS = 1 inter (CAVLC y CABAC)
// ============================================================================

fn comprobar_barrera_desbloqueo_bs4(entropia: Entropia) {
    // 10/10 bits, QPY = 32 (α′ = 32*4 = 128, β′ = 9*4 = 36, (α′>>2)+2 = 34; ec. 8-456/8-457
    // , tabla 8-16).
    // Previas: MB 0 = 512, MB 1 = 551, MB 2 = 571.
    // Borde x = 16 (salto 39 >= 34): débil bS = 4 (ec. 8-480/8-487).
    // Borde x = 32 (salto 20 < 34): fuerte bS = 4 (ec. 8-477..8-486) ->
    // x = 29..34 pasan a 554, 556, 559, 564, 566, 569.
    // Borde interno x = 36 del MB 2 (filtrado tras x = 32 sobre las muestras ya modificadas, cláusula 8.7
    // paso 3b.i; bS = 3 intra cláusula 8.7.2.1):
    // p2 = 566 (x = 33), p1 = 569 (x = 34), p0 = q0 = q1 = q2 = 571, tC0′ = 3*4 = 12 (tabla 8-17
    // ), ap = 5 < 36 -> ec. 8-470:
    // p1′ = 569 + ((566 + 571 - 1138) >> 1) = 569 - 1 = 568.
    // Resto de bordes internos verticales (x = 4..28, 40, 44) y horizontales: sin cambios.
    const NEUTRO_10: u16 = 512;

    let salida = decodificar_16(&flujos::flujo_barrera_desbloqueo_bs4(entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_420(
        &salida[0],
        3,
        10,
        10,
        |x, _| match x {
            0..=14 => 512,
            15 => 522,
            16 => 541,
            17..=28 => 551,
            29 => 554,
            30 => 556,
            31 => 559,
            32 => 564,
            33 => 566,
            34 => 568,
            _ => 571,
        },
        |_, _| NEUTRO_10,
        |_, _| NEUTRO_10,
    );
}

fn comprobar_barrera_desbloqueo_bs1(entropia: Entropia) {
    // P slice 10/10 bits, QPY = 36 (α′ = 200, β′ = 44, tC0′ = 2*4 = 8, tC = 10; ec. 8-461/465/467..472
    // ), QPC = 34 (tabla 8-15; α′ = 160, β′ = 40, tC0′ = 8, tC = 9; ec. 8-466).
    let salida = decodificar_16(&flujos::flujo_barrera_desbloqueo_bs1(entropia));
    assert_eq!(salida.len(), 2);
    // Imagen 0 (IDR sin filtro): 500 | 560.
    exigir_muestras_420(
        &salida[0],
        2,
        10,
        10,
        |x, _| if x < LADO_MB_LUMA { 500 } else { 560 },
        |x, _| if x < LADO_MB_CROMA { 500 } else { 560 },
        |x, _| if x < LADO_MB_CROMA { 500 } else { 560 },
    );
    // Imagen 1 (P con bS = 1 en borde x = 16 / croma x = 8).
    let croma_esp = |x: usize, _: usize| match x {
        0..=6 => 500,
        7 => 509,
        8 => 551,
        _ => 560,
    };
    exigir_muestras_420(
        &salida[1],
        2,
        10,
        10,
        |x, _| match x {
            0..=13 => 500,
            14 => 508,
            15 => 510,
            16 => 550,
            17 => 552,
            _ => 560,
        },
        croma_esp,
        croma_esp,
    );
}

#[test]
fn barrera_5_desbloqueo_10_bits_bs4_intra_cavlc() {
    comprobar_barrera_desbloqueo_bs4(Entropia::Cavlc);
}

#[test]
fn barrera_5_desbloqueo_10_bits_bs4_intra_cabac() {
    comprobar_barrera_desbloqueo_bs4(Entropia::Cabac);
}

#[test]
fn barrera_5_desbloqueo_10_bits_bs1_inter_cavlc() {
    comprobar_barrera_desbloqueo_bs1(Entropia::Cavlc);
}

#[test]
fn barrera_5_desbloqueo_10_bits_bs1_inter_cabac() {
    comprobar_barrera_desbloqueo_bs1(Entropia::Cabac);
}

// ============================================================================
// 5c. β escalado por la profundidad (8-457 y 8-459): 3 <= |p1 − p0| = 8 < β′ = 12
// ============================================================================

fn comprobar_barrera_beta_escalado(entropia: Entropia) {
    // Mismo flujo que la barrera 1b (10/10 bits, MB 0 I_PCM, MB 1 I_16x16 con QPY = 40 y DC 1:
    // r = 16 en luma y 20 en croma), pero el I_PCM vale 500 salvo su última columna, que vale 508.
    // La predicción DC del MB 1 usa la columna izquierda (cláusula 8.3.3.3): 508 en luma y en croma, de
    // modo que sus previas son 508 + 16 = 524 y 508 + 20 = 528.
    // Luma, borde x = 16 (bS = 4): qPav = (0 + 40 + 1) >> 1 = 20 -> α = 7, β = 3 (tabla 8-16,
    // ) -> α′ = 28, β′ = 12 (8-456 y 8-457).
    //   - p2, p1, p0 = 500, 500, 508; q0, q1, q2 = 524. |p0 − q0| = 16 < 28, |p1 − p0| = 8 < 12 y
    //     |q1 − q0| = 0: se filtra (8-460). Con β sin escalar (3) no se filtraría: 8 >= 3.
    //   - |p0 − q0| = 16 >= (28 >> 2) + 2 = 9: filtro débil en los dos lados (8-480 y 8-487,
    //     ):
    //     p0′ = (2·500 + 508 + 524 + 2) >> 2 = 2034 >> 2 = 508,
    //     q0′ = (2·524 + 524 + 500 + 2) >> 2 = 2074 >> 2 = 518 (sin filtrar seguiría en 524).
    //   - Borde interno x = 20 (bS = 3): p2 = p1 = p0 = q0 = 524: sin cambios. Los bordes internos
    //     del I_PCM tienen qPav 0 -> α = 0: sin filtrar.
    // Croma, borde x = 8 (bS = 4): qPav = (1 + 36 + 1) >> 1 = 19 -> α = 6, β = 3 -> α′ = 24,
    // β′ = 12 (8-458 y 8-459). p1, p0 = 500, 508; q0, q1 = 528. |p0 − q0| = 20 < 24 y
    // |p1 − p0| = 8 < 12: se filtra (con β = 3, no). 8-487 y 8-488:
    //     p0′ = (2·500 + 508 + 528 + 2) >> 2 = 2038 >> 2 = 509,
    //     q0′ = (2·528 + 528 + 500 + 2) >> 2 = 2086 >> 2 = 521.
    // Todas las columnas son constantes en vertical: los bordes horizontales no cambian nada.
    let salida = decodificar_16(&flujos::flujo_barrera_beta_escalado(entropia));
    assert_eq!(salida.len(), 1);
    let croma_esp = |x: usize, _: usize| match x {
        0..=6 => 500,
        7 => 509,
        8 => 521,
        _ => 528,
    };
    exigir_muestras_420(
        &salida[0],
        2,
        10,
        10,
        |x, _| match x {
            0..=14 => 500,
            15 => 508,
            16 => 518,
            _ => 524,
        },
        croma_esp,
        croma_esp,
    );
}

#[test]
fn barrera_5c_beta_escalado_a_10_bits_cavlc() {
    comprobar_barrera_beta_escalado(Entropia::Cavlc);
}

#[test]
fn barrera_5c_beta_escalado_a_10_bits_cabac() {
    comprobar_barrera_beta_escalado(Entropia::Cabac);
}

// ============================================================================
// 6. Escapes CAVLC (16, 18, 25), CABAC (> 2^16) y prefijos excesivos -> error
// ============================================================================

fn comprobar_escape_14_bits(
    entropia: Entropia,
    nivel: i32,
    escalado: EscaladoSps,
    luma_esperada: u16,
) {
    const NEUTRO_14: u16 = 8_192;
    let salida = decodificar_16(&flujos::flujo_barrera_escape_valido(
        entropia, nivel, escalado,
    ));
    assert_eq!(salida.len(), 1);
    exigir_muestras_420(
        &salida[0],
        1,
        14,
        14,
        |_, _| luma_esperada,
        |_, _| NEUTRO_14,
        |_, _| NEUTRO_14,
    );
}

#[test]
fn barrera_6_escape_cavlc_level_prefix_16_a_14_bits() {
    // lp = 16 -> nivel 2065; QP′Y = 0, w = 16 -> dcY = (2065*160+32)>>6 = 5163 -> r = 81 -> 8273.
    comprobar_escape_14_bits(
        Entropia::Cavlc,
        NIVEL_CAVLC_LP16,
        EscaladoSps::Plano16,
        8_273,
    );
}

#[test]
fn barrera_6_escape_cavlc_level_prefix_18_a_14_bits() {
    // lp = 18 -> nivel 14353; QP′Y = 0, w = 16 -> dcY = 35883 -> r = 561 -> 8753.
    comprobar_escape_14_bits(
        Entropia::Cavlc,
        NIVEL_CAVLC_LP18,
        EscaladoSps::Plano16,
        8_753,
    );
}

#[test]
fn barrera_6_escape_cavlc_level_prefix_25_a_14_bits() {
    // lp = 25 (11 + 14) -> nivel 2_095_121 (> i16::MAX, criterio i');
    // QP′Y = 0, w = 1 -> dcY = (2_095_121*10+32)>>6 = 327_363 < 2^21 -> r = 5115 -> 13307.
    comprobar_escape_14_bits(
        Entropia::Cavlc,
        NIVEL_CAVLC_LP25,
        EscaladoSps::LumaIntraUno,
        13_307,
    );
}

#[test]
fn barrera_6_escape_cabac_nivel_mayor_2_a_la_16_a_14_bits() {
    // Nivel 132_000 (> 2^16, prefijo UEG0 = 17 > 16); QP′Y = 0, w = 16 -> dcY = 330_000 ->
    // r = 5156 -> 8192 + 5156 = 13348 (ec. 8-322 y 8-354).
    comprobar_escape_14_bits(
        Entropia::Cabac,
        NIVEL_CABAC_GRANDE,
        EscaladoSps::Plano16,
        13_348,
    );
}

/// Exige un error de flujo distinto de `Unsupported("bit depth > 8")` para que la prueba sea roja
/// antes de admitir la alta profundidad y verde solo cuando el límite de prefijo rechace el flujo.
fn exigir_error_de_flujo(
    resultado: Result<Vec<crust_h264_video_decoder::DecodedFrame>, DecodeError>,
) {
    match resultado {
        Err(DecodeError::Unsupported(RECHAZO_ALTA_PROFUNDIDAD)) => {
            panic!("fallo en SPS por {RECHAZO_ALTA_PROFUNDIDAD:?} antes de probar el escape");
        }
        Err(DecodeError::MissingParameterSet) => {
            panic!("error inesperado de SPS/PPS ausente antes de probar el escape");
        }
        Err(_) => {}
        Ok(_) => panic!("un prefijo excesivo debe rechazarse con error de flujo"),
    }
}

#[test]
fn barrera_6_cabac_prefijo_ueg0_de_25_da_error() {
    exigir_error_de_flujo(
        Decoder::new().decode_stream(&flujos::flujo_barrera_cabac_ueg0_excesivo()),
    );
}

#[test]
fn barrera_6_cavlc_level_prefix_excesivo_da_error() {
    exigir_error_de_flujo(
        Decoder::new().decode_stream(&flujos::flujo_barrera_cavlc_level_prefix_excesivo()),
    );
}

// ============================================================================
// 6e. Frontera del nivel a 14 bits: |c| <= 2^21 (cláusulas 8.5.10, 8.5.12.1 y cláusula 8.5.13.1)
// ============================================================================

/// Luma esperada con un DC `I_16x16` igual a −2^21 a 14 bits, `QP′Y = 0` y peso 1.
///
/// f = c00 = −2^21 en las 16 posiciones (8-320), dentro de la cota de.
/// dcY = (−2^21 · 10 + 32) >> 6 = −20_971_488 >> 6 = −327_680 (8-322, LevelScale4x4 = 1 · 10).
/// r = (−327_680 + 32) >> 6 = −327_648 >> 6 = −5120 (8-354) -> 8192 − 5120 = 3072.
const LUMA_NIVEL_MINIMO: u16 = 3_072;

#[test]
fn barrera_6e_nivel_menos_2_a_la_21_se_acepta_cavlc() {
    // level_prefix 25 (raw = 2^22 − 3). Si NIVEL_CAVLC_MAX baja de 2^21, se rechaza.
    comprobar_escape_14_bits(
        Entropia::Cavlc,
        NIVEL_MINIMO_CONFORME,
        EscaladoSps::LumaIntraUno,
        LUMA_NIVEL_MINIMO,
    );
}

#[test]
fn barrera_6e_nivel_menos_2_a_la_21_se_acepta_cabac() {
    // Prefijo EG0 de 20 unos. Si PREFIJO_EG0_NIVEL_MAX baja de 20, se rechaza.
    comprobar_escape_14_bits(
        Entropia::Cabac,
        NIVEL_MINIMO_CONFORME,
        EscaladoSps::LumaIntraUno,
        LUMA_NIVEL_MINIMO,
    );
}

#[test]
fn barrera_6e_nivel_cavlc_bajo_menos_2_a_la_21_da_error() {
    // −2^21 − 1 no cabe en un flujo conforme. Si NIVEL_CAVLC_MAX sube de 2^21, se acepta.
    exigir_error_de_flujo(
        Decoder::new().decode_stream(&flujos::flujo_barrera_escape_valido(
            Entropia::Cavlc,
            NIVEL_CAVLC_SOBRE_COTA,
            EscaladoSps::LumaIntraUno,
        )),
    );
}

#[test]
fn barrera_6e_prefijo_eg0_de_21_da_error_cabac() {
    // |c| = 2^21 + 14 necesita 21 unos. Si PREFIJO_EG0_NIVEL_MAX sube de 20, se acepta.
    exigir_error_de_flujo(
        Decoder::new().decode_stream(&flujos::flujo_barrera_escape_valido(
            Entropia::Cabac,
            NIVEL_CABAC_PREFIJO_21,
            EscaladoSps::LumaIntraUno,
        )),
    );
}

// ============================================================================
// 7. Monocromo 4:0:0 de 10 bits y 4:0:0 con BitDepthY 8 y BitDepthC 10
// ============================================================================

fn comprobar_monocromo_10(entropia: Entropia) {
    const NEUTRO_10: u16 = 512;
    const PCM_10: u16 = 777;
    let salida = decodificar_16(&flujos::flujo_barrera_monocromo(10, 10, PCM_10, entropia));
    assert_eq!(salida.len(), 1);
    let img = &salida[0];
    assert_eq!(img.chroma_format, ChromaFormat::Monochrome);
    assert_eq!((img.bit_depth_luma, img.bit_depth_chroma), (10, 10));
    assert!(img.u.is_empty() && img.v.is_empty());
    assert!(img.is_valid());
    for y in 0..img.height {
        for x in 0..img.width {
            let esp = if x < LADO_MB_LUMA { NEUTRO_10 } else { PCM_10 };
            assert_eq!(img.y[y * img.width + x], esp, "4:0:0 10b ({x}, {y})");
        }
    }
}

fn comprobar_monocromo_y8_c10(entropia: Entropia) {
    // cláusula 7.4.2.1.1 nota 5: en 4:0:0 BitDepthC no se usa -> sale DecodedFrame::Bits8.
    const NEUTRO_8: u8 = 128;
    const PCM_8: u8 = 200;
    let salida = Decoder::new()
        .decode_stream(&flujos::flujo_barrera_monocromo(
            8,
            10,
            u16::from(PCM_8),
            entropia,
        ))
        .expect("4:0:0 con BitDepthY 8 y BitDepthC 10 debe decodificar en 8 bits");
    assert_eq!(salida.len(), 1);
    let img = salida[0]
        .as_bits8()
        .expect("4:0:0 con BitDepthY 8 debe salir en DecodedFrame::Bits8");
    assert_eq!(img.chroma_format, ChromaFormat::Monochrome);
    assert_eq!(img.bit_depth_luma, 8);
    assert!(img.u.is_empty() && img.v.is_empty());
    assert!(img.is_valid());
    for y in 0..img.height {
        for x in 0..img.width {
            let esp = if x < LADO_MB_LUMA { NEUTRO_8 } else { PCM_8 };
            assert_eq!(img.y[y * img.width + x], esp, "4:0:0 8/10b ({x}, {y})");
        }
    }
}

#[test]
fn barrera_7_monocromo_10_bits_cavlc() {
    comprobar_monocromo_10(Entropia::Cavlc);
}

#[test]
fn barrera_7_monocromo_10_bits_cabac() {
    comprobar_monocromo_10(Entropia::Cabac);
}

#[test]
fn barrera_7_monocromo_luma_8_croma_10_sale_bits8_cavlc() {
    comprobar_monocromo_y8_c10(Entropia::Cavlc);
}

#[test]
fn barrera_7_monocromo_luma_8_croma_10_sale_bits8_cabac() {
    comprobar_monocromo_y8_c10(Entropia::Cabac);
}

// ============================================================================
// 8. Puerta del bypass: QPY = 0 (QP′Y > 0) transforma; QPY = -QpBdOffsetY va sin pérdidas
// ============================================================================

fn comprobar_bypass_puerta_abierta(entropia: Entropia) {
    // 10/10 bits (QpBdOffsetY = 12), bypass = 1, QPY = 0 -> QP′Y = 12 != 0 (cláusula 7.4.5.1,
    // ) -> TransformBypassModeFlag = 0 -> dc = 64, r = 10 -> 512 + 10 = 522.
    const NEUTRO_10: u16 = 512;
    let salida = decodificar_16(&flujos::flujo_barrera_puerta_bypass(0, entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_420(
        &salida[0],
        1,
        10,
        10,
        |_, _| 522,
        |_, _| NEUTRO_10,
        |_, _| NEUTRO_10,
    );
}

fn comprobar_bypass_puerta_cerrada(entropia: Entropia) {
    // 10/10 bits (QpBdOffsetY = 12), bypass = 1, QPY = -12 -> QP′Y = 0 -> TransformBypassModeFlag
    // = 1 (cláusula 7.4.5.1). Desde la 0.2.0 se decodifica el macrobloque sin pérdidas (antes se
    // rechazaba): dcY = c (8-323), así que el único nivel DC (64, posición 0 del barrido) queda en
    // la muestra (0, 0) del bloque 0 y el resto del residuo es 0 (r = c, 8-334). Predicción DC sin
    // vecinos: 1 << (10 - 1) = 512. Intra_16x16 DC no lleva DPCM (cláusula 8.5.15) y el filtro está apagado.
    const NEUTRO_10: u16 = 512;
    const DC_SIN_PERDIDAS: u16 = NEUTRO_10 + 64;
    let salida = decodificar_16(&flujos::flujo_barrera_puerta_bypass(-12, entropia));
    assert_eq!(salida.len(), 1);
    exigir_muestras_420(
        &salida[0],
        1,
        10,
        10,
        |x, y| {
            if (x, y) == (0, 0) {
                DC_SIN_PERDIDAS
            } else {
                NEUTRO_10
            }
        },
        |_, _| NEUTRO_10,
        |_, _| NEUTRO_10,
    );
}

#[test]
fn barrera_8_bypass_con_qpy_cero_y_qp_prima_positivo_decodifica_cavlc() {
    comprobar_bypass_puerta_abierta(Entropia::Cavlc);
}

#[test]
fn barrera_8_bypass_con_qpy_cero_y_qp_prima_positivo_decodifica_cabac() {
    comprobar_bypass_puerta_abierta(Entropia::Cabac);
}

#[test]
fn barrera_8_bypass_con_qp_prima_cero_decodifica_sin_perdidas_cavlc() {
    comprobar_bypass_puerta_cerrada(Entropia::Cavlc);
}

#[test]
fn barrera_8_bypass_con_qp_prima_cero_decodifica_sin_perdidas_cabac() {
    comprobar_bypass_puerta_cerrada(Entropia::Cabac);
}
