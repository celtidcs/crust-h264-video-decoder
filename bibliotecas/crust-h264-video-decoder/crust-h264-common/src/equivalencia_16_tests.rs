//! Equivalencia de la ruta `u16` con 8 bits y la de `u8`: cada función
//! genérica de reconstrucción, con las mismas entradas, da las mismas muestras con
//! `u8`/[`Bits8`] que con `u16`/`BitsAltos(8)`. Entradas pseudoaleatorias deterministas que cubren
//! todos los modos y los dos extremos del recorte.

use crate::deblock::{
    filter_frame_rows_pre, AltoCromaMb, BlockInfo, DesplazamientosFiltro, DesplazamientosQpCroma,
    MbBs, Profundidades,
};
use crate::inter::{mc_chroma_padded, mc_luma_padded};
use crate::muestra::{Bits8, BitsAltos};
use crate::predict::{
    add_residual_4x4, add_residual_8x8, chroma8x8_pred, intra4x4_pred, intra8x8_pred,
    luma16x16_pred, I16Mode,
};
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

/// Casos aleatorios por función.
const CASOS: usize = 2000;
/// Modos de Intra_4x4 e Intra_8x8 (cláusula 8.3.1.2 y cláusula 8.3.2.2).
const MODOS_NXN: u8 = 9;
/// Modos de Intra_16x16 y de croma (cláusula 8.3.3 y cláusula 8.3.4).
const MODOS_16_Y_CROMA: u8 = 4;
/// QP máximo (cláusula 7.4.3).
const QP_MAX: u32 = 51;
/// QP mínimo de los casos de desbloqueo pegados a 0 o a 255.
const QP_EXTREMOS_MIN: u32 = 40;
/// Muestras de borde del plano acolchado de la MC.
const PAD: usize = 32;
/// Lado del plano de la MC (sin el borde).
const LADO_MC: usize = 64;

fn ocho() -> BitsAltos {
    BitsAltos::nueva(8).expect("8 bits")
}

/// xorshift32 determinista.
struct Azar(u32);

impl Azar {
    fn sig(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn hasta(&mut self, n: u32) -> u32 {
        self.sig() % n
    }
    fn muestra(&mut self) -> u8 {
        // Un cuarto de los casos en los extremos, para que se vea el recorte.
        match self.hasta(8) {
            0 => 0,
            1 => 255,
            _ => self.sig() as u8,
        }
    }
    fn muestras<const N: usize>(&mut self) -> [u8; N] {
        core::array::from_fn(|_| self.muestra())
    }
}

fn a16<const N: usize>(a: &[u8; N]) -> [u16; N] {
    a.map(u16::from)
}

fn igual<const N: usize>(a: [u8; N], b: [u16; N], que: &str) {
    assert_eq!(a16(&a), b, "{que}");
}

#[test]
fn intra_igual_en_u8_y_en_u16() {
    let mut r = Azar(0x1234_5678);
    for caso in 0..CASOS {
        let (t8, l4, l8, l16, t16) = (
            r.muestras::<8>(),
            r.muestras::<4>(),
            r.muestras::<8>(),
            r.muestras::<16>(),
            r.muestras::<16>(),
        );
        let c = r.muestra();
        let (arriba, izquierda, esquina) = (r.hasta(2) == 0, r.hasta(2) == 0, r.hasta(2) == 0);
        for modo in 0..MODOS_NXN {
            // Solo DC (modo 2) admite vecinos ausentes.
            let (a, i) = if modo == 2 {
                (arriba, izquierda)
            } else {
                (true, true)
            };
            igual(
                intra4x4_pred(modo, a, i, &t8, &l4, c, Bits8),
                intra4x4_pred(modo, a, i, &a16(&t8), &a16(&l4), u16::from(c), ocho()),
                &format!("4x4 modo {modo} caso {caso}"),
            );
            igual(
                intra8x8_pred(modo, a, i, esquina, &t16, &l8, c, Bits8),
                intra8x8_pred(
                    modo,
                    a,
                    i,
                    esquina,
                    &a16(&t16),
                    &a16(&l8),
                    u16::from(c),
                    ocho(),
                ),
                &format!("8x8 modo {modo} caso {caso}"),
            );
        }
        for modo in 0..MODOS_16_Y_CROMA {
            let (a, i) = if modo == 2 {
                (arriba, izquierda)
            } else {
                (true, true)
            };
            let m16 = I16Mode::from_id(u32::from(modo));
            igual(
                luma16x16_pred(m16, a, i, &t16, &l16, c, Bits8),
                luma16x16_pred(m16, a, i, &a16(&t16), &a16(&l16), u16::from(c), ocho()),
                &format!("16x16 modo {modo} caso {caso}"),
            );
            let (a, i) = if modo == 0 {
                (arriba, izquierda)
            } else {
                (true, true)
            };
            igual(
                chroma8x8_pred(modo, a, i, &t8, &l8, c, Bits8),
                chroma8x8_pred(modo, a, i, &a16(&t8), &a16(&l8), u16::from(c), ocho()),
                &format!("croma modo {modo} caso {caso}"),
            );
        }
    }
}

#[test]
fn residuo_igual_en_u8_y_en_u16() {
    let mut r = Azar(0x0bad_cafe);
    for caso in 0..CASOS {
        let res4: [i32; 16] = core::array::from_fn(|_| r.hasta(1024) as i32 - 512);
        let pred4: [i32; 16] = core::array::from_fn(|_| i32::from(r.muestra()));
        igual(
            add_residual_4x4::<u8>(&res4, &pred4, Bits8),
            add_residual_4x4::<u16>(&res4, &pred4, ocho()),
            &format!("4x4 caso {caso}"),
        );
        let res8: [i32; 64] = core::array::from_fn(|_| r.hasta(1024) as i32 - 512);
        let pred8: [i32; 64] = core::array::from_fn(|_| i32::from(r.muestra()));
        igual(
            add_residual_8x8::<u8>(&res8, &pred8, Bits8),
            add_residual_8x8::<u16>(&res8, &pred8, ocho()),
            &format!("8x8 caso {caso}"),
        );
    }
}

#[test]
fn mc_igual_en_u8_y_en_u16() {
    let mut r = Azar(0x5eed_1e55);
    let stride = LADO_MC + 2 * PAD;
    let plano: Vec<u8> = (0..stride * stride).map(|_| r.muestra()).collect();
    let plano16: Vec<u16> = plano.iter().map(|&m| u16::from(m)).collect();
    let lados = [4usize, 8, 16];
    for caso in 0..CASOS {
        let (bw, bh) = (lados[r.hasta(3) as usize], lados[r.hasta(3) as usize]);
        let x0 = r.hasta((LADO_MC - bw) as u32 + 1) as usize;
        let y0 = r.hasta((LADO_MC - bh) as u32 + 1) as usize;
        // Hasta ±16 muestras enteras: la lectura (6 tomas) cabe en el borde de 32.
        let mvx = r.hasta(129) as i32 - 64;
        let mvy = r.hasta(129) as i32 - 64;
        let (mut o8, mut o16) = (vec![0u8; bw * bh], vec![0u16; bw * bh]);
        let a = mc_luma_padded(
            &plano, stride, PAD, LADO_MC, LADO_MC, x0, y0, bw, bh, mvx, mvy, &mut o8, Bits8,
        );
        let b = mc_luma_padded(
            &plano16,
            stride,
            PAD,
            LADO_MC,
            LADO_MC,
            x0,
            y0,
            bw,
            bh,
            mvx,
            mvy,
            &mut o16,
            ocho(),
        );
        assert_eq!(a, b, "luma caso {caso}");
        assert!(
            o8.iter().zip(&o16).all(|(&p, &q)| u16::from(p) == q),
            "luma caso {caso}"
        );
        // Croma: bloques de 2 a 8 y vectores en octavos de muestra.
        let (cw, ch) = (bw / 2, bh / 2);
        let (cx, cy) = (x0 / 2, y0 / 2);
        let (mut c8, mut c16) = (vec![0u8; cw * ch], vec![0u16; cw * ch]);
        let a = mc_chroma_padded(
            &plano, stride, PAD, LADO_MC, LADO_MC, cx, cy, cw, ch, mvx, mvy, &mut c8,
        );
        let b = mc_chroma_padded(
            &plano16, stride, PAD, LADO_MC, LADO_MC, cx, cy, cw, ch, mvx, mvy, &mut c16,
        );
        assert_eq!(a, b, "croma caso {caso}");
        assert!(
            c8.iter().zip(&c16).all(|(&p, &q)| u16::from(p) == q),
            "croma caso {caso}"
        );
    }
}

#[test]
fn desbloqueo_igual_en_u8_y_en_u16() {
    let mut r = Azar(0xdeb1_0c4d);
    let (mb_w, mb_h) = (3usize, 2usize);
    let (ancho, alto) = (mb_w * 16, mb_h * 16);
    let casos = CASOS / 20;
    let mut filtrados = 0;
    for caso in 0..casos {
        // Planos suaves con escalones por bloque de 4×4, para que unos bordes se filtren y otros
        // no. Un tercio de los casos en mitad del rango y dos tercios pegados a 0 o a 255, donde
        // el filtro tiene que recortar (Clip1).
        let banda = caso % 3;
        // Cerca de los extremos el filtro solo se sale del rango con β grande (QP alto) y un salto
        // entre p1 y q1 próximo a β: ruido de ±10 y QP de 40 a 51.
        let (ruido, qp_min) = if banda == 0 {
            (2, 0)
        } else {
            (10, QP_EXTREMOS_MIN)
        };
        let base: Vec<i32> = (0..mb_w * mb_h * 16)
            .map(|_| {
                let m = i32::from(r.muestra()) / 4;
                match banda {
                    0 => m + 96,
                    1 => 255 - m / 3,
                    _ => m / 3,
                }
            })
            .collect();
        let mut plano = |w: usize, h: usize, bloque: usize| -> Vec<u8> {
            (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let b = base[(y / bloque) % (mb_h * 4) * mb_w * 4 + (x / bloque) % (mb_w * 4)];
                    (b + r.hasta(2 * ruido + 1) as i32 - ruido as i32).clamp(0, 255) as u8
                })
                .collect()
        };
        let (y, u, v) = (
            plano(ancho, alto, 4),
            plano(ancho / 2, alto / 2, 2),
            plano(ancho / 2, alto / 2, 2),
        );
        let bs: Vec<MbBs> = (0..mb_w * mb_h)
            .map(|_| MbBs {
                v: core::array::from_fn(|_| core::array::from_fn(|_| r.hasta(5) as u8)),
                h: core::array::from_fn(|_| core::array::from_fn(|_| r.hasta(5) as u8)),
            })
            .collect();
        let qp: Vec<u8> = (0..mb_w * mb_h)
            .map(|_| (qp_min + r.hasta(QP_MAX + 1 - qp_min)) as u8)
            .collect();
        let desplazamientos: Vec<DesplazamientosFiltro> = (0..mb_w * mb_h)
            .map(|_| {
                DesplazamientosFiltro::nuevo(r.hasta(25) as i32 - 12, r.hasta(25) as i32 - 12)
                    .expect("en rango")
            })
            .collect();
        let croma = DesplazamientosQpCroma {
            cb: r.hasta(25) as i32 - 12,
            cr: r.hasta(25) as i32 - 12,
            ..DesplazamientosQpCroma::default()
        };
        let info = BlockInfo {
            inter: &[],
            nnz: &[],
            mv: &[],
            ref_id: &[],
            mv1: &[],
            ref_id1: &[],
            w4: mb_w * 4,
            t8x8: &[],
            bs: &bs,
            poc0: &[],
            poc1: &[],
            kind: &[],
            desplazamientos: &desplazamientos,
        };
        let (mut y8, mut u8_, mut v8) = (y.clone(), u.clone(), v.clone());
        let a16v = |p: &[u8]| p.iter().map(|&m| u16::from(m)).collect::<Vec<u16>>();
        let (mut y16, mut u16_, mut v16) = (a16v(&y), a16v(&u), a16v(&v));
        let a = filter_frame_rows_pre(
            &mut y8,
            &mut u8_,
            &mut v8,
            mb_w,
            mb_h,
            0..mb_h,
            &qp,
            croma,
            &info,
            Profundidades::OCHO,
            AltoCromaMb::Ocho,
        );
        let b = filter_frame_rows_pre(
            &mut y16,
            &mut u16_,
            &mut v16,
            mb_w,
            mb_h,
            0..mb_h,
            &qp,
            croma,
            &info,
            Profundidades {
                luma: ocho(),
                croma: ocho(),
            },
            AltoCromaMb::Ocho,
        );
        assert_eq!(a, b, "caso {caso}");
        filtrados += usize::from(y8 != y);
        for (nombre, p8, p16) in [("y", &y8, &y16), ("u", &u8_, &u16_), ("v", &v8, &v16)] {
            assert_eq!(a16v(p8), *p16, "{nombre} caso {caso}");
        }
    }
    // Calibración: la mayoría de los casos filtran algo, si no la prueba no mide el filtro.
    assert!(
        filtrados * 2 > casos,
        "solo {filtrados} de {casos} casos filtrados"
    );
}
