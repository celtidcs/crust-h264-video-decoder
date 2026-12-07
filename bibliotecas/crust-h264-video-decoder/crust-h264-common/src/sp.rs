//! Coeficientes de los macrobloques P de los cortes SP y de los macrobloques SI (UIT-T H.264
//! 08/2024, cláusula 8.6).
//!
//! En estos macrobloques la predicción no se suma al residuo en el dominio de las muestras: se
//! transforma (ec. 8-415), se combina con los niveles en el dominio transformado y se cuantiza con
//! `QSY`/`QSC`. El resultado pasa por el escalado y la transformada inversa de siempre (cláusula 8.5.12)
//! y se recorta; no se le vuelve a sumar la predicción.
//!
//! - SP sin conmutación (cláusula 8.6.1): el residuo se escala con `QPY`/`QPC`, se suma a la predicción
//!   transformada y la suma se cuantiza con `QSY`/`QSC`.
//! - SP de conmutación y SI (cláusula 8.6.2): la predicción transformada se cuantiza con `QSY`/`QSC` y se
//!   le suman los niveles tal cual.
//!
//! Tres lecturas de la norma, contrastadas con el YUV oficial de `SP1_BT_A`
//! (cláusulas 8.6.1 y 8.6.2 de la norma UIT-T H.264, 08/2024):
//! - `Sign(…)` va fuera del desplazamiento en las ecs. 8-425, 8-429, 8-435 y 8-439, como en
//!   8-420 y 8-432 (redondeo simétrico).
//! - El índice de `ChromaDCLevel` y de `c00` en las ecs. 8-428, 8-431, 8-440 y 8-441 es el de
//!   barrido por filas `i · 2 + j`, como en cláusula 8.5.11.1.
//! - El `c00` de la ec. 8-441 se escala como en 8-431: cláusula 8.5.12.1 no vuelve a escalar el DC de
//!   croma (`d00 = c00`).
//!
//! Solo se definen para luma 4×4 y croma 4:2:0 (cuatro bloques de croma por componente): el
//! llamador rechaza cualquier otro formato antes de llegar aquí.

use crate::transform::{
    dequantize, hadamard_2x2, inverse_core, inverse_quant_chroma_dc, pos_group, NORM_ADJUST,
};

/// Coeficientes de un bloque 4×4.
pub const COEFS_4X4: usize = 16;
/// Bloques 4×4 de una componente de croma 4:2:0 (cláusula 6.4.7).
pub const BLOQUES_CROMA_420: usize = 4;

/// `Aij` (ec. 8-417), por grupo de posición: ambos índices pares, ambos impares, el resto.
const A: [i64; 3] = [16, 25, 20];

/// `w` (ec. 8-419): `LevelScale2(m, i, j)` por `m = qs % 6` y grupo de posición (ec. 8-418).
const NIVEL_ESCALA_2: [[i64; 3]; 6] = [
    [13107, 5243, 8066],
    [11916, 4660, 7490],
    [10082, 4194, 6554],
    [9362, 3647, 5825],
    [8192, 3355, 5243],
    [7282, 2893, 4559],
];

/// `weightScale4x4` plano (`Flat_4x4_16`, tabla 7-3): el perfil Extended no lleva matrices de
/// escalado, así que `LevelScale4x4(m, i, j) = 16 · normAdjust4x4(m, i, j)` (ec. 8-313).
const PESO_PLANO: i64 = 16;

/// Desplazamiento de la ec. 8-416 (y 8-424) al sumar el residuo escalado a la predicción.
const DESPLAZAMIENTO_RESIDUO: u32 = 10;
/// Desplazamiento de la ec. 8-428 al sumar el DC de croma escalado (la Hadamard 2×2 dobla).
const DESPLAZAMIENTO_DC_CROMA: u32 = 9;
/// Base de los desplazamientos de cuantización de las ecs. 8-420 y 8-432 (`15 + QS / 6`).
const BASE_CUANT: u32 = 15;
/// Base de los desplazamientos de cuantización del DC de croma, ecs. 8-429 y 8-439 (`16 + QS / 6`).
const BASE_CUANT_DC: u32 = 16;
/// Periodo de los QP (cláusula 8.5.9): `m = qp % 6`, desplazamiento `qp / 6`.
const PERIODO_QP: u8 = 6;

/// Matriz de la transformada directa entera (ec. 8-415).
const CF: [[i64; 4]; 4] = [[1, 1, 1, 1], [2, 1, -1, -2], [1, -1, -1, 1], [1, -2, 2, -1]];

/// Proceso de cláusula 8.6 que toca a un macrobloque.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModoSp {
    /// cláusula 8.6.1: P de un corte SP con `sp_for_switch_flag` 0.
    Primario,
    /// cláusula 8.6.2: P de un corte SP con `sp_for_switch_flag` 1, y SI.
    Conmutacion,
}

/// Parámetros de cuantización de una componente: `qp` (`QPY` o `QPC`, solo en
/// [`ModoSp::Primario`]) y `qs` (`QSY` o `QSC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CuantSp {
    /// `QPY` o `QPC` del macrobloque.
    pub qp: u8,
    /// `QSY` o `QSC` del corte.
    pub qs: u8,
}

/// Transformada directa `cp = Cf · p · Cfᵀ` de un bloque en orden de filas (ec. 8-415).
fn transformada_directa(p: &[i32; COEFS_4X4]) -> [i64; COEFS_4X4] {
    let mut t = [0i64; COEFS_4X4];
    for i in 0..4 {
        for j in 0..4 {
            t[i * 4 + j] = (0..4).map(|k| CF[i][k] * i64::from(p[k * 4 + j])).sum();
        }
    }
    let mut c = [0i64; COEFS_4X4];
    for i in 0..4 {
        for j in 0..4 {
            c[i * 4 + j] = (0..4).map(|k| t[i * 4 + k] * CF[j][k]).sum();
        }
    }
    c
}

/// Grupo de posición de la posición `pos` en orden de filas.
fn grupo(pos: usize) -> usize {
    pos_group(pos / 4, pos % 4)
}

/// `Sign(v) · ((Abs(v) · escala + (1 << (base − 1 + qs / 6))) >> (base + qs / 6))`: la
/// cuantización de las ecs. 8-420, 8-425, 8-429, 8-432, 8-435 y 8-439, con el signo fuera del
/// desplazamiento.
fn cuantizar(v: i64, escala: i64, base: u32, qs: u8) -> i64 {
    let desp = base + u32::from(qs / PERIODO_QP);
    let mag = (v.abs() * escala + (1i64 << (desp - 1))) >> desp;
    v.signum() * mag
}

/// `LevelScale2(qs % 6, i, j)` de la posición `pos` (ec. 8-418).
fn escala_2(qs: u8, pos: usize) -> i64 {
    NIVEL_ESCALA_2[usize::from(qs % PERIODO_QP)][grupo(pos)]
}

/// `LevelScale4x4(qp % 6, i, j)` con la lista plana (ec. 8-313).
fn escala_4x4(qp: u8, pos: usize) -> i64 {
    PESO_PLANO * i64::from(NORM_ADJUST[usize::from(qp % PERIODO_QP)][grupo(pos)])
}

/// `((nivel · LevelScale4x4(qp % 6, i, j) · Aij) << (qp / 6)) >> 10`: el residuo escalado de
/// las ecs. 8-416 y 8-424.
fn residuo_escalado(nivel: i32, qp: u8, pos: usize) -> i64 {
    ((i64::from(nivel) * escala_4x4(qp, pos) * A[grupo(pos)]) << (qp / PERIODO_QP))
        >> DESPLAZAMIENTO_RESIDUO
}

/// Satura a `i32` un coeficiente: con niveles dentro de los límites de la norma no hace falta,
/// pero un flujo corrupto no debe desbordar.
fn a_i32(v: i64) -> i32 {
    i32::try_from(v).unwrap_or(if v < 0 { i32::MIN } else { i32::MAX })
}

/// Escalado y transformada inversa de cláusula 8.5.12 con `qP = qs` (lista plana): devuelve `r`, sin
/// recortar. `dc` sustituye a `d00` si viene (croma: `d00 = c00`, ec. 8-335).
fn reconstruir(c: &[i32; COEFS_4X4], qs: u8, dc: Option<i32>) -> [i32; COEFS_4X4] {
    let mut d = dequantize(c, qs);
    if let Some(v) = dc {
        d[0] = v;
    }
    inverse_core(&d)
}

/// Un bloque 4×4 de luma (cláusula 8.6.1.1 o cláusula 8.6.2.1): `pred` y `niveles` en orden de filas (`niveles`
/// ya desescaneados, cláusula 8.5.6). Devuelve `r` (ec. 8-421/8-434 recorta el llamador con `Clip1Y`).
#[must_use]
pub fn luma_sp(
    pred: &[i32; COEFS_4X4],
    niveles: &[i32; COEFS_4X4],
    q: CuantSp,
    modo: ModoSp,
) -> [i32; COEFS_4X4] {
    let cp = transformada_directa(pred);
    let mut c = [0i32; COEFS_4X4];
    for (pos, cij) in c.iter_mut().enumerate() {
        *cij = a_i32(match modo {
            // ecs. 8-416 y 8-420.
            ModoSp::Primario => cuantizar(
                cp[pos] + residuo_escalado(niveles[pos], q.qp, pos),
                escala_2(q.qs, pos),
                BASE_CUANT,
                q.qs,
            ),
            // ecs. 8-432 y 8-433.
            ModoSp::Conmutacion => {
                i64::from(niveles[pos]) + cuantizar(cp[pos], escala_2(q.qs, pos), BASE_CUANT, q.qs)
            }
        });
    }
    reconstruir(&c, q.qs, None)
}

/// Una componente de croma 4:2:0 (cláusula 8.6.1.2 o cláusula 8.6.2.2): `pred[b]` y `ac[b]` de cada bloque
/// `b = chroma4x4BlkIdx` en orden de filas (`ac[b][0]` no se usa: es la posición del DC), y `dc`
/// los cuatro `ChromaDCLevel` de la componente. Devuelve `r` de cada bloque, sin recortar.
#[must_use]
pub fn croma_sp(
    pred: &[[i32; COEFS_4X4]; BLOQUES_CROMA_420],
    dc: &[i32; BLOQUES_CROMA_420],
    ac: &[[i32; COEFS_4X4]; BLOQUES_CROMA_420],
    q: CuantSp,
    modo: ModoSp,
) -> [[i32; COEFS_4X4]; BLOQUES_CROMA_420] {
    let cp: [[i64; COEFS_4X4]; BLOQUES_CROMA_420] =
        core::array::from_fn(|b| transformada_directa(&pred[b]));
    // DC: Hadamard 2×2 de los DC de la predicción (ec. 8-427), en orden de filas `i · 2 + j`.
    let dcp = hadamard_2x2(&core::array::from_fn(|b| a_i32(cp[b][0])));
    let escala_dc = escala_2(q.qs, 0);
    let dcr: [i32; BLOQUES_CROMA_420] = core::array::from_fn(|k| {
        let p = i64::from(dcp[k]);
        a_i32(match modo {
            // ecs. 8-428 y 8-429.
            ModoSp::Primario => {
                let nivel = ((i64::from(dc[k]) * escala_4x4(q.qp, 0) * A[0])
                    << (q.qp / PERIODO_QP))
                    >> DESPLAZAMIENTO_DC_CROMA;
                cuantizar(p + nivel, escala_dc, BASE_CUANT_DC, q.qs)
            }
            // ecs. 8-439 y 8-440.
            ModoSp::Conmutacion => cuantizar(p, escala_dc, BASE_CUANT_DC, q.qs) + i64::from(dc[k]),
        })
    });
    // ecs. 8-430 y 8-431: Hadamard inversa y escalado del DC. En la conmutación, 8-441 dice que
    // f se copia en c00 sin escalar; se escala igual que en 8-431 porque cláusula 8.5.12.1 (8-335) toma
    // el DC de croma ya escalado (d00 = c00) y f son niveles, como en 8-430. Interpretación
    // documentada en los defectos conocidos (DC de croma de SP y SI, ecuación 8-441).
    let c00 = inverse_quant_chroma_dc(&dcr, q.qs);
    core::array::from_fn(|b| {
        let mut c = [0i32; COEFS_4X4];
        for (pos, cij) in c.iter_mut().enumerate().skip(1) {
            *cij = a_i32(match modo {
                // ecs. 8-424 y 8-425.
                ModoSp::Primario => cuantizar(
                    cp[b][pos] + residuo_escalado(ac[b][pos], q.qp, pos),
                    escala_2(q.qs, pos),
                    BASE_CUANT,
                    q.qs,
                ),
                // ecs. 8-435 y 8-437.
                ModoSp::Conmutacion => {
                    i64::from(ac[b][pos])
                        + cuantizar(cp[b][pos], escala_2(q.qs, pos), BASE_CUANT, q.qs)
                }
            });
        }
        reconstruir(&c, q.qs, Some(c00[b]))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: CuantSp = CuantSp { qp: 28, qs: 27 };

    #[test]
    fn la_transformada_directa_de_un_bloque_plano_solo_deja_el_dc() {
        let c = transformada_directa(&[10; COEFS_4X4]);
        assert_eq!(c[0], 160);
        assert!(c[1..].iter().all(|&v| v == 0));
    }

    #[test]
    fn la_cuantizacion_redondea_igual_a_los_dos_lados_del_cero() {
        // ec. 8-420 con el signo fuera: |v| se cuantiza igual sea cual sea su signo.
        for v in [1i64, 777, 5000, 123_456] {
            for qs in [0u8, 17, 27, 51] {
                let e = escala_2(qs, 5);
                assert_eq!(
                    cuantizar(-v, e, BASE_CUANT, qs),
                    -cuantizar(v, e, BASE_CUANT, qs)
                );
            }
        }
    }

    #[test]
    fn sin_residuo_un_bloque_plano_sale_con_el_valor_cuantizado_a_mano() {
        // Luma plana 100, QS 27 (m 3, desplazamiento 4): cp00 = 16 · 100 = 1600;
        // c00 = (1600 · 9362 + 2^18) >> 19 = 29 (ec. 8-432); d00 = 29 · 16 · 14 = 6496;
        // r = (6496 + 32) >> 6 = 102 en las 16 muestras.
        // Croma plana 60: dcp00 = 4 · 16 · 60 = 3840; dcr = (3840 · 9362 + 2^19) >> 20 = 34
        // (ec. 8-439); c00 = ((34 · 224) << 4) >> 5 = 3808 (ec. 8-431); r = (3808 + 32) >> 6 = 60.
        for modo in [ModoSp::Primario, ModoSp::Conmutacion] {
            let r = luma_sp(&[100; COEFS_4X4], &[0; COEFS_4X4], Q, modo);
            assert!(r.iter().all(|&v| v == 102), "{modo:?}: {r:?}");
            let rc = croma_sp(
                &[[60; COEFS_4X4]; BLOQUES_CROMA_420],
                &[0; BLOQUES_CROMA_420],
                &[[0; COEFS_4X4]; BLOQUES_CROMA_420],
                Q,
                modo,
            );
            assert!(rc.iter().flatten().all(|&v| v == 60), "{modo:?}: {rc:?}");
        }
    }

    #[test]
    fn primario_y_conmutacion_coinciden_cuando_los_niveles_son_la_diferencia_cuantizada() {
        // cláusula 8.6.2 reproduce cláusula 8.6.1 si el SP de conmutación lleva como niveles la diferencia entre
        // la cuantización primaria y la de su propia predicción (la propiedad que da sentido a
        // los cortes SP de conmutación).
        let pred: [i32; COEFS_4X4] = core::array::from_fn(|k| (k as i32 * 13 + 40) % 255);
        let niveles: [i32; COEFS_4X4] = core::array::from_fn(|k| [3, -2, 1, 0][k % 4]);
        let cp = transformada_directa(&pred);
        let dif: [i32; COEFS_4X4] = core::array::from_fn(|pos| {
            let primario = cuantizar(
                cp[pos] + residuo_escalado(niveles[pos], Q.qp, pos),
                escala_2(Q.qs, pos),
                BASE_CUANT,
                Q.qs,
            );
            a_i32(primario - cuantizar(cp[pos], escala_2(Q.qs, pos), BASE_CUANT, Q.qs))
        });
        assert_eq!(
            luma_sp(&pred, &niveles, Q, ModoSp::Primario),
            luma_sp(&pred, &dif, Q, ModoSp::Conmutacion)
        );
    }

    #[test]
    fn el_nivel_dc_de_croma_va_en_orden_de_filas() {
        // Un único nivel en ChromaDCLevel[1] (fila 0, columna 1) separa la mitad izquierda de
        // la derecha de la componente; con el índice traspuesto separaría la de arriba de la
        // de abajo.
        let mut dc = [0; BLOQUES_CROMA_420];
        dc[1] = 4;
        let r = croma_sp(
            &[[128; COEFS_4X4]; BLOQUES_CROMA_420],
            &dc,
            &[[0; COEFS_4X4]; BLOQUES_CROMA_420],
            Q,
            ModoSp::Conmutacion,
        );
        let media = |b: usize| r[b].iter().sum::<i32>();
        assert_eq!(media(0), media(2), "bloques de la izquierda");
        assert_eq!(media(1), media(3), "bloques de la derecha");
        assert_ne!(media(0), media(1));
    }
}
