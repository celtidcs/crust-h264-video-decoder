//! Barreras (b) y (e) de alta profundidad: con más de 8 bits la rejilla de QP del filtro guarda `QP′Y` =
//! `QPY` + `QpBdOffsetY` y el filtro trabaja con `QPY` (UIT-T H.264 08/2024, cláusula 8.7.2.2). Filtrar con
//! la rejilla en `QP′Y` y sus `QpBdOffset` tiene que dar lo mismo que con `QPY` y desplazamientos 0,
//! mientras `QPY` + `qPOffset` no sea negativo (si lo es, con 8 bits `qPI` se recorta en 0 y con más
//! bits no: ese caso lo cubren `qp.rs` del decodificador y la barrera de flujos).
use super::*;

/// Macrobloques de la imagen de prueba.
const MB_W: usize = 3;
/// Ver [`MB_W`].
const MB_H: usize = 2;
/// Imágenes aleatorias por cada `QpBdOffset`.
const CASOS: usize = 40;
/// Menor `QPY` de la prueba: con `qPOffset` >= -12, `QPY` + `qPOffset` >= 0.
const QPY_MIN: u32 = 12;
/// `QpBdOffset` de 9, 10 y 14 bits.
const OFFSETS: [i32; 3] = [6, 12, 36];

/// Generador congruencial reproducible.
struct Azar(u32);

impl Azar {
    /// Un valor de 0 a `n` − 1.
    fn hasta(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) % n
    }
}

/// Un plano con valores medios y algo de ruido, para que el filtro actúe.
fn plano(r: &mut Azar, len: usize) -> Vec<u8> {
    (0..len).map(|_| 120 + r.hasta(16) as u8).collect()
}

/// Filtra la imagen `(y, u, v)` de [`MB_W`] × [`MB_H`] macrobloques intra con la rejilla `mb_qp`.
fn filtrar(
    planos: &(Vec<u8>, Vec<u8>, Vec<u8>),
    mb_qp: &[u8],
    desplazamientos: DesplazamientosQpCroma,
    par: DesplazamientosFiltro,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (mut y, mut u, mut v) = planos.clone();
    let bs: Vec<MbBs> = (0..MB_W * MB_H)
        .map(|i| intra_mb_bs(i % MB_W, i / MB_W))
        .collect();
    let desplazamientos_mb = vec![par; MB_W * MB_H];
    let info = BlockInfo {
        inter: &[],
        nnz: &[],
        mv: &[],
        ref_id: &[],
        mv1: &[],
        ref_id1: &[],
        w4: MB_W * 4,
        t8x8: &[],
        bs: &bs,
        poc0: &[],
        poc1: &[],
        kind: &[],
        desplazamientos: &desplazamientos_mb,
    };
    filter_frame_rows(
        &mut y,
        &mut u,
        &mut v,
        MB_W,
        MB_H,
        0..MB_H,
        mb_qp,
        desplazamientos,
        &info,
    )
    .expect("filtrar");
    (y, u, v)
}

#[test]
fn la_rejilla_en_qp_prima_filtra_como_en_qpy() {
    let mut r = Azar(0x5EED_B3B2);
    let mut filtradas = 0;
    for bd in OFFSETS {
        for _ in 0..CASOS {
            let planos = (
                plano(&mut r, MB_W * MB_H * 256),
                plano(&mut r, MB_W * MB_H * 64),
                plano(&mut r, MB_W * MB_H * 64),
            );
            let qpy: Vec<u8> = (0..MB_W * MB_H)
                .map(|_| (QPY_MIN + r.hasta(52 - QPY_MIN)) as u8)
                .collect();
            let qp_prima: Vec<u8> = qpy.iter().map(|&q| q + bd as u8).collect();
            let (cb, cr) = (r.hasta(25) as i32 - 12, r.hasta(25) as i32 - 12);
            let par =
                DesplazamientosFiltro::nuevo(r.hasta(25) as i32 - 12, r.hasta(25) as i32 - 12)
                    .expect("par en rango");
            let ocho_bits = DesplazamientosQpCroma {
                cb,
                cr,
                ..DesplazamientosQpCroma::default()
            };
            let alta = DesplazamientosQpCroma {
                cb,
                cr,
                qp_bd_luma: bd,
                qp_bd_croma: bd,
            };
            let esperado = filtrar(&planos, &qpy, ocho_bits, par);
            let obtenido = filtrar(&planos, &qp_prima, alta, par);
            assert_eq!(obtenido, esperado, "QpBdOffset {bd}, QPY {qpy:?}");
            if esperado != planos {
                filtradas += 1;
            }
        }
    }
    // La prueba solo vale si el filtro actúa en la mayoría de los casos.
    assert!(
        filtradas > OFFSETS.len() * CASOS / 2,
        "filtradas {filtradas}"
    );
}

/// Con `QPY` negativo, el de croma no se recorta en 0: con 10 bits, `QPY` = −12 y `qPOffset` 0 dan
/// `qPI` = −12 y `QPC` = −12 (cláusula 8.5.8). Junto a un macrobloque de `QPY` 30 (`QPC` 29, tabla 8-15),
/// `qPav` = (−12 + 29 + 1) >> 1 = 9, y no (0 + 29 + 1) >> 1 = 15 como daría el recorte en 0. Con
/// `FilterOffsetA` y `FilterOffsetB` de +10: `indexA` 19 (α = 6) frente a 25 (α = 13) e `indexB` 19
/// (β = 3) frente a 25 (β = 4), tabla 8-16. Con un salto de 10 en el borde y lados planos, el
/// borde solo se filtra con el recorte en 0.
#[test]
fn qpc_negativo_no_se_recorta_en_cero() {
    let bd = 12;
    // Macrobloque 0: QPY −12 (QP′Y 0); macrobloque 1: QPY 30 (QP′Y 42). Una sola fila de dos.
    let (mb_w, mb_h) = (2, 1);
    let mut y = vec![128u8; 16 * 32];
    let salto = 10u8;
    let croma = || -> Vec<u8> {
        (0..8 * 16)
            .map(|i| if i % 16 < 8 { 100 } else { 100 + salto })
            .collect()
    };
    let (mut u, mut v) = (croma(), croma());
    let bs = [intra_mb_bs(0, 0), intra_mb_bs(1, 0)];
    let par = DesplazamientosFiltro::nuevo(10, 10).expect("par en rango");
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
        desplazamientos: &[par, par],
    };
    let desplazamientos = DesplazamientosQpCroma {
        cb: 0,
        cr: 0,
        qp_bd_luma: bd,
        qp_bd_croma: bd,
    };
    filter_frame_rows(
        &mut y,
        &mut u,
        &mut v,
        mb_w,
        mb_h,
        0..mb_h,
        &[0, 42],
        desplazamientos,
        &info,
    )
    .expect("filtrar");
    // α = 6 con indexA 19: |p0 − q0| = 10 >= 6, el borde x = 8 queda intacto. Con el recorte en
    // 0 (α = 13) se habría filtrado.
    for plano in [&u, &v] {
        for fila in plano.chunks(16) {
            assert_eq!(
                (fila[7], fila[8]),
                (100, 100 + salto),
                "QPC negativo recortado en 0"
            );
        }
    }
}
