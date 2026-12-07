//! Pruebas del filtro de desbloqueo MBAFF (cláusula 8.7 con `MbaffFrameFlag` 1).

use super::*;
use crate::deblock::{filter_chroma_line, filter_luma_line, Line};
use crate::muestra::Bits8;
use alloc::vec;
use alloc::vec::Vec;

/// Cuadro de prueba: un macrobloque por dirección, sin coeficientes y con un vector por MB (de
/// la lista 0, a la imagen 0; si `mv` está vacío, todos nulos).
struct Cuadro {
    mbs: Vec<Option<MbMbaff>>,
    mv: Vec<(i32, i32)>,
}

impl FuenteMbaff for Cuadro {
    type Id = u32;
    fn mb(&self, addr: usize) -> Result<Option<MbMbaff>, FueraDeRango> {
        self.mbs.get(addr).copied().ok_or(FueraDeRango("mb"))
    }
    fn coeficientes(&self, _: usize, _: usize) -> Result<bool, FueraDeRango> {
        Ok(false)
    }
    fn movimiento(&self, addr: usize, _: usize) -> Result<MovimientoBloque<u32>, FueraDeRango> {
        Ok(MovimientoBloque {
            refs: [Some(0), None],
            mv: [self.mv.get(addr).copied().unwrap_or((0, 0)), (0, 0)],
        })
    }
}

fn mb(campo: bool, qp_prima: u8) -> MbMbaff {
    MbMbaff {
        campo,
        intra: true,
        t8: false,
        qp_prima,
        corte: 0,
        filtro: ModoFiltroCorte::Activo,
        desplazamientos: DesplazamientosFiltro::CERO,
    }
}

/// Generador congruencial para las comparaciones con el filtro de líneas de siempre.
fn siguiente(estado: &mut u32) -> u32 {
    *estado = estado.wrapping_mul(1_103_515_245).wrapping_add(12_345);
    *estado >> 16
}

/// cláusula 6.4.1 al revés: en un par de campo las filas alternan; en uno de cuadro, la mitad de arriba
/// es del superior.
#[test]
fn cada_muestra_cae_en_el_mb_de_su_par_segun_el_modo() {
    // 2 MB de ancho: par 0 de campo, par 1 de cuadro.
    let c = Cuadro {
        mbs: vec![
            Some(mb(true, 26)),
            Some(mb(true, 26)),
            Some(mb(false, 26)),
            Some(mb(false, 26)),
        ],
        mv: Vec::new(),
    };
    let en = |x, y| mb_de_muestra(&c, 2, FORMA_LUMA, (x, y)).unwrap();
    assert_eq!(en(3, 0), Some((0, 3, 0)));
    assert_eq!(en(3, 1), Some((1, 3, 0)));
    assert_eq!(en(3, 31), Some((1, 3, 15)));
    assert_eq!(en(17, 15), Some((2, 1, 15)));
    assert_eq!(en(17, 16), Some((3, 1, 0)));
    // Croma 4:2:0: MB de 8×8.
    let croma = FormaPlano {
        ancho: 8,
        alto: 8,
        sub: (2, 2),
    };
    assert_eq!(
        mb_de_muestra(&c, 2, croma, (9, 9)).unwrap(),
        Some((3, 1, 1))
    );
    assert_eq!(
        mb_de_muestra(&c, 2, croma, (1, 9)).unwrap(),
        Some((1, 1, 4))
    );
}

/// cláusula 8.7.2.1: imágenes, número de vectores y diferencias de 4 cuartos de cuadro (2 en vertical
/// en un macrobloque de campo).
#[test]
fn el_movimiento_da_bs_1_como_dice_la_norma() {
    let m = |refs: [Option<u32>; 2], mv: [(i32, i32); 2]| MovimientoBloque { refs, mv };
    let uno = |r, mv| m([Some(r), None], [mv, (0, 0)]);
    // Un vector cada uno.
    assert!(!movimiento_distinto(
        &uno(1, (0, 0)),
        &uno(1, (3, 3)),
        LIMITE_MV
    ));
    assert!(movimiento_distinto(
        &uno(1, (0, 0)),
        &uno(1, (4, 0)),
        LIMITE_MV
    ));
    assert!(movimiento_distinto(
        &uno(1, (0, 0)),
        &uno(2, (0, 0)),
        LIMITE_MV
    ));
    // La lista no cuenta: lista 0 en uno y lista 1 en otro con la misma imagen.
    assert!(!movimiento_distinto(
        &uno(1, (0, 0)),
        &m([None, Some(1)], [(9, 9), (0, 0)]),
        LIMITE_MV
    ));
    // Vertical de campo: 2 cuartos de campo ya son 4 de cuadro.
    assert!(movimiento_distinto(
        &uno(1, (0, 0)),
        &uno(1, (0, 2)),
        LIMITE_MV_CAMPO
    ));
    assert!(!movimiento_distinto(
        &uno(1, (0, 0)),
        &uno(1, (0, 2)),
        LIMITE_MV
    ));
    // Distinto número de vectores.
    assert!(movimiento_distinto(
        &uno(1, (0, 0)),
        &m([Some(1), Some(2)], [(0, 0); 2]),
        LIMITE_MV
    ));
    // Dos imágenes distintas, cruzadas entre listas: se compara cada una con la suya.
    let p = m([Some(1), Some(2)], [(0, 0), (8, 0)]);
    assert!(!movimiento_distinto(
        &p,
        &m([Some(2), Some(1)], [(8, 0), (0, 0)]),
        LIMITE_MV
    ));
    assert!(movimiento_distinto(
        &p,
        &m([Some(2), Some(1)], [(0, 0), (8, 0)]),
        LIMITE_MV
    ));
    assert!(movimiento_distinto(
        &p,
        &m([Some(1), Some(3)], [(0, 0), (8, 0)]),
        LIMITE_MV
    ));
    // Dos vectores a la misma imagen: hace falta que fallen los dos emparejamientos.
    let p = m([Some(1), Some(1)], [(0, 0), (8, 0)]);
    assert!(!movimiento_distinto(
        &p,
        &m([Some(1), Some(1)], [(8, 0), (0, 0)]),
        LIMITE_MV
    ));
    assert!(movimiento_distinto(
        &p,
        &m([Some(1), Some(1)], [(4, 0), (4, 0)]),
        LIMITE_MV
    ));
}

/// El filtro de un conjunto de muestras coincide con el de líneas de siempre en luma y croma,
/// con todos los `bS` y con QP al azar.
#[test]
fn el_filtro_de_muestras_coincide_con_el_de_lineas() {
    let mut estado = 7;
    for _ in 0..20_000 {
        let base = (siguiente(&mut estado) % 256) as i32;
        let mut linea = [0u8; 8];
        for m in &mut linea {
            let salto = (siguiente(&mut estado) % 24) as i32 - 12;
            *m = (base + salto).clamp(0, 255) as u8;
        }
        let bs = (siguiente(&mut estado) % 4 + 1) as u8;
        let qp = (siguiente(&mut estado) % 52) as i32;
        let u = umbrales(bs, qp, DesplazamientosFiltro::CERO, 1).unwrap();
        let p = [linea[3], linea[2], linea[1], linea[0]].map(i32::from);
        let q = [linea[4], linea[5], linea[6], linea[7]].map(i32::from);
        for croma in [false, true] {
            let mut esperado = linea;
            let l = Line { base: 4, step: 1 };
            if croma {
                filter_chroma_line(
                    &mut esperado,
                    &l,
                    i32::from(bs),
                    u.alfa,
                    u.beta,
                    u.tc0,
                    Bits8,
                );
            } else {
                filter_luma_line(
                    &mut esperado,
                    &l,
                    i32::from(bs),
                    u.alfa,
                    u.beta,
                    u.tc0,
                    Bits8,
                );
            }
            let mut obtenido = linea;
            if let Some((np, nq)) = filtrar_muestras(p, q, u, croma, |v| v.clamp(0, 255)) {
                for i in 0..3 {
                    obtenido[3 - i] = np[i] as u8;
                    obtenido[4 + i] = nq[i] as u8;
                }
            }
            assert_eq!(
                obtenido, esperado,
                "bs {bs} qp {qp} croma {croma} {linea:?}"
            );
        }
    }
}

/// 8.7 paso 3.c: un MB superior de cuadro bajo un par de campo filtra su borde de arriba dos
/// veces en modo campo: con yE 0 contra el campo superior (filas pares) y con yE 1 contra el
/// inferior (filas impares). En modo cuadro, las filas alternas de encima no pasarían β.
#[test]
fn un_mb_de_cuadro_bajo_un_par_de_campo_filtra_su_borde_de_arriba_por_campos() {
    // 1 MB de ancho y 2 pares: el de arriba de campo, el de abajo de cuadro.
    let c = Cuadro {
        mbs: vec![
            Some(mb(true, 40)),
            Some(mb(true, 40)),
            Some(mb(false, 40)),
            Some(mb(false, 40)),
        ],
        mv: Vec::new(),
    };
    let mut y: Vec<u8> = (0..64)
        .flat_map(|fila| {
            [if fila >= 32 {
                70
            } else if fila % 2 == 0 {
                60
            } else {
                90
            }; 16]
        })
        .collect();
    let original = y.clone();
    let planos = PlanosMbaff {
        y: &mut y,
        u: &mut [],
        v: &mut [],
        mb_w: 1,
        mb_h: 4,
        alto_croma: AltoCromaMb::Ocho,
        profundidades: Profundidades::OCHO,
    };
    filtrar_cuadro_mbaff(planos, &c, DesplazamientosQpCroma::default()).unwrap();
    let cambia = |fila: usize| y[fila * 16] != original[fila * 16];
    // yE 0: p0, p1 en las filas 30 y 28 (campo superior), q0, q1 en 32 y 34; yE 1: p0, p1 en
    // 31 y 29 (inferior), q0, q1 en 33 y 35.
    for fila in 28..36 {
        assert!(cambia(fila), "fila {fila}");
    }
    // bS 3 y no 4 (borde horizontal con un MB de campo, cláusula 8.7.2.1): p2 (filas 26 y 27) no cambia.
    // Los MB de campo de arriba son uniformes en cada campo, y lo que queda lejos del borde no
    // cambia.
    for fila in (0..28).chain(44..64) {
        assert!(!cambia(fila), "fila {fila}");
    }
}

/// Borde izquierdo de un MB de cuadro con el par de la izquierda de campo: cada fila tiene su
/// p0 en el MB de su paridad, con su QP (cláusula 8.7.2: qPp es el del MB que contiene p0).
#[test]
fn el_borde_izquierdo_mixto_toma_el_qp_del_mb_de_cada_fila() {
    // 2 MB de ancho y 1 par: a la izquierda de campo (superior QP 40, inferior 0), a la
    // derecha de cuadro con QP 40.
    let c = Cuadro {
        mbs: vec![
            Some(mb(true, 40)),
            Some(mb(true, 0)),
            Some(mb(false, 40)),
            Some(mb(false, 40)),
        ],
        mv: Vec::new(),
    };
    let mut y: Vec<u8> = (0..32)
        .flat_map(|_| (0..32).map(|x| if x < 16 { 60 } else { 70 }))
        .collect();
    let original = y.clone();
    let planos = PlanosMbaff {
        y: &mut y,
        u: &mut [],
        v: &mut [],
        mb_w: 2,
        mb_h: 2,
        alto_croma: AltoCromaMb::Ocho,
        profundidades: Profundidades::OCHO,
    };
    filtrar_cuadro_mbaff(planos, &c, DesplazamientosQpCroma::default()).unwrap();
    // qPav 40 en las filas pares (α 80 > 10): se filtra; 20 en las impares (α 7 ≤ 10): no. Se
    // mira p0 (columna 15): los bordes horizontales del MB de cuadro, que se filtran después, no
    // la tocan.
    for fila in 0..32 {
        let cambia = y[fila * 32 + 15] != original[fila * 32 + 15];
        assert_eq!(cambia, fila % 2 == 0, "fila {fila}");
    }
}

fn inter(campo: bool) -> MbMbaff {
    MbMbaff {
        intra: false,
        ..mb(campo, 26)
    }
}

/// cláusula 8.7.2.1 entre dos pares: sin borde mixto, el vertical de campo da bS 1 con 2 cuartos de
/// campo; con borde mixto, bS 1 aunque el movimiento sea el mismo; intra en borde horizontal
/// con un MB de campo, bS 3.
#[test]
fn bs_entre_pares_de_campo_y_mixtos() {
    let cx = |mbs: Vec<Option<MbMbaff>>, mv: Vec<(i32, i32)>| Cuadro { mbs, mv };
    let bs = |c: &Cuadro, p, q, vertical| {
        Contexto {
            fuente: c,
            mb_w: 1,
            qp: DesplazamientosQpCroma::default(),
        }
        .bs(p, q, vertical)
        .unwrap()
    };
    // Dos pares de campo, uno encima de otro: fila 30 (MB 0, campo superior) y 32 (MB 2).
    let campos = vec![Some(inter(true)); 4];
    let c = cx(campos.clone(), vec![(0, 0), (0, 0), (0, 2), (0, 0)]);
    assert_eq!(bs(&c, (0, 30), (0, 32), false), Some(1));
    let c = cx(campos, vec![(0, 0), (0, 0), (0, 1), (0, 0)]);
    assert_eq!(bs(&c, (0, 30), (0, 32), false), Some(0));
    // Par de cuadro encima de uno de campo: mixto, bS 1 con el mismo movimiento.
    let mixto = vec![
        Some(inter(false)),
        Some(inter(false)),
        Some(inter(true)),
        Some(inter(true)),
    ];
    let c = cx(mixto.clone(), Vec::new());
    assert_eq!(bs(&c, (0, 31), (0, 32), false), Some(1));
    // Dos pares de cuadro: mismo movimiento, bS 0.
    let c = cx(vec![Some(inter(false)); 4], Vec::new());
    assert_eq!(bs(&c, (0, 31), (0, 32), false), Some(0));
    // Intra: borde horizontal mixto, 3; vertical (en otro cuadro de 2 MB de ancho) sería 4.
    let mut intra = mixto;
    intra[2] = Some(mb(true, 26));
    let c = cx(intra, Vec::new());
    assert_eq!(bs(&c, (0, 31), (0, 32), false), Some(3));
}

/// Borde izquierdo de croma de un MB de cuadro con el par de la izquierda de campo: la fila de
/// croma de q0 lleva a la luma del mismo campo (cláusula 8.7.2), así que el bS de las filas de croma pares
/// es el del MB superior de campo (intra: 4) y el de las impares, el del inferior (inter, borde
/// mixto: 1).
#[test]
fn el_borde_izquierdo_mixto_de_croma_sigue_la_paridad_de_cada_fila() {
    let con_qp = |m: MbMbaff| MbMbaff { qp_prima: 40, ..m };
    let c = Cuadro {
        mbs: vec![
            Some(mb(true, 40)),
            Some(con_qp(inter(true))),
            Some(con_qp(inter(false))),
            Some(con_qp(inter(false))),
        ],
        mv: Vec::new(),
    };
    let mut y = vec![0u8; 32 * 32];
    let plano = || -> Vec<u8> {
        (0..16)
            .flat_map(|_| (0..16).map(|x| if x < 8 { 60 } else { 80 }))
            .collect()
    };
    let (mut u, mut v) = (plano(), plano());
    let planos = PlanosMbaff {
        y: &mut y,
        u: &mut u,
        v: &mut v,
        mb_w: 2,
        mb_h: 2,
        alto_croma: AltoCromaMb::Ocho,
        profundidades: Profundidades::OCHO,
    };
    filtrar_cuadro_mbaff(planos, &c, DesplazamientosQpCroma::default()).unwrap();
    // QPY 40 → QPC 36 (tabla 8-15): α 63, β 11, tC0 2 con bS 1. bS 4: p0 = (2·60 + 60 + 80 + 2)
    // >> 2 = 65; bS 1: Δ = (80 − 20 + 4) >> 3 = 8, recortado a tC = 3: p0 = 63.
    for fila in 0..16 {
        let esperado = if fila % 2 == 0 { 65 } else { 63 };
        assert_eq!(u[fila * 16 + 7], esperado, "fila {fila}");
        assert_eq!(v[fila * 16 + 7], esperado, "fila {fila}");
    }
}
