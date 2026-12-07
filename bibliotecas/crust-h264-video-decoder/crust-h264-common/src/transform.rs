//! Transformadas inversas y desescalado H.264 (AVC / UIT-T H.264) para el decodificador.
//!
//! Este módulo contiene la implementación probadamente segura (`#![forbid(unsafe_code)]`),
//! puramente escalar (sin dependencia de `wide` ni código de codificador muerto), de los
//! procesos de cuantización inversa y transformación del decodificador H.264.
//!
//! Referencias normativas de obligado contraste (Rec. UIT-T H.264 V16 06/2026):
//! - cláusula 8.5.9 «Derivation process for scaling functions», fórmulas (8-313) a (8-318)
//! - clause 8.5.10 «Scaling and transformation process for DC transform coefficients for Intra_16x16 macroblock type», fórmulas (8-320) a (8-322)
//! - clause 8.5.11 «Scaling and transformation process for chroma DC transform coefficients», fórmulas (8-324) a (8-329)
//! - clause 8.5.12 «Scaling and transformation process for residual 4x4 blocks», fórmulas (8-335) a (8-354)
//!   - cláusula 8.5.12.1 «Scaling process for residual 4x4 blocks», fórmulas (8-335) a (8-337)
//!   - cláusula 8.5.12.2 «Transformation process for residual 4x4 blocks», fórmulas (8-338) a (8-354)
//! - clause 8.5.13 «Scaling and transformation process for residual 8x8 blocks», fórmulas (8-356) a (8-406)
//!   - cláusula 8.5.13.1 «Scaling process for residual 8x8 blocks», fórmulas (8-356) a (8-357)
//!   - cláusula 8.5.13.2 «Transformation process for residual 8x8 blocks», fórmulas (8-358) a (8-406)

/// `normAdjust4x4` (norma UIT-T H.264 ec. 8-314/8-315), indexado por `[QP % 6]`
/// y por grupo de posición (véase [`pos_group`]).
pub(crate) const NORM_ADJUST: [[i32; 3]; 6] = [
    [10, 16, 13],
    [11, 18, 14],
    [13, 20, 16],
    [14, 23, 18],
    [16, 25, 20],
    [18, 29, 23],
];

/// Grupo de posición dentro de un bloque 4×4:
/// - 0: ambos índices pares — posiciones (0,0), (0,2), (2,0), (2,2),
/// - 1: ambos índices impares — (1,1), (1,3), (3,1), (3,3),
/// - 2: resto de posiciones.
#[inline]
pub(crate) const fn pos_group(i: usize, j: usize) -> usize {
    match (i % 2, j % 2) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 2,
    }
}

/// `pos_group` evaluado para las 16 posiciones de raster.
pub(crate) const POS_GROUP_FLAT: [usize; 16] = {
    let mut out = [0usize; 16];
    let mut i = 0;
    while i < 4 {
        let mut j = 0;
        while j < 4 {
            out[i * 4 + j] = pos_group(i, j);
            j += 1;
        }
        i += 1;
    }
    out
};

/// Distribución de 8 ranuras correspondiente a la primera mitad de [`POS_GROUP_FLAT`].
#[cfg(test)]
pub(crate) const GROUP8: [usize; 8] = {
    let mut g = [0usize; 8];
    let mut i = 0;
    while i < 8 {
        g[i] = POS_GROUP_FLAT[i];
        i += 1;
    }
    g
};

/// `16 · NORM_ADJUST` precalculado en una tabla plana de 16 elementos por `qp % 6`.
const fn flatten_level_scale() -> [[i32; 16]; 6] {
    let mut out = [[0i32; 16]; 6];
    let mut m = 0;
    while m < 6 {
        let mut idx = 0;
        while idx < 16 {
            out[m][idx] = 16 * NORM_ADJUST[m][POS_GROUP_FLAT[idx]];
            idx += 1;
        }
        m += 1;
    }
    out
}
const LEVEL_SCALE_FLAT: [[i32; 16]; 6] = flatten_level_scale();

/// Mariposa 1D de la transformada inversa 4x4 (filas y columnas de `Ci`, cláusula 8.5.12.2, fórmulas 8-338 a 8-354).
#[inline]
fn inv_1d(d0: i32, d1: i32, d2: i32, d3: i32) -> (i32, i32, i32, i32) {
    let e0 = d0 + d2;
    let e1 = d0 - d2;
    let e2 = (d1 >> 1) - d3;
    let e3 = d1 + (d3 >> 1);
    (e0 + e3, e1 + e2, e1 - e2, e0 - e3)
}

/// Transformada inversa 4×4 más normalización final, convirtiendo coeficientes
/// desescalados en bloque de residuo (UIT-T H.264 cláusula 8.5.12.2, fórmulas 8-338 a 8-354, normalización final ec. 8-354: `(f + 32) >> 6`).
pub fn inverse_core(coeffs: &[i32; 16]) -> [i32; 16] {
    let mut m = *coeffs;
    // Filas primero, luego columnas. El orden **no** es intercambiable: el
    // redondeo/truncamiento `>> 1` dentro de `inv_1d` hace que la transformada entera no
    // sea separable, por lo que la norma (cláusula 8.5.12.2 — transformada horizontal de filas,
    // luego vertical de columnas) y el decodificador deben coincidir con exactitud.
    // (Una pasada que procese primero las columnas diverge en ±1 en bloques
    // asimétricos, lo que solo se manifiesta con QP bajo o contenido de alta frecuencia).
    for r in 0..4 {
        let (a, b, c, d) = inv_1d(m[r * 4], m[r * 4 + 1], m[r * 4 + 2], m[r * 4 + 3]);
        m[r * 4] = a;
        m[r * 4 + 1] = b;
        m[r * 4 + 2] = c;
        m[r * 4 + 3] = d;
    }
    for c in 0..4 {
        let (a, b, cc, d) = inv_1d(m[c], m[4 + c], m[8 + c], m[12 + c]);
        m[c] = a;
        m[4 + c] = b;
        m[8 + c] = cc;
        m[12 + c] = d;
    }
    for v in m.iter_mut() {
        *v = (*v + 32) >> 6;
    }
    m
}

/// Descuantiza coeficientes 4x4 según UIT-T H.264 cláusula 8.5.12.1 (fórmulas 8-335 a 8-337).
pub fn dequantize(levels: &[i32; 16], qp: u8) -> [i32; 16] {
    let m = (qp % 6) as usize;
    let shift = (qp / 6) as i32;
    let ls = &LEVEL_SCALE_FLAT[m];
    let mut out = [0i32; 16];
    #[cfg(all(target_arch = "x86_64", feature = "asm"))]
    if rusty_h264_accel::dequant_4x4(&mut out, levels, ls, qp) {
        return out;
    }
    if qp >= 24 {
        let sh = shift - 4;
        for idx in 0..16 {
            out[idx] = levels[idx].wrapping_mul(ls[idx]) << sh;
        }
    } else {
        let add = 1 << (3 - shift);
        let sh = 4 - shift;
        for idx in 0..16 {
            out[idx] = levels[idx].wrapping_mul(ls[idx]).wrapping_add(add) >> sh;
        }
    }
    out
}

/// Zig-zag 4×4: posición de escaneo → posición en raster (UIT-T Tabla 8-13).
pub const ZIG4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Fusión de des-escaneo y descuantización que procesa exclusivamente coeficientes significativos.
#[inline]
pub fn dequant_scatter_4x4(
    scan: &[i32; 16],
    nnz: u8,
    ac_shift: usize,
    qp: u8,
    weight: Option<&[i32; 16]>,
) -> [i32; 16] {
    let m = (qp % 6) as usize;
    let shift = (qp / 6) as i32;
    let mut out = [0i32; 16];
    let mut seen = 0u8;
    let mut i = 0usize;
    while seen < nnz && i + ac_shift < 16 {
        let v = scan[i];
        if v != 0 {
            let pos = ZIG4[i + ac_shift];
            let ls = match weight {
                Some(w) => w[pos] * NORM_ADJUST[m][POS_GROUP_FLAT[pos]],
                None => LEVEL_SCALE_FLAT[m][pos],
            };
            out[pos] = if qp >= 24 {
                v.wrapping_mul(ls) << (shift - 4)
            } else {
                v.wrapping_mul(ls).wrapping_add(1 << (3 - shift)) >> (4 - shift)
            };
            seen += 1;
        }
        i += 1;
    }
    out
}

/// Descuantiza únicamente la posición 0 (DC) de un bloque 4×4 para la vía rápida DC-only.
#[inline]
pub fn dequantize_dc4(level: i32, qp: u8, weight0: Option<i32>) -> i32 {
    let m = (qp % 6) as usize;
    let shift = (qp / 6) as i32;
    let ls0 = match weight0 {
        Some(w) => w * NORM_ADJUST[m][POS_GROUP_FLAT[0]],
        None => LEVEL_SCALE_FLAT[m][0],
    };
    if qp >= 24 {
        level.wrapping_mul(ls0) << (shift - 4)
    } else {
        level.wrapping_mul(ls0).wrapping_add(1 << (3 - shift)) >> (4 - shift)
    }
}

/// Descuantiza con matriz de escalado por posición (`weightScale4x4` en orden raster).
pub fn dequantize_weighted(levels: &[i32; 16], qp: u8, weight: &[i32; 16]) -> [i32; 16] {
    let m = (qp % 6) as usize;
    let shift = (qp / 6) as i32;
    let ls: [i32; 16] =
        core::array::from_fn(|idx| weight[idx] * NORM_ADJUST[m][POS_GROUP_FLAT[idx]]);
    let mut out = [0i32; 16];
    if qp >= 24 {
        let sh = shift - 4;
        for idx in 0..16 {
            out[idx] = levels[idx].wrapping_mul(ls[idx]) << sh;
        }
    } else {
        let add = 1 << (3 - shift);
        let sh = 4 - shift;
        for idx in 0..16 {
            out[idx] = levels[idx].wrapping_mul(ls[idx]).wrapping_add(add) >> sh;
        }
    }
    out
}

/// Constantes precalculadas de descuantización por QP para bloques 4×4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DequantQp {
    pub ls: [i32; 16],
    pub add: i32,
    pub sr: i32,
}

impl DequantQp {
    /// Constantes planas (sin lista de escalado) para `qp`.
    pub const fn flat(qp: u8) -> Self {
        let m = (qp % 6) as usize;
        let shift = (qp / 6) as i32;
        let mut ls = [0i32; 16];
        let mut i = 0;
        while i < 16 {
            ls[i] = if qp >= 24 {
                LEVEL_SCALE_FLAT[m][i] << (shift - 4)
            } else {
                LEVEL_SCALE_FLAT[m][i]
            };
            i += 1;
        }
        if qp >= 24 {
            Self { ls, add: 0, sr: 0 }
        } else {
            Self {
                ls,
                add: 1 << (3 - shift),
                sr: 4 - shift,
            }
        }
    }

    /// Constantes con matriz de escalado.
    pub fn weighted(qp: u8, weight: &[i32; 16]) -> Self {
        let m = (qp % 6) as usize;
        let shift = (qp / 6) as i32;
        let ls: [i32; 16] = core::array::from_fn(|idx| {
            let w = weight[idx] * NORM_ADJUST[m][POS_GROUP_FLAT[idx]];
            if qp >= 24 {
                w << (shift - 4)
            } else {
                w
            }
        });
        if qp >= 24 {
            Self { ls, add: 0, sr: 0 }
        } else {
            Self {
                ls,
                add: 1 << (3 - shift),
                sr: 4 - shift,
            }
        }
    }

    /// Aplica descuantización densa a un bloque en orden raster.
    pub fn apply(&self, raster: &[i32; 16]) -> [i32; 16] {
        core::array::from_fn(|i| {
            (raster[i].wrapping_mul(self.ls[i]).wrapping_add(self.add)) >> self.sr
        })
    }
}

/// Mayor `QP′` de luma o croma: 51 + `QpBdOffset` de 14 bits, 36 (UIT-T H.264 08/2024, ecuaciones
/// 7-4 y 7-38; `bit_depth_*_minus8` llega a 6, cláusula 7.4.2.1.1).
pub const QP_PRIMA_MAX: u8 = 87;
/// Entradas de las tablas planas por `QP′`, de 0 a [`QP_PRIMA_MAX`].
const QP_PRIMA_NUM: usize = QP_PRIMA_MAX as usize + 1;

/// Tabla global de constantes planas de descuantización 4x4 para cada `QP′` de 0 a 87.
pub const DQ_FLAT: [DequantQp; QP_PRIMA_NUM] = {
    let mut t = [DequantQp {
        ls: [0; 16],
        add: 0,
        sr: 0,
    }; QP_PRIMA_NUM];
    let mut q = 0;
    while q < QP_PRIMA_NUM {
        t[q] = DequantQp::flat(q as u8);
        q += 1;
    }
    t
};

// ---- Transformada 8×8 (Perfil High, norma cláusula 8.5.13) ----

/// `normAdjust8x8` (norma UIT-T H.264 cláusula 8.5.9, ec. 8-317 y matriz 8-318),
/// indexado por `[QP % 6]` y por grupo de posición 8×8.
const NORM_ADJUST_8X8: [[i32; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// Grupo de posición dentro de un bloque 8×8 (seis grupos, norma cláusula 8.5.9).
#[inline]
pub(crate) const fn pos_group_8x8(i: usize, j: usize) -> usize {
    let (i4, j4) = (i % 4, j % 4);
    if i4 == 0 && j4 == 0 {
        0
    } else if i % 2 == 1 && j % 2 == 1 {
        1
    } else if i4 == 2 && j4 == 2 {
        2
    } else if (i4 == 0 && j % 2 == 1) || (i % 2 == 1 && j4 == 0) {
        3
    } else if (i4 == 0 && j4 == 2) || (i4 == 2 && j4 == 0) {
        4
    } else {
        5
    }
}

/// `pos_group_8x8` aplanado sobre las 64 posiciones de raster.
pub(crate) const POS_GROUP_8X8_FLAT: [usize; 64] = {
    let mut out = [0usize; 64];
    let mut i = 0;
    while i < 8 {
        let mut j = 0;
        while j < 8 {
            out[i * 8 + j] = pos_group_8x8(i, j);
            j += 1;
        }
        i += 1;
    }
    out
};

/// Mariposa 1D de la transformada inversa 8×8 (norma cláusula 8.5.13.2, fórmulas 8-358 a 8-406; pasada horizontal 8-358..8-381).
#[inline]
fn inv_1d_8x8(d: &[i32; 8]) -> [i32; 8] {
    let a0 = d[0] + d[4];
    let a4 = d[0] - d[4];
    let a2 = (d[2] >> 1) - d[6];
    let a6 = d[2] + (d[6] >> 1);
    let b0 = a0 + a6;
    let b2 = a4 + a2;
    let b4 = a4 - a2;
    let b6 = a0 - a6;
    let a1 = -d[3] + d[5] - d[7] - (d[7] >> 1);
    let a3 = d[1] + d[7] - d[3] - (d[3] >> 1);
    let a5 = -d[1] + d[7] + d[5] + (d[5] >> 1);
    let a7 = d[3] + d[5] + d[1] + (d[1] >> 1);
    let b1 = a1 + (a7 >> 2);
    let b7 = a7 - (a1 >> 2);
    let b3 = a3 + (a5 >> 2);
    let b5 = (a3 >> 2) - a5;
    [
        b0 + b7,
        b2 + b5,
        b4 + b3,
        b6 + b1,
        b6 - b1,
        b4 - b3,
        b2 - b5,
        b0 - b7,
    ]
}

/// Transformada inversa 8×8 más normalización final (norma cláusula 8.5.13.2, pasada vertical 8-382..8-405 y normalización final `(x + 32) >> 6`, ec. 8-406).
pub fn inverse_core_8x8(coeffs: &[i32; 64]) -> [i32; 64] {
    let mut m = *coeffs;
    for r in 0..8 {
        let row: [i32; 8] = core::array::from_fn(|k| m[r * 8 + k]);
        let o = inv_1d_8x8(&row);
        for k in 0..8 {
            m[r * 8 + k] = o[k];
        }
    }
    for c in 0..8 {
        let col: [i32; 8] = core::array::from_fn(|k| m[k * 8 + c]);
        let o = inv_1d_8x8(&col);
        for k in 0..8 {
            m[k * 8 + c] = o[k];
        }
    }
    for v in m.iter_mut() {
        *v = (*v + 32) >> 6;
    }
    m
}

/// Constantes precalculadas de descuantización por (QP, lista) para bloques 8x8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dequant8Qp {
    pub ls: [i32; 64],
    pub add: i32,
    pub sr: i32,
}

impl Dequant8Qp {
    pub const fn build(qp: u8, weight: &[i32; 64]) -> Self {
        let m = (qp % 6) as usize;
        let shift = (qp / 6) as i32;
        let mut ls = [0i32; 64];
        let mut i = 0;
        while i < 64 {
            let w = weight[i] * NORM_ADJUST_8X8[m][POS_GROUP_8X8_FLAT[i]];
            ls[i] = if qp >= 36 { w << (shift - 6) } else { w };
            i += 1;
        }
        if qp >= 36 {
            Self { ls, add: 0, sr: 0 }
        } else {
            Self {
                ls,
                add: 1 << (5 - shift),
                sr: 6 - shift,
            }
        }
    }
}

/// Constantes de descuantización plana 8x8 para cada `QP′` de 0 a 87. Es `static` y no `const`: con
/// 88 entradas de 64 coeficientes, una `const` se copiaría en cada uso (`clippy::large_const_arrays`).
pub static DQ8_FLAT: [Dequant8Qp; QP_PRIMA_NUM] = {
    let mut t = [Dequant8Qp {
        ls: [0; 64],
        add: 0,
        sr: 0,
    }; QP_PRIMA_NUM];
    let mut q = 0;
    while q < QP_PRIMA_NUM {
        t[q] = Dequant8Qp::build(q as u8, &[16i32; 64]);
        q += 1;
    }
    t
};

/// Descuantización densa 8x8 con constantes precalculadas (cláusula 8.5.13.1, ecs. 8-356..8-357).
#[inline]
pub fn dequantize_8x8_dq(levels: &[i32; 64], q: &Dequant8Qp) -> [i32; 64] {
    core::array::from_fn(|i| (levels[i].wrapping_mul(q.ls[i]).wrapping_add(q.add)) >> q.sr)
}

/// Descuantización y transformada inversa combinada 8x8 con constantes precalculadas.
#[inline]
pub fn inverse_quant_8x8_dq(levels: &[i32; 64], q: &Dequant8Qp) -> [i32; 64] {
    inverse_core_8x8(&dequantize_8x8_dq(levels, q))
}

// ---- Transformadas DC secundarias para luma I_16x16 y croma (Hadamard) ----

/// Mariposa 1D de 4 puntos para Hadamard.
#[inline]
fn hadamard_1d(a: i32, b: i32, c: i32, d: i32) -> (i32, i32, i32, i32) {
    (a + b + c + d, a + b - c - d, a - b - c + d, a - b + c - d)
}

/// Transformada Hadamard 4×4 para el bloque DC de luma I_16x16 (cláusula 8.5.10, ec. 8-320).
pub fn hadamard_4x4(block: &[i32; 16]) -> [i32; 16] {
    let mut m = *block;
    for r in 0..4 {
        let (a, b, c, d) = hadamard_1d(m[r * 4], m[r * 4 + 1], m[r * 4 + 2], m[r * 4 + 3]);
        m[r * 4] = a;
        m[r * 4 + 1] = b;
        m[r * 4 + 2] = c;
        m[r * 4 + 3] = d;
    }
    for c in 0..4 {
        let (a, b, cc, d) = hadamard_1d(m[c], m[4 + c], m[8 + c], m[12 + c]);
        m[c] = a;
        m[4 + c] = b;
        m[8 + c] = cc;
        m[12 + c] = d;
    }
    m
}

/// Desescalado y transformada inversa del bloque DC de luma I_16x16 (cláusula 8.5.10, ecs. 8-321..8-322).
pub fn inverse_quant_luma_dc(levels: &[i32; 16], qp: u8) -> [i32; 16] {
    let g = hadamard_4x4(levels);
    let m = (qp % 6) as usize;
    let shift = (qp / 6) as i32;
    let level_scale = 16 * NORM_ADJUST[m][0];
    let mut out = [0i32; 16];
    for (o, &gv) in out.iter_mut().zip(g.iter()) {
        *o = if qp >= 36 {
            gv.wrapping_mul(level_scale) << (shift - 6)
        } else {
            gv.wrapping_mul(level_scale).wrapping_add(1 << (5 - shift)) >> (6 - shift)
        };
    }
    out
}

/// `inverse_quant_luma_dc` con peso de matriz de escalado.
pub fn inverse_quant_luma_dc_weighted(levels: &[i32; 16], qp: u8, w00: i32) -> [i32; 16] {
    let g = hadamard_4x4(levels);
    let m = (qp % 6) as usize;
    let shift = (qp / 6) as i32;
    let level_scale = w00 * NORM_ADJUST[m][0];
    let mut out = [0i32; 16];
    for (o, &gv) in out.iter_mut().zip(g.iter()) {
        *o = if qp >= 36 {
            gv.wrapping_mul(level_scale) << (shift - 6)
        } else {
            gv.wrapping_mul(level_scale).wrapping_add(1 << (5 - shift)) >> (6 - shift)
        };
    }
    out
}

/// `weightScale4x4(0, 0)` de una lista de escalado plana (`Flat_4x4_16`, tabla 7-3).
pub const PESO_LISTA_PLANA: i32 = 16;

/// Reconstrucción fusionada de DC de luma I_16x16 desde orden de escaneo.
pub fn inverse_quant_luma_dc_scan(scan: &[i32; 16], qp: u8, w00: Option<i32>) -> [i32; 16] {
    #[cfg(accel)]
    {
        let m = (qp % 6) as usize;
        let shift = (qp / 6) as i32;
        let ls0 = w00.unwrap_or(PESO_LISTA_PLANA) * NORM_ADJUST[m][0];
        let (ls, add, sr) = if qp >= 36 {
            (ls0 << (shift - 6), 0, 0)
        } else {
            (ls0, 1 << (5 - shift), 6 - shift)
        };
        rusty_h264_accel::luma_dc_from_scan(scan, ls, add, sr)
    }
    #[cfg(not(accel))]
    {
        let raster = crate::cavlc::un_scan_4x4_dcac(scan);
        match w00 {
            Some(w) => inverse_quant_luma_dc_weighted(&raster, qp, w),
            None => inverse_quant_luma_dc(&raster, qp),
        }
    }
}

/// Hadamard 2×2 para bloques DC de croma (involución a escala, cláusula 8.5.11.1, ec. 8-324).
pub fn hadamard_2x2(dc: &[i32; 4]) -> [i32; 4] {
    let (a, b, c, d) = (dc[0], dc[1], dc[2], dc[3]);
    [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d]
}

/// Desescalado y transformada inversa del bloque DC de croma (cláusula 8.5.11.2, ec. 8-326).
pub fn inverse_quant_chroma_dc(levels: &[i32; 4], qp: u8) -> [i32; 4] {
    let g = hadamard_2x2(levels);
    let m = (qp % 6) as usize;
    let shift = (qp / 6) as i32;
    let level_scale = 16 * NORM_ADJUST[m][0];
    let mut out = [0i32; 4];
    for (o, &gv) in out.iter_mut().zip(g.iter()) {
        *o = (gv.wrapping_mul(level_scale) << shift) >> 5;
    }
    out
}

/// `inverse_quant_chroma_dc` con peso de matriz de escalado.
pub fn inverse_quant_chroma_dc_weighted(levels: &[i32; 4], qp: u8, w00: i32) -> [i32; 4] {
    let g = hadamard_2x2(levels);
    let m = (qp % 6) as usize;
    let shift = (qp / 6) as i32;
    let level_scale = w00 * NORM_ADJUST[m][0];
    let mut out = [0i32; 4];
    for (o, &gv) in out.iter_mut().zip(g.iter()) {
        *o = (gv.wrapping_mul(level_scale) << shift) >> 5;
    }
    out
}

/// Posición en el bloque 2×4 (4 filas de 2, índice `2·i + j` de `cij`) de cada `ChromaDCLevel[k]`
/// del DC de croma 4:2:2: escaneo inverso de la ec. 8-305 (UIT-T H.264 08/2024, cláusula 8.5.11).
pub const ESCANEO_DC_CROMA_422: [usize; 8] = [0, 2, 1, 4, 6, 3, 5, 7];

/// `qPDC − qP` del DC de croma 4:2:2 (ec. 8-327).
const DESPLAZAMIENTO_QP_DC_422: u8 = 3;

/// `qPDC` a partir del cual el DC 4:2:2 se escala con desplazamiento a la izquierda (ec. 8-328).
const QP_DC_422_SIN_REDONDEO: u8 = 36;

/// Transformada inversa del DC de croma 2×4 (ec. 8-325): `f = A4 · c · A2`, con `c` y `f` en orden
/// de filas (4 filas de 2). En `i64`: con niveles no conformes la suma no desborda.
fn hadamard_2x4(c: &[i32; 8]) -> [i64; 8] {
    let col = |j: usize| -> [i64; 4] {
        let (a, b, cc, d) = (
            i64::from(c[j]),
            i64::from(c[2 + j]),
            i64::from(c[4 + j]),
            i64::from(c[6 + j]),
        );
        [
            a + b + cc + d,
            a + b - cc - d,
            a - b - cc + d,
            a - b + cc - d,
        ]
    };
    let (g0, g1) = (col(0), col(1));
    let mut f = [0i64; 8];
    for i in 0..4 {
        f[2 * i] = g0[i] + g1[i];
        f[2 * i + 1] = g0[i] - g1[i];
    }
    f
}

/// Escalado y transformada inversa del DC de croma 4:2:2 (cláusula 8.5.11, ecs. 8-305 y 8-325 a 8-329).
///
/// - `niveles`: `ChromaDCLevel` de un componente en orden de lectura (8 valores).
/// - `qp`: `QP′C` del componente (sin el `+ 3`, que se suma aquí: `qPDC`).
/// - `w00`: `weightScale4x4(0, 0)` de la lista de croma del macrobloque (16 si es plana).
///
/// Devuelve `dcC` en orden de filas, `dcC[2·i + j]`, que va al bloque 4×4 `chroma4x4BlkIdx = 2·i + j`
/// (figura 8-7 b). La errata del texto en 8-329 («+ 25 − qPDC / 6») es `2^(5 − qPDC / 6)`,
/// contrastada con el decodificador de referencia JM 19.0 (cláusula 8.5.11.1, ecuación 8-330). Se calcula en `i64`: con
/// 14 bits `qPDC` llega a 78 y el producto desplazado no cabe en `i32`; un flujo conforme da
/// `|dcC| ≤ 2^21` y el valor se convierte sin pérdida.
#[must_use]
pub fn inverse_quant_chroma_dc_422(niveles: &[i32; 8], qp: u8, w00: i32) -> [i32; 8] {
    let mut c = [0i32; 8];
    for (k, &pos) in ESCANEO_DC_CROMA_422.iter().enumerate() {
        c[pos] = niveles[k];
    }
    let f = hadamard_2x4(&c);
    let qp_dc = qp + DESPLAZAMIENTO_QP_DC_422;
    let escala = i64::from(w00) * i64::from(NORM_ADJUST[usize::from(qp_dc % 6)][0]);
    let sexto = u32::from(qp_dc / 6);
    let mut out = [0i32; 8];
    for (o, &fv) in out.iter_mut().zip(f.iter()) {
        let v = if qp_dc >= QP_DC_422_SIN_REDONDEO {
            fv.wrapping_mul(escala).wrapping_shl(sexto - 6)
        } else {
            (fv.wrapping_mul(escala) + (1i64 << (5 - sexto))) >> (6 - sexto)
        };
        // Conforme: |dcC| ≤ 2^(7+bitDepth) (cláusula 8.5.11.2); un flujo que no cumpla no provoca pánico.
        #[allow(clippy::cast_possible_truncation)]
        {
            *o = v as i32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oráculo directo de cláusula 8.5.11 para 4:2:2: matrices de 8-325 como productos explícitos y
    /// 8-328/8-329 con `2^(5 − qPDC/6)`; `LevelScale4x4(m, 0, 0) = w00 · v[m][0]` con la tabla
    /// 8-315 escrita aquí aparte.
    fn dc_422_normativo(niveles: &[i32; 8], qp: u8, w00: i64) -> [i64; 8] {
        const V0: [i64; 6] = [10, 11, 13, 14, 16, 18];
        const A4: [[i64; 4]; 4] = [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1], [1, -1, 1, -1]];
        const A2: [[i64; 2]; 2] = [[1, 1], [1, -1]];
        let l = |k: usize| i64::from(niveles[k]);
        let c = [[l(0), l(2)], [l(1), l(5)], [l(3), l(6)], [l(4), l(7)]];
        let mut f = [[0i64; 2]; 4];
        for (i, fila) in f.iter_mut().enumerate() {
            for (j, fij) in fila.iter_mut().enumerate() {
                for k in 0..4 {
                    for m in 0..2 {
                        *fij += A4[i][k] * c[k][m] * A2[m][j];
                    }
                }
            }
        }
        let qpdc = i64::from(qp) + 3;
        let ls = w00 * V0[(qpdc % 6) as usize];
        let mut out = [0i64; 8];
        for i in 0..4 {
            for j in 0..2 {
                out[2 * i + j] = if qpdc >= 36 {
                    (f[i][j] * ls) << (qpdc / 6 - 6)
                } else {
                    (f[i][j] * ls + (1 << (5 - qpdc / 6))) >> (6 - qpdc / 6)
                };
            }
        }
        out
    }

    /// DC de croma 4:2:2 contra el oráculo en las dos ramas de 8-328/8-329, con lista plana y
    /// con peso, y QP′C de 0 a 75 (14 bits).
    #[test]
    fn dc_croma_422_coincide_con_la_norma() {
        let mut estado = 0x9e37_79b9u32;
        let mut sig = || {
            estado = estado.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            estado
        };
        for qp in 0u8..=75 {
            for w00 in [16i32, 1, 37, 255] {
                for _ in 0..20 {
                    let mut n = [0i32; 8];
                    for v in &mut n {
                        *v = (sig() % 401) as i32 - 200;
                    }
                    let esperado = dc_422_normativo(&n, qp, i64::from(w00));
                    let obtenido = inverse_quant_chroma_dc_422(&n, qp, w00);
                    for (o, e) in obtenido.iter().zip(esperado) {
                        if let Ok(e32) = i32::try_from(e) {
                            assert_eq!(*o, e32, "qp={qp} w00={w00} n={n:?}");
                        }
                    }
                }
            }
        }
    }

    /// Un solo nivel en cada posición del escaneo 8-305 va a la posición `cij` de la norma: con
    /// `ChromaDCLevel[k] = 1` y el resto 0, `f` tiene los signos de la columna de `c` elegida.
    #[test]
    fn dc_croma_422_escaneo_8_305() {
        // qP′C 33 -> qPDC 36: rama sin redondeo, desplazamiento 0, LevelScale 16·10 = 160.
        for k in 0..8 {
            let mut n = [0i32; 8];
            n[k] = 1;
            let esperado = dc_422_normativo(&n, 33, 16);
            let obtenido = inverse_quant_chroma_dc_422(&n, 33, 16);
            assert_eq!(obtenido.map(i64::from), esperado, "k={k}");
        }
        // ChromaDCLevel[1] es c10: fila 1 de A4 -> f = 160 · [1, 1, 1, 1, -1, -1, -1, -1].
        let mut n = [0i32; 8];
        n[1] = 1;
        assert_eq!(
            inverse_quant_chroma_dc_422(&n, 33, 16),
            [160, 160, 160, 160, -160, -160, -160, -160]
        );
        // ChromaDCLevel[2] es c01: columna 1 de A2 -> signos alternos por columna.
        let mut n = [0i32; 8];
        n[2] = 1;
        assert_eq!(
            inverse_quant_chroma_dc_422(&n, 33, 16),
            [160, -160, 160, -160, 160, -160, 160, -160]
        );
    }

    /// Oráculo normativo de desescalado 4x4 según Rec. UIT-T H.264 (V16) (06/2026),
    /// cláusula 8.5.12.1 «Scaling process for residual 4x4 blocks», fórmulas (8-335) a (8-337).
    /// El oráculo incorpora su propia tabla independiente (cláusula 8.5.9, ec. 8-313)
    /// para asegurar el contraste independiente ante cualquier alteración de [`NORM_ADJUST`].
    fn dequantize_4x4_normativo(levels: &[i32; 16], qp: u8, weight: &[i32; 16]) -> [i32; 16] {
        const SPEC_NORM_ADJUST_4X4: [[i32; 3]; 6] = [
            [10, 16, 13],
            [11, 18, 14],
            [13, 20, 16],
            [14, 23, 18],
            [16, 25, 20],
            [18, 29, 23],
        ];
        let m = (qp % 6) as usize;
        let shift = (qp / 6) as i32;
        let mut out = [0i32; 16];
        if qp >= 24 {
            let sh = shift - 4;
            for idx in 0..16 {
                let ls = weight[idx] * SPEC_NORM_ADJUST_4X4[m][POS_GROUP_FLAT[idx]];
                out[idx] = (levels[idx] * ls) << sh;
            }
        } else {
            let add = 1 << (3 - shift);
            let sh = 4 - shift;
            for idx in 0..16 {
                let ls = weight[idx] * SPEC_NORM_ADJUST_4X4[m][POS_GROUP_FLAT[idx]];
                out[idx] = (levels[idx] * ls + add) >> sh;
            }
        }
        out
    }

    #[test]
    fn norm_adjust_4x4_matches_spec_equation_8_313() {
        const SPEC_NORM_ADJUST_4X4: [[i32; 3]; 6] = [
            [10, 16, 13],
            [11, 18, 14],
            [13, 20, 16],
            [14, 23, 18],
            [16, 25, 20],
            [18, 29, 23],
        ];
        assert_eq!(NORM_ADJUST, SPEC_NORM_ADJUST_4X4);
    }

    #[test]
    fn dequant_qp_constants_match_dequantize() {
        let mut seed = 11u32;
        for qp in 0..52u8 {
            let mut lv = [0i32; 16];
            for v in lv.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = ((seed >> 8) as i32 % 4001) - 2000;
            }
            assert_eq!(
                DQ_FLAT[qp as usize].apply(&lv),
                dequantize(&lv, qp),
                "qp {qp}"
            );
            assert_eq!(
                dequantize(&lv, qp),
                dequantize_4x4_normativo(&lv, qp, &[16i32; 16]),
                "normativo 4x4 flat qp {qp}"
            );
            let w: [i32; 16] = core::array::from_fn(|i| 6 + (i as i32 * 7) % 25);
            assert_eq!(
                DequantQp::weighted(qp, &w).apply(&lv),
                dequantize_weighted(&lv, qp, &w),
                "weighted qp {qp}"
            );
            assert_eq!(
                dequantize_weighted(&lv, qp, &w),
                dequantize_4x4_normativo(&lv, qp, &w),
                "normativo 4x4 weighted qp {qp}"
            );
        }
    }

    /// Oráculo normativo de desescalado 8x8 según Rec. UIT-T H.264 (V16) (06/2026),
    /// cláusula 8.5.13.1 «Scaling process for residual 8x8 blocks», fórmulas (8-356) y (8-357).
    /// El oráculo incorpora su propia tabla independiente (cláusula 8.5.9, ec. 8-317)
    /// para garantizar el contraste independiente de [`NORM_ADJUST_8X8`].
    fn dequantize_8x8_normativo(levels: &[i32; 64], qp: u8, weight: &[i32; 64]) -> [i32; 64] {
        const SPEC_NORM_ADJUST_8X8: [[i32; 6]; 6] = [
            [20, 18, 32, 19, 25, 24],
            [22, 19, 35, 21, 28, 26],
            [26, 23, 42, 24, 33, 31],
            [28, 25, 45, 26, 35, 33],
            [32, 28, 51, 30, 40, 38],
            [36, 32, 58, 34, 46, 43],
        ];
        let m = (qp % 6) as usize;
        let shift = (qp / 6) as i32;
        let mut out = [0i32; 64];
        if qp >= 36 {
            let sh = shift - 6;
            for idx in 0..64 {
                let ls = weight[idx] * SPEC_NORM_ADJUST_8X8[m][POS_GROUP_8X8_FLAT[idx]];
                out[idx] = (levels[idx] * ls) << sh;
            }
        } else {
            let add = 1 << (5 - shift);
            let sh = 6 - shift;
            for idx in 0..64 {
                let ls = weight[idx] * SPEC_NORM_ADJUST_8X8[m][POS_GROUP_8X8_FLAT[idx]];
                out[idx] = (levels[idx] * ls + add) >> sh;
            }
        }
        out
    }

    #[test]
    fn norm_adjust_8x8_matches_spec_equation_8_317() {
        const SPEC_NORM_ADJUST_8X8: [[i32; 6]; 6] = [
            [20, 18, 32, 19, 25, 24],
            [22, 19, 35, 21, 28, 26],
            [26, 23, 42, 24, 33, 31],
            [28, 25, 45, 26, 35, 33],
            [32, 28, 51, 30, 40, 38],
            [36, 32, 58, 34, 46, 43],
        ];
        assert_eq!(NORM_ADJUST_8X8, SPEC_NORM_ADJUST_8X8);
    }

    #[test]
    fn dequant8_constants_match_dequantize_8x8() {
        let mut seed = 5u32;
        for qp in 0..52u8 {
            let mut lv = [0i32; 64];
            for v in lv.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = ((seed >> 8) as i32 % 2001) - 1000;
            }
            assert_eq!(
                dequantize_8x8_dq(&lv, &DQ8_FLAT[qp as usize]),
                dequantize_8x8_normativo(&lv, qp, &[16i32; 64]),
                "flat qp {qp}"
            );
            let w: [i32; 64] = core::array::from_fn(|i| 8 + (i as i32 * 5) % 40);
            assert_eq!(
                dequantize_8x8_dq(&lv, &Dequant8Qp::build(qp, &w)),
                dequantize_8x8_normativo(&lv, qp, &w),
                "weighted qp {qp}"
            );
        }
    }

    #[test]
    fn luma_dc_scan_matches_unscan_then_dequant() {
        let mut seed = 21u32;
        for qp in 0..52u8 {
            let mut scan = [0i32; 16];
            for c in scan.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *c = ((seed >> 8) as i32 % 2001) - 1000;
            }
            let raster = crate::cavlc::un_scan_4x4_dcac(&scan);
            assert_eq!(
                inverse_quant_luma_dc_scan(&scan, qp, None),
                inverse_quant_luma_dc(&raster, qp),
                "flat qp {qp}"
            );
            assert_eq!(
                inverse_quant_luma_dc_scan(&scan, qp, Some(11)),
                inverse_quant_luma_dc_weighted(&raster, qp, 11),
                "w qp {qp}"
            );
        }
    }

    #[test]
    fn inverse_quant_luma_dc_normativo() {
        let levels = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let g = hadamard_4x4(&levels);
        for qp in 0..36u8 {
            let m = (qp % 6) as usize;
            let shift = (qp / 6) as i32;
            let level_scale = 16 * NORM_ADJUST[m][0];
            let expected: [i32; 16] =
                core::array::from_fn(|i| (g[i] * level_scale + (1 << (5 - shift))) >> (6 - shift));
            assert_eq!(inverse_quant_luma_dc(&levels, qp), expected, "qp {qp}");
        }
    }

    #[test]
    fn inverse_quant_luma_dc_weighted_normativo() {
        // Coeficientes arbitrarios con signo para forzar valores con resto antes del redondeo
        let levels = [3, -2, 5, 1, 0, -4, 2, 7, -1, 3, 0, -2, 4, 1, -3, 2];
        let g = hadamard_4x4(&levels);
        let w00 = 23i32;
        for qp in 0..52u8 {
            let m = (qp % 6) as usize;
            let shift = (qp / 6) as i32;
            let level_scale = w00 * NORM_ADJUST[m][0];
            let expected: [i32; 16] = if qp >= 36 {
                core::array::from_fn(|i| (g[i] * level_scale) << (shift - 6))
            } else {
                core::array::from_fn(|i| (g[i] * level_scale + (1 << (5 - shift))) >> (6 - shift))
            };
            assert_eq!(
                inverse_quant_luma_dc_weighted(&levels, qp, w00),
                expected,
                "luma dc weighted qp {qp}"
            );
        }
    }

    #[test]
    fn inverse_quant_chroma_dc_normativo() {
        let levels = [3, -5, 7, -2];
        let g = hadamard_2x2(&levels);
        for qp in 0..52u8 {
            let m = (qp % 6) as usize;
            let shift = (qp / 6) as i32;
            let level_scale = 16 * NORM_ADJUST[m][0];
            let expected: [i32; 4] = core::array::from_fn(|i| ((g[i] * level_scale) << shift) >> 5);
            assert_eq!(inverse_quant_chroma_dc(&levels, qp), expected, "qp {qp}");
        }
    }

    #[test]
    fn inverse_quant_chroma_dc_weighted_normativo() {
        let levels = [3, -5, 7, -2];
        let g = hadamard_2x2(&levels);
        for qp in 0..52u8 {
            let m = (qp % 6) as usize;
            let shift = (qp / 6) as i32;
            let level_scale = 23 * NORM_ADJUST[m][0];
            let expected: [i32; 4] = core::array::from_fn(|i| ((g[i] * level_scale) << shift) >> 5);
            assert_eq!(
                inverse_quant_chroma_dc_weighted(&levels, qp, 23),
                expected,
                "qp {qp}"
            );
        }
    }

    #[test]
    fn chroma_dc_weighted_matches_flat_when_w16() {
        let levels = [3, -5, 7, -2];
        let g = hadamard_2x2(&levels);
        for qp in 0..52u8 {
            let flat = inverse_quant_chroma_dc(&levels, qp);
            let weighted = inverse_quant_chroma_dc_weighted(&levels, qp, 16);
            assert_eq!(flat, weighted, "qp {qp}");
            let m = (qp % 6) as usize;
            let shift = (qp / 6) as i32;
            let norm = NORM_ADJUST[m][0];
            let expected_w32: [i32; 4] =
                core::array::from_fn(|i| ((g[i] * 32 * norm) << shift) >> 5);
            let weighted2 = inverse_quant_chroma_dc_weighted(&levels, qp, 32);
            assert_eq!(weighted2, expected_w32, "qp {qp} w32");
        }
    }

    #[test]
    fn dequantize_dc4_matches_dequantize_pos0() {
        for qp in 0..52u8 {
            for level in [-15, 0, 1, 42, -100] {
                let mut b = [0i32; 16];
                b[0] = level;
                let full = dequantize(&b, qp)[0];
                let dc4 = dequantize_dc4(level, qp, None);
                assert_eq!(dc4, full, "qp {qp} level {level}");
                let mut w = [16i32; 16];
                w[0] = 23;
                let full_w = dequantize_weighted(&b, qp, &w)[0];
                let dc4_w = dequantize_dc4(level, qp, Some(23));
                assert_eq!(dc4_w, full_w, "weighted qp {qp} level {level}");
            }
        }
    }

    #[test]
    fn dequant_scatter_4x4_matches_dense_dequant() {
        let scan = [5, 0, -2, 1, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let nnz = 4;
        let mut raster = [0i32; 16];
        for i in 0..16 {
            raster[ZIG4[i]] = scan[i];
        }
        // Matriz de pesos no plana con w[pos] != w[0] para pos > 0
        let w = [
            16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46,
        ];
        for qp in 0..52u8 {
            let scattered = dequant_scatter_4x4(&scan, nnz, 0, qp, None);
            let dense = dequantize(&raster, qp);
            assert_eq!(scattered, dense, "qp {qp}");

            let scattered_w = dequant_scatter_4x4(&scan, nnz, 0, qp, Some(&w));
            let dense_w = dequantize_weighted(&raster, qp, &w);
            assert_eq!(scattered_w, dense_w, "weighted qp {qp}");
            let norm_w = dequantize_4x4_normativo(&raster, qp, &w);
            assert_eq!(scattered_w, norm_w, "normativo weighted qp {qp}");
        }

        // Probar con ac_shift = 1 (salto del coeficiente DC)
        let scan_ac = [-2, 1, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut raster_ac = [0i32; 16];
        for i in 1..16 {
            raster_ac[ZIG4[i]] = scan_ac[i - 1];
        }
        for qp in 0..52u8 {
            let scattered_ac = dequant_scatter_4x4(&scan_ac, 3, 1, qp, Some(&w));
            let dense_ac = dequantize_weighted(&raster_ac, qp, &w);
            assert_eq!(scattered_ac, dense_ac, "ac weighted qp {qp}");
        }
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", feature = "asm"))]
    fn dequant_4x4_matches_scalar() {
        let mut st = 0x2f6e_1c37u32;
        let mut rnd = || {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            st
        };
        for qp in 0..=51u8 {
            for case in 0..64 {
                let levels: [i32; 16] = core::array::from_fn(|_| {
                    let r = rnd();
                    let mag = match case % 4 {
                        0 => (r & 0x7) as i32,
                        1 => (r & 0x7ff) as i32,
                        2 => (r & 0x7fff) as i32,
                        _ => 0,
                    };
                    if r & 0x8000_0000 != 0 {
                        -mag
                    } else {
                        mag
                    }
                });
                let m = (qp % 6) as usize;
                let shift = (qp / 6) as i32;
                let ls_weighted: [i32; 16] = core::array::from_fn(|i| {
                    (i as i32 * 3 + 7) * NORM_ADJUST[m][POS_GROUP_FLAT[i]]
                });
                let ls_tables: [&[i32; 16]; 2] = [&LEVEL_SCALE_FLAT[m], &ls_weighted];
                for ls in ls_tables {
                    let mut want = [0i32; 16];
                    if qp >= 24 {
                        let sh = shift - 4;
                        for i in 0..16 {
                            want[i] = (levels[i] * ls[i]) << sh;
                        }
                    } else {
                        let add = 1 << (3 - shift);
                        let sh = 4 - shift;
                        for i in 0..16 {
                            want[i] = (levels[i] * ls[i] + add) >> sh;
                        }
                    }
                    let mut got = [0i32; 16];
                    assert!(rusty_h264_accel::dequant_4x4(&mut got, &levels, ls, qp));
                    assert_eq!(got, want, "qp={qp} case={case} levels={levels:?}");
                }
            }
        }
    }

    #[test]
    fn inverse_core_8x8_dc_only_is_flat() {
        let mut coeffs = [0i32; 64];
        coeffs[0] = 256;
        let r = inverse_core_8x8(&coeffs);
        for (k, &v) in r.iter().enumerate() {
            assert_eq!(v, (256 + 32) >> 6, "8×8 inverse DC pixel {k}");
        }
    }

    #[test]
    fn dequant_8x8_flat_matches_levelscale() {
        let mut levels = [0i32; 64];
        levels[0] = 3;
        let weight = [16i32; 64];
        let d = dequantize_8x8_dq(&levels, &Dequant8Qp::build(30, &weight));
        let ls = 16 * NORM_ADJUST_8X8[0][0];
        assert_eq!(d[0], (3 * ls + 1) >> 1);
    }

    #[test]
    fn inverse_core_is_row_first() {
        let coeffs = [9, 2, -1, 2, -2, 2, -2, 1, -1, -2, 3, 5, -1, -1, -5, 3];
        let mut rows_then_cols = coeffs;
        for r in 0..4 {
            let (a, b, c, d) = inv_1d(
                rows_then_cols[r * 4],
                rows_then_cols[r * 4 + 1],
                rows_then_cols[r * 4 + 2],
                rows_then_cols[r * 4 + 3],
            );
            rows_then_cols[r * 4] = a;
            rows_then_cols[r * 4 + 1] = b;
            rows_then_cols[r * 4 + 2] = c;
            rows_then_cols[r * 4 + 3] = d;
        }
        for c in 0..4 {
            let (a, b, cc, d) = inv_1d(
                rows_then_cols[c],
                rows_then_cols[4 + c],
                rows_then_cols[8 + c],
                rows_then_cols[12 + c],
            );
            rows_then_cols[c] = a;
            rows_then_cols[4 + c] = b;
            rows_then_cols[8 + c] = cc;
            rows_then_cols[12 + c] = d;
        }
        let mut cols_then_rows = coeffs;
        for c in 0..4 {
            let (a, b, cc, d) = inv_1d(
                cols_then_rows[c],
                cols_then_rows[4 + c],
                cols_then_rows[8 + c],
                cols_then_rows[12 + c],
            );
            cols_then_rows[c] = a;
            cols_then_rows[4 + c] = b;
            cols_then_rows[8 + c] = cc;
            cols_then_rows[12 + c] = d;
        }
        for r in 0..4 {
            let (a, b, c, d) = inv_1d(
                cols_then_rows[r * 4],
                cols_then_rows[r * 4 + 1],
                cols_then_rows[r * 4 + 2],
                cols_then_rows[r * 4 + 3],
            );
            cols_then_rows[r * 4] = a;
            cols_then_rows[r * 4 + 1] = b;
            cols_then_rows[r * 4 + 2] = c;
            cols_then_rows[r * 4 + 3] = d;
        }
        assert_ne!(rows_then_cols, cols_then_rows);
        let expected: [i32; 16] = core::array::from_fn(|k| (rows_then_cols[k] + 32) >> 6);
        assert_eq!(inverse_core(&coeffs), expected);
    }

    #[test]
    fn inverse_core_rounding_boundary() {
        let mut coeffs = [0i32; 16];
        coeffs[0] = 32;
        assert_eq!(inverse_core(&coeffs), [1; 16]);
    }

    #[test]
    fn inverse_core_8x8_rounding_boundary() {
        let mut coeffs = [0i32; 64];
        coeffs[0] = 32;
        assert_eq!(inverse_core_8x8(&coeffs), [1; 64]);
    }

    #[test]
    fn derived_tables_match_documented_layout() {
        assert_eq!(
            POS_GROUP_FLAT,
            [0, 2, 0, 2, 2, 1, 2, 1, 0, 2, 0, 2, 2, 1, 2, 1]
        );
        assert_eq!(GROUP8, [0, 2, 0, 2, 2, 1, 2, 1]);
    }

    #[test]
    fn hadamard_is_self_inverse_scaled() {
        let x: [i32; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let twice = hadamard_4x4(&hadamard_4x4(&x));
        for (k, (&a, &b)) in x.iter().zip(twice.iter()).enumerate() {
            assert_eq!(b, a * 16, "[{k}]");
        }
    }

    #[test]
    fn censo_29_funciones_muertas_no_presentes_en_produccion() {
        let src = include_str!("transform.rs");
        const CENSO_29: [&str; 29] = [
            "fwd_1d",
            "forward_core",
            "quantize",
            "quant_dz_ff",
            "quant_dz_ff_slow",
            "trellis_quant",
            "forward_quant",
            "inverse_quant",
            "fwd_1d_8x8",
            "forward_core_8x8",
            "dequantize_8x8",
            "inverse_quant_8x8",
            "dz_f_slow",
            "quantize_8x8",
            "had4_simd",
            "satd_4x4_x4",
            "satd_4x4_sum",
            "fwd_1d_simd",
            "forward_core_x4",
            "fwd_1d_simd8",
            "forward_core_x8",
            "forward_dct_blocks",
            "inv_1d_simd",
            "inverse_core_x4",
            "inv_1d_simd8",
            "inverse_core_x8",
            "inverse_dct_blocks",
            "forward_quant_luma_dc",
            "forward_quant_chroma_dc",
        ];
        let prod_src = match src.find("mod tests") {
            Some(idx) => &src[..idx],
            None => src,
        };
        for &name in &CENSO_29 {
            let mut search_from = 0;
            while let Some(idx) = prod_src[search_from..].find("fn") {
                let abs_idx = search_from + idx;
                let preceded_by_non_ident = if abs_idx == 0 {
                    true
                } else {
                    let prev = prod_src[..abs_idx].chars().next_back().unwrap();
                    !prev.is_ascii_alphanumeric() && prev != '_'
                };

                let after_fn = &prod_src[abs_idx + 2..];
                let ws_count = after_fn
                    .chars()
                    .take_while(|c| c.is_ascii_whitespace())
                    .count();
                if preceded_by_non_ident && ws_count > 0 {
                    let after_ws = &after_fn[ws_count..];
                    if let Some(rest) = after_ws.strip_prefix(name) {
                        let next_char = rest.chars().next();
                        let is_ident = match next_char {
                            Some(c) => c.is_ascii_alphanumeric() || c == '_',
                            None => false,
                        };
                        assert!(
                            is_ident,
                            "Función muerta de codificador encontrada en código de producción: fn {name}"
                        );
                    }
                }
                search_from = abs_idx + 2;
            }
        }
    }
}
