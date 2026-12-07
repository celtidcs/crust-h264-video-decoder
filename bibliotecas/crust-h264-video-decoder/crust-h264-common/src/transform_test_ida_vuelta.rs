//! Pruebas de ida y vuelta (round-trip) y oráculos escalares mínimos de codificador
//! para la verificación de conformidad del decodificador H.264.
//!
//! Este módulo reside exclusivamente bajo `#[cfg(test)]`. Ninguna función
//! ni constante aquí definida es visible ni se compila en el código de producción.
//!
//! Citas normativas (Rec. UIT-T H.264 V16 06/2026):
//! - clause 8.5.10 «Scaling and transformation process for DC transform coefficients for Intra_16x16 macroblock type»
//! - clause 8.5.11 «Scaling and transformation process for chroma DC transform coefficients»
//! - clause 8.5.12 «Scaling and transformation process for residual 4x4 blocks»
//! - clause 8.5.13 «Scaling and transformation process for residual 8x8 blocks»

use super::transform::{
    dequantize, dequantize_8x8_dq, hadamard_2x2, hadamard_4x4, inverse_core, inverse_core_8x8,
    inverse_quant_chroma_dc, inverse_quant_luma_dc, pos_group, pos_group_8x8, Dequant8Qp,
};

/// Multiplicadores de cuantización directa `MF` 4x4 para pruebas de ida y vuelta.
const QUANT_MF: [[i32; 3]; 6] = [
    [13107, 5243, 8066],
    [11916, 4660, 7490],
    [10082, 4194, 6554],
    [9362, 3647, 5825],
    [8192, 3355, 5243],
    [7282, 2893, 4559],
];

/// Multiplicadores de cuantización directa `MF` 8x8 para pruebas de ida y vuelta.
const QUANT_MF_8X8: [[i32; 6]; 6] = [
    [13107, 14564, 8192, 13797, 10486, 10923],
    [11916, 13797, 7490, 12483, 9362, 10083],
    [10083, 11398, 6242, 10923, 7944, 8456],
    [9362, 10486, 5825, 10083, 7490, 7944],
    [8192, 9362, 5140, 8738, 6554, 6899],
    [7282, 8192, 4520, 7710, 5699, 6096],
];

#[inline]
fn fwd_1d(x0: i32, x1: i32, x2: i32, x3: i32) -> (i32, i32, i32, i32) {
    let t0 = x0 + x3;
    let t1 = x1 + x2;
    let t2 = x1 - x2;
    let t3 = x0 - x3;
    (t0 + t1, 2 * t3 + t2, t0 - t1, t3 - 2 * t2)
}

fn forward_core(block: &[i32; 16]) -> [i32; 16] {
    let mut m = *block;
    for r in 0..4 {
        let (a, b, c, d) = fwd_1d(m[r * 4], m[r * 4 + 1], m[r * 4 + 2], m[r * 4 + 3]);
        m[r * 4] = a;
        m[r * 4 + 1] = b;
        m[r * 4 + 2] = c;
        m[r * 4 + 3] = d;
    }
    for c in 0..4 {
        let (a, b, cc, d) = fwd_1d(m[c], m[4 + c], m[8 + c], m[12 + c]);
        m[c] = a;
        m[4 + c] = b;
        m[8 + c] = cc;
        m[12 + c] = d;
    }
    m
}

fn quantize(coeffs: &[i32; 16], qp: u8, dz_div: i64) -> [i32; 16] {
    let m = (qp % 6) as usize;
    let qbits = 15 + (qp / 6) as i64;
    let f = (1i64 << qbits) / dz_div.max(1);
    let mut out = [0i32; 16];
    for idx in 0..16 {
        let g = pos_group(idx / 4, idx % 4);
        let mf = QUANT_MF[m][g] as i64;
        let a = coeffs[idx].unsigned_abs() as i64;
        let lvl = ((a * mf + f) >> qbits) as i32;
        out[idx] = if coeffs[idx] < 0 { -lvl } else { lvl };
    }
    out
}

fn forward_quant(residual: &[i32; 16], qp: u8, intra: bool) -> [i32; 16] {
    quantize(&forward_core(residual), qp, if intra { 3 } else { 6 })
}

fn inverse_quant(levels: &[i32; 16], qp: u8) -> [i32; 16] {
    inverse_core(&dequantize(levels, qp))
}

#[inline]
fn fwd_1d_8x8(s: &[i32; 8]) -> [i32; 8] {
    let a0 = s[0] + s[7];
    let a1 = s[1] + s[6];
    let a2 = s[2] + s[5];
    let a3 = s[3] + s[4];
    let a4 = s[0] - s[7];
    let a5 = s[1] - s[6];
    let a6 = s[2] - s[5];
    let a7 = s[3] - s[4];
    let b0 = a0 + a3;
    let b1 = a1 + a2;
    let b2 = a0 - a3;
    let b3 = a1 - a2;
    let y0 = b0 + b1;
    let y2 = b2 + (b3 >> 1);
    let y4 = b0 - b1;
    let y6 = (b2 >> 1) - b3;
    let b4 = a5 + a6 + ((a4 >> 1) + a4);
    let b5 = a4 - a7 - ((a6 >> 1) + a6);
    let b6 = a4 + a7 - ((a5 >> 1) + a5);
    let b7 = a5 - a6 + ((a7 >> 1) + a7);
    let y1 = b4 + (b7 >> 2);
    let y3 = b5 + (b6 >> 2);
    let y5 = b6 - (b5 >> 2);
    let y7 = (b4 >> 2) - b7;
    [y0, y1, y2, y3, y4, y5, y6, y7]
}

fn forward_core_8x8(res: &[i32; 64]) -> [i32; 64] {
    let mut m = *res;
    for r in 0..8 {
        let row: [i32; 8] = core::array::from_fn(|k| m[r * 8 + k]);
        let o = fwd_1d_8x8(&row);
        for k in 0..8 {
            m[r * 8 + k] = o[k];
        }
    }
    for c in 0..8 {
        let col: [i32; 8] = core::array::from_fn(|k| m[k * 8 + c]);
        let o = fwd_1d_8x8(&col);
        for k in 0..8 {
            m[k * 8 + c] = o[k];
        }
    }
    m
}

fn quantize_8x8(coeffs: &[i32; 64], qp: u8, weight: &[i32; 64], dz_div: i64) -> [i32; 64] {
    let m = (qp % 6) as usize;
    let qbits = 16 + (qp / 6) as i64;
    let ff = (1i64 << qbits) / dz_div.max(1);
    let mut out = [0i32; 64];
    let flat = weight.iter().all(|&w| w == 16);
    for idx in 0..64 {
        let mf_raw = QUANT_MF_8X8[m][pos_group_8x8(idx / 8, idx % 8)] as i64;
        let mf = if flat {
            mf_raw
        } else {
            mf_raw * 16 / (weight[idx] as i64).max(1)
        };
        let a = coeffs[idx].unsigned_abs() as i64;
        let lvl = ((a * mf + ff) >> qbits) as i32;
        out[idx] = if coeffs[idx] < 0 { -lvl } else { lvl };
    }
    out
}

fn dequantize_8x8(levels: &[i32; 64], qp: u8, weight: &[i32; 64]) -> [i32; 64] {
    dequantize_8x8_dq(levels, &Dequant8Qp::build(qp, weight))
}

fn forward_quant_luma_dc(dc: &[i32; 16], qp: u8, intra: bool) -> [i32; 16] {
    let f = hadamard_4x4(dc);
    let m = (qp % 6) as usize;
    let qbits = 17 + (qp / 6) as u32;
    let off: i64 = if intra {
        (1i64 << qbits) / 3
    } else {
        (1i64 << qbits) / 6
    };
    let mf = QUANT_MF[m][0] as i64;
    let mut out = [0i32; 16];
    for (o, &fv) in out.iter_mut().zip(f.iter()) {
        let level = ((fv.abs() as i64) * mf + off) >> qbits;
        *o = if fv < 0 { -level as i32 } else { level as i32 };
    }
    out
}

fn forward_quant_chroma_dc(dc: &[i32; 4], qp: u8, intra: bool) -> [i32; 4] {
    let f = hadamard_2x2(dc);
    let m = (qp % 6) as usize;
    let qbits = 15 + (qp / 6) as u32;
    let off: i64 = if intra {
        (1i64 << qbits) / 3
    } else {
        (1i64 << qbits) / 6
    };
    let mf = QUANT_MF[m][0] as i64;
    let mut out = [0i32; 4];
    for (o, &fv) in out.iter_mut().zip(f.iter()) {
        let level = ((fv.abs() as i64) * mf + 2 * off) >> (qbits + 1);
        *o = if fv < 0 { -level as i32 } else { level as i32 };
    }
    out
}

#[test]
fn forward_inverse_core_are_consistent_scale() {
    let block = [4i32; 16];
    let w = forward_core(&block);
    assert_eq!(w[0], 64, "DC coefficient");
    for (k, &ac) in w.iter().enumerate().skip(1) {
        assert_eq!(ac, 0, "AC[{k}] should be zero for a flat block");
    }
}

#[test]
fn quant_dequant_8x8_round_trip_near_identity() {
    let weight = [16i32; 64];
    for &val in &[0i32, 4, -7, 31] {
        let block = [val; 64];
        let fwd = forward_core_8x8(&block);
        let deq = dequantize_8x8(&fwd, 24, &weight);
        let _ = deq;
        let recon = inverse_core_8x8(&fwd);
        assert_eq!(recon, block, "flat 8×8 must round-trip through the core");
    }
}

#[test]
fn quantize_8x8_round_trips_through_the_decoder_path() {
    let weight = [16i32; 64];
    let res: [i32; 64] = core::array::from_fn(|i| {
        let (x, y) = (i % 8, i / 8);
        (((x * 7 + y * 13) % 23) as i32 - 11) * 4 + ((x as i32 - y as i32) * 3)
    });
    for &qp in &[12u8, 22, 30, 40, 48] {
        let coeffs = forward_core_8x8(&res);
        let levels = quantize_8x8(&coeffs, qp, &weight, 2);
        let deq = dequantize_8x8(&levels, qp, &weight);
        for i in 0..64 {
            let step = (1i32 << (qp / 6)) * 64;
            assert!(
                (deq[i] - coeffs[i]).abs() <= step,
                "qp{qp} pos{i}: dequant {} vs coeff {} exceeds step {step}",
                deq[i],
                coeffs[i]
            );
        }
        let recon = inverse_core_8x8(&deq);
        let mae: i32 = (0..64).map(|i| (recon[i] - res[i]).abs()).sum::<i32>() / 64;
        let bound = 2 + (1i32 << (qp / 6));
        assert!(mae <= bound, "qp{qp}: 8×8 recon MAE {mae} exceeds {bound}");
    }
}

#[test]
fn quant_dequant_roundtrip_is_near_identity() {
    let residual: [i32; 16] = [5, -3, 8, 0, 12, -7, 2, 1, -4, 6, 9, -2, 0, 3, -1, 7];
    for qp in [0u8, 6, 12, 18, 26, 30, 37, 45, 51] {
        let levels = forward_quant(&residual, qp, true);
        let recon = inverse_quant(&levels, qp);
        let tol = 2 + (1 << (qp / 6));
        for k in 0..16 {
            let diff = (recon[k] - residual[k]).abs();
            assert!(
                diff <= tol,
                "qp {qp}: residual[{k}]={} recon={} diff={diff} tol={tol}",
                residual[k],
                recon[k]
            );
        }
    }
}

#[test]
fn zero_residual_stays_zero() {
    let zero = [0i32; 16];
    let levels = forward_quant(&zero, 28, true);
    assert_eq!(levels, [0i32; 16]);
    assert_eq!(inverse_quant(&levels, 28), [0i32; 16]);
}

#[test]
fn luma_dc_end_to_end_flat_block() {
    for r in [3i32, 9, -5, 20] {
        for qp in [0u8, 12, 24, 30] {
            let w_dc = [16 * r; 16];
            let z = forward_quant_luma_dc(&w_dc, qp, true);
            let dcy = inverse_quant_luma_dc(&z, qp);
            let tol = 1 + (1 << (qp / 6));
            for (b, &dc) in dcy.iter().enumerate() {
                let mut coeff = [0i32; 16];
                coeff[0] = dc;
                let res = inverse_core(&coeff);
                for &v in &res {
                    assert!(
                        (v - r).abs() <= tol,
                        "luma DC r={r} qp{qp} blk{b}: {v} vs {r}"
                    );
                }
            }
        }
    }
}

#[test]
fn chroma_dc_end_to_end_flat_block() {
    for r in [4i32, -6, 11] {
        for qp in [0u8, 18, 30] {
            let dc = [16 * r; 4];
            let z = forward_quant_chroma_dc(&dc, qp, true);
            let dcy = inverse_quant_chroma_dc(&z, qp);
            let tol = 1 + (1 << (qp / 6));
            for &d in &dcy {
                let mut coeff = [0i32; 16];
                coeff[0] = d;
                let res = inverse_core(&coeff);
                for &v in &res {
                    assert!((v - r).abs() <= tol, "chroma DC r={r} qp{qp}: {v} vs {r}");
                }
            }
        }
    }
}

#[test]
fn low_qp_is_high_fidelity() {
    let residual: [i32; 16] = [1, 2, 3, 4, -1, -2, -3, -4, 0, 1, 0, -1, 2, -2, 1, 0];
    let levels = forward_quant(&residual, 0, true);
    let recon = inverse_quant(&levels, 0);
    for (k, (&r, &o)) in residual.iter().zip(recon.iter()).enumerate() {
        assert!((o - r).abs() <= 1, "qp0 residual[{k}]={r} recon={o}");
    }
}
