//! Derivación del recuento de orden de imagen (`PicOrderCnt`, UIT-T H.264 cláusula 8.2.1).
//!
//! Mantiene el estado entre imágenes en orden de decodificación para calcular `PicOrderCnt` en los
//! modos de tipo 0 (cláusula 8.2.1.1), tipo 1 (cláusula 8.2.1.2) y tipo 2 (cláusula 8.2.1.3), así como el
//! reajuste tras una operación `MMCO 5` (cláusula 8.2.5.4.5).

use crate::almacen::Estructura;
use crate::params::Sps;

/// `TopFieldOrderCnt` y `BottomFieldOrderCnt` de una imagen (UIT-T H.264 08/2024, cláusula 8.2.1): un cuadro
/// tiene los dos y un campo solo el de su paridad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OrdenCampos {
    /// `TopFieldOrderCnt`, si la imagen tiene campo superior.
    pub(crate) superior: Option<i32>,
    /// `BottomFieldOrderCnt`, si la imagen tiene campo inferior.
    pub(crate) inferior: Option<i32>,
}

impl OrdenCampos {
    /// Los órdenes de una imagen de estructura `estructura` a partir de los dos valores calculados:
    /// el cuadro se queda con los dos y cada campo con el suyo.
    fn de(estructura: Estructura, superior: i32, inferior: i32) -> Self {
        match estructura {
            Estructura::Cuadro => Self {
                superior: Some(superior),
                inferior: Some(inferior),
            },
            Estructura::Superior => Self {
                superior: Some(superior),
                inferior: None,
            },
            Estructura::Inferior => Self {
                superior: None,
                inferior: Some(inferior),
            },
        }
    }

    /// `PicOrderCnt` de la imagen (ec. 8-1): el mínimo de los dos en un cuadro y el propio en un
    /// campo.
    #[must_use]
    pub(crate) fn pic_order_cnt(self) -> i32 {
        match (self.superior, self.inferior) {
            (Some(s), Some(i)) => s.min(i),
            (Some(o), None) | (None, Some(o)) => o,
            (None, None) => 0,
        }
    }
}

/// Satura un valor de 64 bits al rango de `i32` (un flujo hostil no puede desbordar el POC).
#[allow(clippy::cast_possible_truncation)]
fn a_i32_saturado(v: i64) -> i32 {
    v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Running picture-order-count derivation state.
/// Estado acumulado para la derivación de `PicOrderCnt` entre fotogramas (UIT-T H.264 cláusula 8.2.1).
#[derive(Clone, Default)]
pub(crate) struct PocState {
    prev_msb: i32,
    prev_lsb: i32,
    prev_frame_num: u32,
    prev_frame_num_offset: i64,
    prev_has_mmco5: bool,
}

impl PocState {
    /// Aplica el reinicio de estado tras una operación `MMCO 5` (UIT-T H.264 cláusula 8.2.5.4.5).
    pub(crate) fn apply_mmco5(&mut self, poc_type: u32, current_poc: i32) -> i32 {
        self.prev_has_mmco5 = true;
        match poc_type {
            0 => {
                // UIT-T H.264 (06/26) cláusula 8.2.1, pág. 140: tras una MMCO 5, TopFieldOrderCnt de la imagen pasa a
                // ser TopFieldOrderCnt − PicOrderCnt(imagen), y cláusula 8.2.1.1 toma ese valor como
                // prevPicOrderCntLsb de la siguiente (con prevPicOrderCntMsb = 0). `compute_poc` acaba de
                // guardar el Msb y el lsb de esta imagen de referencia, así que TopFieldOrderCnt = Msb + lsb.
                let top = self.prev_msb + self.prev_lsb;
                self.prev_msb = 0;
                self.prev_lsb = top - current_poc;
                // PicOrderCnt de la imagen tras el reajuste: Min(Top', Bottom') = 0.
                0
            }
            1 => {
                #[allow(clippy::cast_possible_truncation)]
                let new_poc = current_poc - self.prev_frame_num_offset as i32;
                self.prev_frame_num_offset = 0;
                self.prev_frame_num = 0;
                new_poc
            }
            2 => {
                self.prev_frame_num_offset = 0;
                self.prev_frame_num = 0;
                0
            }
            _ => current_poc,
        }
    }

    /// PARCHE DE CONFORMIDAD: órdenes de campo de tipo 1 (H.264 cláusula 8.2.1.2, ec. 8-10). Un cuadro
    /// usa `delta_pic_order_cnt[0]` en el superior y `offset_for_top_to_bottom_field` más
    /// `delta_pic_order_cnt[1]` en el inferior; un campo inferior suma
    /// `offset_for_top_to_bottom_field` y su `delta_pic_order_cnt[0]`.
    /// Aritmética en i64 con saturación: un flujo hostil no puede desbordar.
    #[allow(clippy::too_many_arguments)]
    fn compute_poc_type1(
        &mut self,
        sps: &Sps,
        is_idr: bool,
        nal_ref_idc: u8,
        frame_num: u32,
        delta_poc_0: i32,
        delta_poc_1: i32,
        estructura: Estructura,
    ) -> OrdenCampos {
        let max_fn = 1i64 << sps.log2_max_frame_num;
        let (prev_fn_offset, prev_fn) = if is_idr || self.prev_has_mmco5 {
            (0, 0)
        } else {
            (self.prev_frame_num_offset, self.prev_frame_num)
        };
        let offset = if is_idr {
            0
        } else if prev_fn > frame_num {
            prev_fn_offset + max_fn
        } else {
            prev_fn_offset
        };
        let ciclo = &sps.offset_for_ref_frame;
        let mut abs_frame_num = if ciclo.is_empty() {
            0
        } else {
            offset + i64::from(frame_num)
        };
        if nal_ref_idc == 0 && abs_frame_num > 0 {
            abs_frame_num -= 1;
        }
        let mut esperado = 0i64;
        if abs_frame_num > 0 {
            #[allow(clippy::cast_possible_wrap)]
            let n = ciclo.len() as i64;
            let delta_ciclo: i64 = ciclo.iter().map(|&o| i64::from(o)).sum();
            let vueltas = (abs_frame_num - 1) / n;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let dentro = ((abs_frame_num - 1) % n) as usize;
            esperado = vueltas.saturating_mul(delta_ciclo);
            for &o in ciclo.iter().take(dentro + 1) {
                esperado = esperado.saturating_add(i64::from(o));
            }
        }
        if nal_ref_idc == 0 {
            esperado = esperado.saturating_add(i64::from(sps.offset_for_non_ref_pic));
        }
        let (d0, d1) = if sps.delta_pic_order_always_zero {
            (0, 0)
        } else {
            (i64::from(delta_poc_0), i64::from(delta_poc_1))
        };
        let de_arriba_a_abajo = i64::from(sps.offset_for_top_to_bottom_field);
        let top = esperado.saturating_add(d0);
        let bottom = match estructura {
            Estructura::Cuadro => top.saturating_add(de_arriba_a_abajo).saturating_add(d1),
            Estructura::Superior | Estructura::Inferior => esperado
                .saturating_add(de_arriba_a_abajo)
                .saturating_add(d0),
        };
        self.prev_frame_num_offset = offset;
        self.prev_frame_num = frame_num;
        self.prev_has_mmco5 = false;
        OrdenCampos::de(estructura, a_i32_saturado(top), a_i32_saturado(bottom))
    }

    /// Derives `PicOrderCnt` for the current picture (spec clause 8.2.1) and advances
    /// this state. `deltas` = (`delta_pic_order_cnt[0]`, `delta_pic_order_cnt_bottom`
    /// or `delta_pic_order_cnt[1]`). PARCHE DE CONFORMIDAD: type 1 now follows cláusula 8.2.1.2
    /// instead of being approximated by frame_num.
    pub(crate) fn compute_poc(
        &mut self,
        sps: &Sps,
        is_idr: bool,
        nal_ref_idc: u8,
        frame_num: u32,
        poc_lsb: u32,
        deltas: (i32, i32),
    ) -> i32 {
        self.compute_orden_campos(
            sps,
            is_idr,
            nal_ref_idc,
            frame_num,
            poc_lsb,
            deltas,
            Estructura::Cuadro,
        )
        .pic_order_cnt()
    }

    /// `TopFieldOrderCnt` y `BottomFieldOrderCnt` de la imagen actual, de estructura `estructura`
    /// (cláusula 8.2.1.1 a cláusula 8.2.1.3, ecs. 8-4, 8-5, 8-10 y 8-13), y avance del estado. `deltas` son
    /// (`delta_pic_order_cnt[0]`, `delta_pic_order_cnt_bottom` o `delta_pic_order_cnt[1]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_orden_campos(
        &mut self,
        sps: &Sps,
        is_idr: bool,
        nal_ref_idc: u8,
        frame_num: u32,
        poc_lsb: u32,
        deltas: (i32, i32),
        estructura: Estructura,
    ) -> OrdenCampos {
        let (delta_poc_0, delta_bottom) = deltas;
        match sps.pic_order_cnt_type {
            0 => {
                let max_lsb = 1i32 << sps.log2_max_pic_order_cnt_lsb;
                let (prev_msb, prev_lsb) = if is_idr {
                    (0, 0)
                } else if self.prev_has_mmco5 {
                    (0, self.prev_lsb)
                } else {
                    (self.prev_msb, self.prev_lsb)
                };
                #[allow(clippy::cast_possible_wrap)]
                let lsb = poc_lsb as i32;
                let msb = if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                    prev_msb + max_lsb
                } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                    prev_msb - max_lsb
                } else {
                    prev_msb
                };
                // Ec. 8-4 y 8-5: el campo usa `PicOrderCntMsb + pic_order_cnt_lsb` para su paridad y
                // el cuadro suma `delta_pic_order_cnt_bottom` para el inferior.
                let propio = msb + lsb;
                let inferior = match estructura {
                    Estructura::Cuadro => propio + delta_bottom,
                    Estructura::Superior | Estructura::Inferior => propio,
                };
                if nal_ref_idc != 0 {
                    self.prev_msb = msb;
                    self.prev_lsb = lsb;
                    self.prev_has_mmco5 = false;
                }
                OrdenCampos::de(estructura, propio, inferior)
            }
            2 => {
                let max_fn = 1i64 << sps.log2_max_frame_num;
                let (prev_fn_offset, prev_fn) = if is_idr || self.prev_has_mmco5 {
                    (0, 0)
                } else {
                    (self.prev_frame_num_offset, self.prev_frame_num)
                };
                let offset = if is_idr {
                    0
                } else if prev_fn > frame_num {
                    prev_fn_offset + max_fn
                } else {
                    prev_fn_offset
                };
                let poc = if is_idr {
                    0
                } else {
                    2 * (offset + i64::from(frame_num)) - i64::from(nal_ref_idc == 0)
                };
                self.prev_frame_num_offset = offset;
                self.prev_frame_num = frame_num;
                self.prev_has_mmco5 = false;
                // Ec. 8-13: los dos campos de un cuadro y cada campo suelto valen `tempPicOrderCnt`.
                #[allow(clippy::cast_possible_truncation)]
                let temp = poc as i32;
                OrdenCampos::de(estructura, temp, temp)
            }
            _ => self.compute_poc_type1(
                sps,
                is_idr,
                nal_ref_idc,
                frame_num,
                delta_poc_0,
                delta_bottom,
                estructura,
            ),
        }
    }
}

#[cfg(test)]
mod tests;
