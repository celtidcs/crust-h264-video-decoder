//! Codificador aritmético CABAC literal de la norma (UIT-T H.264 08/2024, cláusula 9.3.4.2 a cláusula 9.3.4.5),
//! solo para escribir flujos sintéticos de prueba. Usa las tablas públicas de
//! `crust_h264_common::cabac_tables` (tablas 9-12 a 9-33, 9-44 y 9-45).
//!
//! Lo comparten varias pruebas; cada una usa solo una parte.
#![allow(dead_code)]

use crust_h264_common::cabac_tables::{CTX_INIT, RANGE_LPS, STATE_TRANS};

/// Modelo de inicialización de los cortes I (tablas 9-12 a 9-33, columna I).
pub const MODELO_I: usize = 0;
/// `codIRange` inicial del codificador (cláusula 9.3.4.1).
const RANGO_INICIAL: u32 = 510;

/// Estado del codificador y de los contextos de un corte.
pub struct Codificador {
    low: u32,
    range: u32,
    pendientes: u32,
    primero: bool,
    bits: Vec<u8>,
    contextos: Vec<(u8, u8)>,
}

impl Codificador {
    /// Inicializa los contextos (cláusula 9.3.1.1, ecuaciones 9-5) con `SliceQPY` = `qp` y el modelo
    /// `modelo` ([`MODELO_I`] o `cabac_init_idc + 1`), y el motor (cláusula 9.3.4.1).
    pub fn nuevo(qp: i32, modelo: usize) -> Self {
        let contextos = CTX_INIT
            .iter()
            .map(|fila| {
                let (m, n) = fila[modelo];
                let pre = (((i32::from(m) * qp.clamp(0, 51)) >> 4) + i32::from(n)).clamp(1, 126);
                if pre <= 63 {
                    ((63 - pre) as u8, 0)
                } else {
                    ((pre - 64) as u8, 1)
                }
            })
            .collect();
        Self {
            low: 0,
            range: RANGO_INICIAL,
            pendientes: 0,
            primero: true,
            bits: Vec::new(),
            contextos,
        }
    }

    /// Vuelve a inicializar el motor conservando los contextos (cláusula 9.3.1.2, tras un `I_PCM`).
    pub fn reiniciar_motor(&mut self) {
        self.low = 0;
        self.range = RANGO_INICIAL;
        self.pendientes = 0;
        self.primero = true;
        self.bits.clear();
    }

    /// PutBit (cláusula 9.3.4.2, figura 9-8).
    fn poner_bit(&mut self, b: u8) {
        if self.primero {
            self.primero = false;
        } else {
            self.bits.push(b);
        }
        while self.pendientes > 0 {
            self.bits.push(1 - b);
            self.pendientes -= 1;
        }
    }

    /// RenormE (cláusula 9.3.4.3, figura 9-7).
    fn renormalizar(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.poner_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.poner_bit(1);
            } else {
                self.low -= 256;
                self.pendientes += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    /// EncodeDecision (cláusula 9.3.4.2, figura 9-6) del bin `bin` con el contexto `ctx`.
    pub fn decision(&mut self, ctx: usize, bin: u8) {
        let (estado, mps) = self.contextos[ctx];
        let lps = u32::from(RANGE_LPS[usize::from(estado)][((self.range >> 6) & 3) as usize]);
        self.range -= lps;
        if bin == mps {
            self.contextos[ctx].0 = STATE_TRANS[usize::from(estado)][1];
        } else {
            self.low += self.range;
            self.range = lps;
            let nuevo_mps = if estado == 0 { 1 - mps } else { mps };
            self.contextos[ctx] = (STATE_TRANS[usize::from(estado)][0], nuevo_mps);
        }
        self.renormalizar();
    }

    /// EncodeBypass (cláusula 9.3.4.4, figura 9-10) del bin equiprobable `bin`.
    pub fn bypass(&mut self, bin: u8) {
        self.low <<= 1;
        if bin != 0 {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.poner_bit(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.poner_bit(0);
        } else {
            self.low -= 512;
            self.pendientes += 1;
        }
    }

    /// EncodeTerminate con `binVal` 0 (cláusula 9.3.4.5, figura 9-10).
    pub fn terminacion_0(&mut self) {
        self.range -= 2;
        self.renormalizar();
    }

    /// EncodeTerminate con `binVal` 1 y EncodeFlush (cláusula 9.3.4.5, figuras 9-10 y 9-11). Devuelve los
    /// bytes escritos desde la última inicialización, con el byte completado con ceros: al final
    /// del corte el último 1 es el `rbsp_stop_one_bit`; antes de un `I_PCM`, los ceros son los
    /// `pcm_alignment_zero_bit`.
    pub fn terminar(&mut self) -> Vec<u8> {
        self.range -= 2;
        self.low += self.range;
        self.range = 2;
        self.renormalizar();
        self.poner_bit(((self.low >> 9) & 1) as u8);
        let v = ((self.low >> 7) & 3) | 1;
        self.bits.push(((v >> 1) & 1) as u8);
        self.bits.push((v & 1) as u8);
        let mut bytes = vec![0u8; self.bits.len().div_ceil(8)];
        for (i, &b) in self.bits.iter().enumerate() {
            bytes[i / 8] |= b << (7 - i % 8);
        }
        bytes
    }
}
