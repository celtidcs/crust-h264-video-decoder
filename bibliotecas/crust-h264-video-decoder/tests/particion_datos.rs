//! Partición de datos (UIT-T H.264 08/2024, cláusula 7.3.2.9 y cláusula 7.4.2.9).
//!
//! El corpus de conformidad no trae ningún flujo con partición, así que la barrera es de
//! equivalencia: la misma imagen P, codificada en un corte normal y partida en A, B y C, ha de
//! decodificarse igual. La imagen tiene 2×2 macrobloques:
//! - el 0 es `P_L0_16x16` con residuo de luma y croma (categoría 4: va en la C);
//! - el 1 y el 2 son `I_16x16` con DC de luma y croma con AC (categoría 3: va en la B). El inter
//!   es el vecino izquierdo del 1 y el de arriba del 2, así que el `nC` de sus bloques depende de
//!   él, en luma y en croma;
//! - el 3 es `I_PCM`: sus muestras son de categoría 3 y van en la B, alineadas en ella.
//!
//! Con `constrained_intra_pred_flag` y partición, el vecino inter no cuenta para `nC` (cláusula 9.2.1,
//! paso 5). El corte partido se escribe con esa regla y el normal sin ella: si el
//! decodificador no la aplicara, leería los bloques con otra tabla de `coeff_token` y la imagen
//! cambiaría o el corte fallaría.

use crust_h264_common::cavlc::{encode_residual_block, write_cbp_inter};
use crust_h264_common::BitWriter;
use crust_h264_video_decoder::{split_access_units, DecodeError, Decoder};

/// `nal_ref_idc` de todas las NAL de estas pruebas.
const REF_IDC: u8 = 2;
/// Desplazamiento de `nal_ref_idc` en la cabecera NAL (cláusula 7.3.1).
const DESPLAZAMIENTO_REF_IDC: u8 = 5;
/// `nal_unit_type` de un SPS (tabla 7-1).
const NAL_SPS: u8 = 7;
/// `nal_unit_type` de un PPS.
const NAL_PPS: u8 = 8;
/// `nal_unit_type` de un corte IDR.
const NAL_IDR: u8 = 5;
/// `nal_unit_type` de un corte no IDR sin partir.
const NAL_CORTE: u8 = 1;
/// `nal_unit_type` de la partición A.
const NAL_A: u8 = 2;
/// `nal_unit_type` de la partición B.
const NAL_B: u8 = 3;
/// `nal_unit_type` de la partición C.
const NAL_C: u8 = 4;
/// `nal_unit_type` de un delimitador de unidad de acceso (tabla 7-1).
const NAL_AUD: u8 = 9;
/// `nal_unit_type` de los datos de relleno (tabla 7-1).
const NAL_RELLENO: u8 = 12;
/// `nal_unit_type` sin especificar (tabla 7-1): el 0 y los de 24 a 31.
const NAL_SIN_ESPECIFICAR: [u8; 2] = [0, 30];
/// RBSP de un delimitador con `primary_pic_type` 0 (solo cortes I, tabla 7-5) y los bits de cola.
const RBSP_AUD_I: [u8; 1] = [0x10];
/// RBSP de unos datos de relleno: un `ff_byte` y los bits de cola (cláusula 7.3.2.7).
const RBSP_RELLENO: [u8; 2] = [0xFF, 0x80];
/// RBSP de una NAL sin especificar: solo los bits de cola.
const RBSP_VACIO: [u8; 1] = [0x80];
/// Un PPS CAVLC distinto del 0 y del 1 (CABAC): la imagen P de siempre no lo usa.
const PPS_SIN_USAR: u32 = 2;
/// `nal_unit_type` que empiezan otra unidad de acceso tras el último VCL de una imagen
/// (cláusula 7.4.1.2.3): SEI, delimitador, fin de secuencia y de flujo, y 14 a 18.
const NAL_QUE_CIERRAN: [u8; 9] = [6, 9, 10, 11, 14, 15, 16, 17, 18];
/// `frame_crop_bottom_offset` de un SPS 0 que cambia: la imagen sale con otro alto.
const RECORTE_ABAJO: u32 = 1;
/// Un PPS que no existe en estos flujos: el corte que lo cita falla.
const PPS_INEXISTENTE: u32 = 7;
/// Un `seq_parameter_set_id` distinto del 0 de las demás pruebas.
const SPS_NO_CERO: u32 = 1;
/// Un `idr_pic_id` distinto del 0 de [`idr`]: separa dos IDR seguidas (cláusula 7.4.1.2.4).
const OTRO_IDR_PIC_ID: u32 = 1;
/// Macrobloques de una IDR a medias: la mitad de la imagen.
const MBS_A_MEDIAS: u32 = MBS / 2;
/// `pic_init_qp_minus26` de un PPS 0 que cambia: otro QP cambia la imagen P.
const OTRO_INIT_QP: i32 = 10;
/// `profile_idc` del perfil Extended (cláusula A.2.3), el único con partición de datos.
const PERFIL_EXTENDED: u32 = 88;
/// `level_idc` 3.0.
const NIVEL_30: u32 = 30;
/// `pic_order_cnt_type` 2: el orden de salida es el de decodificación (cláusula 8.2.1.3).
const POC_TIPO_2: u32 = 2;
/// `slice_type` 7: todos los cortes de la imagen son I (tabla 7-6).
const CORTE_I: u32 = 7;
/// `slice_type` 5: todos los cortes de la imagen son P.
const CORTE_P: u32 = 5;
/// `disable_deblocking_filter_idc` 1: sin filtro (cláusula 7.4.3), para comparar solo la reconstrucción.
const SIN_FILTRO: u32 = 1;
/// `mb_type` `I_PCM` en un corte I (tabla 7-11).
const MB_I_PCM: u32 = 25;
/// `mb_type` `P_L0_16x16` (tabla 7-13).
const MB_P_16X16: u32 = 0;
/// `mb_type` `I_16x16_2_2_0` en un corte P: 5 + 1 + 2 + 4 · 2 (tablas 7-13 y 7-11), predicción
/// DC, croma con AC y luma sin AC.
const MB_I16_DC_CROMA_EN_P: u32 = 16;
/// `intra_chroma_pred_mode` 0: DC (tabla 7-16).
const CROMA_DC: u32 = 0;
/// `coded_block_pattern` del macrobloque inter: los cuatro 8×8 de luma y croma con AC (15 + 32).
const CBP_INTER: u32 = 47;
/// Macrobloques de la imagen: 2×2.
const MBS: u32 = 4;
/// Ancho de la imagen, en macrobloques.
const ANCHO_MB: usize = 2;
/// Coeficientes de cada bloque 4×4 de luma del inter, en zigzag: 4 no nulos.
const NIVELES_INTER: [i32; 16] = [3, -1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// `Intra16x16DCLevel` de los intra, en zigzag: 1 no nulo.
const NIVELES_DC: [i32; 16] = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// `ChromaDCLevel` 4:2:0 de cada componente: 1 no nulo.
const NIVELES_DC_CROMA: [i32; 4] = [1, 0, 0, 0];
/// `ChromaACLevel` de cada bloque: 3 no nulos en el inter.
const NIVELES_AC_CROMA_INTER: [i32; 15] = [1, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// `ChromaACLevel` de cada bloque: 1 no nulo en los intra.
const NIVELES_AC_CROMA_INTRA: [i32; 15] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
/// `nC` del DC de croma 4:2:0 (cláusula 9.2.1).
const NC_DC_CROMA_420: i32 = -1;
/// Bloques 4×4 de croma por componente y su posición (x, y), en orden de `chroma4x4BlkIdx`.
const BLOQUE_CROMA_XY: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];
/// Muestra de los `I_PCM` de la imagen IDR de referencia.
const MUESTRA_PCM: u8 = 100;
/// Muestra del `I_PCM` (macrobloque 3) de la imagen P.
const MUESTRA_PCM_P: u8 = 50;
/// `mb_type` `I_PCM` en un corte P: 5 + 25 (tablas 7-13 y 7-11).
const MB_I_PCM_EN_P: u32 = 30;
/// Muestras de luma de un `I_PCM`.
const MUESTRAS_LUMA: usize = 256;
/// Muestras de croma (Cb y Cr) de un `I_PCM` 4:2:0.
const MUESTRAS_CROMA: usize = 128;
/// PPS de los cortes CAVLC; el 1 es el de CABAC.
const PPS_CAVLC: u32 = 0;
/// PPS de CABAC.
const PPS_CABAC: u32 = 1;
/// Posición (x, y) de cada bloque 4×4 de luma en el orden de cláusula 6.4.3 (figura 6-10).
const BLOQUE_XY: [(usize, usize); 16] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (3, 0),
    (2, 1),
    (3, 1),
    (0, 2),
    (1, 2),
    (0, 3),
    (1, 3),
    (2, 2),
    (3, 2),
    (2, 3),
    (3, 3),
];

/// Añade a `flujo` un NAL con código de inicio y prevención de emulación (cláusula 7.4.1.1).
fn anadir_nal(flujo: &mut Vec<u8>, tipo: u8, rbsp: &[u8]) {
    anadir_nal_con_ref(flujo, REF_IDC, tipo, rbsp);
}

/// Como [`anadir_nal`], con `nal_ref_idc`.
fn anadir_nal_con_ref(flujo: &mut Vec<u8>, ref_idc: u8, tipo: u8, rbsp: &[u8]) {
    flujo.extend_from_slice(&[0, 0, 0, 1, (ref_idc << DESPLAZAMIENTO_REF_IDC) | tipo]);
    let mut ceros = 0;
    for &b in rbsp {
        if ceros >= 2 && b <= 3 {
            flujo.push(3);
            ceros = 0;
        }
        flujo.push(b);
        ceros = if b == 0 { ceros + 1 } else { 0 };
    }
}

fn cerrar(mut w: BitWriter) -> Vec<u8> {
    w.rbsp_trailing_bits();
    w.into_bytes()
}

/// SPS Extended de 2×2 macrobloques, solo cuadros (cláusula 7.3.2.1.1).
fn sps() -> Vec<u8> {
    sps_con_recorte(0)
}

/// Como [`sps`], con `frame_crop_bottom_offset` (sin recorte si es 0).
fn sps_con_recorte(abajo: u32) -> Vec<u8> {
    sps_de(0, abajo)
}

/// Como [`sps_con_recorte`], con `seq_parameter_set_id`.
fn sps_de(id: u32, abajo: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(PERFIL_EXTENDED, 8);
    w.write_bits(0, 8); // constraint_set0..5_flag y reserved_zero_2bits
    w.write_bits(NIVEL_30, 8);
    w.write_ue(id); // seq_parameter_set_id
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(POC_TIPO_2);
    w.write_ue(1); // max_num_ref_frames
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(1); // pic_width_in_mbs_minus1
    w.write_ue(1); // pic_height_in_map_units_minus1
    w.write_bit(true); // frame_mbs_only_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(abajo > 0); // frame_cropping_flag
    if abajo > 0 {
        for desplazamiento in [0, 0, 0, abajo] {
            w.write_ue(desplazamiento); // frame_crop_left/right/top/bottom_offset
        }
    }
    w.write_bit(false); // vui_parameters_present_flag
    cerrar(w)
}

/// PPS con una referencia activa, control del filtro y `redundant_pic_cnt` en las cabeceras.
fn pps(cabac: bool, cip: bool) -> Vec<u8> {
    pps_de(if cabac { PPS_CABAC } else { PPS_CAVLC }, cabac, cip, 0)
}

/// Como [`pps`], con `pic_parameter_set_id` y `pic_init_qp_minus26`.
fn pps_de(id: u32, cabac: bool, cip: bool, init_qp_menos_26: i32) -> Vec<u8> {
    pps_de_sps(id, 0, cabac, cip, init_qp_menos_26)
}

/// Como [`pps_de`], con el `seq_parameter_set_id` que cita.
fn pps_de_sps(id: u32, sps_id: u32, cabac: bool, cip: bool, init_qp_menos_26: i32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(id);
    w.write_ue(sps_id); // seq_parameter_set_id
    w.write_bit(cabac); // entropy_coding_mode_flag
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    w.write_ue(0); // num_slice_groups_minus1
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_bit(false); // weighted_pred_flag
    w.write_bits(0, 2); // weighted_bipred_idc
    w.write_se(init_qp_menos_26); // pic_init_qp_minus26
    w.write_se(0); // pic_init_qs_minus26
    w.write_se(0); // chroma_qp_index_offset
    w.write_bit(true); // deblocking_filter_control_present_flag
    w.write_bit(cip); // constrained_intra_pred_flag
    w.write_bit(true); // redundant_pic_cnt_present_flag
    cerrar(w)
}

/// Corte IDR con los cuatro macrobloques en `I_PCM` a [`MUESTRA_PCM`].
fn idr() -> Vec<u8> {
    idr_de(MBS, 0)
}

/// Como [`idr`], con solo los `mbs` primeros macrobloques y otro `idr_pic_id`.
fn idr_de(mbs: u32, idr_pic_id: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_I);
    w.write_ue(PPS_CAVLC);
    w.write_bits(0, 4); // frame_num
    w.write_ue(idr_pic_id);
    w.write_ue(0); // redundant_pic_cnt
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    for _ in 0..mbs {
        w.write_ue(MB_I_PCM);
        w.align_zero();
        w.write_aligned_bytes(&[MUESTRA_PCM; MUESTRAS_LUMA]);
        w.write_aligned_bytes(&[MUESTRA_PCM; MUESTRAS_CROMA]);
    }
    cerrar(w)
}

/// Cabecera del corte P de la imagen 1 (cláusula 7.3.3), con `redundant_pic_cnt` y, en CABAC,
/// `cabac_init_idc`.
fn cabecera_p(w: &mut BitWriter, redundant_pic_cnt: u32, cabac: bool) {
    cabecera_p_de(w, 1, redundant_pic_cnt, cabac);
}

/// Como [`cabecera_p`], con `frame_num`.
fn cabecera_p_de(w: &mut BitWriter, frame_num: u32, redundant_pic_cnt: u32, cabac: bool) {
    cabecera_p_ref(w, frame_num, redundant_pic_cnt, cabac, true);
}

/// Como [`cabecera_p_de`]; sin `referencia` (`nal_ref_idc` 0) no lleva `dec_ref_pic_marking`.
fn cabecera_p_ref(
    w: &mut BitWriter,
    frame_num: u32,
    redundant_pic_cnt: u32,
    cabac: bool,
    referencia: bool,
) {
    let pps = if cabac { PPS_CABAC } else { PPS_CAVLC };
    cabecera_p_con_pps(w, frame_num, redundant_pic_cnt, pps, cabac, referencia);
}

/// Como [`cabecera_p_ref`], con `pic_parameter_set_id`.
fn cabecera_p_con_pps(
    w: &mut BitWriter,
    frame_num: u32,
    redundant_pic_cnt: u32,
    pps: u32,
    cabac: bool,
    referencia: bool,
) {
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_P);
    w.write_ue(pps);
    w.write_bits(frame_num, 4);
    w.write_ue(redundant_pic_cnt);
    w.write_bit(false); // num_ref_idx_active_override_flag
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    if referencia {
        w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    }
    if cabac {
        w.write_ue(0); // cabac_init_idc
    }
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
}

/// `nC` de un bloque con vecinos `a` y `b` (`None` si no están o no cuentan), cláusula 9.2.1.
fn nc(a: Option<usize>, b: Option<usize>) -> i32 {
    let n = match (a, b) {
        (Some(a), Some(b)) => (a + b + 1) >> 1,
        (Some(n), None) | (None, Some(n)) => n,
        (None, None) => 0,
    };
    i32::try_from(n).expect("nC")
}

/// `TotalCoeff` de cada bloque 4×4 de un macrobloque ya escrito: luma `[y][x]` y croma
/// `[componente][y][x]`.
#[derive(Clone, Copy, Default)]
struct Totales {
    luma: [[usize; 4]; 4],
    croma: [[[usize; 2]; 2]; 2],
}

/// Escribe la imagen P de 2×2: el macrobloque 0 es inter con residuo de luma y croma, el 1 y el
/// 2 son `I_16x16` con DC de luma y croma con AC, y el 3 es `I_PCM`. Lleva los `TotalCoeff` para
/// el `nC` de los bloques siguientes.
struct Imagen {
    totales: [Totales; 4],
    /// Con CIP y partición, el inter no cuenta para el `nC` de los intra (cláusula 9.2.1, paso 5).
    excluir_inter: bool,
}

impl Imagen {
    fn new(excluir_inter: bool) -> Self {
        Self {
            totales: [Totales::default(); 4],
            excluir_inter,
        }
    }

    /// Totales del macrobloque vecino de `addr` (el de la izquierda o el de arriba), si está y
    /// cuenta para su `nC`.
    fn vecino(&self, addr: usize, izquierda: bool) -> Option<&Totales> {
        let (x, y) = (addr % ANCHO_MB, addr / ANCHO_MB);
        let n = if izquierda {
            (x > 0).then(|| addr - 1)
        } else {
            (y > 0).then(|| addr - ANCHO_MB)
        }?;
        let excluido = self.excluir_inter && addr != 0 && n == 0;
        (!excluido).then(|| &self.totales[n])
    }

    /// `nC` del bloque de luma (x, y) de `addr`.
    fn nc_luma(&self, addr: usize, x: usize, y: usize) -> i32 {
        let propio = &self.totales[addr].luma;
        let a = if x > 0 {
            Some(propio[y][x - 1])
        } else {
            self.vecino(addr, true).map(|t| t.luma[y][3])
        };
        let b = if y > 0 {
            Some(propio[y - 1][x])
        } else {
            self.vecino(addr, false).map(|t| t.luma[3][x])
        };
        nc(a, b)
    }

    /// `nC` del bloque de croma (x, y) del componente `c` de `addr`.
    fn nc_croma(&self, addr: usize, c: usize, x: usize, y: usize) -> i32 {
        let propio = &self.totales[addr].croma[c];
        let a = if x > 0 {
            Some(propio[y][x - 1])
        } else {
            self.vecino(addr, true).map(|t| t.croma[c][y][1])
        };
        let b = if y > 0 {
            Some(propio[y - 1][x])
        } else {
            self.vecino(addr, false).map(|t| t.croma[c][1][x])
        };
        nc(a, b)
    }

    /// Croma de `addr` (cláusula 7.3.5.3): DC de Cb y Cr y, después, los AC de Cb y de Cr.
    fn residuo_croma(&mut self, w: &mut BitWriter, addr: usize, ac: &[i32; 15]) {
        for _ in 0..2 {
            encode_residual_block(w, &NIVELES_DC_CROMA, 4, NC_DC_CROMA_420);
        }
        for c in 0..2 {
            for &(x, y) in &BLOQUE_CROMA_XY {
                let n = self.nc_croma(addr, c, x, y);
                self.totales[addr].croma[c][y][x] = encode_residual_block(w, ac, 15, n);
            }
        }
    }

    /// Residuo del inter (macrobloque 0): los 16 bloques de luma y la croma.
    fn residuo_inter(&mut self, w: &mut BitWriter) {
        self.residuo_inter_de(w, 0);
    }

    /// Como [`Imagen::residuo_inter`], en el macrobloque `addr`, que también es inter.
    fn residuo_inter_de(&mut self, w: &mut BitWriter, addr: usize) {
        for &(x, y) in &BLOQUE_XY {
            let n = self.nc_luma(addr, x, y);
            self.totales[addr].luma[y][x] = encode_residual_block(w, &NIVELES_INTER, 16, n);
        }
        self.residuo_croma(w, addr, &NIVELES_AC_CROMA_INTER);
    }

    /// Residuo de un intra: el DC de luma (con el `nC` del bloque 0; no cambia los totales de
    /// luma, que son los de los AC) y la croma.
    fn residuo_intra(&mut self, w: &mut BitWriter, addr: usize) {
        encode_residual_block(w, &NIVELES_DC, 16, self.nc_luma(addr, 0, 0));
        self.residuo_croma(w, addr, &NIVELES_AC_CROMA_INTRA);
    }
}

/// Elementos de categoría 2 del inter (hasta `mb_qp_delta`).
fn cabecera_mb_inter(w: &mut BitWriter) {
    w.write_ue(0); // mb_skip_run
    w.write_ue(MB_P_16X16);
    w.write_se(0); // mvd_l0 x
    w.write_se(0); // mvd_l0 y
    write_cbp_inter(w, CBP_INTER);
    w.write_se(0); // mb_qp_delta
}

/// Elementos de categoría 2 de un intra (hasta `mb_qp_delta`).
fn cabecera_mb_intra(w: &mut BitWriter) {
    w.write_ue(0); // mb_skip_run
    w.write_ue(MB_I16_DC_CROMA_EN_P);
    w.write_ue(CROMA_DC);
    w.write_se(0); // mb_qp_delta
}

/// Elementos de categoría 2 del `I_PCM`.
fn cabecera_mb_pcm(w: &mut BitWriter) {
    w.write_ue(0); // mb_skip_run
    w.write_ue(MB_I_PCM_EN_P);
}

/// Elementos de categoría 3 del `I_PCM`: `pcm_alignment_zero_bit` y las muestras.
fn muestras_pcm(w: &mut BitWriter) {
    w.align_zero();
    w.write_aligned_bytes(&[MUESTRA_PCM_P; MUESTRAS_LUMA]);
    w.write_aligned_bytes(&[MUESTRA_PCM_P; MUESTRAS_CROMA]);
}

/// La imagen P en un solo corte.
fn corte_p() -> Vec<u8> {
    let mut w = BitWriter::new();
    let mut img = Imagen::new(false);
    cabecera_p(&mut w, 0, false);
    cabecera_mb_inter(&mut w);
    img.residuo_inter(&mut w);
    for addr in 1..3 {
        cabecera_mb_intra(&mut w);
        img.residuo_intra(&mut w, addr);
    }
    cabecera_mb_pcm(&mut w);
    muestras_pcm(&mut w);
    cerrar(w)
}

/// Cabecera de una partición B o C (cláusula 7.3.2.9.2 y cláusula 7.3.2.9.3).
fn cabecera_bc(slice_id: u32, redundant_pic_cnt: u32) -> BitWriter {
    let mut w = BitWriter::new();
    w.write_ue(slice_id);
    w.write_ue(redundant_pic_cnt);
    w
}

/// La imagen P partida: `(A, B, C)`. Con `cip`, los intra se escriben sin el vecino inter.
fn particiones_p(cip: bool, cabac: bool) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    particiones_con(cip, |a| cabecera_p(a, 0, cabac))
}

/// Como [`particiones_p`], con la cabecera de corte que escribe `cabecera`.
fn particiones_con(
    cip: bool,
    cabecera: impl FnOnce(&mut BitWriter),
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut img = Imagen::new(cip);
    let mut a = BitWriter::new();
    cabecera(&mut a);
    a.write_ue(0); // slice_id
    cabecera_mb_inter(&mut a);
    cabecera_mb_intra(&mut a);
    cabecera_mb_intra(&mut a);
    cabecera_mb_pcm(&mut a);
    let mut c = cabecera_bc(0, 0);
    img.residuo_inter(&mut c);
    let mut b = cabecera_bc(0, 0);
    for addr in 1..3 {
        img.residuo_intra(&mut b, addr);
    }
    muestras_pcm(&mut b);
    (cerrar(a), cerrar(b), cerrar(c))
}

/// SPS, los dos PPS (CAVLC y CABAC) e IDR.
fn inicio(cip: bool) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps());
    anadir_nal(&mut f, NAL_PPS, &pps(false, cip));
    anadir_nal(&mut f, NAL_PPS, &pps(true, cip));
    anadir_nal(&mut f, NAL_IDR, &idr());
    f
}

/// Muestras de luma, Cb y Cr de cada imagen decodificada.
fn imagenes(f: &[u8]) -> Result<Vec<Vec<u8>>, DecodeError> {
    Ok(Decoder::new()
        .decode_stream(f)?
        .into_iter()
        .map(|i| {
            let i = i.into_bits8().expect("8 bits");
            [i.y, i.u, i.v].concat()
        })
        .collect())
}

/// La imagen P sin partir: la referencia de las comparaciones.
fn referencia(cip: bool) -> Vec<Vec<u8>> {
    let mut f = inicio(cip);
    anadir_nal(&mut f, NAL_CORTE, &corte_p());
    let img = imagenes(&f).expect("corte sin partir");
    assert_eq!(img.len(), 2);
    // El residuo cambió la imagen P: el inter no es una copia de la IDR.
    assert_ne!(img[1], img[0]);
    img
}

fn partido(cip: bool, orden: &[(u8, &[u8])]) -> Result<Vec<Vec<u8>>, DecodeError> {
    let mut f = inicio(cip);
    for &(tipo, rbsp) in orden {
        anadir_nal(&mut f, tipo, rbsp);
    }
    imagenes(&f)
}

#[test]
fn la_imagen_partida_en_a_b_y_c_se_decodifica_como_sin_partir() {
    for cip in [false, true] {
        let (a, b, c) = particiones_p(cip, false);
        let img = partido(cip, &[(NAL_A, &a[..]), (NAL_B, &b[..]), (NAL_C, &c[..])]);
        assert_eq!(img, Ok(referencia(cip)), "cip = {cip}");
    }
}

#[test]
fn con_cip_el_vecino_inter_no_cuenta_para_nc_del_intra_partido() {
    // La B escrita con el vecino inter (como un corte sin partir) no es la de un flujo
    // conforme: decodificada con la regla de cláusula 9.2.1 no da la imagen de referencia.
    let (a, _, c) = particiones_p(false, false);
    let (_, b_sin_regla, _) = particiones_p(false, false);
    let img = partido(
        true,
        &[(NAL_A, &a[..]), (NAL_B, &b_sin_regla[..]), (NAL_C, &c[..])],
    );
    assert_eq!(img, Err(DecodeError::Truncated));
}

#[test]
fn una_imagen_sin_la_particion_que_necesita_es_un_error() {
    let (a, b, c) = particiones_p(false, false);
    for orden in [
        [(NAL_A, a.as_slice()), (NAL_C, c.as_slice())],
        [(NAL_A, a.as_slice()), (NAL_B, b.as_slice())],
    ] {
        assert_eq!(partido(false, &orden), Err(DecodeError::Truncated));
    }
}

#[test]
fn las_particiones_de_una_imagen_redundante_se_descartan() {
    let (a, b, c) = particiones_p(false, false);
    // Imagen redundante (redundant_pic_cnt 1, tras la primaria como pide cláusula 7.4.1.2.3) con el mismo
    // slice_id y otro residuo: su A se descarta y sus B y C no se reclaman ni dan error.
    let mut a_red = BitWriter::new();
    cabecera_p(&mut a_red, 1, false);
    a_red.write_ue(0); // slice_id
    let mut b_red = cabecera_bc(0, 1);
    b_red.write_ue(7);
    let mut c_red = cabecera_bc(0, 1);
    c_red.write_ue(7);
    let (a_red, b_red, c_red) = (cerrar(a_red), cerrar(b_red), cerrar(c_red));
    let img = partido(
        false,
        &[
            (NAL_A, &a[..]),
            (NAL_B, &b[..]),
            (NAL_C, &c[..]),
            (NAL_A, &a_red[..]),
            (NAL_B, &b_red[..]),
            (NAL_C, &c_red[..]),
        ],
    );
    assert_eq!(img, Ok(referencia(false)));
}

#[test]
fn tras_la_imagen_partida_sigue_la_siguiente_unidad_de_acceso() {
    let (a, b, c) = particiones_p(false, false);
    let mut f = inicio(false);
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    // Un PPS va entre las dos unidades; luego, un corte P de frame_num 2 todo saltado.
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    anadir_nal(&mut f, NAL_CORTE, &corte_saltado());
    let img = imagenes(&f).expect("tres imágenes");
    let mut esperado = referencia(false);
    esperado.push(esperado[1].clone());
    assert_eq!(img, esperado);
}

/// Corte P de `frame_num` 2 con todos los macrobloques saltados: copia la imagen P.
fn corte_saltado() -> Vec<u8> {
    let mut w = BitWriter::new();
    cabecera_p_de(&mut w, 2, 0, false);
    w.write_ue(MBS); // mb_skip_run: todos los macrobloques
    cerrar(w)
}

#[test]
fn la_particion_con_cabac_se_rechaza() {
    let (a, b, c) = particiones_p(false, true);
    let mut f = inicio(false);
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    assert_eq!(
        imagenes(&f),
        Err(DecodeError::Unsupported("data partitioning with CABAC"))
    );
}

#[test]
fn una_b_redundante_no_sustituye_a_la_primaria_perdida() {
    // Se pierde la B primaria; la redundante lleva el mismo residuo, pero no es de la imagen
    // primaria: la A primaria se queda sin su B y la imagen es un error.
    let (a, b, c) = particiones_p(false, false);
    let mut a_red = BitWriter::new();
    cabecera_p(&mut a_red, 1, false);
    a_red.write_ue(0); // slice_id
    let a_red = cerrar(a_red);
    let mut b_red = cabecera_bc(0, 1);
    let mut cola = crust_h264_common::bit_reader::BitReader::new(&b);
    cola.read_ue().expect("slice_id");
    cola.read_ue().expect("redundant_pic_cnt");
    while cola.more_rbsp_data() {
        b_red.write_bit(cola.read_bit().expect("bit"));
    }
    let b_red = cerrar(b_red);
    let img = partido(
        false,
        &[
            (NAL_A, &a[..]),
            (NAL_C, &c[..]),
            (NAL_A, &a_red[..]),
            (NAL_B, &b_red[..]),
        ],
    );
    assert_eq!(img, Err(DecodeError::Truncated));
}

#[test]
fn la_imagen_partida_sale_al_empezar_la_siguiente() {
    // Dos imágenes partidas seguidas, sin NAL no VCL entre ellas. La segunda (frame_num 2, toda
    // saltada) solo tiene A. Al llegar su A, la primera ya está completa y sale sin esperar al
    // fin del flujo; la segunda sale con `terminar_flujo`.
    let (a, b, c) = particiones_p(false, false);
    let mut a2 = BitWriter::new();
    cabecera_p_de(&mut a2, 2, 0, false);
    a2.write_ue(0); // slice_id
    a2.write_ue(MBS); // mb_skip_run: todos los macrobloques
    let a2 = cerrar(a2);
    let mut f = inicio(false);
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c), (NAL_A, &a2)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    let mut d = Decoder::new();
    let mut antes = 0;
    for au in split_access_units(&f) {
        let mut siguiente = d.decode(au).expect("unidad");
        while siguiente.is_some() {
            antes += 1;
            siguiente = d.otra_salida();
        }
    }
    assert_eq!(
        antes, 2,
        "la IDR y la primera P salen antes del fin del flujo"
    );
    d.terminar_flujo().expect("fin");
    let mut despues = 0;
    while d.vaciar().is_some() {
        despues += 1;
    }
    assert_eq!(despues, 1, "la segunda P sale al terminar el flujo");
}

#[test]
fn una_nal_no_vcl_dentro_de_la_imagen_partida_no_la_cierra() {
    // El relleno (12) y los tipos sin especificar (0 y 24 a 31) pueden ir tras el primer VCL de
    // la imagen primaria (cláusula 7.4.1.2.3; cláusula 7.4.1.2.5, 5789-5793), y un SPS o un
    // PPS, antes del último (NOTE 2, 5644-5646). Ninguno empieza ahí otra unidad de acceso: la A
    // ha de esperar a su B y a su C.
    let (a, b, c) = particiones_p(false, false);
    let mut intercaladas = vec![
        (NAL_RELLENO, RBSP_RELLENO.to_vec()),
        (NAL_SPS, sps()),
        (NAL_PPS, pps(false, false)),
        (NAL_PPS, pps_de(PPS_SIN_USAR, false, false, OTRO_INIT_QP)),
    ];
    for tipo in NAL_SIN_ESPECIFICAR {
        intercaladas.push((tipo, RBSP_VACIO.to_vec()));
    }
    for (tipo, rbsp) in &intercaladas {
        for tras_b in [false, true] {
            let mut orden = vec![(NAL_A, &a[..])];
            if tras_b {
                orden.push((NAL_B, &b[..]));
            }
            orden.push((*tipo, &rbsp[..]));
            if !tras_b {
                orden.push((NAL_B, &b[..]));
            }
            orden.push((NAL_C, &c[..]));
            assert_eq!(
                partido(false, &orden),
                Ok(referencia(false)),
                "NAL {tipo}, tras la B: {tras_b}"
            );
        }
    }
}

#[test]
fn un_pps_que_cambia_el_de_la_imagen_retenida_la_cierra_antes() {
    // Un PPS con el identificador del activo y otro contenido solo puede ir entre dos imágenes
    // (cláusula 7.4.1.2.1): la imagen retenida se decodifica con el PPS que tenía.
    // Con el nuevo (otro QP) la imagen P saldría distinta.
    let (a, b, c) = particiones_p(false, false);
    let mut f = inicio(false);
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    anadir_nal(
        &mut f,
        NAL_PPS,
        &pps_de(PPS_CAVLC, false, false, OTRO_INIT_QP),
    );
    anadir_nal(&mut f, NAL_CORTE, &corte_saltado());
    let mut esperado = referencia(false);
    esperado.push(esperado[1].clone());
    assert_eq!(imagenes(&f), Ok(esperado));
}

/// Lo que deja cada llamada a `decode` con las unidades de `f`, en orden: su error y cuántas
/// imágenes salen (la de `decode` y las de `otra_salida`). Al final, lo mismo de
/// `terminar_flujo` y `vaciar`.
fn por_unidades(f: &[u8]) -> Vec<(Option<DecodeError>, usize)> {
    por_unidades_de(&split_access_units(f))
}

/// Como [`por_unidades`], con las unidades ya separadas (una NAL no VCL puede ir sola).
fn por_unidades_de(unidades: &[&[u8]]) -> Vec<(Option<DecodeError>, usize)> {
    let mut d = Decoder::new();
    let mut resultados = Vec::new();
    for &au in unidades {
        let r = d.decode(au);
        let mut salen = usize::from(matches!(r, Ok(Some(_))));
        while d.otra_salida().is_some() {
            salen += 1;
        }
        resultados.push((r.err(), salen));
    }
    let r = d.terminar_flujo();
    let mut salen = 0;
    while d.vaciar().is_some() {
        salen += 1;
    }
    resultados.push((r.err(), salen));
    resultados
}

#[test]
fn una_a_sin_su_b_no_reclama_la_b_de_la_imagen_siguiente() {
    // P1 no es de referencia y pierde su B; P2 es de referencia y repite frame_num 1: su imagen
    // de referencia anterior es la IDR (PrevRefFrameNum 0, cláusula 7.4.3). Solo
    // las separa nal_ref_idc (cláusula 7.4.1.2.4). Si la A de P1 tomara la B de P2,
    // P1 saldría con el residuo de P2.
    let (a1, _, c1) = particiones_con(false, |a| cabecera_p_ref(a, 1, 0, false, false));
    let (a2, b2, c2) = particiones_p(false, false);
    let mut f = inicio(false);
    anadir_nal_con_ref(&mut f, 0, NAL_A, &a1);
    anadir_nal_con_ref(&mut f, 0, NAL_C, &c1);
    for (tipo, rbsp) in [(NAL_A, &a2), (NAL_B, &b2), (NAL_C, &c2)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    // Unidades: inicio con la IDR, A1, C1, A2, B2 y C2. La A2 cierra P1, a la que le falta la B:
    // error en esa llamada. P1 queda a medias, así que P2 tampoco sale (el decodificador no se
    // recupera de una imagen incompleta) y terminar_flujo lo anuncia.
    let t = Some(DecodeError::Truncated);
    assert_eq!(
        por_unidades(&f),
        vec![
            (None, 1),
            (None, 0),
            (None, 0),
            (t.clone(), 0),
            (None, 0),
            (None, 0),
            (t, 0)
        ]
    );
}

#[test]
fn la_unidad_que_cierra_una_imagen_retenida_erronea_se_decodifica() {
    // La A de CABAC se rechaza al decodificarse, antes de empezar la imagen. Su error sale en la
    // llamada que la cierra (una IDR, sola o tras un delimitador), y esa unidad se decodifica
    // igual: la IDR sale por otra_salida.
    let (a, b, c) = particiones_p(false, true);
    let mut idr_sola = Vec::new();
    anadir_nal(&mut idr_sola, NAL_IDR, &idr());
    let mut con_aud = Vec::new();
    anadir_nal(&mut con_aud, NAL_AUD, &RBSP_AUD_I);
    con_aud.extend_from_slice(&idr_sola);
    for cierre in [idr_sola.clone(), con_aud] {
        let mut d = Decoder::new();
        let primera = d.decode(&inicio(false)).expect("IDR").expect("sale");
        for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c)] {
            let mut u = Vec::new();
            anadir_nal(&mut u, tipo, rbsp);
            assert_eq!(d.decode(&u).map(|i| i.is_some()), Ok(false), "retenida");
        }
        assert_eq!(
            d.decode(&cierre).map(|i| i.is_some()),
            Err(DecodeError::Unsupported("data partitioning with CABAC"))
        );
        let segunda = d
            .otra_salida()
            .expect("la IDR que cierra la imagen retenida");
        assert_eq!(
            segunda.into_bits8().expect("8 bits").y,
            primera.into_bits8().expect("8 bits").y
        );
        assert!(d.otra_salida().is_none());
    }
}

/// Una NAL suelta, con código de inicio y `nal_ref_idc` [`REF_IDC`].
fn nal(tipo: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut f = Vec::new();
    anadir_nal(&mut f, tipo, rbsp);
    f
}

/// RBSP mínimo de una NAL no VCL de tipo `tipo` para estas pruebas.
fn rbsp_no_vcl(tipo: u8) -> &'static [u8] {
    if tipo == NAL_AUD {
        &RBSP_AUD_I
    } else {
        &RBSP_VACIO
    }
}

#[test]
fn cada_nal_que_empieza_otra_unidad_cierra_sola_la_imagen_retenida() {
    // Sin otro VCL detrás: la imagen partida sale en la llamada que trae esa NAL, no al terminar.
    let (a, b, c) = particiones_p(false, false);
    let (ini, na, nb, nc) = (
        inicio(false),
        nal(NAL_A, &a),
        nal(NAL_B, &b),
        nal(NAL_C, &c),
    );
    for tipo in NAL_QUE_CIERRAN {
        let cierre = nal(tipo, rbsp_no_vcl(tipo));
        let unidades = [&ini[..], &na[..], &nb[..], &nc[..], &cierre[..]];
        assert_eq!(
            por_unidades_de(&unidades),
            vec![
                (None, 1),
                (None, 0),
                (None, 0),
                (None, 0),
                (None, 1),
                (None, 0)
            ],
            "nal_unit_type {tipo}"
        );
    }
}

#[test]
fn un_sps_que_cambia_el_de_la_imagen_retenida_la_cierra_antes() {
    // Un SPS con el identificador del activo y otro contenido (aquí, un recorte) solo puede ir
    // entre dos secuencias (cláusula 7.4.1.2.1): la imagen retenida se decodifica con
    // el SPS que tenía y sale sin recortar; la IDR que sigue, con el nuevo.
    let (a, b, c) = particiones_p(false, false);
    let mut f = inicio(false);
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    anadir_nal(&mut f, NAL_SPS, &sps_con_recorte(RECORTE_ABAJO));
    anadir_nal(&mut f, NAL_IDR, &idr());
    let mut solo_idr = Vec::new();
    anadir_nal(&mut solo_idr, NAL_SPS, &sps_con_recorte(RECORTE_ABAJO));
    anadir_nal(&mut solo_idr, NAL_PPS, &pps(false, false));
    anadir_nal(&mut solo_idr, NAL_IDR, &idr());
    let recortada = imagenes(&solo_idr).expect("IDR recortada").remove(0);
    let mut esperado = referencia(false);
    assert_ne!(
        recortada.len(),
        esperado[0].len(),
        "el recorte cambia el tamaño"
    );
    esperado.push(recortada);
    assert_eq!(imagenes(&f), Ok(esperado.clone()));
    // `decode_stream` vacía la cola al ver el IDR, antes que el SPS; unidad a unidad, el SPS
    // llega con la imagen retenida y es él quien debe cerrarla.
    assert_eq!(imagenes_por_unidades(&f), Ok(esperado));
}

/// Como [`imagenes`], pero con [`Decoder::decode`] unidad a unidad y en orden de salida.
fn imagenes_por_unidades(f: &[u8]) -> Result<Vec<Vec<u8>>, DecodeError> {
    let mut d = Decoder::new();
    let mut salida = Vec::new();
    for au in split_access_units(f) {
        salida.extend(d.decode(au)?);
        salida.extend(core::iter::from_fn(|| d.otra_salida()));
    }
    d.terminar_flujo()?;
    salida.extend(core::iter::from_fn(|| d.vaciar()));
    Ok(salida
        .into_iter()
        .map(|i| {
            let i = i.into_bits8().expect("8 bits");
            [i.y, i.u, i.v].concat()
        })
        .collect())
}

/// Corte P que cita un PPS que no existe: falla con `MissingParameterSet`.
fn corte_sin_pps() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(CORTE_P);
    w.write_ue(PPS_INEXISTENTE);
    cerrar(w)
}

/// Decodificador tras la IDR de [`inicio`] y con la imagen P en CABAC retenida (A, B y C), que
/// falla con `Unsupported` al decodificarse.
fn con_imagen_cabac_retenida() -> Decoder {
    let (a, b, c) = particiones_p(false, true);
    let mut d = Decoder::new();
    d.decode(&inicio(false)).expect("IDR").expect("sale");
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c)] {
        assert_eq!(d.decode(&nal(tipo, rbsp)).map(|i| i.is_some()), Ok(false));
    }
    d
}

/// Error de la imagen P partida en CABAC.
const ERROR_CABAC: DecodeError = DecodeError::Unsupported("data partitioning with CABAC");

#[test]
fn el_error_de_la_imagen_retenida_gana_al_de_la_nal_que_la_sigue() {
    // El delimitador cierra la imagen retenida (error de CABAC) y el corte que lo sigue en la
    // misma unidad falla también, después: decode devuelve el primero.
    let mut d = Decoder::new();
    d.decode(&inicio(false)).expect("IDR");
    assert_eq!(
        d.decode(&nal(NAL_CORTE, &corte_sin_pps()))
            .map(|i| i.is_some()),
        Err(DecodeError::MissingParameterSet),
        "el corte falla por sí solo"
    );
    let mut d = con_imagen_cabac_retenida();
    let unidad = [nal(NAL_AUD, &RBSP_AUD_I), nal(NAL_CORTE, &corte_sin_pps())].concat();
    assert_eq!(d.decode(&unidad).map(|i| i.is_some()), Err(ERROR_CABAC));
}

#[test]
fn de_dos_imagenes_retenidas_erroneas_gana_el_primer_error() {
    // En una sola llamada se cierran dos imágenes retenidas que fallan: la de CABAC (la cierra la
    // A de la segunda, que cita otro PPS) y la segunda, una A sin su C (la cierra el
    // delimitador), que falla con Truncated. decode devuelve el primero.
    let mut d = con_imagen_cabac_retenida();
    let (a, _, _) = particiones_p(false, false);
    let unidad = [nal(NAL_A, &a), nal(NAL_AUD, &RBSP_AUD_I)].concat();
    assert_eq!(d.decode(&unidad).map(|i| i.is_some()), Err(ERROR_CABAC));
    // La segunda sí falló: quedó a medias.
    assert_eq!(d.terminar_flujo(), Err(DecodeError::Truncated));
}

#[test]
fn una_imagen_retenida_erronea_falla_aunque_la_siga_una_redundante() {
    // La A primaria pierde su B y detrás va la A de una imagen redundante (que se descarta sin
    // error). La imagen se rechaza en la llamada que la cierra, no solo al terminar el flujo.
    let (a, _, c) = particiones_p(false, false);
    let mut a_red = BitWriter::new();
    cabecera_p(&mut a_red, 1, false);
    a_red.write_ue(0); // slice_id
    let a_red = cerrar(a_red);
    let (ini, na, nc, nr) = (
        inicio(false),
        nal(NAL_A, &a),
        nal(NAL_C, &c),
        nal(NAL_A, &a_red),
    );
    let cierre = nal(NAL_AUD, &RBSP_AUD_I);
    let t = Some(DecodeError::Truncated);
    assert_eq!(
        por_unidades_de(&[&ini[..], &na[..], &nc[..], &nr[..], &cierre[..]]),
        vec![
            (None, 1),
            (None, 0),
            (None, 0),
            (None, 0),
            (t.clone(), 0),
            (t, 0)
        ]
    );
}

#[test]
fn una_a_sin_su_b_no_reclama_la_b_de_otra_imagen_con_otro_pps() {
    // Como `una_a_sin_su_b_no_reclama_la_b_de_la_imagen_siguiente`, pero P1 y P2 solo se
    // distinguen por pic_parameter_set_id (cláusula 7.4.1.2.4): las dos son no de
    // referencia, con frame_num 1, y P2 cita el PPS 2, igual al 0.
    let (a1, _, c1) = particiones_con(false, |a| cabecera_p_ref(a, 1, 0, false, false));
    let (a2, b2, c2) = particiones_con(false, |a| {
        cabecera_p_con_pps(a, 1, 0, PPS_SIN_USAR, false, false);
    });
    let mut f = inicio(false);
    anadir_nal(&mut f, NAL_PPS, &pps_de(PPS_SIN_USAR, false, false, 0));
    for (tipo, rbsp) in [
        (NAL_A, &a1),
        (NAL_C, &c1),
        (NAL_A, &a2),
        (NAL_B, &b2),
        (NAL_C, &c2),
    ] {
        anadir_nal_con_ref(&mut f, 0, tipo, rbsp);
    }
    let t = Some(DecodeError::Truncated);
    assert_eq!(
        por_unidades(&f),
        vec![
            (None, 1),
            (None, 0),
            (None, 0),
            (t.clone(), 0),
            (None, 0),
            (None, 0),
            (t, 0)
        ]
    );
}

#[test]
fn el_error_de_la_imagen_retenida_ante_un_idr_detiene_decode_stream() {
    // Ante un IDR, `decode_stream` decodifica la imagen retenida antes de sacar su GOP; si falla,
    // devuelve ese error y no sigue como si la imagen no hubiera existido.
    let (a, b, c) = particiones_p(false, true);
    let mut f = inicio(false);
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    anadir_nal(&mut f, NAL_IDR, &idr());
    assert_eq!(imagenes(&f), Err(ERROR_CABAC));
}

/// SPS y PPS 0 que lo cita con `seq_parameter_set_id` `sps_id`, la IDR, la imagen P partida, el
/// mismo SPS con recorte y otra IDR.
fn flujo_con_sps_que_cambia(sps_id: u32) -> Vec<u8> {
    let (a, b, c) = particiones_p(false, false);
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_de(sps_id, 0));
    anadir_nal(
        &mut f,
        NAL_PPS,
        &pps_de_sps(PPS_CAVLC, sps_id, false, false, 0),
    );
    anadir_nal(&mut f, NAL_IDR, &idr());
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    anadir_nal(&mut f, NAL_SPS, &sps_de(sps_id, RECORTE_ABAJO));
    anadir_nal(&mut f, NAL_IDR, &idr());
    f
}

#[test]
fn un_sps_distinto_del_0_que_cambia_el_de_la_imagen_retenida_tambien_la_cierra() {
    // El SPS en uso es el que cita el PPS de la imagen retenida, no el 0 (cláusula 7.4.1.2.1).
    let base = imagenes_por_unidades(&flujo_con_sps_que_cambia(0)).expect("SPS 0");
    let ultima = base.len() - 1;
    assert_eq!(base.len(), 3);
    assert_eq!(base[1].len(), base[0].len(), "la P sale sin recortar");
    assert_ne!(
        base[ultima].len(),
        base[0].len(),
        "la última IDR sale recortada"
    );
    assert_eq!(
        imagenes_por_unidades(&flujo_con_sps_que_cambia(SPS_NO_CERO)),
        Ok(base)
    );
}

#[test]
fn dos_idr_seguidas_con_otro_idr_pic_id_son_dos_imagenes() {
    // Dos IDR con distinto idr_pic_id son imágenes distintas (cláusula 7.4.1.2.4): la
    // primera, a medias, queda truncada, y los macrobloques de la segunda no se suman a ella.
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps());
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    anadir_nal(&mut f, NAL_IDR, &idr_de(MBS_A_MEDIAS, 0));
    anadir_nal(&mut f, NAL_IDR, &idr_de(MBS, OTRO_IDR_PIC_ID));
    assert_eq!(imagenes(&f), Err(DecodeError::Truncated));
}

#[test]
fn una_b_suelta_sin_su_a_se_tira() {
    // Una B que llega sin una A retenida no es de ninguna imagen: se tira, y la A que sigue
    // reclama su propia B, no la suelta.
    let (a, b, c) = particiones_p(false, false);
    let suelta = cerrar(cabecera_bc(0, 0));
    let img = partido(
        false,
        &[
            (NAL_B, &suelta[..]),
            (NAL_A, &a[..]),
            (NAL_B, &b[..]),
            (NAL_C, &c[..]),
        ],
    );
    assert_eq!(img, Ok(referencia(false)));
}

/// Decodifica unidad a unidad como enseña el manual de uso: antes de cada unidad IDR llama a
/// [`Decoder::vaciar`] y empieza otro grupo. Devuelve las imágenes de cada grupo y el resultado
/// de cada llamada a `decode` y de `terminar_flujo`.
fn grupos_con_vaciar_antes_del_idr(f: &[u8]) -> (Vec<Vec<Vec<u8>>>, Vec<Option<DecodeError>>) {
    let muestras = |i: crust_h264_video_decoder::DecodedFrame| {
        let i = i.into_bits8().expect("8 bits");
        [i.y, i.u, i.v].concat()
    };
    let mut d = Decoder::new();
    let mut grupos = vec![Vec::new()];
    let mut errores = Vec::new();
    for au in split_access_units(f) {
        if crust_h264_video_decoder::au_is_idr(au) {
            let grupo = grupos.last_mut().expect("un grupo");
            grupo.extend(core::iter::from_fn(|| d.vaciar()).map(muestras));
            grupos.push(Vec::new());
        }
        let r = d.decode(au);
        let grupo = grupos.last_mut().expect("un grupo");
        grupo.extend(r.clone().ok().flatten().map(muestras));
        grupo.extend(core::iter::from_fn(|| d.otra_salida()).map(muestras));
        errores.push(r.err());
    }
    errores.push(d.terminar_flujo().err());
    let grupo = grupos.last_mut().expect("un grupo");
    grupo.extend(core::iter::from_fn(|| d.vaciar()).map(muestras));
    (grupos, errores)
}

#[test]
fn vaciar_antes_de_un_idr_saca_la_imagen_partida_retenida() {
    // `decode` pide llamar a `vaciar` antes de una unidad IDR para sacar lo pendiente de la GOP
    // anterior. La imagen partida retenida es de esa GOP (el IDR empieza otra imagen,
    // cláusula 7.4.1.2.4): sale ahí, y no con el IDR.
    let (a, b, c) = particiones_p(false, false);
    let mut f = inicio(false);
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    anadir_nal(&mut f, NAL_IDR, &idr());
    let [primera, p] = <[Vec<u8>; 2]>::try_from(referencia(false)).expect("IDR y P");
    let (grupos, errores) = grupos_con_vaciar_antes_del_idr(&f);
    assert_eq!(
        grupos,
        vec![vec![], vec![primera.clone(), p], vec![primera]]
    );
    assert!(errores.iter().all(Option::is_none), "{errores:?}");
}

#[test]
fn el_error_de_la_imagen_que_saca_vaciar_lo_devuelve_la_llamada_siguiente() {
    // `vaciar` no devuelve errores: el de la imagen retenida que decodifica lo devuelve el
    // `decode` siguiente, una sola vez, y si no hay más unidades, `terminar_flujo`.
    let (a, b, c) = particiones_p(false, true);
    let mut f = inicio(false);
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    let mut con_idr = f.clone();
    anadir_nal(&mut con_idr, NAL_IDR, &idr());
    let (_, errores) = grupos_con_vaciar_antes_del_idr(&con_idr);
    // Unidades: la de inicio, A, B y C (una cada una) y la del IDR; al final, `terminar_flujo`.
    assert_eq!(
        errores,
        vec![None, None, None, None, Some(ERROR_CABAC), None]
    );
    let mut d = Decoder::new();
    for au in split_access_units(&f) {
        assert_eq!(d.decode(au).err(), None);
        while d.otra_salida().is_some() {}
    }
    while d.vaciar().is_some() {}
    assert_eq!(d.terminar_flujo(), Err(ERROR_CABAC));
    assert_eq!(d.terminar_flujo(), Ok(()));
}

// ---- Varios cortes por imagen, ASO e imágenes de campo ----

/// `frame_num` de la imagen que sigue a la IDR (`log2_max_frame_num` 4).
const FRAME_NUM_SEGUNDA: u32 = 1;
/// Muestra `I_PCM` del primer corte (o campo) y del segundo de las imágenes de dos partes: con
/// valores distintos, una parte perdida o duplicada cambia la imagen.
const PCM_PARTES: [u8; 2] = [60, 140];
/// Macrobloques de un campo de la secuencia de [`sps_campos`]: una fila de 2.
const MBS_CAMPO: u32 = MBS / 2;
/// `max_num_ref_frames` de [`sps_campos`]: la IDR y el par de campos.
const REFERENCIAS_CAMPOS: u32 = 2;
/// `slice_type` fuera de la tabla 7-6 (0 a 9): el corte se rechaza al leer su cabecera.
const SLICE_TYPE_INVALIDO: u32 = 10;

/// SPS Extended de 2×2 macrobloques con imágenes de campo, sin MBAFF (cláusula 7.3.2.1.1): cada campo es
/// una fila de 2 macrobloques.
fn sps_campos() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(PERFIL_EXTENDED, 8);
    w.write_bits(0, 8); // constraint_set0..5_flag y reserved_zero_2bits
    w.write_bits(NIVEL_30, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(POC_TIPO_2);
    w.write_ue(REFERENCIAS_CAMPOS);
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(1); // pic_width_in_mbs_minus1
    w.write_ue(0); // pic_height_in_map_units_minus1: una fila de pares
    w.write_bit(false); // frame_mbs_only_flag
    w.write_bit(false); // mb_adaptive_frame_field_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    cerrar(w)
}

/// Estructura de un corte de [`CorteI`].
#[derive(Clone, Copy)]
enum Estructura {
    /// Cuadro de una secuencia sin campos: la cabecera no lleva `field_pic_flag`.
    SoloCuadros,
    /// Cuadro de una secuencia con campos (`field_pic_flag` 0).
    Cuadro,
    /// Campo, con su `bottom_field_flag`.
    Campo { inferior: bool },
}

/// Corte I de macrobloques `I_PCM`, sin partir o partido en A y B.
#[derive(Clone, Copy)]
struct CorteI {
    /// `idr_pic_id` si es IDR.
    idr_pic_id: Option<u32>,
    frame_num: u32,
    estructura: Estructura,
    first_mb_in_slice: u32,
    mbs: u32,
    /// Valor de todas sus muestras.
    pcm: u8,
}

impl CorteI {
    /// Parte de la imagen I no IDR de [`FRAME_NUM_SEGUNDA`]: `mbs` macrobloques desde `primero`.
    fn de_la_segunda(estructura: Estructura, primero: u32, mbs: u32, pcm: u8) -> Self {
        Self {
            idr_pic_id: None,
            frame_num: FRAME_NUM_SEGUNDA,
            estructura,
            first_mb_in_slice: primero,
            mbs,
            pcm,
        }
    }

    /// Cabecera de corte (cláusula 7.3.3) y, en una partición A, su `slice_id` (cláusula 7.3.2.9.1).
    fn cabecera(&self, slice_id: Option<u32>) -> BitWriter {
        let mut w = BitWriter::new();
        w.write_ue(self.first_mb_in_slice);
        w.write_ue(CORTE_I);
        w.write_ue(PPS_CAVLC);
        w.write_bits(self.frame_num, 4);
        match self.estructura {
            Estructura::SoloCuadros => {}
            Estructura::Cuadro => w.write_bit(false), // field_pic_flag
            Estructura::Campo { inferior } => {
                w.write_bit(true); // field_pic_flag
                w.write_bit(inferior); // bottom_field_flag
            }
        }
        if let Some(id) = self.idr_pic_id {
            w.write_ue(id);
        }
        w.write_ue(0); // redundant_pic_cnt
        if self.idr_pic_id.is_some() {
            w.write_bit(false); // no_output_of_prior_pics_flag
            w.write_bit(false); // long_term_reference_flag
        } else {
            w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
        }
        w.write_se(0); // slice_qp_delta
        w.write_ue(SIN_FILTRO);
        if let Some(id) = slice_id {
            w.write_ue(id);
        }
        w
    }

    /// Las muestras de sus macrobloques, alineadas (cláusula 7.3.5).
    fn muestras(&self, w: &mut BitWriter) {
        for _ in 0..self.mbs {
            w.align_zero();
            w.write_aligned_bytes(&[self.pcm; MUESTRAS_LUMA]);
            w.write_aligned_bytes(&[self.pcm; MUESTRAS_CROMA]);
        }
    }

    /// El corte sin partir.
    fn sin_partir(&self) -> Vec<u8> {
        let mut w = self.cabecera(None);
        for _ in 0..self.mbs {
            w.write_ue(MB_I_PCM);
            w.align_zero();
            w.write_aligned_bytes(&[self.pcm; MUESTRAS_LUMA]);
            w.write_aligned_bytes(&[self.pcm; MUESTRAS_CROMA]);
        }
        cerrar(w)
    }

    /// Su partición A: la cabecera y los `mb_type`; las muestras van en la B.
    fn a(&self, slice_id: u32) -> Vec<u8> {
        let mut w = self.cabecera(Some(slice_id));
        for _ in 0..self.mbs {
            w.write_ue(MB_I_PCM);
        }
        cerrar(w)
    }

    /// Su partición B: las muestras `I_PCM` (categoría 3).
    fn b(&self, slice_id: u32) -> Vec<u8> {
        let mut w = cabecera_bc(slice_id, 0);
        self.muestras(&mut w);
        cerrar(w)
    }
}

/// Las dos mitades de la imagen I no IDR de [`inicio`] + 1: el corte 0 (arriba) y el 1.
fn mitades() -> [CorteI; 2] {
    [0, 1].map(|k: usize| {
        let primero = MBS_A_MEDIAS * u32::try_from(k).expect("0 o 1");
        CorteI::de_la_segunda(
            Estructura::SoloCuadros,
            primero,
            MBS_A_MEDIAS,
            PCM_PARTES[k],
        )
    })
}

/// [`inicio`] seguido de las NAL `(tipo, rbsp)`.
fn con_inicio(nals: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut f = inicio(false);
    for (tipo, rbsp) in nals {
        anadir_nal(&mut f, *tipo, rbsp);
    }
    f
}

/// La imagen de dos cortes partida en el orden `nals` sale igual que sin partir, con
/// `decode_stream` y unidad a unidad.
fn comprobar_dos_cortes(caso: &str, nals: &[(u8, Vec<u8>)]) {
    let [m0, m1] = mitades();
    let referencia = imagenes(&con_inicio(&[
        (NAL_CORTE, m0.sin_partir()),
        (NAL_CORTE, m1.sin_partir()),
    ]))
    .expect("dos cortes sin partir");
    assert_eq!(referencia.len(), 2, "{caso}");
    let f = con_inicio(nals);
    assert_eq!(imagenes(&f), Ok(referencia.clone()), "{caso}");
    assert_eq!(imagenes_por_unidades(&f), Ok(referencia), "{caso}");
}

#[test]
fn una_imagen_partida_en_dos_cortes_se_decodifica_como_sin_partir() {
    // Sin ASO, la A de cada corte precede inmediatamente a su B: la B del
    // segundo corte queda sin reclamar tras el primero y es la del segundo.
    let [m0, m1] = mitades();
    comprobar_dos_cortes(
        "A0 B0 A1 B1",
        &[
            (NAL_A, m0.a(0)),
            (NAL_B, m0.b(0)),
            (NAL_A, m1.a(1)),
            (NAL_B, m1.b(1)),
        ],
    );
}

#[test]
fn con_aso_los_cortes_partidos_en_cualquier_orden_se_decodifican_como_sin_partir() {
    // Con orden arbitrario de cortes (perfil Extended, cláusula A.2.3), las A van en cualquier orden y
    // cada B solo ha de seguir a su A; el slice_id las empareja.
    let [m0, m1] = mitades();
    comprobar_dos_cortes(
        "A1 B1 A0 B0",
        &[
            (NAL_A, m1.a(1)),
            (NAL_B, m1.b(1)),
            (NAL_A, m0.a(0)),
            (NAL_B, m0.b(0)),
        ],
    );
    comprobar_dos_cortes(
        "A0 A1 B1 B0",
        &[
            (NAL_A, m0.a(0)),
            (NAL_A, m1.a(1)),
            (NAL_B, m1.b(1)),
            (NAL_B, m0.b(0)),
        ],
    );
}

#[test]
fn un_corte_partido_y_otro_sin_partir_forman_una_sola_imagen() {
    // Desde la primera A, los cortes sin partir de la misma imagen también se retienen: el
    // orden de decodificación no cambia.
    let [m0, m1] = mitades();
    comprobar_dos_cortes(
        "corte 0 sin partir, A1 B1",
        &[
            (NAL_CORTE, m0.sin_partir()),
            (NAL_A, m1.a(1)),
            (NAL_B, m1.b(1)),
        ],
    );
    comprobar_dos_cortes(
        "A0 B0, corte 1 sin partir",
        &[
            (NAL_A, m0.a(0)),
            (NAL_B, m0.b(0)),
            (NAL_CORTE, m1.sin_partir()),
        ],
    );
}

/// Flujo de campos: SPS y PPS, IDR de cuadro, el par de campos de la imagen siguiente (cada uno
/// sin partir o en A y B) y otra IDR.
fn flujo_de_campos(superior_partido: bool, inferior_partido: bool) -> Vec<u8> {
    let idr = |idr_pic_id| CorteI {
        idr_pic_id: Some(idr_pic_id),
        frame_num: 0,
        estructura: Estructura::Cuadro,
        first_mb_in_slice: 0,
        mbs: MBS,
        pcm: MUESTRA_PCM,
    };
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_campos());
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    anadir_nal(&mut f, NAL_IDR, &idr(0).sin_partir());
    for (k, (inferior, partido)) in [(false, superior_partido), (true, inferior_partido)]
        .into_iter()
        .enumerate()
    {
        let campo =
            CorteI::de_la_segunda(Estructura::Campo { inferior }, 0, MBS_CAMPO, PCM_PARTES[k]);
        if partido {
            anadir_nal(&mut f, NAL_A, &campo.a(0));
            anadir_nal(&mut f, NAL_B, &campo.b(0));
        } else {
            anadir_nal(&mut f, NAL_CORTE, &campo.sin_partir());
        }
    }
    anadir_nal(&mut f, NAL_IDR, &idr(OTRO_IDR_PIC_ID).sin_partir());
    f
}

#[test]
fn los_campos_partidos_forman_su_par_como_sin_partir() {
    // Cada campo es otra imagen (bottom_field_flag, cláusula 7.4.1.2.4): el retenido se cierra al llegar
    // el otro, o ante el IDR con `vaciar`, que lo decodifica antes de soltar el campo pendiente
    // para que se emparejen (los dos campos salen en un cuadro, no como dos campos sueltos).
    let referencia = flujo_de_campos(false, false);
    let por_flujo = imagenes(&referencia).expect("campos sin partir");
    let (por_grupos, errores) = grupos_con_vaciar_antes_del_idr(&referencia);
    assert_eq!(por_flujo.len(), 3, "IDR, par de campos e IDR");
    assert_eq!(
        por_grupos.iter().map(Vec::len).collect::<Vec<_>>(),
        [0, 2, 1]
    );
    assert!(errores.iter().all(Option::is_none), "{errores:?}");
    for (superior, inferior) in [(true, false), (false, true), (true, true)] {
        let f = flujo_de_campos(superior, inferior);
        let caso = format!("superior partido {superior}, inferior partido {inferior}");
        assert_eq!(imagenes(&f), Ok(por_flujo.clone()), "{caso}");
        // Cada partición es una unidad más: solo se comparan las imágenes, y ningún error.
        let (grupos, errores) = grupos_con_vaciar_antes_del_idr(&f);
        assert_eq!(grupos, por_grupos, "{caso}");
        assert!(errores.iter().all(Option::is_none), "{caso}: {errores:?}");
    }
}

#[test]
fn el_error_pendiente_de_vaciar_sobrevive_al_bucle_de_vaciar() {
    // `vaciar` saca la imagen P y deja pendiente el error de una A de la misma imagen con un
    // slice_type inválido; el bucle documentado la vuelve a llamar, y el error no se pierde.
    let (a, b, c) = particiones_p(false, false);
    let mut w = BitWriter::new();
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(SLICE_TYPE_INVALIDO);
    w.write_ue(PPS_CAVLC);
    w.write_bits(FRAME_NUM_SEGUNDA, 4); // frame_num de la P
    let mala = cerrar(w);
    let mut f = inicio(false);
    for (tipo, rbsp) in [(NAL_A, &a), (NAL_B, &b), (NAL_C, &c), (NAL_A, &mala)] {
        anadir_nal(&mut f, tipo, rbsp);
    }
    let mut d = Decoder::new();
    for au in split_access_units(&f) {
        assert_eq!(d.decode(au).err(), None);
        while d.otra_salida().is_some() {}
    }
    let mut salen = Vec::new();
    while let Some(i) = d.vaciar() {
        let i = i.into_bits8().expect("8 bits");
        salen.push([i.y, i.u, i.v].concat());
    }
    assert_eq!(salen, referencia(false)[1..]);
    assert_eq!(
        d.terminar_flujo(),
        Err(DecodeError::Unsupported("invalid slice_type"))
    );
    assert_eq!(d.terminar_flujo(), Ok(()));
}

// ---- nC de los inter con CIP y planos de color separados ----

/// Macrobloques de la imagen de 2×2, como índice.
const MBS_INDICE: usize = 4;
/// `profile_idc` 244, High 4:4:4 Predictive (cláusula A.2.11): el que admite planos separados.
const PERFIL_HIGH_444: u32 = 244;
/// `chroma_format_idc` 3: 4:4:4 (tabla 6-1).
const CROMA_444: u32 = 3;
/// `colour_plane_id` de Y, Cb y Cr (cláusula 7.4.3).
const PLANOS_DE_COLOR: [u32; 3] = [0, 1, 2];
/// Muestras distintas por plano para comprobar el emparejamiento por `colour_plane_id`.
const MUESTRAS_PLANOS: [u8; 3] = [MUESTRA_PCM, MUESTRA_PCM + 10, MUESTRA_PCM + 20];

#[test]
fn con_cip_los_inter_partidos_cuentan_sus_vecinos_inter_para_nc() {
    // Imagen P de 2×2 macrobloques P_L0_16x16, todos con residuo: el 1, el 2 y el 3 tienen
    // vecinos inter con coeficientes. La exclusión de los vecinos inter con CIP y partición
    // (cláusula 9.2.1, paso 5) solo vale si el macrobloque actual es intra: el nC
    // de estos inter cuenta sus vecinos, como sin partir. Si no, la C se leería con otra tabla
    // de coeff_token y la imagen cambiaría.
    let mut sin = BitWriter::new();
    cabecera_p(&mut sin, 0, false);
    let mut img = Imagen::new(false);
    for addr in 0..MBS_INDICE {
        cabecera_mb_inter(&mut sin);
        img.residuo_inter_de(&mut sin, addr);
    }
    let sin = cerrar(sin);
    let mut a = BitWriter::new();
    cabecera_p(&mut a, 0, false);
    a.write_ue(0); // slice_id
    let mut c = cabecera_bc(0, 0);
    let mut img = Imagen::new(false);
    for addr in 0..MBS_INDICE {
        cabecera_mb_inter(&mut a);
        img.residuo_inter_de(&mut c, addr);
    }
    let (a, c) = (cerrar(a), cerrar(c));
    let mut f = inicio(true);
    anadir_nal(&mut f, NAL_CORTE, &sin);
    let referencia = imagenes(&f).expect("cuatro inter sin partir");
    assert_eq!(referencia.len(), 2);
    assert_eq!(
        partido(true, &[(NAL_A, &a[..]), (NAL_C, &c[..])]),
        Ok(referencia)
    );
}

/// SPS 4:4:4 de 2×2 macrobloques con `separate_colour_plane_flag` (cláusula 7.3.2.1.1).
fn sps_planos_separados() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(PERFIL_HIGH_444, 8);
    w.write_bits(0, 8); // constraint_set0..5_flag y reserved_zero_2bits
    w.write_bits(NIVEL_30, 8);
    w.write_ue(0); // seq_parameter_set_id
    w.write_ue(CROMA_444);
    w.write_bit(true); // separate_colour_plane_flag
    w.write_ue(0); // bit_depth_luma_minus8
    w.write_ue(0); // bit_depth_chroma_minus8
    w.write_bit(false); // qpprime_y_zero_transform_bypass_flag
    w.write_bit(false); // seq_scaling_matrix_present_flag
    w.write_ue(0); // log2_max_frame_num_minus4
    w.write_ue(POC_TIPO_2);
    w.write_ue(1); // max_num_ref_frames
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(1); // pic_width_in_mbs_minus1
    w.write_ue(1); // pic_height_in_map_units_minus1
    w.write_bit(true); // frame_mbs_only_flag
    w.write_bit(true); // direct_8x8_inference_flag
    w.write_bit(false); // frame_cropping_flag
    w.write_bit(false); // vui_parameters_present_flag
    cerrar(w)
}

#[test]
fn la_particion_con_planos_de_color_separados_se_decodifica() {
    // Partición de datos CAVLC con planos de color separados (cláusulas 7.3.2.9.2 y 7.3.2.9.3):
    // cada plano lleva su `colour_plane_id` en las particiones A y B. Las B se emiten en orden
    // inverso (Cr, Cb, Y) y con muestras distintas por plano para que ignorar `colour_plane_id`
    // mezcle los planos y falle la aserción.
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_planos_separados());
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    for plano in PLANOS_DE_COLOR {
        let mut a = BitWriter::new();
        a.write_ue(0); // first_mb_in_slice
        a.write_ue(CORTE_I);
        a.write_ue(PPS_CAVLC);
        a.write_bits(plano, 2); // colour_plane_id
        a.write_bits(0, 4); // frame_num
        a.write_ue(0); // redundant_pic_cnt
        a.write_bit(false); // adaptive_ref_pic_marking_mode_flag
        a.write_se(0); // slice_qp_delta
        a.write_ue(SIN_FILTRO);
        a.write_ue(0); // slice_id
        for _ in 0..MBS {
            a.write_ue(MB_I_PCM);
        }
        anadir_nal(&mut f, NAL_A, &cerrar(a));
    }
    for &plano in PLANOS_DE_COLOR.iter().rev() {
        let mut b = BitWriter::new();
        b.write_ue(0); // slice_id
        b.write_bits(plano, 2); // colour_plane_id (cláusula 7.3.2.9.2)
        b.write_ue(0); // redundant_pic_cnt
        let muestra = MUESTRAS_PLANOS[plano as usize];
        for _ in 0..MBS {
            b.align_zero();
            b.write_aligned_bytes(&[muestra; MUESTRAS_LUMA]);
        }
        anadir_nal(&mut f, NAL_B, &cerrar(b));
    }
    let mut esperado = Vec::with_capacity(3 * MBS_INDICE * MUESTRAS_LUMA);
    for muestra in MUESTRAS_PLANOS {
        esperado.extend(core::iter::repeat_n(muestra, MBS_INDICE * MUESTRAS_LUMA));
    }
    let esperado = vec![esperado];
    assert_eq!(imagenes(&f), Ok(esperado.clone()));
    assert_eq!(imagenes_por_unidades(&f), Ok(esperado));
}

#[test]
fn la_particion_con_planos_separados_sin_b_de_un_plano_da_truncado() {
    // Si falta la partición B del plano 1, la A de Cb no puede reclamar la B del plano 0 ni la del
    // plano 2: debe fallar con `Truncated`.
    let mut f = Vec::new();
    anadir_nal(&mut f, NAL_SPS, &sps_planos_separados());
    anadir_nal(&mut f, NAL_PPS, &pps(false, false));
    for plano in PLANOS_DE_COLOR {
        let mut a = BitWriter::new();
        a.write_ue(0);
        a.write_ue(CORTE_I);
        a.write_ue(PPS_CAVLC);
        a.write_bits(plano, 2);
        a.write_bits(0, 4);
        a.write_ue(0);
        a.write_bit(false);
        a.write_se(0);
        a.write_ue(SIN_FILTRO);
        a.write_ue(0);
        for _ in 0..MBS {
            a.write_ue(MB_I_PCM);
        }
        anadir_nal(&mut f, NAL_A, &cerrar(a));
        if plano != 1 {
            let mut b = BitWriter::new();
            b.write_ue(0);
            b.write_bits(plano, 2);
            b.write_ue(0);
            let muestra = MUESTRAS_PLANOS[plano as usize];
            for _ in 0..MBS {
                b.align_zero();
                b.write_aligned_bytes(&[muestra; MUESTRAS_LUMA]);
            }
            anadir_nal(&mut f, NAL_B, &cerrar(b));
        }
    }
    assert_eq!(imagenes(&f), Err(DecodeError::Truncated));
}

// ---- Un corte sin partir tras un corte partido con CIP ----

/// `coded_block_pattern` con los cuatro 8×8 de luma y sin croma.
const CBP_SOLO_LUMA: u32 = 15;
/// Primer macrobloque de la fila de abajo de la imagen de 2×2.
const PRIMERO_FILA_ABAJO: u32 = 2;

/// Corte P sin partir con la fila de abajo (macrobloques 2 y 3), los dos `P_L0_16x16` con
/// residuo de luma. Los macrobloques 0 y 1 son de otro corte y no cuentan para el `nC` (cláusula 9.2.1).
/// El `nC` de la columna 0 del 3 toma el `TotalCoeff` del 2, que es inter: el 3 también lo es,
/// así que cuenta aunque haya CIP.
fn corte_fila_de_abajo() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(PRIMERO_FILA_ABAJO); // first_mb_in_slice
    w.write_ue(CORTE_P);
    w.write_ue(PPS_CAVLC);
    w.write_bits(FRAME_NUM_SEGUNDA, 4); // frame_num
    w.write_ue(0); // redundant_pic_cnt
    w.write_bit(false); // num_ref_idx_active_override_flag
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag
    w.write_se(0); // slice_qp_delta
    w.write_ue(SIN_FILTRO);
    let mut totales = [[[0usize; 4]; 4]; 2];
    for mb in 0..2 {
        w.write_ue(0); // mb_skip_run
        w.write_ue(MB_P_16X16);
        w.write_se(0); // mvd_l0 x
        w.write_se(0); // mvd_l0 y
        write_cbp_inter(&mut w, CBP_SOLO_LUMA);
        w.write_se(0); // mb_qp_delta
        for &(x, y) in &BLOQUE_XY {
            let a = if x > 0 {
                Some(totales[mb][y][x - 1])
            } else {
                (mb == 1).then(|| totales[0][y][3])
            };
            let b = (y > 0).then(|| totales[mb][y - 1][x]);
            totales[mb][y][x] = encode_residual_block(&mut w, &NIVELES_INTER, 16, nc(a, b));
        }
    }
    cerrar(w)
}

/// La fila de arriba (macrobloques 0 y 1, los dos `I_16x16`) en un corte, partido en A y B o
/// sin partir. Sus vecinos son intra: el `nC` es el mismo con o sin la regla de CIP.
fn corte_fila_de_arriba(partido: bool) -> Vec<(u8, Vec<u8>)> {
    let mut img = Imagen::new(false);
    if partido {
        let mut a = BitWriter::new();
        cabecera_p(&mut a, 0, false);
        a.write_ue(0); // slice_id
        let mut b = cabecera_bc(0, 0);
        for addr in 0..2 {
            cabecera_mb_intra(&mut a);
            img.residuo_intra(&mut b, addr);
        }
        vec![(NAL_A, cerrar(a)), (NAL_B, cerrar(b))]
    } else {
        let mut w = BitWriter::new();
        cabecera_p(&mut w, 0, false);
        for addr in 0..2 {
            cabecera_mb_intra(&mut w);
            img.residuo_intra(&mut w, addr);
        }
        vec![(NAL_CORTE, cerrar(w))]
    }
}

#[test]
fn tras_un_corte_partido_con_cip_un_corte_sin_partir_cuenta_sus_vecinos_inter() {
    // Imagen P con CIP: la fila de arriba (intra) en un corte partido y la de abajo (inter) en un
    // corte sin partir. La exclusión de los vecinos inter de la cláusula 9.2.1 (paso 5 de la norma,
    // UIT-T H.264) solo vale dentro de una partición; el corte sin partir que sigue la lee sin
    // ella. La referencia es la misma imagen con la fila de arriba sin partir.
    let flujo = |partido: bool| {
        let mut f = inicio(true);
        for (tipo, rbsp) in corte_fila_de_arriba(partido) {
            anadir_nal(&mut f, tipo, &rbsp);
        }
        anadir_nal(&mut f, NAL_CORTE, &corte_fila_de_abajo());
        f
    };
    let referencia = imagenes(&flujo(false)).expect("sin partir");
    assert_eq!(referencia.len(), 2);
    let partido = flujo(true);
    assert_eq!(imagenes(&partido), Ok(referencia.clone()));
    assert_eq!(imagenes_por_unidades(&partido), Ok(referencia));
}
