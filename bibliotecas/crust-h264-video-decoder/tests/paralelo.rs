//! Equivalencia bit a bit entre la decodificación monohilo y la paralela (`Decoder::con_hilos`).

use crust_h264_video_decoder::Decoder;

const FLUJO_CABAC: &[u8] = include_bytes!("datos/cabac_data/cabac_ipcm_ip.264");
const FLUJO_MSLICE: &[u8] = include_bytes!("datos/cabac_data/cabac_mslice_idc2.264");

#[test]
fn paralelo_y_monohilo_son_bit_identicos_en_flujos_con_varios_gops() {
    // Concatenar tres copias del mismo flujo produce 3 GOPs independientes (3 IDRs).
    let mut multi_gop = Vec::with_capacity(FLUJO_CABAC.len() * 3);
    for _ in 0..3 {
        multi_gop.extend_from_slice(FLUJO_CABAC);
    }
    let ref_frames = Decoder::monohilo()
        .decode_stream(&multi_gop)
        .expect("monohilo");
    let par_frames = Decoder::new()
        .con_hilos(4)
        .decode_stream(&multi_gop)
        .expect("paralelo");
    assert_eq!(ref_frames, par_frames);
    assert!(!ref_frames.is_empty());

    let ref_ms = Decoder::monohilo()
        .decode_stream(FLUJO_MSLICE)
        .expect("monohilo mslice");
    let par_ms = Decoder::new()
        .con_hilos(4)
        .decode_stream(FLUJO_MSLICE)
        .expect("paralelo mslice");
    assert_eq!(ref_ms, par_ms);
}

#[test]
fn flujo_truncado_en_paralelo_termina_sin_interbloqueo() {
    // Un flujo truncado que falla en el hilo principal mientras los trabajadores esperan en la
    // cola debe cerrar la cola y devolver el mismo error que el modo monohilo sin bloquearse.
    let truncado = &FLUJO_CABAC[..FLUJO_CABAC.len() - 5];
    let ref_err = Decoder::monohilo().decode_stream(truncado);
    let par_err = Decoder::new().con_hilos(4).decode_stream(truncado);
    assert!(ref_err.is_err());
    assert_eq!(ref_err, par_err);
}
