//! Barrera de caja blanca del monocromo: en monocromo, los planos de croma internos de todas las
//! referencias (IDR, P con ponderación explícita y B con implícita o sin ponderar) siguen enteros al
//! valor neutro 128, también en el relleno de bordes. La salida no lleva croma, así que solo aquí
//! se ve que ninguna ruta de croma (intra, inter, ponderada, directa o desbloqueo) rompe el
//! invariante del que depende el diseño (`FrameDecoder::set_chroma_array_type`).

#[path = "../tests/comun/cabac.rs"]
mod cabac;
#[path = "../tests/monocromo/flujos.rs"]
mod flujos;

use crate::constantes::MUESTRA_NEUTRA_8BIT;
use crate::Decoder;

/// Referencias que deja cada flujo: IDR, P y B.
const REFERENCIAS: usize = 3;

fn exigir_croma_interna_neutra(flujo: &[u8]) {
    let mut d = Decoder::new();
    let imagenes = d.decode_stream(flujo).expect("decodificar");
    assert_eq!(imagenes.len(), REFERENCIAS);
    assert_eq!(d.almacenes.len(), REFERENCIAS);
    for (n, r) in d.referencias().enumerate() {
        for (plano, nombre) in [
            (r.plano_croma::<u8>(0), "Cb"),
            (r.plano_croma::<u8>(1), "Cr"),
        ] {
            assert!(
                !plano.is_empty(),
                "referencia {n}: plano {nombre} interno vacío"
            );
            assert!(
                plano.iter().all(|&m| m == MUESTRA_NEUTRA_8BIT),
                "referencia {n} (POC {}): plano {nombre} interno con muestras distintas de 128",
                r.poc
            );
        }
    }
}

#[test]
fn cavlc_con_ponderacion_explicita_e_implicita_deja_la_croma_interna_neutra() {
    exigir_croma_interna_neutra(&flujos::flujo_cavlc(0));
}

#[test]
fn cabac_deja_la_croma_interna_neutra() {
    exigir_croma_interna_neutra(&flujos::flujo_cabac());
}
