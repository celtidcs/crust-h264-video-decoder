use super::*;

use MitadPar::{Inferior, Superior};
use ModoPar::{Campo, Cuadro};
use SaltoMb::{Codificado, Saltado};

#[test]
fn cabac_solo_lee_fin_de_corte_tras_el_inferior() {
    assert!(!lee_fin_de_corte_cabac(Superior));
    assert!(lee_fin_de_corte_cabac(Inferior));
}

#[test]
fn cavlc_conserva_la_bandera_del_inferior_tras_una_racha() {
    assert!(lee_modo_cavlc(Superior, 0));
    assert!(!lee_modo_cavlc(Inferior, 0));
    assert!(lee_modo_cavlc(Inferior, 1));
    assert!(lee_modo_cavlc(Inferior, 5));
}

#[test]
fn la_primera_direccion_convierte_y_limita_el_indice_de_par() {
    assert_eq!(primera_direccion(3, 8), Ok(6));
    assert_eq!(primera_direccion(4, 8), Err(MbError::Truncated));
    assert_eq!(primera_direccion(usize::MAX, 8), Err(MbError::Truncated));
}

#[test]
fn la_bandera_se_lee_en_el_primer_mb_codificado_del_par() {
    assert_eq!(lectura_tras_superior(Codificado), LecturaPar::ModoSuperior);
    assert_eq!(
        lectura_tras_superior(Saltado),
        LecturaPar::AnticiparInferior
    );
    assert_eq!(lado_de_bandera(Codificado, Saltado), Some(Superior));
    assert_eq!(lado_de_bandera(Codificado, Codificado), Some(Superior));
    assert_eq!(lado_de_bandera(Saltado, Codificado), Some(Inferior));
    assert_eq!(lado_de_bandera(Saltado, Saltado), None);
}

#[test]
fn superior_saltado_reutiliza_el_indicador_y_el_modo_del_inferior() {
    let par = InferiorAnticipado::Codificado(Campo).resolver(Cuadro);
    assert_eq!(par.modo(), Campo);
    assert_eq!(par.tomar_salto_inferior(), Codificado);

    for inferido in [Cuadro, Campo] {
        let par = InferiorAnticipado::Saltado.resolver(inferido);
        assert_eq!(par.modo(), inferido);
        assert_eq!(par.tomar_salto_inferior(), Saltado);
    }
}

#[test]
fn qp_previo_del_inferior_procede_del_superior_del_mismo_corte() {
    assert_eq!(qp_previo(Superior, 26, None), Ok(26));
    assert_eq!(qp_previo(Superior, 26, Some(31)), Ok(31));
    assert_eq!(qp_previo(Inferior, 26, Some(31)), Ok(31));
    assert_eq!(qp_previo(Inferior, 26, Some(27)), Ok(27));
    assert!(qp_previo(Inferior, 26, None).is_err());
}
