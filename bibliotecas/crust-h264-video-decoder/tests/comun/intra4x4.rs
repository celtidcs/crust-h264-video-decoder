//! Predicciones `Intra_4x4` de la norma (UIT-T H.264 08/2024, cláusula 8.3.1.2), escritas a mano para
//! calcular la salida esperada de los flujos sintéticos de prueba.
//!
//! Lo comparten varias pruebas.

/// Predicción `Intra_4x4_Diagonal_Down_Left` de un bloque con la fila de encima `p[0..8, -1]`
/// (8-52 y 8-53), como `[y][x]`.
pub fn diagonal_abajo_izquierda(p: [u8; 8]) -> [[u8; 4]; 4] {
    let p = p.map(u32::from);
    let mut b = [[0u8; 4]; 4];
    for (y, fila) in b.iter_mut().enumerate() {
        for (x, m) in fila.iter_mut().enumerate() {
            let v = if x == 3 && y == 3 {
                (p[6] + 3 * p[7] + 2) >> 2
            } else {
                (p[x + y] + 2 * p[x + y + 1] + p[x + y + 2] + 2) >> 2
            };
            *m = u8::try_from(v).expect("8 bits");
        }
    }
    b
}

/// Fila `p[0..8, -1]` de un bloque cuya fila de encima es `arriba` y cuyas muestras de arriba a
/// la derecha no están disponibles: se sustituyen por `p[3, -1]`.
pub fn sin_arriba_derecha(arriba: [u8; 4]) -> [u8; 8] {
    let mut p = [arriba[3]; 8];
    p[..4].copy_from_slice(&arriba);
    p
}
