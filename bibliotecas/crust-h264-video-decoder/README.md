crust-h264-video-decoder

Decodificador de vídeo H.264, también llamado AVC (norma UIT-T H.264), escrito en Rust sin código unsafe propio. Recibe un flujo en el formato Annex B, el habitual de los archivos .264 y .h264, y devuelve cada imagen decodificada con sus tres planos de muestras. Decodifica los 244 flujos de la batería oficial de conformidad de la UIT-T (H.264.1) con una salida idéntica, muestra a muestra, a la de referencia.

Qué hace

El repositorio contiene dos crates que forman un mismo workspace y comparten versión. El crate crust-h264-common, en la carpeta del mismo nombre, reúne las primitivas de bajo nivel: la lectura de bits y de los códigos Exp-Golomb, la separación de un flujo Annex B en unidades NAL, las transformadas inversas, la predicción intra, la compensación de movimiento con interpolación de cuarto de muestra, la predicción ponderada y el filtro de desbloqueo. Todo ello trabaja con muestras de 8 bits o de 16 bits mediante un mismo código genérico.

El crate crust-h264-video-decoder, en la raíz, es el decodificador propiamente dicho. Su pieza central es el tipo Decoder, que guarda entre llamadas los conjuntos de parámetros (SPS y PPS), el búfer de imágenes decodificadas y el estado del orden de presentación. Alrededor de él hay módulos para cada parte de la norma: la cabecera del corte y la separación del flujo en unidades de acceso, los dos codificadores de entropía (CAVLC y CABAC), la decodificación de cada tipo de macrobloque, las listas de referencias y su marcado, el orden de presentación de cada imagen (POC), los grupos de cortes, la partición de datos, el vídeo entrelazado por campos y por pares de macrobloques, los cortes SP y SI y el recorte final de la imagen. El módulo reordenacion ofrece además un búfer de presentación, OrdenPresentacionH264, para quien decodifica unidad a unidad y necesita las imágenes en el orden en que se ven.

Las pruebas no necesitan red ni ningún archivo fuera del repositorio. Las de cada módulo trabajan con flujos sintéticos construidos bit a bit, con la salida esperada calculada a mano desde la norma. Las de la carpeta tests decodifican flujos pequeños guardados en tests/datos y comparan cada muestra con una salida de referencia de otro decodificador, o construyen en memoria flujos con la estructura que quieren fijar. Una prueba de robustez somete al decodificador a más de cien mil mutaciones deterministas de esos flujos y exige que nunca entre en pánico.

Cómo se usa

Un programa la declara como dependencia por ruta, con una copia íntegra de una versión etiquetada en la carpeta bibliotecas/crust-h264-video-decoder del propio programa. La línea del Cargo.toml del programa es crust-h264-video-decoder = { path = "bibliotecas/crust-h264-video-decoder" }, a la que se añade features = ["asm"] si se quieren los núcleos SIMD.

El recorrido mínimo es crear un Decoder con Decoder::new y pasarle el flujo entero a decode_stream, que devuelve todas las imágenes en orden de presentación o el primer error. Quien recibe el flujo poco a poco lo separa en unidades de acceso con split_access_units, comprueba con au_is_idr si cada una empieza una secuencia nueva y, en ese caso, llama antes a vaciar hasta que no devuelva nada. Después pasa cada unidad a decode, recoge la imagen que devuelve y llama a otra_salida hasta agotar las que quedan. Cada imagen entra en un OrdenPresentacionH264 junto con el POC que da last_poc y la marca de last_has_mmco5, y sale de él en orden de presentación. Al acabar el flujo se llama a terminar_flujo, se vacía de nuevo el decodificador y se vacía el orden de presentación.

El ejemplo integracion_de_referencia de la carpeta examples es la integración de referencia: muestra en código la forma única de conectar la biblioteca, y los programas que la usan copian de él su módulo decodificacion_h264. Cargo lo compila y cargo test ejecuta sus pruebas, así que no puede quedarse atrás respecto de la biblioteca. Con cargo run --example integracion_de_referencia seguido de la ruta de un flujo, escribe una línea por imagen con su tamaño, su formato de croma y su profundidad.

Qué decodifica

Decodifica los perfiles Baseline, Extended, Main y High, con sus variantes High 10, High 4:2:2 y High 4:4:4 Predictive y los perfiles solo intra, tanto con CAVLC como con CABAC. Admite cortes I, P y B, cortes SP y SI, predicción ponderada implícita y explícita, la transformada 8x8, las matrices de escalado, los grupos de cortes (FMO), los cortes de una imagen en cualquier orden (ASO), la partición de datos en CAVLC y los macrobloques sin pérdidas.

Las muestras pueden tener de 8 a 14 bits, con profundidades distintas en luma y en croma si el flujo lo pide, y el color puede ser monocromo (4:0:0), 4:2:0, 4:2:2 o 4:4:4, este último también con los tres planos de color separados. El vídeo puede ser progresivo o entrelazado, tanto el codificado por imágenes de campo o de cuadro elegidas imagen a imagen (PAFF) como el de cuadros con pares de macrobloques de campo y de cuadro mezclados (MBAFF). Los dos campos de un par salen entrelazados en un cuadro, y un campo sin pareja sale con las líneas del otro campo en gris.

Cada imagen sale como un DecodedFrame, que dice su formato de croma y su profundidad de bits. Es DecodedFrame::Bits8 cuando luma y croma son de 8 bits, con las muestras en bytes, y DecodedFrame::Bits16 en otro caso, con cada muestra en un u16. En monocromo no lleva planos de croma. En los flujos 4:4:4 codificados en GBR, el plano y lleva G, el u lleva B y el v lleva R, como dice la norma.

Origen y correcciones

La biblioteca deriva de los crates rusty_h264-decoder y rusty_h264-common 0.16.0 de Mata Network, publicados en crates.io con licencia BSD-2-Clause, y conserva esa licencia y su aviso de copyright. Nació dentro de un programa de decodificación y se separó de él en esta versión.

Sobre el original se corrigieron primero ocho defectos de conformidad, cada uno medido con los flujos de la UIT-T: las reconstrucciones diferidas que quedaban sin completar cuando el filtro de desbloqueo estaba desactivado, el QP de los macrobloques I_PCM en el filtro, el marcado de referencias repetido en cada corte de una imagen, el orden de presentación de tipo 1, el recorte izquierdo y superior, el intercambio de las dos primeras entradas de la lista 1, la esquina de la predicción intra 8x8 y la identidad de las referencias tras una MMCO 5 y en el filtro de bordes. Las líneas cambiadas llevan en el código la marca PARCHE DE CONFORMIDAD, o PARCHE DE ROBUSTEZ si corrigen un caso que solo da un flujo hostil.

Después se retiró el código que nunca se ejecutaba al decodificar, como el modo multihilo, el diagnóstico del autor y los interruptores fijos con sus ramas muertas, y se quitaron los datos inventados: donde el original leía un valor por defecto al salirse de una tabla, ahora el flujo se rechaza con el error Inconsistent. También se corrigieron dos defectos que afectan a flujos válidos y que ningún flujo de la UIT-T pone a prueba: el filtro de bordes con los parámetros de otro corte, y la reconstrucción del último macrobloque de un corte con las listas de referencias del corte siguiente. Las pruebas filtro_por_corte y mslice_reorden los fijan con vídeos que reproducen el caso, comparados con FFmpeg y OpenH264. A partir de ahí se añadió todo lo que el original rechazaba, hasta cubrir la batería entera.

Seguridad

El código de los dos crates no contiene unsafe, y el compilador lo hace cumplir con forbid(unsafe_code). Por defecto ninguno de los dos tiene dependencias externas. La feature opcional asm, que no está activada por defecto, añade rusty_h264-accel, cuyos núcleos SIMD usan intrínsecos unsafe; con ella la salida es la misma que sin ella.

El decodificador está pensado para recibir flujos de cualquier procedencia. Todo campo que se lee del flujo se valida contra los límites de la norma antes de usarse: dimensiones, profundidades, número de referencias, desplazamientos del filtro, niveles de los coeficientes y tamaños de las tablas. Lo que se sale de ellos devuelve un DecodeError y nunca entra en pánico ni produce una imagen inventada. Las sumas que un flujo hostil podría desbordar se hacen con un tipo más ancho o con saturación. Una prueba de robustez con mutaciones deterministas y un arnés de fuzzing sobre la API pública lo vigilan. Ningún archivo se lee ni se escribe: el decodificador solo trabaja sobre los bytes que recibe.

Cómo se compila y se prueba

Se ha probado con Rust 1.99.0 en Linux y en Windows, los dos sobre x86-64, sin la feature asm y con ella. Las órdenes, desde la raíz del repositorio, son estas:

cargo build --workspace
cargo test --workspace --no-fail-fast
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
cargo doc --workspace --no-deps
cargo audit

Para probar también los núcleos SIMD se añade --features asm a la compilación y a las pruebas. Las pruebas no necesitan red, ni flujos descargados, ni ningún archivo fuera del repositorio.

Licencia

BSD-2-Clause, la misma del código del que deriva. Copyright (c) 2026, Mata Network. El texto íntegro está en el archivo LICENSE.

Historial de cambios

Versión 0.3.0, del 10 de diciembre de 2026. Añade la decodificación en paralelo sin código unsafe dentro de Decoder::decode_stream, con un planificador puro separado del ejecutor que reparte GOPs independientes entre hilos y descarga de forma asíncrona los fotogramas no-referencia dentro de cada GOP, conservando el modo de un hilo como referencia mediante Decoder::monohilo y Decoder::con_hilos. La salida sigue siendo idéntica muestra a muestra en los 244 flujos de la batería de la UIT-T y en las 2533 entradas de la red de regresión, con y sin asm. Optimiza la ruta escalar de compensación de movimiento y filtro de desbloqueo de croma en 4:2:0 especializando la geometría como constante y calculando umbrales de forma perezosa. Añade el soporte de partición de datos en CAVLC con planos de color separados (cláusulas 7.3.2.9.2 y 7.3.2.9.3) y amplía los cortes SP y SI a monocromo (4:0:0) y a profundidades mayores de 8 bits. Limpia todos los avisos de cargo doc, añade sacar_pendientes a la casilla N5 de la norma de integración y excluye .gitignore de la prueba de datos privados. Totalmente compatible con la API de la 0.2.0.

Versión 0.2.0, del 7 de diciembre de 2026. Primera versión como biblioteca independiente, con un workspace de dos crates y una versión común. Rompe la compatibilidad con la 0.1.2: decode y decode_stream devuelven DecodedFrame en lugar de un fotograma de 8 bits; terminar_flujo recibe la referencia mutable al decodificador; aparecen otra_salida y vaciar, que hay que llamar como describe la sección Cómo se usa; y varias funciones de crust-h264-common son genéricas en el tipo de muestra y reciben la profundidad, los desplazamientos de QP de Cb y Cr y la altura de la croma de un macrobloque. Añade el vídeo de 9 a 14 bits, el monocromo, el 4:2:2 y el 4:4:4, los macrobloques sin pérdidas, los grupos de cortes y los cortes en cualquier orden, la predicción ponderada explícita en cortes B, el vídeo entrelazado PAFF y MBAFF, los cortes SP y SI y la partición de datos. Corrige el desplazamiento de QP de Cr, los cortes de distinto tipo en una imagen y su filtro de desbloqueo, el orden de presentación de tipo 0 tras una MMCO 5 y el de tipos 1 y 2 con huecos de frame_num, un desbordamiento en la comparación de vectores del filtro, la saturación de esos vectores, un filtro de bordes de intensidad mixta que con asm dejaba segmentos sin filtrar, y los índices de referencia CABAC fuera de la lista. Retira las dependencias externas por defecto y la feature global-alloc. Con esta versión los 244 flujos de la batería de la UIT-T salen idénticos a su referencia.

Versión 0.1.2, del 2 de noviembre de 2026. Primera versión con nombre propio de los dos crates, derivados de rusty_h264 0.16.0. Rompe la compatibilidad con quien usaba los crates originales, porque cambia el nombre de la biblioteca. Las features asm y global-alloc dejan de estar activadas por defecto, y las pruebas de integración compilan desde una copia limpia porque sus salidas de referencia pasan a versionarse.

Versión 0.1.1, del 30 de octubre de 2026. Exporta el módulo de reordenación con OrdenPresentacionH264, ReordenacionH264, capacidad_dpb y MAX_IMAGENES_DPB, y corrige la codificación de caracteres de comentarios y descripciones.

Versión 0.1.0, del 22 de octubre de 2026. Primera versión, con los ocho arreglos de conformidad sobre el original, la retirada del código que no se ejecutaba al decodificar, el filtro de bordes por corte y los errores en lugar de datos inventados.
