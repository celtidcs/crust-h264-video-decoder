Crust H264 Video Decoder

Crust H264 Video Decoder es un decodificador de vídeo H.264, también llamado AVC (norma UIT-T H.264, equivalente a ISO/IEC 14496-10), escrito en Rust y sin código unsafe propio. Recibe un flujo H.264 en el formato Annex B, el de los archivos .264 y .h264, y entrega cada imagen decodificada con sus planos de luma y croma. Decodifica los 244 flujos de la batería oficial de conformidad de la UIT-T con una salida idéntica, muestra a muestra, a la de referencia.

Sobre el autor

Soy un usuario novel en el mundo de la programación y de la inteligencia artificial. He ayudado a crear este programa y espero que a alguien le pueda servir para algo, sin más.

Lo que no funciona no lo escondo: está escrito en el documento de defectos conocidos, dentro de la carpeta documentacion. Si encuentras algo que no esté ahí, cuéntamelo.

Para hacer este programa monté un sistema de colaboración y de consenso entre varios asistentes de programación con inteligencia artificial. Yo puse la idea y dirigí el proyecto, y ellos diseñaban, repartían y verificaban el trabajo. Ningún código lo revisó el mismo asistente que lo había escrito, y todo lo terminado tenía que aprobarse por unanimidad; hasta que no había consenso, una tarea no se daba por concluida. Cuando por algún motivo no se llegaba a un acuerdo, la decisión final era mía, así que los fallos que pueda haber serán más míos que de ellos.

Saludos a todo el mundo.

Qué es y para qué sirve

Los decodificadores de vídeo escritos en C y C++ han sido durante años una de las vías más habituales de fallos de seguridad: desbordamientos de búfer, punteros nulos, memoria usada después de liberarla. Un vídeo preparado con malas intenciones basta para aprovecharlos. Este proyecto ofrece una alternativa en la que esos fallos son imposibles por construcción, porque el compilador de Rust prohíbe el código unsafe en todo el decodificador, y en la que cualquier flujo, por dañado u hostil que sea, termina en una imagen correcta o en un error, nunca en un cierre inesperado ni en una imagen inventada.

El proyecto tiene dos partes. La primera es la biblioteca crust-h264-video-decoder, que es el decodificador en sí y la pieza que otros programas pueden usar. Vive en la carpeta bibliotecas/crust-h264-video-decoder como copia de su propio repositorio, y contiene a su vez el crate de primitivas crust-h264-common. La segunda es el banco de evaluación banco_h264, un programa de consola que sirve para decodificar vídeos, comparar el resultado con el de otros decodificadores y medir la velocidad. Alrededor de ellas hay guiones en Python para la batería de conformidad de la UIT-T, para una red de regresión con más de dos mil quinientos flujos y para la velocidad, y un arnés de fuzzing.

Qué decodifica

Decodifica los perfiles Baseline, Extended, Main y High, con sus variantes High 10, High 4:2:2 y High 4:4:4 Predictive y los perfiles solo intra, tanto con la codificación de entropía CAVLC como con CABAC. Admite cortes I, P y B, cortes SP y SI, predicción ponderada implícita y explícita, la transformada 8x8, las matrices de escalado, los grupos de cortes, los cortes de una imagen que llegan en cualquier orden, la partición de datos y los macrobloques sin pérdidas. Las muestras pueden tener de 8 a 14 bits y el color puede ser monocromo, 4:2:0, 4:2:2 o 4:4:4. El vídeo puede ser progresivo o entrelazado, tanto el que codifica cada imagen como un cuadro o como un campo (PAFF) como el que mezcla en un mismo cuadro pares de macrobloques de campo y de cuadro (MBAFF). El documento de funcionalidades lo explica con detalle.

Velocidad y tiempo real

Las cifras que siguen se midieron en una sola máquina: un Intel Core i5-7400 a 3,0 GHz, de 2017, virtualizado con cuatro núcleos, con Linux y Rust 1.99.0. El decodificador trabaja en un solo hilo, así que solo usa uno de esos núcleos. Cada cifra es la mediana de diez decodificaciones de vídeos de 120 fotogramas a 30 imágenes por segundo, con perfil High o Main, CABAC o CAVLC e imágenes B, y con una tasa de bits alta. Son medidas de esa máquina y no dicen nada de otros procesadores, que pueden dar cifras bastante distintas.

En 720p (1280 por 690) decodifica entre 55 y 67 imágenes por segundo sin la feature asm y entre 74 y 99 con ella. Eso es tiempo real holgado para un vídeo de 30 imágenes por segundo, y también para uno de 60 si se activa asm.

En 1080p (1920 por 1036 y 1920 por 1080, unos 31 Mbit/s) decodifica unas 21 imágenes por segundo sin asm y entre 27,5 y 28,5 con asm. No llega a las 30 del tiempo real en esa máquina; le falta entre un 5 y un 9 por ciento. OpenH264 compilado con su ensamblador tampoco llega en la misma máquina: da entre 26,6 y 28 imágenes por segundo.

En 4K (3840 por 2070), con un flujo de unos 197 Mbit/s, muy por encima de lo habitual en una emisión, decodifica 4,6 imágenes por segundo sin asm y 6,0 con asm, lejos del tiempo real.

La decodificación en varios hilos todavía no existe. Es la vía para llegar al tiempo real en 1080p y en 4K, y está anotada como mejora de la biblioteca.

Documentación

La carpeta documentacion reúne la documentación del proyecto, en español. El documento README de esa carpeta es su índice. El de arquitectura explica cómo está organizado el código y por qué. El de funcionalidades describe con detalle lo que decodifica. El manual de uso enseña a usar el banco desde la consola, a usar la biblioteca desde un programa en Rust y a pasar la batería de conformidad, la red de regresión y el fuzzing. El historial de cambios cuenta la evolución del proyecto versión a versión, y el de defectos conocidos recoge los límites que el decodificador tiene a propósito y los defectos que se encontraron y cómo se corrigieron. La subcarpeta infraestructura explica los requisitos, cómo se clona y se valida el proyecto y cómo está organizado el repositorio. La biblioteca lleva además su propio README y su propia documentación dentro de su carpeta.

Organización del repositorio

En la raíz están el manifiesto Cargo.toml del banco banco_h264, que no es un workspace, y su código en la carpeta src. La carpeta bibliotecas/crust-h264-video-decoder contiene la copia íntegra de la biblioteca, con sus dos crates, sus pruebas y sus flujos de prueba. La carpeta scripts guarda los guiones de conformidad, de la red de regresión, de velocidad y de auditoría. La carpeta conf guarda el inventario de la batería de conformidad, sus referencias y los flujos que vienen con el repositorio; red guarda la línea base de la red de regresión; vel y cod, los vídeos de velocidad y los de codificadores reales; calib, dos flujos de calibración; fuzz, el arnés de fuzzing con su corpus base; y tests, los flujos de prueba de la raíz con las herramientas que los generaron. La carpeta datos_locales, que no se versiona, recibe la compilación y lo que se descarga.

Compilación y verificación

Hace falta Rust estable; el proyecto se ha probado con la versión 1.99.0 en Linux y en Windows, los dos sobre x86-64. Las cuatro comprobaciones se pasan en la raíz, para el banco, y en la biblioteca, con su propio manifiesto:

cargo test --no-fail-fast
cargo clippy --all-targets -- -D warnings
cargo fmt --check
cargo test --manifest-path bibliotecas/crust-h264-video-decoder/Cargo.toml --workspace --all-features --no-fail-fast
cargo clippy --manifest-path bibliotecas/crust-h264-video-decoder/Cargo.toml --workspace --all-targets --all-features -- -D warnings
cargo fmt --manifest-path bibliotecas/crust-h264-video-decoder/Cargo.toml --all --check
cargo audit

Las pruebas viven en la biblioteca; el banco de la raíz no tiene pruebas propias. Ninguna necesita red ni archivos descargados. La compilación va a datos_locales/target, como fija el archivo .cargo/config.toml.

Licencia y atribución

El proyecto conserva la licencia BSD-2-Clause del código del que deriva, los crates rusty_h264-decoder y rusty_h264-common 0.16.0 de Mata Network, y su aviso de copyright, en reconocimiento de ese trabajo de partida. Las correcciones, la reorganización y todo lo añadido después se distribuyen con la misma licencia. El texto íntegro está en el archivo LICENSE de la raíz y en el de la biblioteca.
