Guía de clonado y puesta en marcha de Crust H264 Video Decoder

Esta guía explica cómo clonar el proyecto y comprobar desde cero, en cualquier máquina con Rust, que compila, que pasa sus pruebas y que decodifica exactamente lo mismo que la línea base.

Clonado

Se clona el repositorio con git clone seguido de su dirección y se entra en la carpeta creada. En Windows conviene clonar con core.autocrlf desactivado, para que los archivos de texto conserven los mismos bytes que en el repositorio; los flujos y los YUV de referencia están declarados como binarios y no cambian en ningún caso.

Compilación y comprobaciones

En la raíz, cargo build --release compila el banco optimizado en datos_locales/target/release. Las pruebas, el linter y el formato se pasan en la raíz y en la biblioteca, con estas órdenes:

cargo test --no-fail-fast
cargo clippy --all-targets -- -D warnings
cargo fmt --check
cargo test --manifest-path bibliotecas/crust-h264-video-decoder/Cargo.toml --workspace --all-features --no-fail-fast
cargo clippy --manifest-path bibliotecas/crust-h264-video-decoder/Cargo.toml --workspace --all-targets --all-features -- -D warnings
cargo fmt --manifest-path bibliotecas/crust-h264-video-decoder/Cargo.toml --all --check
cargo doc --manifest-path bibliotecas/crust-h264-video-decoder/Cargo.toml --workspace --no-deps
cargo audit

Todas tienen que terminar sin errores, sin avisos y sin diferencias de formato, y la auditoría sin vulnerabilidades. Ninguna prueba necesita red ni archivos descargados.

La red de regresión

Con el banco ya compilado, python scripts/red.py preparar extrae los flujos y genera los mutantes, y python scripts/red.py comprobar decodifica las 2533 entradas en paralelo y las compara con la línea base. Si todo coincide, termina con el mensaje RED EN VERDE: 2533/2533 idénticas. En Linux la orden de Python suele ser python3. Es importante compilar antes de preparar: sin el banco, el guion no puede generar los mutantes.

La batería de conformidad

Para pasar la batería completa de la UIT-T, python scripts/conformidad.py descargar baja los flujos que no vienen con el repositorio, python scripts/conformidad.py medir nuevo.tsv la mide y python scripts/conformidad.py comparar conf/conformidad.tsv nuevo.tsv comprueba que ningún flujo empeora. Hoy los 244 flujos salen idénticos a su referencia. El manual de uso explica el proceso con detalle.
