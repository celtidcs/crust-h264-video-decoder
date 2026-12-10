Guía de integración de la biblioteca crust-h264-video-decoder

Esta guía explica cómo integrar la biblioteca crust-h264-video-decoder en un programa en Rust de forma correcta y sin errores sutiles de orden de presentación, pérdida de imágenes o gestión de errores. El ejemplo ejecutable bibliotecas/crust-h264-video-decoder/examples/integracion_de_referencia.rs muestra este recorrido en código compilable y probado con cargo test.

Dependencia y características

La biblioteca se declara como dependencia por ruta apuntando a la carpeta bibliotecas/crust-h264-video-decoder. Por defecto no activa ninguna dependencia externa y compila todo el código en Rust seguro (forbid(unsafe_code)). Si el programa necesita los núcleos SIMD acelerados para muestras de 8 bits, activa la característica opcional asm (que añade rusty_h264-accel y produce la misma salida muestra a muestra). La carpeta de la biblioteca es su propio workspace con dos crates (crust-h264-video-decoder y crust-h264-common), por lo que si el programa anfitrión tiene un workspace propio debe excluirla en workspace.exclude y ejecutar sus pruebas aparte con --manifest-path.

Creación del decodificador

Se crea una instancia nueva de Decoder por cada flujo independiente; un mismo decodificador no debe reutilizarse para un segundo vídeo porque conserva conjuntos de parámetros (SPS y PPS), el búfer de referencias (DPB) y el estado del orden de presentación.

Decoder::new crea un decodificador que, al llamar a decode_stream, reparte automáticamente GOPs independientes y descarga los fotogramas no-referencia entre los hilos disponibles en la máquina. Quien prefiera ejecutar siempre en un solo hilo (por ejemplo como referencia o en entornos con restricción de hilos) puede usar Decoder::monohilo o Decoder::con_hilos(1), o bien fijar un límite concreto con Decoder::con_hilos(n). Para pruebas que quieran contrastar la ruta genérica de 16 bits sobre flujos de 8 bits existe Decoder::con_muestras_de_16_bits, que es más lento y solo se usa con fines de verificación.

Decodificación de un flujo completo frente a unidad a unidad

Cuando el flujo Annex B completo está en memoria, Decoder::decode_stream realiza todo el trabajo: separa unidades de acceso, decodifica en paralelo cuando hay más de un hilo, reordena las imágenes por PicOrderCnt dentro de cada GOP y cierra el flujo comprobando que no quede ninguna imagen a medias.

Cuando el programa decodifica paquete a paquete (por ejemplo en un reproductor o en lectura en flujo), debe seguir siempre este orden exacto:

Primero, separar el flujo Annex B en unidades de acceso con split_access_units. Segundo, antes de pasar una unidad que comienza una secuencia nueva (cuando au_is_idr devuelve verdadero), llamar en bucle a vaciar hasta recibir None y entregar cada imagen al búfer de presentación, y después llamar a empezar_unidad(true) en OrdenPresentacionH264 para sacar lo pendiente del GOP anterior. Tercero, llamar a decode sobre la unidad; si devuelve una imagen, leer inmediatamente last_poc y last_has_mmco5 (nunca más tarde) y entregarla al orden de presentación, y repetir el mismo trato con otra_salida en bucle hasta recibir None, porque una unidad puede producir más de una imagen en vídeo entrelazado o al cerrar una imagen partida. Cuarto, al terminar el flujo, llamar a terminar_flujo para cerrar cualquier imagen retenida y detectar imágenes incompletas, llamar a vaciar en bucle hasta None y vaciar por último OrdenPresentacionH264.

Saltarse otra_salida hace perder campos sin pareja; saltarse vaciar antes de un IDR deja imágenes de la secuencia anterior detrás del IDR o las pierde; olvidar terminar_flujo oculta una imagen incompleta al final del archivo.

Orden de presentación

OrdenPresentacionH264::new recibe el level_idc del flujo (por ejemplo 51 si no se conoce de antemano). Un nivel inferior al del flujo libera imágenes demasiado pronto y puede desordenar fotogramas B; un nivel superior solo retiene algo más de memoria hasta que llega una IDR, una MMCO 5 o el vaciado final.

Tratamiento de errores

Todo error se devuelve como DecodeError con un mensaje descriptivo en su implementación de Display. No conviene descartar errores en silencio. Tras recibir un error en un flujo, el decodificador queda en estado terminal para ese flujo: las imágenes devueltas antes del error son válidas y pueden presentarse, pero para continuar tras un corte dañado hay que crear un Decoder nuevo en la siguiente unidad IDR con sus SPS y PPS. Ante entradas corruptas u hostiles la biblioteca devuelve error y nunca entra en pánico.

Interpretación de cada imagen devuelta

Cada imagen sale como DecodedFrame, que distingue DecodedFrame::Bits8 (muestras u8 cuando luma y croma son de 8 bits) y DecodedFrame::Bits16 (muestras u16 en cualquier profundidad de 9 a 14 bits). El tamaño de los planos de croma debe consultarse siempre mediante chroma_format (chroma_width y chroma_height) y nunca suponiendo 4:2:0: en monocromo los planos u y v están vacíos, en 4:2:2 tienen la misma altura que la luma y en 4:4:4 tienen las mismas dimensiones completas. Los planos ya vienen recortados según el SPS y compactos, con paso de fila igual al ancho. En flujos 4:4:4 codificados en GBR, el plano y contiene verde, u azul y v rojo, conforme a la norma.

Flujos dentro de contenedores MP4 o MKV

La biblioteca lee exclusivamente flujos en formato Annex B (unidades NAL precedidas por códigos de inicio 00 00 01 o 00 00 00 01). Si el vídeo proviene de un contenedor MP4 o MKV (donde las NAL llevan prefijo de longitud y los conjuntos de parámetros viven en la caja avcC), el programa anfitrión debe convertir primero el flujo a Annex B anteponiendo los SPS y PPS antes de la primera unidad IDR.
