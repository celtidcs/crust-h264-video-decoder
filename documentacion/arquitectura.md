Arquitectura de Crust H264 Video Decoder

Este documento explica cómo está organizado el código del decodificador, qué hace cada parte y qué principios guían su diseño. El código vive en la biblioteca crust-h264-video-decoder, en la carpeta bibliotecas/crust-h264-video-decoder, que es la copia de su repositorio propio; el banco banco_h264 de la raíz solo la usa.

Principios de diseño

El primer principio es la seguridad de memoria por construcción. Los dos crates de la biblioteca prohíben el código unsafe con forbid(unsafe_code), una prohibición que el compilador hace cumplir y que ningún módulo puede levantar. No hay punteros crudos ni llamadas a bibliotecas en C. Por defecto la biblioteca no tiene dependencias externas; solo la feature opcional asm, que no está activada por defecto, añade rusty_h264-accel, cuyos núcleos SIMD usan intrínsecos unsafe.

El segundo es que ningún flujo puede provocar un pánico ni una imagen inventada. Todo campo que se lee del flujo se comprueba contra los límites de la norma antes de usarse, y lo que se sale de ellos se convierte en un error tipado, DecodeError, que llega a quien llama. El código original, para no entrar en pánico, leía un valor por defecto cuando un índice se salía de una tabla; ese comportamiento se retiró, y hoy esos casos dan el error Inconsistent. Los únicos valores por defecto que quedan son los que fija la propia norma para un vecino que no está disponible, y cada uno cita su cláusula.

El tercero es la modularidad. El código original concentraba la decodificación de macrobloques en archivos de miles de líneas. Se fue partiendo en módulos pequeños de una sola responsabilidad, con la lógica que decide separada de la que lee o escribe, y cada paso de esa reorganización se comprobó con la red de regresión para que la salida no cambiara en ningún flujo.

El cuarto es la cota de memoria. El búfer que devuelve las imágenes en orden de presentación retiene como mucho las que caben en el búfer de imágenes decodificadas del nivel del flujo, según la tabla A-1 de la norma, entre una y dieciséis. Un vídeo largo o hostil no puede hacer que el decodificador acumule imágenes sin límite.

Recorrido de un flujo

Un flujo Annex B es una sucesión de unidades NAL separadas por códigos de inicio. La función split_access_units lo divide en unidades de acceso, cada una con las NAL de una imagen. Dentro de cada unidad, las NAL se separan, se les quitan los bytes de prevención de emulación y se leen con un lector de bits que detecta el final de los datos sin salirse nunca del búfer. Los conjuntos de parámetros de secuencia y de imagen (SPS y PPS) se guardan por su identificador, y cada corte lee su cabecera y elige los suyos.

Con la cabecera del corte, el decodificador calcula el orden de presentación de la imagen (POC), construye las listas de referencias y aplica sus modificaciones, y decodifica los macrobloques uno a uno. Cada macrobloque se lee con CAVLC o con CABAC, según el PPS; se reconstruye con su predicción intra o con su compensación de movimiento, más el residuo descuantizado y transformado; y se guarda en la imagen en curso. El filtro de desbloqueo se aplica por filas a medida que se completan, o entero al final cuando los cortes de la imagen llegan desordenados. Cuando la imagen está completa, se marca como referencia según el marcado del corte, entra en el búfer de imágenes decodificadas y sale recortada como un DecodedFrame.

Quien decodifica el flujo entero con decode_stream recibe las imágenes ya en orden de presentación. Quien decodifica unidad a unidad con decode las recibe en orden de decodificación y las pasa por OrdenPresentacionH264, que las devuelve en el orden en que se ven.

El crate de primitivas

El crate crust-h264-common, en la subcarpeta del mismo nombre, reúne lo que no depende del estado del decodificador. El módulo bit_reader es el lector de bits, con lectura anticipada y detección del final de datos, y bit_writer el escritor que usan las pruebas para construir flujos. El módulo nal separa las unidades NAL y quita la prevención de emulación, y cavlc guarda las tablas de códigos de longitud variable. El módulo muestra define el rasgo Muestra, que abstrae el tipo de muestra (u8 para 8 bits y u16 para 9 a 14) junto con su profundidad: el recorte, el valor neutro y la escala de los umbrales. La predicción intra (predict), la compensación de movimiento con interpolación de seis tomas y de cuarto de muestra (inter), las transformadas inversas y la descuantización (transform), la reconstrucción de los cortes SP y SI (sp) y el filtro de desbloqueo (deblock) son genéricos en ese rasgo. Con u8 la profundidad es un tipo vacío y el código se compila igual que antes de admitir más de 8 bits, con los núcleos SIMD si se activa asm.

El crate del decodificador

El crate crust-h264-video-decoder, en la raíz de la biblioteca, es la máquina de estados que interpreta el flujo. El tipo Decoder, en lib.rs, guarda los conjuntos de parámetros, el búfer de imágenes decodificadas, el estado del orden de presentación y la imagen en curso.

La cabecera del corte y la separación en unidades de acceso están en cabecera_corte. El orden de presentación de los tres tipos está en poc, el búfer de imágenes decodificadas y el marcado de referencias en dpb y almacen, y la construcción y modificación de las listas en listas_ref. El vídeo por campos tiene sus propios módulos: campos, dpb_campos e imagen_campo para los almacenes de dos campos y el cuadro de salida, y barrido_campo para el barrido en zigzag de campo. Los cuadros MBAFF se reparten entre los módulos que empiezan por mbaff y pares_mbaff, uno por aspecto: la lectura, los contextos, la predicción intra, las listas y el filtro.

La codificación de entropía se divide en cabac, el motor aritmético, y cabac_residuo, mb_cabac, mb_cabac_slice y mb_cavlc, que leen los macrobloques de cada tipo de corte. La reconstrucción está en mb_intra y en mb_inter, este último partido en módulos para los vecinos, el residuo, los macrobloques P y los B, el modo directo y el salto. La descuantización está en mb_dequant y la ponderación en ponderacion. El vídeo 4:4:4 tiene planos, que reparte cada corte entre los tres planos de color, y modo444, el estado de una pasada cuando Cb y Cr se codifican como la luma. Los macrobloques sin pérdidas están en bypass, los cortes SP y SI en sp_mb, los grupos de cortes en grupos_corte y la partición de datos en particiones. El tipo de muestra que decide cada imagen está en muestra_dec: cada imagen se decodifica con un decodificador de imagen de 8 bits o de 16 según sus profundidades. El recorte final está en recorte, y el búfer de presentación en reordenacion.

Memoria y rendimiento

Los búferes de cada imagen se reciclan a través de una reserva interna (pool y GridPool) en lugar de pedirse y liberarse en cada imagen. Los planos de las referencias que salen del búfer de imágenes decodificadas también se reutilizan. Los bucles calientes trabajan sobre datos planos que el compilador vectoriza, y la feature asm añade núcleos SIMD para x86-64 (SSE2 y AVX2) y para aarch64 (NEON) sin cambiar la salida. La propiedad de cada imagen pasa del decodificador a quien la recibe, sin referencias compartidas ni ciclos.

El banco de evaluación

El banco banco_h264, en src/main.rs de la raíz, decodifica un flujo con la biblioteca o con OpenH264, que compila desde sus fuentes solo como oráculo de comparación, escribe la salida en YUV y compara dos salidas. Sus modos y su uso están en el manual. Su perfil de compilación fija la optimización de todo el programa en una sola unidad, para que el reparto del código no cambie de una versión a otra y las medidas de velocidad sean comparables.
