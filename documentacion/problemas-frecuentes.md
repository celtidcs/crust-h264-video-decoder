Problemas frecuentes al integrar Crust H264 Video Decoder

Este documento reúne los síntomas más habituales al usar la biblioteca crust-h264-video-decoder desde un programa en Rust, su causa más probable y cómo resolverlos. El síntoma suele ser el texto de DecodeError (su Display), una imagen que falta o una salida que no coincide con lo esperado.

Error «flujo de bits truncado o incompleto» (Truncated)

Aparece cuando el archivo o la descarga se cortó a mitad: las imágenes ya entregadas antes del error son válidas y pueden presentarse avisando del corte. También lo devuelve terminar_flujo si la última imagen del vídeo se quedó sin todos sus cortes o si falta una partición B o C necesaria para reconstruir un corte partido. Por último, suele aparecer si se pasó a decode un bloque arbitrario de bytes en lugar de una unidad de acceso completa; en ese caso hay que separar antes el flujo con split_access_units.

Error «slice sin el conjunto SPS/PPS que necesita» (MissingParameterSet)

Ocurre cuando el flujo comienza en medio de una emisión sin haber recibido todavía el SPS y el PPS: hay que esperar a la siguiente unidad IDR que los incluya usando un Decoder nuevo. Si el vídeo proviene de un contenedor MP4 o MKV, compruebe que la conversión a Annex B inserta los SPS y PPS extraídos de avcC antes de la primera IDR. También puede aparecer si se reutilizó un Decoder de un flujo anterior con identificadores de parámetros distintos; siempre debe crearse un decodificador nuevo por cada flujo.

Error «herramienta de codificación no soportada» (Unsupported)

La biblioteca rechaza a propósito unas pocas combinaciones no admitidas o sin definición en la norma: la partición de datos con CABAC (cláusula 9.3.1 no especifica cómo inicializar el motor aritmético en B y C), los cortes SP y SI fuera de 4:2:0 o monocromo (4:0:0) o con matrices de escalado, transformada 8x8 o modo sin pérdidas, y un SPS entrelazado con direct_8x8_inference_flag a cero. También aparece ante valores fuera de rango de la norma en flujos dañados u hostiles (profundidad mayor de 14 bits, slice_type mayor de 9 o coeficientes fuera de límite).

Error «estado interno incoherente con el flujo» (Inconsistent)

Indica que el flujo se contradice a sí mismo (por ejemplo un índice de referencia fuera de la lista activa o un vecino inexistente). En flujos dañados o truncados es el rechazo esperado. Si apareciera con un flujo conforme válido, conviene aislar el flujo y reproducirlo con banco_h264 decodificar rusty.

Faltan imágenes o salen detrás de una unidad IDR

Si faltan fotogramas (especialmente en vídeo entrelazado PAFF o con partición de datos), revise el bucle de llamadas unidad a unidad: tras cada decode hay que agotar otra_salida hasta recibir None; antes de cada unidad IDR (au_is_idr) y al acabar el flujo hay que agotar vaciar hasta recibir None; y al terminar hay que llamar a terminar_flujo. Si tiene el flujo completo en memoria, Decoder::decode_stream realiza todo ese recorrido automáticamente.

Las imágenes salen desordenadas

Decoder::decode entrega las imágenes en orden de decodificación, no de presentación. Para verlas en orden de presentación hay que pasarlas por OrdenPresentacionH264 (o usar decode_stream). Si aun usando OrdenPresentacionH264 salen desordenadas, compruebe que el nivel pasado a OrdenPresentacionH264::new no sea inferior al level_idc del flujo y que last_poc y last_has_mmco5 se lean inmediatamente después de la llamada que devolvió la imagen, nunca tras otra llamada al decodificador.

Colores alterados o croma desplazada

Compruebe primero que no está suponiendo formato 4:2:0: el ancho y alto de Cb y Cr deben obtenerse siempre de chroma_format. En vídeos de 9 a 14 bits, as_bits8 devuelve None y las muestras están en la variante DecodedFrame::Bits16. En vídeos 4:4:4 codificados en GBR (matrix_coefficients igual a 0), la biblioteca entrega verde en y, azul en u y rojo en v según la norma, mientras que algunos decodificadores de referencia vuelcan R, G y B en otro orden.

Diferencias con otros decodificadores en un campo sin pareja o en vel

En vídeo entrelazado PAFF, cuando un campo llega sin su campo complementario, la biblioteca rellena las líneas del campo ausente con gris neutro como hace el decodificador de referencia JM, mientras que otros decodificadores repiten líneas; no es un fallo. En los flujos de velocidad con fotogramas B y pirámide (carpeta vel), Crust H264 Video Decoder coincide muestra a muestra con FFmpeg 8.0.1 en los ocho flujos, mientras que OpenH264 discrepa en los siete que contienen fotogramas B.

Errores de compilación al actualizar o integrar la biblioteca

La carpeta bibliotecas/crust-h264-video-decoder es un workspace propio con dos crates (crust-h264-video-decoder y crust-h264-common). Si su proyecto es también un workspace, debe excluir esa ruta en workspace.exclude. Además, para ejecutar las pruebas de la biblioteca hacen falta tanto crust-h264-common como la carpeta tests/datos.
