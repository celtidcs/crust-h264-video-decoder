Índice de la documentación de Crust H264 Video Decoder

Esta carpeta reúne la documentación del proyecto, escrita en español y pensada para leerse de principio a fin. Cada documento trata un tema y remite a los demás cuando hace falta.

Arquitectura

El documento arquitectura.md explica cómo está organizado el código: la separación entre las primitivas de bajo nivel y el decodificador, los módulos de cada uno y su responsabilidad, el recorrido de un flujo desde los bytes hasta la imagen, cómo se garantiza la ausencia de código unsafe y de pánicos, y cómo se acota la memoria.

Funcionalidades

El documento funcionalidades.md describe con detalle qué decodifica: los perfiles y formatos de la norma que admite, las herramientas de codificación de entropía, de predicción y de filtrado, el vídeo entrelazado, la gestión de las imágenes de referencia y del orden de presentación, y lo que se rechaza a propósito.

Manual de uso

El documento manual-de-uso.md es una guía práctica. Enseña a usar el banco banco_h264 desde la consola para decodificar, guardar y comparar vídeos; a usar la biblioteca desde un programa en Rust, tanto con un vídeo completo como paquete a paquete; y a pasar la batería de conformidad de la UIT-T, la red de regresión y el fuzzing.

Guía de integración

El documento guia-de-integracion.md explica cómo conectar la biblioteca crust-h264-video-decoder en cualquier proyecto en Rust: declaración de la dependencia, uso de decodificación paralela y monohilo, recorrido completo unidad a unidad con vaciar, otra_salida, terminar_flujo y OrdenPresentacionH264, gestión de errores, interpretación de DecodedFrame y conversión desde contenedores MP4 o MKV a Annex B.

Problemas frecuentes

El documento problemas-frecuentes.md recoge los síntomas habituales al integrar la biblioteca (errores Truncated, MissingParameterSet, Unsupported e Inconsistent, imágenes perdidas o desordenadas, formatos de color y GBR, campos sin pareja y errores de compilación) junto con su causa y su solución.

Historial de cambios

El documento historial-de-cambios.md cuenta la evolución del proyecto versión a versión, desde los primeros arreglos sobre el código original hasta la versión actual, con lo que cambia en la salida y en la forma de usar la biblioteca.

Defectos conocidos

El documento defectos-conocidos.md recoge, con honestidad y de forma comprobable, los límites que el decodificador tiene a propósito, los defectos que se encontraron con su causa, su corrección y la prueba que los vigila, y las interpretaciones de la norma que se tomaron donde esta deja lugar a duda.

Infraestructura

La subcarpeta infraestructura reúne tres documentos breves: requisitos.md, con lo que hace falta para compilar y probar el proyecto; guia-de-clonado.md, con los pasos para clonarlo y validarlo desde cero; y vision-general.md, con la organización del repositorio y las garantías de reproducibilidad.
