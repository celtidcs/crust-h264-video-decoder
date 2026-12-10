Funcionalidades de Crust H264 Video Decoder

Este documento describe qué partes de la norma UIT-T H.264 (edición 08/2024) decodifica Crust H264 Video Decoder. La medida de todo ello es la batería oficial de conformidad de la UIT-T (Recomendación H.264.1): sus 244 flujos salen idénticos, muestra a muestra, a su referencia, que es el YUV oficial cuando el flujo lo trae o, si no, la salida del decodificador de referencia JM 19.0.

Perfiles y formatos

Decodifica los perfiles Baseline y Constrained Baseline, Extended, Main y High, y las variantes High 10, High 4:2:2 y High 4:4:4 Predictive, junto con los perfiles solo intra (High 10 Intra, High 4:2:2 Intra, High 4:4:4 Intra y CAVLC 4:4:4 Intra). No hay un subconjunto de cada perfil: todas las herramientas que la batería pone a prueba se decodifican.

Las muestras pueden tener de 8 a 14 bits, con profundidades distintas en luma y en croma si el flujo lo pide. Las imágenes de 8 bits salen con muestras de un byte y las demás con muestras de dieciséis bits. Por dentro, la predicción, la compensación de movimiento, la ponderación y el filtro trabajan con el mismo código para los dos tipos, y la profundidad decide el recorte de cada valor, el valor neutro y la escala de los umbrales del filtro. Con más de 8 bits el parámetro de cuantización puede ser negativo, los coeficientes llegan hasta el límite de la norma, más o menos dos elevado a veintiuno, y los desplazamientos de la predicción ponderada se escalan a la profundidad.

El color puede ser monocromo (4:0:0), 4:2:0, 4:2:2 o 4:4:4. En monocromo no hay sintaxis de croma y la imagen sale sin planos de croma. En 4:2:2 la croma de cada macrobloque mide ocho por dieciséis muestras: el DC de croma son ocho coeficientes, con su propia tabla en CAVLC, sus contextos en CABAC y una transformada de Hadamard de dos por cuatro, y el filtro de desbloqueo filtra bordes horizontales de croma adicionales. En 4:4:4 hay dos modos. Con los planos de color separados, cada plano llega en sus propios cortes y se decodifica como un vídeo monocromo. Sin separar, Cb y Cr se codifican como la luma, con su predicción intra, su interpolación de seis tomas, sus contextos CABAC propios, su parámetro de cuantización, sus pesos y sus matrices de escalado. Los flujos 4:4:4 codificados en GBR salen en el orden que da la norma: el verde en el plano de luma, el azul en el de Cb y el rojo en el de Cr.

Codificación de entropía

Con CAVLC se leen los códigos Exp-Golomb y las tablas de longitud variable de los coeficientes, incluidos los escapes de los niveles más grandes. Con CABAC, el motor aritmético binario adapta sus contextos a cada elemento de sintaxis: el tipo de macrobloque, los modos de predicción, los vectores de movimiento, los índices de referencia, el patrón de bloques codificados y los coeficientes de los bloques 4x4 y 8x8, con los contextos de campo en el vídeo entrelazado.

Predicción intra

En luma se decodifican los modos de 16x16 (vertical, horizontal, DC y plano) y los nueve modos direccionales de los bloques 4x4 y 8x8, este último con el filtrado previo de las muestras de referencia. En croma, los modos DC, horizontal, vertical y plano, adaptados al tamaño de la croma de cada formato. Los macrobloques I_PCM llevan sus muestras sin comprimir, con la profundidad de cada componente, y se filtran con un parámetro de cuantización de cero. Con la predicción intra restringida, un vecino inter, o un vecino SI para un macrobloque que no lo es, no aporta sus muestras.

Predicción inter

Los macrobloques se dividen en particiones de 16x16, 16x8, 8x16 y 8x8, y estas en subparticiones de 8x8, 8x4, 4x8 y 4x4. La luma se interpola a media muestra con el filtro de seis tomas de la norma y a cuarto de muestra promediando; la croma, a octavo de muestra. Los cortes B admiten el modo directo temporal y el espacial, la bipredicción, y la predicción ponderada implícita y explícita, también en la unipredicción y en los macrobloques saltados. Se admiten hasta dieciséis imágenes de referencia, a corto y a largo plazo.

Filtro de desbloqueo

La intensidad de cada borde se calcula entre cero y cuatro según los macrobloques a cada lado, sus coeficientes, sus referencias y sus vectores. Los umbrales dependen del parámetro de cuantización de los dos lados y de los desplazamientos de cada corte, y cada macrobloque se filtra con los parámetros de su propio corte, aunque la fila mezcle varios. Cb y Cr usan cada uno su propio desplazamiento de cuantización.

Imágenes de referencia y orden de presentación

El orden de presentación se calcula con los tres tipos de la norma: el tipo 0, a partir de los bits menos significativos que trae cada corte y de sus vueltas; el tipo 1, a partir del ciclo de desplazamientos del SPS; y el tipo 2, derivado del número de cuadro. Las imágenes de referencia se marcan con la ventana deslizante o con las operaciones de gestión de memoria (MMCO) 1 a 6, incluida la 5, que vacía el búfer y reinicia el orden. Los huecos en el número de cuadro se rellenan con imágenes inexistentes, con su orden de presentación derivado como dice la norma. Las listas de referencias se construyen y se modifican corte a corte.

Vídeo entrelazado

Con PAFF, cada imagen puede ser un cuadro o un campo. Cada campo se decodifica como una imagen de la mitad de alto, con su orden de presentación, sus listas de referencias de campos que alternan paridades, su marcado de referencias por campos, el bloque coubicado del modo directo entre cuadros y campos, el desplazamiento vertical del vector de croma entre campos de paridad opuesta, el barrido de campo y los contextos CABAC de campo. Con MBAFF, cada par de macrobloques de un cuadro elige si es de campo o de cuadro; los vecinos se resuelven por la tabla 6-4 de la norma, y la predicción, los contextos y el filtro siguen la estructura de cada macrobloque. Los dos campos de un par salen juntos, entrelazados en un cuadro. Un campo sin pareja sale como un cuadro con las líneas del otro campo en gris, como hace JM.

Herramientas de robustez y del perfil Extended

Los grupos de cortes (FMO) admiten los siete tipos de mapa, y los cortes de una imagen pueden llegar en cualquier orden (ASO): una imagen se cierra cuando tiene todos sus macrobloques. Los cortes redundantes se descartan. Los cortes SP y SI se reconstruyen como dice la norma, tanto los SP primarios como los de conmutación y los SI. La partición de datos divide cada corte en tres NAL: la cabecera y los vectores, el residuo intra y el residuo inter; el decodificador las reúne por su identificador de corte y decodifica la imagen cuando la tiene entera. Los macrobloques sin pérdidas llevan su residuo sin transformar, con la predicción del residuo en vertical u horizontal en los modos intra que la piden.

Lo que se rechaza a propósito

Algunas combinaciones se rechazan con un error en lugar de decodificarse, porque la norma no las permite en ningún perfil o no dice cómo tratarlas: la partición de datos con CABAC, los cortes SP y SI fuera de 4:2:0 o monocromo (4:0:0) sin matrices de escalado, sin transformada 8x8 y sin modo sin pérdidas, y un SPS entrelazado sin la inferencia de vectores 8x8 que la norma exige. Una imagen a la que le falta una partición, o a la que le faltan cortes al acabar el flujo, también da un error. El documento de defectos conocidos explica cada caso.

Velocidad

Las cifras de velocidad se midieron en una sola máquina, un Intel Core i5-7400 a 3,0 GHz virtualizado con cuatro núcleos; no dicen nada de otros procesadores. Desde la versión 0.3.0, Decoder::decode_stream decodifica en paralelo repartiendo GOPs independientes y descargando fotogramas no-referencia entre hilos sin código unsafe, conservando el modo de un hilo como referencia mediante Decoder::monohilo. En esa máquina, en 720p alcanza entre 86 y 132 imágenes por segundo sin la feature asm y entre 117 y 166 con ella. En 1080p alcanza entre 25,2 y 26,7 imágenes por segundo sin asm y entre 33,5 y 35,2 con asm, superando el tiempo real a 30 imágenes por segundo con asm. En 4K, con un flujo de unos 197 Mbit/s, alcanza 6,05 imágenes por segundo sin asm y 7,63 con asm. Los ocho flujos de la carpeta vel coinciden muestra a muestra con FFmpeg 8.0.1; OpenH264 discrepa en los siete flujos con fotogramas B. La sección Velocidad y tiempo real del README de la raíz da el detalle, y el guion scripts/velocidad.py mide la velocidad alternando dos compilaciones sobre los vídeos de la carpeta vel, como explica el manual de uso.
