"""Oráculo JM: decodifica con el decodificador de referencia de la UIT (H.264.2, JM 19.0).

JM (`ldecod`) escribe la salida en orden de presentación, recortada (frame cropping), con las
muestras de más de 8 bits en 2 bytes little-endian y el 4:0:0 completado como 4:2:0 con croma
neutra (`WriteUV = 1` en su `decoder.cfg`). La geometría la imprime así:

    Image Format : 1920x1080 (1920x1088)
    Color Format : 4:2:2 (10:10:10)

La lógica que decide (`leer_geometria`, `bytes_fotograma`) es pura; `ejecutar_jm` es la única
función que lanza procesos.
"""
import os
import re
import subprocess
from dataclasses import dataclass

# Factor (por dos) del tamaño de un fotograma frente a su plano de luma, por chroma_format_idc.
# 4:0:0 vale como 4:2:0 porque JM escribe la croma neutra con `WriteUV = 1` (su decoder.cfg).
FACTOR_CROMA_DOBLE = {0: 3, 1: 3, 2: 4, 3: 6}
CROMA_POR_TEXTO = {"4:0:0": 0, "4:2:0": 1, "4:2:2": 2, "4:4:4": 3}
# Profundidad a partir de la cual JM escribe cada muestra en 2 bytes (image.c, `symbol_size_in_bytes`).
BITS_MAX_UN_BYTE = 8

PATRON_IMAGEN = re.compile(r"Image Format\s*:\s*(\d+)x(\d+)")
PATRON_COLOR = re.compile(r"Color Format\s*:\s*(4:[0-4]:[0-4])\s*\((\d+):(\d+):(\d+)\)")


class ErrorJm(RuntimeError):
    """JM no decodificó el flujo o su salida no trae una geometría legible."""


@dataclass(frozen=True)
class Geometria:
    """Formato de salida de un flujo: ancho y alto recortados, chroma_format_idc y bits por muestra.

    `bits` es la mayor profundidad de luma y croma: JM usa la misma anchura en disco para las tres.
    """
    ancho: int
    alto: int
    croma: int
    bits: int


def bytes_fotograma(geometria):
    """Bytes que ocupa un fotograma de salida con esa geometría."""
    por_muestra = 2 if geometria.bits > BITS_MAX_UN_BYTE else 1
    return geometria.ancho * geometria.alto * FACTOR_CROMA_DOBLE[geometria.croma] // 2 * por_muestra


def leer_geometria(texto):
    """Extrae las geometrías que imprime JM, en orden y sin repetir las consecutivas iguales.

    Devuelve una lista: con más de un elemento, el flujo cambia de tamaño o de formato a mitad.
    """
    imagenes = PATRON_IMAGEN.findall(texto)
    colores = PATRON_COLOR.findall(texto)
    if not imagenes or len(imagenes) != len(colores):
        raise ErrorJm("salida de JM sin «Image Format» y «Color Format» emparejados")
    geometrias = []
    for (ancho, alto), (croma, luma, cb, cr) in zip(imagenes, colores):
        g = Geometria(int(ancho), int(alto), CROMA_POR_TEXTO[croma], max(int(luma), int(cb), int(cr)))
        if not geometrias or geometrias[-1] != g:
            geometrias.append(g)
    return geometrias


def ejecutar_jm(ldecod, configuracion, flujo, directorio, tope_segundos):
    """Decodifica `flujo` con JM dentro de `directorio` y devuelve `(ruta_volcado, geometrías)`.

    JM escribe sus archivos de registro en el directorio de trabajo; por eso cada flujo usa el suyo.
    Lanza `ErrorJm` si JM termina con código distinto de 0, supera el tope o no imprime geometría.
    """
    volcado = os.path.join(directorio, "jm.yuv")
    orden = [ldecod, "-d", configuracion, "-p", f"InputFile={flujo}", "-p", f"OutputFile={volcado}",
             "-p", f"RefFile={os.path.join(directorio, 'sin_referencia.yuv')}"]
    try:
        proc = subprocess.run(orden, cwd=directorio, capture_output=True, text=True,
                              errors="replace", timeout=tope_segundos)
    except subprocess.TimeoutExpired as error:
        raise ErrorJm(f"tope_de_{tope_segundos}_s") from error
    if proc.returncode != 0:
        ultima = (proc.stdout.strip().splitlines() or ["sin_salida"])[-1]
        raise ErrorJm(f"codigo={proc.returncode}_" + "_".join(ultima.split())[:150])
    return volcado, leer_geometria(proc.stdout)
