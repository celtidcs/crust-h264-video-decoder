"""Oráculo de conformidad H.264.1: decodifica la batería oficial de la UIT y la compara con su referencia.

Uso:
  python conformidad.py medir <salida.tsv>        decodifica cada flujo y escribe el TSV de resultados
  python conformidad.py comparar <base> <nuevo>   sale con 1 si algún flujo empeora de clase
  python conformidad.py referencias-jm <ldecod> <decoder.cfg> <salida.tsv>
                                                  huellas MD5 por fotograma de JM (UIT-T H.264.2)
  python conformidad.py calibrar                  JM frente a cada YUV de la UIT; sale con 1 si difieren
  python conformidad.py clases <salida.tsv>       perfil, formato, estructura y matrix_coefficients, leídos del SPS
  python conformidad.py descargar                 baja de la UIT los archivos de `conf/huellas-uit.tsv` que falten
  python conformidad.py autoprueba                comprueba la lógica con casos de resultado conocido

Fuentes de flujos: los zips de `conf/zip/` (versionados) y los zips y `.bits` de la carpeta de la
batería de la UIT (`datos_locales/conformidad-uit/`, fuera de git, con las huellas sha256 y el
origen de cada archivo en `conf/huellas-uit.tsv`). Un zip con varios flujos necesita su fila en
`conf/emparejamientos.tsv`; un nombre de flujo repetido entre las fuentes es un error.

Referencia de cada flujo: el YUV que trae su zip, si lo trae; si no, las huellas MD5 por fotograma
que da JM, el decodificador de referencia de la UIT, guardadas en `conf/referencias-jm.tsv`. El
tamaño de fotograma sale siempre de la geometría que imprime JM (ancho, alto, croma y bits), nunca
de dividir la salida del banco.

Orden de planos: JM escribe los flujos 4:4:4 con `matrix_coefficients` 0 (GBR, leído de la VUI del
SPS y guardado en la quinta columna de `conf/clases.tsv`) en orden Cr, Y, Cb, es decir, R, G, B. El
banco entrega siempre Y, Cb, Cr. Para esos flujos, cuando la referencia son las huellas de JM, cada
fotograma del banco se reordena a Cr, Y, Cb antes de calcular su huella, y la columna `orden` del TSV
dice en qué orden coincide con JM: `CrYCb`, `YCbCr` (solo el normal, que en esos flujos es
DISTINTO), `ambos` (los tres planos iguales) o `ninguno`. En los demás flujos vale `-`.

Cada flujo se decodifica con `banco_h264 decodificar <modo>`, que vuelca los fotogramas en orden de
salida. El TSV no lleva tiempos: dos ejecuciones sobre el mismo código deben dar el mismo archivo
byte a byte, en cualquier plataforma.

Clases, de mejor a peor: EXACTO (todos los fotogramas iguales y el mismo número), DISTINTO (algún
fotograma distinto o número distinto), RECHAZA (el decodificador devuelve error), CAE (el proceso
termina con código distinto de 0 o supera el tope de tiempo) y SIN_REFERENCIA (el banco decodifica,
pero no hay YUV de la UIT y JM tampoco decodificó el flujo).

Variables de entorno: CONF_BANCO (ruta del banco), CONF_MODO (modo del banco, `rusty-au` por
defecto), CONF_UIT (carpeta de la batería de la UIT), CONF_HILOS y CONF_TOPE_SEGUNDOS.
"""
import concurrent.futures
import glob
import hashlib
import io
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from dataclasses import dataclass

from conformidad_jm import ErrorJm, Geometria, bytes_fotograma, ejecutar_jm, leer_geometria
from conformidad_sps import MATRIZ_NO_PRESENTE, PERFIL_EXTENDED, ErrorSps, primer_sps, tiene_cortes_sp_si

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EJECUTABLE = "banco_h264.exe" if os.name == "nt" else "banco_h264"
BANCO = os.environ.get("CONF_BANCO", os.path.join(RAIZ, "datos_locales", "target", "release", EJECUTABLE))
# `rusty-au` decodifica por unidades de acceso y ordena con el búfer de reordenación de la
# biblioteca: es el orden de salida que tiene que coincidir con la referencia de la UIT.
MODO = os.environ.get("CONF_MODO", "rusty-au")
HILOS = int(os.environ.get("CONF_HILOS", "8"))
# El flujo más largo de la batería tarda segundos; 300 s solo salta ante un bucle o un bloqueo.
TOPE_SEGUNDOS = int(os.environ.get("CONF_TOPE_SEGUNDOS", "300"))
# El banco guarda todos los fotogramas antes de volcarlos (`decode_stream`): un 1080p 4:4:4 de 14
# bits con 120 fotogramas ocupa 1,5 GB. Las decodificaciones en curso no pasan juntas de este
# presupuesto; una que lo supere sola se ejecuta sola.
MEMORIA_MB = int(os.environ.get("CONF_MEMORIA_MB", "3072"))
BYTES_POR_MB = 1 << 20
ZIPS = os.path.join(RAIZ, "conf", "zip")
UIT = os.environ.get("CONF_UIT", os.path.join(RAIZ, "datos_locales", "conformidad-uit"))
CLASES = os.path.join(RAIZ, "conf", "clases.tsv")
HUELLAS_UIT = os.path.join(RAIZ, "conf", "huellas-uit.tsv")
EMPAREJAMIENTOS = os.path.join(RAIZ, "conf", "emparejamientos.tsv")
REFERENCIAS_JM = os.path.join(RAIZ, "conf", "referencias-jm.tsv")
# Flujos en los que JM y el YUV de la UIT difieren y se sabe por qué; `calibrar` exige que los
# distintos sean exactamente estos.
DESACUERDOS_JM = os.path.join(RAIZ, "conf", "desacuerdos-jm.tsv")
# Los temporales van a `datos_locales/`, que git ignora, y se borran al terminar.
TEMPORALES = os.path.join(RAIZ, "datos_locales")

EXT_FLUJO = (".264", ".jsv", ".26l", ".avc", ".jvt", ".h264", ".bit", ".264patched")
# Flujos sueltos (sin zip) de la batería de la UIT: los `.bits` de Professional_profiles.
EXT_FLUJO_SUELTO = (".bits",)
EXT_REFERENCIA = (".yuv", ".qcif", ".cif")
# Regla fija para los zips con dos referencias: `_nogray` es la salida recortada
# (frame_cropping_flag) y `-norpt` la salida sin repetir campos por pic_struct (eso es proceso de
# presentación, no de decodificación). Se elige por nombre, nunca por cuál cuadra mejor.
MARCAS_PREFERIDAS = ("_nogray", "-norpt")
# Bloque de lectura para las huellas sha256 de archivos de cientos de MB.
BLOQUE_LECTURA = 1 << 20

ORDEN_CLASES = ("EXACTO", "DISTINTO", "RECHAZA", "CAE", "SIN_REFERENCIA")
COLUMNAS = ("flujo", "perfil", "formato", "estructura", "clase", "iguales", "fotogramas_salida",
            "fotogramas_referencia", "primera_diferencia", "ancho", "alto", "motivo", "orden")
# chroma_format_idc 4:4:4 (UIT-T H.264, tabla 6-1).
CROMA_444 = 3
# matrix_coefficients 0 (tabla E-5): GBR, con G en Y, B en Cb y R en Cr. JM 19.0 escribe esos flujos
# en orden R, G, B, es decir, Cr, Y, Cb (`ldecod/src/output.c`, `write_out_picture`).
MATRIZ_GBR = 0
# Valores de la columna `orden`: en qué orden de planos coincide la salida del banco con JM.
ORDEN_NO_APLICA = "-"
ORDEN_JM_RGB = "CrYCb"
ORDEN_NORMAL = "YCbCr"
ORDEN_AMBOS = "ambos"
ORDEN_NINGUNO = "ninguno"
COLUMNAS_JM = ("flujo", "estado", "ancho", "alto", "croma", "bits", "variable", "fotogramas", "huellas", "motivo")


class ErrorFuentes(RuntimeError):
    """Las fuentes de flujos no son coherentes: huellas, emparejamientos o nombres repetidos."""


@dataclass(frozen=True)
class Flujo:
    """Un flujo de la batería y dónde está su referencia.

    `contenedor` es la ruta del zip, o la del propio flujo si es un `.bits` suelto (entonces
    `miembro_flujo` es `None`). `miembro_referencia` es el YUV dentro del zip, o `None` si no hay.
    """
    nombre: str
    contenedor: str
    miembro_flujo: str | None
    miembro_referencia: str | None


@dataclass(frozen=True)
class ReferenciaJm:
    """Resultado de JM para un flujo: geometría y huellas MD5 por fotograma.

    Si `variable` es cierto, el flujo cambia de geometría a mitad y `huellas` tiene una sola huella,
    la de todo el volcado. Si `estado` es `error`, solo vale `motivo`.
    """
    estado: str
    geometria: Geometria | None
    variable: bool
    huellas: tuple
    motivo: str


# --- Lógica pura -------------------------------------------------------------------------------

def elegir_miembros(nombres):
    """Devuelve `(flujo, referencia)` dentro del zip, o `None` en el que falte.

    Si hay varios flujos se toma el primero en orden alfabético. Si hay varias referencias, la que
    lleva una de `MARCAS_PREFERIDAS`; si ninguna la lleva, la primera en orden alfabético.
    """
    archivos = sorted(n for n in nombres if not n.endswith("/"))
    flujos = [n for n in archivos if n.lower().endswith(EXT_FLUJO)]
    referencias = [n for n in archivos if n.lower().endswith(EXT_REFERENCIA)]
    preferidas = [n for n in referencias if any(m in n.lower() for m in MARCAS_PREFERIDAS)]
    referencia = (preferidas or referencias or [None])[0]
    return (flujos[0] if flujos else None), referencia


def flujos_de_zip(ruta_zip, nombres, emparejamientos):
    """Flujos de un zip: los de su fila en `emparejamientos`, o el único que trae.

    `emparejamientos` es zip (sin extensión) -> lista de `(miembro_flujo, miembro_referencia,
    nombre)`. Lanza `ErrorFuentes` si el zip no trae flujo, trae varios sin emparejar, o su
    emparejamiento cita un miembro que no está.
    """
    base = os.path.basename(ruta_zip)[:-4]
    if base in emparejamientos:
        presentes = set(nombres)
        filas = emparejamientos[base]
        for miembro_flujo, miembro_ref, _ in filas:
            if miembro_flujo not in presentes or (miembro_ref and miembro_ref not in presentes):
                raise ErrorFuentes(f"{base}: el emparejamiento cita un miembro que no está en el zip")
        return [Flujo(nombre, ruta_zip, mf, mr) for mf, mr, nombre in filas]
    flujos = [n for n in nombres if n.lower().endswith(EXT_FLUJO)]
    if len(flujos) != 1:
        raise ErrorFuentes(f"{base}: {len(flujos)} flujos y ninguna fila en conf/emparejamientos.tsv")
    miembro_flujo, miembro_ref = elegir_miembros(nombres)
    return [Flujo(base, ruta_zip, miembro_flujo, miembro_ref)]


def nombres_repetidos(flujos):
    """Nombres de flujo que aparecen más de una vez, ordenados."""
    vistos, repetidos = set(), set()
    for f in flujos:
        (repetidos if f.nombre in vistos else vistos).add(f.nombre)
    return sorted(repetidos)


def problemas_de_huellas(esperadas, medidas):
    """Compara las huellas sha256 esperadas con las medidas (ruta -> huella o `None` si falta).

    Devuelve una lista de mensajes, vacía si todo cuadra. Un archivo medido que no está en la lista
    esperada también es un problema: no se mide nada que no esté registrado.
    """
    problemas = []
    for ruta in sorted(set(esperadas) | set(medidas)):
        esperada, medida = esperadas.get(ruta), medidas.get(ruta)
        if esperada is None:
            problemas.append(f"NO_REGISTRADO {ruta}")
        elif medida is None:
            problemas.append(f"FALTA {ruta}")
        elif medida != esperada:
            problemas.append(f"HUELLA_DISTINTA {ruta}")
    return problemas


def fuera_del_oraculo_jm(datos):
    """Flujos sin YUV de la UIT que JM no puede juzgar: perfil Extended o con cortes SP/SI.

    `datos` es una lista de `(nombre, profile_idc, tiene_cortes_sp_si)` de los flujos sin YUV.
    La calibración mostró que JM 19.0 no reproduce la salida SP/SI de la UIT, así que esos flujos
    necesitan el YUV de la UIT. Devuelve los nombres, ordenados.
    """
    return sorted(n for n, perfil, sp_si in datos if perfil == PERFIL_EXTENDED or sp_si)


def veredicto_calibracion(distintos, conocidos):
    """Compara los flujos en que JM difiere de la UIT con los desacuerdos conocidos.

    Devuelve `(inesperados, ausentes)`: distintos que no están en la lista, y listados que ya no
    difieren. La calibración solo es verde si las dos listas están vacías.
    """
    return sorted(set(distintos) - set(conocidos)), sorted(set(conocidos) - set(distintos))


def huellas_fotogramas(volcado, tam_fotograma):
    """Devuelve la lista de huellas MD5 (hexadecimal) de cada fotograma de un volcado YUV.

    `volcado` es un objeto con `read(n)` (archivo abierto en binario). Un resto final más corto que
    un fotograma cuenta como un fotograma más, para que un volcado truncado nunca pase por igual.
    """
    huellas = []
    while True:
        bloque = volcado.read(tam_fotograma)
        if not bloque:
            return huellas
        huellas.append(hashlib.md5(bloque).hexdigest())


def jm_escribe_en_rgb(croma, matriz):
    """Cierto si JM escribe el flujo en orden Cr, Y, Cb: 4:4:4 con `matrix_coefficients` 0 (GBR)."""
    return croma == CROMA_444 and matriz == MATRIZ_GBR


def reordenar_a_rgb_de_jm(fotograma):
    """Pasa un fotograma 4:4:4 de planos (Y, Cb, Cr) a (Cr, Y, Cb), el orden en que JM lo escribe.

    Los tres planos miden lo mismo (un tercio del fotograma), con 1 o 2 bytes por muestra. Un
    bloque que no se divide en tres (resto final truncado) se devuelve tal cual.
    """
    if len(fotograma) % 3:
        return fotograma
    plano = len(fotograma) // 3
    y, cb, cr = fotograma[:plano], fotograma[plano:2 * plano], fotograma[2 * plano:]
    return cr + y + cb


def huellas_en_dos_ordenes(volcado, tam_fotograma):
    """Huellas MD5 de cada fotograma en el orden del banco (Y, Cb, Cr) y en el de JM (Cr, Y, Cb)."""
    normal, rgb = [], []
    while True:
        bloque = volcado.read(tam_fotograma)
        if not bloque:
            return normal, rgb
        normal.append(hashlib.md5(bloque).hexdigest())
        rgb.append(hashlib.md5(reordenar_a_rgb_de_jm(bloque)).hexdigest())


def es_exacto(resultado):
    """Cierto si un resultado de `comparar_huellas` coincide del todo."""
    _, n_a, n_b, primera = resultado
    return primera is None and n_a == n_b


def orden_coincidente(resultado_normal, resultado_rgb):
    """Valor de la columna `orden`: cuál de los dos órdenes coincide del todo con JM.

    Los dos coinciden solo si Y, Cb y Cr son iguales en todos los fotogramas (Cr, Y, Cb = Y, Cb, Cr)."""
    normal, rgb = es_exacto(resultado_normal), es_exacto(resultado_rgb)
    if normal and rgb:
        return ORDEN_AMBOS
    if rgb:
        return ORDEN_JM_RGB
    return ORDEN_NORMAL if normal else ORDEN_NINGUNO


def huella_completa(volcado):
    """Huella MD5 de todo el volcado, para los flujos que cambian de geometría a mitad."""
    md5 = hashlib.md5()
    for bloque in iter(lambda: volcado.read(BLOQUE_LECTURA), b""):
        md5.update(bloque)
    return md5.hexdigest()


def comparar_huellas(salida, referencia):
    """Compara dos listas de huellas por fotograma, posición a posición.

    Devuelve `(iguales, fotogramas_salida, fotogramas_referencia, primera_diferencia)`, donde
    `primera_diferencia` es el índice del primer fotograma distinto o que solo existe en una de las
    dos listas, o `None` si coinciden del todo.
    """
    iguales = sum(a == b for a, b in zip(salida, referencia))
    primera = next((i for i, (a, b) in enumerate(itertools.zip_longest(salida, referencia)) if a != b), None)
    return iguales, len(salida), len(referencia), primera


def comparar_volcados(salida, referencia, tam_fotograma):
    """Compara dos volcados YUV fotograma a fotograma; mismo resultado que `comparar_huellas`."""
    return comparar_huellas(huellas_fotogramas(salida, tam_fotograma),
                            huellas_fotogramas(referencia, tam_fotograma))


def fila_de_comparacion(resultado, ancho, alto):
    """Campos del TSV para una decodificación correcta comparada fotograma a fotograma."""
    iguales, n_a, n_b, primera = resultado
    exacto = primera is None and n_a == n_b
    return dict(clase="EXACTO" if exacto else "DISTINTO", iguales=f"{iguales}/{n_b}",
                fotogramas_salida=str(n_a), fotogramas_referencia=str(n_b),
                primera_diferencia="-" if primera is None else str(primera),
                ancho=ancho, alto=alto, motivo="-", orden=ORDEN_NO_APLICA)


def fila_de_volcado_entero(igual, fotogramas, ancho, alto):
    """Campos del TSV cuando el flujo cambia de tamaño y solo se compara el volcado entero."""
    return dict(clase="EXACTO" if igual else "DISTINTO", fotogramas_salida=str(fotogramas),
                ancho=ancho, alto=alto, motivo="tamanos_variables")


def referencia_jm_de_fila(fila):
    """Convierte una fila de `conf/referencias-jm.tsv` en `ReferenciaJm`."""
    if fila["estado"] != "ok":
        return ReferenciaJm("error", None, False, (), fila["motivo"])
    geometria = Geometria(int(fila["ancho"]), int(fila["alto"]), int(fila["croma"]), int(fila["bits"]))
    return ReferenciaJm("ok", geometria, fila["variable"] == "si", tuple(fila["huellas"].split(",")), "-")


def fila_de_referencia_jm(nombre, ref):
    """Convierte una `ReferenciaJm` en fila de `conf/referencias-jm.tsv`."""
    if ref.estado != "ok":
        return dict(flujo=nombre, estado="error", ancho="-", alto="-", croma="-", bits="-",
                    variable="-", fotogramas="-", huellas="-", motivo=ref.motivo)
    g = ref.geometria
    return dict(flujo=nombre, estado="ok", ancho=g.ancho, alto=g.alto, croma=g.croma, bits=g.bits,
                variable="si" if ref.variable else "no",
                fotogramas="-" if ref.variable else len(ref.huellas), huellas=",".join(ref.huellas), motivo="-")


def resumen(filas):
    """Cuenta los flujos de cada clase, en el orden de `ORDEN_CLASES`."""
    cuenta = {c: 0 for c in ORDEN_CLASES}
    for fila in filas:
        cuenta[fila["clase"]] = cuenta.get(fila["clase"], 0) + 1
    return " ".join(f"{c}={n}" for c, n in cuenta.items())


# --- Entrada y salida --------------------------------------------------------------------------

def leer_tabla(ruta):
    """Lee un TSV con cabecera: lista de filas como diccionarios."""
    with open(ruta, encoding="utf-8") as f:
        cabecera = f.readline().rstrip("\n").split("\t")
        return [dict(zip(cabecera, l.rstrip("\n").split("\t"))) for l in f if l.strip()]


def escribir_tabla(filas, columnas, ruta):
    """Escribe un TSV ordenado por la primera columna, con fin de línea LF en todas las plataformas."""
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(columnas) + "\n")
        for fila in sorted(filas, key=lambda x: x[columnas[0]]):
            f.write("\t".join(str(fila[c]) for c in columnas) + "\n")


def escribir_tsv(filas, ruta):
    """Escribe el TSV de resultados."""
    escribir_tabla(filas, COLUMNAS, ruta)


def leer_tsv(ruta):
    """Lee un TSV de resultados: flujo -> fila (diccionario)."""
    return {fila["flujo"]: fila for fila in leer_tabla(ruta)}


def clase_de_linea(linea):
    """`(flujo, (perfil, formato, estructura, matrix_coefficients))` de una línea de `conf/clases.tsv`.

    Sin quinta columna (un `clases.tsv` anterior), `matrix_coefficients` vale el inferido.
    """
    campos = linea.rstrip("\n").split("\t")
    perfil, formato, estructura = (campos[1:4] + ["?"] * 3)[:3]
    matriz = int(campos[4]) if len(campos) > 4 else MATRIZ_NO_PRESENTE
    return campos[0], (perfil, formato, estructura, matriz)


def leer_clases():
    """Lee `conf/clases.tsv`: flujo -> (perfil, formato, estructura, matrix_coefficients)."""
    with open(CLASES, encoding="utf-8") as f:
        return dict(clase_de_linea(l) for l in f if l.strip())


def leer_emparejamientos():
    """Lee `conf/emparejamientos.tsv`: zip -> lista de `(miembro_flujo, miembro_referencia, nombre)`."""
    tabla = {}
    for fila in leer_tabla(EMPAREJAMIENTOS):
        ref = None if fila["miembro_referencia"] == "-" else fila["miembro_referencia"]
        tabla.setdefault(fila["zip"], []).append((fila["miembro_flujo"], ref, fila["flujo"]))
    return tabla


def leer_referencias_jm():
    """Lee `conf/referencias-jm.tsv`: flujo -> `ReferenciaJm`."""
    return {fila["flujo"]: referencia_jm_de_fila(fila) for fila in leer_tabla(REFERENCIAS_JM)}


def sha256_de(ruta):
    sha = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(BLOQUE_LECTURA), b""):
            sha.update(bloque)
    return sha.hexdigest()


def archivos_uit():
    """Rutas relativas (con `/`) de todos los archivos de la carpeta de la UIT."""
    rutas = []
    for raiz, _, nombres in os.walk(UIT):
        for n in nombres:
            rutas.append(os.path.relpath(os.path.join(raiz, n), UIT).replace(os.sep, "/"))
    return rutas


def verificar_huellas():
    """Comprueba la carpeta de la UIT contra `conf/huellas-uit.tsv`; lanza `ErrorFuentes` si no cuadra."""
    esperadas = {fila["ruta"]: fila["sha256"] for fila in leer_tabla(HUELLAS_UIT)}
    medidas = {ruta: sha256_de(os.path.join(UIT, ruta)) for ruta in archivos_uit()}
    problemas = problemas_de_huellas(esperadas, medidas)
    if problemas:
        raise ErrorFuentes("la batería de la UIT no cuadra con conf/huellas-uit.tsv: " + "; ".join(problemas))


def enumerar_flujos():
    """Todos los flujos de las dos fuentes, tras comprobar huellas, emparejamientos y nombres."""
    verificar_huellas()
    emparejamientos = leer_emparejamientos()
    zips = sorted(glob.glob(os.path.join(ZIPS, "*.zip"))) + sorted(glob.glob(os.path.join(UIT, "*", "*.zip")))
    flujos = []
    for ruta in zips:
        with zipfile.ZipFile(ruta) as zf:
            flujos += flujos_de_zip(ruta, zf.namelist(), emparejamientos)
    for ruta in sorted(glob.glob(os.path.join(UIT, "*", "*"))):
        if ruta.lower().endswith(EXT_FLUJO_SUELTO):
            flujos.append(Flujo(os.path.splitext(os.path.basename(ruta))[0], ruta, None, None))
    repetidos = nombres_repetidos(flujos)
    if repetidos:
        raise ErrorFuentes("nombres de flujo repetidos: " + ", ".join(repetidos))
    return flujos


def extraer(flujo, directorio):
    """Deja el flujo (y su YUV, si lo hay) en `directorio`; devuelve `(ruta_flujo, ruta_yuv o None)`."""
    if flujo.miembro_flujo is None:
        return flujo.contenedor, None
    with zipfile.ZipFile(flujo.contenedor) as zf:
        ruta_flujo = zf.extract(flujo.miembro_flujo, directorio)
        ruta_yuv = zf.extract(flujo.miembro_referencia, directorio) if flujo.miembro_referencia else None
    return ruta_flujo, ruta_yuv


def leer_flujo(flujo):
    """Bytes del flujo, sin extraerlo a disco."""
    if flujo.miembro_flujo is None:
        with open(flujo.contenedor, "rb") as f:
            return f.read()
    with zipfile.ZipFile(flujo.contenedor) as zf:
        return zf.read(flujo.miembro_flujo)


def directorio_propio(dir_trabajo, flujo):
    propio = os.path.join(dir_trabajo, flujo.nombre.replace("/", "_"))
    os.makedirs(propio)
    return propio


def en_paralelo(funcion, elementos):
    """Aplica `funcion(elemento, dir_trabajo)` en hilos, con un directorio temporal común que se borra."""
    os.makedirs(TEMPORALES, exist_ok=True)
    dir_trabajo = tempfile.mkdtemp(prefix="conformidad-", dir=TEMPORALES)
    try:
        with concurrent.futures.ThreadPoolExecutor(HILOS) as ex:
            return list(ex.map(lambda e: funcion(e, dir_trabajo), elementos))
    finally:
        shutil.rmtree(dir_trabajo, ignore_errors=True)


def ejecutar_banco(flujo, volcado):
    """Ejecuta el banco y devuelve `(código, campos de la línea RESULTADO o None, motivo)`."""
    try:
        proc = subprocess.run([BANCO, "decodificar", MODO, flujo, volcado], capture_output=True,
                              text=True, timeout=TOPE_SEGUNDOS)
    except subprocess.TimeoutExpired:
        return None, None, f"tope_de_{TOPE_SEGUNDOS}_s"
    linea = next((l for l in proc.stdout.splitlines() if l.startswith("RESULTADO ")), None)
    if proc.returncode != 0 or linea is None:
        ultima = (proc.stderr.strip().splitlines() or ["sin_salida"])[-1]
        return proc.returncode, None, "_".join(ultima.split())[:200]
    partes = linea.split()
    campos = dict(p.split("=", 1) for p in partes[3:] if "=" in p)
    campos["estado"] = partes[2]
    return 0, campos, campos.get("motivo", "")


def comparar_con_referencia(campos, abrir_volcado, abrir_yuv, ref, matriz=MATRIZ_NO_PRESENTE):
    """Clasifica una decodificación correcta frente al YUV de la UIT o, si no lo hay, frente a JM.

    `abrir_volcado` y `abrir_yuv` devuelven un archivo binario abierto (gestor de contexto);
    `abrir_yuv` es `None` si el flujo no trae YUV. El tamaño de fotograma sale de la geometría de
    JM (`ref`), nunca de dividir el volcado del banco entre los fotogramas que dice haber escrito.

    `matriz` es el `matrix_coefficients` del SPS. En 4:4:4 con 0 (GBR), JM escribe los planos en
    orden Cr, Y, Cb: la clase sale de comparar la salida del banco reordenada así, y la columna
    `orden` dice también si coincide en el orden normal (solo si los tres planos son iguales).
    """
    fotogramas = int(campos["fotogramas"])
    ancho, alto = campos["ancho"], campos["alto"]
    if fotogramas == 0:
        return dict(clase="DISTINTO", fotogramas_salida="0", ancho=ancho, alto=alto, motivo="sin_fotogramas")
    if abrir_yuv is None and ref.estado != "ok":
        return dict(clase="SIN_REFERENCIA", fotogramas_salida=str(fotogramas), ancho=ancho, alto=alto,
                    motivo=f"jm_{ref.motivo}")
    # Si el flujo cambia de tamaño a mitad, la comparación por fotogramas no tiene sentido y se
    # compara el volcado entero.
    if campos.get("tamanos_variables") == "true" or ref.variable:
        with abrir_volcado() as a:
            if abrir_yuv is None:
                igual = huella_completa(a) == ref.huellas[0]
            else:
                with abrir_yuv() as b:
                    igual = huella_completa(a) == huella_completa(b)
        return fila_de_volcado_entero(igual, fotogramas, ancho, alto)
    tam = bytes_fotograma(ref.geometria)
    if abrir_yuv is None and jm_escribe_en_rgb(ref.geometria.croma, matriz):
        with abrir_volcado() as a:
            normal, rgb = huellas_en_dos_ordenes(a, tam)
        resultado_rgb = comparar_huellas(rgb, list(ref.huellas))
        fila = fila_de_comparacion(resultado_rgb, ancho, alto)
        fila["orden"] = orden_coincidente(comparar_huellas(normal, list(ref.huellas)), resultado_rgb)
        return fila
    with abrir_volcado() as a:
        salida = huellas_fotogramas(a, tam)
    if abrir_yuv is None:
        referencia = list(ref.huellas)
    else:
        with abrir_yuv() as b:
            referencia = huellas_fotogramas(b, tam)
    return fila_de_comparacion(comparar_huellas(salida, referencia), ancho, alto)


class Presupuesto:
    """Reparte `total` unidades entre hilos: `tomar(n)` espera hasta que caben `n` (como mucho
    `total`, para que una petición mayor que todo el presupuesto pueda entrar sola)."""

    def __init__(self, total):
        self.total = total
        self.usado = 0
        self.condicion = threading.Condition()

    def tomar(self, n):
        n = min(n, self.total)
        with self.condicion:
            self.condicion.wait_for(lambda: self.usado + n <= self.total)
            self.usado += n
        return n

    def soltar(self, n):
        with self.condicion:
            self.usado -= n
            self.condicion.notify_all()


PRESUPUESTO_MEMORIA = Presupuesto(MEMORIA_MB * BYTES_POR_MB)


def bytes_de_salida(referencia):
    """Bytes que el banco tendrá en memoria al volcar el flujo, según JM: fotogramas por tamaño de
    fotograma. 0 si JM no dio geometría o el flujo cambia de tamaño (una sola huella)."""
    if referencia is None or referencia.geometria is None or referencia.variable:
        return 0
    return len(referencia.huellas) * bytes_fotograma(referencia.geometria)


def medir_flujo(flujo, clases, referencias, dir_trabajo):
    """Decodifica un flujo de la batería y devuelve su fila del TSV como diccionario."""
    perfil, formato, estructura, matriz = clases.get(flujo.nombre, ("?", "?", "?", MATRIZ_NO_PRESENTE))
    fila = dict.fromkeys(COLUMNAS, "-")
    fila.update(flujo=flujo.nombre, perfil=perfil, formato=formato, estructura=estructura)
    propio = directorio_propio(dir_trabajo, flujo)
    try:
        ruta_flujo, ruta_yuv = extraer(flujo, propio)
        volcado = os.path.join(propio, "salida.yuv")
        reservado = PRESUPUESTO_MEMORIA.tomar(bytes_de_salida(referencias.get(flujo.nombre)))
        try:
            codigo, campos, motivo = ejecutar_banco(ruta_flujo, volcado)
        finally:
            PRESUPUESTO_MEMORIA.soltar(reservado)
        if campos is None:
            fila.update(clase="CAE", motivo=f"codigo={codigo}_{motivo}")
        elif campos["estado"] != "ok":
            fila.update(clase="RECHAZA", motivo=motivo)
        else:
            abrir_yuv = (lambda: open(ruta_yuv, "rb")) if ruta_yuv else None
            fila.update(comparar_con_referencia(campos, lambda: open(volcado, "rb"), abrir_yuv,
                                                referencias[flujo.nombre], matriz))
    finally:
        shutil.rmtree(propio, ignore_errors=True)
    return fila


def referencias_completas(flujos, referencias):
    """Lanza `ErrorFuentes` si a algún flujo le falta su fila de JM, o si un flujo con YUV de la UIT
    no tiene geometría de JM (sin ella no hay tamaño de fotograma)."""
    sin_fila = [f.nombre for f in flujos if f.nombre not in referencias]
    sin_geometria = [f.nombre for f in flujos if f.miembro_referencia and f.nombre in referencias
                     and referencias[f.nombre].estado != "ok"]
    if sin_fila or sin_geometria:
        raise ErrorFuentes(f"conf/referencias-jm.tsv incompleto: sin fila {sin_fila}, sin geometría {sin_geometria}")


def comprobar_oraculo_jm(flujos):
    """Lanza `ErrorFuentes` si un flujo sin YUV de la UIT es Extended o trae cortes SP/SI."""
    datos = []
    for f in flujos:
        if f.miembro_referencia:
            continue
        bytes_flujo = leer_flujo(f)
        try:
            datos.append((f.nombre, primer_sps(bytes_flujo).profile_idc, tiene_cortes_sp_si(bytes_flujo)))
        except ErrorSps as error:
            raise ErrorFuentes(f"{f.nombre}: sin YUV de la UIT y sin SPS legible ({error})") from error
    fuera = fuera_del_oraculo_jm(datos)
    if fuera:
        raise ErrorFuentes("flujos sin YUV de la UIT que JM no puede juzgar (Extended o SP/SI): " + ", ".join(fuera))


def medir(salida):
    if not os.path.exists(BANCO):
        sys.exit(f"No existe el banco: {BANCO}. Compila con `cargo build --release`.")
    flujos = enumerar_flujos()
    comprobar_oraculo_jm(flujos)
    referencias = leer_referencias_jm()
    referencias_completas(flujos, referencias)
    clases = leer_clases()
    filas = en_paralelo(lambda f, d: medir_flujo(f, clases, referencias, d), flujos)
    escribir_tsv(filas, salida)
    print(f"FLUJOS {len(filas)} {resumen(filas)}")


def comparar(base, nuevo):
    """Puerta: código 1 si algún flujo de la base falta en el nuevo o pasa a una clase peor."""
    a, b = leer_tsv(base), leer_tsv(nuevo)
    peor = mejor = 0
    for flujo in sorted(a):
        clase_a = a[flujo]["clase"]
        clase_b = b[flujo]["clase"] if flujo in b else "FALTA"
        rango_b = ORDEN_CLASES.index(clase_b) if clase_b in ORDEN_CLASES else len(ORDEN_CLASES)
        if rango_b > ORDEN_CLASES.index(clase_a):
            peor += 1
            print(f"EMPEORA {flujo} {clase_a} -> {clase_b}")
        elif rango_b < ORDEN_CLASES.index(clase_a):
            mejor += 1
            print(f"MEJORA {flujo} {clase_a} -> {clase_b}")
    print(f"BASE {resumen(a.values())}")
    print(f"NUEVO {resumen(b.values())}")
    print(f"EMPEORAN {peor} MEJORAN {mejor}")
    sys.exit(1 if peor else 0)


def referencia_de_jm(flujo, ldecod, configuracion, dir_trabajo):
    """Decodifica un flujo con JM y devuelve su `ReferenciaJm`."""
    propio = directorio_propio(dir_trabajo, flujo)
    try:
        ruta_flujo, _ = extraer(flujo, propio)
        volcado, geometrias = ejecutar_jm(ldecod, configuracion, os.path.abspath(ruta_flujo), propio, TOPE_SEGUNDOS)
        with open(volcado, "rb") as f:
            if len(geometrias) > 1:
                return ReferenciaJm("ok", geometrias[0], True, (huella_completa(f),), "-")
            return ReferenciaJm("ok", geometrias[0], False, tuple(huellas_fotogramas(f, bytes_fotograma(geometrias[0]))), "-")
    except ErrorJm as error:
        return ReferenciaJm("error", None, False, (), str(error))
    finally:
        shutil.rmtree(propio, ignore_errors=True)


def referencias_jm(ldecod, configuracion, salida):
    flujos = enumerar_flujos()
    ldecod, configuracion = os.path.abspath(ldecod), os.path.abspath(configuracion)
    refs = en_paralelo(lambda f, d: referencia_de_jm(f, ldecod, configuracion, d), flujos)
    escribir_tabla([fila_de_referencia_jm(f.nombre, r) for f, r in zip(flujos, refs)], COLUMNAS_JM, salida)
    errores = sum(r.estado != "ok" for r in refs)
    print(f"REFERENCIAS_JM {len(refs)} OK={len(refs) - errores} ERROR={errores}")


def calibrar_flujo(flujo, ref, dir_trabajo):
    """Compara las huellas de JM con las del YUV de la UIT de un flujo; devuelve `(iguales, total, texto)`."""
    if ref.estado != "ok":
        return 0, 1, f"JM_ERROR {flujo.nombre} {ref.motivo}"
    propio = directorio_propio(dir_trabajo, flujo)
    try:
        _, ruta_yuv = extraer(flujo, propio)
        with open(ruta_yuv, "rb") as f:
            uit = (huella_completa(f),) if ref.variable else tuple(huellas_fotogramas(f, bytes_fotograma(ref.geometria)))
    finally:
        shutil.rmtree(propio, ignore_errors=True)
    iguales, n_jm, n_uit, primera = comparar_huellas(list(ref.huellas), list(uit))
    estado = "IGUAL" if primera is None and n_jm == n_uit else "DISTINTO"
    return iguales, max(n_jm, n_uit), f"{estado} {flujo.nombre} {iguales}/{n_uit} jm={n_jm} primera={primera}"


def calibrar():
    """Calibración del oráculo JM: en todo flujo con YUV de la UIT, JM debe dar las mismas huellas,
    salvo en los desacuerdos conocidos de `conf/desacuerdos-jm.tsv`, que tienen que ser exactamente
    los flujos distintos (ni uno más, ni uno menos)."""
    flujos = [f for f in enumerar_flujos() if f.miembro_referencia]
    referencias = leer_referencias_jm()
    referencias_completas(flujos, referencias)
    conocidos = {fila["flujo"]: fila["motivo"] for fila in leer_tabla(DESACUERDOS_JM)}
    resultados = en_paralelo(lambda f, d: calibrar_flujo(f, referencias[f.nombre], d), flujos)
    distintos = []
    for (_, _, texto), flujo in zip(resultados, flujos):
        print(texto)
        if not texto.startswith("IGUAL"):
            distintos.append(flujo.nombre)
    for nombre in sorted(set(distintos) & set(conocidos)):
        print(f"DESACUERDO_CONOCIDO {nombre} {conocidos[nombre]}")
    inesperados, ausentes = veredicto_calibracion(distintos, conocidos)
    for nombre in inesperados:
        print(f"DESACUERDO_INESPERADO {nombre}")
    for nombre in ausentes:
        print(f"DESACUERDO_LISTADO_QUE_YA_NO_DIFIERE {nombre}")
    fotogramas = sum(r[1] for r in resultados)
    iguales = sum(r[0] for r in resultados)
    print(f"CALIBRADOS {len(resultados)} IGUALES={len(resultados) - len(distintos)} DISTINTOS={len(distintos)} "
          f"CONOCIDOS={len(conocidos)} INESPERADOS={len(inesperados)} AUSENTES={len(ausentes)} "
          f"FOTOGRAMAS {iguales}/{fotogramas}")
    sys.exit(1 if inesperados or ausentes else 0)


def clase_sps(flujo):
    """`(flujo, perfil, formato, estructura, matrix_coefficients)` de un flujo, leídos de su primer SPS.

    Lanza `ErrorFuentes` si el SPS no se puede leer: `conf/clases.tsv` no admite valores desconocidos.
    """
    try:
        sps = primer_sps(leer_flujo(flujo))
    except ErrorSps as error:
        raise ErrorFuentes(f"{flujo.nombre}: SPS ilegible ({error})") from error
    return flujo.nombre, sps.perfil(), sps.formato(), sps.estructura(), str(sps.matrix_coefficients)


def clases(salida):
    """Escribe `conf/clases.tsv`: sin cabecera, una fila por flujo, ordenada, con cinco columnas
    (flujo, perfil, formato, estructura, matrix_coefficients), todas leídas del SPS; la última es
    la de la VUI o, si no viene, la inferida (2). Es la única fuente de ese archivo."""
    filas = sorted(clase_sps(f) for f in enumerar_flujos())
    with open(salida, "w", encoding="utf-8", newline="\n") as f:
        for fila in filas:
            f.write("\t".join(fila) + "\n")
    print(f"CLASES {len(filas)}")


def descargar():
    """Baja de la UIT los archivos de `conf/huellas-uit.tsv` que falten y comprueba su huella."""
    for fila in leer_tabla(HUELLAS_UIT):
        destino = os.path.join(UIT, fila["ruta"])
        if os.path.exists(destino):
            continue
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        parcial = destino + ".parcial"
        with urllib.request.urlopen(fila["url"]) as r, open(parcial, "wb") as f:
            shutil.copyfileobj(r, f, BLOQUE_LECTURA)
        if sha256_de(parcial) != fila["sha256"]:
            os.remove(parcial)
            sys.exit(f"Huella distinta al descargar {fila['url']}")
        os.replace(parcial, destino)
        print(f"DESCARGADO {fila['ruta']}")
    verificar_huellas()
    print("BATERIA_UIT completa y con las huellas de conf/huellas-uit.tsv")


# --- Autoprueba --------------------------------------------------------------------------------

def autoprueba():
    """Casos de resultado conocido para la lógica pura de este guion y de sus dos módulos."""
    from conformidad_sps import leer_sps
    tam = 6
    ref = bytes(range(tam * 3))
    casos = []

    def caso(nombre, obtenido, esperado):
        casos.append((nombre, obtenido, esperado))

    for nombre, salida, esperado in [
        ("igual", ref, (3, 3, 3, None)),
        ("byte cambiado en el fotograma 1", ref[:7] + b"\xff" + ref[8:], (2, 3, 3, 1)),
        ("un fotograma de menos", ref[:tam * 2], (2, 2, 3, 2)),
        ("un fotograma de más", ref + ref[:tam], (3, 4, 3, 3)),
        ("resto truncado", ref[:tam * 2 + 1], (2, 3, 3, 2)),
    ]:
        caso(nombre, comparar_volcados(io.BytesIO(salida), io.BytesIO(ref), tam), esperado)
    caso("elección de referencia", elegir_miembros(["x/", "A.jsv", "A.yuv", "A_nogray.yuv", "A-readme.txt"]),
         ("A.jsv", "A_nogray.yuv"))
    # (e) El tamaño de fotograma sale de la geometría de JM y no del volcado. Referencia 4:2:0 de
    # 2x2 (6 bytes por fotograma, 4 fotogramas); el banco dice haber escrito 3 fotogramas en 24
    # bytes (como si fueran 4:2:2, 8 bytes) y solo el último bloque de 6 bytes es distinto. Con la
    # geometría: 3 de 4 iguales y primera diferencia en el 3. Dividiendo el volcado entre 3
    # saldría 2 de 3 y primera diferencia en el 2.
    g420 = Geometria(2, 2, 1, 8)
    ref420 = bytes(range(24))
    sal = ref420[:18] + bytes(6)
    fila_e = comparar_con_referencia(dict(fotogramas="3", ancho="2", alto="2"), lambda: io.BytesIO(sal),
                                     lambda: io.BytesIO(ref420), ReferenciaJm("ok", g420, False, (), "-"))
    caso("tamaño de fotograma de la geometría, no del volcado",
         (fila_e["clase"], fila_e["iguales"], fila_e["fotogramas_salida"], fila_e["primera_diferencia"]),
         ("DISTINTO", "3/4", "4", "3"))
    caso("flujo sin YUV comparado con las huellas de JM",
         comparar_con_referencia(dict(fotogramas="4", ancho="2", alto="2"), lambda: io.BytesIO(ref420), None,
                                 ReferenciaJm("ok", g420, False, tuple(huellas_fotogramas(io.BytesIO(ref420), 6)),
                                              "-"))["clase"], "EXACTO")
    caso("(n) Extended o SP/SI sin YUV fuera del oráculo JM",
         fuera_del_oraculo_jm([("A", 100, False), ("B", 88, False), ("C", 77, True)]), ["B", "C"])
    caso("(o) desacuerdos exactamente los conocidos", veredicto_calibracion(["X", "Y"], ["Y", "X"]), ([], []))
    caso("(o) un desacuerdo de más", veredicto_calibracion(["X", "Y", "Z"], ["X", "Y"]), (["Z"], []))
    caso("(o) un desacuerdo listado que ya no difiere", veredicto_calibracion(["X"], ["X", "Y"]), ([], ["Y"]))
    # Corte SP: NAL tipo 1 (0x01), first_mb_in_slice 0 ("1"), slice_type 3 ("00100").
    caso("corte SP detectado", tiene_cortes_sp_si(b"\x00\x00\x01\x01" + bits_a_bytes("1" "00100")), True)
    # Corte P: slice_type 5 ("00110"), que módulo 5 es 0.
    caso("corte P no es SP/SI", tiene_cortes_sp_si(b"\x00\x00\x01\x01" + bits_a_bytes("1" "00110")), False)
    caso("bytes 4:2:0 8 bits", bytes_fotograma(Geometria(352, 288, 1, 8)), 152064)
    caso("bytes 4:2:2 8 bits", bytes_fotograma(Geometria(352, 288, 2, 8)), 202752)
    caso("bytes 4:2:0 10 bits", bytes_fotograma(Geometria(1280, 720, 1, 10)), 2764800)
    caso("bytes 4:4:4 14 bits", bytes_fotograma(Geometria(1920, 1080, 3, 14)), 12441600)
    caso("bytes 4:0:0 escrito como 4:2:0", bytes_fotograma(Geometria(960, 544, 0, 8)), 783360)
    texto_jm = ("Image Format : 1920x1080 (1920x1088)\nColor Format : 4:2:2 (10:10:10)\n"
                "Image Format : 1920x1080 (1920x1088)\nColor Format : 4:2:2 (10:10:10)\n")
    caso("geometría de JM", leer_geometria(texto_jm), [Geometria(1920, 1080, 2, 10)])
    caso("geometría de JM que cambia", len(leer_geometria(texto_jm + "Image Format : 352x288 (352x288)\n"
                                                         "Color Format : 4:2:0 (8:8:8)\n")), 2)
    caso("huella sha256 distinta", problemas_de_huellas({"a": "1", "b": "2"}, {"a": "1", "b": "3"}),
         ["HUELLA_DISTINTA b"])
    caso("archivo que falta y archivo sin registrar", problemas_de_huellas({"a": "1"}, {"c": "1"}),
         ["FALTA a", "NO_REGISTRADO c"])
    caso("nombre repetido", nombres_repetidos([Flujo("X", "1", None, None), Flujo("Y", "2", None, None),
                                               Flujo("X", "3", None, None)]), ["X"])
    caso("zip de un flujo sin YUV (un .bits dentro no cuenta como flujo)", flujos_de_zip("d/B.zip", ["B.bits", "B.264"], {}),
         [Flujo("B", "d/B.zip", "B.264", None)])
    varios = ["Z/a.264", "Z/b.264patched", "Z/b.yuv"]
    try:
        flujos_de_zip("d/Z.zip", varios, {})
        caso("zip con varios flujos sin emparejar", "sin error", "ErrorFuentes")
    except ErrorFuentes:
        caso("zip con varios flujos sin emparejar", "ErrorFuentes", "ErrorFuentes")
    caso("zip con varios flujos emparejado",
         flujos_de_zip("d/Z.zip", varios, {"Z": [("Z/a.264", None, "Z"), ("Z/b.264patched", "Z/b.yuv", "Z/b")]}),
         [Flujo("Z", "d/Z.zip", "Z/a.264", None), Flujo("Z/b", "d/Z.zip", "Z/b.264patched", "Z/b.yuv")])
    ida = ReferenciaJm("ok", Geometria(4, 2, 0, 8), False, ("aa", "bb"), "-")
    caso("ida y vuelta de referencias-jm", referencia_jm_de_fila(
        {k: str(v) for k, v in fila_de_referencia_jm("F", ida).items()}), ida)
    # SPS sintéticos (UIT-T H.264, cláusula 7.3.2.1.1). High 4:2:2 Intra, 10 bits, entrelazado:
    # profile 122, constraint_set3=1 (0x10), level 40, sps_id 0 (1), chroma 2 (011), bits luma y
    # croma +2 (011 011), qpprime 0, sin matrices 0, log2_max_frame_num 0 (1), poc tipo 0 (1),
    # lsb 0 (1), refs 0 (1), gaps 0, ancho 0 (1), alto 0 (1), frame_mbs_only 0.
    caso("SPS High 4:2:2 Intra 10 bits entrelazado", (lambda s: (s.perfil(), s.formato(), s.estructura()))(
        leer_sps(bytes([122, 0x10, 40]) + bits_a_bytes("1" "011" "011" "011" "0" "0" "1" "1" "1" "1" "0" "1" "1" "0"))),
        ("High 4:2:2 Intra", "yuv422p10", "entrelazado"))
    # Constrained Baseline progresivo: profile 66, constraint_set1=1 (0x40), sin campos de croma.
    caso("SPS Constrained Baseline progresivo", (lambda s: (s.perfil(), s.formato(), s.estructura()))(
        leer_sps(bytes([66, 0x40, 30]) + bits_a_bytes("1" "1" "1" "1" "1" "0" "1" "1" "1"))),
        ("Constrained Baseline", "yuv420p", "progresivo"))
    # Presupuesto de memoria: una petición mayor que el total entra sola, y otra espera a que salga.
    pres = Presupuesto(10)
    grande = pres.tomar(25)
    hilo = threading.Thread(target=lambda: pres.soltar(pres.tomar(1)))
    hilo.start()
    hilo.join(0.2)
    esperaba = hilo.is_alive()
    pres.soltar(grande)
    hilo.join(5)
    caso("presupuesto: lo mayor que el total entra solo y bloquea a otro", (grande, esperaba, hilo.is_alive(), pres.usado),
         (10, True, False, 0))
    caso("bytes de salida: 4 fotogramas 4:2:0 de 2x2", bytes_de_salida(ReferenciaJm("ok", g420, False, ("a",) * 4, "-")), 24)
    caso("bytes de salida: sin geometría", bytes_de_salida(ReferenciaJm("error", None, False, (), "x")), 0)
    # Orden RGB de JM. Fotograma 4:4:4 de 2x1 a 8 bits: Y = (1, 2), Cb = (3, 4), Cr = (5, 6).
    caso("reordenar 4:4:4 de 8 bits a Cr, Y, Cb", reordenar_a_rgb_de_jm(bytes([1, 2, 3, 4, 5, 6])),
         bytes([5, 6, 1, 2, 3, 4]))
    # A 16 bits (2 bytes por muestra, 1x1): cada plano son dos bytes y se mueven juntos.
    caso("reordenar 4:4:4 de 16 bits a Cr, Y, Cb", reordenar_a_rgb_de_jm(bytes([6, 5, 4, 3, 2, 1])),
         bytes([2, 1, 6, 5, 4, 3]))
    caso("solo 4:4:4 con matrix_coefficients 0 se reordena",
         [jm_escribe_en_rgb(c, m) for c, m in ((3, 0), (3, 1), (3, 2), (1, 0), (2, 0), (0, 0))],
         [True, False, False, False, False, False])
    g444 = Geometria(2, 1, 3, 8)
    yuv = bytes([10, 11, 20, 21, 30, 31]) * 2
    rgb_jm = tuple(huellas_fotogramas(io.BytesIO(reordenar_a_rgb_de_jm(yuv[:6]) * 2), 6))
    fila_rgb = comparar_con_referencia(dict(fotogramas="2", ancho="2", alto="1"), lambda: io.BytesIO(yuv), None,
                                       ReferenciaJm("ok", g444, False, rgb_jm, "-"), MATRIZ_GBR)
    caso("4:4:4 GBR: coincide reordenado y se dice", (fila_rgb["clase"], fila_rgb["orden"]),
         ("EXACTO", ORDEN_JM_RGB))
    normal_jm = tuple(huellas_fotogramas(io.BytesIO(yuv), 6))
    fila_mal = comparar_con_referencia(dict(fotogramas="2", ancho="2", alto="1"), lambda: io.BytesIO(yuv), None,
                                       ReferenciaJm("ok", g444, False, normal_jm, "-"), MATRIZ_GBR)
    caso("4:4:4 GBR: coincidir solo sin reordenar es DISTINTO", (fila_mal["clase"], fila_mal["orden"]),
         ("DISTINTO", ORDEN_NORMAL))
    # Los dos órdenes coinciden solo si los tres planos son iguales; con Cb = Cr pero Y distinto, no.
    tres_iguales = bytes([7, 8, 7, 8, 7, 8])
    fila_ambos = comparar_con_referencia(
        dict(fotogramas="1", ancho="2", alto="1"), lambda: io.BytesIO(tres_iguales), None,
        ReferenciaJm("ok", g444, False, tuple(huellas_fotogramas(io.BytesIO(tres_iguales), 6)), "-"), MATRIZ_GBR)
    caso("4:4:4 GBR con Y = Cb = Cr: coinciden los dos órdenes", (fila_ambos["clase"], fila_ambos["orden"]),
         ("EXACTO", ORDEN_AMBOS))
    cb_igual_cr = bytes([1, 2, 9, 9, 9, 9])
    caso("4:4:4 GBR con Cb = Cr e Y distinto: solo el orden de JM",
         comparar_con_referencia(
             dict(fotogramas="1", ancho="2", alto="1"), lambda: io.BytesIO(cb_igual_cr), None,
             ReferenciaJm("ok", g444, False, tuple(huellas_fotogramas(io.BytesIO(reordenar_a_rgb_de_jm(cb_igual_cr)), 6)),
                          "-"), MATRIZ_GBR)["orden"], ORDEN_JM_RGB)
    fila_bt = comparar_con_referencia(dict(fotogramas="2", ancho="2", alto="1"), lambda: io.BytesIO(yuv), None,
                                      ReferenciaJm("ok", g444, False, normal_jm, "-"), 1)
    caso("4:4:4 con matrix_coefficients 1: sin reordenar", (fila_bt["clase"], fila_bt["orden"]),
         ("EXACTO", ORDEN_NO_APLICA))
    caso("4:2:0 con matrix_coefficients 0: sin reordenar",
         comparar_con_referencia(dict(fotogramas="4", ancho="2", alto="2"), lambda: io.BytesIO(ref420), None,
                                 ReferenciaJm("ok", g420, False, tuple(huellas_fotogramas(io.BytesIO(ref420), 6)),
                                              "-"), MATRIZ_GBR)["orden"], ORDEN_NO_APLICA)
    caso("4:4:4 GBR con YUV de la UIT: sin reordenar",
         comparar_con_referencia(dict(fotogramas="2", ancho="2", alto="1"), lambda: io.BytesIO(yuv),
                                 lambda: io.BytesIO(yuv), ReferenciaJm("ok", g444, False, (), "-"),
                                 MATRIZ_GBR)["orden"], ORDEN_NO_APLICA)
    # SPS 4:4:4 progresivo con VUI y matrix_coefficients 0: profile 244, level 40, sps_id 0 (1),
    # chroma 3 (00100), separate_colour_plane 0, bits +0 +0 (1 1), qpprime 0, sin matrices 0,
    # log2_max_frame_num 0 (1), poc tipo 0 (1), lsb 0 (1), refs 0 (1), gaps 0, ancho 0 (1),
    # alto 0 (1), frame_mbs_only 1, direct_8x8 1, sin recorte 0, VUI 1: aspecto 0, overscan 0,
    # video_signal_type 1, video_format 5 (101), full_range 0, colour_description 1, primarias 1,
    # transferencia 1, matriz 0.
    vui = "0" "0" "1" "101" "0" "1" + format(1, "08b") + format(1, "08b") + format(0, "08b")
    caso("SPS con VUI: matrix_coefficients 0", leer_sps(bytes([244, 0, 40]) + bits_a_bytes(
        "1" "00100" "0" "1" "1" "0" "0" "1" "1" "1" "1" "0" "1" "1" "1" "1" "0" "1" + vui)).matrix_coefficients, 0)
    # Igual, con recorte y aspecto Extended_SAR (255, 16 + 16 bits) y matriz 6.
    vui_sar = "1" + format(255, "08b") + format(4, "016b") + format(3, "016b") + "0" "1" "101" "0" "1" + \
        format(1, "08b") + format(1, "08b") + format(6, "08b")
    caso("SPS con recorte, Extended_SAR y matrix_coefficients 6", leer_sps(bytes([244, 0, 40]) + bits_a_bytes(
        "1" "00100" "0" "1" "1" "0" "0" "1" "1" "1" "1" "0" "1" "1" "1" "1" "1" "1" "1" "1" "010" "1" + vui_sar)
        ).matrix_coefficients, 6)
    caso("SPS sin VUI: matrix_coefficients inferido 2", leer_sps(bytes([244, 0, 40]) + bits_a_bytes(
        "1" "00100" "0" "1" "1" "0" "0" "1" "1" "1" "1" "0" "1" "1" "1" "1" "0" "0")).matrix_coefficients,
         MATRIZ_NO_PRESENTE)
    caso("línea de clases.tsv con matriz", clase_de_linea("F\tHigh 4:4:4\tyuv444p\tprogresivo\t0\n"),
         ("F", ("High 4:4:4", "yuv444p", "progresivo", 0)))
    caso("línea de clases.tsv sin matriz (formato anterior)", clase_de_linea("F\tHigh\tyuv420p\tprogresivo\n"),
         ("F", ("High", "yuv420p", "progresivo", MATRIZ_NO_PRESENTE)))
    fallos = 0
    for nombre, obtenido, esperado in casos:
        bien = obtenido == esperado
        fallos += not bien
        print(f"{'OK ' if bien else 'MAL'} {nombre}: {obtenido}")
    print(f"AUTOPRUEBA {len(casos) - fallos}/{len(casos)}")
    sys.exit(1 if fallos else 0)


def bits_a_bytes(bits):
    """Cadena de bits a bytes, rellenando con el bit de parada de RBSP y ceros (UIT-T H.264, cláusula 7.3.2.11)."""
    bits += "1"
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))


def main():
    orden = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if orden == "medir" and len(sys.argv) == 3:
            medir(sys.argv[2])
        elif orden == "comparar" and len(sys.argv) == 4:
            comparar(sys.argv[2], sys.argv[3])
        elif orden == "referencias-jm" and len(sys.argv) == 5:
            referencias_jm(sys.argv[2], sys.argv[3], sys.argv[4])
        elif orden == "calibrar" and len(sys.argv) == 2:
            calibrar()
        elif orden == "clases" and len(sys.argv) == 3:
            clases(sys.argv[2])
        elif orden == "descargar" and len(sys.argv) == 2:
            descargar()
        elif orden == "autoprueba":
            autoprueba()
        else:
            sys.exit(__doc__)
    except ErrorFuentes as error:
        sys.exit(f"ERROR_FUENTES {error}")


if __name__ == "__main__":
    main()
