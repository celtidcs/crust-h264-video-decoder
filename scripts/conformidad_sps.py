"""Lectura mínima del primer conjunto de parámetros de secuencia (SPS) de un flujo H.264.

Sirve a `conformidad.py` para clasificar los flujos de la batería de la UIT por perfil, formato de
muestreo y estructura (progresiva o entrelazada) sin herramientas externas. Solo lee los campos
del SPS que están antes de `frame_mbs_only_flag` (UIT-T H.264, cláusula 7.3.2.1.1); el resto se ignora.

Todo es lógica pura sobre bytes: no toca disco ni procesos.
"""
from dataclasses import dataclass

# Tipo de unidad NAL del SPS (UIT-T H.264, tabla 7-1).
NAL_SPS = 7
# Unidades NAL que empiezan por una cabecera de corte: corte no IDR (1), partición A (2) e IDR (5).
NAL_CON_CABECERA_DE_CORTE = frozenset((1, 2, 5))
# slice_type módulo 5: 3 = SP, 4 = SI (UIT-T H.264, tabla 7-6).
TIPOS_CORTE_SP_SI = frozenset((3, 4))
# Bytes que bastan para leer first_mb_in_slice y slice_type. Un código Exp-Golomb de valor v ocupa
# 2·⌊log2(v+1)⌋+1 bits: first_mb_in_slice < 139 264 (MaxFS del nivel 6.2, tabla A-1) cabe en 35 y
# slice_type ≤ 9 en 7; 42 bits son 6 bytes, y 16 dejan margen para la prevención de emulación.
BYTES_CABECERA_DE_CORTE = 16
# profile_idc del perfil Extended, el único del Anexo A con cortes SP y SI (UIT-T H.264, cláusula A.2.3).
PERFIL_EXTENDED = 88

# Perfiles cuyo SPS lleva chroma_format_idc, profundidades y matrices de escalado
# (UIT-T H.264, cláusula 7.3.2.1.1, condición `if( profile_idc = = 100 | | ... )`).
PERFILES_CON_CROMA = frozenset((100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135))

# Nombres de los perfiles del Anexo A, con la misma grafía que ya usa `conf/clases.tsv`.
NOMBRE_PERFIL = {66: "Baseline", 77: "Main", 88: "Extended", 100: "High", 110: "High 10",
                 122: "High 4:2:2", 244: "High 4:4:4 Predictive", 44: "CAVLC 4:4:4 Intra"}
# Perfiles «Intra» que se distinguen por constraint_set3_flag (UIT-T H.264, cláusula A.2.8 a cláusula A.2.10).
NOMBRE_PERFIL_INTRA = {110: "High 10 Intra", 122: "High 4:2:2 Intra", 244: "High 4:4:4 Intra"}

# Formato de muestreo por chroma_format_idc (UIT-T H.264, tabla 6-1), con la grafía de `clases.tsv`.
FORMATO_CROMA = {0: "gray", 1: "yuv420p", 2: "yuv422p", 3: "yuv444p"}
# matrix_coefficients cuando la VUI no lo trae: 2, «sin especificar» (UIT-T H.264, cláusula E.2.1).
MATRIZ_NO_PRESENTE = 2
# aspect_ratio_idc Extended_SAR, que trae sar_width y sar_height (tabla E-1).
ASPECTO_EXTENDIDO = 255


class ErrorSps(ValueError):
    """El flujo no trae un SPS legible: falta, está truncado o usa un valor fuera de la norma."""


@dataclass(frozen=True)
class Sps:
    """Campos del SPS que necesita la clasificación de un flujo.

    Invariantes: `chroma_format_idc` en 0..3; profundidades en 8..14 (UIT-T H.264, cláusula 7.4.2.1.1).
    """
    profile_idc: int
    constraint_set1: bool
    constraint_set3: bool
    chroma_format_idc: int
    bits_luma: int
    bits_croma: int
    frame_mbs_only: bool
    # matrix_coefficients de la VUI (UIT-T H.264, tabla E-5); MATRIZ_NO_PRESENTE si no viene.
    matrix_coefficients: int = MATRIZ_NO_PRESENTE

    def perfil(self):
        """Nombre del perfil del Anexo A, o `profile_idc=N` si no es de ese anexo."""
        if self.profile_idc == 66 and self.constraint_set1:
            return "Constrained Baseline"
        if self.constraint_set3 and self.profile_idc in NOMBRE_PERFIL_INTRA:
            return NOMBRE_PERFIL_INTRA[self.profile_idc]
        return NOMBRE_PERFIL.get(self.profile_idc, f"profile_idc={self.profile_idc}")

    def formato(self):
        """Formato de muestreo, con sufijo de profundidad si pasa de 8 bits (p. ej. `yuv422p10`)."""
        bits = max(self.bits_luma, self.bits_croma)
        return FORMATO_CROMA[self.chroma_format_idc] + (str(bits) if bits > 8 else "")

    def estructura(self):
        """`progresivo` si frame_mbs_only_flag vale 1; si no, `entrelazado` (campos o MBAFF posibles)."""
        return "progresivo" if self.frame_mbs_only else "entrelazado"


class LectorBits:
    """Lee bits y códigos Exp-Golomb (UIT-T H.264, cláusula 9.1) de una carga útil RBSP."""

    def __init__(self, datos):
        self._datos = datos
        self._pos = 0

    def bit(self):
        byte = self._pos >> 3
        if byte >= len(self._datos):
            raise ErrorSps("SPS truncado")
        valor = (self._datos[byte] >> (7 - (self._pos & 7))) & 1
        self._pos += 1
        return valor

    def bits(self, n):
        valor = 0
        for _ in range(n):
            valor = (valor << 1) | self.bit()
        return valor

    def ue(self):
        ceros = 0
        while self.bit() == 0:
            ceros += 1
            if ceros > 31:
                raise ErrorSps("código Exp-Golomb de más de 32 bits")
        return (1 << ceros) - 1 + self.bits(ceros)

    def se(self):
        codigo = self.ue()
        return (codigo + 1) // 2 if codigo & 1 else -(codigo // 2)


def quitar_prevencion(carga):
    """Quita los bytes 0x03 de prevención de emulación (UIT-T H.264, cláusula 7.4.1)."""
    salida = bytearray()
    ceros = 0
    for byte in carga:
        if ceros >= 2 and byte == 3:
            ceros = 0
            continue
        salida.append(byte)
        ceros = ceros + 1 if byte == 0 else 0
    return bytes(salida)


def unidades_nal(flujo):
    """Recorre las unidades NAL de un flujo en formato del Anexo B (prefijo 00 00 01)."""
    inicio = flujo.find(b"\x00\x00\x01")
    while inicio >= 0:
        inicio += 3
        siguiente = flujo.find(b"\x00\x00\x01", inicio)
        fin = len(flujo) if siguiente < 0 else siguiente
        yield flujo[inicio:fin].rstrip(b"\x00")
        inicio = siguiente


def saltar_lista_escalado(lector, tamano):
    """Consume una scaling_list() (UIT-T H.264, cláusula 7.3.2.1.1.1) sin guardar sus valores."""
    ultimo = siguiente = 8
    for _ in range(tamano):
        if siguiente != 0:
            siguiente = (ultimo + lector.se() + 256) % 256
        ultimo = siguiente or ultimo


def leer_sps(carga):
    """Analiza la carga RBSP de un SPS (sin la cabecera NAL) y devuelve un `Sps`."""
    lector = LectorBits(quitar_prevencion(carga))
    profile_idc = lector.bits(8)
    restricciones = lector.bits(8)
    lector.bits(8)  # level_idc
    lector.ue()  # seq_parameter_set_id
    chroma, bits_luma, bits_croma = 1, 8, 8
    if profile_idc in PERFILES_CON_CROMA:
        chroma = lector.ue()
        if chroma > 3:
            raise ErrorSps(f"chroma_format_idc={chroma}")
        if chroma == 3:
            lector.bit()  # separate_colour_plane_flag
        bits_luma = 8 + lector.ue()
        bits_croma = 8 + lector.ue()
        lector.bit()  # qpprime_y_zero_transform_bypass_flag
        if lector.bit():  # seq_scaling_matrix_present_flag
            for i in range(12 if chroma == 3 else 8):
                if lector.bit():
                    saltar_lista_escalado(lector, 16 if i < 6 else 64)
    lector.ue()  # log2_max_frame_num_minus4
    tipo_poc = lector.ue()
    if tipo_poc == 0:
        lector.ue()
    elif tipo_poc == 1:
        lector.bit()
        lector.se()
        lector.se()
        for _ in range(lector.ue()):
            lector.se()
    lector.ue()  # max_num_ref_frames
    lector.bit()  # gaps_in_frame_num_value_allowed_flag
    lector.ue()  # pic_width_in_mbs_minus1
    lector.ue()  # pic_height_in_map_units_minus1
    frame_mbs_only = bool(lector.bit())
    if not frame_mbs_only:
        lector.bit()  # mb_adaptive_frame_field_flag
    lector.bit()  # direct_8x8_inference_flag
    if lector.bit():  # frame_cropping_flag
        for _ in range(4):
            lector.ue()  # frame_crop_{left,right,top,bottom}_offset
    matriz = matriz_de_vui(lector) if lector.bit() else MATRIZ_NO_PRESENTE  # vui_parameters_present_flag
    return Sps(profile_idc=profile_idc, constraint_set1=bool(restricciones & 0x40),
               constraint_set3=bool(restricciones & 0x10), chroma_format_idc=chroma,
               bits_luma=bits_luma, bits_croma=bits_croma, frame_mbs_only=frame_mbs_only,
               matrix_coefficients=matriz)


def matriz_de_vui(lector):
    """`matrix_coefficients` de una vui_parameters() (UIT-T H.264, cláusula E.1.1), o el valor inferido
    `MATRIZ_NO_PRESENTE` si la VUI no trae `colour_description` (cláusula E.2.1)."""
    if lector.bit():  # aspect_ratio_info_present_flag
        if lector.bits(8) == ASPECTO_EXTENDIDO:  # aspect_ratio_idc
            lector.bits(16)  # sar_width
            lector.bits(16)  # sar_height
    if lector.bit():  # overscan_info_present_flag
        lector.bit()  # overscan_appropriate_flag
    if not lector.bit():  # video_signal_type_present_flag
        return MATRIZ_NO_PRESENTE
    lector.bits(3)  # video_format
    lector.bit()  # video_full_range_flag
    if not lector.bit():  # colour_description_present_flag
        return MATRIZ_NO_PRESENTE
    lector.bits(8)  # colour_primaries
    lector.bits(8)  # transfer_characteristics
    return lector.bits(8)  # matrix_coefficients


def tiene_cortes_sp_si(flujo):
    """Cierto si algún corte del flujo es SP o SI (slice_type 3, 4, 8 o 9; UIT-T H.264, tabla 7-6).

    Lee solo first_mb_in_slice y slice_type, los dos primeros campos de la cabecera de corte
    (cláusula 7.3.3), en las unidades NAL de corte (tipos 1 y 5) y de partición A (tipo 2).
    """
    for nal in unidades_nal(flujo):
        if not nal or nal[0] & 0x1F not in NAL_CON_CABECERA_DE_CORTE:
            continue
        lector = LectorBits(quitar_prevencion(nal[1:1 + BYTES_CABECERA_DE_CORTE]))
        lector.ue()  # first_mb_in_slice
        if lector.ue() % 5 in TIPOS_CORTE_SP_SI:
            return True
    return False


def primer_sps(flujo):
    """Devuelve el `Sps` de la primera unidad NAL de tipo SPS del flujo."""
    for nal in unidades_nal(flujo):
        if nal and nal[0] & 0x1F == NAL_SPS:
            return leer_sps(nal[1:])
    raise ErrorSps("el flujo no trae SPS")
