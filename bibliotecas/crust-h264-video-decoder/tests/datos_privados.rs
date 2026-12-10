//! Vigila que ningún archivo de texto de la biblioteca contenga datos privados del equipo en que
//! se desarrolla: rutas con letra de unidad, carpetas personales, direcciones de redes privadas,
//! correos distintos del que asigna GitHub y, si existe junto al repositorio, los fragmentos de la
//! lista privada. Lee los archivos desde la carpeta del paquete y no necesita red.

use std::path::{Path, PathBuf};

/// Archivos y carpetas de la biblioteca que se versionan y viajan con ella: los que revisa la
/// prueba. Lo demás (lo compilado, el git, `.gitignore` —que nunca se copia a los programas— y lo
/// que nunca se versiona) no cuenta.
const LO_QUE_SE_VERSIONA: [&str; 10] = [
    "Cargo.toml",
    "Cargo.lock",
    "README.md",
    "mejoras.md",
    "LICENSE",
    "src",
    "examples",
    "tests",
    "documentacion",
    "crust-h264-common",
];

/// Extensiones de los flujos H.264 y de las salidas YUV de las pruebas: son datos binarios de
/// vídeo, no texto, y no se revisan.
const EXTENSIONES_DE_VIDEO: [&str; 2] = ["264", "yuv"];

/// Mínimo de archivos de texto que tiene que encontrar la prueba: si encuentra menos, no está
/// revisando la biblioteca.
const ARCHIVOS_MINIMOS: usize = 100;

/// Único dominio de correo admitido: el que asigna GitHub para no publicar el correo real.
const DOMINIO_DE_CORREO_ADMITIDO: &str = "users.noreply.github.com";

/// Lista privada de fragmentos prohibidos, en la carpeta que contiene la biblioteca. Solo existe
/// junto al original: en las copias de los programas no está, y la prueba se queda con las formas
/// genéricas. Nunca se copia dentro de la biblioteca.
const LISTA_PRIVADA: &str = "fragmentos-privados.txt";

/// Todos los archivos de una carpeta, recorrida entera, salvo los de vídeo.
fn archivos_de(carpeta: &Path, encontrados: &mut Vec<PathBuf>) {
    let Ok(entradas) = std::fs::read_dir(carpeta) else {
        return;
    };
    for entrada in entradas.flatten() {
        let ruta = entrada.path();
        if ruta.is_dir() {
            archivos_de(&ruta, encontrados);
        } else if !es_de_video(&ruta) {
            encontrados.push(ruta);
        }
    }
}

/// Si el archivo es un flujo H.264 o una salida YUV.
fn es_de_video(ruta: &Path) -> bool {
    ruta.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| EXTENSIONES_DE_VIDEO.contains(&e))
}

/// Si el texto contiene una ruta con letra de unidad: una letra suelta, dos puntos y una barra.
/// La letra no puede ir pegada a otra, para no confundirla con el esquema de una dirección web.
fn tiene_letra_de_unidad(texto: &str) -> bool {
    let letras: Vec<char> = texto.chars().collect();
    letras.windows(3).enumerate().any(|(i, trozo)| {
        let suelta = i == 0 || !letras[i - 1].is_alphanumeric();
        suelta
            && trozo[0].is_ascii_alphabetic()
            && trozo[1] == ':'
            && matches!(trozo[2], '/' | '\\')
    })
}

/// Si el texto contiene una carpeta personal o una dirección IP de una red privada. Las formas se
/// componen aquí para que este archivo no las contenga tal cual.
fn tiene_ruta_personal_o_red_privada(texto: &str) -> bool {
    let formas = [
        format!("{0}home{0}", '/'),
        format!("{0}users{0}", '/'),
        format!("{0}users{0}", '\\'),
        format!("{}.{}.", 192, 168),
    ];
    formas.iter().any(|forma| texto.contains(forma.as_str()))
}

/// Correos del texto cuyo dominio no es el admitido.
fn correos_no_admitidos(texto: &str) -> Vec<String> {
    let de_correo = |c: char| c.is_alphanumeric() || matches!(c, '.' | '_' | '-' | '+');
    let mut correos = Vec::new();
    for (posicion, _) in texto.match_indices('@') {
        let antes: String = texto[..posicion]
            .chars()
            .rev()
            .take_while(|c| de_correo(*c))
            .collect();
        let despues: String = texto[posicion + 1..]
            .chars()
            .take_while(|c| de_correo(*c))
            .collect();
        let despues = despues.trim_end_matches('.');
        if !antes.is_empty() && despues.contains('.') && despues != DOMINIO_DE_CORREO_ADMITIDO {
            correos.push(format!(
                "{}@{despues}",
                antes.chars().rev().collect::<String>()
            ));
        }
    }
    correos
}

/// Si el fragmento aparece como tal: cuando empieza o termina en letra o cifra, no puede ir pegado
/// a otra, para que un fragmento no salte dentro de una palabra legítima más larga.
fn contiene_fragmento(texto: &str, fragmento: &str) -> bool {
    let pegado = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    texto.match_indices(fragmento).any(|(posicion, _)| {
        let antes = texto[..posicion].chars().next_back();
        let despues = texto[posicion + fragmento.len()..].chars().next();
        let primera = fragmento.chars().next();
        let ultima = fragmento.chars().next_back();
        !(pegado(primera) && pegado(antes)) && !(pegado(ultima) && pegado(despues))
    })
}

/// La biblioteca viaja con la copia a cada programa y puede publicarse con él: ningún archivo de
/// texto que se versiona contiene rutas del equipo, carpetas personales, direcciones de redes
/// privadas, correos distintos del que asigna GitHub ni los fragmentos de la lista privada, si
/// existe.
#[test]
fn la_biblioteca_no_contiene_datos_privados() {
    let raiz = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(
        !raiz.join(LISTA_PRIVADA).exists(),
        "la lista privada no puede ir dentro de la biblioteca"
    );
    let privados: Vec<String> = raiz
        .parent()
        .and_then(|carpeta| std::fs::read_to_string(carpeta.join(LISTA_PRIVADA)).ok())
        .unwrap_or_default()
        .lines()
        .map(|linea| linea.trim().to_lowercase())
        .filter(|linea| !linea.is_empty() && !linea.starts_with('#'))
        .collect();
    let mut archivos = Vec::new();
    for nombre in LO_QUE_SE_VERSIONA {
        let ruta = raiz.join(nombre);
        if ruta.is_dir() {
            archivos_de(&ruta, &mut archivos);
        } else if ruta.is_file() {
            archivos.push(ruta);
        }
    }
    archivos.sort();
    assert!(
        archivos.len() >= ARCHIVOS_MINIMOS,
        "faltan archivos: {archivos:?}"
    );
    let mut quejas = Vec::new();
    for archivo in archivos {
        let Ok(texto) = std::fs::read_to_string(&archivo) else {
            continue;
        };
        for (indice, linea) in texto.lines().enumerate() {
            let minusculas = linea.to_lowercase();
            let mut motivos = Vec::new();
            if tiene_letra_de_unidad(&minusculas) {
                motivos.push("una ruta con letra de unidad".to_string());
            }
            if tiene_ruta_personal_o_red_privada(&minusculas) {
                motivos.push("una carpeta personal o una red privada".to_string());
            }
            for correo in correos_no_admitidos(&minusculas) {
                motivos.push(format!("el correo {correo}"));
            }
            for fragmento in privados
                .iter()
                .filter(|f| contiene_fragmento(&minusculas, f))
            {
                motivos.push(format!("un fragmento de la lista privada («{fragmento}»)"));
            }
            for motivo in motivos {
                quejas.push(format!("{}:{}: {motivo}", archivo.display(), indice + 1));
            }
        }
    }
    assert!(
        quejas.is_empty(),
        "la biblioteca no puede contener datos privados:\n  - {}",
        quejas.join("\n  - ")
    );
}

/// Las formas genéricas saltan con lo que tienen que saltar y no con lo legítimo.
#[test]
fn las_formas_genericas_de_datos_privados_distinguen_lo_legitimo() {
    let unidad = format!("{}:{}carpeta", 'm', '\\');
    assert!(tiene_letra_de_unidad(&format!("está en {unidad}")));
    assert!(!tiene_letra_de_unidad(
        "https://www.itu.int/rec/T-REC-H.264"
    ));
    assert!(tiene_ruta_personal_o_red_privada(&format!(
        "{0}home{0}x",
        '/'
    )));
    assert!(!tiene_ruta_personal_o_red_privada("tests/datos/fuzz_seeds"));
    let ajeno = format!("alguien{}ejemplo.com", '@');
    assert_eq!(correos_no_admitidos(&ajeno), vec![ajeno]);
    let admitido = format!("celtidcs{}{DOMINIO_DE_CORREO_ADMITIDO}", '@');
    assert!(correos_no_admitidos(&admitido).is_empty());
    assert!(contiene_fragmento("lo dijo el vecino.", "el vecino"));
    assert!(!contiene_fragmento("los vecinos", "vecino"));
    assert!(es_de_video(Path::new("tests/datos/a.264")));
    assert!(!es_de_video(Path::new("tests/datos_privados.rs")));
}
