# -*- coding: utf-8 -*-
"""
TextLab Pro v1.0.2 por dominios
Tecnologías del lenguaje: text mining, entidades, aspectos, sentimientos y redes de coocurrencia.
Desarrollado por Jesús Platero

Ejecutar en local:
    py -m streamlit run TextLab_Pro_v1.0.2.py

Instalación:
    py -m pip install -r requirements_v1.0.2.txt
    py -m spacy download es_core_news_sm

Opcional, para mejor reconocimiento de entidades:
    py -m spacy download es_core_news_md
    py -m spacy download es_core_news_lg
"""

import gc
import io
import json
import math
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    import joblib
except ImportError:
    joblib = None

try:
    import torch
except ImportError:
    torch = None

try:
    import spacy
except ImportError:
    spacy = None

try:
    from transformers import pipeline as hf_pipeline
except ImportError:
    hf_pipeline = None

# TextBlob/deep-translator se retiran del análisis principal en v8.7.2.
# El sentimiento se calcula con transformers modernos + léxico explicativo.

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# =========================================================
# CONFIGURACIÓN GENERAL
# =========================================================

APP_VERSION = "v1.0.2_personalizado_evaluacion_separada"
APP_TITLE = "TextLab Pro v1.0.2 Transformers por dominios"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main-header {
        font-size: 2.45rem;
        font-weight: 800;
        color: #1f77b4;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #666;
        margin-bottom: 1.7rem;
    }
    .soft-box {
        background-color: #f7f9fb;
        border: 1px solid #e6edf3;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin: 0.3rem 0 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 2px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 4px 4px 0 0;
        padding: 8px 16px;
        background-color: #f0f2f6;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f77b4;
        color: white;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(f'<div class="main-header">🧠 {APP_TITLE}</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Text mining, entidades, aspectos, sentimientos, coocurrencias y exportación · Desarrollado por Jesús Platero</div>',
    unsafe_allow_html=True,
)


# =========================================================
# CORPUS DEMOSTRATIVO
# =========================================================

CORPUS_TRAIN_CINE = [
    ["El guión es genial para Colin y Jessica.", 1],
    ["El guión falla mucho sobre todo con Rick.", 0],
    ["Colin Farrell y Jessica Biel interpretan de forma muy mediocre.", 0],
    ["Magnífica actuación, Rick e Ilsa están fabulosos.", 1],
    ["La película tiene una duración excesiva y aburre.", 0],
    ["Dura mucho y se hace lenta, es un desastre.", 0],
    ["El guión es perfecto para Colin y Jessica.", 1],
    ["El guión falla en exceso, sobre todo con Rick.", 0],
    ["Colin Farrell y Jessica Biel actúan horriblemente mal.", 0],
    ["Gran interpretación, fabulosos Ilsa y Rick, al final este se marcha con Renault.", 1],
    ["El film tiene una duración anormal y lo peor es que aburre.", 0],
    ["Son muchos minutos de película y cansa.", 0],
    ["Buen guión adaptado, hace a Ilsa sublime", 1],
    ["El guión es simplón y decepcionante.", 0],
    ["Me encanta la interpretación de Colin Farrell.", 1],
    ["Muy mal, tiene una duración desmesurada.", 0],
]

CORPUS_EVAL_CINE = [
    ["Disfruté de la interpretación de Colin Farrell como Rick.", 1],
    ["La trama del guión es malísima y decepcionante.", 0],
    ["Magistral guión el de esta versión de 'Casablanca'.", 1],
    ["Nadie aplaudió porque su duración nos dejó helados.", 0],
]

TEXTOS_EJEMPLO_CINE = [x[0] for x in CORPUS_EVAL_CINE] + [
    "La película tiene un guion brillante y una interpretación excelente.",
    "El guion es flojo, pero los actores están muy bien.",
    "La duración es excesiva y el ritmo resulta pesado.",
    "La interpretación de la protagonista es magnífica.",
    "El argumento es confuso y el final decepciona.",
    "La película es entretenida, breve y muy recomendable.",
]

TEXTOS_EJEMPLO_GENERAL = [
    "El hospital ha mejorado la atención primaria y ha reducido las listas de espera.",
    "La nueva plataforma educativa resulta intuitiva, aunque todavía presenta fallos de acceso.",
    "El informe económico destaca crecimiento del empleo, pero alerta sobre la inflación.",
    "La campaña institucional fue clara, cercana y muy bien recibida por la ciudadanía.",
    "El servicio técnico responde tarde y la experiencia de usuario es decepcionante.",
    "La universidad presentó un proyecto de investigación sobre inteligencia artificial aplicada a salud.",
]

CORPUS_TRAIN_GENERAL = [
    ["El servicio funciona bien y la experiencia es satisfactoria.", 1],
    ["La atención fue excelente y el proceso resultó claro.", 1],
    ["El proyecto mejora los resultados y aporta valor.", 1],
    ["La herramienta es útil, rápida y recomendable.", 1],
    ["El servicio falla y genera muchos problemas.", 0],
    ["La experiencia fue mala, lenta y decepcionante.", 0],
    ["El proceso es confuso y poco fiable.", 0],
    ["La plataforma presenta errores graves y funciona mal.", 0],
]

CORPUS_EVAL_GENERAL = [
    ["La plataforma es útil, pero necesita corregir errores.", 1],
    ["El servicio fue lento y decepcionante.", 0],
    ["El proyecto aporta valor y mejora los resultados.", 1],
    ["La experiencia fue confusa y poco fiable.", 0],
]


CORPUS_TRAIN_POLITICA = [
    ["La medida protege a las familias y mejora los servicios públicos.", 1],
    ["La propuesta es seria, moderada y útil para la ciudadanía.", 1],
    ["El acuerdo refuerza la transparencia y la estabilidad institucional.", 1],
    ["La reforma es injusta y castiga a las clases medias.", 0],
    ["La gestión fue opaca, improvisada y decepcionante.", 0],
    ["El discurso polariza y genera desconfianza social.", 0],
]

CORPUS_EVAL_POLITICA = [
    ["El Gobierno anuncia una medida eficaz para proteger a las familias.", 1],
    ["La reforma fiscal resulta injusta y poco transparente.", 0],
    ["La oposición presenta una propuesta útil y moderada.", 1],
    ["La gestión institucional ha sido confusa y decepcionante.", 0],
]

TEXTOS_EJEMPLO_POLITICA = [x[0] for x in CORPUS_EVAL_POLITICA] + [
    "El debate parlamentario se centró en vivienda, empleo e impuestos.",
    "La campaña fue clara, cercana y bien recibida por los vecinos.",
]

CORPUS_TRAIN_SALUD = [
    ["El tratamiento mejora los síntomas y aumenta la calidad de vida.", 1],
    ["La atención sanitaria fue rápida, humana y eficaz.", 1],
    ["El diagnóstico temprano permite una intervención adecuada.", 1],
    ["La lista de espera retrasa la atención y empeora el dolor.", 0],
    ["El tratamiento provoca efectos adversos y poca mejoría.", 0],
    ["La información clínica fue confusa e insuficiente.", 0],
]

CORPUS_EVAL_SALUD = [
    ["La atención primaria ha mejorado y el seguimiento es claro.", 1],
    ["El paciente refiere dolor persistente y mala evolución.", 0],
    ["El tratamiento parece eficaz y reduce los síntomas.", 1],
    ["La demora diagnóstica generó incertidumbre y empeoramiento.", 0],
]

TEXTOS_EJEMPLO_SALUD = [x[0] for x in CORPUS_EVAL_SALUD] + [
    "El informe describe fiebre, dolor abdominal y cansancio.",
    "La consulta permitió ajustar la medicación y resolver dudas.",
]

CORPUS_TRAIN_EDUCACION = [
    ["La metodología es clara, práctica y favorece el aprendizaje.", 1],
    ["El curso ofrece buenos materiales y una evaluación útil.", 1],
    ["La actividad mejora la participación del alumnado.", 1],
    ["La plataforma falla y dificulta el seguimiento de la clase.", 0],
    ["La explicación fue confusa y la tarea resultó frustrante.", 0],
    ["La evaluación es injusta y poco transparente.", 0],
]

CORPUS_EVAL_EDUCACION = [
    ["El curso tiene materiales claros y ejercicios útiles.", 1],
    ["La plataforma educativa funciona mal y retrasa las entregas.", 0],
    ["La docencia fomenta la participación y el aprendizaje.", 1],
    ["La evaluación fue confusa y poco justa.", 0],
]

TEXTOS_EJEMPLO_EDUCACION = [x[0] for x in CORPUS_EVAL_EDUCACION] + [
    "El alumnado presentó proyectos sobre inteligencia artificial aplicada.",
    "La guía docente organiza competencias, contenidos y criterios de evaluación.",
]


# =========================================================
# RECURSOS LINGÜÍSTICOS FLEXIBLES
# =========================================================

STOPWORDS = {
    "a", "al", "algo", "ante", "aunque", "asi", "así", "cada", "como", "con", "contra",
    "cual", "cuando", "de", "del", "desde", "donde", "dos", "el", "ella", "ellas", "ellos",
    "en", "entre", "era", "es", "esa", "ese", "eso", "esta", "este", "esto", "estos", "fue",
    "ha", "hay", "la", "las", "lo", "los", "mas", "más", "me", "mi", "muy", "no", "nos", "o",
    "para", "pero", "por", "porque", "que", "se", "sin", "sobre", "su", "sus", "tambien",
    "también", "tan", "te", "tiene", "un", "una", "unas", "unos", "y", "ya", "le", "les",
    "aquel", "aquella", "aquellos", "aquellas", "aquello", "ser", "son", "está", "estan", "están",
    "he", "han", "hace", "hacer", "todo", "toda", "todos", "todas", "más", "menos", "tras",
}

LEXICO_POSITIVO_BASE = {
    "genial": 1.8, "magnifica": 2.0, "magnífica": 2.0, "fabulosos": 1.8, "fabuloso": 1.8,
    "fabulosa": 1.8, "perfecto": 1.9, "perfecta": 1.9, "gran": 1.2, "buen": 1.2,
    "bueno": 1.2, "buena": 1.2, "sublime": 2.0, "encanta": 1.8, "disfrute": 1.5,
    "disfruté": 1.5, "magistral": 2.0, "brillante": 1.8, "excelente": 2.0,
    "magnifico": 2.0, "magnífico": 2.0, "bien": 1.1, "muy bien": 1.5,
    "entretenida": 1.3, "entretenido": 1.3, "recomendable": 1.6, "útil": 1.4, "util": 1.4,
    "claro": 1.2, "clara": 1.2, "mejora": 1.4, "mejorado": 1.4, "valor": 1.2,
    "satisfactoria": 1.5, "satisfactorio": 1.5, "rápida": 1.2, "rapida": 1.2, "rapido": 1.2,
    "cercana": 1.1, "positivo": 1.2, "eficaz": 1.5, "fiable": 1.3,
}

LEXICO_NEGATIVO_BASE = {
    "falla": -1.3, "fallos": -1.3, "error": -1.4, "errores": -1.4, "grave": -1.5, "graves": -1.5,
    "mediocre": -1.5, "excesiva": -1.4, "excesivo": -1.4, "aburre": -1.6, "lenta": -1.2,
    "lento": -1.2, "desastre": -2.0, "horriblemente": -1.8, "mal": -1.4, "anormal": -1.0,
    "peor": -1.4, "cansa": -1.2, "simplon": -1.2, "simplón": -1.2, "decepcionante": -1.8,
    "desmesurada": -1.4, "malisima": -2.0, "malísima": -2.0, "helados": -1.0, "flojo": -1.4,
    "floja": -1.4, "pesado": -1.5, "pesada": -1.5, "confuso": -1.5, "confusa": -1.5,
    "decepciona": -1.8, "problema": -1.3, "problemas": -1.3, "tarde": -1.0, "inflación": -1.2,
    "inflacion": -1.2, "poco fiable": -1.8, "listas de espera": -1.0,
}

LEXICOS_DOMINIO = {
    "General": {
        "positivo": {},
        "negativo": {},
    },
    "Cine": {
        "positivo": {"magistral": 2.0, "actuación": 1.7, "interpretación": 1.4, "recomendable": 1.6},
        "negativo": {"aburre": -1.6, "flojo": -1.4, "malísima": -2.0, "pesada": -1.5},
    },
    "Política": {
        "positivo": {"eficaz": 1.5, "protege": 1.4, "transparencia": 1.3, "moderada": 1.2, "estabilidad": 1.2},
        "negativo": {"injusta": -1.7, "castiga": -1.6, "opaca": -1.5, "improvisada": -1.4, "polariza": -1.4},
    },
    "Salud": {
        "positivo": {"mejora": 1.4, "eficaz": 1.5, "seguimiento": 1.1, "diagnóstico temprano": 1.4, "calidad de vida": 1.6},
        "negativo": {"dolor": -1.3, "demora": -1.3, "empeora": -1.6, "efectos adversos": -1.6, "incertidumbre": -1.2},
    },
    "Educación": {
        "positivo": {"aprendizaje": 1.3, "participación": 1.2, "materiales claros": 1.4, "útiles": 1.3},
        "negativo": {"frustrante": -1.5, "confusa": -1.4, "injusta": -1.6, "dificulta": -1.4},
    },
    "Personalizado": {
        "positivo": {},
        "negativo": {},
    },
}

INTENSIFICADORES = {"muy": 1.5, "mucho": 1.4, "bastante": 1.3, "poco": 0.6, "ligeramente": 0.7}
NEGADORES = {"no", "nunca", "jamás", "jamas", "sin", "tampoco"}

DOMINIOS = {
    "General": {
        "descripcion": "Recursos transversales para textos institucionales, educativos, económicos, técnicos o de opinión.",
        "personas": [],
        "personajes": [],
        "obras": [],
        "organizaciones": [],
        "lugares": [],
        "menciones": ["servicio", "proyecto", "plataforma", "informe", "campaña", "institución", "universidad", "hospital"],
        "aspectos": {
            "Servicio / experiencia": ["servicio", "atención", "experiencia", "usuario", "proceso", "acceso"],
            "Calidad / valoración": ["calidad", "útil", "util", "claro", "clara", "excelente", "mala", "decepcionante", "fiable"],
            "Funcionamiento / problemas": ["funciona", "fallos", "errores", "problemas", "lento", "lenta", "grave", "graves"],
            "Resultados / impacto": ["mejora", "resultados", "valor", "crecimiento", "empleo", "reducción", "reducido"],
            "Tema / ámbito": ["salud", "educación", "economía", "investigación", "inteligencia artificial", "ciudadanía"],
        },
        "corpus_train": CORPUS_TRAIN_GENERAL,
        "corpus_eval": CORPUS_EVAL_GENERAL,
        "textos_ejemplo": TEXTOS_EJEMPLO_GENERAL,
    },
    "Cine": {
        "descripcion": "Plantilla original para reseñas cinematográficas.",
        "personas": ["Colin Farrell", "Jessica Biel"],
        "personajes": ["Rick", "Ilsa", "Renault", "Rick Blaine", "Ilsa Lund", "Captain Renault"],
        "obras": ["Casablanca"],
        "organizaciones": [],
        "lugares": [],
        "menciones": ["actor", "actores", "actriz", "actrices", "protagonista", "personaje", "personajes", "reparto", "director", "directora", "pelicula", "película", "film", "cine"],
        "aspectos": {
            "Guion / argumento": ["guion", "guión", "argumento", "historia", "trama", "final", "desenlace", "adaptado", "versión", "version"],
            "Interpretación / actuación": ["actor", "actriz", "actores", "actrices", "interpretación", "interpretacion", "actuación", "actuacion", "interpretan", "actúan", "actuan", "protagonista", "reparto", "personaje", "personajes"],
            "Duración / ritmo": ["duración", "duracion", "dura", "minutos", "larga", "largo", "breve", "ritmo", "pesada", "pesado", "lenta", "lento", "cansa"],
            "Valoración general": ["película", "pelicula", "film", "obra", "resultado", "genial", "perfecto", "magnífica", "magnifica", "fabulosos", "desastre", "decepcionante", "malísima", "malisima", "recomendable", "aburre", "brillante", "excelente", "entretenida", "entretenido"],
        },
        "corpus_train": CORPUS_TRAIN_CINE,
        "corpus_eval": CORPUS_EVAL_CINE,
        "textos_ejemplo": TEXTOS_EJEMPLO_CINE,
    },
    "Política": {
        "descripcion": "Textos políticos, institucionales, campañas, políticas públicas y debate parlamentario.",
        "personas": [],
        "personajes": [],
        "obras": [],
        "organizaciones": ["Gobierno", "Congreso", "Senado", "Partido Popular", "PSOE", "Vox", "Sumar"],
        "lugares": ["España", "Madrid", "Andalucía", "Cataluña", "Galicia", "Valencia"],
        "menciones": ["gobierno", "oposición", "partido", "campaña", "parlamento", "ciudadanía", "vivienda", "empleo", "impuestos", "reforma", "ley"],
        "aspectos": {
            "Gestión / gobierno": ["gestión", "gobierno", "ejecutivo", "ministerio", "institucional"],
            "Políticas públicas": ["reforma", "ley", "medida", "servicios públicos", "vivienda", "empleo", "sanidad", "educación"],
            "Fiscalidad / economía": ["fiscal", "impuestos", "economía", "inflación", "clases medias", "crecimiento"],
            "Debate / campaña": ["debate", "campaña", "discurso", "parlamento", "oposición", "partido"],
            "Confianza / transparencia": ["transparencia", "opaca", "confianza", "desconfianza", "estabilidad"],
        },
        "corpus_train": CORPUS_TRAIN_POLITICA,
        "corpus_eval": CORPUS_EVAL_POLITICA,
        "textos_ejemplo": TEXTOS_EJEMPLO_POLITICA,
    },
    "Salud": {
        "descripcion": "Textos clínicos divulgativos, atención sanitaria, síntomas, tratamientos y sistema sanitario.",
        "personas": [],
        "personajes": [],
        "obras": [],
        "organizaciones": ["hospital", "centro de salud", "atención primaria", "servicio de urgencias"],
        "lugares": [],
        "menciones": ["paciente", "tratamiento", "síntomas", "diagnóstico", "dolor", "consulta", "medicación", "seguimiento", "hospital"],
        "aspectos": {
            "Síntomas / evolución": ["síntomas", "dolor", "fiebre", "cansancio", "evolución", "empeoramiento", "mejoría"],
            "Tratamiento / medicación": ["tratamiento", "medicación", "dosis", "efectos adversos", "intervención"],
            "Atención sanitaria": ["atención", "consulta", "hospital", "urgencias", "atención primaria", "seguimiento"],
            "Diagnóstico / pruebas": ["diagnóstico", "informe", "prueba", "analítica", "exploración"],
            "Calidad asistencial": ["humana", "rápida", "demora", "lista de espera", "información clínica"],
        },
        "corpus_train": CORPUS_TRAIN_SALUD,
        "corpus_eval": CORPUS_EVAL_SALUD,
        "textos_ejemplo": TEXTOS_EJEMPLO_SALUD,
    },
    "Educación": {
        "descripcion": "Textos educativos, cursos, evaluación, docencia, plataformas y aprendizaje.",
        "personas": [],
        "personajes": [],
        "obras": [],
        "organizaciones": ["universidad", "centro educativo", "aula virtual"],
        "lugares": [],
        "menciones": ["curso", "alumnado", "docencia", "evaluación", "aprendizaje", "plataforma", "tarea", "materiales"],
        "aspectos": {
            "Docencia / metodología": ["docencia", "metodología", "explicación", "clase", "guía docente"],
            "Aprendizaje / participación": ["aprendizaje", "participación", "alumnado", "competencias"],
            "Evaluación / tareas": ["evaluación", "tarea", "entregas", "criterios", "ejercicios"],
            "Materiales / plataforma": ["materiales", "plataforma", "aula virtual", "acceso", "funciona"],
            "Resultados educativos": ["resultados", "proyectos", "contenidos", "curso"],
        },
        "corpus_train": CORPUS_TRAIN_EDUCACION,
        "corpus_eval": CORPUS_EVAL_EDUCACION,
        "textos_ejemplo": TEXTOS_EJEMPLO_EDUCACION,
    },
    "Personalizado": {
        "descripcion": "Plantilla vacía para cargar recursos, léxico y textos propios desde la barra lateral.",
        "personas": [],
        "personajes": [],
        "obras": [],
        "organizaciones": [],
        "lugares": [],
        "menciones": [],
        "aspectos": {},
        "corpus_train": [],
        "corpus_eval": [],
        "textos_ejemplo": TEXTOS_EJEMPLO_GENERAL,
    },
}

ETIQUETAS_SPACY_ES = {
    "PER": "Personas",
    "PERSON": "Personas",
    "LOC": "Lugares",
    "GPE": "Lugares",
    "ORG": "Organizaciones",
    "MISC": "Otras entidades",
    "WORK_OF_ART": "Títulos / obras",
}


# =========================================================
# UTILIDADES BÁSICAS
# =========================================================

def quitar_tildes(texto: str) -> str:
    texto = unicodedata.normalize("NFD", str(texto))
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def normalizar(texto: str) -> str:
    return quitar_tildes(str(texto)).lower().strip()


def normalizar_texto(texto: str) -> str:
    """Alias estable usado por módulos de sentimiento y polaridad.

    Se mantiene para evitar errores si alguna función llama a normalizar_texto
    en lugar de normalizar.
    """
    return normalizar(texto)


def limpiar_texto(texto: str) -> str:
    texto = normalizar(texto)
    texto = re.sub(r"[^a-zñ\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def tokenizar(texto: str, min_len: int = 3, remove_stopwords: bool = True) -> list[str]:
    tokens = limpiar_texto(texto).split()
    if remove_stopwords:
        stops = {normalizar(s) for s in STOPWORDS}
        tokens = [t for t in tokens if t not in stops]
    return [t for t in tokens if len(t) >= min_len]

def tokenizar_limpio(texto: str, min_len: int = 2, remove_stopwords: bool = False) -> list[str]:
    """Tokenizador auxiliar para polaridad/subjetividad.

    Mantiene palabras cortas y, por defecto, no elimina stopwords para no perder
    marcadores lingüísticos como "creo", "muy", "mal", "no" o "según".
    """
    return tokenizar(texto, min_len=min_len, remove_stopwords=remove_stopwords)


def textos_a_dataframe(textos: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "id": range(1, len(textos) + 1),
        "texto": textos,
        "n_caracteres": [len(t) for t in textos],
        "n_palabras": [len(tokenizar(t, remove_stopwords=False)) for t in textos],
        "n_tokens_limpios": [len(tokenizar(t)) for t in textos],
    })


def validar_textos_entrada(
    textos: list[str],
    max_textos: int = 2000,
    min_caracteres: int = 2,
    eliminar_duplicados: bool = True,
) -> tuple[list[str], pd.DataFrame]:
    """Valida la entrada y devuelve textos utilizables más un informe de incidencias."""
    textos_validos: list[str] = []
    vistos = set()
    incidencias = []

    for i, texto in enumerate(textos, 1):
        texto_original = str(texto) if texto is not None else ""
        texto_limpio = re.sub(r"\s+", " ", texto_original).strip()
        motivo = ""

        if not texto_limpio:
            motivo = "texto vacío"
        elif len(texto_limpio) < min_caracteres:
            motivo = "texto demasiado corto"
        elif eliminar_duplicados and texto_limpio in vistos:
            motivo = "duplicado"

        if motivo:
            incidencias.append({"id_original": i, "texto": texto_original, "incidencia": motivo})
            continue

        vistos.add(texto_limpio)
        textos_validos.append(texto_limpio)

        if len(textos_validos) >= max_textos:
            restantes = len(textos) - i
            if restantes > 0:
                incidencias.append({"id_original": i + 1, "texto": "", "incidencia": f"se omiten {restantes} textos por límite de rendimiento"})
            break

    return textos_validos, pd.DataFrame(incidencias)


def aplicar_modo_oscuro():
    """CSS opcional para modo oscuro dentro de la propia app."""
    st.markdown(
        """
<style>
    .stApp { background-color: #0e1117; color: #f5f5f5; }
    .soft-box { background-color: #161b22; border-color: #30363d; }
    .sub-header { color: #c9d1d9; }
    section[data-testid="stSidebar"] { background-color: #111827; }
</style>
""",
        unsafe_allow_html=True,
    )


def liberar_memoria_transformers():
    """Limpieza manual ligera para sesiones largas con transformers."""
    gc.collect()
    if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


@st.cache_data(show_spinner=False)
def cargar_textos_desde_archivo(archivo) -> list[str]:
    try:
        nombre = archivo.name.lower()
        if nombre.endswith(".csv"):
            df = pd.read_csv(archivo)
            columnas_texto = [c for c in df.columns if df[c].dtype == "object"]
            if not columnas_texto:
                st.warning("El CSV no contiene columnas de texto.")
                return []
            return df[columnas_texto[0]].dropna().astype(str).tolist()
        contenido = archivo.read().decode("utf-8", errors="ignore")
        return [linea.strip() for linea in contenido.splitlines() if linea.strip()]
    except Exception as e:
        st.error(f"Error al cargar archivo: {e}")
        return []


def descargar_df(df: pd.DataFrame, nombre_base: str):
    col1, col2, col3 = st.columns(3)
    csv = df.to_csv(index=False).encode("utf-8")
    col1.download_button("⬇️ CSV", csv, f"{nombre_base}.csv", "text/csv", use_container_width=True)

    buffer_xlsx = io.BytesIO()
    with pd.ExcelWriter(buffer_xlsx, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="resultados")
    col2.download_button(
        "⬇️ XLSX",
        buffer_xlsx.getvalue(),
        f"{nombre_base}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

    json_bytes = df.to_json(orient="records", force_ascii=False, indent=2).encode("utf-8")
    col3.download_button("⬇️ JSON", json_bytes, f"{nombre_base}.json", "application/json", use_container_width=True)


def exportar_modelos_supervisados(nombre_dominio: str, corpus_personalizado: list[list[Any]] | None = None) -> bytes | None:
    """Exporta los modelos clásicos entrenados para reutilizarlos fuera de Streamlit."""
    if joblib is None:
        return None

    corpus_key = corpus_a_clave_cache(corpus_personalizado)
    modelo_logistico, modelo_bayes = entrenar_modelos(nombre_dominio, corpus_key)
    metadata = {
        "app_version": APP_VERSION,
        "dominio": nombre_dominio,
        "modelo_logistico": "TfidfVectorizer + LogisticRegression",
        "modelo_bayes": "CountVectorizer + MultinomialNB",
        "n_ejemplos_personalizados": len(corpus_personalizado or []),
        "nota": "Modelos clásicos supervisados. Los transformers se cargan por nombre desde Hugging Face y no se incluyen en este zip.",
    }

    buffer_zip = io.BytesIO()
    with zipfile.ZipFile(buffer_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for nombre, modelo in [("modelo_logistico_tfidf.joblib", modelo_logistico), ("modelo_bayes_vsm.joblib", modelo_bayes)]:
            buffer_modelo = io.BytesIO()
            joblib.dump(modelo, buffer_modelo)
            zf.writestr(nombre, buffer_modelo.getvalue())
        zf.writestr("metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2))
    return buffer_zip.getvalue()


def detectar_fechas_en_textos(df: pd.DataFrame) -> pd.DataFrame:
    """Extrae fechas simples del texto para una evolución temporal exploratoria."""
    if df.empty or "texto" not in df.columns:
        return pd.DataFrame()

    patron = re.compile(r"\b(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b")
    filas = []
    mapa_sent = {"positivo": 1, "neutro": 0, "negativo": -1}

    for _, row in df.iterrows():
        texto = str(row.get("texto", ""))
        m = patron.search(texto)
        if not m:
            continue
        fecha_raw = m.group(1)
        fecha = pd.to_datetime(fecha_raw, dayfirst=not fecha_raw[:4].isdigit(), errors="coerce")
        if pd.isna(fecha):
            continue
        filas.append({
            "fecha": fecha.date(),
            "id": row.get("id"),
            "sentimiento_final": row.get("sentimiento_final"),
            "valor_sentimiento": mapa_sent.get(row.get("sentimiento_final"), 0),
            "confianza_final": row.get("confianza_final", 0),
            "texto": texto,
        })

    return pd.DataFrame(filas)


def lista_desde_textarea(texto: str) -> list[str]:
    return [x.strip() for x in texto.splitlines() if x.strip()]


def dict_lexico_desde_textarea(texto: str, valor_defecto: float) -> dict[str, float]:
    salida = {}
    for linea in texto.splitlines():
        linea = linea.strip()
        if not linea:
            continue
        if ";" in linea:
            palabra, peso = linea.split(";", 1)
        elif "," in linea:
            palabra, peso = linea.split(",", 1)
        else:
            palabra, peso = linea, str(valor_defecto)
        try:
            salida[palabra.strip()] = float(peso.strip())
        except ValueError:
            salida[palabra.strip()] = valor_defecto
    return salida


def aspectos_desde_textarea(texto: str) -> dict[str, list[str]]:
    """Lee aspectos en formato: Aspecto: palabra1, palabra2, expresión compuesta."""
    aspectos: dict[str, list[str]] = {}
    for linea in texto.splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        if ":" not in linea:
            continue
        aspecto, palabras = linea.split(":", 1)
        aspecto = aspecto.strip()
        activadores = [p.strip() for p in re.split(r"[,;]", palabras) if p.strip()]
        if aspecto and activadores:
            aspectos[aspecto] = activadores
    return aspectos


def corpus_desde_textarea(texto: str) -> list[list[Any]]:
    """Lee corpus supervisado: texto;sentimiento. Sentimiento acepta 1/0 o positivo/negativo."""
    corpus = []
    mapa = {"positivo": 1, "positiva": 1, "pos": 1, "1": 1, "negativo": 0, "negativa": 0, "neg": 0, "0": 0}
    for linea in texto.splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        if ";" not in linea:
            continue
        texto_linea, etiqueta = linea.rsplit(";", 1)
        etiqueta_norm = normalizar(etiqueta)
        if texto_linea.strip() and etiqueta_norm in mapa:
            corpus.append([texto_linea.strip(), mapa[etiqueta_norm]])
    return corpus


def corpus_a_clave_cache(corpus: list[list[Any]] | None) -> tuple[tuple[str, int], ...]:
    if not corpus:
        return tuple()
    return tuple((str(t), int(s)) for t, s in corpus)


def fusionar_recursos(base: dict[str, Any], extra: dict[str, Any] | None) -> dict[str, Any]:
    recursos = json.loads(json.dumps(base, ensure_ascii=False))
    if not extra:
        return recursos

    for clave in ["personas", "personajes", "obras", "organizaciones", "lugares", "menciones"]:
        recursos[clave] = sorted(set(recursos.get(clave, [])) | set(extra.get(clave, [])))

    if "aspectos" in extra and isinstance(extra["aspectos"], dict):
        for aspecto, palabras in extra["aspectos"].items():
            recursos.setdefault("aspectos", {})[aspecto] = sorted(set(recursos.get("aspectos", {}).get(aspecto, [])) | set(palabras))

    return recursos


def leer_recursos_json(archivo) -> dict[str, Any] | None:
    if archivo is None:
        return None
    try:
        contenido = archivo.read().decode("utf-8", errors="ignore")
        data = json.loads(contenido)
        if not isinstance(data, dict):
            st.warning("El JSON de recursos debe ser un objeto/diccionario.")
            return None
        return data
    except Exception as e:
        st.warning(f"No se pudieron leer los recursos JSON: {e}")
        return None


def plantilla_recursos_json(recursos: dict[str, Any]) -> bytes:
    plantilla = {
        "personas": recursos.get("personas", []),
        "personajes": recursos.get("personajes", []),
        "obras": recursos.get("obras", []),
        "organizaciones": recursos.get("organizaciones", []),
        "lugares": recursos.get("lugares", []),
        "menciones": recursos.get("menciones", []),
        "aspectos": recursos.get("aspectos", {}),
    }
    return json.dumps(plantilla, ensure_ascii=False, indent=2).encode("utf-8")



def texto_desde_lista(valores: list[str] | None) -> str:
    return "\n".join(str(v).strip() for v in (valores or []) if str(v).strip())


def texto_desde_lexico(lexico: dict[str, float] | list[str] | None) -> str:
    if not lexico:
        return ""
    if isinstance(lexico, list):
        return "\n".join(str(x).strip() for x in lexico if str(x).strip())
    return "\n".join(f"{palabra};{peso}" for palabra, peso in lexico.items())


def texto_desde_aspectos(aspectos: dict[str, list[str]] | None) -> str:
    if not aspectos:
        return ""
    lineas = []
    for aspecto, activadores in aspectos.items():
        if isinstance(activadores, str):
            activadores_txt = activadores
        else:
            activadores_txt = ", ".join(str(x) for x in activadores)
        lineas.append(f"{aspecto}: {activadores_txt}")
    return "\n".join(lineas)


def texto_desde_corpus(corpus: list[list[Any]] | list[str] | None) -> str:
    if not corpus:
        return ""
    lineas = []
    for item in corpus:
        if isinstance(item, str):
            lineas.append(item)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            etiqueta = "positivo" if int(item[1]) == 1 else "negativo"
            lineas.append(f"{item[0]};{etiqueta}")
    return "\n".join(lineas)


def leer_configuracion_textlab(archivo) -> dict[str, Any]:
    if archivo is None:
        return {}
    try:
        data = json.loads(archivo.read().decode("utf-8", errors="ignore"))
        if not isinstance(data, dict):
            st.warning("La configuración importada debe ser un objeto JSON.")
            return {}
        return data
    except Exception as e:
        st.warning(f"No se pudo leer la configuración TextLab: {e}")
        return {}


def construir_configuracion_textlab(
    dominio_base: str,
    textos: list[str],
    personas: list[str],
    organizaciones: list[str],
    lugares: list[str],
    menciones: list[str],
    aspectos: dict[str, list[str]],
    lexico_pos: dict[str, float],
    lexico_neg: dict[str, float],
    corpus: list[list[Any]],
) -> bytes:
    config = {
        "app": "TextLab Pro",
        "version": APP_VERSION,
        "dominio_base": dominio_base,
        "textos": textos,
        "recursos": {
            "personas": personas,
            "organizaciones": organizaciones,
            "lugares": lugares,
            "menciones": menciones,
            "aspectos": aspectos,
        },
        "lexico": {
            "positivo": lexico_pos,
            "negativo": lexico_neg,
        },
        "corpus_supervisado": corpus,
    }
    return json.dumps(config, ensure_ascii=False, indent=2).encode("utf-8")


def clase_counts(corpus: list[list[Any]]) -> dict[int, int]:
    contador = Counter(int(etiqueta) for _, etiqueta in corpus)
    return {0: contador.get(0, 0), 1: contador.get(1, 0)}


def obtener_lexicos_dominio(nombre_dominio: str, extra_pos: dict[str, float] | None = None, extra_neg: dict[str, float] | None = None):
    """Une léxico base, léxico específico de dominio y léxico manual del usuario."""
    extra_pos = extra_pos or {}
    extra_neg = extra_neg or {}
    especifico = LEXICOS_DOMINIO.get(nombre_dominio, {})
    lexico_pos = {**LEXICO_POSITIVO_BASE, **especifico.get("positivo", {}), **extra_pos}
    lexico_neg = {**LEXICO_NEGATIVO_BASE, **especifico.get("negativo", {}), **extra_neg}
    return lexico_pos, lexico_neg


@st.cache_resource(show_spinner=False)
def cargar_transformer_sentimiento(nombre_modelo: str):
    """Carga opcional de Transformer. Si no están transformers/torch, devuelve None sin romper la app."""
    if hf_pipeline is None:
        return None, "transformers no está instalado"
    try:
        modelo = hf_pipeline("sentiment-analysis", model=nombre_modelo, truncation=True)
        return modelo, None
    except Exception as e:
        return None, str(e)


def normalizar_etiqueta_transformer(label: str) -> str:
    l = str(label).lower()
    if l in {"pos", "positive", "positivo", "p"} or "pos" in l:
        return "positivo"
    if l in {"neg", "negative", "negativo", "n"} or "neg" in l:
        return "negativo"
    if l in {"neu", "neutral", "neutro"} or "neu" in l:
        return "neutro"
    # Algunos modelos devuelven LABEL_0, LABEL_1, LABEL_2. En cardiff/xlm-roberta suele ser 0 neg, 1 neutral, 2 pos.
    mapa_label = {"label_0": "negativo", "label_1": "neutro", "label_2": "positivo"}
    return mapa_label.get(l, l)


def predecir_transformer(texto: str, nombre_modelo: str, max_caracteres: int = 1200):
    modelo, error = cargar_transformer_sentimiento(nombre_modelo)
    if modelo is None:
        return "no disponible", 0.0, f"Transformer no disponible: {error}"
    try:
        texto_modelo = str(texto)[:max_caracteres]
        if torch is not None:
            with torch.no_grad():
                salida = modelo(texto_modelo)[0]
        else:
            salida = modelo(texto_modelo)[0]
        etiqueta = normalizar_etiqueta_transformer(salida.get("label", ""))
        confianza = float(salida.get("score", 0.0))
        return etiqueta, confianza, ""
    except Exception as e:
        return "no disponible", 0.0, f"Error en Transformer: {e}"


def predecir_transformer_lote(
    textos: list[str],
    nombre_modelo: str,
    max_caracteres: int = 1200,
    batch_size: int = 8,
    usar_transformers: bool = True,
) -> list[tuple[str, float, str]]:
    """Predicción por lotes para reducir sobrecarga cuando hay muchos textos."""
    if not usar_transformers:
        return [("no disponible", 0.0, "Transformer desactivado por el usuario") for _ in textos]

    modelo, error = cargar_transformer_sentimiento(nombre_modelo)
    if modelo is None:
        return [("no disponible", 0.0, f"Transformer no disponible: {error}") for _ in textos]

    textos_modelo = [str(t)[:max_caracteres] for t in textos]
    try:
        if torch is not None:
            with torch.no_grad():
                salidas = modelo(textos_modelo, batch_size=batch_size, truncation=True)
        else:
            salidas = modelo(textos_modelo, batch_size=batch_size, truncation=True)

        resultados = []
        for salida in salidas:
            etiqueta = normalizar_etiqueta_transformer(salida.get("label", ""))
            confianza = float(salida.get("score", 0.0))
            resultados.append((etiqueta, confianza, ""))
        return resultados
    except Exception as e:
        aviso = f"Error en Transformer por lotes: {e}"
        return [predecir_transformer(t, nombre_modelo, max_caracteres=max_caracteres) if usar_transformers else ("no disponible", 0.0, aviso) for t in textos]


# =========================================================
# MODELOS SUPERVISADOS
# =========================================================

@st.cache_resource(show_spinner=False)
def entrenar_modelos(nombre_dominio: str, corpus_personalizado_key: tuple[tuple[str, int], ...] = tuple()):
    if corpus_personalizado_key:
        corpus_train = [[texto, etiqueta] for texto, etiqueta in corpus_personalizado_key]
    else:
        corpus_train = DOMINIOS.get(nombre_dominio, DOMINIOS["General"]).get("corpus_train", [])

    if not corpus_train:
        corpus_train = CORPUS_TRAIN_GENERAL

    df_train = pd.DataFrame(corpus_train, columns=["texto", "sentimiento"])

    modelo_logistico = Pipeline([
        ("vectorizador", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), min_df=1, max_features=1000)),
        ("clasificador", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")),
    ])

    modelo_bayes = Pipeline([
        ("vectorizador", CountVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), max_features=1000)),
        ("clasificador", MultinomialNB(alpha=1.0)),
    ])

    modelo_logistico.fit(df_train["texto"], df_train["sentimiento"])
    modelo_bayes.fit(df_train["texto"], df_train["sentimiento"])
    return modelo_logistico, modelo_bayes


def predecir_modelo(modelo, texto: str):
    pred = int(modelo.predict([texto])[0])
    probas = modelo.predict_proba([texto])[0]
    etiqueta = "positivo" if pred == 1 else "negativo"
    return pred, etiqueta, float(probas.max()), probas.tolist()



def entrenar_modelos_desde_corpus(corpus_train: list[list[Any]]):
    df_train = pd.DataFrame(corpus_train, columns=["texto", "sentimiento"])

    modelo_logistico = Pipeline([
        ("vectorizador", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), min_df=1, max_features=1000)),
        ("clasificador", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")),
    ])

    modelo_bayes = Pipeline([
        ("vectorizador", CountVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), max_features=1000)),
        ("clasificador", MultinomialNB(alpha=1.0)),
    ])

    modelo_logistico.fit(df_train["texto"].astype(str), df_train["sentimiento"].astype(int))
    modelo_bayes.fit(df_train["texto"].astype(str), df_train["sentimiento"].astype(int))
    return modelo_logistico, modelo_bayes


def evaluar_modelos_con_particion(
    nombre_dominio: str,
    corpus_personalizado: list[list[Any]] | None = None,
    test_size: float = 0.20,
    modo_eval_personalizado: str = "Comprobación interna",
):
    """Evalúa modelos clásicos separando comprobación interna y evaluación real.

    En Personalizado no se incorpora ningún corpus fijo: solo se usa lo que carga
    el usuario. Por defecto, la comprobación interna entrena y comprueba sobre
    todo el corpus personalizado para verificar que el modelo aprende ese perfil.
    La evaluación 80/20 queda como opción más exigente e independiente.
    """
    corpus_personalizado = corpus_personalizado or []
    usar_particion = False
    aviso = ""

    if corpus_personalizado:
        counts = clase_counts(corpus_personalizado)
        modo_normalizado = normalizar(modo_eval_personalizado)

        if modo_normalizado.startswith("evaluacion"):
            if len(corpus_personalizado) >= 10 and min(counts.values()) >= 2:
                textos_c = [str(t) for t, _ in corpus_personalizado]
                y_c = [int(y) for _, y in corpus_personalizado]
                X_train, X_eval, y_train, y_eval = train_test_split(
                    textos_c,
                    y_c,
                    test_size=test_size,
                    random_state=42,
                    stratify=y_c,
                )
                corpus_train = [[t, y] for t, y in zip(X_train, y_train)]
                corpus_eval = [[t, y] for t, y in zip(X_eval, y_eval)]
                usar_particion = True
                aviso = "Evaluación 80/20: se entrena con el 80% del corpus personalizado y se evalúa con el 20% reservado."
            else:
                corpus_train = corpus_personalizado
                corpus_eval = corpus_personalizado
                aviso = "Corpus personalizado pequeño o desequilibrado: se usa comprobación interna. Añade más textos equilibrados para activar 80/20."
        else:
            corpus_train = corpus_personalizado
            corpus_eval = corpus_personalizado
            aviso = "Comprobación interna: se entrena y se comprueba sobre todo el corpus personalizado cargado por el usuario."
    else:
        dominio = DOMINIOS.get(nombre_dominio, DOMINIOS["General"])
        corpus_train = dominio.get("corpus_train", []) or CORPUS_TRAIN_GENERAL
        corpus_eval = dominio.get("corpus_eval", []) or CORPUS_EVAL_GENERAL
        aviso = "Sin corpus personalizado: se usa el corpus interno del dominio como referencia didáctica."

    modelo_logistico, modelo_bayes = entrenar_modelos_desde_corpus(corpus_train)
    df_eval = pd.DataFrame(corpus_eval, columns=["texto", "sentimiento_real"])
    resultados = {}

    for nombre, modelo in [("logistica_tfidf", modelo_logistico), ("bayes_vsm", modelo_bayes)]:
        pred = modelo.predict(df_eval["texto"].astype(str))
        proba = modelo.predict_proba(df_eval["texto"].astype(str)).max(axis=1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            df_eval["sentimiento_real"].astype(int), pred, average="weighted", zero_division=0
        )
        df_eval[f"pred_{nombre}"] = pred
        df_eval[f"etiqueta_{nombre}"] = pd.Series(pred).map({1: "positivo", 0: "negativo"})
        df_eval[f"prob_{nombre}"] = proba.round(3)
        resultados[nombre] = {
            "accuracy": accuracy_score(df_eval["sentimiento_real"].astype(int), pred),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "report": classification_report(
                df_eval["sentimiento_real"].astype(int), pred, target_names=["negativo", "positivo"],
                output_dict=True, zero_division=0,
            ),
        }

    info = {
        "aviso": aviso,
        "particion_80_20": usar_particion,
        "n_total_personalizado": len(corpus_personalizado),
        "n_train": len(corpus_train),
        "n_eval": len(corpus_eval),
        "positivos_total": clase_counts(corpus_personalizado).get(1, 0) if corpus_personalizado else None,
        "negativos_total": clase_counts(corpus_personalizado).get(0, 0) if corpus_personalizado else None,
    }
    return df_eval, resultados, info


@st.cache_data(show_spinner=False)
def evaluar_modelos_cached(nombre_dominio: str, corpus_personalizado_key: tuple[tuple[str, int], ...] = tuple()):
    """Evalúa los modelos clásicos evitando romper cuando el dominio no tiene corpus_eval.

    En el dominio Personalizado no hay corpus de evaluación propio. En ese caso:
    - si el usuario ha cargado corpus supervisado, se usa ese corpus solo como comprobación orientativa;
    - si no hay corpus personalizado, se usa el corpus de evaluación General como fallback.
    """
    modelo_logistico, modelo_bayes = entrenar_modelos(nombre_dominio, corpus_personalizado_key)

    if corpus_personalizado_key:
        corpus_eval = [[texto, etiqueta] for texto, etiqueta in corpus_personalizado_key]
        aviso_eval = "Evaluación orientativa sobre el corpus personalizado cargado."
    else:
        corpus_eval = DOMINIOS.get(nombre_dominio, DOMINIOS["General"]).get("corpus_eval", [])
        aviso_eval = "Evaluación sobre el corpus de evaluación del dominio."

    if not corpus_eval:
        corpus_eval = CORPUS_EVAL_GENERAL
        aviso_eval = "Fallback: el dominio no tenía corpus de evaluación; se usa el corpus General."

    df_eval = pd.DataFrame(corpus_eval, columns=["texto", "sentimiento_real"])
    resultados = {}

    for nombre, modelo in [("logistica_tfidf", modelo_logistico), ("bayes_vsm", modelo_bayes)]:
        pred = modelo.predict(df_eval["texto"].astype(str))
        proba = modelo.predict_proba(df_eval["texto"].astype(str)).max(axis=1)
        df_eval[f"pred_{nombre}"] = pred
        df_eval[f"etiqueta_{nombre}"] = pd.Series(pred).map({1: "positivo", 0: "negativo"})
        df_eval[f"prob_{nombre}"] = proba.round(3)
        resultados[nombre] = {
            "accuracy": accuracy_score(df_eval["sentimiento_real"], pred),
            "report": classification_report(
                df_eval["sentimiento_real"], pred, target_names=["negativo", "positivo"],
                output_dict=True, zero_division=0,
            ),
            "aviso_eval": aviso_eval,
        }
    df_eval["aviso_eval"] = aviso_eval
    return df_eval, resultados


def comparar_modelos_textos_actuales(
    textos: list[str],
    nombre_dominio: str,
    lexico_pos: dict[str, float],
    lexico_neg: dict[str, float],
    modelo_transformer: str | None = None,
    modelo_transformer_comparador: str | None = None,
    comparar_transformers: bool = True,
    corpus_personalizado: list[list[Any]] | None = None,
    umbral_confianza: float = 0.60,
    usar_transformers: bool = True,
    max_caracteres_transformer: int = 1200,
    batch_size_transformer: int = 8,
) -> pd.DataFrame:
    """Compara modelos sobre los mismos textos cargados en la aplicación.

    Esta función no calcula métricas de evaluación porque los textos activos
    normalmente no tienen etiqueta real. Su objetivo es mantener la coherencia
    metodológica entre pestañas: Modelos trabaja con la misma muestra que
    Text mining, Entidades, Aspectos, Sentimientos y Polaridad/Subjetividad.
    """
    if modelo_transformer is None:
        modelo_transformer = MODELO_PRINCIPAL_SENTIMIENTO
    if modelo_transformer_comparador is None:
        modelo_transformer_comparador = MODELO_COMPARADOR_SENTIMIENTO

    df_sent = dataframe_sentimientos(
        textos=textos,
        nombre_dominio=nombre_dominio,
        lexico_pos=lexico_pos,
        lexico_neg=lexico_neg,
        motor_sentimiento="Transformer avanzado",
        modelo_transformer=modelo_transformer,
        umbral_confianza=umbral_confianza,
        corpus_personalizado=corpus_personalizado,
        modelo_transformer_comparador=modelo_transformer_comparador,
        comparar_transformers=comparar_transformers,
        usar_transformers=usar_transformers,
        max_caracteres_transformer=max_caracteres_transformer,
        batch_size_transformer=batch_size_transformer,
    )

    columnas = [
        "id",
        "texto",
        "sentimiento_final",
        "confianza_final",
        "transformer_principal",
        "confianza_transformer_principal",
        "transformer_comparador",
        "confianza_transformer_comparador",
        "logistica",
        "prob_logistica",
        "bayes",
        "prob_bayes",
        "lexico",
        "puntuacion_lexica",
        "fuerza_lexica",
        "criterio_final",
        "evidencias_lexicas",
        "acuerdo_logistica_bayes",
        "acuerdo_transformers",
        "acuerdo_global_aprox",
        "aviso",
    ]
    columnas = [c for c in columnas if c in df_sent.columns]
    return df_sent[columnas].copy()


# =========================================================
# SENTIMIENTO LÉXICO E HÍBRIDO
# =========================================================

def sentimiento_por_lexico(texto: str, lexico_pos: dict[str, float], lexico_neg: dict[str, float]):
    texto_limpio = limpiar_texto(texto)
    tokens = texto_limpio.split()

    lex_total = {}
    lex_total.update({limpiar_texto(k): v for k, v in lexico_pos.items()})
    lex_total.update({limpiar_texto(k): v for k, v in lexico_neg.items()})

    puntuacion = 0.0
    evidencias = []
    expresiones_usadas = set()

    for expr, valor in sorted(lex_total.items(), key=lambda x: len(x[0]), reverse=True):
        if " " in expr and re.search(rf"\b{re.escape(expr)}\b", texto_limpio):
            puntuacion += valor
            evidencias.append(f"{expr} ({valor:+.1f})")
            expresiones_usadas.update(expr.split())

    for i, tok in enumerate(tokens):
        if tok not in lex_total or tok in expresiones_usadas:
            continue
        valor = lex_total[tok]
        intensificador = 1.0
        if i > 0 and tokens[i - 1] in INTENSIFICADORES:
            intensificador = INTENSIFICADORES[tokens[i - 1]]

        contexto_previo = tokens[max(0, i - 3):i]
        if any(n in contexto_previo for n in NEGADORES):
            valor *= -0.8

        valor_final = valor * intensificador
        puntuacion += valor_final
        evidencia = f"{tok} ({valor_final:+.1f})"
        if intensificador != 1.0:
            evidencia += f" [x{intensificador}]"
        evidencias.append(evidencia)

    fuerza = min(1.0, abs(puntuacion) / 3.5)
    if puntuacion > 0.25:
        return 1, "positivo", round(puntuacion, 3), round(fuerza, 3), ", ".join(evidencias[:6]) or "Sin evidencia clara"
    if puntuacion < -0.25:
        return 0, "negativo", round(puntuacion, 3), round(fuerza, 3), ", ".join(evidencias[:6]) or "Sin evidencia clara"
    return None, "neutro", round(puntuacion, 3), round(fuerza, 3), ", ".join(evidencias[:6]) or "Sin evidencia clara"


def sentimiento_hibrido(etiqueta_modelo: str, proba_modelo: float, etiqueta_lexico: str, fuerza_lexica: float):
    if etiqueta_lexico != "neutro" and fuerza_lexica >= 0.50:
        return etiqueta_lexico, "léxico fuerte"
    if etiqueta_lexico == etiqueta_modelo:
        return etiqueta_modelo, "coinciden modelo y léxico"
    if proba_modelo >= 0.80:
        return etiqueta_modelo, "modelo con probabilidad alta"
    if etiqueta_lexico != "neutro":
        return etiqueta_lexico, "discrepancia: se prioriza léxico"
    return etiqueta_modelo, "solo modelo"


# =========================================================
# ENTIDADES CON SPACY + RECURSOS DE DOMINIO
# =========================================================

def construir_patrones_spacy(recursos: dict[str, Any]) -> list[dict[str, str]]:
    patrones = []
    for nombre in recursos.get("personas", []):
        patrones.append({"label": "PER", "pattern": nombre})
    for nombre in recursos.get("personajes", []):
        patrones.append({"label": "PER", "pattern": nombre})
    for obra in recursos.get("obras", []):
        patrones.append({"label": "WORK_OF_ART", "pattern": obra})
    for org in recursos.get("organizaciones", []):
        patrones.append({"label": "ORG", "pattern": org})
    for lugar in recursos.get("lugares", []):
        patrones.append({"label": "LOC", "pattern": lugar})
    return patrones


@st.cache_resource(show_spinner=False)
def cargar_spacy(patrones_json: str):
    """Carga spaCy con fallback. El argumento JSON permite cachear por recursos."""
    if spacy is None:
        return None, "spaCy no instalado"

    modelos = ["es_core_news_lg", "es_core_news_md", "es_core_news_sm"]
    nlp = None
    modo = ""
    for modelo in modelos:
        try:
            nlp = spacy.load(modelo)
            modo = f"spaCy {modelo}"
            break
        except Exception:
            continue

    if nlp is None:
        nlp = spacy.blank("es")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        modo = "spaCy blank(es) + reglas propias"

    try:
        patrones = json.loads(patrones_json)
    except Exception:
        patrones = []

    if patrones:
        if "entity_ruler" in nlp.pipe_names:
            nlp.remove_pipe("entity_ruler")
        posicion = {"before": "ner"} if "ner" in nlp.pipe_names else {}
        ruler = nlp.add_pipe("entity_ruler", **posicion)
        ruler.add_patterns(patrones)

    return nlp, modo


def extraer_titulos_entre_comillas(texto: str) -> list[str]:
    titulos = re.findall(r"['\"«“]([^'\"»”]{2,80})['\"»”]", texto)
    return [t.strip() for t in titulos if t.strip()]


def extraer_entidades(texto: str, recursos: dict[str, Any], incluir_menciones: bool = True) -> dict[str, list[str]]:
    entidades = defaultdict(set)
    patrones = construir_patrones_spacy(recursos)
    nlp, _ = cargar_spacy(json.dumps(patrones, ensure_ascii=False, sort_keys=True))

    for titulo in extraer_titulos_entre_comillas(texto):
        entidades["Títulos / obras"].add(titulo)

    if nlp is not None:
        doc = nlp(texto)
        for ent in doc.ents:
            valor = ent.text.strip()
            if len(valor) < 2:
                continue
            categoria = ETIQUETAS_SPACY_ES.get(ent.label_, "Otras entidades")
            entidades[categoria].add(valor)

    if incluir_menciones:
        texto_limpio = limpiar_texto(texto)
        for m in recursos.get("menciones", []):
            if re.search(rf"\b{re.escape(limpiar_texto(m))}\b", texto_limpio):
                entidades["Menciones de dominio"].add(m)

    return {k: sorted(list(v)) for k, v in entidades.items() if v}


def entidades_a_texto(entidades: dict[str, list[str]]) -> str:
    if not entidades:
        return "Ninguna"
    return " | ".join(f"{tipo}: {', '.join(valores)}" for tipo, valores in entidades.items())


def dataframe_entidades(textos: list[str], recursos: dict[str, Any], incluir_menciones: bool = True):
    filas = []
    contador = Counter()
    patrones = construir_patrones_spacy(recursos)
    _, modo = cargar_spacy(json.dumps(patrones, ensure_ascii=False, sort_keys=True))

    for i, texto in enumerate(textos, 1):
        entidades = extraer_entidades(texto, recursos, incluir_menciones)
        for tipo, valores in entidades.items():
            for valor in valores:
                contador[(tipo, valor)] += 1
        filas.append({"id": i, "texto": texto, "entidades": entidades_a_texto(entidades), "motor": modo})

    df_detalle = pd.DataFrame(filas)
    df_freq = pd.DataFrame([
        {"tipo": tipo, "entidad": entidad, "frecuencia": frecuencia}
        for (tipo, entidad), frecuencia in contador.most_common()
    ])
    return df_detalle, df_freq


# =========================================================
# ASPECTOS
# =========================================================

def detectar_aspectos(texto: str, aspectos_dict: dict[str, list[str]]) -> list[dict[str, str]]:
    texto_limpio = limpiar_texto(texto)
    resultados = []
    for aspecto, palabras in aspectos_dict.items():
        activadores = []
        for palabra in palabras:
            palabra_limpia = limpiar_texto(palabra)
            if re.search(rf"\b{re.escape(palabra_limpia)}\b", texto_limpio):
                activadores.append(palabra)
        if activadores:
            resultados.append({"aspecto": aspecto, "activadores": ", ".join(sorted(set(activadores)))})
    if not resultados:
        resultados.append({"aspecto": "Sin aspecto claro", "activadores": ""})
    return resultados


def aspectos_a_texto(aspectos: list[dict[str, str]]) -> str:
    return ", ".join(a["aspecto"] for a in aspectos)


def dataframe_aspectos(textos: list[str], aspectos_dict: dict[str, list[str]]):
    filas = []
    contador = Counter()
    for i, texto in enumerate(textos, 1):
        aspectos = detectar_aspectos(texto, aspectos_dict)
        for a in aspectos:
            if a["aspecto"] != "Sin aspecto claro":
                contador[a["aspecto"]] += 1
        filas.append({
            "id": i,
            "texto": texto,
            "aspectos": aspectos_a_texto(aspectos),
            "activadores": " | ".join(f"{a['aspecto']}: {a['activadores']}" for a in aspectos if a["activadores"]),
        })
    df_detalle = pd.DataFrame(filas)
    df_freq = pd.DataFrame(contador.items(), columns=["aspecto", "frecuencia"]).sort_values("frecuencia", ascending=False) if contador else pd.DataFrame(columns=["aspecto", "frecuencia"])
    return df_detalle, df_freq


# =========================================================
# TEXT MINING Y REDES
# =========================================================

@st.cache_data(show_spinner=False)
def obtener_frecuencias(textos: list[str], ngram_range=(1, 1), top_n: int = 20, min_df: int = 1) -> pd.DataFrame:
    try:
        vectorizador = CountVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words=list({normalizar(s) for s in STOPWORDS}),
            ngram_range=ngram_range,
            min_df=min_df,
            token_pattern=r"(?u)\b[a-záéíóúüñ]{3,}\b",
        )
        matriz = vectorizador.fit_transform(textos)
        terminos = vectorizador.get_feature_names_out()
        frecuencias = matriz.sum(axis=0).A1
        df = pd.DataFrame({"termino": terminos, "frecuencia": frecuencias})
        return df.sort_values("frecuencia", ascending=False).head(top_n)
    except ValueError:
        return pd.DataFrame(columns=["termino", "frecuencia"])


@st.cache_data(show_spinner=False)
def obtener_tfidf(textos: list[str], top_n: int = 20, modo: str = "Solo palabras", min_df: int = 1) -> pd.DataFrame:
    ngram_range = (1, 1) if modo == "Solo palabras" else (1, 2)
    try:
        vectorizador = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words=list({normalizar(s) for s in STOPWORDS}),
            ngram_range=ngram_range,
            min_df=min_df,
            token_pattern=r"(?u)\b[a-záéíóúüñ]{3,}\b",
        )
        matriz = vectorizador.fit_transform(textos)
        terminos = vectorizador.get_feature_names_out()
        pesos = matriz.mean(axis=0).A1
        df = pd.DataFrame({"termino": terminos, "tfidf_medio": pesos})
        return df.sort_values("tfidf_medio", ascending=False).head(top_n)
    except ValueError:
        return pd.DataFrame(columns=["termino", "tfidf_medio"])


@st.cache_data(show_spinner=False)
def obtener_asociaciones(textos: list[str], top_n: int = 20, modo: str = "Documento", ventana: int = 4, min_cooc: int = 1) -> pd.DataFrame:
    pares = Counter()
    for texto in textos:
        palabras = tokenizar(texto)
        if modo == "Documento":
            unidades = sorted(set(palabras))
            for a, b in combinations(unidades, 2):
                pares[(a, b)] += 1
        elif modo == "Ventana móvil":
            for i, palabra in enumerate(palabras):
                bloque = palabras[i + 1:i + ventana]
                for otra in bloque:
                    if palabra != otra:
                        a, b = sorted([palabra, otra])
                        pares[(a, b)] += 1
        else:  # Adyacencia
            for i in range(len(palabras) - 1):
                a, b = sorted([palabras[i], palabras[i + 1]])
                if a != b:
                    pares[(a, b)] += 1

    pares = Counter({k: v for k, v in pares.items() if v >= min_cooc})
    if not pares:
        return pd.DataFrame(columns=["termino_1", "termino_2", "coocurrencias"])
    return pd.DataFrame([
        {"termino_1": a, "termino_2": b, "coocurrencias": f}
        for (a, b), f in pares.most_common(top_n)
    ])


@st.cache_data(show_spinner=False)
def palabras_asociadas_a(textos: list[str], termino_objetivo: str, ventana: int = 4, top_n: int = 20, min_freq: int = 1) -> pd.DataFrame:
    """Cuenta las palabras que aparecen cerca de un término de referencia."""
    objetivo = limpiar_texto(termino_objetivo)
    if not objetivo:
        return pd.DataFrame(columns=["palabra_asociada", "frecuencia"])

    contador = Counter()
    for texto in textos:
        tokens = tokenizar(texto)
        for i, tok in enumerate(tokens):
            if tok == objetivo:
                inicio = max(0, i - ventana)
                fin = min(len(tokens), i + ventana + 1)
                for vecino in tokens[inicio:fin]:
                    if vecino != objetivo:
                        contador[vecino] += 1

    contador = Counter({palabra: freq for palabra, freq in contador.items() if freq >= min_freq})
    if not contador:
        return pd.DataFrame(columns=["palabra_asociada", "frecuencia"])
    return pd.DataFrame(contador.most_common(top_n), columns=["palabra_asociada", "frecuencia"])


@st.cache_data(show_spinner=False)
def kwic_termino(textos: list[str], termino_objetivo: str, ventana: int = 6, max_resultados: int = 50) -> pd.DataFrame:
    """Concordancias KWIC: muestra el término en su contexto inmediato."""
    objetivo = limpiar_texto(termino_objetivo)
    if not objetivo:
        return pd.DataFrame(columns=["id", "izquierda", "termino", "derecha", "texto"])

    filas = []
    for idx, texto in enumerate(textos, 1):
        tokens_originales = re.findall(r"\b[\wáéíóúüñÁÉÍÓÚÜÑ]+\b", str(texto), flags=re.UNICODE)
        tokens_limpios = [limpiar_texto(t) for t in tokens_originales]
        for i, tok in enumerate(tokens_limpios):
            if tok == objetivo:
                izq = " ".join(tokens_originales[max(0, i - ventana):i])
                der = " ".join(tokens_originales[i + 1:i + ventana + 1])
                filas.append({
                    "id": idx,
                    "izquierda": izq,
                    "termino": tokens_originales[i],
                    "derecha": der,
                    "texto": texto,
                })
                if len(filas) >= max_resultados:
                    return pd.DataFrame(filas)
    return pd.DataFrame(filas, columns=["id", "izquierda", "termino", "derecha", "texto"])


@st.cache_data(show_spinner=False)
def asociaciones_pmi(textos: list[str], top_n: int = 20, ventana: int = 4, min_cooc: int = 2) -> pd.DataFrame:
    """Calcula asociaciones con PMI sobre ventanas móviles."""
    freq = Counter()
    pares = Counter()
    total_tokens = 0

    for texto in textos:
        tokens = tokenizar(texto)
        total_tokens += len(tokens)
        freq.update(tokens)
        for i, palabra in enumerate(tokens):
            bloque = tokens[i + 1:i + ventana + 1]
            for otra in bloque:
                if palabra != otra:
                    a, b = sorted([palabra, otra])
                    pares[(a, b)] += 1

    if total_tokens == 0 or not pares:
        return pd.DataFrame(columns=["termino_1", "termino_2", "coocurrencias", "pmi"])

    filas = []
    total_pares = sum(pares.values())
    for (a, b), cooc in pares.items():
        if cooc < min_cooc or freq[a] == 0 or freq[b] == 0:
            continue
        p_ab = cooc / total_pares
        p_a = freq[a] / total_tokens
        p_b = freq[b] / total_tokens
        pmi = math.log2(p_ab / (p_a * p_b)) if p_a * p_b > 0 else 0
        filas.append({"termino_1": a, "termino_2": b, "coocurrencias": cooc, "pmi": round(pmi, 3)})

    if not filas:
        return pd.DataFrame(columns=["termino_1", "termino_2", "coocurrencias", "pmi"])
    return pd.DataFrame(filas).sort_values(["pmi", "coocurrencias"], ascending=False).head(top_n)


def mostrar_red_centrada(termino_objetivo: str, df_asoc_obj: pd.DataFrame):
    """Dibuja una red estrella con un término central y sus palabras asociadas."""
    if df_asoc_obj.empty:
        st.info("No hay asociaciones suficientes para dibujar la red centrada.")
        return

    centro = limpiar_texto(termino_objetivo)
    palabras = df_asoc_obj["palabra_asociada"].tolist()
    frecuencias = df_asoc_obj["frecuencia"].tolist()
    n = len(palabras)

    fig = go.Figure()
    edge_x, edge_y = [], []
    node_x, node_y, node_text, node_size = [0], [0], [centro], [26]

    for i, (palabra, freq) in enumerate(zip(palabras, frecuencias)):
        angulo = 2 * math.pi * i / max(n, 1)
        x, y = math.cos(angulo), math.sin(angulo)
        edge_x += [0, x, None]
        edge_y += [0, y, None]
        node_x.append(x)
        node_y.append(y)
        node_text.append(palabra)
        node_size.append(12 + min(freq * 3, 30))

    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1), hoverinfo="none"))
    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_text,
        textposition="top center",
        marker=dict(size=node_size, color=node_size, colorscale="Viridis", showscale=False),
        hoverinfo="text",
    ))
    fig.update_layout(
        title=f"Red centrada en: {termino_objetivo}",
        showlegend=False,
        height=520,
        margin=dict(l=0, r=0, t=45, b=0),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
    )
    st.plotly_chart(fig, use_container_width=True)


@st.cache_data(show_spinner=False)
def frecuencias_para_nube(textos: list[str], min_freq: int = 1) -> dict[str, int]:
    contador = Counter()
    for texto in textos:
        contador.update(tokenizar(texto, min_len=3, remove_stopwords=True))
    return {palabra: freq for palabra, freq in contador.items() if freq >= min_freq}


@st.cache_data(show_spinner=False)
def generar_nube_palabras(textos: list[str], max_words: int = 100, color_tema: str = "viridis", min_freq: int = 1):
    try:
        from wordcloud import WordCloud
    except ImportError as e:
        return None, {}, f"wordcloud no está instalado: {e}"

    try:
        freqs = frecuencias_para_nube(textos, min_freq=min_freq)
        if not freqs:
            return None, {}, "No hay palabras suficientes con esos filtros."
        nube = WordCloud(
            width=950,
            height=460,
            background_color="white",
            max_words=max_words,
            colormap=color_tema,
            collocations=False,
            min_font_size=8,
            max_font_size=105,
            random_state=42,
        ).generate_from_frequencies(freqs)
        return nube, freqs, None
    except Exception as e:
        return None, {}, f"Error real al generar la nube: {e}"


def mostrar_grafico_barras_plotly(df: pd.DataFrame, x: str, y: str, titulo: str, color: str | None = None):
    if df.empty:
        st.info("No hay suficientes datos para el gráfico.")
        return
    fig = px.bar(
        df.sort_values(x, ascending=True), x=x, y=y, orientation="h", title=titulo,
        color=color if color and color in df.columns else None, color_continuous_scale="Viridis", text=x,
    )
    fig.update_layout(height=420, showlegend=False, margin=dict(l=0, r=0, t=45, b=0))
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)


def calcular_posiciones_red(nodos: list[str], aristas: list[tuple[str, str, int]], layout: str = "Automático") -> dict[str, tuple[float, float]]:
    """Calcula posiciones sin depender de networkx.

    - Circular: coloca los nodos en circunferencia.
    - Automático: usa una simulación sencilla de fuerzas, suficiente para redes pequeñas/medias.
    """
    n = len(nodos)
    if n == 0:
        return {}

    posiciones = {}
    for i, nodo in enumerate(nodos):
        angulo = 2 * math.pi * i / n
        posiciones[nodo] = [math.cos(angulo), math.sin(angulo)]

    if layout != "Automático" or n <= 2:
        return {k: (v[0], v[1]) for k, v in posiciones.items()}

    vecinos = defaultdict(list)
    for a, b, peso in aristas:
        vecinos[a].append((b, peso))
        vecinos[b].append((a, peso))

    # Simulación muy ligera tipo fuerza: atracción entre conectados y repulsión global.
    # Evita añadir networkx, que está dando error en Python 3.14.
    for _ in range(120):
        desplazamientos = {nodo: [0.0, 0.0] for nodo in nodos}

        for i, a in enumerate(nodos):
            xa, ya = posiciones[a]
            for b in nodos[i + 1:]:
                xb, yb = posiciones[b]
                dx, dy = xa - xb, ya - yb
                dist2 = dx * dx + dy * dy + 0.01
                fuerza = 0.015 / dist2
                desplazamientos[a][0] += dx * fuerza
                desplazamientos[a][1] += dy * fuerza
                desplazamientos[b][0] -= dx * fuerza
                desplazamientos[b][1] -= dy * fuerza

        for a, lista_vecinos in vecinos.items():
            xa, ya = posiciones[a]
            for b, peso in lista_vecinos:
                xb, yb = posiciones[b]
                dx, dy = xb - xa, yb - ya
                factor = min(0.018 * peso, 0.12)
                desplazamientos[a][0] += dx * factor
                desplazamientos[a][1] += dy * factor

        for nodo in nodos:
            posiciones[nodo][0] += max(-0.05, min(0.05, desplazamientos[nodo][0]))
            posiciones[nodo][1] += max(-0.05, min(0.05, desplazamientos[nodo][1]))

    return {k: (v[0], v[1]) for k, v in posiciones.items()}


def mostrar_red_coocurrencias(df_asoc: pd.DataFrame, layout: str = "Automático"):
    if df_asoc.empty:
        st.info("No hay asociaciones suficientes para dibujar la red.")
        return

    nodos = sorted(set(df_asoc["termino_1"]).union(set(df_asoc["termino_2"])))
    if not nodos:
        st.info("No hay nodos para representar.")
        return

    pesos = Counter()
    aristas = []
    for _, row in df_asoc.iterrows():
        peso = int(row["coocurrencias"])
        a, b = row["termino_1"], row["termino_2"]
        pesos[a] += peso
        pesos[b] += peso
        aristas.append((a, b, peso))

    posiciones = calcular_posiciones_red(nodos, aristas, layout=layout)

    edge_x, edge_y = [], []
    for a, b, _peso in aristas:
        x0, y0 = posiciones[a]
        x1, y1 = posiciones[b]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    node_x = [posiciones[n][0] for n in nodos]
    node_y = [posiciones[n][1] for n in nodos]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1), hoverinfo="none"))
    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=nodos,
        textposition="top center",
        marker=dict(size=[12 + pesos[n] * 2 for n in nodos], color=[pesos[n] for n in nodos], colorscale="Viridis", showscale=True, colorbar=dict(title="Peso")),
        hovertext=[f"{nodo}: peso {pesos[nodo]}" for nodo in nodos],
        hoverinfo="text",
    ))
    fig.update_layout(
        title="Red de coocurrencias",
        showlegend=False,
        height=560,
        margin=dict(l=0, r=0, t=45, b=0),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
    )
    st.plotly_chart(fig, use_container_width=True)



# =========================================================
# TRANSFORMERS MODERNOS + LÉXICO EXPLICATIVO
# =========================================================

MODELOS_SENTIMIENTO_TRANSFORMER = {
    "Cardiff XLM-R multilingüe": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "BETO español": "finiteautomata/beto-sentiment-analysis",
}

MODELO_PRINCIPAL_SENTIMIENTO = MODELOS_SENTIMIENTO_TRANSFORMER["Cardiff XLM-R multilingüe"]
MODELO_COMPARADOR_SENTIMIENTO = MODELOS_SENTIMIENTO_TRANSFORMER["BETO español"]


def combinar_transformer_lexico(
    etiqueta_transformer: str,
    confianza_transformer: float,
    etiqueta_lexico: str,
    fuerza_lexica: float,
    fallback_etiqueta: str,
    fallback_confianza: float,
) -> tuple[str, float, str]:
    """Combina el transformer con el léxico sin romper la lógica previa.

    Regla general:
    - El transformer moderno manda cuando está disponible.
    - El léxico solo corrige si es fuerte y el transformer tiene confianza media/baja.
    - Si el transformer no está disponible, se usa el híbrido clásico anterior.
    """
    if etiqueta_transformer == "no disponible":
        return fallback_etiqueta, fallback_confianza, "fallback híbrido clásico"

    if (
        etiqueta_lexico != "neutro"
        and etiqueta_transformer != etiqueta_lexico
        and fuerza_lexica >= 0.65
        and confianza_transformer < 0.70
    ):
        return etiqueta_lexico, max(confianza_transformer, fuerza_lexica), "léxico fuerte corrige transformer de confianza media/baja"

    return etiqueta_transformer, confianza_transformer, "Transformer principal + léxico explicativo"

# =========================================================
# DATAFRAMES DE RESULTADOS
# =========================================================

def dataframe_sentimientos(
    textos: list[str],
    nombre_dominio: str,
    lexico_pos: dict[str, float],
    lexico_neg: dict[str, float],
    motor_sentimiento: str = "Transformer avanzado",
    modelo_transformer: str = MODELO_PRINCIPAL_SENTIMIENTO,
    umbral_confianza: float = 0.60,
    corpus_personalizado: list[list[Any]] | None = None,
    modelo_transformer_comparador: str = MODELO_COMPARADOR_SENTIMIENTO,
    comparar_transformers: bool = True,
    usar_transformers: bool = True,
    max_caracteres_transformer: int = 1200,
    batch_size_transformer: int = 8,
) -> pd.DataFrame:
    """Sentimiento v8.7.2: transformer moderno + comparador opcional + léxico explicativo.

    Motor principal recomendado:
    - Cardiff XLM-R multilingüe: cardiffnlp/twitter-xlm-roberta-base-sentiment.

    Comparador opcional:
    - BETO español: finiteautomata/beto-sentiment-analysis.

    Se conservan los modelos clásicos del dominio para evaluación y fallback,
    y el léxico se mantiene como capa explicativa/correctora.
    """
    corpus_key = corpus_a_clave_cache(corpus_personalizado)
    modelo_logistico, modelo_bayes = entrenar_modelos(nombre_dominio, corpus_key)
    filas = []

    predicciones_transformer = predecir_transformer_lote(
        textos, modelo_transformer, max_caracteres=max_caracteres_transformer,
        batch_size=batch_size_transformer, usar_transformers=usar_transformers
    )
    if comparar_transformers and modelo_transformer_comparador:
        predicciones_comparador = predecir_transformer_lote(
            textos, modelo_transformer_comparador, max_caracteres=max_caracteres_transformer,
            batch_size=batch_size_transformer, usar_transformers=usar_transformers
        )
    else:
        predicciones_comparador = [("no usado", 0.0, "") for _ in textos]

    for i, texto in enumerate(textos, 1):
        _, etiqueta_log, proba_log, _ = predecir_modelo(modelo_logistico, texto)
        _, etiqueta_bayes, proba_bayes, _ = predecir_modelo(modelo_bayes, texto)
        _, etiqueta_lex, punt_lex, fuerza_lex, evidencias = sentimiento_por_lexico(texto, lexico_pos, lexico_neg)
        etiqueta_hib, criterio_hib = sentimiento_hibrido(etiqueta_log, proba_log, etiqueta_lex, fuerza_lex)

        etiqueta_transformer, confianza_transformer, aviso_transformer = predicciones_transformer[i - 1]

        etiqueta_comparador, confianza_comparador, aviso_comparador = predicciones_comparador[i - 1]

        if motor_sentimiento == "Modelo dominio":
            sentimiento_final = etiqueta_log
            confianza_final = proba_log
            criterio_final = f"Modelo clásico entrenado en dominio: {nombre_dominio}"
        elif motor_sentimiento == "Léxico":
            sentimiento_final = etiqueta_lex
            confianza_final = fuerza_lex
            criterio_final = "Léxico ponderado del dominio"
        elif motor_sentimiento == "Híbrido clásico":
            sentimiento_final = etiqueta_hib
            confianza_final = max(proba_log, fuerza_lex)
            criterio_final = criterio_hib
        else:
            sentimiento_final, confianza_final, criterio_final = combinar_transformer_lexico(
                etiqueta_transformer,
                confianza_transformer,
                etiqueta_lex,
                fuerza_lex,
                etiqueta_hib,
                max(proba_log, fuerza_lex),
            )

        avisos = []
        if aviso_transformer:
            avisos.append(aviso_transformer)
        if aviso_comparador:
            avisos.append(f"Comparador: {aviso_comparador}")
        if confianza_final < umbral_confianza:
            avisos.append("⚠️ Baja confianza: revisar manualmente")
        if etiqueta_lex != "neutro" and sentimiento_final not in {"no disponible", etiqueta_lex}:
            avisos.append("⚠️ Discrepancia modelo/léxico")
        if etiqueta_comparador not in {"no usado", "no disponible"} and etiqueta_transformer not in {"no disponible", etiqueta_comparador}:
            avisos.append("⚠️ Cardiff/BETO no coinciden")

        etiquetas_para_acuerdo = [etiqueta_log, etiqueta_bayes]
        if etiqueta_lex != "neutro":
            etiquetas_para_acuerdo.append(etiqueta_lex)
        if etiqueta_transformer != "no disponible":
            etiquetas_para_acuerdo.append(etiqueta_transformer)
        acuerdo_total = len(set(etiquetas_para_acuerdo)) == 1

        filas.append({
            "id": i,
            "texto": texto,
            "motor_sentimiento": motor_sentimiento,
            "sentimiento_final": sentimiento_final,
            "confianza_final": round(float(confianza_final), 3),
            "modelo_principal": modelo_transformer,
            "transformer_principal": etiqueta_transformer,
            "confianza_transformer_principal": round(float(confianza_transformer), 3),
            "modelo_comparador": modelo_transformer_comparador if comparar_transformers else "",
            "transformer_comparador": etiqueta_comparador,
            "confianza_transformer_comparador": round(float(confianza_comparador), 3),
            "logistica": etiqueta_log,
            "prob_logistica": round(proba_log, 3),
            "bayes": etiqueta_bayes,
            "prob_bayes": round(proba_bayes, 3),
            "lexico": etiqueta_lex,
            "puntuacion_lexica": punt_lex,
            "fuerza_lexica": fuerza_lex,
            "hibrido_v83": etiqueta_hib,
            "criterio_final": criterio_final,
            "criterio_hibrido_v83": criterio_hib,
            "evidencias_lexicas": evidencias,
            "aviso": " | ".join(avisos),
            "acuerdo_logistica_bayes": "sí" if etiqueta_log == etiqueta_bayes else "no",
            "acuerdo_transformers": "sí" if etiqueta_comparador == etiqueta_transformer else ("no" if etiqueta_comparador not in {"no usado", "no disponible"} else "no usado"),
            "acuerdo_global_aprox": "sí" if acuerdo_total else "no",
        })

    return pd.DataFrame(filas)


# =========================================================
# POLARIDAD Y SUBJETIVIDAD
# =========================================================

MARCADORES_SUBJETIVIDAD = {
    "creo", "pienso", "opino", "considero", "parece", "parecen", "parecia", "parecía",
    "siento", "percibo", "diria", "diría", "deberia", "debería", "ojala", "ojalá",
    "lamentablemente", "afortunadamente", "claramente", "evidentemente", "injusto", "injusta",
    "excelente", "horrible", "magnifico", "magnífico", "pesimo", "pésimo", "bueno", "malo",
}

MARCADORES_OBJETIVIDAD = {
    "aprobó", "aprobo", "publicó", "publico", "anunció", "anuncio", "según", "segun",
    "fecha", "martes", "lunes", "miércoles", "miercoles", "jueves", "viernes", "sábado", "sabado",
    "domingo", "porcentaje", "euros", "millones", "datos", "informe", "boletín", "boletin",
}


def polaridad_desde_sentimiento(etiqueta: str, confianza: float) -> float | None:
    """Convierte una etiqueta de sentimiento en una escala continua -1 a +1."""
    etiqueta_norm = normalizar_texto(str(etiqueta))
    try:
        conf = float(confianza)
    except Exception:
        conf = 0.0
    conf = max(0.0, min(1.0, conf))

    if etiqueta_norm in {"positivo", "positiva", "pos", "positive"}:
        return conf
    if etiqueta_norm in {"negativo", "negativa", "neg", "negative"}:
        return -conf
    if etiqueta_norm in {"neutro", "neutral", "no disponible", "no usado"}:
        return 0.0
    return None


def calcular_polaridad_subjetividad(
    texto: str,
    lexico_pos: dict[str, float],
    lexico_neg: dict[str, float],
    sentimiento_etiqueta: str | None = None,
    confianza_sentimiento: float | None = None,
    motor_polaridad: str = "Léxico explicativo",
) -> dict[str, Any]:
    """Calcula polaridad (-1 a +1) y subjetividad (0 a 1).

    Puede usar el sentimiento final como polaridad aproximada o el léxico
    explicativo clásico. La subjetividad se calcula con señales lingüísticas
    valorativas/opinativas, sin traducción ni TextBlob.
    """
    tokens = tokenizar_limpio(texto)
    if not tokens:
        return {
            "polaridad": 0.0,
            "subjetividad": 0.0,
            "orientacion_polaridad": "neutra",
            "intensidad": "nula",
            "tipo_texto": "sin contenido",
            "motor_polaridad": motor_polaridad,
            "indicadores_subjetividad": "",
            "indicadores_objetividad": "",
        }

    score = 0.0
    evidencias_valorativas = []
    for tok in tokens:
        if tok in lexico_pos:
            score += float(lexico_pos[tok])
            evidencias_valorativas.append(f"{tok} (+{lexico_pos[tok]})")
        if tok in lexico_neg:
            score -= abs(float(lexico_neg[tok]))
            evidencias_valorativas.append(f"{tok} ({lexico_neg[tok]})")

    polaridad_lexica = math.tanh(score / 3.0)
    polaridad_motor = None

    if motor_polaridad == "Mismo motor que sentimiento":
        polaridad_motor = polaridad_desde_sentimiento(sentimiento_etiqueta or "", confianza_sentimiento or 0.0)

    if polaridad_motor is not None:
        polaridad = float(polaridad_motor)
        motor_usado = motor_polaridad
    else:
        polaridad = polaridad_lexica
        motor_usado = "Léxico explicativo"

    subj_tokens = sorted(set(tokens) & MARCADORES_SUBJETIVIDAD)
    obj_tokens = sorted(set(tokens) & MARCADORES_OBJETIVIDAD)
    n_valorativos = len(evidencias_valorativas)
    n_opinion = len(subj_tokens)
    n_objetivos = len(obj_tokens)

    base_subj = min(1.0, (n_valorativos * 0.18) + (n_opinion * 0.22) + min(abs(polaridad), 1.0) * 0.45)
    penalizacion_obj = min(0.35, n_objetivos * 0.08)
    subjetividad = max(0.0, min(1.0, base_subj - penalizacion_obj))

    if subjetividad >= 0.65:
        tipo_texto = "muy subjetivo"
    elif subjetividad >= 0.35:
        tipo_texto = "mixto"
    else:
        tipo_texto = "más objetivo"

    if polaridad >= 0.20:
        orientacion = "positiva"
    elif polaridad <= -0.20:
        orientacion = "negativa"
    else:
        orientacion = "neutra"

    intensidad_abs = abs(polaridad)
    if intensidad_abs >= 0.70:
        intensidad = "alta"
    elif intensidad_abs >= 0.35:
        intensidad = "media"
    elif intensidad_abs >= 0.15:
        intensidad = "baja"
    else:
        intensidad = "nula o muy baja"

    return {
        "polaridad": round(float(polaridad), 3),
        "subjetividad": round(float(subjetividad), 3),
        "orientacion_polaridad": orientacion,
        "intensidad": intensidad,
        "tipo_texto": tipo_texto,
        "motor_polaridad": motor_usado,
        "indicadores_subjetividad": ", ".join(evidencias_valorativas + subj_tokens),
        "indicadores_objetividad": ", ".join(obj_tokens),
    }


def dataframe_polaridad_subjetividad(
    textos: list[str],
    lexico_pos: dict[str, float],
    lexico_neg: dict[str, float],
    df_sent: pd.DataFrame | None = None,
    motor_polaridad: str = "Léxico explicativo",
) -> pd.DataFrame:
    filas = []
    sent_por_id = {}
    if df_sent is not None and not df_sent.empty:
        sent_por_id = df_sent.set_index("id").to_dict("index")

    for i, texto in enumerate(textos, 1):
        sent = sent_por_id.get(i, {})
        res = calcular_polaridad_subjetividad(
            texto,
            lexico_pos,
            lexico_neg,
            sentimiento_etiqueta=sent.get("sentimiento_final"),
            confianza_sentimiento=sent.get("confianza_final"),
            motor_polaridad=motor_polaridad,
        )
        filas.append({"id": i, "texto": texto, **res})
    return pd.DataFrame(filas)

def construir_resultado_global(textos: list[str], recursos: dict[str, Any], incluir_menciones: bool, nombre_dominio: str, lexico_pos: dict[str, float], lexico_neg: dict[str, float], motor_sentimiento: str, modelo_transformer: str, umbral_confianza: float, corpus_personalizado: list[list[Any]] | None = None, motor_polaridad: str = "Léxico explicativo", modelo_transformer_comparador: str = MODELO_COMPARADOR_SENTIMIENTO, comparar_transformers: bool = True, usar_transformers: bool = True, max_caracteres_transformer: int = 1200, batch_size_transformer: int = 8) -> pd.DataFrame:
    df_base = textos_a_dataframe(textos)
    df_ent, _ = dataframe_entidades(textos, recursos, incluir_menciones)
    df_asp, _ = dataframe_aspectos(textos, recursos.get("aspectos", {}))
    df_sent = dataframe_sentimientos(textos, nombre_dominio, lexico_pos, lexico_neg, motor_sentimiento, modelo_transformer, umbral_confianza, corpus_personalizado, modelo_transformer_comparador, comparar_transformers, usar_transformers, max_caracteres_transformer, batch_size_transformer)
    df_pol = dataframe_polaridad_subjetividad(textos, lexico_pos, lexico_neg, df_sent, motor_polaridad)
    return df_base.merge(df_ent[["id", "entidades"]], on="id", how="left") \
                  .merge(df_asp[["id", "aspectos", "activadores"]], on="id", how="left") \
                  .merge(df_sent.drop(columns=["texto"]), on="id", how="left") \
                  .merge(df_pol.drop(columns=["texto"]), on="id", how="left")


# =========================================================
# INTERFAZ PRINCIPAL
# =========================================================

def main():
    with st.sidebar:
        st.header("📥 Entrada de datos")

        archivo_config_textlab = st.file_uploader(
            "📂 Cargar configuración TextLab (.json)",
            type=["json"],
            help="Carga textos, entidades, aspectos, léxico y corpus supervisado guardados previamente.",
        )
        config_textlab = leer_configuracion_textlab(archivo_config_textlab)
        config_recursos = config_textlab.get("recursos", {}) if isinstance(config_textlab.get("recursos", {}), dict) else {}
        config_lexico = config_textlab.get("lexico", {}) if isinstance(config_textlab.get("lexico", {}), dict) else {}
        config_textos = config_textlab.get("textos", []) if isinstance(config_textlab.get("textos", []), list) else []
        config_corpus = config_textlab.get("corpus_supervisado", []) if isinstance(config_textlab.get("corpus_supervisado", []), list) else []

        dominio_config = config_textlab.get("dominio_base", "General")
        indice_dominio = list(DOMINIOS.keys()).index(dominio_config) if dominio_config in DOMINIOS else 0
        dominio_base = st.selectbox("Dominio de análisis", list(DOMINIOS.keys()), index=indice_dominio)
        st.caption(DOMINIOS[dominio_base]["descripcion"])

        modo = st.radio(
            "Método de entrada",
            ["📝 Ejemplos del dominio", "✏️ Pegar textos", "📂 Archivo TXT/CSV"],
            index=1 if config_textos else 0,
        )

        textos = []
        if modo == "📝 Ejemplos del dominio":
            textos = DOMINIOS[dominio_base]["textos_ejemplo"]
        elif modo == "✏️ Pegar textos":
            textos_por_defecto = config_textos if config_textos else DOMINIOS[dominio_base]["textos_ejemplo"]
            texto_usuario = st.text_area("Un texto por línea", value="\n".join(textos_por_defecto), height=260)
            textos = [t.strip() for t in texto_usuario.splitlines() if t.strip()]
        else:
            archivo = st.file_uploader("Sube archivo .txt o .csv", type=["txt", "csv"])
            if archivo is not None:
                textos = cargar_textos_desde_archivo(archivo)

        if textos:
            st.success(f"✅ {len(textos)} textos cargados")

        st.divider()
        st.header("⚙️ Opciones")
        top_n = st.slider("Términos a mostrar", 5, 80, 20)
        min_df = st.slider("Frecuencia documental mínima", 1, 5, 1)
        mostrar_graficos = st.checkbox("📊 Mostrar gráficos", value=True)
        mostrar_wordcloud = st.checkbox("☁️ Mostrar nube de palabras", value=True)

        with st.expander("🚀 Rendimiento y validación", expanded=False):
            max_textos = st.number_input("Máximo de textos a procesar", min_value=10, max_value=50000, value=2000, step=100)
            eliminar_duplicados = st.checkbox("Eliminar textos duplicados", value=True)
            usar_transformers = st.checkbox("Usar transformers", value=True)
            max_caracteres_transformer = st.slider("Longitud máxima por texto en transformers", 256, 3000, 1200, 128)
            batch_size_transformer = st.selectbox("Tamaño de lote para transformers", [1, 2, 4, 8, 16, 32], index=3)
            st.caption("Para corpus grandes, baja la longitud máxima, sube el lote si tu equipo aguanta y desactiva el comparador BETO si va lento.")

        modo_oscuro = st.checkbox("🌙 Modo oscuro", value=False)

        st.divider()
        st.header("😊 Sentimiento v1.0.0")
        motor_sentimiento = "Transformer avanzado"
        motor_polaridad = "Mismo motor que sentimiento"
        modelo_transformer = MODELO_PRINCIPAL_SENTIMIENTO
        modelo_transformer_comparador = MODELO_COMPARADOR_SENTIMIENTO
        comparar_transformers = st.checkbox("Comparar con BETO español", value=True)
        umbral_confianza = st.slider("Umbral de aviso por baja confianza", 0.40, 0.90, 0.60, 0.05)
        st.info("Motor principal: Cardiff XLM-R multilingüe. Comparador opcional: BETO español. El léxico se conserva como evidencia explicativa y posible corrección cuando el modelo duda.")
        with st.expander("⚙️ Detalles del motor", expanded=False):
            st.write(
                "Esta versión elimina TextBlob y la traducción al inglés. "
                "El análisis aplicado usa transformers modernos sobre el texto original en español, más el léxico del dominio para explicar discrepancias."
            )
            if st.button("🧹 Liberar memoria de transformers", use_container_width=True):
                cargar_transformer_sentimiento.clear()
                liberar_memoria_transformers()
                st.success("Memoria liberada. El modelo se volverá a cargar cuando haga falta.")

        st.divider()
        st.header("🧩 Flexibilidad de dominio")
        usar_personalizado = st.checkbox("Añadir recursos personalizados", value=bool(config_recursos or config_lexico or config_corpus))
        recursos_extra = None
        lexico_pos_extra = {}
        lexico_neg_extra = {}
        corpus_personalizado = []
        personas_extra, orgs_extra, lugares_extra, menciones_extra = [], [], [], []
        aspectos_extra = {}

        if usar_personalizado:
            with st.expander("🏷️ Entidades y aspectos", expanded=True):
                archivo_json = st.file_uploader("Recursos JSON opcionales", type=["json"])
                recursos_extra = leer_recursos_json(archivo_json)
                st.download_button(
                    "⬇️ Descargar plantilla JSON del dominio",
                    plantilla_recursos_json(DOMINIOS[dominio_base]),
                    file_name=f"plantilla_recursos_{dominio_base.lower()}.json",
                    mime="application/json",
                    use_container_width=True,
                )

                personas_extra = lista_desde_textarea(st.text_area("Personas propias, una por línea", value=texto_desde_lista(config_recursos.get("personas", [])), height=80))
                orgs_extra = lista_desde_textarea(st.text_area("Organizaciones propias, una por línea", value=texto_desde_lista(config_recursos.get("organizaciones", [])), height=80))
                lugares_extra = lista_desde_textarea(st.text_area("Lugares propios, uno por línea", value=texto_desde_lista(config_recursos.get("lugares", [])), height=80))
                menciones_extra = lista_desde_textarea(st.text_area("Menciones/keywords de dominio, una por línea", value=texto_desde_lista(config_recursos.get("menciones", [])), height=80))
                aspectos_extra = aspectos_desde_textarea(st.text_area(
                    "Aspectos personalizados",
                    value=texto_desde_aspectos(config_recursos.get("aspectos", {})),
                    height=120,
                    placeholder="Economía: economía, inflación, empleo, inversión, fiscal\nPolítica social: vivienda, familias, ayudas, jóvenes\nGobernanza: gestión, transparencia, contratos"
                ))

                extra_manual = {
                    "personas": personas_extra,
                    "organizaciones": orgs_extra,
                    "lugares": lugares_extra,
                    "menciones": menciones_extra,
                    "aspectos": aspectos_extra,
                }
                recursos_extra = fusionar_recursos(recursos_extra or {}, extra_manual)

            with st.expander("😊 Léxico personalizado", expanded=False):
                st.caption("Formato: palabra;peso. Si no pones peso, se usa +1.2 o -1.2.")
                lexico_pos_extra = dict_lexico_desde_textarea(st.text_area("Palabras positivas", value=texto_desde_lexico(config_lexico.get("positivo", {})), height=90), 1.2)
                lexico_neg_extra = dict_lexico_desde_textarea(st.text_area("Palabras negativas", value=texto_desde_lexico(config_lexico.get("negativo", {})), height=90), -1.2)

            with st.expander("📚 Corpus supervisado personalizado", expanded=False):
                st.caption("Opcional. Se usa para entrenar el modelo de dominio y, en la pestaña Modelos, para el modo de evaluación con corpus etiquetado. Formato: texto;positivo o texto;negativo.")
                corpus_personalizado = corpus_desde_textarea(st.text_area(
                    "Corpus de entrenamiento propio",
                    value=texto_desde_corpus(config_corpus),
                    height=170,
                    placeholder="La gestión del Gobierno ha sido eficaz.;positivo\nLa reforma fiscal es injusta.;negativo"
                ))
                if corpus_personalizado:
                    st.success(f"Corpus personalizado cargado: {len(corpus_personalizado)} ejemplos")

        recursos = fusionar_recursos(DOMINIOS[dominio_base], recursos_extra)
        lexico_pos, lexico_neg = obtener_lexicos_dominio(dominio_base, lexico_pos_extra, lexico_neg_extra)

        st.divider()
        st.header("💾 Perfil personalizado")
        st.download_button(
            "⬇️ Guardar configuración TextLab (.json)",
            construir_configuracion_textlab(
                dominio_base=dominio_base,
                textos=textos,
                personas=personas_extra,
                organizaciones=orgs_extra,
                lugares=lugares_extra,
                menciones=menciones_extra,
                aspectos=aspectos_extra,
                lexico_pos=lexico_pos_extra,
                lexico_neg=lexico_neg_extra,
                corpus=corpus_personalizado,
            ),
            file_name=f"textlab_perfil_{normalizar(dominio_base).replace(' ', '_')}_v100.json",
            mime="application/json",
            use_container_width=True,
        )
        st.caption("Guarda textos, entidades, aspectos, léxico y corpus para reutilizarlos sin volver a pegarlos.")

        st.divider()
        st.header("🏷️ Entidades")
        incluir_menciones = st.checkbox("Incluir menciones/keywords de dominio", value=True)
        st.caption("spaCy + reglas propias. Busca lg/md/sm y, si no hay modelo, usa blank(es) + reglas.")

        st.divider()
        st.caption("TextLab Pro v1.0.0 · perfiles JSON, evaluación depurada, modelos exportables y modo oscuro")

    if modo_oscuro:
        aplicar_modo_oscuro()

    textos, df_incidencias = validar_textos_entrada(
        textos,
        max_textos=int(max_textos),
        eliminar_duplicados=eliminar_duplicados,
    )

    if not textos:
        st.warning("Introduce o carga al menos un texto válido para analizar.")
        st.stop()

    if not df_incidencias.empty:
        with st.expander("⚠️ Incidencias de validación", expanded=False):
            st.dataframe(df_incidencias, use_container_width=True, hide_index=True)

    df_textos = textos_a_dataframe(textos)

    tab0, tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
        "📌 Resumen",
        "📝 Corpus y minería",
        "🕸️ Redes",
        "🔎 Exploración léxica",
        "☁️ Nube",
        "🏷️ Entidades",
        "🎭 Aspectos",
        "😊 Sentimientos",
        "📊 Polaridad/Subjetividad",
        "🧪 Modelos y exportación",
    ])

    with tab0:
        st.subheader("📌 Resumen ejecutivo")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Textos", len(df_textos))
        col2.metric("Palabras totales", int(df_textos["n_palabras"].sum()))
        col3.metric("Media palabras/texto", round(df_textos["n_palabras"].mean(), 2))
        col4.metric("Tokens limpios", int(df_textos["n_tokens_limpios"].sum()))

        df_sent = dataframe_sentimientos(textos, dominio_base, lexico_pos, lexico_neg, motor_sentimiento, modelo_transformer, umbral_confianza, corpus_personalizado, modelo_transformer_comparador, comparar_transformers, usar_transformers, max_caracteres_transformer, batch_size_transformer)
        df_ent, df_ent_freq = dataframe_entidades(textos, recursos, incluir_menciones)
        df_asp, df_asp_freq = dataframe_aspectos(textos, recursos.get("aspectos", {}))

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Sentimiento final**")
            resumen_sent = df_sent["sentimiento_final"].value_counts().reset_index()
            resumen_sent.columns = ["sentimiento", "frecuencia"]
            st.dataframe(resumen_sent, use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Aspectos principales**")
            st.dataframe(df_asp_freq.head(6), use_container_width=True, hide_index=True)
        with c3:
            st.markdown("**Entidades principales**")
            st.dataframe(df_ent_freq.head(6), use_container_width=True, hide_index=True)

        with st.expander("🧩 Recursos activos", expanded=False):
            st.json({
                "dominio": dominio_base,
                "personas": recursos.get("personas", []),
                "organizaciones": recursos.get("organizaciones", []),
                "lugares": recursos.get("lugares", []),
                "menciones": recursos.get("menciones", []),
                "aspectos": recursos.get("aspectos", {}),
            })

    with tab1:
        st.subheader("📝 Corpus")
        st.dataframe(df_textos, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("🔍 Frecuencias, bigramas y TF-IDF")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Palabras frecuentes**")
            df_uni = obtener_frecuencias(textos, (1, 1), top_n, min_df)
            if mostrar_graficos:
                mostrar_grafico_barras_plotly(df_uni, "frecuencia", "termino", "Palabras más frecuentes", "frecuencia")
            else:
                st.dataframe(df_uni, use_container_width=True, hide_index=True)
        with col2:
            st.markdown("**Bigramas frecuentes**")
            df_bi = obtener_frecuencias(textos, (2, 2), top_n, min_df)
            if mostrar_graficos:
                mostrar_grafico_barras_plotly(df_bi, "frecuencia", "termino", "Bigramas más frecuentes", "frecuencia")
            else:
                st.dataframe(df_bi, use_container_width=True, hide_index=True)

        modo_tfidf = st.radio("Modo TF-IDF", ["Solo palabras", "Palabras + bigramas"], horizontal=True)
        df_tfidf = obtener_tfidf(textos, top_n, modo_tfidf, min_df)
        st.dataframe(df_tfidf, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("📈 Longitud de textos")
        fig = px.histogram(df_textos, x="n_palabras", nbins=min(12, max(3, len(df_textos))), title="Distribución de palabras por texto")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("🕸️ Coocurrencias y red de palabras")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            modo_cooc = st.selectbox("Modo de coocurrencia", ["Documento", "Ventana móvil", "Adyacencia"])
        with col2:
            ventana = st.slider("Tamaño ventana", 2, 10, 4, disabled=(modo_cooc != "Ventana móvil"))
        with col3:
            min_cooc = st.slider("Coocurrencia mínima", 1, 10, 1)
        with col4:
            layout_red = st.selectbox("Diseño de red", ["Automático", "Circular"])

        df_asoc = obtener_asociaciones(textos, top_n=top_n, modo=modo_cooc, ventana=ventana, min_cooc=min_cooc)
        st.dataframe(df_asoc, use_container_width=True, hide_index=True)
        descargar_df(df_asoc, "textlab_v872_coocurrencias")
        mostrar_red_coocurrencias(df_asoc, layout=layout_red)

    with tab3:
        st.subheader("🔎 Exploración léxica")
        st.caption("Explora una palabra concreta mediante asociaciones, concordancias KWIC, PMI y red centrada.")

        col1, col2, col3 = st.columns(3)
        with col1:
            termino_objetivo = st.text_input("Término de referencia", value="")
        with col2:
            ventana_obj = st.slider("Ventana de contexto", 2, 12, 4, key="ventana_exploracion")
        with col3:
            min_freq_obj = st.slider("Frecuencia mínima", 1, 10, 1, key="min_freq_exploracion")

        if not termino_objetivo.strip():
            st.info("Escribe un término para ver sus asociaciones y concordancias.")
        else:
            df_asoc_obj = palabras_asociadas_a(textos, termino_objetivo, ventana_obj, top_n, min_freq_obj)

            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown("**Palabras asociadas**")
                st.dataframe(df_asoc_obj, use_container_width=True, hide_index=True)
                descargar_df(df_asoc_obj, "textlab_v872_palabras_asociadas")
            with c2:
                st.markdown("**Gráfico de asociaciones**")
                if mostrar_graficos:
                    mostrar_grafico_barras_plotly(df_asoc_obj, "frecuencia", "palabra_asociada", f"Palabras asociadas a: {termino_objetivo}", "frecuencia")
                else:
                    st.info("Los gráficos están desactivados en la barra lateral.")

            with st.expander("🧾 Concordancias KWIC", expanded=True):
                df_kwic = kwic_termino(textos, termino_objetivo, ventana=6, max_resultados=80)
                if df_kwic.empty:
                    st.info("No hay concordancias para ese término.")
                else:
                    st.dataframe(df_kwic, use_container_width=True, hide_index=True)
                    descargar_df(df_kwic, "textlab_v872_kwic")

            with st.expander("🕸️ Red centrada en el término", expanded=True):
                mostrar_red_centrada(termino_objetivo, df_asoc_obj)

        st.divider()
        st.subheader("📐 Asociaciones ponderadas por PMI")
        col1, col2, col3 = st.columns(3)
        with col1:
            ventana_pmi = st.slider("Ventana PMI", 2, 12, 4)
        with col2:
            min_cooc_pmi = st.slider("Coocurrencia mínima PMI", 1, 10, 2)
        with col3:
            top_pmi = st.slider("Asociaciones PMI", 5, 80, min(top_n, 30))

        df_pmi = asociaciones_pmi(textos, top_n=top_pmi, ventana=ventana_pmi, min_cooc=min_cooc_pmi)
        st.dataframe(df_pmi, use_container_width=True, hide_index=True)
        descargar_df(df_pmi, "textlab_v872_pmi")

    with tab4:
        st.subheader("☁️ Nube de palabras")
        st.caption("La nube usa solo unigramas limpios y muestra el error real si algo falla.")

        if mostrar_wordcloud:
            col1, col2, col3 = st.columns(3)
            with col1:
                max_palabras = st.selectbox("Máximo de palabras", [50, 100, 150, 200, 300], index=1)
            with col2:
                min_freq_nube = st.slider("Frecuencia mínima en nube", 1, 10, 1)
            with col3:
                color_tema = st.selectbox("Color", ["viridis", "plasma", "inferno", "magma", "coolwarm", "RdYlBu"], index=0)

            nube, freqs, error = generar_nube_palabras(textos, max_palabras, color_tema, min_freq_nube)
            if error:
                st.info(error)
            elif nube is not None:
                fig, ax = plt.subplots(figsize=(12, 5.3))
                ax.imshow(nube, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)
                df_nube = pd.DataFrame(freqs.items(), columns=["palabra", "frecuencia"]).sort_values("frecuencia", ascending=False)
                with st.expander("Ver palabras usadas por la nube", expanded=False):
                    st.dataframe(df_nube.head(max_palabras), use_container_width=True, hide_index=True)
                    descargar_df(df_nube, "textlab_v872_palabras_nube")
        else:
            st.info("La nube de palabras está desactivada en la barra lateral.")

    with tab5:
        st.subheader("🏷️ Entidades detectadas")
        df_ent, df_ent_freq = dataframe_entidades(textos, recursos, incluir_menciones)
        st.dataframe(df_ent, use_container_width=True, hide_index=True)
        descargar_df(df_ent, "textlab_v872_entidades_detalle")

        st.divider()
        st.subheader("📊 Frecuencia de entidades")
        if df_ent_freq.empty:
            st.info("No se han detectado entidades.")
        else:
            col1, col2 = st.columns([2, 1])
            with col1:
                mostrar_grafico_barras_plotly(df_ent_freq.head(15), "frecuencia", "entidad", "Entidades más frecuentes", "frecuencia")
            with col2:
                st.dataframe(df_ent_freq, use_container_width=True, hide_index=True)
            descargar_df(df_ent_freq, "textlab_v872_entidades_frecuencia")

    with tab6:
        st.subheader("🎭 Aspectos detectados")
        df_asp, df_asp_freq = dataframe_aspectos(textos, recursos.get("aspectos", {}))
        st.dataframe(df_asp, use_container_width=True, hide_index=True)
        descargar_df(df_asp, "textlab_v872_aspectos_detalle")

        st.divider()
        st.subheader("📊 Frecuencia de aspectos")
        if df_asp_freq.empty:
            st.info("No se detectaron aspectos específicos.")
        else:
            mostrar_grafico_barras_plotly(df_asp_freq, "frecuencia", "aspecto", "Distribución de aspectos", "frecuencia")
            descargar_df(df_asp_freq, "textlab_v872_aspectos_frecuencia")

    with tab7:
        st.subheader("😊 Análisis de sentimiento")
        df_sent = dataframe_sentimientos(textos, dominio_base, lexico_pos, lexico_neg, motor_sentimiento, modelo_transformer, umbral_confianza, corpus_personalizado, modelo_transformer_comparador, comparar_transformers, usar_transformers, max_caracteres_transformer, batch_size_transformer)
        st.dataframe(df_sent, use_container_width=True, hide_index=True)
        descargar_df(df_sent, "textlab_v872_sentimientos")

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            resumen = df_sent["sentimiento_final"].value_counts().reset_index()
            resumen.columns = ["sentimiento", "frecuencia"]
            fig = px.bar(resumen, x="sentimiento", y="frecuencia", text="frecuencia", title="Distribución de sentimiento final")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            acuerdo = df_sent["acuerdo_logistica_bayes"].value_counts().reset_index()
            acuerdo.columns = ["acuerdo_logistica_bayes", "frecuencia"]
            fig = px.pie(acuerdo, names="acuerdo_logistica_bayes", values="frecuencia", title="Acuerdo Logística / Bayes")
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("🗓️ Evolución temporal exploratoria")
        st.caption("Si los textos incluyen fechas en formato 2026-07-05 o 05/07/2026, se calcula una media diaria simple del sentimiento.")
        df_temporal = detectar_fechas_en_textos(df_sent)
        if df_temporal.empty:
            st.info("No he detectado fechas claras dentro de los textos.")
        else:
            df_serie = df_temporal.groupby("fecha", as_index=False).agg(
                valor_sentimiento=("valor_sentimiento", "mean"),
                confianza_media=("confianza_final", "mean"),
                n_textos=("id", "count"),
            )
            fig = px.line(df_serie, x="fecha", y="valor_sentimiento", markers=True, title="Evolución media del sentimiento")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df_serie, use_container_width=True, hide_index=True)
            descargar_df(df_temporal, "textlab_v872_serie_temporal_sentimiento")

        st.info("v8.7.2 usa Cardiff XLM-R como motor principal, BETO como comparador opcional y léxico explicativo para auditar discrepancias.")

    with tab8:
        st.subheader("📊 Polaridad y subjetividad")
        st.caption("Medidas orientativas y explicables: polaridad de -1 a +1 y subjetividad de 0 a 1.")

        if "df_sent" not in locals():
            df_sent = dataframe_sentimientos(textos, dominio_base, lexico_pos, lexico_neg, motor_sentimiento, modelo_transformer, umbral_confianza, corpus_personalizado, modelo_transformer_comparador, comparar_transformers, usar_transformers, max_caracteres_transformer, batch_size_transformer)
        df_pol = dataframe_polaridad_subjetividad(textos, lexico_pos, lexico_neg, df_sent, motor_polaridad)
        st.dataframe(df_pol, use_container_width=True, hide_index=True)
        descargar_df(df_pol, "textlab_v872_polaridad_subjetividad")

        st.divider()
        col1, col2, col3 = st.columns(3)
        col1.metric("Polaridad media", round(df_pol["polaridad"].mean(), 3))
        col2.metric("Subjetividad media", round(df_pol["subjetividad"].mean(), 3))
        col3.metric("Textos muy subjetivos", int((df_pol["tipo_texto"] == "muy subjetivo").sum()))

        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df_pol, x="polaridad", nbins=20, title="Distribución de polaridad")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(df_pol, x="subjetividad", nbins=20, title="Distribución de subjetividad")
            st.plotly_chart(fig, use_container_width=True)

        fig = px.scatter(
            df_pol, x="polaridad", y="subjetividad", color="orientacion_polaridad",
            hover_data=["id", "tipo_texto", "intensidad"],
            title="Mapa polaridad-subjetividad"
        )
        fig.update_xaxes(range=[-1, 1], zeroline=True)
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

        st.info("v1.0.2 calcula la polaridad desde el sentimiento final o desde el léxico, y la subjetividad con marcadores lingüísticos explicables, sin traducción intermedia.")

    with tab9:
        st.subheader("🧪 Modelos depurados y exportación")
        st.caption("Comparación sobre los textos analizados y evaluación supervisada separada. En Personalizado puedes elegir comprobación interna o evaluación 80/20.")

        modo_modelos = st.radio(
            "Modo de trabajo",
            ["Comparar modelos sobre textos analizados", "Evaluar con corpus etiquetado"],
            horizontal=True,
        )

        corpus_train = corpus_personalizado if corpus_personalizado else DOMINIOS[dominio_base].get("corpus_train", [])
        if not corpus_train:
            st.warning("No hay corpus supervisado para este dominio. Se usa el corpus General como fallback didáctico.")
            corpus_train = CORPUS_TRAIN_GENERAL

        df_train = pd.DataFrame(corpus_train, columns=["texto", "sentimiento"])
        df_train["etiqueta"] = df_train["sentimiento"].map({1: "positivo", 0: "negativo"})

        with st.expander("📚 Corpus supervisado usado para entrenar", expanded=False):
            st.dataframe(df_train, use_container_width=True, hide_index=True)

        if corpus_personalizado:
            st.info("El dominio Personalizado sigue vacío por defecto: solo usa los recursos, léxico y corpus que cargues. En la evaluación puedes elegir comprobación interna o partición 80/20.")

        with st.expander("💾 Exportar modelos supervisados", expanded=False):
            paquete_modelos = exportar_modelos_supervisados(dominio_base, corpus_personalizado)
            if paquete_modelos is None:
                st.info("Para exportar modelos instala joblib: py -m pip install joblib")
            else:
                st.download_button(
                    "⬇️ Descargar modelos clásicos entrenados (.zip)",
                    paquete_modelos,
                    file_name=f"textlab_modelos_{dominio_base.lower()}_v102.zip",
                    mime="application/zip",
                    use_container_width=True,
                )
                st.caption("Incluye Logística+TF-IDF, Bayes+VSM y metadata. Los transformers no se guardan: se cargan desde su nombre de modelo.")

        if modo_modelos == "Comparar modelos sobre textos analizados":
            st.markdown("### 🔍 Comparación sobre los textos analizados")
            st.info("Esta tabla usa exactamente los textos cargados en la aplicación. No calcula accuracy porque estos textos no tienen por qué tener etiqueta real.")

            df_comp = comparar_modelos_textos_actuales(
                textos=textos,
                nombre_dominio=dominio_base,
                lexico_pos=lexico_pos,
                lexico_neg=lexico_neg,
                modelo_transformer=modelo_transformer,
                modelo_transformer_comparador=modelo_transformer_comparador,
                comparar_transformers=comparar_transformers,
                corpus_personalizado=corpus_personalizado,
                umbral_confianza=umbral_confianza,
                usar_transformers=usar_transformers,
                max_caracteres_transformer=max_caracteres_transformer,
                batch_size_transformer=batch_size_transformer,
            )
            st.dataframe(df_comp, use_container_width=True, hide_index=True)
            descargar_df(df_comp, "textlab_v102_comparacion_modelos_textos_actuales")

            st.markdown("### 📊 Resumen de predicciones")
            columnas_resumen = [
                "sentimiento_final",
                "transformer_principal",
                "transformer_comparador",
                "logistica",
                "bayes",
                "lexico",
            ]
            resumen_modelos = []
            for col in columnas_resumen:
                if col in df_comp.columns:
                    for etiqueta, frecuencia in df_comp[col].value_counts(dropna=False).items():
                        resumen_modelos.append({
                            "modelo": col,
                            "etiqueta": etiqueta,
                            "frecuencia": int(frecuencia),
                        })
            df_resumen_modelos = pd.DataFrame(resumen_modelos)
            st.dataframe(df_resumen_modelos, use_container_width=True, hide_index=True)
            descargar_df(df_resumen_modelos, "textlab_v102_resumen_modelos_textos_actuales")

        else:
            st.markdown("### 📈 Evaluación con corpus etiquetado")
            st.info("Este modo usa un corpus con etiquetas reales. Si no cargas corpus personalizado, se usa el corpus de evaluación interno del dominio como referencia didáctica.")

            modo_eval_personalizado = "Comprobación interna"
            if corpus_personalizado:
                modo_eval_personalizado = st.radio(
                    "Modo para corpus personalizado",
                    ["Comprobación interna", "Evaluación 80/20"],
                    index=0,
                    horizontal=True,
                    help=(
                        "Comprobación interna: entrena y comprueba con todo el corpus cargado. "
                        "Evaluación 80/20: reserva una parte para evaluar; es más exigente e inestable con pocos ejemplos."
                    ),
                )

            df_eval, resultados, info_eval = evaluar_modelos_con_particion(
                dominio_base,
                corpus_personalizado,
                modo_eval_personalizado=modo_eval_personalizado,
            )
            df_eval["etiqueta_real"] = df_eval["sentimiento_real"].map({1: "positivo", 0: "negativo"})

            st.info(info_eval["aviso"])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Ejemplos entrenamiento", info_eval["n_train"])
            c2.metric("Ejemplos evaluación", info_eval["n_eval"])
            if info_eval["positivos_total"] is not None:
                c3.metric("Positivos", info_eval["positivos_total"])
                c4.metric("Negativos", info_eval["negativos_total"])
            else:
                c3.metric("Partición", "Interna")
                c4.metric("Dominio", dominio_base)

            df_metricas = pd.DataFrame([
                {
                    "modelo": "Logística + TF-IDF",
                    "accuracy": resultados["logistica_tfidf"]["accuracy"],
                    "precision": resultados["logistica_tfidf"]["precision"],
                    "recall": resultados["logistica_tfidf"]["recall"],
                    "f1": resultados["logistica_tfidf"]["f1"],
                },
                {
                    "modelo": "Bayes + VSM",
                    "accuracy": resultados["bayes_vsm"]["accuracy"],
                    "precision": resultados["bayes_vsm"]["precision"],
                    "recall": resultados["bayes_vsm"]["recall"],
                    "f1": resultados["bayes_vsm"]["f1"],
                },
            ]).round(3)
            st.markdown("### 📌 Métricas supervisadas")
            st.dataframe(df_metricas, use_container_width=True, hide_index=True)

            matriz_log = confusion_matrix(df_eval["sentimiento_real"], df_eval["pred_logistica_tfidf"], labels=[0, 1])
            st.markdown("### 🧮 Matriz de confusión: Logística + TF-IDF")
            st.dataframe(
                pd.DataFrame(
                    matriz_log,
                    index=["Real negativo", "Real positivo"],
                    columns=["Pred. negativo", "Pred. positivo"],
                ),
                use_container_width=True,
            )

            st.markdown("### 🔍 Predicciones de evaluación")
            df_show = df_eval[["texto", "etiqueta_real", "etiqueta_logistica_tfidf", "prob_logistica_tfidf", "etiqueta_bayes_vsm", "prob_bayes_vsm"]].copy()
            df_show.columns = ["texto", "real", "logistica_tfidf", "prob_logistica", "bayes_vsm", "prob_bayes"]
            st.dataframe(df_show, use_container_width=True, hide_index=True)
            descargar_df(df_show, "textlab_v102_evaluacion_modelo_supervisado")

            with st.expander("ℹ️ Criterio de evaluación v1.0.0", expanded=False):
                st.write(
                    "La comparación de modelos usa los textos cargados. "
                    "La evaluación con métricas usa etiquetas reales. En Personalizado, "
                    "puedes elegir comprobación interna o partición 80/20 estratificada."
                )

        st.divider()
        st.subheader("📦 Exportación global")
        df_global = construir_resultado_global(
            textos, recursos, incluir_menciones, dominio_base, lexico_pos, lexico_neg,
            motor_sentimiento, modelo_transformer, umbral_confianza, corpus_personalizado, motor_polaridad, modelo_transformer_comparador, comparar_transformers, usar_transformers, max_caracteres_transformer, batch_size_transformer
        )
        st.dataframe(df_global, use_container_width=True, hide_index=True)
        descargar_df(df_global, "textlab_v102_resultado_global")

        st.caption("La exportación conserva el motor de sentimiento elegido y la polaridad/subjetividad calculada. La comparación de modelos trabaja con los mismos textos analizados y la evaluación con métricas queda separada.")


if __name__ == "__main__":
    main()
