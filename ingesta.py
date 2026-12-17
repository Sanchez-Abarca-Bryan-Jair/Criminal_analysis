import os
import re
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, inspect, text

# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://usuario:password@localhost:5432/envipe_db",
)

RAIZ_CARPETAS = os.getenv("ENVIPE_DIR", ".")
SCHEMA_NAME = os.getenv("ENVIPE_SCHEMA", "envipe")

# Si quieres guardar solo Ciudad de México cuando exista la columna ENT, pon True.
# Si quieres conservar toda la muestra nacional en PostgreSQL, déjalo en False.
FILTRAR_CDMX_SI_EXISTE_ENT = False

TABLAS_OBJETIVO = [
    "TVivienda",
    "THogar",
    "TSDem",
    "TPer_Vic1",
    "TPer_Vic2",
    "TMod_Vic",
]

# Columnas clave/identificadores que SIEMPRE deben permanecer como texto
ID_COLS = {
    "ANIO_ENCUESTA",
    "ID_VIV",
    "ID_HOG",
    "ID_PER",
    "ID_DEL",
    "UPM",
    "VIV_SEL",
    "HOGAR",
    "N_REN",
    "R_SEL",
    "ENT",
    "MUN",
    "LOC",
    "AGEB",
    "MZA",
    "DOMINIO",
    "EST_DIS",
    "TLOC",
    "BP1_1",
    "BPCOD",
    "ND_TIPO",
}

# Llaves primarias compuestas sugeridas por tabla (en minúsculas para SQL)
LLAVES_PRIMARIAS = {
    "tvivienda": ["anio_encuesta", "id_viv"],
    "thogar": ["anio_encuesta", "id_hog"],
    "tsdem": ["anio_encuesta", "id_per"],
    "tper_vic1": ["anio_encuesta", "id_per"],
    "tper_vic2": ["anio_encuesta", "id_per"],
    "tmod_vic": ["anio_encuesta", "id_del"],
}


# ==============================================================================
# FUNCIONES DE LECTURA Y HOMOLOGACIÓN
# ==============================================================================
def detectar_anio(nombre_carpeta: str) -> int | None:
    match = re.search(r"bd_envipe_(202[1-6])_csv", nombre_carpeta, re.IGNORECASE)
    if match:
        return int(match.group(1))
    match_alt = re.search(r"\b(202[1-6])\b", nombre_carpeta)
    return int(match_alt.group(1)) if match_alt else None


def leer_csv_seguro(ruta_archivo: Path) -> pd.DataFrame:
    """Lee un CSV del INEGI preservando ceros a la izquierda y probando encodings."""
    encodings = ("utf-8-sig", "latin1", "cp1252")
    ultimo_error = None

    for enc in encodings:
        try:
            df = pd.read_csv(
                ruta_archivo,
                dtype=str,
                encoding=enc,
                low_memory=False,
            )
            # Si por alguna razón vino separado por punto y coma o tabulador en una sola columna
            if len(df.columns) == 1 and (";" in df.columns[0] or "\t" in df.columns[0]):
                df = pd.read_csv(
                    ruta_archivo,
                    dtype=str,
                    encoding=enc,
                    sep=None,
                    engine="python",
                )
            return df
        except UnicodeDecodeError as e:
            ultimo_error = e
            continue

    raise ValueError(f"No se pudo decodificar {ruta_archivo}: {ultimo_error}")


def homologar_dataframe(df: pd.DataFrame, anio: int) -> pd.DataFrame:
    """Limpia nombres de columnas, normaliza textos y tipa columnas numéricas."""
    df = df.copy()

    # Normaliza nombres de columnas a MAYÚSCULAS sin espacios extra
    df.columns = [re.sub(r"\s+", "_", c.strip().upper()) for c in df.columns]

    # Limpia espacios en valores de texto
    for col in df.columns:
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
        df[col] = df[col].replace({"": None, "NA": None, "N/A": None, "NULL": None})

    # Filtro opcional a CDMX (clave 09) si la columna ENT existe en la tabla
    if FILTRAR_CDMX_SI_EXISTE_ENT and "ENT" in df.columns:
        df = df[df["ENT"].isin(["09", "9"])].copy()

    # Agrega el año de levantamiento al inicio
    if "ANIO_ENCUESTA" not in df.columns:
        df.insert(0, "ANIO_ENCUESTA", anio)
    else:
        df["ANIO_ENCUESTA"] = anio

    # Convierte columnas numéricas salvo IDs y claves geográficas/catálogo
    for col in df.columns:
        if col in ID_COLS:
            continue

        serie = df[col]
        no_nulos = serie.notna()
        if not no_nulos.any():
            continue

        # Intenta conversión numérica (soporta coma decimal si llegara a existir)
        candidata_str = serie[no_nulos].str.replace(",", ".", regex=False)
        convertida = pd.to_numeric(candidata_str, errors="coerce")

        # Solo convierte si TODOS los valores no nulos son numéricos válidos
        if convertida.notna().all():
            serie_num = pd.Series(pd.NA, index=df.index, dtype="Float64")
            serie_num.loc[no_nulos] = convertida.to_numpy()

            if (convertida % 1 == 0).all():
                df[col] = serie_num.astype("Int64")
            else:
                df[col] = serie_num.astype("Float64")

    # Convierte tipos pandas nullable a tipos estándar compatibles con SQLAlchemy/psycopg
    for col in df.columns:
        if str(df[col].dtype) == "Int64":
            df[col] = df[col].astype(object).where(df[col].notna(), None)
        elif str(df[col].dtype) == "Float64":
            df[col] = df[col].astype(object).where(df[col].notna(), None)

    # Nombres en minúsculas para PostgreSQL
    df.columns = [c.lower() for c in df.columns]
    return df


def mapear_tipo_sql(serie: pd.Series) -> str:
    """Mapea el tipo de columna de Python/pandas a un tipo SQL de PostgreSQL."""
    valores_no_nulos = [v for v in serie.tolist() if v is not None]
    if not valores_no_nulos:
        return "TEXT"

    if all(isinstance(v, (int,)) and not isinstance(v, bool) for v in valores_no_nulos):
        max_abs = max(abs(v) for v in valores_no_nulos)
        return "BIGINT" if max_abs > 2_147_483_647 else "INTEGER"

    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in valores_no_nulos):
        return "DOUBLE PRECISION"

    return "TEXT"


# ==============================================================================
# AUDITORÍA Y CARGA A POSTGRESQL
# ==============================================================================
def auditar_esquemas(carpetas_por_anio: dict[int, Path]) -> None:
    """Muestra qué columnas varían entre años por cada tabla."""
    print("\n================ AUDITORÍA DE COLUMNAS (2021–2026) ================")
    for tabla in TABLAS_OBJETIVO:
        cols_anio: dict[int, set[str]] = {}
        for anio, carpeta in sorted(carpetas_por_anio.items()):
            archivo = carpeta / f"{tabla}.csv"
            if archivo.exists():
                df_head = leer_csv_seguro(archivo)
                cols_anio[anio] = {re.sub(r"\s+", "_", c.strip().upper()) for c in df_head.columns}

        if len(cols_anio) > 1:
            todas = set().union(*cols_anio.values())
            comunes = set.intersection(*cols_anio.values())
            diferentes = sorted(todas - comunes)
            print(f"\n[{tabla}] Comunes: {len(comunes)} | Variables distintas entre años: {len(diferentes)}")
            for col in diferentes:
                en_anios = [str(a) for a, cs in sorted(cols_anio.items()) if col in cs]
                print(f"   - {col}: presente en {', '.join(en_anios)}")


def asegurar_columnas_en_tabla(conn, schema: str, tabla: str, df: pd.DataFrame) -> None:
    """Si la tabla ya existe y el DataFrame trae columnas nuevas, las agrega con ALTER TABLE."""
    inspector = inspect(conn)
    if not inspector.has_table(tabla, schema=schema):
        return

    columnas_existentes = {c["name"].lower() for c in inspector.get_columns(tabla, schema=schema)}
    for col in df.columns:
        if col not in columnas_existentes:
            tipo_sql = mapear_tipo_sql(df[col])
            conn.execute(text(f'ALTER TABLE {schema}.{tabla} ADD COLUMN IF NOT EXISTS "{col}" {tipo_sql};'))
            print(f"   [SCHEMA] Columna nueva agregada a {schema}.{tabla}: {col} ({tipo_sql})")


def crear_llaves_e_indices(engine, schema: str) -> None:
    """Crea llaves primarias compuestas e índices útiles tras cargar los datos."""
    print("\n================ LLAVES PRIMARIAS E ÍNDICES ================")
    with engine.begin() as conn:
        inspector = inspect(conn)
        for tabla, pk_cols in LLAVES_PRIMARIAS.items():
            if not inspector.has_table(tabla, schema=schema):
                continue

            cols_tabla = {c["name"].lower() for c in inspector.get_columns(tabla, schema=schema)}
            if not set(pk_cols).issubset(cols_tabla):
                print(f"   [OMITIDO PK] {schema}.{tabla}: faltan columnas {set(pk_cols) - cols_tabla}")
                continue

            # Verifica duplicados antes de intentar crear la PRIMARY KEY
            pk_lista = ", ".join(f'"{c}"' for c in pk_cols)
            duplicados = conn.execute(
                text(f"""
                    SELECT COUNT(*) FROM (
                        SELECT {pk_lista}
                        FROM {schema}.{tabla}
                        GROUP BY {pk_lista}
                        HAVING COUNT(*) > 1
                    ) dup;
                """)
            ).scalar()

            pk_name = f"pk_{tabla}"
            if duplicados == 0:
                conn.execute(
                    text(f"""
                        ALTER TABLE {schema}.{tabla}
                        DROP CONSTRAINT IF EXISTS {pk_name},
                        ADD CONSTRAINT {pk_name} PRIMARY KEY ({pk_lista});
                    """)
                )
                print(f"   [OK PK] {schema}.{tabla} -> ({', '.join(pk_cols)})")
            else:
                print(
                    f"   [AVISO PK] {schema}.{tabla} tiene {duplicados} llaves duplicadas en ({', '.join(pk_cols)}); "
                    f"se crea índice no único en su lugar."
                )
                idx_dup = f"idx_{tabla}_{'_'.join(pk_cols)}"
                conn.execute(
                    text(f"CREATE INDEX IF NOT EXISTS {idx_dup} ON {schema}.{tabla} ({pk_lista});")
                )

            # Índices adicionales frecuentes para cruces y filtros
            for col_extra in ("id_viv", "id_hog", "id_per", "ent"):
                if col_extra in cols_tabla and col_extra not in pk_cols:
                    idx_name = f"idx_{tabla}_anio_{col_extra}"
                    conn.execute(
                        text(
                            f'CREATE INDEX IF NOT EXISTS {idx_name} '
                            f'ON {schema}.{tabla} ("anio_encuesta", "{col_extra}");'
                        )
                    )


def ejecutar_pipeline(raiz_dir: str = RAIZ_CARPETAS, schema: str = SCHEMA_NAME) -> None:
    raiz = Path(raiz_dir)
    if not raiz.exists():
        raise FileNotFoundError(f"No existe la carpeta raíz: {raiz.resolve()}")

    carpetas_por_anio: dict[int, Path] = {}
    for item in sorted(raiz.iterdir()):
        if item.is_dir():
            anio = detectar_anio(item.name)
            if anio is not None:
                carpetas_por_anio[anio] = item

    if not carpetas_por_anio:
        raise RuntimeError(f"No se encontraron carpetas ENVIPE (2021–2026) en {raiz.resolve()}")

    print("Carpetas detectadas:", {k: v.name for k, v in sorted(carpetas_por_anio.items())})
    auditar_esquemas(carpetas_por_anio)

    engine = create_engine(DATABASE_URL)

    with engine.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema};"))

    print("\n================ CARGA A POSTGRESQL ================")
    for anio, carpeta in sorted(carpetas_por_anio.items()):
        print(f"\n--- Año {anio} ({carpeta.name}) ---")
        for tabla in TABLAS_OBJETIVO:
            archivo = carpeta / f"{tabla}.csv"
            if not archivo.exists():
                print(f"   [AVISO] No encontrado: {archivo}")
                continue

            df_raw = leer_csv_seguro(archivo)
            df_clean = homologar_dataframe(df_raw, anio=anio)
            tabla_sql = tabla.lower()

            with engine.begin() as conn:
                inspector = inspect(conn)
                if inspector.has_table(tabla_sql, schema=schema):
                    asegurar_columnas_en_tabla(conn, schema, tabla_sql, df_clean)
                    # Carga idempotente: borra el año si ya existía y re inserta
                    conn.execute(
                        text(f"DELETE FROM {schema}.{tabla_sql} WHERE anio_encuesta = :anio;"),
                        {"anio": anio},
                    )

            df_clean.to_sql(
                name=tabla_sql,
                con=engine,
                schema=schema,
                if_exists="append",
                index=False,
                chunksize=5000,
                method="multi",
            )
            print(f"   [OK] {schema}.{tabla_sql}: {len(df_clean):,} filas insertadas")

    crear_llaves_e_indices(engine, schema)
    print("\nProceso terminado.")


if __name__ == "__main__":
    ejecutar_pipeline()
