import glob
import os
import pandas as pd

# 1. Ruta de la carpeta donde están tus 14 archivos .xlsx
carpeta = "data/registros"
archivos = glob.glob(os.path.join(carpeta, "*.xlsx"))

lista_df = []

for ruta in archivos:
    nombre_archivo = os.path.basename(ruta)
    print(f"Procesando: {nombre_archivo}...")

    # Leer saltando la primera fila de título (el encabezado real está en la fila 2)
    df = pd.read_excel(ruta, header=1)

    # Normalizar nombres de columnas para evitar columnas separadas
    df.columns = df.columns.str.strip()
    df = df.rename(
        columns={
            "COORD. X": "COORD X",
            "COORD. Y": "COORD Y",
            "OBSERVACION": "OBSERVACIÓN",
        }
    )

    # Identificar la fuente (Alto Impacto vs Perspectiva de Género)
    if "genero" in nombre_archivo.lower():
        df["FUENTE_BASE"] = "PERSPECTIVA DE GENERO"
    else:
        df["FUENTE_BASE"] = "ALTO IMPACTO"

    df["ARCHIVO_ORIGEN"] = nombre_archivo
    lista_df.append(df)

# 2. Concatenar todos los DataFrames
df_unido = pd.concat(lista_df, ignore_index=True)

# 3. Limpiar columna ID (correlativo interno de cada Excel) y estandarizar fechas
df_unido = df_unido.drop(columns=["ID"], errors="ignore")
df_unido["FECHA DE INICIO"] = pd.to_datetime(
    df_unido["FECHA DE INICIO"], dayfirst=True, errors="coerce"
)
df_unido["FECHA DE LOS HECHOS"] = pd.to_datetime(
    df_unido["FECHA DE LOS HECHOS"], dayfirst=True, errors="coerce"
)

# 4. Manejo de carpetas duplicadas (mismo ID_CI en Alto Impacto y Perspectiva de Género)
# Agrupa las fuentes si un mismo ID_CI aparece en ambas bases y conserva un registro único
fuentes_por_id = (
    df_unido.groupby("ID_CI")["FUENTE_BASE"]
    .apply(lambda x: " + ".join(sorted(set(x))))
    .reset_index()
    .rename(columns={"FUENTE_BASE": "CLASIFICACION_COMPLETA"})
)

df_sin_duplicados = df_unido.drop_duplicates(subset=["ID_CI"], keep="first").copy()
df_final = df_sin_duplicados.merge(fuentes_por_id, on="ID_CI", how="left")

# 5. Exportar resultado
df_final.to_csv("delitos_cdmx_consolidado.csv", index=False, encoding="utf-8-sig")
print(f"Listo. Total de registros únicos consolidados: {len(df_final):,}")