"""Experimento 5: comparación manual con Google Translate (español -> ruso).

Preparar: python experimento5_google.py preparar
Evaluar:  python experimento5_google.py evaluar

Colocar traducciones_comparadas.csv en experimentos/evaluacion_preliminar_128/.
El archivo generado `google_20.csv` debe llenarse SIN modificar otros campos.
"""

import argparse
import csv
from datetime import date
from pathlib import Path


COLUMNAS = ["id_original", "espanol", "referencia_ruso", "traduccion_base",
            "traduccion_abc", "traduccion_google", "fecha_consulta"]


def leer(ruta):
    with ruta.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def guardar(ruta, filas, columnas):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)


def preparar(entrada, salida, cantidad):
    datos = leer(entrada)
    faltantes = set(COLUMNAS[:-2]) - set(datos[0] if datos else [])
    if faltantes:
        raise ValueError(f"Faltan columnas: {faltantes}")
    if cantidad > len(datos) or cantidad < 2:
        raise ValueError("Cantidad inválida")
    # Selección fija por longitud (sin mirar las puntuaciones ni las traducciones).
    orden = sorted(datos, key=lambda r: (len(r["espanol"]), r["id_original"]))
    indices = [int((i + .5) * len(orden) / cantidad) for i in range(cantidad)]
    muestras = [orden[i] for i in indices]
    for fila in muestras:
        fila["traduccion_google"] = ""
        fila["fecha_consulta"] = ""
    guardar(salida, muestras, COLUMNAS)
    print(f"Plantilla creada: {salida} ({cantidad} oraciones)")
    print("Copiar cada oración de 'espanol' a Google Translate (es->ru) y pegar")
    print("la salida rusa en 'traduccion_google'. Añadir fecha_consulta YYYY-MM-DD.")


def evaluar(plantilla, salida):
    from sacrebleu.metrics import BLEU, CHRF
    filas = leer(plantilla)
    if not filas:
        raise ValueError("Plantilla vacía")
    for numero, r in enumerate(filas, 2):
        if not r["traduccion_google"].strip() or not r["fecha_consulta"].strip():
            raise ValueError(f"Falta Google Translate o fecha en fila {numero}")
        try:
            date.fromisoformat(r["fecha_consulta"])
        except ValueError as e:
            raise ValueError(f"Fecha inválida en fila {numero}; usar YYYY-MM-DD") from e
    refs = [r["referencia_ruso"] for r in filas]
    resultado = []
    bleu, chrf = BLEU(tokenize="13a"), CHRF()
    for etiqueta, campo in [("base", "traduccion_base"),
                           ("abc", "traduccion_abc"),
                           ("Google Translate", "traduccion_google")]:
        hip = [r[campo] for r in filas]
        resultado.append({"sistema": etiqueta, "pares": len(filas),
                          "BLEU": round(bleu.corpus_score(hip, [refs]).score, 4),
                          "chrF": round(chrf.corpus_score(hip, [refs]).score, 4)})
    guardar(salida, resultado, ["sistema", "pares", "BLEU", "chrF"])
    for fila in resultado:
        print(fila)
    print("Firmas:", bleu.get_signature(), chrf.get_signature())
    print("Resultados guardados en", salida)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("accion", choices=["preparar", "evaluar"])
    p.add_argument("--entrada", type=Path,
                   default=Path("experimentos/evaluacion_preliminar_128/traducciones_comparadas.csv"))
    p.add_argument("--plantilla", type=Path,
                   default=Path("experimentos/experimento5/google_20.csv"))
    p.add_argument("--salida", type=Path,
                   default=Path("experimentos/experimento5/comparacion_google.csv"))
    p.add_argument("--cantidad", type=int, default=20)
    a = p.parse_args()
    if a.accion == "preparar":
        preparar(a.entrada, a.plantilla, a.cantidad)
    else:
        evaluar(a.plantilla, a.salida)


if __name__ == "__main__":
    main()
