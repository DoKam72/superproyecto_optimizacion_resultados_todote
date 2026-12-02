"""Optimiza MarianMT español -> ruso con ABC sobre VALIDACIÓN solamente.

Requisitos:
    pip install torch transformers pandas sacrebleu matplotlib
Ejemplo (desde la raíz del proyecto):
    python abc/optimizar.py --modelo modelo-es-ru-finetuned --validacion corpus/validacion.csv

IMPORTANTE: --limite-validacion existe para PRUEBAS de integración; si se usa
para experimentos formales debe fijarse antes de ejecutar las tres semillas,
documentarse y no seleccionarse mirando el resultado de test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import warnings

import pandas as pd
from algoritmo_abejas import ejecutar_abc


def argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ABC para decodificación de MarianMT es->ru")
    p.add_argument("--modelo", default="modelo-es-ru-finetuned",
                   help="Carpeta local de pesos/tokenizador ya ajustados")
    p.add_argument("--validacion", default="corpus/validacion.csv")
    p.add_argument("--salida", default="experimentos")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--limite-validacion", type=int, default=None,
                   help="Subconjunto FIJO para prueba rápida; por defecto usa toda validación")
    p.add_argument("--poblacion", type=int, default=5)
    p.add_argument("--iteraciones", type=int, default=10)
    p.add_argument("--limite-abandono", type=int, default=5)
    return p.parse_args()


def main() -> None:
    args = argumentos()
    if args.batch_size < 1 or args.max_tokens < 1:
        raise ValueError("batch-size y max-tokens deben ser >=1")
    if args.limite_validacion is not None and args.limite_validacion < 1:
        raise ValueError("limite-validacion debe ser >=1")

    # Importación tardía: permite verificar algoritmo_abejas.py sin GPU ni modelo.
    import torch
    import transformers
    import sacrebleu
    from sacrebleu.metrics import CHRF
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    carpeta_modelo = Path(args.modelo)
    ruta_val = Path(args.validacion)
    if not carpeta_modelo.is_dir():
        raise FileNotFoundError(f"No existe la carpeta del modelo: {carpeta_modelo.resolve()}")
    if not ruta_val.is_file():
        raise FileNotFoundError(f"No existe validacion.csv: {ruta_val.resolve()}")

    datos = pd.read_csv(ruta_val)
    if not {"es", "ru"}.issubset(datos.columns):
        raise ValueError("validacion.csv debe contener columnas 'es' y 'ru'")
    n_original = len(datos)
    datos = datos.dropna(subset=["es", "ru"]).copy()
    datos = datos[(datos["es"].astype(str).str.strip() != "") &
                  (datos["ru"].astype(str).str.strip() != "")]
    if args.limite_validacion is not None:
        warnings.warn("Modo de SUBCONJUNTO: documentar el tamaño usado; no es test.")
        datos = datos.sample(n=min(args.limite_validacion, len(datos)), random_state=42)
    textos = datos["es"].astype(str).tolist()
    referencias = datos["ru"].astype(str).tolist()
    if not textos:
        raise ValueError("No quedan pares de validación")

    salida = Path(args.salida)
    (salida / "registros").mkdir(parents=True, exist_ok=True)
    (salida / "graficas").mkdir(parents=True, exist_ok=True)
    (salida / "configuraciones").mkdir(parents=True, exist_ok=True)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cargando modelo: {carpeta_modelo}; dispositivo: {dispositivo}")
    print(f"Validación: {len(textos)} pares (archivo original: {n_original})")
    tokenizer = AutoTokenizer.from_pretrained(str(carpeta_modelo))
    modelo = AutoModelForSeq2SeqLM.from_pretrained(str(carpeta_modelo)).to(dispositivo)
    modelo.generation_config.max_length = None
    modelo.eval()
    metrica = CHRF()

    # Caché común a las tres semillas: ahorra traducciones de configuraciones
    # repetidas. La métrica y los datos siguen siendo idénticos para las tres.
    cache_global: dict[tuple, float] = {}

    @torch.inference_mode()
    def evaluar(configuracion: dict) -> float:
        clave = (int(configuracion["num_beams"]), float(configuracion["length_penalty"]))
        if clave in cache_global:
            return cache_global[clave]
        resultados = []
        inicio = time.perf_counter()
        for i in range(0, len(textos), args.batch_size):
            lote = textos[i:i + args.batch_size]
            entradas = tokenizer(lote, return_tensors="pt", padding=True,
                                 truncation=True, max_length=args.max_tokens).to(dispositivo)
            tokens = modelo.generate(
                **entradas, max_new_tokens=args.max_tokens,
                num_beams=clave[0], length_penalty=clave[1], do_sample=False,
            )
            resultados.extend(tokenizer.batch_decode(tokens, skip_special_tokens=True))
        puntuacion = float(metrica.corpus_score(resultados, [referencias]).score)
        cache_global[clave] = puntuacion
        print(f"  config={clave}: chrF={puntuacion:.3f} "
              f"({time.perf_counter()-inicio:.1f}s)", flush=True)
        return puntuacion

    resumen = []
    todos_registros = []
    semillas = [42, 123, 2026]
    for numero, semilla in enumerate(semillas, 1):
        print(f"\nEjecución {numero}/3: semilla {semilla}", flush=True)
        t0 = time.perf_counter()
        config, mejor, registros = ejecutar_abc(
            evaluar, ejecucion=numero, semilla=semilla,
            poblacion=args.poblacion, iteraciones=args.iteraciones,
            limite_abandono=args.limite_abandono,
            archivo_csv=salida / "registros" / f"abc_semilla_{semilla}.csv",
        )
        todos_registros.extend(registros)
        resumen.append({"ejecucion": numero, "semilla": semilla,
                        "mejor_chrf_validacion": round(mejor, 6),
                        "iteraciones": args.iteraciones,
                        "duracion_segundos": round(time.perf_counter()-t0, 3),
                        **config})
        print(f"Mejor: {config} | chrF validación {mejor:.3f}", flush=True)

    tabla = pd.DataFrame(resumen)
    tabla.to_csv(salida / "registros" / "resumen_tres_semillas.csv", index=False)
    pd.DataFrame(todos_registros).to_csv(
        salida / "registros" / "todos_los_movimientos.csv", index=False, encoding="utf-8-sig")
    elegido = max(resumen, key=lambda fila: fila["mejor_chrf_validacion"])
    configuracion_final = {
        "num_beams": int(elegido["num_beams"]),
        "length_penalty": float(elegido["length_penalty"]),
    }
    (salida / "configuraciones" / "optimizada.json").write_text(
        json.dumps(configuracion_final, ensure_ascii=False, indent=2), encoding="utf-8")
    # Base explícita y fija, NO resultado de ABC.
    (salida / "configuraciones" / "base.json").write_text(
        json.dumps({"num_beams": 4, "length_penalty": 1.0}, indent=2), encoding="utf-8")

    estadisticas = {
        "promedio_mejor_chrf_validacion": float(tabla["mejor_chrf_validacion"].mean()),
        "desviacion_estandar_muestral": float(tabla["mejor_chrf_validacion"].std(ddof=1)),
        "mejor_ejecucion": int(elegido["ejecucion"]),
        "configuracion_final": configuracion_final,
        "pares_validacion": len(textos),
        "semillas": semillas,
        "poblacion": args.poblacion,
        "iteraciones": args.iteraciones,
        "limite_abandono": args.limite_abandono,
        "max_tokens": args.max_tokens,
        "batch_size": args.batch_size,
        "metrica": "SacreBLEU CHRF() (chrF)",
        "version_sacrebleu": sacrebleu.__version__,
        "version_transformers": transformers.__version__,
        "version_torch": torch.__version__,
        "dispositivo": dispositivo,
        "modelo": str(carpeta_modelo.resolve()),
        "validacion": str(ruta_val.resolve()),
        "modo_subconjunto": args.limite_validacion is not None,
        "evaluaciones_unicas": len(cache_global),
    }
    (salida / "configuraciones" / "resumen_experimento.json").write_text(
        json.dumps(estadisticas, ensure_ascii=False, indent=2), encoding="utf-8")

    # Gráficas: eje X = iteración, Y = mejor chrF acumulado, por semilla.
    import matplotlib.pyplot as plt
    datos_grafica = pd.DataFrame(todos_registros)
    datos_grafica = datos_grafica[datos_grafica["fase"] == "fin_iteracion"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for semilla in semillas:
        serie = datos_grafica[datos_grafica["semilla"] == semilla]
        ax.plot(serie["iteracion"], serie["mejor_chrf_acumulado"], marker="o",
                label=f"Semilla {semilla}")
    ax.set(xlabel="Iteración", ylabel="Mejor chrF acumulado (validación)",
           title="Convergencia de ABC")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(salida / "graficas" / "convergencia_tres_semillas.png", dpi=180)
    plt.close(fig)
    for semilla in semillas:
        serie = datos_grafica[datos_grafica["semilla"] == semilla]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(serie["iteracion"], serie["mejor_chrf_acumulado"], marker="o")
        ax.set(xlabel="Iteración", ylabel="Mejor chrF acumulado (validación)",
               title=f"Convergencia ABC: semilla {semilla}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(salida / "graficas" / f"convergencia_{semilla}.png", dpi=180)
        plt.close(fig)

    print("\nFINALIZADO. Configuración elegida con VALIDACIÓN:", configuracion_final)
    print("Promedio y desviación estándar de chrF por ejecución:",
          f"{estadisticas['promedio_mejor_chrf_validacion']:.3f} ± "
          f"{estadisticas['desviacion_estandar_muestral']:.3f}")
    print("Resultados guardados en:", salida.resolve())
    print("TEST permanece reservado para la comparación final base vs. ABC.")


if __name__ == "__main__":
    main()
