"""Comparación base vs ABC de MarianMT español -> ruso.

Ejemplo desde la raíz del proyecto:
    python comparar_modelos.py --limite-test 128

Modo final, SOLO cuando el protocolo esté congelado:
    python comparar_modelos.py --limite-test 0 --salida experimentos/evaluacion_final

No modifica pesos ni realiza optimización. No utilizar los resultados de test
para retocar parámetros de ABC. Requiere torch, transformers, pandas, sacrebleu.
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path


def opciones():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modelo", default="modelo-es-ru-finetuned")
    p.add_argument("--test", default="corpus/test.csv")
    p.add_argument("--base", default="experimentos_128/configuraciones/base.json")
    p.add_argument("--optimizada", default="experimentos_128/configuraciones/optimizada.json")
    p.add_argument("--salida", default="experimentos_128/evaluacion_preliminar_128")
    p.add_argument("--limite-test", type=int, default=128,
                   help="128 por defecto; 0 utiliza todo el conjunto de prueba")
    p.add_argument("--semilla-muestreo", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=128)
    return p.parse_args()


def leer_config(ruta):
    with open(ruta, encoding="utf-8") as f:
        datos = json.load(f)
    config = {"num_beams": int(datos["num_beams"]),
              "length_penalty": float(datos["length_penalty"])}
    if not 1 <= config["num_beams"] <= 32:
        raise ValueError(f"num_beams inválido en {ruta}")
    if not 0 <= config["length_penalty"] <= 5:
        raise ValueError(f"length_penalty inválido en {ruta}")
    return config


def main():
    a = opciones()
    if a.limite_test < 0 or a.batch_size < 1 or a.max_tokens < 1:
        raise ValueError("Comprueba limite-test, batch-size y max-tokens")
    import pandas as pd
    import torch
    import transformers
    import sacrebleu
    from sacrebleu.metrics import BLEU, CHRF
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    archivos = [a.modelo, a.test, a.base, a.optimizada]
    for ruta in archivos:
        if not Path(ruta).exists():
            raise FileNotFoundError(f"Falta: {ruta}")

    base = leer_config(a.base)
    abc = leer_config(a.optimizada)
    datos = pd.read_csv(a.test)
    if not {"es", "ru"}.issubset(datos.columns):
        raise ValueError("test.csv debe contener 'es' y 'ru'")
    if datos[["es", "ru"]].isna().any().any():
        raise ValueError("test.csv contiene valores vacíos; revisa el corpus")
    if "id_original" not in datos:
        datos["id_original"] = datos.index.astype(str)
    n_total = len(datos)
    if a.limite_test:
        # Un subconjunto fijo para la evaluación preliminar. El mismo conjunto
        # se usa para base y ABC; guardamos los ID para poder reproducirlo.
        datos = datos.sample(n=min(a.limite_test, n_total),
                             random_state=a.semilla_muestreo).copy()
    datos = datos.reset_index(drop=True)
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    datos.to_csv(salida / "pares_evaluados.csv", index=False, encoding="utf-8-sig")
    entradas = datos["es"].astype(str).tolist()
    referencias = datos["ru"].astype(str).tolist()
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Modelo: {a.modelo}; dispositivo: {dispositivo}; pares: {len(datos)}/{n_total}")
    print("BASE:", base, "\nABC:", abc)
    if a.limite_test:
        print("AVISO: evaluación preliminar sobre TEST. No ajustar ABC según estos resultados.")

    tokenizer = AutoTokenizer.from_pretrained(a.modelo)
    modelo = AutoModelForSeq2SeqLM.from_pretrained(a.modelo).to(dispositivo).eval()
    # Mantenemos max_new_tokens igual que en optimizar.py. Algunas versiones
    # de Transformers avisarán si la configuración guardada incluye max_length;
    # es una advertencia y max_new_tokens tiene prioridad.
    bleu = BLEU(tokenize="13a")
    chrf = CHRF()

    @torch.inference_mode()
    def traducir(config):
        traducciones = []
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        inicio = time.perf_counter()
        for i in range(0, len(entradas), a.batch_size):
            lote = entradas[i:i + a.batch_size]
            tokens = tokenizer(lote, return_tensors="pt", padding=True,
                               truncation=True, max_length=a.max_tokens).to(dispositivo)
            generados = modelo.generate(
                **tokens, max_new_tokens=a.max_tokens,
                num_beams=config["num_beams"],
                length_penalty=config["length_penalty"], do_sample=False)
            traducciones.extend(tokenizer.batch_decode(generados, skip_special_tokens=True))
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        return traducciones, time.perf_counter() - inicio

    resultados = {}
    for nombre, config in (("base", base), ("abc", abc)):
        print(f"Traduciendo con {nombre}...", flush=True)
        traducciones, segundos = traducir(config)
        resultados[nombre] = {
            "BLEU": bleu.corpus_score(traducciones, [referencias]).score,
            "chrF": chrf.corpus_score(traducciones, [referencias]).score,
            "tiempo_segundos": segundos,
            "traducciones": traducciones,
        }
        print(f"  BLEU={resultados[nombre]['BLEU']:.4f} | "
              f"chrF={resultados[nombre]['chrF']:.4f} | {segundos:.1f}s")

    detalle = datos[["id_original", "es", "ru"]].copy()
    detalle = detalle.rename(columns={"es": "espanol", "ru": "referencia_ruso"})
    detalle["traduccion_base"] = resultados["base"]["traducciones"]
    detalle["traduccion_abc"] = resultados["abc"]["traducciones"]
    detalle.to_csv(salida / "traducciones_comparadas.csv", index=False,
                   encoding="utf-8-sig")
    # Cinco ejemplos completos, elegidos por longitud del original de forma
    # determinista, sin inspeccionar puntuaciones para elegir casos favorables.
    detalle["longitud"] = detalle["espanol"].str.len()
    indices = detalle["longitud"].sort_values(kind="stable").index.tolist()
    escogidos = [indices[round(k * (len(indices)-1) / 4)] for k in range(5)]
    detalle.loc[escogidos].drop(columns="longitud").to_csv(
        salida / "cinco_ejemplos.csv", index=False, encoding="utf-8-sig")

    filas = []
    for nombre in ("base", "abc"):
        filas.append({"configuracion": nombre,
                      **{k: round(resultados[nombre][k], 4)
                         for k in ("BLEU", "chrF", "tiempo_segundos")}})
    filas.append({"configuracion": "diferencia_ABC_menos_base",
                  **{k: round(resultados["abc"][k] - resultados["base"][k], 4)
                     for k in ("BLEU", "chrF", "tiempo_segundos")}})
    pd.DataFrame(filas).to_csv(salida / "tabla_comparativa.csv", index=False)

    metadatos = {
        "tipo": "preliminar_subconjunto_test" if a.limite_test else "test_completo",
        "nota": "No seleccionar parámetros usando este resultado de test",
        "total_original_test": n_total, "pares_evaluados": len(datos),
        "semilla_muestreo": a.semilla_muestreo if a.limite_test else None,
        "hash_ids_sha256": hashlib.sha256(
            "\n".join(detalle["id_original"].astype(str)).encode()).hexdigest(),
        "modelo": a.modelo, "configuracion_base": base, "configuracion_abc": abc,
        "max_tokens_entrada_y_salida": a.max_tokens, "batch_size": a.batch_size,
        "dispositivo": dispositivo,
        "version_torch": torch.__version__,
        "version_transformers": transformers.__version__,
        "version_sacrebleu": sacrebleu.__version__,
        "firma_BLEU": str(bleu.get_signature()),
        "firma_chrF": str(chrf.get_signature()),
        "python": platform.python_version(),
    }
    (salida / "metadatos.json").write_text(
        json.dumps(metadatos, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    print(f"\nTerminó. Resultados en: {salida.resolve()}")


if __name__ == "__main__":
    main()
