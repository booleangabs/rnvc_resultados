# Crop Row Path Segmentation: resultados

Site estático (GitHub Pages) com premiados, menções honrosas e soluções dos times.

## Atualizar os resultados
1. O gabarito fica em `data/private/solution.csv`. Como a competição acabou, ele é versionado junto, e qualquer pessoa pode reproduzir os resultados.
2. Coloque um CSV por time em `data/submissions/` (nome do arquivo = `team_id`).
3. `pip install pandas numpy && python scripts/build_results.py` (opção `--split Private|Public|All`).
4. Coloque as descrições em `assets/solution_mds/<team_id>.md` (aceita também o nome sem o prefixo numérico).
5. Faça commit de `data/results.json` e dê push. Em Settings > Pages, publique a branch `main` (raiz).

Teste local: `python -m http.server` e abra http://localhost:8000.

## Prêmios
- **Caixa de chocolate**: melhor score combinado.
- **Kit Kat**: menor modelo (arquivo de pesos).
- **Barra de chocolate**: maior precisão do caminho. Na navegação, falso positivo (pintar fora da trilha) é mais perigoso que falso negativo.
