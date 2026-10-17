# Flujo de trabajo

1. `main` está protegida: solo se integra por Pull Request con revisión del otro integrante.
2. Una rama por tarea: `feat/<algo>`, `exp/<experimento>`, `doc/<seccion>`, `fix/<bug>`.
3. Commits pequeños con prefijo: `feat:`, `fix:`, `test:`, `docs:`, `exp:`, `chore:`.
4. Un Issue por tarea (plantilla en `.github/ISSUE_TEMPLATE`), con responsable y semana.
5. Cada experimento fija semilla y guarda un CSV con sus parámetros en `results/`.
6. Antes de abrir el PR: `make lint && make test`.

## Reparto
- **Persona A:** `space`, `simulator`, `backtracking`, `reduction`, deducción del exacto, NP-dureza.
- **Persona B:** `oracle`/reglas, `budget`, `halving`, `coordinate`, `ucb`, notebook LLM real.
- **Ambos:** formalización, experimentos, informe, revisión cruzada.
