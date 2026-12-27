# busca-em-markdown — busca rápida e offline no seu acervo de notas

Você tem centenas de arquivos `.md` (notas, regras, documentação,
um "segundo cérebro") e o `grep` já não dá conta? Esta ferramenta
indexa a pasta inteira e responde perguntas em linguagem natural em
milissegundos — **offline, sem API, sem enviar nada pra fora**.

```bash
python3 busca.py --pasta ./minhas-notas --reindex
python3 busca.py "qual a regra de publicação"
```

```
🔎 "qual a regra de publicação"  [cascata estágio 1 — lexical (confiança 0.92 >= 0.56) | ⚠ MODO NORMA (fontes priorizadas)]  (1 ms)

⚠ NORMA — TEXTO EXATO (vale o texto literal da fonte)

1. [0.871] confiança 100% — REGRAS.md
   § Regras da casa > Regra de publicação
   ## Regra de publicação
   Nenhum texto é publicado sem revisão de uma segunda pessoa...
```

*(Saída real, de um teste com um acervo de exemplo de 3 arquivos.)*

## Como funciona

- **Índice TF-IDF** sobre trechos fatiados por títulos (`##`, `###`),
  com o título pesando 2×, salvo em `.npz` comprimido: o caminho
  quente pontua com **numpy puro** (sem scipy) em ~1 ms.
- **Expansão por sinônimos** (grupos pt-BR editáveis no código): quem
  busca "publicar" também acha "postar" e "subir", com peso menor.
- **Cascata em dois estágios:** se a confiança do resultado lexical é
  baixa, a ferramenta combina TF-IDF com **embeddings locais** (ONNX,
  opcionais) — sem daemon, sem serviço residente.
- **Três opções interpretadas:** devolve os 3 melhores candidatos com
  confiança relativa, pra quem consulta comparar — nunca só o top-1.
- **Modo Norma (erro zero):** consulta sobre regra/norma prioriza os
  arquivos-fonte (`--fontes REGRAS.md,MANUAL.md`) e devolve o **texto
  literal**, sem truncar. Norma não se interpreta: se repassa exata.
  Um mini-índice só das fontes deixa essa consulta ainda mais rápida.
- **Exportação flash:** `--reindex` também gera `indice_flash.json`,
  o índice em JSON puro pra consumir em programas leves.

## Instalação e uso

```bash
pip install numpy scipy   # só isso pro modo lexical
python3 busca.py --pasta ./minhas-notas --reindex
python3 busca.py "sua pergunta"            # busca (top 3)
python3 busca.py "sua pergunta" -n 5       # top 5
python3 busca.py --stats                   # estatísticas do índice
python3 busca.py "pergunta" --tfidf        # força o lexical puro
python3 busca.py "pergunta" --hybrid       # força TF-IDF + embeddings
```

Embeddings (opcionais): coloque um modelo ONNX multilíngue quantizado
em `./modelo/` (ex.: paraphrase-multilingual-MiniLM-L12-v2) num
`./venv` com `onnxruntime` + `tokenizers`, rode `--embeddings` uma
vez e a cascata passa a usar o estágio 2 quando a confiança é baixa.
Sem o modelo, tudo funciona no modo lexical.

Os arquivos de índice ficam ao lado do script — uma instalação da
ferramenta por acervo; trocou de pasta, rode `--reindex`.

## De onde veio

É a versão pública e generalizada da busca que roda todo dia sobre
um acervo real de centenas de cartas de regras e decisões (o
"Cérebro" do [Sistema Colmeia](https://github.com/sistema-colmeia/colmeia)).
Na generalização, o teste com acervo pequeno ainda achou e corrigiu
um bug: o cálculo de confiança assumia 60+ trechos e quebrava em
acervos pequenos.

## Licença

MIT — ver [LICENSE](LICENSE).

---

## English summary

**busca-em-markdown** — fast, offline search over a folder of
Markdown notes. Builds a TF-IDF index (numpy-only hot path, ~1 ms
queries), expands queries with pt-BR synonym groups, optionally
combines local ONNX embeddings in a two-stage cascade, and has a
"Norm mode" that returns the literal text of your rule files —
never a paraphrase. Born in production over a real knowledge base
of hundreds of Markdown cards. MIT licensed.
