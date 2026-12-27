#!/usr/bin/env python3
"""
busca.py — Busca rápida e semântica num acervo de arquivos Markdown.

Substitui a varredura textual (grep) por um índice pré-construído:
TF-IDF esparso (numpy/scipy) + índice invertido de conceitos com expansão
por sinônimos. Camada de embeddings locais (ONNX, modelo multilíngue
pequeno) é OPCIONAL: se o índice vetorial existir, a busca combina os
dois escores; se não existir, roda só TF-IDF (rápido e offline).

USO:
  python3 busca.py --pasta ./minhas-notas --reindex   # constrói o índice
  python3 busca.py "qual a regra de publicação"       # busca (top 3)
  python3 busca.py "como organizar as pastas" -n 5
  python3 busca.py --stats                            # estatísticas do índice
  python3 busca.py "pergunta" --tfidf                 # força o lexical puro
  python3 busca.py "pergunta" --hybrid                # força o híbrido completo
  python3 busca.py --fontes REGRAS.md,MANUAL.md "qual a regra de X"

SAÍDA PADRÃO — TRÊS OPÇÕES INTERPRETADAS: a busca devolve os 3 melhores
candidatos (trecho + arquivo + confiança relativa de cada um), pra quem
consulta medir os três e assimilar o melhor — nunca só o top-1.
(-n muda a quantidade.)

MODO NORMA — ERRO ZERO: consulta que toca REGRA/NORMA entra em modo
norma: os arquivos-fonte das normas (opção --fontes ou variável
BUSCA_FONTES) são priorizados no ranking e o texto exibido é o LITERAL
da fonte, sem truncar nem reescrever. Norma não se interpreta: se
repassa exata.

MODO PADRÃO = CASCATA em dois estágios (sem daemon, sem RAM parada):
  Estágio 1: roda o lexical (TF-IDF + sinônimos, ~0,3s o processo). Se a
  confiança do melhor resultado for alta (escore composto >=
  LIMIAR_CONFIANCA), devolve direto, sem carregar o modelo semântico.
  Estágio 2: confiança baixa -> carrega o modelo ONNX e combina TF-IDF +
  embeddings (o caminho de ~3s, só quando precisa). Se o processo atual
  não tem onnxruntime, o embedding da consulta é calculado via
  subprocesso com o python de ./venv — nenhum serviço residente é criado.

Dependências: python3 + numpy + scipy. Embeddings usam onnxruntime +
tokenizers dentro de ./venv (opcional, ver --embeddings).
Nada aqui altera os arquivos do acervo — só lê.

VELOCIDADE: o caminho quente (estágio 1) NÃO usa scipy — o índice roda
de `indice.npz` (binário comprimido: índice invertido em arrays numpy,
pesos float32) com numpy puro. scipy só entra na construção
(--reindex) e no caminho legado (indice.pkl). Consultas de NORMA tentam
antes o mini-índice `indice_normas.npz` (só os arquivos-fonte): se ele
responde com confiança alta, a consulta nem carrega o índice completo —
norma é a consulta mais rápida de todas.

Os arquivos de índice ficam ao lado do script (indice.npz etc.) — uma
instalação da ferramenta por acervo; ao trocar de pasta, rode --reindex.
"""

import argparse
import json
import math
import os
import pickle
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
VAULT_DIR = os.environ.get("BUSCA_PASTA", ".")
INDEX_PATH = os.path.join(BASE, "indice.pkl")
FAST_INDEX_PATH = os.path.join(BASE, "indice.npz")
MINI_INDEX_PATH = os.path.join(BASE, "indice_normas.npz")
EMB_PATH = os.path.join(BASE, "embeddings.npy")
EMB_META_PATH = os.path.join(BASE, "embeddings_meta.json")
MODEL_DIR = os.path.join(BASE, "modelo")

# ----------------------------------------------------------------------------
# Normalização de texto (pt-BR): minúsculas, sem acento, tokens >= 3 letras.
# ----------------------------------------------------------------------------
STOPWORDS = set("""
a o e de da do das dos em no na nos nas por pelo pela pelos pelas para com sem
que se como mais mas ao aos à às um uma uns umas ser são foi era meu minha seu
sua isso isto esse essa este esta já não sim ou quando onde também muito pra
sobre entre depois antes ele ela eles elas nós você vocês lhe lhes me te nos
vos ao aonde há ser ter seu sua dele dela deles delas num numa pelo pela
está estão estava tem têm tinha pode podem deve devem vai vão vou quer
""".split())


def normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text


def tokenize(text):
    toks = re.findall(r"[a-z0-9]+", normalize(text))
    return [t for t in toks if len(t) >= 3 and t not in STOPWORDS]


# ----------------------------------------------------------------------------
# Sinônimos do domínio (conceitos do Cérebro). Chave e valores já normalizados
# (sem acento). A expansão roda nos DOIS sentidos: se a consulta tem qualquer
# termo do grupo, os demais entram com peso menor.
# ----------------------------------------------------------------------------
SYNONYM_GROUPS = [
    ["selo", "rotulo", "etiqueta", "sinalizacao", "disclosure"],
    ["ia", "inteligencia", "artificial", "gerado"],
    ["travar", "trava", "fixar", "lock", "consistencia", "consistente"],
    ["folha", "sheet", "ficha", "referencia", "canonica", "molde", "modelo"],
    ["postar", "postagem", "publicar", "publicacao", "subir", "upload", "agendar"],
    ["erro", "erros", "falha", "defeito", "bug", "problema"],
    ["regra", "regras", "lei", "leis", "norma", "normas", "protocolo", "padrao"],
    ["video", "videos", "reels", "reel", "short", "shorts"],
    ["dinheiro", "vender", "venda", "vendas", "preco", "oferta", "monetizar"],
    ["seguidores", "audiencia", "publico", "alcance", "views", "visualizacoes"],
    ["facebook", "fb"],
    ["instagram", "ig"],
    ["tiktok", "tt"],
    ["youtube", "yt"],
    ["horario", "horarios", "agenda", "cron", "agendamento", "calendario"],
    ["busca", "buscar", "pesquisa", "pesquisar", "varredura", "procurar"],
    ["rapido", "rapida", "velocidade", "acelerar", "otimizar"],
    ["qualidade", "qc", "conferir", "conferencia", "verificar", "checagem"],
    ["arquivo", "arquivos", "documento", "documentos", "nota", "notas"],
    ["inicio", "comeco", "abertura", "introducao"],
]

SYNONYMS = {}
for group in SYNONYM_GROUPS:
    for term in group:
        SYNONYMS.setdefault(term, set()).update(g for g in group if g != term)


def expand_query(tokens):
    """Retorna {termo: peso}: termos originais peso 1.0, sinônimos 0.55."""
    weights = {}
    for t in tokens:
        weights[t] = max(weights.get(t, 0.0), 1.0)
    for t in list(tokens):
        for syn in SYNONYMS.get(t, ()):
            if syn not in weights:
                weights[syn] = 0.55
    return weights


# ----------------------------------------------------------------------------
# Indexação: quebra cada .md em trechos por títulos (##, ###) e parágrafos.
# ----------------------------------------------------------------------------
def chunk_markdown(path, rel):
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    chunks = []
    heading_stack = []
    buf = []

    def flush():
        text = "\n".join(buf).strip()
        if len(text) >= 40:  # ignora trechos vazios/curtos demais
            heading = " > ".join(heading_stack)
            chunks.append({
                "file": rel,
                "heading": heading,
                "text": text,
                "text_norm": normalize(text),
                "heading_norm": normalize(heading),
            })
        buf.clear()

    for line in lines:
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            flush()
            level = len(m.group(1))
            heading_stack = heading_stack[: level - 1] + [m.group(2).strip()]
            buf.append(line)
        else:
            buf.append(line)
            if len("\n".join(buf)) > 1400:  # teto de tamanho do trecho
                flush()
    flush()
    return chunks


def build_index():
    import numpy as np
    from scipy import sparse

    t0 = time.time()
    chunks = []
    for root, _dirs, files in os.walk(VAULT_DIR):
        for name in sorted(files):
            if name.endswith(".md"):
                path = os.path.join(root, name)
                rel = os.path.relpath(path, VAULT_DIR)
                chunks.extend(chunk_markdown(path, rel))

    vocab = {}
    doc_tokens = []
    for ch in chunks:
        # título pesa 2x: entra duas vezes na contagem
        toks = tokenize(ch["text"]) + tokenize(ch["heading"]) * 2
        doc_tokens.append(toks)
        for t in set(toks):
            if t not in vocab:
                vocab[t] = len(vocab)

    n = len(chunks)
    df = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1
    idf = {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in vocab}

    rows, cols, data = [], [], []
    inverted = defaultdict(list)
    for doc_id, toks in enumerate(doc_tokens):
        counts = Counter(toks)
        norm_sq = 0.0
        weights = {}
        for t, c in counts.items():
            w = (1.0 + math.log(c)) * idf[t]
            weights[t] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq) or 1.0
        for t, w in weights.items():
            j = vocab[t]
            rows.append(doc_id)
            cols.append(j)
            data.append(w / norm)
            inverted[t].append(doc_id)

    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(n, len(vocab)))
    index = {
        "chunks": chunks,
        "vocab": vocab,
        "idf": idf,
        "matrix": matrix,
        "inverted": {t: sorted(set(ids)) for t, ids in inverted.items()},
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_files": len({c["file"] for c in chunks}),
    }
    _atomic_write(INDEX_PATH, lambda f: pickle.dump(index, f, protocol=4))
    dt = time.time() - t0
    size = os.path.getsize(INDEX_PATH)
    print(f"Índice construído: {n} trechos de {index['n_files']} arquivos, "
          f"vocabulário de {len(vocab)} termos, {size/1024:.0f} KB, em {dt:.2f}s.")
    save_fast_index(index, FAST_INDEX_PATH)
    if ARQUIVOS_FONTE:
        save_fast_index(index, MINI_INDEX_PATH, subset_files=ARQUIVOS_FONTE)
    export_flash_json(FAST_INDEX_PATH, FLASH_FULL_PATH)
    return index


# ----------------------------------------------------------------------------
# Índice rápido (.npz comprimido): índice invertido em arrays numpy puros —
# por termo, lista de (doc_id, peso TF-IDF normalizado). O caminho quente
# (estágio 1) carrega isto e pontua com numpy puro, sem scipy. Os textos vão
# como blobs UTF-8 concatenados (separador \x00), que o zip comprime bem.
# ----------------------------------------------------------------------------

def _atomic_write(path, write_fn, mode="wb"):
    """Escrita atômica: temporário no mesmo diretório + rename (correção
    2026-12-18: reindex simultâneo corrompia o .npz -> BadZipFile)."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, mode) as f:
        write_fn(f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def _blob(strings):
    import numpy as np

    joined = "\x00".join(s.replace("\x00", " ") for s in strings)
    return np.frombuffer(joined.encode("utf-8"), dtype=np.uint8)


def save_fast_index(index, path, subset_files=None):
    import numpy as np
    from scipy import sparse  # só na construção — nunca no caminho quente

    chunks = index["chunks"]
    matrix = index["matrix"]
    if subset_files is not None:
        rows = [i for i, c in enumerate(chunks)
                if os.path.basename(c["file"]) in subset_files]
        chunks = [chunks[i] for i in rows]
        matrix = matrix[rows, :]
    csc = matrix.tocsc()
    inv_vocab = [None] * len(index["vocab"])
    for term, j in index["vocab"].items():
        inv_vocab[j] = term
    idf_arr = np.array([index["idf"][t] for t in inv_vocab], dtype=np.float32)
    _atomic_write(path, lambda f: np.savez_compressed(
            f,
            term_ptr=csc.indptr.astype(np.int64),
            doc_ids=csc.indices.astype(np.int32),
            weights=csc.data.astype(np.float32),
            idf=idf_arr,
            terms=_blob(inv_vocab),
            files=_blob([c["file"] for c in chunks]),
            headings=_blob([c["heading"] for c in chunks]),
            texts=_blob([c["text"] for c in chunks]),
            built_at=np.frombuffer(index["built_at"].encode(), dtype=np.uint8),
            n_files=np.array([len({c["file"] for c in chunks})]),
        ))
    print(f"Índice rápido salvo: {path} — {len(chunks)} trechos, "
          f"{os.path.getsize(path)/1024:.0f} KB.")


FLASH_FULL_PATH = os.path.join(BASE, "indice_flash.json")


def export_flash_json(npz_path, out_path):
    """Exporta um índice .npz pra JSON puro (stdlib): quem consulta NÃO
    importa numpy — mesma matemática TF-IDF, pesos idênticos. Útil pra
    consumir o índice em programas leves ou outras linguagens."""
    import numpy as np

    z = np.load(npz_path)
    data = {
        "terms": _unblob(z["terms"]),
        "idf": [round(float(x), 5) for x in z["idf"]],
        "term_ptr": [int(x) for x in z["term_ptr"]],
        "doc_ids": [int(x) for x in z["doc_ids"]],
        "weights": [round(float(x), 5) for x in z["weights"]],
        "files": _unblob(z["files"]),
        "headings": _unblob(z["headings"]),
        "texts": _unblob(z["texts"]),
    }
    _atomic_write(out_path, lambda f: json.dump(data, f, ensure_ascii=False, separators=(",", ":")), mode="w")
    print(f"Flash exportado: {out_path} ({os.path.getsize(out_path)/1024:.0f} KB)")


def _unblob(arr):
    return arr.tobytes().decode("utf-8").split("\x00")


def load_fast_index(path):
    import numpy as np

    z = np.load(path)
    terms = _unblob(z["terms"])
    files = _unblob(z["files"])
    headings = _unblob(z["headings"])
    texts = _unblob(z["texts"])
    chunks = [{"file": files[i], "heading": headings[i], "text": texts[i]}
              for i in range(len(files))]
    idf_arr = z["idf"]
    return {
        "fast": True,
        "chunks": chunks,
        "vocab": {t: j for j, t in enumerate(terms)},
        "idf": {t: float(idf_arr[j]) for j, t in enumerate(terms)},
        "term_ptr": z["term_ptr"],
        "doc_ids": z["doc_ids"],
        "weights": z["weights"],
        "fonte_mask": np.array(
            [os.path.basename(c["file"]) in ARQUIVOS_FONTE for c in chunks]),
        "built_at": z["built_at"].tobytes().decode(),
        "n_files": int(z["n_files"][0]),
    }


def load_index():
    if os.path.exists(FAST_INDEX_PATH):
        return load_fast_index(FAST_INDEX_PATH)
    if not os.path.exists(INDEX_PATH):
        print("Índice não encontrado — construindo agora (rode --reindex depois "
              "que o acervo mudar).", file=sys.stderr)
        return build_index()
    with open(INDEX_PATH, "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------
# Embeddings locais (opcional): ONNX Runtime + modelo multilíngue quantizado
# (paraphrase-multilingual-MiniLM-L12-v2, int8). Roda dentro de ./venv.
# ----------------------------------------------------------------------------
def _embed_texts(texts):
    """Codifica textos com o modelo ONNX local. Retorna np.ndarray normalizado."""
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    tok.enable_padding()
    tok.enable_truncation(max_length=128)
    sess = ort.InferenceSession(os.path.join(MODEL_DIR, "model_quantized.onnx"),
                                providers=["CPUExecutionProvider"])
    input_names = {i.name for i in sess.get_inputs()}
    vecs = []
    for i in range(0, len(texts), 64):
        batch = texts[i : i + 64]
        enc = tok.encode_batch(batch)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        out = sess.run(None, feeds)[0]  # (batch, seq, hidden)
        m = mask[..., None].astype(np.float32)
        pooled = (out * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        vecs.append(pooled)
    emb = np.vstack(vecs).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    return emb


def build_embeddings(index):
    import numpy as np

    if not os.path.isdir(MODEL_DIR):
        print("Modelo ONNX não encontrado em", MODEL_DIR, file=sys.stderr)
        return False
    texts = [(c["heading"] + ". " + c["text"])[:900] for c in index["chunks"]]
    t0 = time.time()
    emb = _embed_texts(texts)
    np.save(EMB_PATH, emb)
    with open(EMB_META_PATH, "w") as f:
        json.dump({"built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "chunks": len(texts), "dim": int(emb.shape[1])}, f)
    print(f"Embeddings gerados: {emb.shape[0]} vetores x {emb.shape[1]} dims, "
          f"{os.path.getsize(EMB_PATH)/1024:.0f} KB, em {time.time()-t0:.1f}s.")
    return True


def _query_embedding(query):
    """Embedding da consulta: em processo se onnxruntime existir; senão, via
    subprocesso único com o python de ./venv (nunca um daemon residente)."""
    try:
        import onnxruntime  # noqa: F401
        return _embed_texts([query])[0]
    except ImportError:
        pass
    venv_py = os.path.join(BASE, "venv", "bin", "python")
    if not os.path.exists(venv_py):
        return None
    import subprocess
    out = subprocess.run(
        [venv_py, os.path.abspath(__file__), "--_embed", query],
        capture_output=True, text=True, timeout=120,
    )
    if out.returncode != 0:
        return None
    import numpy as np
    return np.array(json.loads(out.stdout), dtype=np.float32)


def semantic_scores(query, n_chunks):
    """Escores cosseno do índice vetorial, ou None se indisponível."""
    if not (os.path.exists(EMB_PATH) and os.path.isdir(MODEL_DIR)):
        return None
    try:
        import numpy as np
        emb = np.load(EMB_PATH)
        if emb.shape[0] != n_chunks:
            return None
        q = _query_embedding(query)
        if q is None:
            return None
        return emb @ q
    except Exception as exc:  # modelo/venv ausente: degrada pro TF-IDF puro
        print(f"(embeddings indisponíveis: {exc})", file=sys.stderr)
        return None


# ----------------------------------------------------------------------------
# Busca — CASCATA em dois estágios (padrão), lexical forçado ou híbrido forçado
# ----------------------------------------------------------------------------
# Limiar de confiança da cascata: escore composto de 4 sinais do
# ranking lexical (força do top-1, destaque sobre o 10º e sobre a
# cauda, cobertura dos termos da consulta no trecho vencedor).
# Nenhum escore lexical isolado separa acerto de erro — por isso o
# composto. Abaixo do limiar, a cascata cai pro estágio 2
# (embeddings), quando disponível.
LIMIAR_CONFIANCA = 0.56

# ----------------------------------------------------------------------------
# MODO NORMA — erro zero: consulta que toca regra/norma do acervo NÃO pode
# voltar paráfrase. Os arquivos-fonte das normas (ARQUIVOS_FONTE,
# configurável via --fontes ou variável BUSCA_FONTES) são priorizados no
# ranking e o texto exibido é o LITERAL da fonte. Detecção por termos da
# consulta (sobre o texto normalizado, sem acento).
# ----------------------------------------------------------------------------
ARQUIVOS_FONTE = {s.strip() for s in
                  os.environ.get("BUSCA_FONTES", "").split(",") if s.strip()}
FONTE_BOOST = 1.6  # multiplicador de ranking pros arquivos-fonte das normas
NORMA_PATTERNS = [
    r"\bregras?\b",
    r"\bnormas?\b",
    r"\bpoliticas?\b",
    r"\bconvencoes?\b",
    r"\bmanual\b",
    r"\bprotocolos?\b",
]


def is_norm_query(query):
    q = normalize(query)
    return any(re.search(p, q) for p in NORMA_PATTERNS)


def confidence(query, scores, index):
    """Confiança 0..1 do resultado lexical, a partir do ranking TF-IDF:
    força do top-1, destaque dele sobre o 10º e sobre a cauda (20º-60º), e
    cobertura dos termos originais da consulta no trecho vencedor."""
    import numpy as np

    order = np.argsort(-scores)
    t1 = float(scores[order[0]])
    if t1 <= 0:
        return 0.0
    # acervos pequenos têm menos de 10/60 trechos — protege os índices
    stand10 = (t1 / float(scores[order[9]])
               if len(order) > 9 and scores[order[9]] > 0 else 2.5)
    tail_slice = scores[order[20:60]] if len(order) > 20 else scores[order[1:]]
    tail = float(np.mean(tail_slice)) if len(tail_slice) else 0.0
    standtail = t1 / tail if tail > 0 else 4.0
    top = index["chunks"][order[0]]
    orig = set(tokenize(query))
    hay = set(tokenize(top["text"] + " " + top["heading"]))
    cov = len(orig & hay) / len(orig) if orig else 0.0
    conf = (0.45 * min(t1 / 0.25, 1.0)
            + 0.25 * min(stand10 / 2.5, 1.0)
            + 0.15 * cov
            + 0.15 * min(standtail / 4.0, 1.0))
    return conf


def search(index, query, top_n=5, force_tfidf=False, force_hybrid=False):
    import numpy as np

    t0 = time.time()
    vocab, idf = index["vocab"], index["idf"]
    qweights = expand_query(tokenize(query))

    qvec = {}
    for term, qw in qweights.items():
        if term in vocab:
            qvec[vocab[term]] = qw * idf[term]
    if not qvec:
        return [], 0.0, "sem termos no vocabulário", False, 0.0, {}
    norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0

    if index.get("fast"):
        # caminho quente: numpy puro sobre o índice invertido — sem scipy
        scores = np.zeros(len(index["chunks"]), dtype=np.float32)
        term_ptr, doc_ids, wts = index["term_ptr"], index["doc_ids"], index["weights"]
        for j, v in qvec.items():
            s, e = int(term_ptr[j]), int(term_ptr[j + 1])
            if e > s:
                np.add.at(scores, doc_ids[s:e], wts[s:e] * (v / norm))
    else:
        from scipy import sparse

        matrix = index["matrix"]
        q = sparse.csr_matrix(
            ([v / norm for v in qvec.values()], ([0] * len(qvec), list(qvec.keys()))),
            shape=(1, len(vocab)),
        )
        scores = np.asarray((matrix @ q.T).todense()).ravel()

    # bônus: frase exata da consulta aparece no trecho/título
    # (só entre os 60 melhores do TF-IDF; normas calculadas sob demanda e
    # guardadas no próprio trecho, pra não pagar o custo no índice inteiro)
    phrase = normalize(query).strip()
    if len(phrase) >= 8:
        for i in np.argsort(-scores)[:60]:
            ch = index["chunks"][i]
            tn = ch.get("text_norm")
            if tn is None:
                tn = ch["text_norm"] = normalize(ch["text"])
                ch["heading_norm"] = normalize(ch["heading"])
            if phrase in tn or phrase in ch["heading_norm"]:
                scores[i] += 0.25

    conf = confidence(query, scores, index)
    layers = {"estagio1": time.time() - t0}
    if force_tfidf:
        mode = f"TF-IDF + sinônimos (forçado; confiança {conf:.2f})"
    elif force_hybrid or conf < LIMIAR_CONFIANCA:
        t2 = time.time()
        sem = semantic_scores(query, len(index["chunks"]))
        if sem is None:
            mode = (f"cascata estágio 2 sem embeddings disponíveis — lexical "
                    f"(confiança {conf:.2f})")
        else:
            # normaliza cada escore pelo seu máximo ANTES de combinar — sem
            # isso o cosseno dos embeddings (~0,5-0,7 em tudo) engole o TF-IDF
            tf = scores / (scores.max() or 1.0)
            sm = np.clip(sem, 0, None)
            sm = sm / (sm.max() or 1.0)
            scores = 0.60 * tf + 0.40 * sm
            mode = (f"híbrido TF-IDF + embeddings (forçado)"
                    if force_hybrid else
                    f"cascata estágio 2 → híbrido (confiança {conf:.2f} "
                    f"< {LIMIAR_CONFIANCA})")
        layers["estagio2"] = time.time() - t2
    else:
        mode = (f"cascata estágio 1 — lexical (confiança {conf:.2f} "
                f">= {LIMIAR_CONFIANCA})")

    # MODO NORMA: consulta de norma prioriza os arquivos-fonte no ranking.
    norm_mode = is_norm_query(query)
    if norm_mode:
        if "fonte_mask" in index:
            scores[index["fonte_mask"]] *= FONTE_BOOST
        else:
            for i, ch in enumerate(index["chunks"]):
                if os.path.basename(ch["file"]) in ARQUIVOS_FONTE:
                    scores[i] *= FONTE_BOOST
        mode += " | ⚠ MODO NORMA (fontes priorizadas)"

    order = np.argsort(-scores)[:top_n]
    results = [(float(scores[i]), index["chunks"][i]) for i in order if scores[i] > 0]
    return results, time.time() - t0, mode, norm_mode, conf, layers


def main():
    ap = argparse.ArgumentParser(description="Busca rápida em acervo Markdown (TF-IDF + sinônimos, offline).")
    ap.add_argument("--pasta", help="pasta do acervo de arquivos .md (padrão: $BUSCA_PASTA ou .)")
    ap.add_argument("--fontes", help="arquivos-fonte das normas, separados por vírgula (ex.: REGRAS.md,MANUAL.md)")
    ap.add_argument("query", nargs="?", help="pergunta em linguagem natural")
    ap.add_argument("-n", type=int, default=3,
                    help="quantos candidatos mostrar (padrão 3 — as três opções interpretadas)")
    ap.add_argument("--reindex", action="store_true", help="reconstrói o índice TF-IDF")
    ap.add_argument("--embeddings", action="store_true",
                    help="(re)gera o índice vetorial ONNX (precisa do modelo em ./modelo)")
    ap.add_argument("--stats", action="store_true", help="estatísticas do índice")
    ap.add_argument("--tfidf", action="store_true",
                    help="força o modo lexical puro (mais rápido, ~0,3s)")
    ap.add_argument("--hybrid", action="store_true",
                    help="força o híbrido completo (TF-IDF + embeddings)")
    ap.add_argument("--_embed", metavar="TEXTO", help=argparse.SUPPRESS)
    args = ap.parse_args()

    global VAULT_DIR, ARQUIVOS_FONTE
    if args.pasta:
        VAULT_DIR = os.path.expanduser(args.pasta)
    if args.fontes:
        ARQUIVOS_FONTE = {s.strip() for s in args.fontes.split(",") if s.strip()}

    if args._embed is not None:
        # modo interno: imprime o embedding da consulta em JSON (usado pela
        # cascata via subprocesso quando o processo principal não tem
        # onnxruntime). Não é interface pública.
        vec = _embed_texts([args._embed])[0]
        print(json.dumps([float(x) for x in vec]))
        return
    if args.reindex:
        import fcntl
        lock = open(os.path.join(BASE, ".reindex.lock"), "w")
        fcntl.flock(lock, fcntl.LOCK_EX)  # um reindex por vez
        build_index()
        return
    if args.embeddings:
        build_embeddings(load_index())
        return

    if args.stats:
        index = load_index()
        print(f"Trechos: {len(index['chunks'])} | Arquivos: {index['n_files']} | "
              f"Termos: {len(index['vocab'])} | Construído em: {index['built_at']}")
        if os.path.exists(EMB_META_PATH):
            print("Embeddings:", open(EMB_META_PATH).read())
        return
    if not args.query:
        ap.print_help()
        return

    results = None
    nivel = None
    layers = {}
    conf = 0.0
    # MICRO-CACHE DE NORMAS: consulta de norma tenta primeiro o
    # mini-índice (só os arquivos-fonte). Se ele responde com confiança
    # alta, a consulta nem carrega o índice completo.
    if (not args.hybrid and is_norm_query(args.query)
            and os.path.exists(MINI_INDEX_PATH)):
        mini = load_fast_index(MINI_INDEX_PATH)
        m_results, m_dt, m_mode, m_rule, m_conf, _ml = search(
            mini, args.query, args.n,
            force_tfidf=args.tfidf, force_hybrid=False)
        if m_results and m_conf >= LIMIAR_CONFIANCA:
            results, dt, mode, norm_mode = (
                m_results, m_dt, m_mode + " | ⚡ mini-índice de normas", m_rule)
            nivel = "mini-normas"
            layers = {"mini-normas": m_dt}
    if results is None:
        index = load_index()
        results, dt, mode, norm_mode, conf, layers = search(
            index, args.query, args.n,
            force_tfidf=args.tfidf, force_hybrid=args.hybrid)
        nivel = "acervo"
    print(f"🔎 \"{args.query}\"  [{mode}]  ({dt*1000:.0f} ms)")
    print(f"NÍVEL: {nivel}")
    if layers:
        print("⏱ camadas: " + " · ".join(
            f"{k} {v*1000:.0f} ms" for k, v in layers.items()) + "\n")
    if norm_mode:
        print("⚠ NORMA — TEXTO EXATO (vale o texto literal da fonte)\n")
    if not results:
        print("Nenhum trecho relevante encontrado.")
        return
    top_score = results[0][0] or 1.0
    for rank, (score, ch) in enumerate(results, 1):
        rel = score / top_score  # confiança relativa ao melhor candidato
        if norm_mode:
            # regra se repassa EXATA: texto literal completo, sem truncar
            body = ch["text"].strip()
        else:
            body = " ".join(ch["text"].split())
            if len(body) > 420:
                body = body[:420] + "…"
        origem = f"FONTE: {ch['fonte']} — " if ch.get("fonte") else ""
        print(f"{rank}. [{score:.3f}] confiança {rel:.0%} — {origem}{ch['file']}")
        if ch["heading"]:
            print(f"   § {ch['heading']}")
        print(f"   {body}\n")


if __name__ == "__main__":
    main()
