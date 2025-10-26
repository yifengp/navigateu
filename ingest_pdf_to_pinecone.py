# pip install pinecone-client pypdf python-dotenv
import os, re, json, time
from pathlib import Path
from pypdf import PdfReader
from pinecone import Pinecone
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()  # .env 里放 PINECONE_API_KEY, OPENAI_API_KEY, (可选) OPENAI_BASE_URL

INDEX_NAME = "navigateu-courses"      # 你的索引（已在控制台设置 Integrated Embedding + cosine）
NAMESPACE  = "courses"        # 命名空间
DOC_ID     = "INF1005H_F25"   # 本文档的 id

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)

# OpenAI 客户端：用于 sections/skills 推断 + embedding（screen before upload）
oa = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))


def norm_ws(t: str) -> str:
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)         # 修复连字符换行
    t = re.sub(r"[ \t]+", " ", t)                  # 多空格→单空格
    t = re.sub(r"\n{3,}", "\n\n", t)               # 合并空行
    return t.strip()

def chunk(text: str, max_chars=1800, overlap=300):
    text = text.strip()
    if len(text) <= max_chars: return [text]
    out, i = [], 0
    while i < len(text):
        j = min(i+max_chars, len(text))
        out.append(text[i:j].strip())
        if j == len(text): break
        i = max(0, j-overlap)
    return out

# ---------- 新增：基于规则 + LLM 推断 section（返回 list） ----------
SECTION_KEYWORDS = {
    "learning_outcomes": r"(learning outcome|intended learning|learning objectives|learning goals)",
    "assignments": r"(assignment|deliverable|project|essay|lab|analysis|report|presentation)",
    "weekly_topics": r"(week \d|weekly|agenda|schedule|topic|module)",
    "tools": r"(python|r studio|figma|excel|git|github|pandas|sql|jira|tool|software)",
    "prerequisites": r"(prereq|prerequisite|required background|recommended background)",
    "deadlines": r"(due|deadline|submission|submit|late policy|add/drop|academic dates)",
    "overview": r"(course description|overview|workshop|course aims|course objectives)"
}

def infer_sections_rule(text: str):
    t = text.lower()
    hits = []
    for sec, pat in SECTION_KEYWORDS.items():
        if re.search(pat, t):
            hits.append(sec)
    return hits

def infer_sections_llm(text: str):
    prompt = (
        "Classify the course text below into 0 or more section labels (return a JSON array; example labels:"
        "learning_outcomes, assignments, weekly_topics, tools, prerequisites, deadlines, overview)."
        "Return only the JSON array, with no extra text \n\n context:\n" + text[:4000]
    )
    try:
        resp = oa.responses.create(
            model="gpt-5-nano",
            input=[{"role":"user","content":[{"type":"input_text","text":prompt}]}],
            max_output_tokens=200
        )
        out = resp.output_text.strip()
        parsed = json.loads(out)
        if isinstance(parsed, list):
            return [p for p in parsed if isinstance(p, str)]
    except Exception:
        return []
    return []

def infer_sections(text: str):
    hits = infer_sections_rule(text)
    if hits:
        return list(dict.fromkeys(hits))  # remove dup, keep order
    # 若规则未命中，用 LLM 作为后备
    llm_hits = infer_sections_llm(text)
    if llm_hits:
        return llm_hits
    return ["overview"]

# ---------- 新增：用 LLM 抽取 skills ----------
SKILL_PROMPT_PREFIX = (
    "From the course text below, extract explicit or implicit skills, tools, or abilities.Return a JSON array (lowercase phrases), e.g., [\"user research\",\"python\",\"data cleaning\"]."
)

def extract_skills_llm(text: str):
    prompt = SKILL_PROMPT_PREFIX + text[:4000]
    try:
        resp = oa.responses.create(
            model="gpt-5-nano",
            input=[{"role":"user","content":[{"type":"input_text","text":prompt}]}],
            max_output_tokens=300
        )
        out = resp.output_text.strip()
        try:
            parsed = json.loads(out)
            if isinstance(parsed, list):
                return [s.strip().lower() for s in parsed if isinstance(s, str)]
        except:
            # fallback: split by commas/newlines
            parts = re.split(r"\n|,|;", out)
            return [p.strip().lower() for p in parts if p.strip()]
    except Exception:
        return []
    return []

# 简单归一化（可替换为更复杂的 canonical map）
def canonicalize_skills(skills: list):
    mapped = []
    for s in skills:
        s2 = s.lower().strip()
        s2 = re.sub(r"\s+", " ", s2)
        mapped.append(s2)
    return list(dict.fromkeys(mapped))

def pdf_to_records(pdf_path, doc_id, common_meta):
    recs = []
    reader = PdfReader(pdf_path)
    for p, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        # 去页码行
        lines = [ln for ln in raw.splitlines() if not re.fullmatch(r"\s*\d+\s*", ln.strip())]
        txt = norm_ws("\n".join(lines))
        if not txt: continue
        for k, ch in enumerate(chunk(txt), start=1):
            sections = infer_sections(ch)
            skills = extract_skills_llm(ch)
            canonical = canonicalize_skills(skills)
            recs.append({
                "id": f"{doc_id}#p{p}#c{k}",
                "text": ch,
                "metadata": {
                    **common_meta,
                    "doc_id": doc_id,
                    "page": p,
                    "source": str(Path(pdf_path).resolve()),
                    "sections": sections,
                    "extracted_skills": skills,
                    "canonical_skills": canonical
                }
            })
    return recs

def texts_to_records(items, group_id, common_meta):
    recs = []
    for i, it in enumerate(items, start=1):
        text = it["text"]
        provided_meta = it.get("meta") or {}
        for k, ch in enumerate(chunk(norm_ws(text)), start=1):
            # 优先使用用户给的 section(s)
            if provided_meta.get("sections"):
                sections = provided_meta["sections"]
            elif provided_meta.get("section"):
                sections = [provided_meta["section"]]
            else:
                sections = infer_sections(ch)
            skills = provided_meta.get("extracted_skills") or extract_skills_llm(ch)
            canonical = canonicalize_skills(skills)
            recs.append({
                "id": f"TEXT#{group_id}#i{i}#c{k}",
                "text": ch,
                "metadata": {
                    **common_meta,
                    **provided_meta,
                    "doc_id": group_id,
                    "sections": sections,
                    "extracted_skills": skills,
                    "canonical_skills": canonical,
                    "source": "manual_input"
                }
            })
    return recs

# ---------- 新增：用 OpenAI 生成 embeddings，然后 upsert 到 Pinecone（带 metadata） ----------
def upsert_with_openai_embeddings(records, batch_size=50, pause=0.1):
    buf = []
    for r in records:
        # 尽量避免超长文本作为 embedding input（截断为合理长度）
        text_for_emb = (r["text"][:2000]) if len(r["text"]) > 2000 else r["text"]
        emb = oa.embeddings.create(model="text-embedding-3-small", input=text_for_emb)
        vector = emb.data[0].embedding
        buf.append({"id": r["id"], "values": vector, "metadata": r["metadata"]})
        if len(buf) >= batch_size:
            index.upsert(vectors=buf, namespace=NAMESPACE)
            buf = []
            time.sleep(pause)
    if buf:
        index.upsert(vectors=buf, namespace=NAMESPACE)

# ---------- 示例主流程：PDF + 手动文本 -> 标注 -> 抽技能 -> upsert ----------
if __name__ == "__main__":
    common_meta = {
        "dept":"INF", "level":"Grad", "term":"Fall 2025",
        "course_id":"INF1005H", "title":"Information Workshop I (Dark UX)",
        "url":"https://ischool.utoronto.ca"
    }

    # 1) PDF → 记录
    pdf_path = r"C:\Users\ypeng\Desktop\UofT\2025FALL\1786\project\NavigteU\INF1005H F25 Course Outline v1.0.pdf"
    pdf_records = pdf_to_records(pdf_path, DOC_ID, common_meta)

    # 2) 文字输入 → 记录（示例）
    text_records = texts_to_records([
        {"text": "Workshops are experiential, participatory courses exploring topics in information in which students work in groups.\
                    Workshops are 6-week, 0.25 FCE elective courses that are normally taught twice in a term (INF1005H as the first offering and INF1006H \
                    as the second offering). Students cannot complete the same topic of INF1005H or INF1006H twice; they must take different topics for each course. \
         Students may enroll in INF1005H and INF1006H in any term they are offered (that is, students can complete INF1005H and INF1006H in the same term or may take them in different terms). Students may complete both INF1005H and INF1006H to get 0.5 FCE (equivalent of one 12-week course) or take one workshop (either INF1005H or INF1006H) and count the 0.25 FCE credit as an EXTra to their total degree credits requirements.",
         "meta": {"section":"overview"}}
    ], group_id="INF1005H_NOTES", common_meta=common_meta)

    all_records = pdf_records + text_records
    print(f"Prepared {len(all_records)} records; first sample metadata keys:", list(all_records[0]["metadata"].keys()))

    # 3) 用 OpenAI 生成 embedding 并上传（screened by sections/skills already）
    upsert_with_openai_embeddings(all_records)
    print(f"Upserted {len(all_records)} chunks to {INDEX_NAME}/{NAMESPACE}")

    # 4) 示例：给定 job skills，映射到课程（基于 embedding + section filter）
    def map_job_skills_to_courses(job_skills, top_k=5):
        agg = {}
        for s in job_skills:
            emb = oa.embeddings.create(model="text-embedding-3-small", input=s)
            vec = emb.data[0].embedding
            res = index.query(namespace=NAMESPACE, top_k=top_k, include_metadata=True, vector=vec,
                              filter={"sections": {"$in": ["assignments","learning_outcomes","weekly_topics","project_description","tools"]}})
            for m in res.get("matches", []):
                cid = m["metadata"].get("course_id") or m["metadata"].get("doc_id")
                score = m.get("score", 0)
                agg.setdefault(cid, []).append((s, m["id"], score, m["metadata"].get("canonical_skills", [])))
        # 汇总为简单排名：按匹配次数与平均 score 排序
        out = []
        for cid, hits in agg.items():
            avg_score = sum(h[2] for h in hits) / len(hits)
            out.append({"course_id": cid, "matches": hits, "avg_score": avg_score, "count": len(hits)})
        out.sort(key=lambda x: (x["count"], x["avg_score"]), reverse=True)
        return out

    # quick demo
    demo = map_job_skills_to_courses(["user research", "data cleaning", "python"], top_k=10)
    print("Mapping demo:", json.dumps(demo, indent=2))

