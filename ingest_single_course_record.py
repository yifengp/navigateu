# ...existing code...
# pip install pinecone-client pypdf python-dotenv openai
import os, re, json, time
from pathlib import Path
from pypdf import PdfReader
from pinecone import Pinecone
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # .env 里放 PINECONE_API_KEY, OPENAI_API_KEY, (可选) OPENAI_BASE_URL

INDEX_NAME = os.getenv("PINECONE_INDEX", "navigateu-courses")
NAMESPACE  = os.getenv("PINECONE_NAMESPACE", "courses")
DOC_ID     = "INF1005H_F25"   # 本文档的 id (可替换)

# 安全读取 API key
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY 未设置，请在 .env 中配置")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY 未设置，请在 .env 中配置")

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

# OpenAI 客户端：用于 sections/skills/prereqs 推断 + embedding
oa = OpenAI(api_key=OPENAI_API_KEY, base_url=os.getenv("OPENAI_BASE_URL"))

def norm_ws(t: str) -> str:
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)         # 修复连字符换行
    t = re.sub(r"[ \t]+", " ", t)                  # 多空格→单空格
    t = re.sub(r"\n{3,}", "\n\n", t)               # 合并空行
    return t.strip()

# 简单归一化（小写、去多空格、去重复）
SKILL_SYNONYMS = {
    "py": "python",
    "pandas library": "pandas",
    "data-cleaning": "data cleaning",
    "user research methods": "user research"
}
def canonicalize_skills(skills: list):
    mapped = []
    for s in skills:
        if not s: continue
        s2 = s.lower().strip()
        s2 = re.sub(r"[^\w\s\-]", "", s2)
        s2 = re.sub(r"\s+", " ", s2)
        if s2 in SKILL_SYNONYMS:
            s2 = SKILL_SYNONYMS[s2]
        if s2 and s2 not in mapped:
            mapped.append(s2)
    return mapped

# prompt：要求返回 JSON object { "skills": [...], "prerequisites": [...] }
SKILL_PREREQ_PROMPT_STRICT = (
    "You are a parser. From the course text below, return ONLY a valid JSON object with two fields:\n"
    '  - \"skills\": an array of short lowercase phrases (skills/tools students will learn). If none, return an empty array.\n'
    '  - \"prerequisites\": an array of short lowercase phrases (required background). If none, return an empty array.\n'
    "Return exactly one JSON object and nothing else (no explanation, no trailing text).\n\n"
    "Example output format:\n"
    '{"skills":["python","data cleaning"],"prerequisites":["intro to programming"]}\n\n'
    "Now analyze the following text and output the JSON object.\n\nText:\n"
)

# extract manually skills fallback
def extract_skills_fallback(text: str) -> list:
    """
    宽松后备：从非 JSON 的 LLM 输出或原文中抽取可能的技能短语。
    更稳健地处理诸如 "Skills: ux research / ui design" 这类行：
      - 去掉前缀 label (skills, learning outcomes 等)
      - 将 / | 等分隔符规范为逗号并拆分
      - 去除多余标点并去重，保持顺序
    """
    if not text:
        return []
    t = text
    found = []

    # 1) 先查找明显被 label 标注的一行（优先）
    m = re.search(r"(?mi)^(?:\s*(?:skills|skill|learning outcomes?|learning objectives?)\s*[:\-–—]*\s*)(.+)$", t, flags=re.M)
    candidates_src = []
    if m:
        candidates_src.append(m.group(1))
    else:
        candidates_src.append(t)

    # 2) 规范分隔符（把 / | 等换成逗号，确保标点周围有空格）
    norm_src = []
    for src in candidates_src:
        s = src
        s = re.sub(r"[\/\|•·]", ",", s)                # 常见分隔符 -> 逗号
        s = re.sub(r"(?<=\w)[\:]\s*(?=\w)", ", ", s)  # 把 "Skills:ux" 这类用逗号分开
        s = re.sub(r"[，；;]+", ",", s)
        norm_src.append(s)

    # 3) 分割为候选短语（按行/逗号/分号/and 等）
    parts = []
    for s in norm_src:
        for part in re.split(r"\n|,|;|\band\b|\b＆\b", s, flags=re.I):
            p = part.strip(" \t-•:()\n\r")
            if p:
                parts.append(p)

    # 4) 清理每个短语，排除过长的句子，保留短短语（2..6 words）
    for p in parts:
        # 移除多余标点并规范空格
        p2 = re.sub(r"[^\w\s\-]", "", p).strip().lower()
        p2 = re.sub(r"\s+", " ", p2)
        # 去掉可能的前缀词如 "skills"、"learning outcomes" 残留
        p2 = re.sub(r"^(skills?|learning outcomes?|learning objectives?)\s*", "", p2)
        if 1 <= len(p2.split()) <= 6 and p2 not in found:
            found.append(p2)

    # 5) 保底：用原文中的候选词表进行查找（保留原逻辑）
    CANDIDATES = [
        "python","pandas","sql","excel","figma","git","github","r","javascript",
        "data cleaning","data analysis","data visualization","user research",
        "usability testing","prototyping","machine learning","statistics","ux","ui","product design"
    ]
    lowt = t.lower()
    for cand in CANDIDATES:
        if re.search(r"\b" + re.escape(cand) + r"\b", lowt) and cand not in found:
            found.append(cand)

    return found

def extract_prereqs_fallback(text: str) -> list:
    """
    规则查找 prerequisite 段落或短语。
    """
    if not text:
        return []
    t = text.lower()
    hits = []
    # 常见前缀
    for m in re.finditer(r"(prereq|prerequisite|required background|recommended background)[\s:\-]*([^\.\n]{1,200})", t):
        val = m.group(2).strip()
        if val and val not in hits:
            hits.append(val)
    # 尝试抓取 "requires X" 模式
    for m in re.finditer(r"(requires|must have|must be able to)[\s\:]*([a-z0-9 ,/()\-]{2,120})", t):
        val = m.group(2).strip()
        if val and val not in hits:
            hits.append(val)
    return [h.strip().lower() for h in hits]


def extract_text_with_pypdf(reader):
    """
    Use pypdf (PdfReader) to extract text from all pages and normalize whitespace.
    Returns combined text (may be empty if PDF is scanned image).
    """
    pages = []
    try:
        for p in reader.pages:
            txt = p.extract_text() or ""
            pages.append(norm_ws(txt))
    except Exception as e:
        print("pypdf page extraction error:", e)
    return "\n\n".join(pages).strip()

# parse the respnse
def extract_text_from_resp(resp) -> str:
    """
    Robustly extract human-visible text from oa.responses.create response object.
    Prefer explicit text fields. Skip 'reasoning' items and avoid stringifying SDK objects.
    """
    try:
        # 1) preferred easy field
        if getattr(resp, "output_text", None):
            return (resp.output_text or "").strip()

        out = ""
        if getattr(resp, "output", None):
            items = resp.output if isinstance(resp.output, list) else [resp.output]
            for it in items:
                # Skip non-human reasoning items
                it_type = getattr(it, "type", None) or (it.get("type") if isinstance(it, dict) else None)
                if it_type == "reasoning":
                    continue

                cont = getattr(it, "content", None) or (it.get("content") if isinstance(it, dict) and "content" in it else None)
                if not cont:
                    # try common direct text attributes
                    txt_attr = getattr(it, "text", None) or (it.get("text") if isinstance(it, dict) and "text" in it else None)
                    if isinstance(txt_attr, str) and txt_attr.strip():
                        out += txt_attr
                    # otherwise skip this item (avoid dumping entire SDK object)
                    continue

                # content may be list of blocks or dict or str
                if isinstance(cont, list):
                    for block in cont:
                        if isinstance(block, dict):
                            if "text" in block and isinstance(block["text"], str):
                                out += block["text"]
                            elif "content" in block and isinstance(block["content"], str):
                                out += block["content"]
                        elif isinstance(block, str):
                            out += block
                elif isinstance(cont, dict):
                    for v in cont.values():
                        if isinstance(v, str):
                            out += v
                elif isinstance(cont, str):
                    out += cont

        # final fallback: if resp is dict and has 'output' we try to stringify that safely
        if not out and isinstance(resp, dict) and "output" in resp:
            try:
                # Prefer extracting text fields from dict output if present
                out = ""
                items = resp["output"] if isinstance(resp["output"], list) else [resp["output"]]
                for it in items:
                    if isinstance(it, dict):
                        cont = it.get("content")
                        if isinstance(cont, list):
                            for block in cont:
                                if isinstance(block, dict) and isinstance(block.get("text"), str):
                                    out += block["text"]
                        elif isinstance(cont, dict):
                            for v in cont.values():
                                if isinstance(v, str):
                                    out += v
                        elif isinstance(cont, str):
                            out += cont
                out = out.strip()
            except Exception:
                out = ""

        return (out or "").strip()
    except Exception as e:
        print("extract_text_from_resp error:", e)
        return ""

def call_llm_and_parse(prompt_text, max_tokens=400):
    """
    Robust call: try simple string 'input' first (returns human text in most SDKs),
    if empty, retry with structured input and print resp for diagnosis.
    """
    try:
        # 1) Try the simple-string signature first (preferred)
        try:
            resp = oa.responses.create(model="gpt-5-nano", input=prompt_text, max_output_tokens=max_tokens)
        except Exception as e:
            # some SDK/environments may require structured input; remember the error and continue to structured attempt
            print("DEBUG: simple-string call failed:", e)
            resp = None

        raw = extract_text_from_resp(resp) if resp is not None else ""
        if raw:
            return raw

        # 2) If nothing, try the structured input (older pattern) and capture full resp for debugging
        try:
            resp2 = oa.responses.create(
                model="gpt-5-nano",
                input=[{"role":"user","content":[{"type":"input_text","text":prompt_text}]}],
                max_output_tokens=max_tokens
            )
            raw2 = extract_text_from_resp(resp2)
            if raw2:
                return raw2
            # if still empty, print full resp2 for diagnosis (truncated)
            try:
                print("DEBUG: structured resp2 (partial):", repr(resp2)[:3000])
            except Exception:
                pass
            return raw2 or ""
        except Exception as e2:
            print("DEBUG: structured call failed:", e2)
            # if both fail, try to at least return empty string
            return ""
    except Exception as e:
        print("LLM call failed:", e)
        return ""

# Now update extract_skills_and_prereqs_llm to use call_llm_and_parse and parse the raw string
def extract_skills_and_prereqs_llm(text: str):
    if not text or len(text.strip()) < 30:
        print("WARNING: text too short for LLM extraction (len=%d). Skipping." % (len(text) if text else 0))
        return [], []
    prompt = SKILL_PREREQ_PROMPT_STRICT + text[:3800]
    raw = call_llm_and_parse(prompt, max_tokens=400)
    print("LLM raw output (skills+prereqs) preview:")
    print(raw[:2000])
    # try strict JSON parse first
    try:
        parsed = json.loads(raw)
        skills = parsed.get("skills", []) if isinstance(parsed.get("skills", []), list) else []
        prereqs = parsed.get("prerequisites", []) if isinstance(parsed.get("prerequisites", []), list) else []
        return [s.strip().lower() for s in skills if isinstance(s, str)], [p.strip().lower() for p in prereqs if isinstance(p, str)]
    except Exception:
        pass
    # try extracting JSON-like block
    m = re.search(r"(\{[\s\S]*\})", raw)
    if m:
        try:
            parsed = json.loads(m.group(1))
            skills = parsed.get("skills", []) if isinstance(parsed.get("skills", []), list) else []
            prereqs = parsed.get("prerequisites", []) if isinstance(parsed.get("prerequisites", []), list) else []
            return [s.strip().lower() for s in skills if isinstance(s, str)], [p.strip().lower() for p in prereqs if isinstance(p, str)]
        except Exception:
            pass
    # try first array
    m2 = re.search(r"(\[[\s\S]*\])", raw)
    if m2:
        try:
            arr = json.loads(m2.group(1))
            if isinstance(arr, list):
                return [s.strip().lower() for s in arr if isinstance(s, str)], []
        except:
            pass
    # fallback to parsing raw text / original text
    print("LLM did not return parseable JSON. Using fallback extraction on LLM raw output and original text.")
    fallback_from_raw = extract_skills_fallback(raw or text)
    prereq_fallback = extract_prereqs_fallback(raw or text)
    if not fallback_from_raw:
        fallback_from_raw = extract_skills_fallback(text)
    if not prereq_fallback:
        prereq_fallback = extract_prereqs_fallback(text)
    return fallback_from_raw, prereq_fallback


# related
def extract_relevant_text(full_text: str) -> str:
    """
    从完整 syllabus 中提取最可能包含技能/先决条件的段落：
    - 优先选取包含 learning outcomes/objectives/skills/prereq/course description 的段落
    - 否则返回全文前 3000 字作为降噪输入
    """
    if not full_text:
        return ""
    paras = [p.strip() for p in re.split(r"\n{1,}", full_text) if p.strip()]
    keywords = [
        "learning outcome", "learning outcomes", "learning objectives", "learning objective",
        "skills", "tools", "course description", "course aims", "learning goals",
        "prerequisite", "prereq", "required background", "recommended background"
    ]
    selected = []
    for i, p in enumerate(paras):
        pl = p.lower()
        if any(k in pl for k in keywords):
            for j in range(max(0, i-1), min(len(paras), i+2)):
                if paras[j] not in selected:
                    selected.append(paras[j])
    if selected:
        out = "\n\n".join(selected)
        return out[:3800]
    return full_text[:3000]




def pdf_to_aggregate_record(pdf_path: str, doc_id: str, common_meta: dict, extra_text: str = ""):
    """
    Aggregate PDF into a single record. If extra_text provided, append it to the extracted PDF text
    so LLM will consider it when producing overview/skills/prereqs.
    """
    # 1) try pypdf extraction
    try:
        reader = PdfReader(pdf_path)
        full_text = extract_text_with_pypdf(reader)
    except Exception as e:
        print("pypdf extraction error:", e)
        full_text = ""

    # 3) append extra_text (manual overview/text input) if provided
    extra_text = (extra_text or "").strip()
    if extra_text:
        if full_text:
            full_text = full_text + "\n\n" + extra_text
        else:
            full_text = extra_text

    print("Full text length:", len(full_text))
    print("Full text preview:", (full_text[:500].replace("\n"," ") if full_text else "<EMPTY>"))

    if not full_text or len(full_text.strip()) < 20:
        print("No usable text extracted from PDF and no extra text provided. Please check PDF or provide manual text input.")
        return None

    # 4) extract skills and prereqs (LLM)
    skills, prereqs = extract_skills_and_prereqs_llm(full_text)
    canonical = canonicalize_skills(skills)

    # 5) overview summary (LLM)
    relevant = extract_relevant_text(full_text)
    if extra_text:
        relevant = (relevant + "\n\n" + extra_text)[:3800] if relevant else extra_text[:3800]

    summary_prompt = (
        "Briefly (1 short paragraph) summarize the course learning outcomes and main skills/tools students will gain. "
        "Do NOT include contact info, dates, or grading details.\n\n" + relevant
    )

    # DEBUG: print what we're actually sending to the LLM
    # DEBUG: print what we're actually sending to the LLM
    print("DEBUG: summary_prompt length:", len(summary_prompt))
    print("DEBUG: summary_prompt preview:", repr(summary_prompt[:800]))

    overview = ""
    try:
        raw_over = call_llm_and_parse(summary_prompt, max_tokens=400)
        print("DEBUG: raw_over preview:", raw_over[:800])
        overview = raw_over.strip()
        if not overview:
            if canonical:
                overview = "Skills: " + ", ".join(canonical[:8])
            else:
                overview = (relevant or full_text)[:1000].replace("\n", " ")
        print("DEBUG: final overview (after fallback):", overview[:1000])
    except Exception as e:
        print("Overview LLM failed:", e)
        overview = (relevant or full_text)[:1000].replace("\n", " ")

    emb_text = (overview + " " + " ".join(canonical)).strip()[:2000]

    rec = {
        "id": f"{doc_id}#doc",
        "text": emb_text,
        "metadata": {
            **common_meta,
            "doc_id": doc_id,
            "sections": ["overview"],
            "overview": overview,
            "extracted_skills": skills,
            "canonical_skills": canonical,
            "prerequisites": prereqs
        }
    }
    return rec

def upsert_with_openai_embeddings(records, batch_size=50, pause=0.1):
    buf = []
    for r in records:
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

if __name__ == "__main__":
    common_meta = {
        "dept":"INF", "level":"Grad", "term":"Fall 2025",
        "course_id":"INF1005H", "title":"Information Workshop I (Dark UX)",
        "url":"https://ischool.utoronto.ca/course/information-workshops-i/"
    }

    pdf_path = r"" #C:\Users\ypeng\Desktop\UofT\2025FALL\1786\project\NavigteU\INF1005H F25 Course Outline v1.0.pdf
    if not Path(pdf_path).exists():
        raise RuntimeError(f"PDF 文件不存在：{pdf_path}")

    manual_overview = (
        "Workshops are experiential, participatory courses exploring topics in information in which students work in groups. "
        "Workshops are 6-week, 0.25 FCE elective courses that are normally taught twice in a term (INF1005H as the first offering and INF1006H as the second offering). "
        "Students cannot complete the same topic of INF1005H or INF1006H twice; they must take different topics for each course. "
        "Students may enroll in INF1005H and INF1006H in any term they are offered (that is, students can complete INF1005H and INF1006H in the same term or may take them in different terms). "
        "Students may complete both INF1005H and INF1006H to get 0.5 FCE (equivalent of one 12-week course) or take one workshop (either INF1005H or INF1006H) and count the 0.25 FCE credit as an EXTra to their total degree credits requirements. "
        "There is no prerequiste of this course. "
        "However, you are required to have a computer science background and the knowledge of cybersecurity."
        "The skill you will learn would be ux research ui design, and product design. "
    
    )

    # 现在把 manual_overview 传入，让 LLM 在聚合时一起考虑
    doc_rec = pdf_to_aggregate_record(pdf_path, DOC_ID, common_meta, extra_text=manual_overview)
    if not doc_rec:
        print("未从 PDF 与手动文本提取到足够内容，跳过上传。")
    else:
        # 打印 LLM 提取的原始字段以便人工审查
        print("Final metadata preview:")
        print(json.dumps(doc_rec["metadata"], indent=2, ensure_ascii=False))
        # 上载到 Pinecone（会覆盖相同 id）
        upsert_with_openai_embeddings([doc_rec])
        print("Upserted doc-level record (id=%s) to index %s namespace %s" % (doc_rec["id"], INDEX_NAME, NAMESPACE))