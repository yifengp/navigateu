# mvp_navigateu.py
import os
import time
import json
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv

# ---- OpenAI / Pinecone SDKs ----
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

# ==========
# Config
# ==========
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PC_CLOUD = os.getenv("PC_CLOUD", "aws")
PC_REGION = os.getenv("PC_REGION", "us-east-1")

# Embedding 模型（便宜、足够 MVP）：1536 维
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536

# （可选）用于把用户英文段落“归一化为技能清单”的便宜对话模型
# 你也可以换成 gpt-4o-mini
LLM_MODEL = "gpt-5-nano"

# Pinecone Index 名称
INDEX_NAME = "navigateu-mvp-index"

# ==========
# Clients
# ==========
oa = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)

# ==========
# 示例数据（你可以替换为自己的 JSON）
# ==========
# 课程样例：最少字段——课程ID、名称、概述、技能、先修
sample_courses: List[Dict[str, Any]] = [
    {
        "course_id": "CSC1001",
        "course_name": "Intro to Data Analysis",
        "overview": "Learn basic data analysis with Python and spreadsheets.",
        "skills": ["Python", "Data Cleaning", "Descriptive Statistics", "Spreadsheets"],
        "prerequisite": []
    },
    {
        "course_id": "CSC2005",
        "course_name": "SQL for Analytics",
        "overview": "Hands-on SQL for querying, joins, aggregations, and window functions.",
        "skills": ["SQL", "Joins", "Aggregations", "Window Functions"],
        "prerequisite": []
    },
    {
        "course_id": "ECE1786",
        "course_name": "Application NLP",
        "overview": "Learning more about NLP by handson projects.",
        "skills": ["NLP", "Deeplearning", "Engineering", "project management"],
        "prerequisite": ["Machine learning"]
    },
    {
        "course_id": "CSC3010",
        "course_name": "Machine Learning Foundations",
        "overview": "Supervised and unsupervised learning with scikit-learn.",
        "skills": ["Machine Learning", "scikit-learn", "Model Evaluation", "Feature Engineering"],
        "prerequisite": ["Python", "Descriptive Statistics"]
    },
    {
        "course_id": "CSC2102",
        "course_name": "Data Visualization",
        "overview": "Principles and tools for effective visual storytelling.",
        "skills": ["Data Visualization", "Matplotlib", "Dashboarding", "Storytelling"],
        "prerequisite": ["Python"]
    }
]

# 目标岗位样例：数据分析师
sample_jobs = [
    {
        "job_id": "job_da_001",
        "job_title": "Data Analyst",
        "expected_skills": [
            "SQL", "Data Cleaning", "Descriptive Statistics",
            "Data Visualization", "Business Communication", "Python"
        ]
    },
    {
        "job_id": "job_da_002",
        "job_title": "Developer",
        "expected_skills": [
            "Python", "C", "HTML",
            "Data Visualization", "Business Communication"
        ]
    }
]

# 用户英文自述样例
user_paragraph = """
I want to become a data analyst. I have done basic Python scripting and some Excel work.
I have not used SQL much and I want to learn how to query databases. 
I’m also interested in data visualization and telling stories with data.
"""


# ==========
# 工具函数
# ==========
def ensure_index():
    """创建（若不存在）Pinecone Serverless 索引。"""
    existing = [idx["name"] for idx in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            spec=ServerlessSpec(cloud=PC_CLOUD, region=PC_REGION),
            metric="cosine"
        )
        # 等索引就绪
        while True:
            ready = pc.describe_index(INDEX_NAME).status["ready"]
            if ready:
                break
            time.sleep(1)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """批量调用 OpenAI Embeddings。"""
    # OpenAI python SDK 支持一次多输入
    resp = oa.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def normalize_skills_via_llm(text: str, skill_pool: List[str]) -> List[str]:
    """
    用便宜模型把用户段落对齐到技能清单（soft match）。
    这里通过 few-shot 指导模型只在给定 skill_pool 中选择，避免幻觉。
    """
    sys = (
        "You extract skills from the user's paragraph. "
        "ONLY return a JSON array of strings, each string must be selected from the provided skill list."
    )
    msg = f"""
User paragraph:
{text.strip()}

Allowed skills (choose any subset, exact casing):
{json.dumps(skill_pool, ensure_ascii=False)}

Return JSON array only.
"""
    comp = oa.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": sys},
                  {"role": "user", "content": msg}],
    )
    raw = comp.choices[0].message.content.strip()
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            # 去重 + 保序
            seen = set()
            out = []
            for s in data:
                if isinstance(s, str) and s not in seen and s in skill_pool:
                    seen.add(s)
                    out.append(s)
            return out
    except Exception:
        pass
    # 回退：如果 LLM 解析失败，做个简单词匹配
    low = text.lower()
    got = []
    for s in skill_pool:
        if s.lower() in low and s not in got:
            got.append(s)
    return got


def make_course_vector_text(c: Dict[str, Any]) -> str:
    """把课程字段拼成一个用于向量化的文本（简单好用的做法）。"""
    return (
        f"CourseID: {c['course_id']}\n"
        f"Name: {c['course_name']}\n"
        f"Overview: {c['overview']}\n"
        f"Skills: {', '.join(c['skills'])}\n"
        f"Prerequisite: {', '.join(c['prerequisite']) if c['prerequisite'] else 'None'}"
    )


def upsert_samples():
    """把 sample job / courses 各自写入不同 namespace。"""
    ensure_index()
    index = pc.Index(INDEX_NAME)

    # upsert courses
    course_texts = [make_course_vector_text(c) for c in sample_courses]
    course_vecs = embed_texts(course_texts)
    course_items = []
    for c, v in zip(sample_courses, course_vecs):
        course_items.append({
            "id": c["course_id"],
            "values": v,
            "metadata": {
                "type": "course",
                "course_id": c["course_id"],
                "course_name": c["course_name"],
                "overview": c["overview"],
                "skills": c["skills"],
                "prerequisite": c["prerequisite"]
            }
        })
    index.upsert(vectors=course_items, namespace="courses")

    # upsert job（把 expected_skills 拼文本）
    job_texts = [f"Job: {j['job_title']}\nExpected Skills: {', '.join(j['expected_skills'])}" for j in sample_jobs]
    job_vecs = embed_texts(job_texts)
    job_items = []
    for j, v in zip(sample_jobs, job_vecs):
        job_items.append({
            "id": j["job_id"],
            "values": v,
            "metadata": {
                "type": "job",
                "job_id": j["job_id"],
                "job_title": j["job_title"],
                "expected_skills": j["expected_skills"]
            }
        })
    resp = index.upsert(vectors=job_items, namespace="jobs")
    print("Upsert jobs response:", resp)

    # quick verify: describe stats and fetch one job
    stats = index.describe_index_stats()
    print("Index namespaces:", list(stats.get("namespaces", {}).keys()))
    fetched = index.fetch(ids=[sample_jobs[0]["job_id"]], namespace="jobs")
    #print("Fetched job sample:", fetched)


def compute_gap(user_skills: List[str], job_skills: List[str]) -> List[str]:
    """差距技能 = 岗位期望 - 用户已有（大小写不敏感）。"""
    have = {s.lower() for s in user_skills}
    gap = [s for s in job_skills if s.lower() not in have]
    return gap


def search_courses_for_gap(gap_skills: List[str], top_k_each: int = 3) -> List[Dict[str, Any]]:
    """
    把 gap 技能当查询意图，检索课程。
    策略：将每个 gap 技能作为一个查询，取 top_k_each；再按“覆盖技能数 + 平均相似度”综合排序。
    """
    if not gap_skills:
        return []

    index = pc.Index(INDEX_NAME)

    # 逐技能检索
    course_hits: Dict[str, Dict[str, Any]] = {}  # course_id -> {score_sum, count, metaskills}
    for skill in gap_skills:
        q_vec = embed_texts([f"Course teaching: {skill}"])[0]
        res = index.query(
            namespace="courses",
            vector=q_vec,
            top_k=top_k_each,
            include_values=False,
            include_metadata=True
        )
        for m in res["matches"]:
            cid = m["id"]
            meta = m["metadata"]
            entry = course_hits.setdefault(cid, {
                "course": meta,
                "score_sum": 0.0,
                "count": 0,
                "cover": set()
            })
            entry["score_sum"] += float(m["score"])
            entry["count"] += 1
            # 标记该课程可能覆盖了哪个 gap 技能（用简单词匹配）
            skill_list = meta.get("skills", [])
            if any(skill.lower() == s.lower() for s in skill_list):
                entry["cover"].add(skill)

    # 汇总排序：先按覆盖的 gap 技能数降序，再按平均分降序
    ranked = sorted(
        course_hits.values(),
        key=lambda x: (len(x["cover"]), x["score_sum"] / max(1, x["count"])),
        reverse=True
    )

    results = []
    for r in ranked:
        c = r["course"]
        results.append({
            "course_id": c["course_id"],
            "course_name": c["course_name"],
            "overview": c["overview"],
            "skills": c["skills"],
            "prerequisite": c["prerequisite"],
            "covers_gap": sorted(list(r["cover"])),
            "match_score_avg": round(r["score_sum"] / max(1, r["count"]), 4)
        })
    return results

def infer_target_and_skills(user_text: str, jobs: List[Dict[str, Any]], skill_pool: List[str]) -> Tuple[Dict[str, Any], List[str]]:
    """
    从用户文本推断目标岗位（从 jobs 列表选择）和用户已有技能（从 skill_pool 中选择）。
    返回 (selected_job_dict, inferred_skills_list)。
    优先使用 LLM，失败时回退到简单关键词匹配。
    """
    # 构建 jobs 列表文本
    jobs_text = json.dumps([{ "job_id": j["job_id"], "job_title": j["job_title"] } for j in jobs], ensure_ascii=False)
    system = "Extract the user's target job (choose one job_id from the provided jobs) and the user's existing skills (must be chosen from the provided skill list). Return JSON only."
    user_msg = f"""
User text:
{user_text.strip()}

Jobs (choose one job_id from these):
{jobs_text}

Allowed skills (choose any subset, exact casing):
{json.dumps(skill_pool, ensure_ascii=False)}

Return JSON object only in this shape:
{{"job_id":"...","skills":["skill1","skill2"]}}
"""
    try:
        comp = oa.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
            max_tokens=300
        )
        raw = comp.choices[0].message.content.strip()
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "job_id" in parsed and "skills" in parsed:
            job_id = parsed["job_id"]
            skills = [s for s in parsed["skills"] if s in skill_pool]
            selected = next((j for j in jobs if j["job_id"] == job_id), None)
            if selected:
                return selected, skills
    except Exception:
        pass

    # 回退：简单关键词匹配
    low = user_text.lower()
    selected = None
    for j in jobs:
        if j["job_title"].lower() in low:
            selected = j
            break
    if not selected:
        selected = jobs[0]

    # 使用已有的 normalize_skills_via_llm 回退方案（如果失败则词匹配）
    skills = normalize_skills_via_llm(user_text, skill_pool)
    return selected, skills

def craft_user_facing_response(selected_job, user_skills, gap_skills, recommended_courses):
    """
    Generate a concise, student-facing response in English using the LLM.
    - Acknowledge target role and current skills
    - List gap skills
    - Recommend 3–5 courses with one-sentence rationale and note any prerequisites
    - Propose a short, feasible study order considering prerequisites
    """
    sys = (
        "You are a helpful academic/career advisor.\n"
        "Write in clear, encouraging, professional English.\n"
        "Keep the response under 250 words.\n"
        "Use bullet points when listing courses.\n"
        "Avoid fabricating facts—only use the provided data."
    )

    payload = {
        "target_job": {
            "job_id": selected_job["job_id"],
            "job_title": selected_job["job_title"],
            "expected_skills": selected_job["expected_skills"]
        },
        "user_skills": user_skills,
        "gap_skills": gap_skills,
        "recommended_courses": recommended_courses  # includes id/name/prereq/covers_gap, etc.
    }

    user_msg = (
        "Using ONLY the structured data below, craft a student-facing summary:\n"
        "1) Briefly confirm the target role and the user's current skills.\n"
        "2) List the missing (gap) skills.\n"
        "3) Recommend 3–5 courses. For each, give ONE sentence on why it helps and note prerequisites if any.\n"
        "4) Provide a short, feasible study order that respects prerequisites.\n"
        "Do not invent course details that are not present in the data.\n"
        f"\n<DATA>\n{json.dumps(payload, ensure_ascii=False)}\n</DATA>"
    )

    comp = oa.chat.completions.create(
        model="gpt-4o-mini",          # e.g., "gpt-5-nano"
        messages=[
            {"role": "system", "content": sys},
            {"role": "user", "content": user_msg}
        ],
        max_tokens=400,
        #max_completion_tokens=400
        #temperature=0.2,
    )
    return comp.choices[0].message.content.strip()



def main():
    # 1) 入库
    upsert_samples()

    # 2) 构建技能候选池（岗位技能 ∪ 课程技能）
    course_skill_pool = sorted(list(set(sum([c["skills"] for c in sample_courses], []))))
    global_skill_pool = sorted(list(set(sum([j["expected_skills"] for j in sample_jobs], []) + course_skill_pool)))

    # 3) 从用户输入先推断目标岗位与已有技能（变更点）
    selected_job, user_skills = infer_target_and_skills(user_paragraph, sample_jobs, global_skill_pool)
    print("[DEBUG] Inferred job:", f"{selected_job['job_id']} - {selected_job['job_title']}")
    #print("[DEBUG] Inferred user skills:", user_skills)
    # ------------------------------------
    job_skills = selected_job["expected_skills"]

    # 4) 计算 gap
    gap = compute_gap(user_skills, job_skills)

    # 5) 用 gap 检索课程
    ranked_courses = search_courses_for_gap(gap, top_k_each=3)

    # 6) 输出
    out = {
        "user_profile": {
            "stated_goal": selected_job["job_title"],
            "inferred_skills": user_skills
        },
        "target_job": {
            "job_id": selected_job["job_id"],
            "job_title": selected_job["job_title"],
            "expected_skills": job_skills
        },
        "gap_skills": gap,
        "recommended_courses": ranked_courses[:5]
    }

    print(json.dumps(out, indent=2, ensure_ascii=False))

    # 7) >>> 新增：生成“人话”建议并打印 <<<
    final_answer = craft_user_facing_response(
        selected_job=selected_job,
        user_skills=user_skills,
        gap_skills=gap,
        recommended_courses=out["recommended_courses"]
    )
    print("\n===== USER-FACING ANSWER =====\n")
    print(final_answer)

if __name__ == "__main__":
    main()
