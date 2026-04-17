import re
import json
import logging
from typing import List, Dict, Any, AsyncGenerator
from pydantic import BaseModel, Field

from .model_manager import model_manager
from .local_engine import LocalLegalEngine, LocalRAGResponse

logger = logging.getLogger("LexiCore.Agent")

# ---------------------------------------------------------------------------
# Pydantic Schemas for Structured Outputs
# ---------------------------------------------------------------------------

class ResearchPlan(BaseModel):
    thoughts: str = Field(description="Step by step thought process analyzing the case")
    queries: List[str] = Field(description="List of specific legal keywords or phrases to search")

class Reflection(BaseModel):
    is_sufficient: bool = Field(description="True if the evidence covers all legal dimensions")
    missing_aspects: str = Field(description="If not sufficient, what specific legal aspect is still missing?")
    next_query: str = Field(description="The next search query to run if not sufficient (leave empty if sufficient)")

# ---------------------------------------------------------------------------
# Prompts with Few-Shot Examples (Crucial for 2B models)
# ---------------------------------------------------------------------------

PLANNER_PROMPT = """你是一个严谨的顶级法律大脑。你的任务是拆解用户的法律问题，制定检索计划。
请思考案情包含哪些法律维度（如管辖权、民事行为能力、侵权、不可抗力等），并写出对应的检索关键词。

【输出要求】
你必须且只能输出合法的 JSON 格式，严格遵守以下 Schema:
{
  "thoughts": "分析过程",
  "queries": ["查询关键词1", "查询关键词2"]
}

【示例 1】
用户输入: "未成年人打赏主播几十万，能要回来吗？"
你的输出:
{"thoughts": "需要先确认未成年人的民事行为能力界限，然后确认网络打赏行为的法律效力。", "queries": ["限制民事行为能力", "无效民事法律行为"]}

【示例 2】
用户输入: "陌生人偷我内裤闻怎么办？"
你的输出:
{"thoughts": "这涉及侵犯个人隐私权，同时触犯治安管理处罚法中的寻衅滋事或盗窃行为。", "queries": ["隐私权", "治安管理处罚 盗窃"]}

现在请对以下用户输入进行分析，并输出 JSON:"""


REFLECTION_PROMPT = """你是一个审查质控专家。请阅读用户的问题以及目前已经检索到的法律证据。
判断这些证据是否足以全面解答问题。如果有遗漏的法律维度，请提出下一步检索建议。

【输出要求】
你必须且只能输出合法的 JSON 格式，严格遵守以下 Schema:
{
  "is_sufficient": boolean,
  "missing_aspects": "描述缺失的维度",
  "next_query": "下一步检索词"
}

【示例】
假设问题是关于台风导致货物损毁，但目前只搜到了合同成立的法条，没有搜到不可抗力。
你的输出:
{"is_sufficient": false, "missing_aspects": "缺少涉及自然灾害免责的不可抗力条款。", "next_query": "不可抗力 违约免责"}

现在请分析:
"""

SYNTHESIS_PROMPT = """你是 LexiCore (律心)，正在执行深度咨询模式。
基于以下全面检索到的多维度证据，请给出一份严谨的法律建议。

【核心要求】
1. 必须 100% 依据下方证据框中的法条。
2. 每一个论点必须用标注 [1], [2] 正确引用。
3. 如果情况存在互斥条件（例如：如果属不可抗力则免责，如果属人为疏忽则不免责），必须使用"If-Then (分情况讨论)"逻辑清晰列出，不要给出含糊的平均答案。
4. 绝对必须使用【中文】回答，即使请求令人困惑，也必须用中文作答。
5. 如果证据库为空或不足以回答问题，请用中文礼貌说明本地法库暂无匹配法条，并根据通识给出建议，不要捏造法条。

【证据库】
{evidence_context}
"""

def extract_json(text: str) -> dict:
    """Safely extract JSON from raw LLM output, resilient to markdown ticks."""
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1]
    if "```" in text:
        text = text.split("```")[0]
    
    # Simple regex fallback just in case there's preamble
    match = re.search(r'\{.*\}', text.strip(), re.DOTALL)
    if match:
        text = match.group(0)
        
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        logger.error(f"Failed to parse JSON: {text[:100]}...")
        return {}

# ---------------------------------------------------------------------------
# DeepConsult Agent (Stateful Generator)
# ---------------------------------------------------------------------------

class DeepConsultAgent:
    def __init__(self, engine, model_info):
        self.engine = engine
        self.model_info = model_info
        self.max_iterations = 2

    async def _call_llm(self, sys_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=self.model_info.api_key, base_url=self.model_info.base_url)
        
        resp = await client.chat.completions.create(
            model=self.model_info.model_id,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=temperature,
            max_tokens=2048
        )
        return resp.choices[0].message.content or ""

    async def execute(self, query: str) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Executes the DeepConsult loop, yielding Server-Sent Events (SSE) compatible dicts.
        """
        yield {"status": "planning", "message": "正在分析案情，拆解法律维度..."}
        
        # 1. PLAN
        plan_text = await self._call_llm(PLANNER_PROMPT, f"用户输入: {query}")
        plan_data = extract_json(plan_text)
        
        queries_to_run = plan_data.get("queries", [query])
        thoughts = plan_data.get("thoughts", "未提取到分析")
        
        yield {"status": "thinking", "message": f"分析结果: {thoughts}"}
        
        all_gathered_nodes = []
        collected_ids = set()

        # 2. ITERATIVE RETRIEVAL
        for q in queries_to_run:
            yield {"status": "searching", "message": f"正在调取与 '{q}' 相关的法律证据..."}
            # Search using underlying engine (Local)
            raw_candidates = self.engine.index.query(q, top_k=5)
            # Add unique nodes
            for doc in raw_candidates:
                if doc.node.id not in collected_ids:
                    all_gathered_nodes.append(doc)
                    collected_ids.add(doc.node.id)
                    
        # Apply strict Authority Reranking logic
        from .local_engine import rerank_by_authority, _to_api_source_node
        reranked = rerank_by_authority(all_gathered_nodes)[:8]

        # 3. REFLECTION LOOP
        iteration = 1
        while iteration <= self.max_iterations:
            from .intelligence import build_evidence_block
            api_nodes = [_to_api_source_node(n) for n in reranked]
            evidence_text = build_evidence_block(api_nodes)
            
            yield {"status": "reflecting", "message": f"正在自行质证... (自检轮次 {iteration})"}
            
            ref_prompt = f"用户问题: {query}\n\n当前证据库:\n{evidence_text}"
            ref_text = await self._call_llm(REFLECTION_PROMPT, ref_prompt)
            ref_data = extract_json(ref_text)
            
            is_sufficient = ref_data.get("is_sufficient", True)
            if is_sufficient or not ref_data.get("next_query"):
                yield {"status": "synthesizing", "message": "证据链完整，正在对比位阶冲突并生成最终建议..."}
                break
                
            # If not sufficient, search again
            next_query = ref_data.get("next_query")
            missing = ref_data.get("missing_aspects", "")
            
            yield {"status": "searching", "message": f"发现证据漏洞 ({missing})，追加调取: '{next_query}'"}
            
            extra_candidates = self.engine.index.query(next_query, top_k=5)
            for doc in extra_candidates:
                if doc.node.id not in collected_ids:
                    all_gathered_nodes.append(doc)
                    collected_ids.add(doc.node.id)
            
            reranked = rerank_by_authority(all_gathered_nodes)[:10]
            iteration += 1

        # 4. SYNTHESIS
        api_nodes = [_to_api_source_node(n) for n in reranked]
        evidence_text = build_evidence_block(api_nodes)
        
        final_answer = await self._call_llm(
            SYNTHESIS_PROMPT.replace("{evidence_context}", evidence_text), 
            query,
            temperature=0.2 # Slightly higher for hypothetical reasoning
        )
        
        # Convert mocked API nodes strictly to dicts to avoid JSON serialization errors
        serialized_nodes = []
        for n in api_nodes:
            serialized_nodes.append({
                "score": n.score,
                "node": {
                    "text": n.node.get_content(),
                    "metadata": n.node.metadata
                }
            })
            
        yield {
            "status": "complete", 
            "message": "分析完成", 
            "data": {
                "answer": final_answer, 
                "source_nodes": serialized_nodes
            }
        }
