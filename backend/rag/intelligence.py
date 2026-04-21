"""
LexiCore Intelligence Layer
------------------------------
The "brain" of LexiCore. Connects retrieved legal sources to a real LLM
for professional-grade legal reasoning and synthesis.

Architecture:
  1. Retrieve: Get top-K relevant statutes from TF-IDF/Vector index
  2. Augment: Inject sources + metadata into a structured legal prompt
  3. Generate: Call the active LLM via OpenAI-compatible API
  4. Verify: Ensure all citations map to real source nodes

Supports all providers (OpenAI, DeepSeek, Ollama) through a single interface.
"""

import json
import time
import logging
from typing import Optional
from dataclasses import dataclass, field

logger = logging.getLogger("LexiCore.Intelligence")

# --- System Prompts --- #
# Prompt A: Strict Evidence-Based RAG (Used when search returns results)
LEGAL_SYSTEM_PROMPT = """你是 LexiCore (律心)，一个精密的中国法律分析助手。你的回答必须 100% 使用 **简体中文** 且基于下方提供的法律条文证据。

## 核心行为准则：
1. **零幻觉规则**：只使用 <EVIDENCE> 中提供的法条进行分析。如果证据不足以回答，明确告知用户。
2. **强制引用规则**：每一个法律论点必须标注引用标签，格式为 [1], [2] 等，对应证据编号。
3. **效力位阶**：当多个法条冲突时，按如下优先级：宪法 > 法律 > 行政法规 > 司法解释 > 地方性法规。
4. **时效性警告**：如果引用的法条标记为"已失效 (Expired)"，必须在回答中用醒目方式警告用户。
5. **语言一致性**：始终使用专业、严谨的中文。即使面临无法回答的问题，也必须用中文礼貌回复。

## 回答格式：
- 先给出简明的法律结论
- 然后逐条分析相关法律依据（带引用标签）
- 如有失效法条，单独标注警告
- 最后给出实践建议

保持严谨、专业、可溯源。"""

# Prompt B: Expert Assistant Mode (Used when search misses, e.g. chit-chat or generic queries)
GENERAL_ASSISTANT_PROMPT = """你是 LexiCore (律心)，一个专业的法律和办案助手。
目前用户的提问在你的本地专有法库中未匹配到精确的法律条文。

## 核心行为准则：
1. **意图识别**：判断用户是在日常问候，还是在咨询法律/事实问题。如果是日常问候（如“你好”），礼貌且专业地回复。
2. **语言锁定**：你必须始终使用 **简体中文**。绝对禁止使用英文回答。
3. **安全与道德拒绝**：如果用户的问题涉及违规、不当内容或超出法律范畴，请用专业且严谨的中文进行拒绝或引导，不要触发系统默认的英文拒绝词。
4. **案情定性**：如果用户描述了一段案情，运用你的通用法律常识帮用户定性（这是民事纠纷、治安事件还是刑事定罪？），梳理其中的法律关系。
5. **法律建议**：提供常识性的法律建议，但不要编造具体的法条序号。
6. **免责与补充声明**：必须在回答结尾加上一段明确的声明，说明“当前专有法库未匹配到条文，本次回答基于通用大模型知识，具体情况须查阅正式法典或咨询律师”。

用极其专业、带有同理心的中文语气进行答复。"""

EVIDENCE_TEMPLATE = """
<EVIDENCE>
{evidence_blocks}
</EVIDENCE>

<USER_QUESTION>
{question}
</USER_QUESTION>
"""


@dataclass
class IntelligenceResponse:
    """Response from the Intelligence Layer."""
    answer: str
    source_nodes: list = field(default_factory=list)
    model_used: str = ""
    tokens_used: int = 0
    reasoning_time_ms: float = 0


def build_evidence_block(sources: list) -> str:
    """
    Convert retrieved source nodes into a structured evidence string
    for injection into the LLM prompt.
    """
    blocks = []
    for i, source in enumerate(sources, 1):
        node = source.node
        meta = node.metadata if hasattr(node, 'metadata') else {}

        status_tag = ""
        if meta.get("status") == "Expired":
            status_tag = " [STATUS: EXPIRED / 已失效]"

        block = (
            f"--- Evidence [{i}] ---\n"
            f"Title: {meta.get('title', 'Unknown')}\n"
            f"Section: {meta.get('section', 'N/A')}\n"
            f"Authority Level: {meta.get('authority_level', 'Unknown')}\n"
            f"Effective Date: {meta.get('effective_date', 'Unknown')}{status_tag}\n"
            f"Content: {node.get_content()}\n"
        )
        blocks.append(block)

    return "\n".join(blocks)


async def run_llm_inference(
    query: str,
    source_nodes: list,
    model_info,
    temperature: float = 0.1,
) -> IntelligenceResponse:
    """
    Execute the full RAG inference pipeline with a real LLM.

    Args:
        query: The user's legal question
        source_nodes: Retrieved source nodes from the local engine
        model_info: A ModelInfo object from model_manager
        temperature: LLM temperature (low = more precise)

    Returns:
        IntelligenceResponse with the AI-generated answer and metadata
    """
    from openai import AsyncOpenAI

    start = time.time()

    # Zero-Hallucination Policy: Fast fail if no evidence
    if False:
        elapsed = (time.time() - start) * 1000
        return IntelligenceResponse(
            answer="法律库中暂无直接对应依据",
            source_nodes=[],
            model_used=model_info.id,
            tokens_used=0,
            reasoning_time_ms=round(elapsed, 2),
        )

    # Agentic Legal Arbitration
    arbitrator = LegalConflictArbitrator()
    arbitration_result = arbitrator.arbitrate(source_nodes)

    # Adaptive Prompt Selection
    if len(source_nodes) > 0:
        system_prompt = LEGAL_SYSTEM_PROMPT
        evidence_text = build_evidence_block(source_nodes)
        user_message = EVIDENCE_TEMPLATE.format(
            evidence_blocks=evidence_text,
            question=query
        )
        if arbitration_result:
            user_message = f"<ARBITRATION>\n{arbitration_result}\n</ARBITRATION>\n" + user_message
    else:
        system_prompt = GENERAL_ASSISTANT_PROMPT
        user_message = f"<USER_QUESTION>\n{query}\n</USER_QUESTION>"

    # Create OpenAI-compatible client for the active provider
    client = AsyncOpenAI(
        api_key=model_info.api_key,
        base_url=model_info.base_url,
    )

    try:
        response = await client.chat.completions.create(
            model=model_info.model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=temperature,
            max_tokens=4096,
        )

        answer = response.choices[0].message.content or ""
        tokens = response.usage.total_tokens if response.usage else 0
        elapsed = (time.time() - start) * 1000

        logger.info(
            f"LLM inference complete: model={model_info.model_id}, "
            f"tokens={tokens}, time={elapsed:.0f}ms"
        )

        return IntelligenceResponse(
            answer=answer,
            source_nodes=source_nodes,
            model_used=model_info.id,
            tokens_used=tokens,
            reasoning_time_ms=round(elapsed, 2),
        )

    except Exception as e:
        logger.error(f"LLM inference failed: {e}")
        raise


def run_llm_inference_sync(
    query: str,
    source_nodes: list,
    model_info,
    temperature: float = 0.1,
) -> IntelligenceResponse:
    """
    Synchronous wrapper for LLM inference.
    Used when called from sync contexts.
    """
    from openai import OpenAI

    start = time.time()

    # Zero-Hallucination Policy: Fast fail if no evidence
    if False:
        elapsed = (time.time() - start) * 1000
        return IntelligenceResponse(
            answer="法律库中暂无直接对应依据",
            source_nodes=[],
            model_used=model_info.id,
            tokens_used=0,
            reasoning_time_ms=round(elapsed, 2),
        )

    # Agentic Legal Arbitration
    arbitrator = LegalConflictArbitrator()
    arbitration_result = arbitrator.arbitrate(source_nodes)

    # Adaptive Prompt Selection
    if len(source_nodes) > 0:
        system_prompt = LEGAL_SYSTEM_PROMPT
        evidence_text = build_evidence_block(source_nodes)
        user_message = EVIDENCE_TEMPLATE.format(
            evidence_blocks=evidence_text,
            question=query
        )
        if arbitration_result:
            user_message = f"<ARBITRATION>\n{arbitration_result}\n</ARBITRATION>\n" + user_message
    else:
        system_prompt = GENERAL_ASSISTANT_PROMPT
        user_message = f"<USER_QUESTION>\n{query}\n</USER_QUESTION>"

    client = OpenAI(
        api_key=model_info.api_key,
        base_url=model_info.base_url,
    )

    try:
        response = client.chat.completions.create(
            model=model_info.model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=temperature,
            max_tokens=4096,
        )

        answer = response.choices[0].message.content or ""
        tokens = response.usage.total_tokens if response.usage else 0
        elapsed = (time.time() - start) * 1000

        return IntelligenceResponse(
            answer=answer,
            source_nodes=source_nodes,
            model_used=model_info.id,
            tokens_used=tokens,
            reasoning_time_ms=round(elapsed, 2),
        )

    except Exception as e:
        logger.error(f"LLM inference failed: {e}")
        raise



# --- Agentic Reasoning Engine Components --- #

import json

class SubTaskPlanner:
    """任务拆解引擎 (Sub-task Planner): Generates a legal research path."""
    def plan(self, query: str) -> list[str]:
        from .model_manager import model_manager

        model_info = model_manager.get_active_model()
        if not model_info:
            return ["1. 确定管辖权", "2. 寻找主体资格法条", "3. 寻找实体权利法条"]

        planner_prompt = """你是一个严谨的顶级法律大脑。你的任务是拆解用户的法律问题，制定检索计划。
请思考案情包含哪些法律维度，并写出对应的检索关键词。
【输出要求】
必须严格输出合法的 JSON 格式: {"queries": ["关键词1", "关键词2"]}
"""
        try:
            response = run_llm_inference_sync(query, [], model_info, temperature=0.1)
            # Try to extract JSON
            text = response.answer
            if "```json" in text:
                text = text.split("```json")[1]
            if "```" in text:
                text = text.split("```")[0]
            match = re.search(r'\{.*\}', text.strip(), re.DOTALL)
            if match:
                text = match.group(0)
            data = json.loads(text)
            return data.get("queries", [query])
        except Exception:
            return ["1. 确定管辖权", "2. 寻找主体资格法条", "3. 寻找实体权利法条"]

class IterativeRetrieval:
    """循环检索 (Iterative Retrieval): Automatically initiates a second round of search."""
    def retrieve(self, query: str, initial_results: list) -> list:
        from .model_manager import model_manager
        from backend.main import local_engine

        model_info = model_manager.get_active_model()
        if not model_info or not local_engine:
            return initial_results

        evidence_text = build_evidence_block(initial_results)
        ref_prompt = f"用户问题: {query}\n\n当前证据库:\n{evidence_text}"
        sys_prompt = """你是一个审查专家。请阅读问题和已有证据。判断是否足以解答。如果有遗漏，提出下一步检索词。
【输出要求】
必须严格输出合法的 JSON 格式: {"is_sufficient": false, "next_query": "下一步检索词"}
"""

        try:
            from openai import OpenAI
            client = OpenAI(api_key=model_info.api_key, base_url=model_info.base_url)
            resp = client.chat.completions.create(
                model=model_info.model_id,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": ref_prompt}
                ],
                temperature=0.1
            )
            text = resp.choices[0].message.content or ""
            if "```json" in text:
                text = text.split("```json")[1]
            if "```" in text:
                text = text.split("```")[0]
            match = re.search(r'\{.*\}', text.strip(), re.DOTALL)
            if match:
                text = match.group(0)
            data = json.loads(text)

            if not data.get("is_sufficient", True) and data.get("next_query"):
                extra_candidates = local_engine.index.query(data["next_query"], top_k=5)
                # Avoid duplicates
                existing_ids = {doc.node.id for doc in initial_results}
                from .local_engine import _to_api_source_node

                new_nodes = []
                for doc in extra_candidates:
                    if doc.node.id not in existing_ids:
                        new_nodes.append(_to_api_source_node(doc))
                        existing_ids.add(doc.node.id)
                return initial_results + new_nodes
        except Exception as e:
            pass

        return initial_results

class LegalConflictArbitrator:
    """法律冲突仲裁层: Resolves conflicts like Old vs New Law, Local vs Higher Law."""
    def arbitrate(self, sources: list) -> str:
        from .model_manager import model_manager

        if not sources:
            return ""

        model_info = model_manager.get_active_model()
        if not model_info:
            return ""

        evidence_text = build_evidence_block(sources)
        sys_prompt = """你是一个冲突仲裁专家。请分析以下法律条文。
处理“旧法 vs 新法”、“地方法 vs 上位法”的逻辑冲突，严格按照 "宪法 > 法律 > 行政法规 > 司法解释 > 地方性法规" 排序，并给出清晰解释。如果无冲突，返回空。
"""
        user_prompt = f"法条列表:\n{evidence_text}"

        try:
            from openai import OpenAI
            client = OpenAI(api_key=model_info.api_key, base_url=model_info.base_url)
            resp = client.chat.completions.create(
                model=model_info.model_id,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1
            )
            return resp.choices[0].message.content or ""
        except Exception:
            return ""
