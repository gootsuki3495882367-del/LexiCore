"""
LexiCore API v3.0 — Production-Grade Legal RAG Server
========================================================
Three-tier engine architecture:
  1. LLM Mode: Real AI reasoning (OpenAI / DeepSeek / Ollama)
  2. Local Mode: Offline TF-IDF + Authority-Aware retrieval (fallback)
  3. Hybrid Mode: Local retrieval → LLM synthesis (best of both)

Includes:
  - Auto model discovery (Ollama, OpenAI, DeepSeek)
  - JWT authentication & RBAC
  - Real-time monitoring & audit trail
  - Legal database browsing API
"""

import os
import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger("LexiCore")

# ---------------------------------------------------------------------------
# Engine state
# ---------------------------------------------------------------------------
ENGINE_MODE = "initializing"  # "local" | "hybrid" | "initializing"
local_engine = None


def _init_engine():
    """
    Smart engine initialization.
    Always loads local engine, then discovers available LLM models.
    """
    global local_engine, ENGINE_MODE

    # Initialize data layer (Cloud or Local)
    if os.getenv("PINECONE_API_KEY"):
        from .rag.cloud_engine import CloudLegalEngine
        local_engine = CloudLegalEngine()
        local_engine.load()
        logger.info(f"Cloud engine connected to Pinecone via LexiCore v3.0")
    else:
        from .rag.local_engine import LocalLegalEngine
        local_engine = LocalLegalEngine()
        local_engine.load()
        logger.info(f"Local engine loaded: {len(local_engine.nodes)} statutes")

    # Discover available AI models
    from .rag.model_manager import model_manager
    models = model_manager.discover_all()
    model_count = len(models)

    if model_manager.has_llm():
        ENGINE_MODE = "hybrid"
        active = model_manager.get_active_model()
        logger.info(
            f"HYBRID mode: {model_count} AI model(s) detected. "
            f"Active: {active.id if active else 'None'}"
        )
    else:
        ENGINE_MODE = "local"
        logger.info("LOCAL mode: No AI models detected. Using offline retrieval only.")


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_engine()
    yield
    logger.info("LexiCore shutting down")


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="LexiCore API",
    description="Production-Grade Legal RAG Engine with Multi-Model AI Support",
    version="3.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "OPTIONS"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Register sub-routers
# ---------------------------------------------------------------------------
from .auth.routes import router as auth_router
from .monitoring.dashboard import router as monitoring_router

app.include_router(auth_router)
app.include_router(monitoring_router)

# ---------------------------------------------------------------------------
# Import dependencies
# ---------------------------------------------------------------------------
from .auth.dependencies import get_optional_user
from .monitoring.dashboard import monitor


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------
class ConsultRequest(BaseModel):
    query: str
    model_id: Optional[str] = None  # Override active model for this query


class SourceItem(BaseModel):
    id: str
    title: str
    content: str
    metadata: dict


class ConsultResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    engine_mode: str
    model_used: Optional[str] = None
    latency_ms: float
    tokens_used: int = 0


class ModelSelectRequest(BaseModel):
    model_id: str


# ---------------------------------------------------------------------------
# Core API Endpoints
# ---------------------------------------------------------------------------
@app.post("/v1/legal-consult", response_model=ConsultResponse)
async def legal_consult(
    request: ConsultRequest,
    current_user: Optional[dict] = Depends(get_optional_user)
):
    """
    Execute a legal consultation query.
    
    Pipeline:
      1. Retrieve relevant statutes from the local corpus
      2. If an AI model is available, use it for reasoning + synthesis
      3. Otherwise, fall back to template-based response
    """
    from .rag.model_manager import model_manager
    start = time.time()
    model_used = None
    tokens_used = 0

    try:
        from .rag.intelligence import SubTaskPlanner, IterativeRetrieval

        # --- Phase 1: Deep-Consult Agentic Retrieval ---
        # 1a. Plan Subtasks
        planner = SubTaskPlanner()

        research_path = planner.plan(request.query)
        logger.info(f"Research path generated: {research_path}")

        # 1b. Initial Retrieval
        local_response = local_engine.query(request.query)

        # 1c. Iterative Retrieval
        iterative_retriever = IterativeRetrieval()
        enhanced_nodes = iterative_retriever.retrieve(request.query, local_response.source_nodes)

        # Update response with iteratively retrieved nodes
        local_response.source_nodes = enhanced_nodes

        # --- Phase 2: Determine engine mode for this request ---
        target_model = None
        if request.model_id:
            # User explicitly requested a specific model
            try:
                target_model = model_manager.select_model(request.model_id)
            except ValueError:
                pass
        else:
            target_model = model_manager.get_active_model()

        # --- Phase 3: If LLM available, do real AI inference ---
        if target_model:
            try:
                from .rag.intelligence import run_llm_inference

                ai_response = await run_llm_inference(
                    query=request.query,
                    source_nodes=local_response.source_nodes,
                    model_info=target_model,
                )
                answer = ai_response.answer
                source_nodes = ai_response.source_nodes
                model_used = ai_response.model_used
                tokens_used = ai_response.tokens_used
                current_mode = "hybrid"

            except Exception as e:
                logger.warning(f"LLM inference failed, falling back to local: {e}")
                answer = str(local_response)
                source_nodes = local_response.source_nodes
                current_mode = "local"
        else:
            # Pure local mode
            answer = str(local_response)
            source_nodes = local_response.source_nodes
            current_mode = "local"

        latency = (time.time() - start) * 1000

        # --- Phase 4: Build source citations ---
        sources = []
        source_ids = []
        for i, source_node in enumerate(source_nodes):
            node = source_node.node
            meta = node.metadata if hasattr(node, 'metadata') else {}
            source_id = meta.get("source_id", f"source_{i}")
            source_ids.append(source_id)

            content_text = node.get_content().strip()
            sources.append(SourceItem(
                id=f"[{i + 1}]",
                title=meta.get("title", "Legal Document"),
                content=content_text[:500] + "..." if len(content_text) > 500 else content_text,
                metadata={
                    "chapter": meta.get("chapter", ""),
                    "article": meta.get("section", ""),
                    "robust_id": source_id,
                    "status": meta.get("status", "Active"),
                    "authority_level": meta.get("authority_level", "Unknown"),
                    "effective_date": meta.get("effective_date", "Unknown")
                }
            ))

        # --- Phase 5: Log to monitoring ---
        username = current_user.get("username") if current_user else None
        monitor.log_query(
            query=request.query,
            response_length=len(answer),
            sources_count=len(sources),
            latency_ms=latency,
            engine_mode=current_mode,
            user=username,
            source_ids=source_ids
        )

        return ConsultResponse(
            answer=answer,
            sources=sources,
            engine_mode=current_mode,
            model_used=model_used,
            latency_ms=round(latency, 2),
            tokens_used=tokens_used,
        )

    except HTTPException:
        raise
    except Exception as e:
        monitor.log_error()
        logger.error(f"Query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

# ---------------------------------------------------------------------------
# Deep Consult API (Phase 1 Agent logic)
# ---------------------------------------------------------------------------
@app.post("/v1/deep-consult")
async def deep_consult_endpoint(
    request: ConsultRequest,
    current_user: Optional[dict] = Depends(get_optional_user)
):
    """
    Advanced multi-step reasoning endpoint.
    Uses SSE (Server-Sent Events) to stream intermediate thoughts.
    """
    if "initializing" in ENGINE_MODE or not local_engine:
        raise HTTPException(status_code=503, detail="Engine is still loading. Please try again.")

    from .rag.model_manager import model_manager
    target_model = model_manager.select_model(request.model_id) if request.model_id else model_manager.get_active_model()
    
    if not target_model:
        raise HTTPException(status_code=400, detail="DeepConsult requires an active AI model.")

    from .rag.agent import DeepConsultAgent
    agent = DeepConsultAgent(engine=local_engine, model_info=target_model)
    
    import json
    
    async def event_generator():
        try:
            async for state_dict in agent.execute(request.query):
                # Format exactly as Server-Sent Events (SSE)
                yield f"data: {json.dumps(state_dict, ensure_ascii=False)}\n\n"
        except Exception as e:
            logger.error(f"DeepConsult Agent error: {str(e)}", exc_info=True)
            error_dict = {"status": "error", "message": f"Agent failed: {str(e)}"}
            yield f"data: {json.dumps(error_dict, ensure_ascii=False)}\n\n"
            
    return StreamingResponse(event_generator(), media_type="text/event-stream")

# ---------------------------------------------------------------------------
# Model Management API
# ---------------------------------------------------------------------------
@app.get("/v1/models")
async def list_models():
    """
    List all detected AI models.
    Probes Ollama, checks for API keys, and returns available options.
    """
    from .rag.model_manager import model_manager
    models = model_manager.list_models()
    active = model_manager.get_active_model()
    return {
        "total": len(models),
        "active_model": active.id if active else None,
        "models": models,
    }


@app.post("/v1/models/select")
async def select_model(request: ModelSelectRequest):
    """Select a model by its ID to use for future queries."""
    from .rag.model_manager import model_manager
    try:
        model = model_manager.select_model(request.model_id)
        return {
            "status": "ok",
            "active_model": model.id,
            "name": model.name,
            "provider": model.provider,
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/v1/models/refresh")
async def refresh_models():
    """Re-scan all providers for available models."""
    from .rag.model_manager import model_manager
    global ENGINE_MODE
    models = model_manager.discover_all()
    ENGINE_MODE = "hybrid" if model_manager.has_llm() else "local"
    return {
        "total": len(models),
        "engine_mode": ENGINE_MODE,
        "models": models,
    }


# ---------------------------------------------------------------------------
# Legal Database API
# ---------------------------------------------------------------------------
@app.get("/v1/source/{source_id}")
async def get_source(source_id: str):
    """Retrieve a specific legal source by ID."""
    if local_engine:
        result = local_engine.get_statute_by_id(source_id)
        if result:
            return result

    import json as json_lib
    mock_path = os.path.join(os.path.dirname(__file__), 'mock_statutes.json')
    if os.path.exists(mock_path):
        with open(mock_path, 'r', encoding='utf-8') as f:
            data = json_lib.load(f)
            for item in data:
                if item["id"] == source_id:
                    return item
    raise HTTPException(status_code=404, detail="Statute not found.")


@app.get("/v1/statutes")
async def list_statutes(
    status: Optional[str] = Query(None, description="Filter: Active or Expired"),
    authority: Optional[str] = Query(None, description="Filter by authority level"),
    search: Optional[str] = Query(None, description="Full-text search")
):
    """Browse the legal statute database with filters."""
    if not local_engine:
        raise HTTPException(status_code=500, detail="Legal database not loaded.")

    statutes = local_engine.get_all_statutes(status_filter=status)

    if authority:
        statutes = [s for s in statutes if s["authority_level"] == authority]

    if search:
        search_lower = search.lower()
        statutes = [
            s for s in statutes
            if search_lower in s["content"].lower()
            or search_lower in s.get("content_en", "").lower()
            or search_lower in s["title"].lower()
            or search_lower in s["section"].lower()
        ]

    return {"total": len(statutes), "statutes": statutes}


@app.get("/v1/engine-status")
async def engine_status():
    """Get current engine mode and system status."""
    from .rag.model_manager import model_manager
    active_model = model_manager.get_active_model()
    return {
        "engine_mode": ENGINE_MODE,
        "local_engine_loaded": local_engine is not None and local_engine._loaded,
        "llm_available": model_manager.has_llm(),
        "active_model": active_model.id if active_model else None,
        "active_model_name": active_model.name if active_model else None,
        "total_models": len(model_manager.models),
        "corpus_size": len(local_engine.nodes) if local_engine else 0,
        "version": "3.0.0"
    }

from fastapi import UploadFile, File, BackgroundTasks

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Workspace API (Enterprise Grade)
# ---------------------------------------------------------------------------
import json as json_lib
WORKSPACE_DB_PATH = os.path.join(os.path.dirname(__file__), 'data', 'workspaces.json')

class WorkspaceModel(BaseModel):
    name: str
    data: dict

def _ensure_workspace_db():
    os.makedirs(os.path.dirname(WORKSPACE_DB_PATH), exist_ok=True)
    if not os.path.exists(WORKSPACE_DB_PATH):
        with open(WORKSPACE_DB_PATH, 'w', encoding='utf-8') as f:
            json_lib.dump({}, f)

@app.post("/v1/workspaces")
async def save_workspace(ws: WorkspaceModel, current_user: Optional[dict] = Depends(get_optional_user)):
    _ensure_workspace_db()
    with open(WORKSPACE_DB_PATH, 'r', encoding='utf-8') as f:
        db = json_lib.load(f)

    import uuid
    ws_id = str(uuid.uuid4())
    user_id = current_user['username'] if current_user else 'anonymous'

    if user_id not in db:
        db[user_id] = {}

    db[user_id][ws_id] = {
        "id": ws_id,
        "name": ws.name,
        "data": ws.data,
        "created_at": __import__('datetime').datetime.now().isoformat()
    }

    with open(WORKSPACE_DB_PATH, 'w', encoding='utf-8') as f:
        json_lib.dump(db, f, ensure_ascii=False, indent=2)

    return {"status": "ok", "workspace_id": ws_id}

@app.get("/v1/workspaces")
async def list_workspaces(current_user: Optional[dict] = Depends(get_optional_user)):
    _ensure_workspace_db()
    user_id = current_user['username'] if current_user else 'anonymous'
    with open(WORKSPACE_DB_PATH, 'r', encoding='utf-8') as f:
        db = json_lib.load(f)

    user_ws = db.get(user_id, {})
    return {"workspaces": list(user_ws.values())}


# Document Intelligence API (Phase 2)
# ---------------------------------------------------------------------------

@app.post("/v1/upload-case-file")
async def upload_case_file(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
    current_user: Optional[dict] = Depends(get_optional_user)
):
    """
    Upload a PDF/DOCX/TXT case file for AI-powered analysis.
    Returns a task_id immediately; poll /v1/tasks/{task_id} for progress.
    """
    from .ingestion.file_manager import parse_uploaded_file, SUPPORTED_EXTENSIONS
    from .ingestion.task_manager import task_manager, TaskStatus

    # Validate file extension
    ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {ext}。支持的格式: {SUPPORTED_EXTENSIONS}"
        )

    # Read file bytes into memory
    file_bytes = await file.read()
    if len(file_bytes) > 20 * 1024 * 1024:  # 20MB limit
        raise HTTPException(status_code=400, detail="文件过大，最大支持 20MB。")

    # Create a background task record
    task = task_manager.create_task(
        task_type="file_analysis",
        metadata={"filename": file.filename, "size_bytes": len(file_bytes)}
    )

    # Schedule background analysis
    async def _run_file_analysis(task_id: str, raw_bytes: bytes, filename: str):
        try:
            task_manager.update(task_id, TaskStatus.RUNNING, "正在解析文档...", 10)

            # Step 1: Parse the document
            parsed = parse_uploaded_file(raw_bytes, filename)
            if parsed.error:
                task_manager.update(task_id, error=f"文档解析失败: {parsed.error}")
                return

            task_manager.update(
                task_id, message=f"文档解析完成: {parsed.page_count} 页, {parsed.total_chars} 字。正在进行 AI 分析...", pct=30
            )

            # Step 2: Truncate if too long for LLM context
            doc_text = parsed.text
            MAX_CONTEXT_CHARS = 8000
            if len(doc_text) > MAX_CONTEXT_CHARS:
                doc_text = doc_text[:MAX_CONTEXT_CHARS] + "\n\n[... 文档过长，已截断至前 8000 字 ...]"

            # Step 3: Use LLM to analyze
            from .rag.model_manager import model_manager
            target_model = model_manager.get_active_model()

            if target_model:
                task_manager.update(task_id, message="AI 模型正在分析文档风险点...", pct=50)
                from openai import AsyncOpenAI
                client = AsyncOpenAI(api_key=target_model.api_key, base_url=target_model.base_url)

                # Build analysis prompt
                analysis_prompt = f"""你是 LexiCore (律心) 智能文档分析师。请阅读以下法律文档，并提供专业分析。

## 任务要求:
1. **文档摘要**: 用 2-3 句话概括文档核心内容。
2. **关键法律要素识别**: 列出文档中涉及的关键法律主体、法律关系和核心争议焦点。
3. **风险预警**: 指出文档中可能存在的法律风险或漏洞条款，并分析案情找出利弊点。
4. **建议行动**: 给出 2-3 条建议性后续行动。

## 文档内容:
{doc_text}
"""
                resp = await client.chat.completions.create(
                    model=target_model.model_id,
                    messages=[
                        {"role": "system", "content": "你是一个严谨的法律文档分析专家，善于识别风险和隐患。"},
                        {"role": "user", "content": analysis_prompt}
                    ],
                    temperature=0.2,
                    max_tokens=3000
                )
                ai_analysis = resp.choices[0].message.content or "分析完成但未生成内容。"
                model_name = target_model.name
            else:
                ai_analysis = f"【离线模式】文档已成功解析。\n\n📄 文件: {parsed.filename}\n📑 页数: {parsed.page_count}\n📊 字数: {parsed.total_chars}\n\n由于未检测到 AI 模型，无法进行深度分析。请在左侧选择一个模型后重试。"
                model_name = "offline"

            task_manager.update(
                task_id,
                status=TaskStatus.COMPLETED,
                message="分析完成",
                pct=100,
                result={
                    "filename": parsed.filename,
                    "file_type": parsed.file_type,
                    "page_count": parsed.page_count,
                    "total_chars": parsed.total_chars,
                    "analysis": ai_analysis,
                    "model_used": model_name,
                }
            )
            logger.info(f"File analysis complete: {filename} -> task {task_id}")

        except Exception as e:
            logger.error(f"File analysis failed for task {task_id}: {e}", exc_info=True)
            task_manager.update(task_id, error=f"分析过程出错: {str(e)}")

    # Launch in background
    import asyncio
    asyncio.create_task(_run_file_analysis(task.task_id, file_bytes, file.filename))

    return {
        "task_id": task.task_id,
        "status": "accepted",
        "message": f"文件 '{file.filename}' 已接收，正在后台分析。请轮询 /v1/tasks/{task.task_id} 获取进度。"
    }


@app.get("/v1/tasks/{task_id}")
async def get_task_status(task_id: str):
    """
    Poll the status of a background task (file analysis, batch ingest, etc.).
    """
    from .ingestion.task_manager import task_manager
    task = task_manager.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
    return task.to_dict()


@app.get("/v1/tasks")
async def list_tasks(limit: int = Query(default=20, le=50)):
    """List recent background tasks."""
    from .ingestion.task_manager import task_manager
    return {"tasks": task_manager.list_tasks(limit=limit)}

