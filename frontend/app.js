const API_BASE = 'http://localhost:8000/v1';

// App State
let appState = {
    token: localStorage.getItem('lexicore_token'),
    user: null,
    engineMode: 'unknown',
    currentSources: [],
};

// DOM Elements
const els = {
    // Auth
    authScreen: document.getElementById('authScreen'),
    appScreen: document.getElementById('appScreen'),
    loginForm: document.getElementById('loginForm'),
    loginError: document.getElementById('loginError'),
    
    // Sidebar & Profile
    userNameDisplay: document.getElementById('userNameDisplay'),
    userRoleDisplay: document.getElementById('userRoleDisplay'),
    userInitial: document.getElementById('userInitial'),
    logoutBtn: document.getElementById('logoutBtn'),
    engineModeBadge: document.getElementById('engineModeBadge'),
    
    // Navigation
    navBtns: {
        chat: document.getElementById('navNewConsult'),
        upload: document.getElementById('navUpload'),
        db: document.getElementById('navDatabase'),
        workspace: document.getElementById('navWorkspace'),
        dash: document.getElementById('navDashboard'),
    },
    views: {
        chat: document.getElementById('chatView'),
        upload: document.getElementById('uploadView'),
        db: document.getElementById('databaseView'),
        workspace: document.getElementById('workspaceView'),
        dash: document.getElementById('dashboardView'),
    },
    currentViewTitle: document.getElementById('currentViewTitle'),
    
    // Chat
    chatHistory: document.getElementById('chatHistory'),
    queryInput: document.getElementById('queryInput'),
    sendBtn: document.getElementById('sendBtn'),
    
    // Citation Drawer
    citationDrawer: document.getElementById('citationDrawer'),
    closeDrawer: document.getElementById('closeDrawer'),
    drawerContent: document.getElementById('drawerContent'),
    
    // Database
    dbSearch: document.getElementById('dbSearch'),
    dbStatusFilter: document.getElementById('dbStatusFilter'),
    dbAuthFilter: document.getElementById('dbAuthFilter'),
    saveWorkspaceBtn: document.getElementById('saveWorkspaceBtn'),
    workspaceList: document.getElementById('workspaceList'),
    statutesList: document.getElementById('statutesList'),
    
    // Toast
    toast: document.getElementById('toast'),
    
    // Model Selector
    modelSelector: document.getElementById('modelSelector'),
    modelMeta: document.getElementById('modelMeta'),
    refreshModelsBtn: document.getElementById('refreshModelsBtn'),
    topbarModelBadge: document.getElementById('topbarModelBadge'),
};

// --- Initialization --- //
document.addEventListener('DOMContentLoaded', async () => {
    // Configure Marked
    marked.setOptions({ breaks: true, gfm: true });

    // Check System Status & Models
    await fetchEngineStatus();
    await loadModels();

    // Check Auth
    if (appState.token) {
        const isValid = await verifyToken();
        if (isValid) {
            showApp();
        } else {
            showAuth();
        }
    } else {
        showAuth();
    }

    setupEventListeners();
});

// --- Auth System --- //
async function verifyToken() {
    try {
        const res = await fetch(`${API_BASE}/auth/me`, {
            headers: { 'Authorization': `Bearer ${appState.token}` }
        });
        if (res.ok) {
            appState.user = await res.json();
            updateProfileUI();
            return true;
        }
    } catch(e) { console.error('Auth error:', e); }
    localStorage.removeItem('lexicore_token');
    appState.token = null;
    return false;
}

els.loginForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = document.getElementById('loginBtn');
    btn.textContent = '验证中...';
    btn.disabled = true;
    els.loginError.textContent = '';

    const username = document.getElementById('username').value;
    const password = document.getElementById('password').value;

    try {
        const res = await fetch(`${API_BASE}/auth/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password })
        });
        const data = await res.json();
        
        if (res.ok) {
            appState.token = data.access_token;
            appState.user = data.user;
            localStorage.setItem('lexicore_token', data.access_token);
            updateProfileUI();
            showApp();
            showToast('登录成功，欢迎回到系统。');
        } else {
            els.loginError.textContent = data.detail || '登录失败';
        }
    } catch (e) {
        els.loginError.textContent = '网络错误，无法连接到服器';
    } finally {
        btn.textContent = '安全登录';
        btn.disabled = false;
    }
});

els.logoutBtn.addEventListener('click', () => {
    localStorage.removeItem('lexicore_token');
    appState.token = null;
    appState.user = null;
    showAuth();
});

function showAuth() {
    els.authScreen.classList.remove('hidden');
    els.appScreen.classList.add('hidden');
}
function showApp() {
    els.authScreen.classList.add('hidden');
    els.appScreen.classList.remove('hidden');
    if(appState.user?.role === 'admin') els.navBtns.dash.style.display = 'flex';
}
function updateProfileUI() {
    if(!appState.user) return;
    els.userNameDisplay.textContent = appState.user.display_name;
    els.userRoleDisplay.textContent = appState.user.role === 'admin' ? 'System Admin' : 'Legal User';
    els.userInitial.textContent = appState.user.display_name.charAt(0).toUpperCase();
}

// --- Navigation --- //
function setupEventListeners() {
    // Nav logic
    els.navBtns.chat.onclick = () => switchView('chat');
    els.navBtns.upload.onclick = () => { switchView('upload'); loadTaskHistory(); };
    els.navBtns.db.onclick = () => { switchView('db'); loadStatutes(); };
    els.navBtns.workspace.onclick = () => { switchView('workspace'); loadWorkspaces(); };
    els.navBtns.dash.onclick = () => switchView('dash');
    
    // Chat logic
    els.sendBtn.onclick = () => handleChatSubmit('fast');
    const deepBtn = document.getElementById('deepConsultBtn');
    if (deepBtn) deepBtn.onclick = () => handleChatSubmit('deep');
    els.queryInput.onkeydown = (e) => {
        if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleChatSubmit('fast'); }
    };
    
    // Drawer logic
    els.closeDrawer.onclick = () => els.citationDrawer.classList.add('closed');
    
    // DB Filter logic
    els.dbSearch.addEventListener('input', debounce(loadStatutes, 300));
    els.dbStatusFilter.addEventListener('change', loadStatutes);
    els.dbAuthFilter.addEventListener('change', loadStatutes);
    
    // Model selector logic
    els.modelSelector.addEventListener('change', async (e) => {
        const modelId = e.target.value;
        if (!modelId) return;
        try {
            const res = await fetch(`${API_BASE}/models/select`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model_id: modelId })
            });
            if (res.ok) {
                const data = await res.json();
                showToast(`Model switched to: ${data.name}`);
                updateModelBadge(data.name, data.provider);
                await fetchEngineStatus();
            } else {
                showToast('Model switch failed', true);
            }
        } catch(e) { showToast('Model switch error', true); }
    });
    
    els.refreshModelsBtn.addEventListener('click', async () => {
        els.refreshModelsBtn.style.animation = 'spin 1s linear infinite';
        await loadModels(true);
        els.refreshModelsBtn.style.animation = '';
        showToast('Model scan complete');
    });
}

function switchView(viewName) {
    Object.values(els.navBtns).forEach(btn => btn.classList.remove('active'));
    Object.values(els.views).forEach(v => v.classList.add('hidden'));
    
    els.navBtns[viewName].classList.add('active');
    els.views[viewName].classList.remove('hidden');
    
    if(viewName === 'chat') els.currentViewTitle.textContent = '法律咨询分析';
    if(viewName === 'upload') els.currentViewTitle.textContent = '文档智能分析';
    if(viewName === 'db') els.currentViewTitle.textContent = '法律智库浏览';
    if(viewName === 'workspace') els.currentViewTitle.textContent = '工作空间';
    if(viewName === 'dash') els.currentViewTitle.textContent = '系统观测台';
}

// --- Chat System --- //
async function handleChatSubmit(mode = 'fast') {
    const query = els.queryInput.value.trim();
    if(!query) return;
    
    els.queryInput.value = '';
    appendMessage('user', query);
    const loadingId = appendLoading();
    
    // close drawer if open
    els.citationDrawer.classList.add('closed');

    try {
        const headers = { 'Content-Type': 'application/json' };
        if (appState.token) headers['Authorization'] = `Bearer ${appState.token}`;
        
        if (mode === 'deep') {
            // Server-Sent Events approach for Deep Consult
            const res = await fetch(`${API_BASE}/deep-consult`, {
                method: 'POST',
                headers,
                body: JSON.stringify({ query })
            });
            
            if (!res.ok) {
                const data = await res.json();
                document.getElementById(loadingId).remove();
                appendSystemMessage(`**系统错误**: ${data.detail}`, null, 0);
                return;
            }

            const reader = res.body.getReader();
            const decoder = new TextDecoder("utf-8");
            let buffer = "";
            let loaderTextEl = document.querySelector(`#${loadingId} .msg-bubble p`);

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                
                buffer += decoder.decode(value, { stream: true });
                let lines = buffer.split("\n\n");
                buffer = lines.pop(); // Keep incomplete portion via pop

                for (let line of lines) {
                    if (line.startsWith("data: ")) {
                        const dataStr = line.substring(6);
                        try {
                            const state = JSON.parse(dataStr);
                            if (state.status === "error") {
                                document.getElementById(loadingId).remove();
                                appendSystemMessage(`**代理异常**: ${state.message}`, "error", 0);
                                return;
                            } else if (state.status === "complete") {
                                document.getElementById(loadingId).remove();
                                appState.currentSources = state.data.source_nodes || [];
                                appendSystemMessage(state.data.answer, "DeepConsult", 0);
                            } else {
                                // Update loading text with intermediate state
                                if (loaderTextEl) {
                                    loaderTextEl.innerHTML = `<i>${state.message}</i>`;
                                }
                            }
                        } catch(err) {
                            console.error("SSE Parse Error", err);
                        }
                    }
                }
            }
        } else {
            // Standard fast approach
            const res = await fetch(`${API_BASE}/legal-consult`, {
                method: 'POST',
                headers,
                body: JSON.stringify({ query })
            });
            
            const data = await res.json();
            document.getElementById(loadingId).remove();
            
            if (res.ok) {
                appState.currentSources = data.sources || [];
                appendSystemMessage(data.answer, data.engine_mode, data.latency_ms);
            } else {
                appendSystemMessage(`**系统错误**: ${data.detail}`, null, 0);
            }
        }
    } catch(e) {
        document.getElementById(loadingId).remove();
        appendSystemMessage(`**连接失败**: 无法连接到本地 RAG 引擎。`, null, 0);
    }
}

function appendMessage(role, text) {
    const div = document.createElement('div');
    div.className = `message ${role} fade-in-up`;
    div.innerHTML = `
        <div class="msg-avatar ${role === 'user' ? 'user' : 'LexiCore'}"></div>
        <div class="msg-bubble glass-panel"><p>${escapeHtml(text).replace(/\n/g, '<br>')}</p></div>
    `;
    els.chatHistory.appendChild(div);
    els.chatHistory.scrollTop = els.chatHistory.scrollHeight;
}

function appendLoading() {
    const id = 'loader-' + Date.now();
    const div = document.createElement('div');
    div.className = `message system`;
    div.id = id;
    div.innerHTML = `
        <div class="msg-avatar LexiCore"></div>
        <div class="msg-bubble glass-panel">
            <div class="typing-indicator">
                <span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>
            </div>
            <p style="font-size:12px; color:var(--text-muted); margin-top:8px;">引擎并行检索比对中...</p>
        </div>
    `;
    els.chatHistory.appendChild(div);
    els.chatHistory.scrollTop = els.chatHistory.scrollHeight;
    return id;
}

function appendSystemMessage(markdown, engine, latency) {
    let html = marked.parse(markdown);
    // Replace citations like [1]
    const citationRegex = /\[(\d+)\]/g;
    html = html.replace(citationRegex, '<span class="citation-marker" onclick="openCitation($1)">[$1]</span>');

    const meta = engine ? `<div class="meta-info-footer">
        <span>检索耗时: ${latency} ms</span>
        <span class="engine-badge">${engine.toUpperCase()} ENGINE</span>
    </div>` : '';

    const div = document.createElement('div');
    div.className = `message system fade-in-up`;
    div.innerHTML = `
        <div class="msg-avatar LexiCore"></div>
        <div class="msg-bubble glass-panel">
            ${html}
            ${meta}
        </div>
    `;
    els.chatHistory.appendChild(div);
    els.chatHistory.scrollTop = els.chatHistory.scrollHeight;
}

// --- Citation Drawer --- //
window.openCitation = function(index) {
    const idx = parseInt(index) - 1;
    const source = appState.currentSources[idx];
    
    if(!source) {
        els.drawerContent.innerHTML = `<div class="empty-state">未能找到来源数据 [${index}]</div>`;
        els.citationDrawer.classList.remove('closed');
        return;
    }

    const meta = source.metadata || {};
    const isExpired = meta.status === 'Expired';
    
    els.drawerContent.innerHTML = `
        <div class="ref-card ${isExpired ? 'expired' : ''}">
            <div class="meta">
                <span>来源 ID: ${meta.robust_id}</span>
                <span>效力等级: ${meta.authority_level}</span>
                <span>生效时间: ${meta.effective_date}</span>
                ${isExpired ? '<span style="color:var(--status-expired);font-weight:bold;">Status: 已失效</span>' : '<span style="color:var(--status-active);">Status: 现行有效</span>'}
            </div>
            <h4>${source.title} - ${meta.article || ''}</h4>
            <div class="text">${source.content}</div>
        </div>
    `;
    els.citationDrawer.classList.remove('closed');

    // Highlight in document resultBody if visible
    const resultBody = document.getElementById('resultBody');
    if (resultBody && !els.views.upload.classList.contains('hidden')) {
        // Clear previous highlights
        resultBody.innerHTML = resultBody.innerHTML.replace(/<mark class="highlighted-source">(.*?)<\/mark>/g, '$1');

        // Need to escape regex, then wrap
        if (source.content.length > 5) {
            // Find a reasonably unique snippet to highlight to avoid breaking HTML
            const snippet = source.content.substring(0, 50).replace(/[.*+?^${}()|[\]\]/g, '\$&');
            const regex = new RegExp(snippet + ".*?(?=<|<br|
|$)", "g");

            // For a simpler approach, just replace exact content if possible or an approximate match
            const contentRegex = new RegExp(source.content.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'g');
            if (resultBody.innerHTML.match(contentRegex)) {
                 resultBody.innerHTML = resultBody.innerHTML.replace(contentRegex, '<mark class="highlighted-source" style="background-color: rgba(197, 168, 128, 0.4); border-radius: 2px;">$&</mark>');
            } else {
                 // Try loose matching of the first 20 characters
                 const looseSnippet = source.content.substring(0, 20).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                 const looseRegex = new RegExp("(" + looseSnippet + "[^<]*)", "g");
                 resultBody.innerHTML = resultBody.innerHTML.replace(looseRegex, '<mark class="highlighted-source" style="background-color: rgba(197, 168, 128, 0.4); border-radius: 2px;">$1</mark>');
            }

            // Scroll to highlight
            const mark = resultBody.querySelector('mark');
            if (mark) {
                mark.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
        }
    }
};

// --- Database Browser --- //
async function loadStatutes() {
    const search = els.dbSearch.value.trim();
    const status = els.dbStatusFilter.value;
    const auth = els.dbAuthFilter.value;
    
    let url = `${API_BASE}/statutes?`;
    if(status) url += `status=${status}&`;
    if(auth) url += `authority=${auth}&`;
    if(search) url += `search=${encodeURIComponent(search)}`;
    
    try {
        const res = await fetch(url);
        const data = await res.json();
        renderStatutes(data.statutes);
    } catch(e) {
        showToast('加载数据库失败', true);
    }
}

function renderStatutes(statutes) {
    if(!statutes || statutes.length === 0) {
        els.statutesList.innerHTML = `<div class="empty-state" style="margin-top:40px;">没有找到符合条件的法律条文。</div>`;
        return;
    }
    
    els.statutesList.innerHTML = statutes.map(s => {
        const isExp = s.status === 'Expired';
        return `
        <div class="statute-card fade-in-up ${isExp ? 'expired' : ''}">
            <div class="sc-meta">
                <span class="sc-tag level-${s.authority_level}">${s.authority_level}</span>
                <span class="sc-tag">${s.section}</span>
                <span class="sc-tag ${isExp ? '' : 'status'}">${isExp ? '已失效' : '现行有效'}</span>
            </div>
            <h3 class="sc-title">${s.title}</h3>
            <p class="sc-content">${s.content}</p>
        </div>
        `;
    }).join('');
}

// --- Utils --- //
async function fetchEngineStatus() {
    try {
        const res = await fetch(`${API_BASE}/engine-status`);
        const data = await res.json();
        appState.engineMode = data.engine_mode;
        
        if (data.engine_mode === 'hybrid') {
            els.engineModeBadge.textContent = 'HYBRID ENGINE';
            els.engineModeBadge.className = 'badge llm';
            updateModelBadge(data.active_model_name || 'AI Model', '');
        } else {
            els.engineModeBadge.textContent = 'OFFLINE ENGINE';
            els.engineModeBadge.className = 'badge local';
            updateModelBadge(null, '');
        }
    } catch(e) {
        els.engineModeBadge.textContent = 'API OFFLINE';
    }
}

// --- Model Management --- //
async function loadModels(refresh = false) {
    try {
        const url = refresh ? `${API_BASE}/models/refresh` : `${API_BASE}/models`;
        const options = refresh ? { method: 'POST' } : {};
        const res = await fetch(url, options);
        const data = await res.json();
        
        els.modelSelector.innerHTML = '';
        
        if (data.models.length === 0) {
            els.modelSelector.innerHTML = '<option value="">No AI Models Detected</option>';
            els.modelMeta.innerHTML = '<span style="color:var(--text-muted)">Set OPENAI_API_KEY or run Ollama to enable AI</span>';
            return;
        }
        
        // Group by provider
        const providers = {};
        data.models.forEach(m => {
            if (!providers[m.provider]) providers[m.provider] = [];
            providers[m.provider].push(m);
        });
        
        Object.entries(providers).forEach(([provider, models]) => {
            const group = document.createElement('optgroup');
            group.label = provider.toUpperCase();
            models.forEach(m => {
                const opt = document.createElement('option');
                opt.value = m.id;
                opt.textContent = `${m.name}${m.is_local ? ' (Local)' : ''}`;
                if (m.is_active) opt.selected = true;
                group.appendChild(opt);
            });
            els.modelSelector.appendChild(group);
        });
        
        // Show active model meta
        const activeModel = data.models.find(m => m.is_active);
        if (activeModel) {
            els.modelMeta.innerHTML = `
                <span class="provider-tag ${activeModel.provider}">${activeModel.provider.toUpperCase()}</span>
                ${activeModel.is_local ? 'Local' : 'Cloud'} | ${Math.round(activeModel.context_window / 1024)}K context
            `;
            updateModelBadge(activeModel.name, activeModel.provider);
        }
        
    } catch(e) {
        els.modelSelector.innerHTML = '<option value="">Unable to load models</option>';
    }
}

function updateModelBadge(modelName, provider) {
    if (!els.topbarModelBadge) return;
    if (!modelName) {
        els.topbarModelBadge.textContent = 'Local Only';
        els.topbarModelBadge.className = 'model-badge local-mode';
    } else {
        els.topbarModelBadge.textContent = modelName;
        els.topbarModelBadge.className = 'model-badge hybrid';
    }
}

// Add spin animation for refresh button
const spinStyle = document.createElement('style');
spinStyle.textContent = '@keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }';
document.head.appendChild(spinStyle);

function showToast(msg, isError = false) {
    els.toast.textContent = msg;
    els.toast.className = `toast ${isError ? 'error' : ''}`;
    setTimeout(() => els.toast.classList.add('hidden'), 3000);
}

function escapeHtml(unsafe) {
    return unsafe
         .replace(/&/g, "&amp;")
         .replace(/</g, "&lt;")
         .replace(/>/g, "&gt;")
         .replace(/"/g, "&quot;")
         .replace(/'/g, "&#039;");
}

function debounce(func, timeout = 300){
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => { func.apply(this, args); }, timeout);
  };
}

// ================================================================
// Document Intelligence — Upload, Poll, Render
// ================================================================
(function initDocumentIntelligence() {
    const uploadZone = document.getElementById('uploadZone');
    const fileInput = document.getElementById('fileInput');
    const progressCard = document.getElementById('uploadProgress');
    const resultCard = document.getElementById('uploadResult');
    const uploadAgainBtn = document.getElementById('uploadAgainBtn');

    if (!uploadZone || !fileInput) return; // Guard

    // --- Drag and Drop ---
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(evt => {
        uploadZone.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); });
    });
    uploadZone.addEventListener('dragenter', () => uploadZone.classList.add('drag-over'));
    uploadZone.addEventListener('dragover', () => uploadZone.classList.add('drag-over'));
    uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
    uploadZone.addEventListener('drop', (e) => {
        uploadZone.classList.remove('drag-over');
        const files = e.dataTransfer.files;
        if (files.length > 0) handleFileUpload(files[0]);
    });

    // --- File Input ---
    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) handleFileUpload(fileInput.files[0]);
        fileInput.value = ''; // Reset so same file can be re-selected
    });

    // --- Upload Again ---
    if (uploadAgainBtn) {
        uploadAgainBtn.addEventListener('click', resetUploadView);
    }

    function resetUploadView() {
        uploadZone.classList.remove('hidden');
        progressCard.classList.add('hidden');
        resultCard.classList.add('hidden');
    }

    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / 1048576).toFixed(1) + ' MB';
    }

    async function handleFileUpload(file) {
        const SUPPORTED = ['.pdf', '.docx', '.doc', '.txt'];
        const ext = '.' + file.name.split('.').pop().toLowerCase();
        if (!SUPPORTED.includes(ext)) {
            showToast(`\u4E0D\u652F\u6301\u7684\u6587\u4EF6\u683C\u5F0F: ${ext}`, true);
            return;
        }
        if (file.size > 20 * 1024 * 1024) {
            showToast('\u6587\u4EF6\u8FC7\u5927\uFF0C\u6700\u5927\u652F\u6301 20MB', true);
            return;
        }

        // Show progress, hide upload zone
        uploadZone.classList.add('hidden');
        resultCard.classList.add('hidden');
        progressCard.classList.remove('hidden');

        document.getElementById('progressFilename').textContent = file.name;
        document.getElementById('progressFilesize').textContent = formatFileSize(file.size);
        updateProgress(0, '\u6B63\u5728\u4E0A\u4F20\u6587\u4EF6...');

        // Upload
        const formData = new FormData();
        formData.append('file', file);

        try {
            const headers = {};
            if (appState.token) headers['Authorization'] = `Bearer ${appState.token}`;

            const res = await fetch(`${API_BASE}/upload-case-file`, {
                method: 'POST',
                headers,
                body: formData,
            });

            if (!res.ok) {
                const err = await res.json();
                showToast(err.detail || '\u4E0A\u4F20\u5931\u8D25', true);
                resetUploadView();
                return;
            }

            const data = await res.json();
            updateProgress(5, '\u6587\u4EF6\u5DF2\u63A5\u6536\uFF0C\u540E\u53F0\u5206\u6790\u4E2D...');

            // Poll for task completion
            pollTask(data.task_id);

        } catch (e) {
            showToast('\u7F51\u7EDC\u9519\u8BEF\uFF0C\u65E0\u6CD5\u8FDE\u63A5\u5230\u670D\u52A1\u5668', true);
            resetUploadView();
        }
    }

    function updateProgress(pct, message) {
        document.getElementById('progressPct').textContent = pct + '%';
        document.getElementById('progressBarFill').style.width = pct + '%';
        document.getElementById('progressMessage').textContent = message;
    }

    async function pollTask(taskId) {
        const POLL_INTERVAL = 1500;
        const MAX_POLLS = 120; // 3 minutes max
        let polls = 0;

        const poll = async () => {
            polls++;
            if (polls > MAX_POLLS) {
                showToast('\u5206\u6790\u8D85\u65F6\uFF0C\u8BF7\u7A0D\u540E\u91CD\u8BD5', true);
                resetUploadView();
                return;
            }

            try {
                const res = await fetch(`${API_BASE}/tasks/${taskId}`);
                const task = await res.json();

                updateProgress(task.progress_pct || 0, task.progress_message || '\u5206\u6790\u4E2D...');

                if (task.status === 'completed') {
                    updateProgress(100, '\u5206\u6790\u5B8C\u6210\uFF01');
                    setTimeout(() => renderResult(task), 600);
                    loadTaskHistory();
                    return;
                }
                if (task.status === 'failed') {
                    showToast(task.error || '\u5206\u6790\u5931\u8D25', true);
                    resetUploadView();
                    loadTaskHistory();
                    return;
                }

                // Continue polling
                setTimeout(poll, POLL_INTERVAL);
            } catch (e) {
                setTimeout(poll, POLL_INTERVAL * 2); // Retry with backoff
            }
        };

        poll();
    }

    function renderResult(task) {
        progressCard.classList.add('hidden');
        resultCard.classList.remove('hidden');

        const result = task.result || {};
        const metaEl = document.getElementById('resultMeta');
        const bodyEl = document.getElementById('resultBody');

        // Render meta stats
        const fileTypeIcon = {
            'pdf': '\uD83D\uDCC4',
            'docx': '\uD83D\uDCD8',
            'txt': '\uD83D\uDDD2\uFE0F'
        };

        metaEl.innerHTML = `
            <div class="result-meta-item">
                <span class="meta-value">${fileTypeIcon[result.file_type] || '\uD83D\uDCC4'} ${(result.file_type || '?').toUpperCase()}</span>
                <span class="meta-label">\u6587\u4EF6\u7C7B\u578B</span>
            </div>
            <div class="result-meta-item">
                <span class="meta-value">${result.page_count || 0}</span>
                <span class="meta-label">\u9875\u6570</span>
            </div>
            <div class="result-meta-item">
                <span class="meta-value">${(result.total_chars || 0).toLocaleString()}</span>
                <span class="meta-label">\u603B\u5B57\u6570</span>
            </div>
            <div class="result-meta-item">
                <span class="meta-value">${result.model_used || 'N/A'}</span>
                <span class="meta-label">AI \u6A21\u578B</span>
            </div>
            <div class="result-meta-item">
                <span class="meta-value">${task.elapsed_seconds || '?'}s</span>
                <span class="meta-label">\u8017\u65F6</span>
            </div>
        `;

        // Render analysis body (markdown)
        bodyEl.innerHTML = marked.parse(result.analysis || '\u65E0\u5206\u6790\u7ED3\u679C');
    }
})();

// --- Task History ---
async function loadTaskHistory() {
    const list = document.getElementById('taskHistoryList');
    if (!list) return;
    try {
        const res = await fetch(`${API_BASE}/tasks?limit=10`);
        const data = await res.json();
        const tasks = data.tasks || [];

        if (tasks.length === 0) {
            list.innerHTML = '<div class="empty-state" style="margin-top:20px;font-size:13px;">\u8FD8\u6CA1\u6709\u5206\u6790\u8BB0\u5F55</div>';
            return;
        }

        list.innerHTML = tasks.map(t => {
            const filename = (t.metadata && t.metadata.filename) || t.task_type;
            const elapsed = t.elapsed_seconds ? `${t.elapsed_seconds}s` : '-';
            return `
                <div class="task-item fade-in-up">
                    <div class="task-status-dot ${t.status}"></div>
                    <div class="task-item-info">
                        <div class="task-item-name">${escapeHtml(filename)}</div>
                        <div class="task-item-detail">${t.progress_message || t.status}</div>
                    </div>
                    <div class="task-item-time">${elapsed}</div>
                </div>
            `;
        }).join('');
    } catch (e) {
        list.innerHTML = '<div class="empty-state" style="margin-top:20px;font-size:13px;">\u52A0\u8F7D\u5931\u8D25</div>';
    }
}

// --- Workspace System --- //
if (els.saveWorkspaceBtn) {
    els.saveWorkspaceBtn.onclick = async () => {
        if (!appState.currentSources || appState.currentSources.length === 0) {
            showToast('当前没有检索到任何法条可以保存', true);
            return;
        }

        try {
            const res = await fetch(`${API_BASE}/auth/workspace`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${appState.token}`
                },
                body: JSON.stringify({
                    timestamp: new Date().toISOString(),
                    sources: appState.currentSources
                })
            });

            if (res.ok) {
                showToast('已成功保存到工作空间');
                loadWorkspaces();
            } else {
                showToast('保存工作空间失败', true);
            }
        } catch(e) { showToast('保存请求出错', true); }
    };
}

async function loadWorkspaces() {
    if (!els.workspaceList) return;

    try {
        const res = await fetch(`${API_BASE}/auth/workspaces`, {
            headers: { 'Authorization': `Bearer ${appState.token}` }
        });

        const data = await res.json();
        const workspaces = data.workspaces || [];

        if (workspaces.length === 0) {
            els.workspaceList.innerHTML = '<div class="empty-state">暂无保存的工作空间记录。</div>';
            return;
        }

        els.workspaceList.innerHTML = workspaces.reverse().map((ws, index) => {
            const date = new Date(ws.timestamp).toLocaleString();
            const sourceCount = ws.sources ? ws.sources.length : 0;
            return `
            <div class="statute-card fade-in-up">
                <div class="sc-meta">
                    <span class="sc-tag status">已保存</span>
                    <span class="sc-tag">${date}</span>
                </div>
                <h3 class="sc-title">研究轨迹 #${workspaces.length - index}</h3>
                <p class="sc-content">包含 ${sourceCount} 个相关法条证据</p>
                <div style="margin-top: 10px;">
                    ${(ws.sources || []).map(s => `<span class="sc-tag" style="margin-right:4px;">${s.title}</span>`).join('')}
                </div>
            </div>
            `;
        }).join('');
    } catch(e) {
        els.workspaceList.innerHTML = '<div class="empty-state">加载工作空间失败。</div>';
    }
}
