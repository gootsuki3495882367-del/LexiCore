document.addEventListener('DOMContentLoaded', () => {
    const sendBtn = document.getElementById('sendBtn');
    const queryInput = document.getElementById('queryInput');
    const chatHistory = document.getElementById('chatHistory');
    const citationDrawer = document.getElementById('citationDrawer');
    const closeDrawerBtn = document.getElementById('closeDrawer');
    const drawerContent = document.getElementById('drawerContent');

    // Global store for current request references
    let currentReferences = [];

    // Markdown configuration
    marked.setOptions({
        breaks: true,
        gfm: true
    });

    sendBtn.addEventListener('click', handleSend);
    queryInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    });

    closeDrawerBtn.addEventListener('click', () => {
        citationDrawer.classList.remove('open');
    });

    async function handleSend() {
        const query = queryInput.value.trim();
        if (!query) return;

        appendMessage('user', query);
        queryInput.value = '';

        const loaderId = appendLoader();

        try {
            const response = await fetch('http://localhost:8000/v1/legal-consult', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query })
            });

            const data = await response.json();
            document.getElementById(loaderId).remove();
            
            if (response.ok) {
                currentReferences = data.sources || data.references || [];
                appendSystemMessage(data.answer);
            } else {
                appendSystemMessage(`**Error:** ${data.detail || 'Failed to process request.'}`);
            }

        } catch (error) {
            document.getElementById(loaderId).remove();
            appendSystemMessage(`**Connection Error:** Could not connect to the LexiCore API. Make sure the backend is running.`);
        }
    }

    function appendMessage(role, text) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${role}`;
        
        let avatarSvg = role === 'user' 
            ? `<svg viewBox="0 0 24 24" fill="#fff"><path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/></svg>`
            : `<svg viewBox="0 0 24 24" fill="#e0e0e0"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-6h2v6zm0-8h-2V7h2v2z"/></svg>`;

        msgDiv.innerHTML = `
            <div class="avatar">${avatarSvg}</div>
            <div class="bubble">${marked.parse(text)}</div>
        `;
        
        chatHistory.appendChild(msgDiv);
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    function appendLoader() {
        const id = 'loader-' + Date.now();
        const msgDiv = document.createElement('div');
        msgDiv.className = `message system`;
        msgDiv.id = id;
        
        msgDiv.innerHTML = `
            <div class="avatar"><svg viewBox="0 0 24 24" fill="#e0e0e0"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-6h2v6zm0-8h-2V7h2v2z"/></svg></div>
            <div class="bubble" style="display:flex; gap: 8px; align-items:center;">
                <div style="width:8px;height:8px;background:var(--primary-accent);border-radius:50%;animation:pulse 1s infinite alternate;"></div>
                <div style="width:8px;height:8px;background:var(--primary-accent);border-radius:50%;animation:pulse 1s infinite alternate 0.2s;"></div>
                <div style="width:8px;height:8px;background:var(--primary-accent);border-radius:50%;animation:pulse 1s infinite alternate 0.4s;"></div>
                <style>@keyframes pulse { from { opacity: 0.3 } to { opacity: 1 } }</style>
            </div>
        `;
        
        chatHistory.appendChild(msgDiv);
        chatHistory.scrollTop = chatHistory.scrollHeight;
        return id;
    }

    function appendSystemMessage(markdownText) {
        // Regex to find things like [1] or [2] and turn them into clickable markers
        // This is a naive implementation; a true one would parse it better.
        const citationRegex = /\[(\d+)\]/g;
        let html = marked.parse(markdownText);
        html = html.replace(citationRegex, '<span class="citation-marker" data-ref="$1">[$1]</span>');

        const msgDiv = document.createElement('div');
        msgDiv.className = `message system`;
        msgDiv.innerHTML = `
            <div class="avatar"><svg viewBox="0 0 24 24" fill="#e0e0e0"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-6h2v6zm0-8h-2V7h2v2z"/></svg></div>
            <div class="bubble">${html}</div>
        `;
        
        chatHistory.appendChild(msgDiv);
        chatHistory.scrollTop = chatHistory.scrollHeight;

        // Attach listeners to citations
        const markers = msgDiv.querySelectorAll('.citation-marker');
        markers.forEach(mx => {
            mx.addEventListener('click', () => {
                const index = parseInt(mx.getAttribute('data-ref')) - 1;
                openCitationDrawer(index);
            });
        });
    }

    function openCitationDrawer(index) {
        citationDrawer.classList.add('open');
        
        const ref = currentReferences[index];
        if (!ref) {
            drawerContent.innerHTML = `<p class="placeholder-text">Reference data not found for [${index+1}].</p>`;
            return;
        }

        const status = ref.metadata?.status || ref.status || 'Active';
        const expiredClass = status === 'Expired' ? ' expired-text' : '';

        const sourceIdToDisplay = ref.metadata?.robust_id || ref.source_id || ref.id || 'Unknown ID';
        const effectiveDateToDisplay = ref.metadata?.effective_date || ref.effective_date || 'Unknown';

        drawerContent.innerHTML = `
            <div class="source-card${expiredClass}">
                <span class="source-meta">SOURCE_ID: ${sourceIdToDisplay}</span>
                <h4 class="source-title">${ref.title || 'Legal Document'}</h4>
                <div style="margin-bottom: 12px; font-size: 12px; opacity: 0.8;">
                    ${ref.metadata?.chapter || ref.chapter || ''} ${ref.metadata?.chapter && ref.metadata?.article ? '&bull;' : ''} ${ref.metadata?.article || ref.section || ''}
                </div>
                <div class="source-meta" style="margin-bottom: 12px;">
                    ${ref.metadata?.authority_level || ref.authority_level || 'Unknown'} | Effective: ${effectiveDateToDisplay}
                </div>
                <div style="background: rgba(0,0,0,0.3); padding: 12px; border-radius: 4px; font-family: monospace; font-size: 13px;">
                    ${ref.content || ref.snippet}
                </div>
            </div>
        `;
    }
});
