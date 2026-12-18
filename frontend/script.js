// Shared UDC Minimalist Frontend Helpers & Backend Connectivity

function getApiBase() {
    if (window.UDC_CONFIG && typeof window.UDC_CONFIG.API_BASE === 'string') {
        return window.UDC_CONFIG.API_BASE.replace(/\/+$/, '');
    }
    return '';
}

function apiUrl(path) {
    const clean = path.startsWith('/') ? path : `/${path}`;
    return `${getApiBase()}${clean}`;
}

function escapeHtml(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function formatBotReply(text) {
    const raw = String(text ?? '').trim();
    if (!raw) return '';
    const lines = raw.split(/\n+/).map(s => s.trim()).filter(Boolean);
    const chunks = [];
    let listItems = [];

    const flushList = () => {
        if (listItems.length) {
            chunks.push(`<ul>${listItems.join('')}</ul>`);
            listItems = [];
        }
    };

    const stylePrefix = (line) => {
        const escaped = escapeHtml(line);
        const colonIdx = escaped.indexOf(':');
        if (colonIdx > 2 && colonIdx < 52) {
            return `<strong>${escaped.slice(0, colonIdx + 1)}</strong>${escaped.slice(colonIdx + 1)}`;
        }
        return escaped;
    };

    lines.forEach(line => {
        if (line.startsWith('•') || /^\d+\)\s+/.test(line)) {
            const clean = line.replace(/^•\s*/, '');
            listItems.push(`<li>${stylePrefix(clean)}</li>`);
        } else {
            flushList();
            chunks.push(`<p>${stylePrefix(line)}</p>`);
        }
    });
    flushList();
    return chunks.join('');
}

async function apiFetch(path, options = {}, timeoutMs = 65000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
        const res = await fetch(apiUrl(path), {
            ...options,
            signal: controller.signal,
            headers: {
                'Content-Type': 'application/json',
                ...(options.headers || {})
            }
        });
        const contentType = res.headers.get('content-type') || '';
        const body = contentType.includes('application/json') ? await res.json() : await res.text();
        if (!res.ok) {
            const msg = typeof body === 'object' && body !== null
                ? (body.detail || body.error || `HTTP ${res.status}`)
                : `HTTP ${res.status}`;
            throw new Error(msg);
        }
        return body;
    } finally {
        clearTimeout(timer);
    }
}

async function checkBackendHealth(retried = false) {
    const badge = document.getElementById('apiStatusPill');
    if (badge) {
        badge.textContent = retried ? 'Waking engine…' : 'Connecting…';
        badge.className = 'api-pill api-waking';
    }
    try {
        const data = await apiFetch('/health', { method: 'GET', headers: {} }, 60000);
        if (badge) {
            const total = Number(data.legal_records || 0) + Number(data.university_records || 0);
            badge.textContent = `Online · ${total.toLocaleString()} QA`;
            badge.className = 'api-pill api-online';
        }
        return data;
    } catch (_) {
        if (!retried) {
            return await new Promise(resolve => {
                setTimeout(() => resolve(checkBackendHealth(true)), 2000);
            });
        }
        if (badge) {
            badge.textContent = 'Offline';
            badge.className = 'api-pill api-offline';
        }
        return null;
    }
}

document.addEventListener('DOMContentLoaded', () => {
    checkBackendHealth();
});

function validateForm(formElOrId) {
    const form = typeof formElOrId === 'string' ? document.getElementById(formElOrId) : formElOrId;
    if (!form) return false;
    const inputs = form.querySelectorAll('[required]');
    let isValid = true;
    inputs.forEach(input => {
        if (!String(input.value || '').trim()) {
            input.style.borderColor = '#B91C1C';
            isValid = false;
        } else {
            input.style.borderColor = '';
        }
    });
    return isValid;
}

function showAlert(message, type = 'success') {
    let slot = document.getElementById('toastSlot');
    if (!slot) {
        slot = document.createElement('div');
        slot.id = 'toastSlot';
        slot.className = 'toast-slot';
        document.body.appendChild(slot);
    }
    const el = document.createElement('div');
    el.className = `alert alert-${type}`;
    el.style.boxShadow = '0 8px 24px rgba(9, 9, 11, 0.08)';
    el.innerHTML = `<span>${escapeHtml(message)}</span>`;
    slot.appendChild(el);
    setTimeout(() => el.remove(), 4200);
}

function exportTableToCSV(tableId, filename) {
    const table = document.getElementById(tableId);
    if (!table) {
        showAlert('No results table available to export yet.', 'warning');
        return;
    }
    const rows = table.querySelectorAll('tr');
    const csv = [];
    rows.forEach(row => {
        const cols = row.querySelectorAll('td, th');
        const csvRow = [];
        cols.forEach(col => {
            const safe = String(col.innerText || '').replace(/"/g, '""');
            csvRow.push(`"${safe}"`);
        });
        csv.push(csvRow.join(','));
    });
    const blob = new Blob([csv.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.setAttribute('hidden', '');
    a.setAttribute('href', url);
    a.setAttribute('download', filename);
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.URL.revokeObjectURL(url);
}

function printPage() {
    window.print();
}

function showLoading(label = 'Searching knowledge base…') {
    if (document.getElementById('loading-indicator')) return;
    const pill = document.createElement('div');
    pill.id = 'loading-indicator';
    pill.style.cssText = `
        position: fixed;
        bottom: 24px;
        left: 50%;
        transform: translateX(-50%);
        background: #09090B;
        color: #FFFFFF;
        padding: 9px 18px;
        border-radius: 999px;
        font-size: 12px;
        font-family: var(--mono);
        box-shadow: 0 8px 24px rgba(9, 9, 11, 0.18);
        z-index: 9999;
    `;
    pill.textContent = label;
    document.body.appendChild(pill);
}

function hideLoading() {
    const el = document.getElementById('loading-indicator');
    if (el) el.remove();
}
