import sys
import os
import threading
import asyncio
import time
from datetime import datetime
from flask import Flask, jsonify, render_template_string

# Импортируем состояние бота
sys.path.insert(0, os.path.dirname(__file__))
from range_trading_bot import bot_state, RangeTradingBot, Config

app = Flask(__name__)

# ─── HTML шаблон дашборда ───────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Range Trading Bot</title>
<style>
  :root {
    --bg: #0d1117;
    --card: #161b22;
    --border: #21262d;
    --accent: #58a6ff;
    --green: #3fb950;
    --red: #f85149;
    --yellow: #d29922;
    --text: #e6edf3;
    --muted: #8b949e;
    --buy: #3fb950;
    --sell: #f85149;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; font-size: 14px; }

  /* ── Header ── */
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 16px 28px; border-bottom: 1px solid var(--border);
    background: var(--card);
  }
  header .logo { display: flex; align-items: center; gap: 10px; font-size: 18px; font-weight: 700; }
  header .logo span { font-size: 24px; }
  .status-badge {
    display: flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 600;
    background: rgba(63,185,80,.15); color: var(--green); border: 1px solid rgba(63,185,80,.3);
  }
  .status-badge.stopped { background: rgba(248,81,73,.15); color: var(--red); border-color: rgba(248,81,73,.3); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); animation: pulse 1.5s infinite; }
  .dot.stopped { background: var(--red); animation: none; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.3} }
  .last-update { color: var(--muted); font-size: 12px; }

  /* ── Layout ── */
  .container { padding: 24px 28px; max-width: 1600px; margin: 0 auto; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 20px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }
  .grid-3 { display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 16px; margin-bottom: 20px; }

  /* ── Cards ── */
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 20px;
  }
  .card-title {
    font-size: 11px; font-weight: 600; text-transform: uppercase;
    letter-spacing: .8px; color: var(--muted); margin-bottom: 12px;
    display: flex; align-items: center; gap: 6px;
  }
  .card-title .icon { font-size: 14px; }

  /* ── Stat cards ── */
  .stat-value { font-size: 32px; font-weight: 700; line-height: 1; }
  .stat-sub { font-size: 12px; color: var(--muted); margin-top: 6px; }
  .stat-value.green { color: var(--green); }
  .stat-value.red { color: var(--red); }
  .stat-value.blue { color: var(--accent); }
  .stat-value.yellow { color: var(--yellow); }

  /* ── ML accuracy bar ── */
  .accuracy-wrap { margin-top: 8px; }
  .accuracy-bar-bg { background: var(--border); border-radius: 4px; height: 8px; overflow: hidden; }
  .accuracy-bar { height: 100%; border-radius: 4px; transition: width .6s ease; background: linear-gradient(90deg, #58a6ff, #3fb950); }

  /* ── Signals table ── */
  .signals-table { width: 100%; border-collapse: collapse; }
  .signals-table th {
    text-align: left; padding: 8px 12px; font-size: 11px; font-weight: 600;
    text-transform: uppercase; letter-spacing: .6px; color: var(--muted);
    border-bottom: 1px solid var(--border);
  }
  .signals-table td { padding: 10px 12px; border-bottom: 1px solid rgba(33,38,45,.6); font-size: 13px; }
  .signals-table tr:last-child td { border-bottom: none; }
  .signals-table tr:hover td { background: rgba(88,166,255,.04); }
  .badge {
    display: inline-block; padding: 3px 10px; border-radius: 12px;
    font-size: 11px; font-weight: 700; letter-spacing: .5px;
  }
  .badge.buy { background: rgba(63,185,80,.15); color: var(--buy); border: 1px solid rgba(63,185,80,.3); }
  .badge.sell { background: rgba(248,81,73,.15); color: var(--sell); border: 1px solid rgba(248,81,73,.3); }

  /* ── Pairs grid ── */
  .pairs-grid { display: flex; flex-wrap: wrap; gap: 8px; }
  .pair-chip {
    padding: 5px 12px; border-radius: 8px; font-size: 12px; font-weight: 600;
    background: rgba(88,166,255,.1); color: var(--accent); border: 1px solid rgba(88,166,255,.2);
    cursor: default;
  }
  .pair-chip:hover { background: rgba(88,166,255,.2); }

  /* ── Log ── */
  .log-list { list-style: none; max-height: 260px; overflow-y: auto; }
  .log-list::-webkit-scrollbar { width: 4px; }
  .log-list::-webkit-scrollbar-track { background: transparent; }
  .log-list::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
  .log-item { padding: 7px 0; border-bottom: 1px solid rgba(33,38,45,.5); display: flex; gap: 10px; align-items: flex-start; }
  .log-item:last-child { border-bottom: none; }
  .log-time { color: var(--muted); font-size: 11px; white-space: nowrap; min-width: 80px; }
  .log-msg { color: var(--red); font-size: 12px; line-height: 1.4; }

  /* ── Config table ── */
  .cfg-table { width: 100%; border-collapse: collapse; }
  .cfg-table td { padding: 7px 0; font-size: 13px; border-bottom: 1px solid rgba(33,38,45,.4); }
  .cfg-table td:first-child { color: var(--muted); width: 55%; }
  .cfg-table td:last-child { font-weight: 600; text-align: right; }
  .cfg-table tr:last-child td { border-bottom: none; }

  /* ── Positions ── */
  .no-data { color: var(--muted); font-size: 13px; text-align: center; padding: 24px 0; }

  /* ── Uptime ── */
  #uptime { font-variant-numeric: tabular-nums; }

  /* ── Responsive ── */
  @media (max-width: 1100px) { .grid-4 { grid-template-columns: repeat(2,1fr); } }
  @media (max-width: 700px) { .grid-4,.grid-2,.grid-3 { grid-template-columns: 1fr; } }
</style>
</head>
<body>

<header>
  <div class="logo">
    <span>⚡</span> Range Trading Bot
  </div>
  <div id="status-badge" class="status-badge">
    <div id="status-dot" class="dot"></div>
    <span id="status-text">RUNNING</span>
  </div>
  <div class="last-update">Обновление: <span id="last-update">—</span></div>
</header>

<div class="container">

  <!-- ── Stat cards ── -->
  <div class="grid-4">
    <div class="card">
      <div class="card-title"><span class="icon">🕐</span> Аптайм</div>
      <div class="stat-value blue" id="uptime">—</div>
      <div class="stat-sub" id="started-at">—</div>
    </div>
    <div class="card">
      <div class="card-title"><span class="icon">🔍</span> Сканирований</div>
      <div class="stat-value blue" id="scan-count">0</div>
      <div class="stat-sub">Последнее: <span id="last-scan">—</span></div>
    </div>
    <div class="card">
      <div class="card-title"><span class="icon">📡</span> Сигналов найдено</div>
      <div class="stat-value green" id="signals-count">0</div>
      <div class="stat-sub">Пар в мониторинге: <span id="pairs-count">0</span></div>
    </div>
    <div class="card">
      <div class="card-title"><span class="icon">📂</span> Открытых позиций</div>
      <div class="stat-value yellow" id="positions-count">0</div>
      <div class="stat-sub">Макс: {{ max_pos }}</div>
    </div>
  </div>

  <!-- ── ML + Config ── -->
  <div class="grid-2">
    <div class="card">
      <div class="card-title"><span class="icon">🤖</span> ML-модель</div>
      <div style="display:flex; align-items:flex-end; gap:16px; margin-bottom:12px;">
        <div>
          <div style="font-size:11px;color:var(--muted);margin-bottom:4px;">Точность</div>
          <div class="stat-value green" id="ml-accuracy">0%</div>
        </div>
        <div style="flex:1">
          <div class="accuracy-wrap">
            <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-bottom:4px;">
              <span>0%</span><span>100%</span>
            </div>
            <div class="accuracy-bar-bg">
              <div class="accuracy-bar" id="accuracy-bar" style="width:0%"></div>
            </div>
          </div>
        </div>
      </div>
      <div style="font-size:12px;color:var(--muted);">
        Последнее обучение: <span id="ml-last-train">—</span><br>
        Переобучение каждые: {{ retrain_h }}ч &nbsp;|&nbsp; Алгоритм: RandomForest (100 деревьев)
      </div>
    </div>
    <div class="card">
      <div class="card-title"><span class="icon">⚙️</span> Параметры стратегии</div>
      <table class="cfg-table">
        <tr><td>Капитал на сделку</td><td>${{ capital }}</td></tr>
        <tr><td>Плечо</td><td>{{ leverage }}x</td></tr>
        <tr><td>ADX порог (флэт)</td><td>&lt; {{ adx_thr }}</td></tr>
        <tr><td>RSI перепродан / перекуплен</td><td>{{ rsi_os }} / {{ rsi_ob }}</td></tr>
        <tr><td>ATR SL / TP множитель</td><td>{{ atr_sl }}x / {{ atr_tp }}x</td></tr>
        <tr><td>Таймфреймы</td><td>{{ timeframes }}</td></tr>
      </table>
    </div>
  </div>

  <!-- ── Signals + Positions ── -->
  <div class="grid-3">
    <div class="card" style="grid-column: span 2;">
      <div class="card-title"><span class="icon">🚨</span> Последние сигналы</div>
      <div style="overflow-x:auto;">
        <table class="signals-table">
          <thead>
            <tr>
              <th>Время</th><th>Пара</th><th>Тип</th><th>Цена</th>
              <th>SL</th><th>TP</th><th>RSI</th><th>ADX</th><th>R:R</th>
            </tr>
          </thead>
          <tbody id="signals-body">
            <tr><td colspan="9" class="no-data">Сигналов пока нет</td></tr>
          </tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <div class="card-title"><span class="icon">💼</span> Открытые позиции</div>
      <div id="positions-body" class="no-data">Нет открытых позиций</div>
    </div>
  </div>

  <!-- ── Pairs + Errors ── -->
  <div class="grid-2">
    <div class="card">
      <div class="card-title"><span class="icon">📊</span> Топ пары в мониторинге</div>
      <div class="pairs-grid" id="pairs-grid">—</div>
    </div>
    <div class="card">
      <div class="card-title"><span class="icon">⚠️</span> Последние ошибки</div>
      <ul class="log-list" id="errors-list">
        <li class="log-item"><span class="log-time">—</span><span class="log-msg" style="color:var(--muted)">Ошибок нет</span></li>
      </ul>
    </div>
  </div>

</div>

<script>
const MAX_POS = {{ max_pos }};
let startedAt = null;

function fmt(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return d.toLocaleTimeString('ru-RU', {hour:'2-digit',minute:'2-digit',second:'2-digit'});
}
function fmtDate(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return d.toLocaleString('ru-RU', {day:'2-digit',month:'2-digit',hour:'2-digit',minute:'2-digit'});
}
function uptime(iso) {
  if (!iso) return '—';
  const diff = Math.floor((Date.now() - new Date(iso)) / 1000);
  const h = Math.floor(diff / 3600), m = Math.floor((diff % 3600) / 60), s = diff % 60;
  return `${String(h).padStart(2,'0')}:${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`;
}

function render(data) {
  // Status
  const running = data.status === 'running';
  document.getElementById('status-badge').className = 'status-badge' + (running ? '' : ' stopped');
  document.getElementById('status-dot').className = 'dot' + (running ? '' : ' stopped');
  document.getElementById('status-text').textContent = running ? 'RUNNING' : 'STOPPED';

  // Stats
  startedAt = data.started_at;
  document.getElementById('started-at').textContent = data.started_at ? 'С ' + fmtDate(data.started_at) : '—';
  document.getElementById('scan-count').textContent = data.scan_count;
  document.getElementById('last-scan').textContent = fmt(data.last_scan);
  document.getElementById('signals-count').textContent = data.signals.length;
  document.getElementById('pairs-count').textContent = data.top_pairs.length;
  document.getElementById('positions-count').textContent = Object.keys(data.open_positions).length;

  // ML
  const acc = (data.ml_accuracy * 100).toFixed(1);
  document.getElementById('ml-accuracy').textContent = acc + '%';
  document.getElementById('accuracy-bar').style.width = acc + '%';
  document.getElementById('ml-last-train').textContent = fmtDate(data.ml_last_train);

  // Signals table
  const tbody = document.getElementById('signals-body');
  if (data.signals.length === 0) {
    tbody.innerHTML = '<tr><td colspan="9" class="no-data">Сигналов пока нет</td></tr>';
  } else {
    tbody.innerHTML = data.signals.slice(0, 20).map(s => `
      <tr>
        <td style="color:var(--muted)">${fmt(s.time)}</td>
        <td style="font-weight:600">${s.symbol.replace('/USDT:USDT','')}<span style="color:var(--muted)">/USDT</span></td>
        <td><span class="badge ${s.type.toLowerCase()}">${s.type === 'BUY' ? '▲ LONG' : '▼ SHORT'}</span></td>
        <td>$${Number(s.price).toFixed(4)}</td>
        <td style="color:var(--red)">$${Number(s.sl).toFixed(4)}</td>
        <td style="color:var(--green)">$${Number(s.tp).toFixed(4)}</td>
        <td>${Number(s.rsi).toFixed(1)}</td>
        <td>${Number(s.adx).toFixed(1)}</td>
        <td style="color:var(--accent)">1:${Number(s.r_multiple).toFixed(1)}</td>
      </tr>`).join('');
  }

  // Positions
  const posDiv = document.getElementById('positions-body');
  const posKeys = Object.keys(data.open_positions);
  if (posKeys.length === 0) {
    posDiv.innerHTML = '<div class="no-data">Нет открытых позиций</div>';
  } else {
    posDiv.innerHTML = posKeys.map(k => {
      const p = data.open_positions[k];
      return `<div style="padding:8px 0;border-bottom:1px solid var(--border)">
        <div style="font-weight:600">${k}</div>
        <div style="color:var(--muted);font-size:12px">${JSON.stringify(p)}</div>
      </div>`;
    }).join('');
  }

  // Pairs
  const pg = document.getElementById('pairs-grid');
  if (data.top_pairs.length === 0) {
    pg.innerHTML = '<span style="color:var(--muted)">Загрузка...</span>';
  } else {
    pg.innerHTML = data.top_pairs.map(p =>
      `<span class="pair-chip">${p.replace('/USDT:USDT','')}</span>`
    ).join('');
  }

  // Errors
  const el = document.getElementById('errors-list');
  if (data.errors.length === 0) {
    el.innerHTML = '<li class="log-item"><span class="log-time">—</span><span class="log-msg" style="color:var(--muted)">Ошибок нет</span></li>';
  } else {
    el.innerHTML = data.errors.map(e =>
      `<li class="log-item"><span class="log-time">${fmt(e.time)}</span><span class="log-msg">${e.msg}</span></li>`
    ).join('');
  }

  document.getElementById('last-update').textContent = new Date().toLocaleTimeString('ru-RU');
}

// Uptime ticker
setInterval(() => {
  document.getElementById('uptime').textContent = uptime(startedAt);
}, 1000);

// Poll API
async function poll() {
  try {
    const r = await fetch('/api/state');
    const data = await r.json();
    render(data);
  } catch(e) { console.error(e); }
}

poll();
setInterval(poll, 3000);
</script>
</body>
</html>
"""

# ─── Routes ─────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template_string(HTML,
        max_pos=Config.MAX_OPEN_POSITIONS,
        capital=Config.CAPITAL_PER_TRADE,
        leverage=Config.LEVERAGE,
        adx_thr=Config.ADX_THRESHOLD,
        rsi_os=Config.RSI_OVERSOLD,
        rsi_ob=Config.RSI_OVERBOUGHT,
        atr_sl=Config.ATR_MULTIPLIER_SL,
        atr_tp=Config.ATR_MULTIPLIER_TP,
        timeframes=', '.join(Config.TIMEFRAMES),
        retrain_h=Config.RETRAIN_INTERVAL_HOURS,
    )

@app.route('/api/state')
def api_state():
    return jsonify({
        **bot_state,
        "open_positions": {k: str(v) for k, v in bot_state["open_positions"].items()},
    })

# ─── Run bot + dashboard together ───────────────────────────────────────────
def run_bot():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    bot = RangeTradingBot()
    loop.run_until_complete(bot.run())

if __name__ == '__main__':
    # Запускаем бота в отдельном потоке
    t = threading.Thread(target=run_bot, daemon=True)
    t.start()
    print("✅ Дашборд запущен: http://localhost:3900")
    app.run(host='0.0.0.0', port=3900, debug=False, use_reloader=False)
